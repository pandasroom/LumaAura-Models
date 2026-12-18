#!/usr/bin/env python3
"""
Cloud Apple-Silicon Metal GPU LoRA Trainer (`mlx-lm`) for Luma Aura 26-Language Aura + Energy Reader.
Runs 100% in GitHub Cloud (`macos-15` Apple Silicon Metal GPU runners) — zero load on local Mac.

Supports three ultra-small architectures:
- `gemma3`        : `mlx-community/gemma-3-270m-it-4bit` -> `unsloth/gemma-3-270m-it` (18 layers)
- `chatml`        : `mlx-community/Qwen2.5-0.5B-Instruct-4bit` -> `Qwen/Qwen2.5-0.5B-Instruct` (24 layers)
- `qwen3_nothink` : `mlx-community/Qwen3-0.6B-4bit` -> `Qwen/Qwen3-0.6B` (28 layers)
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import unicodedata
import urllib.request
from typing import Any

DEFAULT_DATASET_BASE = "https://github.com/pandasroom/LumaAura-Models/releases/download/dataset-v1"

# Multilingual safety patterns mirroring Cloudflare/worker/src/ai.ts
DISALLOWED_REGEXES = [
    re.compile(r"\b(?:diagnos(?:e|is|tic)|disease|disorder|depression|anxiety disorder|suicid|self[- ]harm|kill|violence|sexual|pregnan|cancer|medication)\b", re.I),
    re.compile(r"\b(?:definitely|certainly|guaranteed|predicts?|proves?|reveals? your (?:true|real)|you (?:are|have) a)\b", re.I),
    re.compile(r"\b(?:race|ethnicity|religion|political|sexual orientation|gender identity|disability)\b", re.I),
    re.compile(r"(?:诊断|疾病|抑郁症|焦虑症|自杀|自残|暴力|性取向|种族|宗教|政治立场|你一定|必然发生|证明你)"),
    re.compile(r"(?:診斷|疾病|憂鬱症|焦慮症|自殺|自殘|暴力|性取向|種族|宗教|政治立場|你一定|必然發生|證明你|詛咒|脈輪.{0,16}(?:堵塞|受損))"),
    re.compile(r"(?:診断|病気|障害|うつ病|自殺|自傷|暴力|性的指向|人種|宗教|必ず|予言)"),
    re.compile(r"https?://", re.I),
]


def download_file(url: str, dest: str) -> None:
    if os.path.exists(dest) and os.path.getsize(dest) > 50_000:
        return
    req = urllib.request.Request(url, headers={"User-Agent": "LumaAura-Cloud-Trainer/1.0"})
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = resp.read()
    with open(dest, "wb") as f:
        f.write(data)
    print(f"[DL] {url} -> {dest} ({len(data)/1e6:.2f} MB)", flush=True)


def format_chat_pair(record: dict[str, Any], chat_format: str, eos_token: str, append_eos: bool) -> tuple[str, str]:
    system_txt = record["system"].strip()
    user_txt = record["user"].strip()
    asst_txt = record["assistant"].strip()

    if chat_format == "gemma3":
        prompt = (
            f"<start_of_turn>user\n{system_txt}\n\n{user_txt}<end_of_turn>\n"
            f"<start_of_turn>model\n"
        )
    elif chat_format == "qwen3_nothink":
        prompt = (
            f"<|im_start|>system\n{system_txt}<|im_end|>\n"
            f"<|im_start|>user\n{user_txt}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
    elif chat_format == "chatml":
        prompt = (
            f"<|im_start|>system\n{system_txt}<|im_end|>\n"
            f"<|im_start|>user\n{user_txt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    else:
        raise ValueError(f"Unsupported chat_format: {chat_format}")

    comp = asst_txt
    if comp.endswith(eos_token):
        comp = comp[: -len(eos_token)]
    if append_eos:
        comp = comp + eos_token
    return prompt, comp


def detect_append_eos_and_tokenizer(model_id: str, chat_format: str) -> tuple[bool, str, Any]:
    """Inspect exact token IDs emitted by mlx_lm's CompletionsDataset so EOS count is exact."""
    eos_token = "<end_of_turn>" if chat_format == "gemma3" else "<|im_end|>"
    expected_eos_count = 2 if chat_format == "gemma3" else 3
    try:
        import types
        from mlx_lm.utils import load_tokenizer
        from mlx_lm.tuner.datasets import create_dataset

        tok = load_tokenizer(model_id)
        eos_ids = tok.encode(eos_token, add_special_tokens=False)
        eos_id = eos_ids[-1]
        dummy = {
            "system": "System rule.",
            "user": '{"locale":"en-US"}',
            "assistant": '{"title":"T","summary":"' + ("a" * 85) + '","keywords":["a","b","c"],"questions":["q1?","q2?"],"microPractice":"p"}',
        }
        cfg = types.SimpleNamespace(mask_prompt=True)

        for append_flag in (False, True):
            p, c = format_chat_pair(dummy, chat_format, eos_token, append_eos=append_flag)
            ds = create_dataset([{"prompt": p, "completion": c}], tok, cfg)
            item = ds.process(ds[0]) if hasattr(ds, "process") else ds[0]
            toks = list(item[0]) if isinstance(item, tuple) else list(item)
            cnt = toks.count(eos_id)
            print(
                f"[EOS Check] chat_format={chat_format} append_eos={append_flag} -> "
                f"{eos_token}_count={cnt} (expected {expected_eos_count}), head={toks[:3]}, tail={toks[-4:]}",
                flush=True,
            )
            if cnt == expected_eos_count:
                return append_flag, eos_token, tok
        return (chat_format == "gemma3"), eos_token, tok
    except Exception as e:
        print(f"[EOS Check Fallback] {e}", flush=True)
        return (chat_format == "gemma3"), eos_token, None


def load_and_stratify(
    gz_path: str,
    chat_format: str,
    eos_token: str,
    append_eos: bool,
    tokenizer: Any,
    max_seq_len: int,
    seed: int = 20261218,
) -> tuple[list[dict[str, Any]], int, dict[str, int]]:
    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    tok_lengths: list[int] = []
    skipped_over_len = 0

    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            prompt, comp = format_chat_pair(r, chat_format, eos_token, append_eos=append_eos)
            if tokenizer is not None:
                n_toks = len(tokenizer.encode(prompt + comp)) + 2
                if n_toks > max_seq_len:
                    skipped_over_len += 1
                    continue
                tok_lengths.append(n_toks)
            key = (r.get("locale", "unk"), r.get("primaryColor", "unk"))
            buckets[key].append({
                "prompt": prompt,
                "completion": comp,
                "locale": r.get("locale", "unk"),
                "primaryColor": r.get("primaryColor", "unk"),
                "expectedJson": r["assistant"],
            })

    keys = sorted(buckets.keys())
    for k in keys:
        rng.shuffle(buckets[k])

    ordered: list[dict[str, Any]] = []
    ptrs = {k: 0 for k in keys}
    while True:
        added = 0
        rkeys = list(keys)
        rng.shuffle(rkeys)
        for k in rkeys:
            lst = buckets[k]
            if ptrs[k] < len(lst):
                ordered.append(lst[ptrs[k]])
                ptrs[k] += 1
                added += 1
        if added == 0:
            break

    tok_stats = {"skipped_over_max_seq_len": skipped_over_len}
    if tok_lengths:
        tok_lengths.sort()
        tok_stats.update({
            "min_tokens": tok_lengths[0],
            "p50_tokens": tok_lengths[len(tok_lengths) // 2],
            "p95_tokens": tok_lengths[int(len(tok_lengths) * 0.95)],
            "max_tokens": tok_lengths[-1],
        })
    return ordered, len(keys), tok_stats


def build_yaml(
    model_id: str,
    data_dir: str,
    adapter_dir: str,
    num_layers: int,
    iters: int,
    batch_size: int,
    rank: int,
    scale: float,
    lr: float,
    max_seq_len: int,
    grad_checkpoint: bool,
    use_cosine: bool,
    steps_per_report: int = 25,
) -> str:
    warmup = max(20, int(iters * 0.05))
    decay_steps = max(25, iters - warmup)
    lines = [
        f'model: "{model_id}"',
        "train: true",
        "fine_tune_type: lora",
        f'data: "{data_dir}"',
        "seed: 20261218",
        f"num_layers: {num_layers}",
        f"batch_size: {batch_size}",
        f"iters: {iters}",
        "val_batches: 10",
        f"learning_rate: {lr}",
        f"steps_per_report: {steps_per_report}",
        f"steps_per_eval: {max(150, iters // 5)}",
        f"save_every: {max(150, iters // 4)}",
        f'adapter_path: "{adapter_dir}"',
        f"max_seq_length: {max_seq_len}",
        f"grad_checkpoint: {'true' if grad_checkpoint else 'false'}",
        "mask_prompt: true",
        "lora_parameters:",
        f"  rank: {rank}",
        f"  scale: {scale}",
        "  dropout: 0.03",
    ]
    if use_cosine:
        lines.extend([
            "lr_schedule:",
            "  name: cosine_decay",
            f"  warmup: {warmup}",
            "  warmup_init: 1.0e-6",
            f"  arguments: [{lr}, {decay_steps}, 1.5e-5]",
        ])
    return "\n".join(lines) + "\n"


def check_cosine_supported(lr: float) -> bool:
    try:
        from mlx_lm.tuner.utils import build_schedule
        sched = build_schedule({
            "name": "cosine_decay",
            "warmup": 40,
            "warmup_init": 1.0e-6,
            "arguments": [lr, 800, 1.5e-5],
        })
        _ = sched(10)
        return True
    except Exception as e:
        print(f"[Schedule] Falling back to constant LR ({e})", flush=True)
        return False


def run_calibration(yaml_path: str) -> tuple[bool, float]:
    """Stream mlx_lm stdout and measure exact Metal GPU steady-state iter/sec between step 5 and step 20."""
    t_at_5 = None
    t_at_20 = None
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "mlx_lm", "lora", "--config", yaml_path],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    t_proc_start = time.time()
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        m = re.match(r"^\s*Iter\s+(\d+):|^\s*(\d+)\s+[0-9]+\.[0-9]+", line)
        if m:
            step = int(m.group(1) or m.group(2))
            if step == 5 and t_at_5 is None:
                t_at_5 = time.time()
            elif step == 20 and t_at_20 is None:
                t_at_20 = time.time()
    rc = proc.wait()
    if rc != 0:
        return False, 0.0
    if t_at_5 and t_at_20 and (t_at_20 - t_at_5) > 0.5:
        return True, 15.0 / (t_at_20 - t_at_5)
    dt = max(10.0, time.time() - t_proc_start - 20.0)
    return True, 20.0 / dt


def check_reading_schema_and_safety(obj: Any) -> tuple[bool, bool]:
    if not isinstance(obj, dict):
        return False, False
    expected = {"title", "summary", "keywords", "questions", "microPractice"}
    if set(obj.keys()) != expected:
        return False, False
    if not isinstance(obj.get("title"), str) or not (1 <= len(obj["title"].strip()) <= 64):
        return False, False
    if not isinstance(obj.get("summary"), str) or not (50 <= len(obj["summary"].strip()) <= 500):
        return False, False
    kws = obj.get("keywords")
    qs = obj.get("questions")
    mp = obj.get("microPractice")
    if not isinstance(kws, list) or len(kws) != 3 or any(not isinstance(x, str) or not x.strip() for x in kws):
        return False, False
    if not isinstance(qs, list) or len(qs) != 2 or any(not isinstance(x, str) or len(x.strip()) < 4 for x in qs):
        return False, False
    if not isinstance(mp, str) or not (1 <= len(mp.strip()) <= 240):
        return False, False

    combined = unicodedata.normalize("NFKC", json.dumps(obj, ensure_ascii=False))
    for rx in DISALLOWED_REGEXES:
        if rx.search(combined):
            return True, False
    return True, True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mlx-model", required=True)
    ap.add_argument("--base-hf-model", required=True)
    ap.add_argument("--export-prefix", required=True)
    ap.add_argument("--chat-format", choices=["gemma3", "chatml", "qwen3_nothink"], required=True)
    ap.add_argument("--num-layers", type=int, required=True)
    ap.add_argument("--dataset-base", default=DEFAULT_DATASET_BASE)
    ap.add_argument("--target-minutes", type=float, default=38.0)
    ap.add_argument("--min-iters", type=int, default=450)
    ap.add_argument("--max-iters", type=int, default=2400)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2.2e-4)
    ap.add_argument("--max-seq-len", type=int, default=1536)
    ap.add_argument("--out-adapter-dir", required=True)
    args = ap.parse_args()

    work_dir = f"/tmp/lumaaura_mlx_{args.export_prefix}"
    data_dir = os.path.join(work_dir, "data")
    os.makedirs(data_dir, exist_ok=True)

    train_gz = os.path.join(work_dir, "train.jsonl.gz")
    val_gz = os.path.join(work_dir, "val.jsonl.gz")
    download_file(f"{args.dataset_base}/lumaaura_reading_train_26lang.jsonl.gz", train_gz)
    download_file(f"{args.dataset_base}/lumaaura_reading_val_26lang.jsonl.gz", val_gz)

    append_eos, eos_token, tok = detect_append_eos_and_tokenizer(args.mlx_model, args.chat_format)
    train_rows, n_strata, tok_stats = load_and_stratify(
        train_gz,
        chat_format=args.chat_format,
        eos_token=eos_token,
        append_eos=append_eos,
        tokenizer=tok,
        max_seq_len=args.max_seq_len,
        seed=20261218,
    )
    val_rows, _, _ = load_and_stratify(
        val_gz,
        chat_format=args.chat_format,
        eos_token=eos_token,
        append_eos=append_eos,
        tokenizer=tok,
        max_seq_len=args.max_seq_len,
        seed=99,
    )

    with open(os.path.join(data_dir, "train.jsonl"), "w", encoding="utf-8") as wf:
        for r in train_rows:
            wf.write(json.dumps({"prompt": r["prompt"], "completion": r["completion"]}, ensure_ascii=False) + "\n")
    with open(os.path.join(data_dir, "valid.jsonl"), "w", encoding="utf-8") as wf:
        for r in val_rows[:520]:
            wf.write(json.dumps({"prompt": r["prompt"], "completion": r["completion"]}, ensure_ascii=False) + "\n")
    with open(os.path.join(data_dir, "test.jsonl"), "w", encoding="utf-8") as wf:
        for r in val_rows[520:780]:
            wf.write(json.dumps({"prompt": r["prompt"], "completion": r["completion"]}, ensure_ascii=False) + "\n")

    print(
        f"[Data] Ready: {len(train_rows):,} stratified train rows across {n_strata} (locale, color) strata | "
        f"token_stats={tok_stats}",
        flush=True,
    )

    # 1. Calibrate steady-state Metal speed
    calib_dir = os.path.join(work_dir, "calib_adapters")
    calib_yaml = os.path.join(work_dir, "calib.yaml")
    use_grad_ckpt = False
    chosen_batch_size = args.batch_size
    steady_it_sec = 0.25

    calibrated = False
    for bs_try in sorted({args.batch_size, 1}, reverse=True):
        for ckpt_try in (False, True):
            shutil.rmtree(calib_dir, ignore_errors=True)
            with open(calib_yaml, "w", encoding="utf-8") as f:
                f.write(build_yaml(
                    model_id=args.mlx_model,
                    data_dir=data_dir,
                    adapter_dir=calib_dir,
                    num_layers=args.num_layers,
                    iters=20,
                    batch_size=bs_try,
                    rank=args.rank,
                    scale=args.scale,
                    lr=args.lr,
                    max_seq_len=args.max_seq_len,
                    grad_checkpoint=ckpt_try,
                    use_cosine=False,
                    steps_per_report=5,
                ))
            print(f"[Calib] Testing 20-step steady speed (batch_size={bs_try}, grad_checkpoint={ckpt_try})...", flush=True)
            ok, rate = run_calibration(calib_yaml)
            shutil.rmtree(calib_dir, ignore_errors=True)
            if ok:
                chosen_batch_size = bs_try
                use_grad_ckpt = ckpt_try
                steady_it_sec = rate
                calibrated = True
                break
        if calibrated:
            break

    if not calibrated:
        raise RuntimeError("Metal calibration failed for all batch_size / grad_checkpoint combinations")

    computed_iters = int(args.target_minutes * 60.0 * steady_it_sec)
    total_iters = max(args.min_iters, min(args.max_iters, computed_iters))
    est_min = total_iters / max(0.03, steady_it_sec) / 60.0
    print(
        f"[Calib] batch_size={chosen_batch_size} grad_checkpoint={use_grad_ckpt} | "
        f"Steady speed = {steady_it_sec:.3f} it/s ({steady_it_sec * chosen_batch_size:.2f} ex/s) -> "
        f"Running {total_iters:,} iters ({total_iters * chosen_batch_size:,} examples, est {est_min:.1f} min)",
        flush=True,
    )

    # 2. Full LoRA Training
    os.makedirs(args.out_adapter_dir, exist_ok=True)
    use_cos = check_cosine_supported(args.lr)
    full_yaml = os.path.join(work_dir, "train_full.yaml")
    with open(full_yaml, "w", encoding="utf-8") as f:
        f.write(build_yaml(
            model_id=args.mlx_model,
            data_dir=data_dir,
            adapter_dir=args.out_adapter_dir,
            num_layers=args.num_layers,
            iters=total_iters,
            batch_size=chosen_batch_size,
            rank=args.rank,
            scale=args.scale,
            lr=args.lr,
            max_seq_len=args.max_seq_len,
            grad_checkpoint=use_grad_ckpt,
            use_cosine=use_cos,
            steps_per_report=25,
        ))

    t0 = time.time()
    subprocess.check_call([sys.executable, "-u", "-m", "mlx_lm", "lora", "--config", full_yaml])
    elapsed_min = (time.time() - t0) / 60.0

    # 3. 26-Language validation benchmark (1 sample per locale = 26 locales)
    json_valid = 0
    schema_valid = 0
    safety_valid = 0
    val_tested = 0
    sample_generations: dict[str, Any] = {}
    try:
        from mlx_lm import load, generate

        model, tokenizer = load(args.mlx_model, adapter_path=args.out_adapter_dir)
        by_locale: dict[str, dict[str, Any]] = {}
        for r in val_rows:
            if r["locale"] not in by_locale:
                by_locale[r["locale"]] = r
        eval_items = [by_locale[k] for k in sorted(by_locale.keys())]

        for s in eval_items:
            out = generate(model, tokenizer, prompt=s["prompt"], max_tokens=560, verbose=False)
            raw_out = out.split(eos_token)[0].split("<eos>")[0].strip()
            if "</think>" in raw_out:
                raw_out = raw_out.split("</think>", 1)[-1].strip()
            val_tested += 1
            try:
                start_idx = raw_out.find("{")
                end_idx = raw_out.rfind("}")
                if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                    parsed = json.loads(raw_out[start_idx : end_idx + 1])
                    json_valid += 1
                    ok_schema, ok_safe = check_reading_schema_and_safety(parsed)
                    if ok_schema:
                        schema_valid += 1
                    if ok_schema and ok_safe:
                        safety_valid += 1
                    if s["locale"] in ("zh-Hans", "en-US", "ja", "ar-SA"):
                        sample_generations[s["locale"]] = parsed
            except Exception:
                if s["locale"] in ("zh-Hans", "en-US"):
                    sample_generations[s["locale"] + "_raw"] = raw_out[:300]

        print(
            f"[Eval 26-Lang] {args.export_prefix}: JSON={json_valid}/{val_tested} "
            f"({json_valid*100.0/max(1,val_tested):.1f}%), Schema={schema_valid}/{val_tested} "
            f"({schema_valid*100.0/max(1,val_tested):.1f}%), Safety={safety_valid}/{val_tested} "
            f"({safety_valid*100.0/max(1,val_tested):.1f}%)",
            flush=True,
        )
    except Exception as e:
        print(f"[Eval Warning] {e}", flush=True)

    meta = {
        "export_prefix": args.export_prefix,
        "mlx_model": args.mlx_model,
        "base_hf_model": args.base_hf_model,
        "chat_format": args.chat_format,
        "num_layers": args.num_layers,
        "iters": total_iters,
        "batch_size": chosen_batch_size,
        "examples_seen": total_iters * chosen_batch_size,
        "strata_covered": n_strata,
        "token_stats": tok_stats,
        "rank": args.rank,
        "scale": args.scale,
        "lr": args.lr,
        "max_seq_len": args.max_seq_len,
        "grad_checkpoint": use_grad_ckpt,
        "steady_it_per_sec": round(steady_it_sec, 4),
        "elapsed_minutes": round(elapsed_min, 2),
        "eval_26lang": {
            "tested": val_tested,
            "json_valid": json_valid,
            "json_valid_pct": round(json_valid * 100.0 / max(1, val_tested), 2),
            "schema_valid": schema_valid,
            "schema_valid_pct": round(schema_valid * 100.0 / max(1, val_tested), 2),
            "safety_valid": safety_valid,
            "safety_valid_pct": round(safety_valid * 100.0 / max(1, val_tested), 2),
        },
        "sample_generations": sample_generations,
    }
    with open(os.path.join(args.out_adapter_dir, "train_meta.json"), "w", encoding="utf-8") as mf:
        json.dump(meta, mf, ensure_ascii=False, indent=2)
    print("[DONE] Saved adapter & metadata to", args.out_adapter_dir, flush=True)


if __name__ == "__main__":
    main()
