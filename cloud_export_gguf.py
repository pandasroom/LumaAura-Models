#!/usr/bin/env python3
"""
Cloud Pristine-Base LoRA Merger + GGUF F32 Converter + IQ4_XS / Q4_K_M / Q4_0 Quantizer.
Runs on GitHub Cloud `ubuntu-latest` (16 GiB RAM, 70 GiB SSD) with zero double-quantization loss:
merges MLX-trained LoRA adapters directly onto the unquantized HuggingFace FP16/BF16 safetensors
using MLX LoRALinear's exact `W + ((scale * lora_b.T) @ lora_a.T)` formula in FP32, then converts
and quantizes via `llama.cpp` for Gemma-3-270M, Qwen2.5-0.5B-Instruct, and Qwen3-0.6B.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def ensure_llama_cpp(llama_dir: str = "/tmp/llama.cpp") -> tuple[str, dict]:
    if not os.path.exists(llama_dir):
        subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", llama_dir])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-e", f"{llama_dir}/gguf-py"])

    env = os.environ.copy()
    bin_root = "/tmp/llama_bin"
    os.makedirs(bin_root, exist_ok=True)
    quant_bin = ""

    try:
        req = urllib.request.Request(
            "https://api.github.com/repos/ggml-org/llama.cpp/releases",
            headers={"User-Agent": "LumaAura-Cloud-Exporter/1.0"},
        )
        releases = json.loads(urllib.request.urlopen(req, timeout=20).read().decode())
        for rel in releases[:5]:
            for a in rel.get("assets", []):
                nm = a["name"].lower()
                if "ubuntu-x64" in nm and "bin" in nm and (nm.endswith(".tar.gz") or nm.endswith(".zip")):
                    if not any(x in nm for x in ("vulkan", "rocm", "sycl", "opencl")):
                        pkg = os.path.join(bin_root, a["name"])
                        urllib.request.urlretrieve(a["browser_download_url"], pkg)
                        ext_dir = os.path.join(bin_root, "extracted")
                        if nm.endswith(".tar.gz"):
                            with tarfile.open(pkg, "r:gz") as tf:
                                tf.extractall(ext_dir)
                        else:
                            with zipfile.ZipFile(pkg, "r") as zf:
                                zf.extractall(ext_dir)
                        found = glob.glob(f"{ext_dir}/**/llama-quantize", recursive=True)
                        if found:
                            cand = found[0]
                            os.chmod(cand, 0o755)
                            lib_dir = os.path.dirname(cand)
                            env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"
                            chk = subprocess.run([cand, "--help"], env=env, capture_output=True)
                            out_txt = (chk.stdout + chk.stderr).decode(errors="ignore").lower()
                            if "usage" in out_txt or "quantize" in out_txt:
                                quant_bin = cand
                                break
            if quant_bin:
                break
    except Exception as e:
        print(f"[llama.cpp] Prebuilt fetch info ({e}); building via CMake...", flush=True)

    if not quant_bin:
        subprocess.check_call([
            "cmake", "-B", f"{llama_dir}/build", "-S", llama_dir,
            "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF", "-DBUILD_SHARED_LIBS=OFF",
        ])
        subprocess.check_call(["cmake", "--build", f"{llama_dir}/build", "--target", "llama-quantize", "-j"])
        quant_bin = f"{llama_dir}/build/bin/llama-quantize"

    chk = subprocess.run([quant_bin, "--help"], env=env, capture_output=True)
    out_txt = (chk.stdout + chk.stderr).decode(errors="ignore").lower()
    assert "usage" in out_txt or "quantize" in out_txt, f"llama-quantize failed self-check: {out_txt}"
    print(f"[llama.cpp] Ready: {quant_bin}", flush=True)
    return quant_bin, env


def merge_mlx_lora_into_hf_base(base_hf_model: str, adapter_dir: str, merged_dir: str) -> int:
    cfg_path = os.path.join(adapter_dir, "adapter_config.json")
    ad_path = os.path.join(adapter_dir, "adapters.safetensors")
    assert os.path.exists(ad_path), f"Missing {ad_path}"

    scale = 2.0
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as cf:
            acfg = json.load(cf)
        scale = float(acfg.get("lora_parameters", {}).get("scale", scale))
    print(f"[Merge] Downloading pristine HF base model {base_hf_model} (LoRA scale={scale})...", flush=True)

    raw_base = f"/tmp/raw_hf_base_{os.path.basename(merged_dir)}"
    shutil.rmtree(raw_base, ignore_errors=True)
    snapshot_download(repo_id=base_hf_model, local_dir=raw_base)

    ad_tensors = load_file(ad_path)
    lora_pairs = {}
    for k, v in ad_tensors.items():
        if k.endswith(".lora_a"):
            pref = k[: -len(".lora_a")]
            kb = pref + ".lora_b"
            assert kb in ad_tensors, f"Missing matching {kb}"
            lora_pairs[pref] = (v, ad_tensors[kb])
    assert len(lora_pairs) > 0, "Zero LoRA pairs found in adapters.safetensors!"

    shutil.rmtree(merged_dir, ignore_errors=True)
    os.makedirs(merged_dir, exist_ok=True)

    for fn in os.listdir(raw_base):
        src = os.path.join(raw_base, fn)
        if os.path.isfile(src) and not fn.endswith(".safetensors"):
            shutil.copy2(src, os.path.join(merged_dir, fn))

    # Build flexible lookup handling `layers.*`, `model.layers.*`, and `language_model.model.layers.*`
    candidate_map = {}
    for pref, pair in lora_pairs.items():
        variants = {pref}
        if pref.startswith("language_model."):
            variants.add(pref[len("language_model."):])
        for v in list(variants):
            variants.add(f"model.{v}")
            if v.startswith("model."):
                variants.add(v[len("model."):])
        for v in variants:
            candidate_map[f"{v}.weight"] = (pref, pair)

    matched_prefs = set()
    st_files = sorted(glob.glob(os.path.join(raw_base, "*.safetensors")))
    assert st_files, f"No safetensors found in {raw_base}"

    for st_path in st_files:
        fname = os.path.basename(st_path)
        tensors = load_file(st_path)
        out_tensors = {}
        for wk, wv in tensors.items():
            target_dtype = wv.dtype if wv.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float16
            if wk in candidate_map:
                pref, (la, lb) = candidate_map[wk]
                delta = (scale * lb.float().T) @ la.float().T
                assert delta.shape == wv.shape, f"Shape mismatch on {wk}: {delta.shape} vs {wv.shape}"
                out_tensors[wk] = (wv.float() + delta).to(target_dtype).contiguous()
                matched_prefs.add(pref)
            else:
                out_tensors[wk] = wv.to(target_dtype).contiguous() if wv.is_floating_point() else wv
        save_file(out_tensors, os.path.join(merged_dir, fname), metadata={"format": "pt"})
        del tensors, out_tensors

    shutil.rmtree(raw_base, ignore_errors=True)
    print(f"[Merge] Applied {len(matched_prefs)}/{len(lora_pairs)} LoRA layers onto pristine base weights!", flush=True)
    assert len(matched_prefs) == len(lora_pairs), f"Unmatched LoRA layers: {set(lora_pairs.keys()) - matched_prefs}"
    return len(matched_prefs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-hf-model", required=True)
    ap.add_argument("--adapter-dir", required=True)
    ap.add_argument("--export-prefix", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-bytes", type=int, default=110_000_000)
    ap.add_argument("--compact-bundle", action="store_true", help="Also export <185 MiB 4-bit embedding-quantized bundle GGUFs")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    llama_dir = "/tmp/llama.cpp"
    quant_bin, quant_env = ensure_llama_cpp(llama_dir)

    merged_dir = f"/tmp/merged_{args.export_prefix}"
    n_merged = merge_mlx_lora_into_hf_base(args.base_hf_model, args.adapter_dir, merged_dir)

    f32_gguf = f"/tmp/{args.export_prefix}-F32.gguf"
    print(f"[GGUF] Converting {merged_dir} -> {f32_gguf} (--outtype f32 for lossless quantization) ...", flush=True)
    subprocess.check_call([
        sys.executable, f"{llama_dir}/convert_hf_to_gguf.py",
        merged_dir, "--outfile", f32_gguf, "--outtype", "f32",
    ])
    shutil.rmtree(merged_dir, ignore_errors=True)

    exports = []
    if args.compact_bundle:
        compact_specs = [
            ("Compact4Bit", ["--token-embedding-type", "q4_0", "--output-tensor-type", "q4_0", f32_gguf, "{out}", "Q4_K_M"]),
            ("Q4_0", ["--token-embedding-type", "q4_0", "--output-tensor-type", "q4_0", f32_gguf, "{out}", "Q4_0"]),
        ]
        for label, cmd_tmpl in compact_specs:
            out_fn = f"{args.export_prefix}-{label}.gguf"
            out_path = os.path.join(args.out_dir, out_fn)
            cmd = [quant_bin] + [ out_path if x == "{out}" else x for x in cmd_tmpl ]
            print(f"[Quantize-Compact] {' '.join(cmd)} ...", flush=True)
            subprocess.check_call(cmd, env=quant_env)
            with open(out_path, "rb") as gf:
                magic = gf.read(4)
            assert magic == b"GGUF", f"Bad GGUF header on {out_path}: {magic}"
            sz = os.path.getsize(out_path)
            assert args.min_bytes <= sz < 185 * 1024 * 1024, f"Compact GGUF size out of target (<185 MiB): {sz} B"
            digest = sha256_file(out_path)
            exports.append({
                "filename": out_fn,
                "quant": label,
                "bytes": sz,
                "mb": round(sz / 1e6, 2),
                "mib": round(sz / (1024 * 1024), 2),
                "sha256": digest,
            })
            print(f"[OK-Compact] {out_fn}: {sz:,} bytes ({sz/(1024*1024):.2f} MiB) | sha256={digest}", flush=True)
    else:
        # Try IQ4_XS + Q4_K_M first; if IQ4_XS rejects 640/896 non-256 block dim, automatically export Q4_0!
        desired_quants = ["IQ4_XS", "Q4_K_M"]
        for qtype in list(desired_quants):
            out_fn = f"{args.export_prefix}-{qtype}.gguf"
            out_path = os.path.join(args.out_dir, out_fn)
            print(f"[Quantize] {args.export_prefix} -> {qtype} ({out_path}) ...", flush=True)
            res = subprocess.run([quant_bin, f32_gguf, out_path, qtype], env=quant_env)
            if res.returncode != 0:
                if os.path.exists(out_path):
                    os.remove(out_path)
                if qtype == "IQ4_XS" and "Q4_0" not in desired_quants:
                    print(f"[Quantize] IQ4_XS unsupported for tensor block size; exporting ultra-compact Q4_0 instead...", flush=True)
                    desired_quants.append("Q4_0")
                    continue
                raise RuntimeError(f"llama-quantize failed for {qtype} with exit code {res.returncode}")

            with open(out_path, "rb") as gf:
                magic = gf.read(4)
            assert magic == b"GGUF", f"Bad GGUF header on {out_path}: {magic}"
            sz = os.path.getsize(out_path)
            assert sz >= args.min_bytes, f"Unexpectedly small GGUF ({sz} B < {args.min_bytes} B)"
            digest = sha256_file(out_path)
            exports.append({
                "filename": out_fn,
                "quant": qtype,
                "bytes": sz,
                "mb": round(sz / 1e6, 2),
                "mib": round(sz / (1024 * 1024), 2),
                "sha256": digest,
            })
            print(f"[OK] {out_fn}: {sz:,} bytes ({sz/1e6:.1f} MB) | sha256={digest}", flush=True)

    os.remove(f32_gguf)

    train_meta = {}
    tm_path = os.path.join(args.adapter_dir, "train_meta.json")
    if os.path.exists(tm_path):
        with open(tm_path, encoding="utf-8") as tmf:
            train_meta = json.load(tmf)

    manifest = {
        "model": args.export_prefix,
        "base_hf_model": args.base_hf_model,
        "merged_lora_layers": n_merged,
        "train_meta": train_meta,
        "exports": exports,
    }
    manifest_name = (
        f"{args.export_prefix}_compact_manifest.json"
        if args.compact_bundle
        else f"{args.export_prefix}_manifest.json"
    )
    manifest_path = os.path.join(args.out_dir, manifest_name)
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, ensure_ascii=False, indent=2)
    print(f"[COMPLETE] Exported all GGUFs & manifest -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
