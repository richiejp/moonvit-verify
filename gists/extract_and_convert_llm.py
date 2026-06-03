Python script to generate 4-Bit Quantize Base LLM

#!/usr/bin/env python3
"""
extract_and_convert_llm.py
==========================
Extracts the Qwen2.5-3B-Instruct LLM backbone from nvidia/LocateAnything-3B
and converts it to a Q4_K_M GGUF file for use with llama.cpp.

This script handles BOTH steps in one go:
  Step A — Extract language_model.* weights → standalone Qwen2.5 model directory
  Step B — Invoke llama.cpp's convert_hf_to_gguf.py, then llama-quantize

Usage
-----
# Clone llama.cpp somewhere first:
#   git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
#   cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j$(nproc)

python extract_and_convert_llm.py --model-dir ./LocateAnything-3B --llama-cpp . --output-dir ./output --quant Q4_K_M

Outputs
-------
  output/LocateAnything-3B-LLM-BF16.gguf    (intermediate BF16 base)
  output/LocateAnything-3B-LLM-Q4_K_M.gguf (final 4-bit quantized model)
"""

import argparse
import glob
import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


# ---------------------------------------------------------------------------
# Dependency helpers
# ---------------------------------------------------------------------------

def ensure_package(package_name: str, pip_name: str = None) -> None:
    """
    Ensure a Python package is importable. If not, try to install it via pip.

    This keeps the script runnable on local environments where optional
    converter dependencies are missing.
    """
    pip_name = pip_name or package_name
    if importlib.util.find_spec(package_name) is not None:
        return

    print(f"[preflight] Missing dependency: {package_name}")
    print(f"[preflight] Installing {pip_name} ...")
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", pip_name],
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"Could not install required package '{pip_name}'. "
            f"Install it manually with: pip install {pip_name}"
        ) from exc


# ---------------------------------------------------------------------------
# Step A: Extract LLM weights
# ---------------------------------------------------------------------------

def extract_llm(model_dir: str, llm_dir: str):
    """
    Reads all safetensors shards, keeps only language_model.* tensors,
    strips the prefix, and writes a single model.safetensors + config.json
    in Qwen2ForCausalLM format that convert_hf_to_gguf.py understands.
    """
    os.makedirs(llm_dir, exist_ok=True)

    print(f"  Reading config …")
    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
        full_cfg = json.load(f)

    # Pull out the text_config block and reframe it as a standalone Qwen2 config
    text_cfg = full_cfg.get("text_config", {})
    llm_cfg = dict(text_cfg)
    llm_cfg["model_type"] = "qwen2"
    llm_cfg["architectures"] = ["Qwen2ForCausalLM"]

    # Preserve BOS/EOS if present at top level
    for k in ("bos_token_id", "eos_token_id", "pad_token_id"):
        if k in full_cfg and k not in llm_cfg:
            llm_cfg[k] = full_cfg[k]

    # Preserve generation config-like field
    if "max_new_tokens" not in llm_cfg:
        llm_cfg["max_new_tokens"] = 8192

    with open(os.path.join(llm_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(llm_cfg, f, indent=2)
    print(f"  Wrote {llm_dir}/config.json  (model_type=qwen2)")

    # Copy tokenizer files
    tokenizer_files = [
        "tokenizer_config.json",
        "tokenizer.json",
        "vocab.json",
        "merges.txt",
        "added_tokens.json",
        "special_tokens_map.json",
        "generation_config.json",
    ]
    for fname in tokenizer_files:
        src = os.path.join(model_dir, fname)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(llm_dir, fname))
            print(f"  Copied {fname}")

    # Extract language_model.* tensors
    shards = sorted(glob.glob(os.path.join(model_dir, "model-*.safetensors")))
    if not shards:
        shards = [os.path.join(model_dir, "model.safetensors")]

    print(f"  Scanning {len(shards)} shard(s) for language_model.* tensors …")
    combined = {}
    prefix = "language_model."
    for shard in shards:
        tensors = load_file(shard)
        for k, v in tensors.items():
            if k.startswith(prefix):
                combined[k[len(prefix):]] = v

    if not combined:
        raise ValueError(
            "No language_model.* tensors found! "
            "Check --model-dir points to the full LocateAnything-3B download."
        )

    print(f"  Extracted {len(combined)} tensors → {llm_dir}/model.safetensors")
    save_file(combined, os.path.join(llm_dir, "model.safetensors"))


# ---------------------------------------------------------------------------
# Step B: Convert + Quantize
# ---------------------------------------------------------------------------

def convert_to_gguf(llm_dir: str, output_dir: str, llama_cpp_dir: str) -> str:
    """Run llama.cpp's convert_hf_to_gguf.py on the extracted LLM dir.

    Compatible with torch==2.1.2 by launching the converter through a small
    shim that adds missing unsigned dtype aliases before the script runs.

    Also ensures 'sentencepiece' is available, because the converter may import
    it while building tokenizer metadata.
    """
    convert_script = os.path.join(llama_cpp_dir, "convert_hf_to_gguf.py")
    if not os.path.exists(convert_script):
        raise FileNotFoundError(
            f"convert_hf_to_gguf.py not found at {convert_script}\n"
            "Make sure --llama-cpp points to the root of a cloned llama.cpp repo."
        )

    # Required by current llama.cpp tokenizer handling in many environments.
    ensure_package("sentencepiece", "sentencepiece")

    outfile = os.path.join(output_dir, "LocateAnything-3B-LLM-F16.gguf")

    shim_code = textwrap.dedent(
        r"""
        import runpy
        import sys

        # Torch 2.1.2 does not expose some unsigned dtype aliases used by newer
        # llama.cpp converter code. Add them if missing.
        try:
            import numpy as np
            import torch

            _aliases = {
                "uint16": np.uint16,
                "uint32": np.uint32,
                "uint64": np.uint64,
            }
            for _name, _dtype in _aliases.items():
                if not hasattr(torch, _name):
                    setattr(torch, _name, _dtype)
        except Exception:
            # If patching fails, let the converter run normally and fail loudly.
            pass

        _script = sys.argv[1]
        sys.argv = [_script] + sys.argv[2:]
        runpy.run_path(_script, run_name="__main__")
        """
    ).strip()

    cmd = [
        sys.executable,
        "-c",
        shim_code,
        convert_script,
        llm_dir,
        "--outtype",
        "f16",
        "--outfile",
        outfile,
    ]
    print(f"\n  Running: {' '.join(shlex.quote(x) for x in cmd)}")
    subprocess.run(cmd, check=True)
    print(f"  F16 GGUF written → {outfile}")
    return outfile


def quantize_gguf(f16_path: str, output_dir: str, llama_cpp_dir: str, quant: str) -> str:
    """Run llama-quantize on the F16 GGUF."""
    quantize_bin = None
    for candidate in [
        os.path.join(llama_cpp_dir, "build", "bin", "llama-quantize"),
        os.path.join(llama_cpp_dir, "build", "bin", "Release", "llama-quantize.exe"),
        os.path.join(llama_cpp_dir, "llama-quantize"),
    ]:
        if os.path.exists(candidate):
            quantize_bin = candidate
            break

    if quantize_bin is None:
        raise FileNotFoundError(
            "llama-quantize binary not found. "
            f"Build llama.cpp first: cd {llama_cpp_dir} && cmake -B build && cmake --build build -j"
        )

    q_outfile = os.path.join(output_dir, f"LocateAnything-3B-LLM-{quant}.gguf")
    cmd = [quantize_bin, f16_path, q_outfile, quant]
    print(f"\n  Running: {' '.join(shlex.quote(x) for x in cmd)}")
    subprocess.run(cmd, check=True)
    print(f"  Quantized GGUF written → {q_outfile}")
    return q_outfile


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Extract LLM from LocateAnything-3B and convert to Q4_K_M GGUF"
    )
    ap.add_argument(
        "--model-dir",
        required=True,
        help="Path to downloaded nvidia/LocateAnything-3B",
    )
    ap.add_argument(
        "--llama-cpp",
        required=True,
        help="Path to the root of a built llama.cpp repo",
    )
    ap.add_argument(
        "--output-dir",
        default="./output",
        help="Directory to write GGUF output files",
    )
    ap.add_argument(
        "--quant",
        default="Q4_K_M",
        choices=["Q4_K_M", "Q4_K_S", "Q5_K_M", "Q6_K", "Q8_0"],
        help="Quantization type for the final LLM GGUF",
    )
    ap.add_argument(
        "--skip-extract",
        action="store_true",
        help="Skip extraction if ./output/LocateAnything-3B-LLM already exists",
    )
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    llm_dir = os.path.join(args.output_dir, "LocateAnything-3B-LLM")

    # ---- A: Extract ----
    if args.skip_extract and os.path.exists(os.path.join(llm_dir, "model.safetensors")):
        print(f"[A] Skipping extraction (--skip-extract); using {llm_dir}")
    else:
        print(f"[A] Extracting LLM weights from {args.model_dir} → {llm_dir}")
        extract_llm(args.model_dir, llm_dir)

    # ---- B: Convert to GGUF ----
    print(f"\n[B] Converting extracted LLM to F16 GGUF …")
    f16_path = convert_to_gguf(llm_dir, args.output_dir, args.llama_cpp)

    # ---- C: Quantize ----
    print(f"\n[C] Quantizing F16 GGUF → {args.quant} …")
    final_path = quantize_gguf(f16_path, args.output_dir, args.llama_cpp, args.quant)

    print(f"\n✓  All done!")
    print(f"\n   LLM GGUF  : {final_path}")
    print(f"   mmproj    : (run convert_moonvit_to_gguf.py to generate)")
    print(f"\n   Usage after building llama.cpp with moonvit.cpp patch:")
    print(f"   ./llama-mtmd-cli \\")
    print(f"       -m  {final_path} \\")
    print(f"       --mmproj mmproj-LocateAnything-3B-BF16.gguf \\")
    print(f"       --image  /path/to/image.jpg \\")
    print(f"       -p 'Detect all objects in this image.'")


if __name__ == "__main__":
    main()
