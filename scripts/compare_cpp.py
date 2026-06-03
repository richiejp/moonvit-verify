#!/usr/bin/env python3
"""Compare REAL llama.cpp/ggml MoonViT taps (dumps/cpp/*.bin) against the PyTorch
reference taps (dumps/torch_reference_taps.npz). ggml stores [n_embd, n_tokens]
(ne0 fastest) -> reshape to [n_tokens, n_embd] to match the torch layout."""
import os, json
import numpy as np

D    = os.path.expanduser("~/c/moonvit-verify/dumps")
CPP  = os.path.join(D, "cpp")
ref  = dict(np.load(os.path.join(D, "torch_reference_taps.npz")))

def load_cpp(name):
    meta = json.load(open(os.path.join(CPP, name + ".json")))
    ne = meta["ne"]                       # [ne0, ne1, ne2, ne3]
    a  = np.fromfile(os.path.join(CPP, name + ".bin"), dtype=np.float32)
    n_embd, n_tok = ne[0], ne[1]
    return a.reshape(n_tok, n_embd)       # [tokens, embd] == torch layout

def stats(a, b):
    a, b = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
    mad = np.abs(a - b).max()
    aad = np.abs(a - b).mean()
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    return mad, aad, cos

order = ["00_conv", "00_patch+pos"] + [f"L{i:02d}" for i in range(27)] + ["final_ln", "merge"]
print("=== REAL llama.cpp ggml taps  vs  PyTorch reference  (max_abs | mean_abs | cosine) ===")
first = None
for k in order:
    rp = ref.get(k)
    cp_path = os.path.join(CPP, k + ".bin")
    if rp is None or not os.path.exists(cp_path):
        continue
    cp = load_cpp(k)
    if cp.shape != rp.shape:
        print(f"  {k:14s}  SHAPE  cpp{cp.shape} ref{rp.shape}")
        continue
    mad, aad, cos = stats(rp, cp)
    flag = ""
    if cos < 0.999 and first is None:
        first = k; flag = "  <-- first divergence"
    print(f"  {k:14s}  {mad:10.4f} | {aad:10.5f} | {cos:8.5f}{flag}")
print(f"\nfirst divergence (real C++ vs reference): {first}")
print("Compare this against the torch-emulated 'BOTH (=C++)' run in verify_run.log —")
print("if they match, the emulation faithfully modelled the compiled ggml graph.")
