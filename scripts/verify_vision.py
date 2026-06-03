#!/usr/bin/env python3
"""
Layer-by-layer verification of the MoonViT vision tower used in
nvidia/LocateAnything-3B, comparing the PyTorch *reference* (modeling_vit.py)
against the *llama.cpp / ggml* algorithm reconstructed from the WIP integration
in issue ggml-org/llama.cpp#24020.

Strategy
--------
The C++ `moonvit.cpp` graph differs from the reference in exactly a few ops
(everything else — conv patch-embed, LayerNorm, QKV, attention, FFN, patch
merge — is mathematically identical, verified by reading both sources). So we
take the *real* reference model and inject the C++ behaviour for the suspect
ops, one at a time, and measure where the per-layer activations diverge:

  * RoPE:    reference = interleaved/alternating-axis adjacent-pair complex rope.
             ggml      = `build_rope_2d` -> first 36 dims rotated by row pos,
                         last 36 dims by col pos (ggml NORMAL mode, adjacent pairs).
  * Pos-emb: reference = bicubic interpolation of the 64x64 learnable grid to the
             actual patch grid.
             ggml      = flat slice of the first n_patches rows of the 4096-row table.

We run 4 configs: reference (ground truth), rope-only, posemb-only, both(=C++).
For each we hook every encoder block and the final LN, then diff vs reference.
"""
import os, sys, json, math
import numpy as np
import torch
import torch.nn.functional as F

MODEL_DIR = os.path.expanduser("~/c/moonvit-verify/model")
IMG_PATH  = os.path.expanduser("~/c/moonvit-verify/sample.jpg")
OUT_DIR   = os.path.expanduser("~/c/moonvit-verify/dumps")
os.makedirs(OUT_DIR, exist_ok=True)
torch.manual_seed(0)

# ---- shim possibly-missing transformers symbols used by the remote code ----
import transformers.utils as _tu
if not hasattr(_tu, "is_flash_attn_2_available"):
    _tu.is_flash_attn_2_available = lambda *a, **k: False
sys.path.insert(0, MODEL_DIR)
import modeling_vit as mv  # the reference MoonViT implementation

ROPE_BASE = 10000.0  # Rope2DPosEmb theta_base default; ggml build_rope_2d freq_base

# ---------------------------------------------------------------------------
# 1. Preprocess the image exactly like the reference image processor.
# ---------------------------------------------------------------------------
def preprocess(img_path, patch=14, merge=2, in_token_limit=4096, force_size=(448, 448)):
    from PIL import Image
    img = Image.open(img_path).convert("RGB")
    if force_size is not None:                     # match issue repro: 448x448 -> 256 tokens
        img = img.resize(force_size, Image.Resampling.BICUBIC)
    w, h = img.size
    if (w // patch) * (h // patch) > in_token_limit:
        s = math.sqrt(in_token_limit / ((w // patch) * (h // patch)))
        img = img.resize((int(w * s), int(h * s)), Image.Resampling.BICUBIC)
    nw, nh = img.size
    pw, ph = merge * patch, merge * patch
    tw, th = math.ceil(nw / pw) * pw, math.ceil(nh / ph) * ph
    if (tw, th) != (nw, nh):
        img = img.resize((tw, th), Image.Resampling.BICUBIC)
    arr = np.asarray(img).astype(np.float32) / 255.0     # (H,W,3) 0..1
    t = torch.from_numpy(arr).permute(2, 0, 1)           # (3,H,W)
    t = (t - 0.5) / 0.5                                   # normalize mean=std=0.5
    C, H, W = t.shape
    gh, gw = H // patch, W // patch
    patches = t.reshape(C, gh, patch, gw, patch).permute(1, 3, 0, 2, 4)
    patches = patches.contiguous().view(-1, C, patch, patch)   # (L,3,14,14)
    return patches.float(), (gh, gw), t.float()                # t: (3,H,W) full normalized image

# ---------------------------------------------------------------------------
# 2. ggml replacements (the C++ behaviour)
# ---------------------------------------------------------------------------
def ggml_rope_normal(x, pos, base):
    """ggml NORMAL-mode rope on the last dim: adjacent pairs (2j,2j+1),
    theta_j = pos * base^(-2j/n).  x:(L,heads,n)  pos:(L,)"""
    L, Hh, n = x.shape
    j = torch.arange(n // 2, dtype=torch.float32)
    freq = base ** (-2.0 * j / n)                      # (n/2,)
    theta = pos.float()[:, None, None] * freq[None, None, :]   # (L,1,n/2)
    cos, sin = torch.cos(theta), torch.sin(theta)
    x0, x1 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x0 * cos - x1 * sin
    out[..., 1::2] = x0 * sin + x1 * cos
    return out

def ggml_build_rope_2d(x, pos_row, pos_col, base):
    """build_rope_2d(interleave=false): first half<-row, second half<-col."""
    n = x.shape[-1]; h = n // 2
    first  = ggml_rope_normal(x[..., :h], pos_row, base)
    second = ggml_rope_normal(x[..., h:], pos_col, base)
    return torch.cat([first, second], dim=-1)

def correct_rope_real(x, cos, sin):
    """FIX: reference rope written with real arithmetic + host cos/sin (ggml-portable).
    cos,sin: (L, head_dim/2). x:(L,heads,head_dim). Rotates adjacent pairs (2j,2j+1)
    by the per-pair angle in cos/sin -> exactly matches modeling_vit.apply_rope, but
    expressible with ggml mul/add/view (no view_as_complex)."""
    c = cos[:, None, :]; s = sin[:, None, :]
    x0, x1 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x0 * c - x1 * s
    out[..., 1::2] = x0 * s + x1 * c
    return out

# globals consumed by the patched apply_rope (single image -> fine)
# rope_mode: 'ref' (ground truth) | 'ggml' (buggy C++) | 'fixed' (proposed fix)
_EMU = {"pos_row": None, "pos_col": None, "rope_mode": "ref",
        "flat_posemb": False, "cos": None, "sin": None}

def patched_apply_rope(xq, xk, freqs_cis):
    m = _EMU["rope_mode"]
    if m == "ggml":
        pr, pc = _EMU["pos_row"], _EMU["pos_col"]
        return (ggml_build_rope_2d(xq, pr, pc, ROPE_BASE).type_as(xq),
                ggml_build_rope_2d(xk, pr, pc, ROPE_BASE).type_as(xk))
    if m == "fixed":
        c, s = _EMU["cos"], _EMU["sin"]
        return (correct_rope_real(xq, c, s).type_as(xq),
                correct_rope_real(xk, c, s).type_as(xk))
    return mv._ref_apply_rope(xq, xk, freqs_cis)

def make_patched_posemb(orig_forward):
    def fwd(self, x, grid_hws):
        if _EMU["flat_posemb"]:
            # C++ behaviour: flat-slice first L rows of the (H*W, dim) table;
            # if L exceeds the table (4096), C++ falls back to zeros (no pos-emb).
            flat = self.weight.reshape(-1, self.weight.shape[-1])   # (4096, dim)
            if x.shape[0] <= flat.shape[0]:
                return x + flat[: x.shape[0]]
            return x  # n_patches > 4096 -> C++ adds zero pos-emb
        return orig_forward(self, x, grid_hws)
    return fwd

# ---------------------------------------------------------------------------
# 3. Build model + load weights
# ---------------------------------------------------------------------------
def build_model():
    cfg = json.load(open(os.path.join(MODEL_DIR, "config.json")))
    vc = cfg["vision_config"]
    mcfg = mv.MoonViTConfig(
        patch_size=vc.get("patch_size", 14),
        init_pos_emb_height=vc.get("init_pos_emb_height", 64),
        init_pos_emb_width=vc.get("init_pos_emb_width", 64),
        num_attention_heads=vc.get("num_attention_heads", 16),
        num_hidden_layers=vc.get("num_hidden_layers", 27),
        hidden_size=vc.get("hidden_size", 1152),
        intermediate_size=vc.get("intermediate_size", 4304),
        merge_kernel_size=tuple(vc.get("merge_kernel_size", (2, 2))),
    )
    mcfg._attn_implementation = "eager"
    model = mv.MoonVitPretrainedModel(mcfg)
    # load vision weights from safetensors shards
    from safetensors import safe_open
    idx = json.load(open(os.path.join(MODEL_DIR, "model.safetensors.index.json")))["weight_map"]
    want = {k: v for k, v in idx.items() if k.startswith("vision_model.")}
    shards = {}
    for k, sh in want.items():
        shards.setdefault(sh, []).append(k)
    sd = {}
    for sh, keys in shards.items():
        with safe_open(os.path.join(MODEL_DIR, sh), framework="pt") as f:
            for k in keys:
                sd[k[len("vision_model."):]] = f.get_tensor(k).float()
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [m for m in missing if "freqs_cis" not in m]
    assert not missing, f"missing weights: {missing[:8]}"
    assert not unexpected, f"unexpected: {unexpected[:8]}"
    return model.eval().float()

# ---------------------------------------------------------------------------
# 4. Run a config and capture per-block activations
# ---------------------------------------------------------------------------
def run(model, pixel_values, grid_hw, rope_mode, flat_posemb):
    gh, gw = grid_hw
    pr = torch.arange(gh).repeat_interleave(gw)   # row index per patch (row-major)
    pc = torch.arange(gw).repeat(gh)              # col index per patch
    grid_t = torch.tensor([[gh, gw]])
    # host-precomputed cos/sin for the 'fixed' rope (= real/imag of reference freqs_cis)
    fc = model.encoder.rope_2d.get_freqs_cis(grid_t)   # (L, head_dim/2) complex
    _EMU.update(pos_row=pr, pos_col=pc, rope_mode=rope_mode, flat_posemb=flat_posemb,
                cos=fc.real.float(), sin=fc.imag.float())
    taps = {}
    hooks = []
    hooks.append(model.patch_embed.register_forward_hook(
        lambda m, i, o: taps.__setitem__("00_patch+pos", o.detach().clone())))
    for li, blk in enumerate(model.encoder.blocks):
        hooks.append(blk.register_forward_hook(
            (lambda idx: lambda m, i, o: taps.__setitem__(f"L{idx:02d}", o.detach().clone()))(li)))
    hooks.append(model.encoder.final_layernorm.register_forward_hook(
        lambda m, i, o: taps.__setitem__("final_ln", o.detach().clone())))
    with torch.no_grad():
        merged = model(pixel_values, grid_t)     # returns list per image
    taps["merge"] = merged[0].detach().clone()
    for h in hooks:
        h.remove()
    return taps

def cmp(a, b):
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    mad = (a - b).abs().max().item()
    aad = (a - b).abs().mean().item()
    cos = F.cosine_similarity(a, b, dim=0).item()
    return mad, aad, cos

def main():
    pv, grid, full = preprocess(IMG_PATH)
    gh, gw = grid
    L = gh * gw
    # dump HWC-interleaved normalized pixels for the C++ clip_encode_float_image harness
    H, W = full.shape[1], full.shape[2]
    full.permute(1, 2, 0).contiguous().numpy().astype(np.float32).tofile(
        os.path.join(OUT_DIR, "pixels_hwc_f32.bin"))
    json.dump({"H": H, "W": W, "grid": [gh, gw]},
              open(os.path.join(OUT_DIR, "pixels_meta.json"), "w"))
    print(f"image grid = {gh} x {gw} = {L} patches; merged tokens = {(gh//2)*(gw//2)} "
          f"(merge 2x2); reference token count = {(gh//2)*(gw//2)}")
    model = build_model()
    mv._ref_apply_rope = mv.apply_rope          # stash original
    mv.apply_rope = patched_apply_rope          # install switch
    pe = mv.Learnable2DInterpPosEmb
    pe._orig_forward = pe.forward
    pe.forward = make_patched_posemb(pe._orig_forward)

    ref   = run(model, pv, grid, rope_mode="ref",   flat_posemb=False)
    rope  = run(model, pv, grid, rope_mode="ggml",  flat_posemb=False)
    posem = run(model, pv, grid, rope_mode="ref",   flat_posemb=True)
    both  = run(model, pv, grid, rope_mode="ggml",  flat_posemb=True)
    fixed = run(model, pv, grid, rope_mode="fixed", flat_posemb=False)  # FIX: correct rope + interp pos-emb

    order = ["00_patch+pos"] + [f"L{i:02d}" for i in range(len(model.encoder.blocks))] + ["final_ln", "merge"]
    def table(name, d):
        print(f"\n=== {name} vs reference  (max_abs | mean_abs | cosine) ===")
        first = None
        for k in order:
            if k not in d or k not in ref:
                continue
            mad, aad, cos = cmp(ref[k], d[k])
            flag = ""
            if cos < 0.999 and first is None:
                first = k; flag = "  <-- first divergence"
            print(f"  {k:14s}  {mad:10.4f} | {aad:10.5f} | {cos:8.5f}{flag}")
        return first

    f1 = table("posemb-only (C++ flat-slice pos-emb)", posem)
    f2 = table("rope-only (C++ sectioned build_rope_2d)", rope)
    f3 = table("BOTH (= full C++ vision graph)", both)
    f4 = table("FIXED (correct interleaved rope + interp pos-emb)", fixed)
    print("\nSUMMARY")
    print(f"  pos-emb flat-slice first diverges at: {f1}")
    print(f"  ggml sectioned rope first diverges at: {f2}")
    print(f"  combined (C++) first diverges at:      {f3}")
    print(f"  FIXED first diverges at:               {f4}  (None => matches reference)")
    # reference conv-only (patch embed, no positional embedding) to isolate the
    # conv layout when comparing against the C++ "00_conv" tap.
    with torch.no_grad():
        conv_only = model.patch_embed.proj(pv).view(pv.shape[0], -1)  # (L, hidden)
    ref["00_conv"] = conv_only
    # save reference taps for any later real-llama.cpp comparison
    np.savez(os.path.join(OUT_DIR, "torch_reference_taps.npz"),
             **{k: v.numpy() for k, v in ref.items()})
    print(f"\nsaved reference taps -> {OUT_DIR}/torch_reference_taps.npz")

if __name__ == "__main__":
    main()
