# MoonViT (LocateAnything-3B) vision-tower verification

Layer-by-layer numeric verification of the **MoonViT-SO-400M** vision encoder used in
[nvidia/LocateAnything-3B](https://huggingface.co/nvidia/LocateAnything-3B), comparing the
PyTorch reference (`modeling_vit.py`) against the WIP llama.cpp/mtmd integration from
[ggml-org/llama.cpp#24020](https://github.com/ggml-org/llama.cpp/issues/24020).

It pinpoints why spatial grounding collapses to `<box><0><0><1000><1000></box>`: **three
independent bugs in the vision encoder**, each of which independently decorrelates the
output vision tokens from the reference.

## Findings

| # | bug | evidence (cosine vs reference) | fix |
|---|-----|--------------------------------|-----|
| 1 | `ggml_conv_2d` output is `[OW,OH,OC]`, not `[OC,OW,OH]`; patch-embed reshape scrambles channels with positions | conv tap **0.44** | `ggml_permute(...,1,2,0,3)` before reshape → **1.0000** |
| 2 | 2D RoPE uses `build_rope_2d` (sectioned: half row / half col); MoonViT needs interleaved adjacent-pair alternating-axis | `merge` **0.152** | apply rotation with host cos/sin (`real`/`imag` of reference `freqs_cis`) |
| 3 | positional embedding flat-slices the `64×64` table instead of **bicubic-interpolating** it to the patch grid | `merge` **0.371** | interpolate `64×64` grid → `(grid_h, grid_w)` |

- All three together (= current C++): `merge` cosine **0.114**.
- All fixes applied: `merge` cosine **1.0000** (max-abs ~1e-4 at every layer).
- `pos_row`/`pos_col` are filled **correctly** — that issue hypothesis is a red herring.
- Separate issues: the 252-vs-256 token count is a preprocessing mismatch; LayerNorm `eps`
  is `1e-6` in C++ vs `1e-5` in the reference.

Full write-up: `issue_comment.md`.

## Layout

```
flake.nix / flake.lock     CPU torch 2.11 + transformers 5.5 dev shell
scripts/
  verify_vision.py         reference vs injected-C++ ops, per-layer diff + the FIXED config
  convert_moonvit_to_gguf.py   MoonViT + Eagle MLP -> F32 mmproj GGUF
  compare_cpp.py           real ggml taps (dumps/cpp) vs reference taps
llama-cpp/
  integration.patch        the full reconstruction vs base commit (see BASE_COMMIT.txt)
  moonvit.cpp              readable copy of the encoder graph (incl. conv-permute fix + taps)
  moonvit-dump.cpp         standalone tap-dump harness
  BASE_COMMIT.txt          ggml-org/llama.cpp f8d4abae8 (build 8540)
dumps/*.log                result logs (the big .bin/.npz tensors are gitignored)
gists/                     the WIP integration as published in the issue
```

## Reproduce

```sh
nix develop
python scripts/... # download model, convert GGUF, run verify_vision.py
# apply llama-cpp/integration.patch onto a checkout at BASE_COMMIT, build CPU-only,
# then: MOONVIT_DUMP_DIR=dumps/cpp ./moonvit-dump mmproj.gguf dumps/pixels_hwc_f32.bin 448 448
python scripts/compare_cpp.py
```

Model weights (`model/`, ~7.7 GB) and the converted GGUF (`gguf/`) are not committed;
re-download/convert with the scripts.
