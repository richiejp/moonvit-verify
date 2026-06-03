I did a layer-by-layer numeric verification of the MoonViT vision tower (PyTorch reference `modeling_vit.py` vs the ggml graph reconstructed from your gists), and it pins down why the boxes collapse to `<0><0><1000><1000>`. **The spatial collapse is entirely in the vision encoder, and it's three independent bugs — not the `pos_row`/`pos_col` fill** (that part is actually correct).

## Method

Two cross-checks, both on a 448×448 image (32×32 patches → 256 tokens), CPU/F32 for determinism:

1. **Reference-exact (weights only):** take the real `MoonVitPretrainedModel`, inject each suspect op's ggml behaviour one at a time, and diff every block output. No GGUF/converter involved, so the weights are identical and any divergence is purely algorithmic.
2. **Real compiled binary:** reconstruct the integration from the gists onto `f8d4abae8`, add a `tap:*` dump after `ggml_backend_sched_graph_compute`, feed the *identical* normalized pixels via `clip_encode_float_image`, and diff the real ggml taps against the reference.

The final merged vision tokens that go to the LLM end up at **cosine ≈ 0.11 vs the reference** — i.e. essentially decorrelated, which is exactly why grounding degenerates to the whole image.

## The three bugs

### 1. Patch-embed conv output layout (`moonvit.cpp`)
`ggml_conv_2d` returns `ne = [OW, OH, OC, N]` (grid_w, grid_h, hidden), **not** `[OC, OW, OH, N]`. The "F2" fix flattens it directly to `[hidden, n_patches]`, which interleaves channels with spatial positions. The conv tap alone is already at **cosine 0.44**. Adding the missing permute fixes it exactly:

```cpp
// ggml_conv_2d output is [grid_w, grid_h, hidden, 1]
patches = ggml_cont(ctx0, ggml_permute(ctx0, patches, 1, 2, 0, 3)); // -> [hidden, grid_w, grid_h, 1]
patches = ggml_reshape_2d(ctx0, patches, hidden_size, n_patches);    // patch idx = gh*grid_w + gw
```
→ conv tap **cosine 0.44 → 1.00000** (max-abs 0.0).

### 2. 2D RoPE uses the wrong primitive (`build_rope_2d`) — the main grounding bug
`build_rope_2d(pos_row, pos_col, …, false)` is *sectioned*: dims 0–35 are rotated by the row position, dims 36–71 by the column position. MoonViT's `apply_rope`/`Rope2DPosEmb` is *interleaved*: adjacent pairs alternate axis across all 72 dims (even pairs → column freq, odd pairs → row freq). The frequency sets are identical but the dim→axis mapping is completely different, so `build_rope_2d` structurally cannot reproduce it. Injecting the sectioned rope into the reference (everything else exact) gives:

| tap | cosine vs reference |
|---|---|
| `00_patch+pos` | 1.0000 |
| `L00` | 0.994 |
| `final_ln` / `merge` | **0.152** |

A drop-in fix that reproduces the reference to cosine 1.0000 is to apply the rotation with host-precomputed cos/sin (= `real`/`imag` of the reference `freqs_cis`) over adjacent pairs, instead of `build_rope_2d`. Note `pos_row`/`pos_col` are filled **correctly** — that hypothesis from the issue is a red herring.

### 3. Positional embedding is flat-sliced instead of interpolated (`moonvit.cpp`)
The reference `Learnable2DInterpPosEmb` **bicubic-interpolates** the learnable `64×64×dim` grid to the actual patch grid. The graph instead takes the first `n_patches` rows of the `[hidden, 4096]` table. Injecting the flat-slice (everything else exact):

| tap | cosine vs reference |
|---|---|
| `00_patch+pos` | **0.606** |
| `final_ln` / `merge` | **0.371** |

(For grids >4096 patches the current code also silently zeroes the pos-emb via the `else` branch.) Fix: interpolate the `64×64` grid to `(grid_h, grid_w)` before adding.

## Putting it together

| config (vs reference) | `merge` cosine |
|---|---|
| flat-slice pos-emb only | 0.371 |
| sectioned rope only | 0.152 |
| **all three (= current C++)** | **0.114** |
| **all fixes applied** | **1.0000** (max-abs ~1e-4 at every layer) |

And the real compiled binary, once bug #1 is fixed, matches the injected-emulation at **every** layer (`merge` cosine 0.1128 vs 0.114), confirming the emulation faithfully models the ggml graph and that bugs #2/#3 are present in the real binary exactly as diagnosed.

## Separately

- **252 vs 256 tokens** is a preprocessing mismatch, independent of the math above: the reference processor caps at 4096 patches then pads each side up to a multiple of `patch_size * merge = 28`. llama.cpp's resize/letterbox needs to match that to land on the right grid.
- Minor: `moonvit.cpp` uses LayerNorm `eps = 1e-6`, but the reference `nn.LayerNorm` default is `1e-5`.

Happy to share the verification harness (flake + scripts: reference run, ggml-tap dump, comparison) if useful.
