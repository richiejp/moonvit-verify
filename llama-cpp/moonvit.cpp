
/*
 * moonvit.cpp  —  MoonViT-SO-400M vision encoder for llama.cpp 
 * =========================================================================
 * Implements the ggml computation graph for the MoonViT encoder used in
 * nvidia/LocateAnything-3B (Eagle VLM family).
 *
 * FIXES applied:
 *
 *  F1 – conv_2d reshape REVERTED: [patch,patch,3,D] is correct for ggml.
 *       ggml_conv_2d kernel layout is ne=[KW,KH,IC,OC] (col-major of row-major
 *       [OC,IC,KH,KW]), so ne[2]=IC=3 must equal inp_raw ne[2]=3.  ✓
 *
 *  F2 – post-conv_2d reshape FIXED: conv_2d output is [OC,OW,OH,N] =
 *       [hidden_size, grid_w, grid_h, 1].  Flatten directly to
 *       [hidden_size, n_patches] without any permute.
 *
 *  F3 – 2D RoPE FIXED: replaced custom apply_rope_2d with
 *       clip_graph::build_rope_2d(). pos_ids split into pos_row + pos_col.
 *
 *  F4 – Patch merge FIXED: replaced hand-rolled reshape with
 *       clip_graph::build_patch_merge_permute(cur, merge_k).
 *
 *  F5 – BF16 CUDA fix: ALL weight tensors loaded from ctx_data are cast to
 *       F32 via moonvit_get_f32(). CUDA elementwise ops (ggml_add, ggml_mul)
 *       and ggml_conv_2d (im2col) assert F16/F32 only — BF16 crashes them.
 *       ggml_mul_mat handles BF16 natively so matmul weights are safe either
 *       way, but we cast everything for safety and consistency.
 */

// NOTE: This file is #include-d directly by clip.cpp (tools/mtmd/clip.cpp).

// Layer-by-layer verification tap: when MOONVIT_DUMP_DIR is set, name the tensor
// "tap:<name>" and keep it alive so clip_image_batch_encode can read it back and
// dump it after compute (see the tap-dump loop in clip.cpp).
static void moonvit_tap(ggml_cgraph * gf, ggml_tensor * t, const char * name) {
    if (std::getenv("MOONVIT_DUMP_DIR") == nullptr) return;
    char buf[64];
    snprintf(buf, sizeof(buf), "tap:%s", name);
    ggml_set_name(t, buf);
    ggml_set_output(t);                 // keep buffer alive for read-back after compute
    ggml_build_forward_expand(gf, t);
}

// ─────────────────────────────────────────────────────────────────────────────
// Tensor lookup helpers.
//
// moonvit_get_raw  — raw pointer from ctx_data, type unchanged.
// moonvit_get_f32  — lookup + cast to F32 in the compute graph ctx (ctx0).
//
// Use moonvit_get_f32 for every weight that flows into an elementwise op
// (ggml_add, ggml_mul) or conv (ggml_conv_2d), because CUDA kernels for
// those ops assert src type == F16 or F32, which fails for BF16 mmproj files.
// ─────────────────────────────────────────────────────────────────────────────
static ggml_tensor * moonvit_get_raw(ggml_context * ctx_data, const char * name) {
    ggml_tensor * t = ggml_get_tensor(ctx_data, name);
    GGML_ASSERT(t != nullptr && "MoonViT: required tensor not found — check mmproj tensor names");
    return t;
}

static ggml_tensor * moonvit_get_f32(
        ggml_context * ctx0,
        ggml_context * ctx_data,
        const char   * name) {
    ggml_tensor * t = moonvit_get_raw(ctx_data, name);
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16) {
        t = ggml_cast(ctx0, t, GGML_TYPE_F32);
    }
    return t;
}

// ─────────────────────────────────────────────────────────────────────────────
// Safe matmul helper — ggml_mul_mat handles BF16 natively on CUDA.
// ─────────────────────────────────────────────────────────────────────────────
static ggml_tensor * moonvit_build_mm(
    ggml_context * ctx,
    ggml_tensor  * w,
    ggml_tensor  * x
) {
    GGML_ASSERT(w != nullptr);
    GGML_ASSERT(x != nullptr);

    if (w->ne[0] == x->ne[0]) {
        return ggml_mul_mat(ctx, w, x);
    }
    if (w->ne[1] == x->ne[0]) {
        return ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, w)), x);
    }

    GGML_ASSERT(false && "MoonViT: incompatible shapes for ggml_mul_mat");
    return nullptr;
}

// ─────────────────────────────────────────────────────────────────────────────
// Single MoonVitEncoderLayer
// ─────────────────────────────────────────────────────────────────────────────
static ggml_tensor * moonvit_encoder_layer(
    ggml_context       * ctx,
    ggml_context       * ctx_data,
    ggml_tensor        * hidden,     // [hidden_size, n_patches]
    ggml_tensor        * pos_row,    // [n_patches]  — row index per patch
    ggml_tensor        * pos_col,    // [n_patches]  — col index per patch
    int                  blk,
    int                  n_heads,
    int                  hidden_size,
    float                rope_theta,
    clip_graph         * graph
) {
    const int head_dim  = hidden_size / n_heads;
    const int n_patches = (int) hidden->ne[1];

    // Helper: load weight as F32 (safe for CUDA elementwise / matmul)
    auto W = [&](const char * suffix) -> ggml_tensor * {
        char buf[64];
        snprintf(buf, sizeof(buf), "v.blk.%d.%s", blk, suffix);
        return moonvit_get_f32(ctx, ctx_data, buf);
    };
    // For matmul weights we can also use F32 (safe either way)
    auto MM = [&](const char * suffix) -> ggml_tensor * {
        char buf[64];
        snprintf(buf, sizeof(buf), "v.blk.%d.%s", blk, suffix);
        return moonvit_get_raw(ctx_data, buf);  // mul_mat handles BF16 natively
    };

    // ── Pre-attention LayerNorm ──
    ggml_tensor * normed = ggml_norm(ctx, hidden, 1e-6f);
    normed = ggml_add(ctx, ggml_mul(ctx, normed, W("ln1.weight")), W("ln1.bias"));

    // ── QKV projection ──
    ggml_tensor * xq = ggml_add(ctx, moonvit_build_mm(ctx, MM("attn_q.weight"), normed), W("attn_q.bias"));
    ggml_tensor * xk = ggml_add(ctx, moonvit_build_mm(ctx, MM("attn_k.weight"), normed), W("attn_k.bias"));
    ggml_tensor * xv = ggml_add(ctx, moonvit_build_mm(ctx, MM("attn_v.weight"), normed), W("attn_v.bias"));

    // Reshape to [head_dim, n_heads, n_patches] for RoPE
    xq = ggml_cont(ctx, ggml_reshape_3d(ctx, xq, head_dim, n_heads, n_patches));
    xk = ggml_cont(ctx, ggml_reshape_3d(ctx, xk, head_dim, n_heads, n_patches));
    xv = ggml_cont(ctx, ggml_reshape_3d(ctx, xv, head_dim, n_heads, n_patches));

    // ── 2D RoPE via the shared clip_graph helper ──
    xq = graph->build_rope_2d(ctx, xq, pos_row, pos_col, rope_theta, false);
    xk = graph->build_rope_2d(ctx, xk, pos_row, pos_col, rope_theta, false);

    // ── Scaled dot-product attention ──
    const float scale = 1.0f / sqrtf((float) head_dim);

    ggml_tensor * q = ggml_permute(ctx, xq, 0, 2, 1, 3);
    ggml_tensor * k = ggml_permute(ctx, xk, 0, 2, 1, 3);

    ggml_tensor * v = ggml_permute(ctx, xv, 1, 2, 0, 3);
    v = ggml_cont(ctx, v);

    ggml_tensor * kq = ggml_mul_mat(ctx, k, q);
    kq = ggml_soft_max_ext(ctx, kq, nullptr, scale, 0.0f);

    ggml_tensor * attn_out = ggml_mul_mat(ctx, v, kq);
    attn_out = ggml_permute(ctx, attn_out, 0, 2, 1, 3);
    attn_out = ggml_cont_2d(ctx, attn_out,
                            attn_out->ne[0] * attn_out->ne[1],
                            attn_out->ne[2] * attn_out->ne[3]);

    // ── Output projection ──
    attn_out = ggml_add(ctx, moonvit_build_mm(ctx, MM("attn_out.weight"), attn_out), W("attn_out.bias"));
    hidden = ggml_add(ctx, hidden, attn_out);

    // ── Pre-FFN LayerNorm ──
    ggml_tensor * normed2 = ggml_norm(ctx, hidden, 1e-6f);
    normed2 = ggml_add(ctx, ggml_mul(ctx, normed2, W("ln2.weight")), W("ln2.bias"));

    // ── FFN (up → gelu → down) ──
    ggml_tensor * ffn = ggml_add(ctx, moonvit_build_mm(ctx, MM("ffn_up.weight"),   normed2), W("ffn_up.bias"));
    ffn = ggml_gelu(ctx, ffn);
    ffn = ggml_add(ctx, moonvit_build_mm(ctx, MM("ffn_down.weight"), ffn), W("ffn_down.bias"));

    hidden = ggml_add(ctx, hidden, ffn);
    return hidden;
}

// ─────────────────────────────────────────────────────────────────────────────
// Constructor & Graph Builder
// ─────────────────────────────────────────────────────────────────────────────
clip_graph_moonvit::clip_graph_moonvit(clip_ctx * ctx, const clip_image_f32 & img)
    : clip_graph(ctx, img), ctx_data(ctx->ctx_data.get()) {}

ggml_cgraph * clip_graph_moonvit::build() {
    const auto & hp       = model.hparams;
    const int hidden_size = hp.n_embd;
    const int n_heads     = hp.n_head;
    const int n_layers    = hp.n_layer;
    const int patch_size_ = hp.patch_size;
    const int merge_k     = hp.n_merge;
    const float rope_th   = hp.rope_theta;

    const int img_h     = img.ny;
    const int img_w     = img.nx;
    const int grid_h    = img_h / patch_size_;
    const int grid_w    = img_w / patch_size_;
    const int n_patches = grid_h * grid_w;

    // Shorthand: lookup + cast to F32 for elementwise ops
    auto GF = [&](const char * name) -> ggml_tensor * {
        return moonvit_get_f32(ctx0, ctx_data, name);
    };

    // inp_raw: [img_w, img_h, 3]   (ggml col-major)
    ggml_tensor * inp_raw = build_inp_raw();

    // ─────────────────────────────────────────────────────────────────────────
    // Patch embedding via ggml_conv_2d
    //
    // ggml_conv_2d kernel ne layout: [KW, KH, IC, OC]
    //   = [patch_size, patch_size, 3, hidden_size]
    //
    // Converter stores pe_w as numpy shape (588=3*14*14, 1152):
    //   GGML raw: ne[0]=1152, ne[1]=588
    // Transpose → ne=[588, 1152], reshape → [14, 14, 3, 1152]
    //
    // conv_2d output: [OC, OW, OH, N] = [hidden_size, grid_w, grid_h, 1]
    // Flatten directly to [hidden_size, n_patches]  (FIX F2)
    // ─────────────────────────────────────────────────────────────────────────

    // Get raw for reshape/transpose, then cast to F32 for conv (FIX F5)
    ggml_tensor * pe_w_raw = moonvit_get_raw(ctx_data, "v.patch_embd.weight");
    ggml_tensor * pe_b     = GF("v.patch_embd.bias");

    ggml_tensor * conv_w = ggml_cont(ctx0, ggml_transpose(ctx0, pe_w_raw));
    conv_w = ggml_reshape_4d(ctx0, conv_w, patch_size_, patch_size_, 3, hidden_size);
    // Cast after reshape — im2col on CUDA requires F16/F32 (FIX F5)
    if (conv_w->type != GGML_TYPE_F32 && conv_w->type != GGML_TYPE_F16) {
        conv_w = ggml_cast(ctx0, conv_w, GGML_TYPE_F32);
    }

    ggml_tensor * patches = ggml_conv_2d(ctx0, conv_w, inp_raw,
                                         patch_size_, patch_size_, 0, 0, 1, 1);

    // ggml_conv_2d output ne = [OW, OH, OC, N] = [grid_w, grid_h, hidden, 1].
    // BUGFIX: the previous "F2" reshape assumed [OC, OW, OH] and flattened directly,
    // which scrambled channels with spatial positions. Permute hidden to ne0 first.
    patches = ggml_cont(ctx0, ggml_permute(ctx0, patches, 1, 2, 0, 3)); // -> [hidden, grid_w, grid_h, 1]
    patches = ggml_reshape_2d(ctx0, patches, hidden_size, n_patches);   // patch idx = gh*grid_w + gw
    patches = ggml_add(ctx0, patches, pe_b);
    moonvit_tap(gf, patches, "00_conv");

    // ─────────────────────────────────────────────────────────────────────────
    // Learnable positional embedding
    // pos_embd_full: ne[0]=hidden_size, ne[1]=max_seq (4096)
    // ─────────────────────────────────────────────────────────────────────────
    ggml_tensor * pos_embd_full = moonvit_get_raw(ctx_data, "v.position_embd.weight");
    ggml_tensor * pos_embd;
    if (n_patches <= (int) pos_embd_full->ne[1]) {
        pos_embd = ggml_view_2d(ctx0, pos_embd_full,
                                hidden_size, n_patches,
                                pos_embd_full->nb[1], 0);
        // Cast view to F32 for ggml_add (FIX F5)
        if (pos_embd->type != GGML_TYPE_F32 && pos_embd->type != GGML_TYPE_F16) {
            pos_embd = ggml_cast(ctx0, pos_embd, GGML_TYPE_F32);
        }
    } else {
        pos_embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hidden_size, n_patches);
        ggml_set_zero(pos_embd);
    }
    patches = ggml_add(ctx0, patches, pos_embd);
    moonvit_tap(gf, patches, "00_patch+pos");

    // ─────────────────────────────────────────────────────────────────────────
    // FIX F3: 2D RoPE position IDs — two separate 1-D I32 tensors
    // ─────────────────────────────────────────────────────────────────────────
    ggml_tensor * pos_row = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_patches);
    ggml_set_input(pos_row);
    ggml_set_name(pos_row, "pos_row");

    ggml_tensor * pos_col = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_patches);
    ggml_set_input(pos_col);
    ggml_set_name(pos_col, "pos_col");

    // ── Encoder layers ──
    ggml_tensor * cur = patches;
    for (int i = 0; i < n_layers; ++i) {
        cur = moonvit_encoder_layer(ctx0, ctx_data, cur,
                                    pos_row, pos_col,
                                    i, n_heads, hidden_size, rope_th,
                                    this);
        char lname[16];
        snprintf(lname, sizeof(lname), "L%02d", i);
        moonvit_tap(gf, cur, lname);
    }

    // ── Final LayerNorm ──
    ggml_tensor * post_ln_w = GF("v.post_ln.weight");
    ggml_tensor * post_ln_b = GF("v.post_ln.bias");
    cur = ggml_norm(ctx0, cur, 1e-6f);
    cur = ggml_add(ctx0, ggml_mul(ctx0, cur, post_ln_w), post_ln_b);
    moonvit_tap(gf, cur, "final_ln");

    // ─────────────────────────────────────────────────────────────────────────
    // FIX F4: 2×2 patch merge
    // ─────────────────────────────────────────────────────────────────────────
    cur = build_patch_merge_permute(cur, merge_k);
    moonvit_tap(gf, cur, "merge");

    // ─────────────────────────────────────────────────────────────────────────
    // MLP projector
    //   mm.0 : LayerNorm  (scale + bias)
    //   mm.1 : Linear     merge_dim → llm_hidden_size
    //   gelu
    //   mm.3 : Linear     llm_hidden_size → llm_hidden_size
    // ─────────────────────────────────────────────────────────────────────────
    ggml_tensor * mm0_w = GF("mm.0.weight");
    ggml_tensor * mm0_b = GF("mm.0.bias");
    ggml_tensor * mm1_w = moonvit_get_raw(ctx_data, "mm.1.weight");
    ggml_tensor * mm1_b = GF("mm.1.bias");
    ggml_tensor * mm3_w = moonvit_get_raw(ctx_data, "mm.3.weight");
    ggml_tensor * mm3_b = GF("mm.3.bias");

    // LayerNorm
    cur = ggml_norm(ctx0, cur, 1e-6f);
    cur = ggml_add(ctx0, ggml_mul(ctx0, cur, mm0_w), mm0_b);

    // Linear 1
    cur = ggml_cont(ctx0, cur);
    cur = ggml_add(ctx0, moonvit_build_mm(ctx0, mm1_w, cur), mm1_b);
    cur = ggml_gelu(ctx0, cur);

    // Linear 2
    cur = ggml_cont(ctx0, cur);
    cur = ggml_add(ctx0, moonvit_build_mm(ctx0, mm3_w, cur), mm3_b);

    ggml_set_name(cur, "image_features");
    ggml_build_forward_expand(gf, cur);

    return gf;
}
