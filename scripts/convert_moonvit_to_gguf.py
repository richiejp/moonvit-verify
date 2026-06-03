#!/usr/bin/env python3
"""Convert the MoonViT vision tower + Eagle MLP projector of nvidia/LocateAnything-3B
to an F32 mmproj GGUF consumable by the reconstructed llama.cpp clip_graph_moonvit.

Tensor-name + layout contract (verified against moonvit.cpp / clip-impl.h):
  v.patch_embd.weight     numpy (588,1152)  [= conv (1152,3,14,14).reshape(1152,588).T]
  v.patch_embd.bias       (1152,)
  v.position_embd.weight  numpy (4096,1152) [= pos_emb (64,64,1152).reshape(4096,1152)]
  v.blk.{i}.ln1.{w,b}     <- norm0
  v.blk.{i}.attn_{q,k,v}.{w,b}  <- wqkv split by thirds (rows)
  v.blk.{i}.attn_out.{w,b}      <- wo
  v.blk.{i}.ln2.{w,b}     <- norm1
  v.blk.{i}.ffn_up.{w,b}  <- mlp.fc0
  v.blk.{i}.ffn_down.{w,b}<- mlp.fc1
  v.post_ln.{w,b}         <- encoder.final_layernorm
  mm.0/1/3.{w,b}          <- mlp1.0/1/3   (LayerNorm, Linear, Linear)
Linear weights are written in natural PyTorch [out,in] (ggml reads ne=[in,out]).
"""
import os, sys, json
import numpy as np

MODEL_DIR = os.path.expanduser("~/c/moonvit-verify/model")
OUT       = os.path.expanduser("~/c/moonvit-verify/gguf/mmproj-moonvit-f32.gguf")
GGUF_PY   = os.path.expanduser("~/c/moonvit-verify/llama-moonvit/gguf-py")
sys.path.insert(0, GGUF_PY)
import gguf

def load_vision_state():
    import torch
    from safetensors import safe_open
    idx = json.load(open(os.path.join(MODEL_DIR, "model.safetensors.index.json")))["weight_map"]
    want = {k: v for k, v in idx.items()
            if k.startswith("vision_model.") or k.startswith("mlp1.")}
    by_shard = {}
    for k, sh in want.items():
        by_shard.setdefault(sh, []).append(k)
    sd = {}
    for sh, keys in by_shard.items():
        with safe_open(os.path.join(MODEL_DIR, sh), framework="pt") as f:
            for k in keys:
                sd[k] = f.get_tensor(k).float().numpy()
    return sd

def main():
    cfg = json.load(open(os.path.join(MODEL_DIR, "config.json")))
    vc  = cfg["vision_config"]
    H   = vc.get("hidden_size", 1152)
    NH  = vc.get("num_attention_heads", 16)
    NL  = vc.get("num_hidden_layers", 27)
    FF  = vc.get("intermediate_size", 4304)
    PS  = vc.get("patch_size", 14)
    sd  = load_vision_state()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    w = gguf.GGUFWriter(OUT, arch="clip")

    # --- metadata ---
    w.add_bool("clip.has_vision_encoder", True)
    w.add_string("clip.projector_type", "moonvit")
    w.add_bool("clip.use_gelu", True)
    w.add_uint32("clip.vision.embedding_length", H)
    w.add_uint32("clip.vision.feed_forward_length", FF)
    w.add_uint32("clip.vision.block_count", NL)
    w.add_uint32("clip.vision.attention.head_count", NH)
    w.add_uint32("clip.vision.projection_dim", sd["mlp1.3.weight"].shape[0])  # 2048
    w.add_uint32("clip.vision.patch_size", PS)
    w.add_uint32("clip.vision.image_size", 896)
    w.add_float32("clip.vision.attention.layer_norm_epsilon", 1e-6)
    w.add_array("clip.vision.image_mean", [0.5, 0.5, 0.5])
    w.add_array("clip.vision.image_std",  [0.5, 0.5, 0.5])
    w.add_uint32("clip.vision.image_min_pixels", 28 * 28)
    w.add_uint32("clip.vision.image_max_pixels", 896 * 896)
    w.add_float32("clip.vision.rope_theta", 10000.0)
    w.add_uint32("clip.vision.merge_kernel_h", 2)
    w.add_file_type(0)  # F32

    def add(name, arr):
        w.add_tensor(name, np.ascontiguousarray(arr.astype(np.float32)))

    # --- patch embed ---
    pe = sd["vision_model.patch_embed.proj.weight"]          # (1152,3,14,14)
    add("v.patch_embd.weight", pe.reshape(H, -1).T.copy())   # (588,1152)
    add("v.patch_embd.bias",   sd["vision_model.patch_embed.proj.bias"])
    pos = sd["vision_model.patch_embed.pos_emb.weight"]       # (64,64,1152)
    add("v.position_embd.weight", pos.reshape(-1, H).copy())  # (4096,1152)

    # --- encoder blocks ---
    for i in range(NL):
        p = f"vision_model.encoder.blocks.{i}."
        add(f"v.blk.{i}.ln1.weight", sd[p + "norm0.weight"])
        add(f"v.blk.{i}.ln1.bias",   sd[p + "norm0.bias"])
        add(f"v.blk.{i}.ln2.weight", sd[p + "norm1.weight"])
        add(f"v.blk.{i}.ln2.bias",   sd[p + "norm1.bias"])
        wqkv = sd[p + "wqkv.weight"]; bqkv = sd[p + "wqkv.bias"]   # (3H,H),(3H,)
        for j, nm in enumerate(("attn_q", "attn_k", "attn_v")):
            add(f"v.blk.{i}.{nm}.weight", wqkv[j*H:(j+1)*H])
            add(f"v.blk.{i}.{nm}.bias",   bqkv[j*H:(j+1)*H])
        add(f"v.blk.{i}.attn_out.weight", sd[p + "wo.weight"])
        add(f"v.blk.{i}.attn_out.bias",   sd[p + "wo.bias"])
        add(f"v.blk.{i}.ffn_up.weight",   sd[p + "mlp.fc0.weight"])
        add(f"v.blk.{i}.ffn_up.bias",     sd[p + "mlp.fc0.bias"])
        add(f"v.blk.{i}.ffn_down.weight", sd[p + "mlp.fc1.weight"])
        add(f"v.blk.{i}.ffn_down.bias",   sd[p + "mlp.fc1.bias"])

    add("v.post_ln.weight", sd["vision_model.encoder.final_layernorm.weight"])
    add("v.post_ln.bias",   sd["vision_model.encoder.final_layernorm.bias"])

    # --- Eagle MLP projector (mlp1.0 LN, mlp1.1 Linear, mlp1.3 Linear) ---
    for j in (0, 1, 3):
        add(f"mm.{j}.weight", sd[f"mlp1.{j}.weight"])
        add(f"mm.{j}.bias",   sd[f"mlp1.{j}.bias"])

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print("wrote", OUT)
    print("projector in-dim (mm.1):", sd["mlp1.1.weight"].shape, " out:", sd["mlp1.3.weight"].shape)

if __name__ == "__main__":
    main()
