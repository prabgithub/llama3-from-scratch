"""
diagnose_layer0.py — Surgical diagnostic
=========================================
Break layer 0 into pieces and compare each:
  1. attn_norm output
  2. Q projection output (before RoPE)
  3. K projection output (before RoPE)
  4. V projection output
  5. Q after RoPE
  6. K after RoPE
  7. attention output (post o_proj)
  8. ffn_norm output
  9. ffn output (gate, up, down)
  10. residual sum

This will pinpoint EXACTLY which operation diverges.
"""
from __future__ import annotations
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from config import ModelConfig
from model import GPT
from load_hf_weights import (
    load_safetensors_dir,
    build_state_dict_mapping,
    load_weights,
)


def setup_our_model(weights_dir, dtype, device):
    cfg = ModelConfig.llama3_2_1b()
    hf_state = load_safetensors_dir(weights_dir)
    mapped = build_state_dict_mapping(hf_state)
    with torch.device("meta"):
        model = GPT(cfg)
    model = model.to_empty(device=device).to(dtype=dtype)
    model = load_weights(model, mapped, cfg, dtype, device)
    model.eval()
    return model, cfg


def setup_hf_model(weights_dir, dtype, device):
    from transformers import LlamaForCausalLM
    model = LlamaForCausalLM.from_pretrained(str(weights_dir), torch_dtype=dtype)
    model = model.to(device)
    model.eval()
    return model


def cmp(name, a, b, atol=1e-3):
    a = a.float()
    b = b.float()
    if a.shape != b.shape:
        print(f"  ✗ {name}: SHAPE MISMATCH ours={tuple(a.shape)} hf={tuple(b.shape)}")
        return False
    diff = (a - b).abs()
    md = diff.max().item()
    mn = diff.mean().item()
    status = "✓" if md < atol else "✗"
    print(f"  {status} {name:30s}: max_diff={md:.6f}  mean={mn:.6f}")
    if md >= atol:
        # Show a small slice for inspection
        print(f"      ours [0,0,:4]:   {a.flatten()[:4].tolist()}")
        print(f"      hf   [0,0,:4]:   {b.flatten()[:4].tolist()}")
    return md < atol


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights-dir", default="./llama32_1b_weights")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float32")
    args = parser.parse_args()

    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16,
             "float32": torch.float32}[args.dtype]
    device = args.device

    print(f"Loading models...")
    our_model, cfg = setup_our_model(Path(args.weights_dir), dtype, device)
    hf_model = setup_hf_model(Path(args.weights_dir), dtype, device)

    # Simple input
    input_ids = torch.tensor([[128000, 791, 6864, 315, 9822, 374]], device=device)

    print(f"\n=== Setting up matched intermediate captures ===")

    # Run embedding
    with torch.no_grad():
        our_embed = our_model.tok_embeddings(input_ids)
        hf_embed = hf_model.model.embed_tokens(input_ids)
    cmp("embedding", our_embed, hf_embed)

    # ===== LAYER 0 SURGICAL =====
    print(f"\n=== Layer 0 — Surgical breakdown ===")

    our_layer = our_model.layers[0]
    hf_layer = hf_model.model.layers[0]

    with torch.no_grad():
        # 1. attn_norm
        our_normed = our_layer.attn_norm(our_embed)
        hf_normed = hf_layer.input_layernorm(hf_embed)
        cmp("attn_norm output", our_normed, hf_normed)

        # 2. Q/K/V projections (raw, no RoPE)
        B, T, D = our_normed.shape
        our_q_raw = our_layer.attn.q_proj(our_normed)  # (B, T, n_heads*head_dim)
        our_k_raw = our_layer.attn.k_proj(our_normed)
        our_v_raw = our_layer.attn.v_proj(our_normed)

        hf_q_raw = hf_layer.self_attn.q_proj(hf_normed)
        hf_k_raw = hf_layer.self_attn.k_proj(hf_normed)
        hf_v_raw = hf_layer.self_attn.v_proj(hf_normed)

        cmp("q_proj output (pre-reshape)", our_q_raw, hf_q_raw)
        cmp("k_proj output (pre-reshape)", our_k_raw, hf_k_raw)
        cmp("v_proj output (pre-reshape)", our_v_raw, hf_v_raw)

        # 3. After reshape to (B, n_heads, T, head_dim)
        our_q = our_q_raw.view(B, T, cfg.n_heads, cfg.head_dim).transpose(1, 2)
        our_k = our_k_raw.view(B, T, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)
        our_v = our_v_raw.view(B, T, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)

        # HF reshape (same convention)
        hf_q = hf_q_raw.view(B, T, cfg.n_heads, cfg.head_dim).transpose(1, 2)
        hf_k = hf_k_raw.view(B, T, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)
        hf_v = hf_v_raw.view(B, T, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)

        cmp("Q after reshape", our_q, hf_q)
        cmp("K after reshape", our_k, hf_k)
        cmp("V after reshape", our_v, hf_v)

        # 4. Apply RoPE
        from model import apply_rope
        positions = torch.arange(T, device=device)
        our_q_rot = apply_rope(our_q, our_model.rope_sin, our_model.rope_cos, positions)
        our_k_rot = apply_rope(our_k, our_model.rope_sin, our_model.rope_cos, positions)

        # HF computes its own RoPE — let's get HF's q,k after rotary
        # HF Llama 3 has rotary_emb at the model level
        position_ids = torch.arange(T, device=device).unsqueeze(0)

        # Try multiple attribute names since HF API has changed across versions
        rotary_emb = None
        for path in [
            lambda: hf_model.model.rotary_emb,
            lambda: hf_layer.self_attn.rotary_emb,
            lambda: hf_model.model.layers[0].self_attn.rotary_emb,
        ]:
            try:
                rotary_emb = path()
                break
            except AttributeError:
                continue

        if rotary_emb is None:
            print("  ⚠ Could not locate HF rotary_emb — skipping RoPE direct compare")
            print(f"  Available attrs on hf_model.model: {[a for a in dir(hf_model.model) if 'rot' in a.lower()]}")
        else:
            # HF rotary_emb signature varies by version
            try:
                cos, sin = rotary_emb(hf_v, position_ids)  # newer API
            except (TypeError, RuntimeError):
                try:
                    cos, sin = rotary_emb(hf_v, seq_len=T)  # older API
                except Exception as e:
                    print(f"  ⚠ Could not call rotary_emb: {e}")
                    cos, sin = None, None

            if cos is not None:
                from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
                hf_q_rot, hf_k_rot = apply_rotary_pos_emb(hf_q, hf_k, cos, sin)

                cmp("Q after RoPE", our_q_rot, hf_q_rot)
                cmp("K after RoPE", our_k_rot, hf_k_rot)

        # 5. Full attention output (let both models do their full attention)
        # Use forward hook on HF to capture the post-o_proj attention output
        attn_outputs = {}
        def hook_attn(_mod, _inp, out):
            attn_outputs['hf'] = out[0] if isinstance(out, tuple) else out
        h = hf_layer.self_attn.register_forward_hook(hook_attn)

        # Run full HF layer 0
        hf_layer_out = hf_layer(
            hf_embed,
            position_embeddings=None,  # let it compute
            attention_mask=None,
        )
        h.remove()

        # Run our full layer 0
        our_layer_out, _, _ = our_layer(
            our_embed, our_model.rope_sin, our_model.rope_cos, positions,
        )

        # Compare full layer outputs
        if isinstance(hf_layer_out, tuple):
            hf_layer_out = hf_layer_out[0]
        cmp("FULL layer 0 output", our_layer_out, hf_layer_out, atol=1e-2)


if __name__ == "__main__":
    main()
