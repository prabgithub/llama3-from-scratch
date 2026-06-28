"""
load_hf_weights.py — Phase 2B Step 2
=====================================
Load HuggingFace Llama 3.2 1B safetensors into OUR GPT architecture.

What this does:
  1. Reads safetensors files (just file format, no transformers library)
  2. Maps HF parameter names → our naming convention
  3. Verifies shapes match
  4. Loads into our model
  5. Generates a sample to confirm weights are working

Key bridge: HF naming → our naming
  model.embed_tokens.weight        → tok_embeddings.weight
  model.layers.{i}.input_layernorm.weight        → layers.{i}.attn_norm.weight
  model.layers.{i}.post_attention_layernorm.weight → layers.{i}.ffn_norm.weight
  model.layers.{i}.self_attn.q_proj.weight       → layers.{i}.attn.q_proj.weight
  ... (similar for k, v, o)
  model.layers.{i}.mlp.gate_proj.weight          → layers.{i}.ffn.gate_proj.weight
  ... (similar for up, down)
  model.norm.weight                              → norm.weight
  lm_head.weight                                 → lm_head.weight (or tied to embed)

Handling tied embeddings:
  Llama 3.2 1B/3B use tied embeddings — `lm_head.weight = tok_embeddings.weight`.
  In safetensors, only `model.embed_tokens.weight` is stored.
  We assign the same tensor to lm_head after loading.
"""
from __future__ import annotations
import argparse
import json
import re
import time
from pathlib import Path
from typing import Dict

import torch
from safetensors.torch import load_file

from config import ModelConfig
from model import GPT


# ============================================================
# Key mapping
# ============================================================
def hf_to_ours_key(hf_key: str) -> str:
    """Translate a single HuggingFace param name to our naming."""
    k = hf_key

    # Drop leading "model." (everything except lm_head is under model.)
    if k.startswith("model."):
        k = k[len("model."):]

    # Embeddings
    k = k.replace("embed_tokens", "tok_embeddings")

    # Layer-internal renames (regex for indexed parts)
    # model.layers.{i}.* and our layers.{i}.* — the prefix is same after stripping model.
    k = k.replace("input_layernorm", "attn_norm")
    k = k.replace("post_attention_layernorm", "ffn_norm")
    k = k.replace("self_attn", "attn")
    k = k.replace("mlp", "ffn")

    # lm_head.weight stays as lm_head.weight (no rename)
    # model.norm.weight → norm.weight (already done by stripping "model.")
    return k


def build_state_dict_mapping(hf_state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Convert entire HF state_dict to our naming."""
    mapped = {}
    for hf_k, tensor in hf_state_dict.items():
        ours_k = hf_to_ours_key(hf_k)
        mapped[ours_k] = tensor
    return mapped


# ============================================================
# Loading orchestration
# ============================================================
def load_safetensors_dir(weights_dir: Path) -> Dict[str, torch.Tensor]:
    """Load all .safetensors files from a directory and merge into one state_dict."""
    files = sorted(weights_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files in {weights_dir}")

    print(f"Found {len(files)} safetensors file(s):")
    for f in files:
        print(f"  {f.name} ({f.stat().st_size / 1e9:.2f} GB)")

    full = {}
    for f in files:
        shard = load_file(str(f))
        full.update(shard)
    print(f"Loaded {len(full)} tensors total")
    return full


def verify_shapes(our_model: torch.nn.Module, mapped_dict: Dict[str, torch.Tensor],
                  cfg: ModelConfig, verbose: bool = True):
    """
    Compare expected shapes (from our_model) vs actual (from mapped_dict).
    Returns: (matched, mismatched, missing, extra)
    """
    our_shapes = {n: p.shape for n, p in our_model.named_parameters()}
    their_shapes = {k: v.shape for k, v in mapped_dict.items()}

    matched = []
    mismatched = []
    missing_in_theirs = []
    extra_in_theirs = []

    for our_k, our_shape in our_shapes.items():
        if our_k not in their_shapes:
            # If tied embeddings, lm_head.weight may be missing — that's OK
            if cfg.tie_word_embeddings and our_k == "lm_head.weight":
                continue
            missing_in_theirs.append(our_k)
        elif our_shape != their_shapes[our_k]:
            mismatched.append((our_k, our_shape, their_shapes[our_k]))
        else:
            matched.append(our_k)

    for their_k in their_shapes:
        if their_k not in our_shapes:
            extra_in_theirs.append(their_k)

    if verbose:
        print(f"\n  ✓ Shape-matched: {len(matched)} tensors")
        if missing_in_theirs:
            print(f"  ❌ Missing in HF: {len(missing_in_theirs)}")
            for k in missing_in_theirs[:5]:
                print(f"     - {k}  (we expect shape {our_shapes[k]})")
            if len(missing_in_theirs) > 5:
                print(f"     ... and {len(missing_in_theirs) - 5} more")
        if mismatched:
            print(f"  ❌ Shape mismatches: {len(mismatched)}")
            for k, our_s, their_s in mismatched[:5]:
                print(f"     - {k}: ours {our_s} vs HF {their_s}")
        if extra_in_theirs:
            print(f"  ⚠  Extra in HF (will ignore): {len(extra_in_theirs)}")
            for k in extra_in_theirs[:3]:
                print(f"     - {k}")
            if len(extra_in_theirs) > 3:
                print(f"     ... and {len(extra_in_theirs) - 3} more")

    return matched, mismatched, missing_in_theirs, extra_in_theirs


def load_weights(model: torch.nn.Module, mapped_dict: Dict[str, torch.Tensor],
                 cfg: ModelConfig, dtype: torch.dtype, device: str):
    """Load mapped weights into model. Cast dtype, handle tied embeddings."""
    # Build clean dict matching our parameter names
    our_named_params = {n: p for n, p in model.named_parameters()}
    new_state = {}

    for our_k, _our_p in our_named_params.items():
        if our_k in mapped_dict:
            t = mapped_dict[our_k].to(dtype=dtype, device=device)
            new_state[our_k] = t
        elif cfg.tie_word_embeddings and our_k == "lm_head.weight":
            # Tied: use embed_tokens
            t = mapped_dict["tok_embeddings.weight"].to(dtype=dtype, device=device)
            new_state[our_k] = t
        else:
            raise KeyError(f"Cannot find weight for {our_k} in mapped dict")

    # Strict load — should match exactly now
    missing, unexpected = model.load_state_dict(new_state, strict=False)
    if missing:
        print(f"  ⚠ Missing keys (model-side): {missing}")
    if unexpected:
        print(f"  ⚠ Unexpected keys: {unexpected}")

    # Re-tie after loading (load_state_dict may have copied data into separate tensors)
    if cfg.tie_word_embeddings:
        model.lm_head.weight = model.tok_embeddings.weight

    # CRITICAL: Rebuild RoPE buffers (sin/cos). After meta + to_empty(),
    # these buffers contain uninitialized memory, NOT the precomputed values
    # from __init__. They must be regenerated explicitly.
    model.rebuild_rope_buffers()

    return model


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights-dir", default="./llama32_1b_weights",
                        help="Path to downloaded safetensors")
    parser.add_argument("--model", default="llama3.2-1b",
                        choices=["llama3.2-1b", "llama3-8b"])
    parser.add_argument("--dtype", default="bfloat16",
                        choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--device", default="cuda",
                        choices=["cuda", "cpu"])
    parser.add_argument("--save-checkpoint", default=None,
                        help="Optional: save loaded model as a single .pt checkpoint")
    args = parser.parse_args()

    weights_dir = Path(args.weights_dir)
    if not weights_dir.exists():
        print(f"ERROR: {weights_dir} not found. Run download_weights.py first.")
        return

    dtype = {"float16": torch.float16,
             "bfloat16": torch.bfloat16,
             "float32": torch.float32}[args.dtype]

    print(f"╔════════════════════════════════════════════╗")
    print(f"║  Phase 2B: Load HF weights into our model  ║")
    print(f"╚════════════════════════════════════════════╝")
    print(f"Weights: {weights_dir}")
    print(f"Model:   {args.model}")
    print(f"Dtype:   {args.dtype}")
    print(f"Device:  {args.device}")

    # 1. Get config
    if args.model == "llama3.2-1b":
        cfg = ModelConfig.llama3_2_1b()
    elif args.model == "llama3-8b":
        cfg = ModelConfig.llama3_8b()
    else:
        raise ValueError(f"Unknown model: {args.model}")

    # 2. Load HF safetensors
    print(f"\n=== Step 1: Load safetensors ===")
    t0 = time.time()
    hf_state = load_safetensors_dir(weights_dir)
    print(f"  Time: {time.time() - t0:.1f}s")

    # 3. Show first few HF keys to confirm format
    print(f"\n=== Step 2: Inspect HF keys (first 8) ===")
    for k in list(hf_state.keys())[:8]:
        print(f"  {k}  shape={tuple(hf_state[k].shape)}")

    # 4. Map keys
    print(f"\n=== Step 3: Map keys (HF → ours) ===")
    mapped = build_state_dict_mapping(hf_state)
    print(f"  Mapped {len(mapped)} tensors")
    for orig_k in list(hf_state.keys())[:4]:
        new_k = hf_to_ours_key(orig_k)
        print(f"  {orig_k}  →  {new_k}")

    # 5. Build our model on meta then materialize
    print(f"\n=== Step 4: Instantiate our model ===")
    with torch.device("meta"):
        model = GPT(cfg)
    model = model.to_empty(device=args.device).to(dtype=dtype)

    # 6. Verify shapes BEFORE loading
    print(f"\n=== Step 5: Verify shapes ===")
    matched, mismatched, missing, extra = verify_shapes(model, mapped, cfg)
    if mismatched:
        print(f"\n  ❌ Shape mismatches detected. Cannot proceed.")
        return
    if missing:
        # OK only if exclusively lm_head.weight when tied
        non_lm_missing = [k for k in missing if k != "lm_head.weight"]
        if non_lm_missing:
            print(f"\n  ❌ Missing weights for: {non_lm_missing}")
            return

    # 7. Load
    print(f"\n=== Step 6: Load weights ===")
    t0 = time.time()
    model = load_weights(model, mapped, cfg, dtype, args.device)
    model.eval()
    print(f"  ✓ Loaded in {time.time() - t0:.1f}s")

    if args.device == "cuda":
        mem_gb = torch.cuda.memory_allocated() / 1e9
        print(f"  GPU memory: {mem_gb:.2f} GB")

    # 8. Smoke test: forward pass with deterministic input
    print(f"\n=== Step 7: Smoke test forward pass ===")
    test_ids = torch.tensor([[1, 2, 3, 4, 5]], device=args.device)  # arbitrary tokens
    with torch.no_grad():
        logits, _ = model(test_ids)
    print(f"  Input shape:  {test_ids.shape}")
    print(f"  Output shape: {logits.shape}")
    print(f"  Logits range: [{logits.min().item():.3f}, {logits.max().item():.3f}]")
    print(f"  Logits mean:  {logits.mean().item():.3f}")
    print(f"  Logits std:   {logits.std().item():.3f}")

    # Sanity: top-1 token at the last position
    top1 = logits[0, -1].argmax().item()
    print(f"  Top-1 next-token after [1,2,3,4,5]: token_id={top1}")

    # Optional: save consolidated checkpoint
    if args.save_checkpoint:
        print(f"\n=== Step 8: Save consolidated checkpoint ===")
        torch.save({
            "model_state_dict": model.state_dict(),
            "config": cfg.__dict__,
        }, args.save_checkpoint)
        print(f"  Saved to {args.save_checkpoint}")

    print(f"\n╔════════════════════════════════════════════╗")
    print(f"║  ✓ PHASE 2B WEIGHT LOADING COMPLETE        ║")
    print(f"║  Next: tokenize prompt + generate text     ║")
    print(f"╚════════════════════════════════════════════╝")


if __name__ == "__main__":
    main()
