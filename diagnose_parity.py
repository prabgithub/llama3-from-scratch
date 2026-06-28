"""
diagnose_parity.py
==================
Compare layer-by-layer activations between OUR model and HF reference Llama.

This identifies WHERE the divergence happens (embedding? layer 0 attention?
layer 0 ffn? cumulative?) so we can fix the right bug.

We use transformers library JUST FOR REFERENCE COMPARISON. After we fix bugs,
we'll never need it again.

Usage:
    pip install transformers
    python diagnose_parity.py --weights-dir ./llama32_1b_weights
"""
from __future__ import annotations
import argparse
from pathlib import Path

import torch

from config import ModelConfig
from model import GPT
from load_hf_weights import (
    load_safetensors_dir,
    build_state_dict_mapping,
    load_weights,
)


def setup_our_model(weights_dir: Path, dtype: torch.dtype, device: str):
    cfg = ModelConfig.llama3_2_1b()
    hf_state = load_safetensors_dir(weights_dir)
    mapped = build_state_dict_mapping(hf_state)
    with torch.device("meta"):
        model = GPT(cfg)
    model = model.to_empty(device=device).to(dtype=dtype)
    model = load_weights(model, mapped, cfg, dtype, device)
    model.eval()
    return model, cfg


def setup_hf_model(weights_dir: Path, dtype: torch.dtype, device: str):
    """Load reference Llama via transformers — JUST for parity check."""
    from transformers import LlamaForCausalLM
    print("Loading HF reference model (transformers library)...")
    model = LlamaForCausalLM.from_pretrained(
        str(weights_dir),
        torch_dtype=dtype,
    )
    model = model.to(device)
    model.eval()
    return model


def compare_tensors(name: str, ours: torch.Tensor, theirs: torch.Tensor,
                    atol: float = 1e-2):
    """Compare two tensors, report stats."""
    ours = ours.float()
    theirs = theirs.float()

    if ours.shape != theirs.shape:
        print(f"  {name:40s}: SHAPE MISMATCH {ours.shape} vs {theirs.shape}")
        return False

    diff = (ours - theirs).abs()
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()
    rel_diff = (diff / (theirs.abs() + 1e-6)).mean().item()

    status = "✓" if max_diff < atol else "✗"
    print(f"  {status} {name:40s}: max_diff={max_diff:.4f}  mean={mean_diff:.4f}  rel={rel_diff:.4f}")
    print(f"      ours:   range [{ours.min().item():.3f}, {ours.max().item():.3f}]  std={ours.std().item():.3f}")
    print(f"      theirs: range [{theirs.min().item():.3f}, {theirs.max().item():.3f}]  std={theirs.std().item():.3f}")
    return max_diff < atol


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights-dir", default="./llama32_1b_weights")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float32",   # fp32 for clean comparison
                        choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--prompt", default="The capital of France is")
    args = parser.parse_args()

    dtype = {"float16": torch.float16,
             "bfloat16": torch.bfloat16,
             "float32": torch.float32}[args.dtype]
    device = args.device

    print(f"╔════════════════════════════════════════════╗")
    print(f"║  Layer-by-layer Parity Diagnosis           ║")
    print(f"╚════════════════════════════════════════════╝")
    print(f"Dtype: {args.dtype}  (using fp32 recommended for clean comparison)")

    weights_dir = Path(args.weights_dir)

    # --- Set up our model ---
    print(f"\n[1/3] Loading OUR model...")
    our_model, cfg = setup_our_model(weights_dir, dtype, device)

    # --- Set up HF reference ---
    print(f"\n[2/3] Loading HF reference model...")
    hf_model = setup_hf_model(weights_dir, dtype, device)

    # --- Tokenize prompt ---
    print(f"\n[3/3] Tokenizing prompt...")
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(weights_dir / "tokenizer.json"))
    enc = tokenizer.encode(args.prompt)
    ids = [128000] + enc.ids   # Add BOS once
    print(f"  Tokens ({len(ids)}): {ids}")
    input_ids = torch.tensor([ids], device=device)

    # --- Compare embeddings ---
    print(f"\n=== Layer 0: Embedding ===")
    with torch.no_grad():
        our_embed = our_model.tok_embeddings(input_ids)
        hf_embed = hf_model.model.embed_tokens(input_ids)
    compare_tensors("embed", our_embed, hf_embed)

    # --- Compare layer-by-layer hidden states ---
    print(f"\n=== Layer-by-layer hidden states (input) ===")
    # We need to capture hidden states from HF using hooks
    hf_hidden_states = []
    hooks = []
    def make_hook(idx):
        def hook(_mod, _inp, out):
            # out can be tuple (hidden_states, ...)
            hidden = out[0] if isinstance(out, tuple) else out
            hf_hidden_states.append((idx, hidden.detach().clone()))
        return hook
    for i, layer in enumerate(hf_model.model.layers):
        h = layer.register_forward_hook(make_hook(i))
        hooks.append(h)
    # Also hook final norm
    def hook_norm(_mod, _inp, out):
        hf_hidden_states.append(("norm", out.detach().clone()))
    hooks.append(hf_model.model.norm.register_forward_hook(hook_norm))

    with torch.no_grad():
        hf_out = hf_model(input_ids)
    hf_logits = hf_out.logits

    for h in hooks:
        h.remove()

    # Now run OUR model with intermediate captures
    our_hidden_states = []
    with torch.no_grad():
        x = our_model.tok_embeddings(input_ids)
        positions = torch.arange(x.size(1), device=device)
        for i, layer in enumerate(our_model.layers):
            x, _, _ = layer(x, our_model.rope_sin, our_model.rope_cos, positions)
            our_hidden_states.append((i, x.clone()))
        x_final = our_model.norm(x)
        our_hidden_states.append(("norm", x_final.clone()))
        our_logits = our_model.lm_head(x_final)

    # Compare each layer's output
    print(f"\n  Format: '✓/✗ name : max_diff  mean  rel'")
    for (i, ours), (j, theirs) in zip(our_hidden_states, hf_hidden_states):
        assert i == j, f"Layer mismatch: {i} vs {j}"
        compare_tensors(f"after layer {i}", ours, theirs, atol=0.5)

    # Compare final logits
    print(f"\n=== Final logits ===")
    compare_tensors("logits", our_logits, hf_logits, atol=1.0)

    # Argmax comparison
    our_top1 = our_logits[0, -1].argmax().item()
    hf_top1 = hf_logits[0, -1].argmax().item()
    print(f"\n  Our top-1 next token:  {our_top1}  ({tokenizer.decode([our_top1])!r})")
    print(f"  HF top-1 next token:   {hf_top1}  ({tokenizer.decode([hf_top1])!r})")
    print(f"  Match: {'✓' if our_top1 == hf_top1 else '✗ DIVERGED'}")


if __name__ == "__main__":
    main()
