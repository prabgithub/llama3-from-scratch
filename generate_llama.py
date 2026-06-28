"""
generate_llama.py — Phase 2C
============================
Generate text from our architecture loaded with Llama 3.2 1B weights.

Uses HF's `tokenizers` library directly (just for tokenizer.json parsing).
NOT the `transformers` library. Tokenizer is just a string<->ID mapper.

Llama 3.2 uses tiktoken-based BPE saved as HF `tokenizer.json` — we read it
with the `tokenizers` Rust library which is what HF itself uses internally.
"""
from __future__ import annotations
import argparse
import time
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

from config import ModelConfig
from model import GPT
from load_hf_weights import (
    load_safetensors_dir,
    build_state_dict_mapping,
    verify_shapes,
    load_weights,
)


def load_llama_model(weights_dir: Path, model_name: str,
                     dtype: torch.dtype, device: str):
    """Load Llama into our architecture. Returns (model, cfg, tokenizer)."""
    # Config
    if model_name == "llama3.2-1b":
        cfg = ModelConfig.llama3_2_1b()
    elif model_name == "llama3-8b":
        cfg = ModelConfig.llama3_8b()
    else:
        raise ValueError(f"Unknown: {model_name}")

    # HF safetensors
    hf_state = load_safetensors_dir(weights_dir)
    mapped = build_state_dict_mapping(hf_state)

    # Instantiate
    with torch.device("meta"):
        model = GPT(cfg)
    model = model.to_empty(device=device).to(dtype=dtype)

    # Verify + load
    verify_shapes(model, mapped, cfg, verbose=False)
    model = load_weights(model, mapped, cfg, dtype, device)
    model.eval()

    # Tokenizer: load from tokenizer.json
    tok_path = weights_dir / "tokenizer.json"
    if not tok_path.exists():
        raise FileNotFoundError(f"tokenizer.json missing in {weights_dir}")
    tokenizer = Tokenizer.from_file(str(tok_path))
    return model, cfg, tokenizer


def encode_prompt(tokenizer: Tokenizer, prompt: str, add_bos: bool = True):
    """Encode a string prompt to token IDs.

    Note: Llama 3.2 tokenizer.json has post-processing that ALREADY adds BOS.
    So we should NOT add it again — checking if it's already there.
    """
    enc = tokenizer.encode(prompt)
    ids = enc.ids
    BOS_ID = 128000  # <|begin_of_text|>
    if add_bos and (len(ids) == 0 or ids[0] != BOS_ID):
        ids = [BOS_ID] + ids
    return ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights-dir", default="./llama32_1b_weights")
    parser.add_argument("--model", default="llama3.2-1b",
                        choices=["llama3.2-1b", "llama3-8b"])
    parser.add_argument("--dtype", default="bfloat16",
                        choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prompt", default="The capital of France is",
                        help="Text prompt")
    parser.add_argument("--max-new", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--rep-penalty", type=float, default=1.0)
    parser.add_argument("--greedy", action="store_true",
                        help="Use greedy decoding (deterministic)")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    dtype = {"float16": torch.float16,
             "bfloat16": torch.bfloat16,
             "float32": torch.float32}[args.dtype]

    print(f"╔════════════════════════════════════════════╗")
    print(f"║  Phase 2C: Generate from loaded Llama 3.2  ║")
    print(f"╚════════════════════════════════════════════╝")

    print(f"\nLoading model + tokenizer...")
    t0 = time.time()
    model, cfg, tokenizer = load_llama_model(
        Path(args.weights_dir), args.model, dtype, args.device,
    )
    print(f"  Loaded in {time.time() - t0:.1f}s")

    # Encode
    print(f"\nPrompt: {args.prompt!r}")
    ids = encode_prompt(tokenizer, args.prompt, add_bos=True)
    print(f"Encoded ({len(ids)} tokens): {ids[:20]}{'...' if len(ids) > 20 else ''}")
    decoded_back = tokenizer.decode(ids)
    print(f"Round-trip:   {decoded_back!r}")

    x = torch.tensor([ids], device=args.device)

    # Generate
    print(f"\n=== Generating (temp={args.temperature}, "
          f"top_k={args.top_k}, top_p={args.top_p}"
          f"{', greedy' if args.greedy else ''}) ===")

    t0 = time.time()
    with torch.no_grad():
        if args.greedy:
            out = model.generate(
                x,
                max_new_tokens=args.max_new,
                temperature=1.0,
                top_k=1,         # = greedy (always pick top-1)
                top_p=None,
                repetition_penalty=1.0,
            )
        else:
            out = model.generate(
                x,
                max_new_tokens=args.max_new,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                repetition_penalty=args.rep_penalty,
            )
    elapsed = time.time() - t0

    new_tokens = out.size(1) - len(ids)
    tps = new_tokens / elapsed if elapsed > 0 else 0
    print(f"  Time: {elapsed:.2f}s  ({tps:.1f} tok/s)")

    # Decode
    out_ids = out[0].tolist()
    full_text = tokenizer.decode(out_ids)
    new_text = tokenizer.decode(out_ids[len(ids):])

    print(f"\n--- Generated text ---")
    print(full_text)
    print(f"--- End ---")

    print(f"\n--- New tokens only ---")
    print(new_text)
    print(f"--- End ---")


if __name__ == "__main__":
    main()
