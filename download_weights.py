"""
download_weights.py — Phase 2B Step 1
======================================
Download Llama 3.2 1B safetensors from HuggingFace Hub.

This uses ONLY huggingface_hub for file download — no transformers library.
We treat HF as a CDN, not as an ML framework.

Llama 3.2 1B is "open access" but requires accepting Meta's license.
If you haven't yet:
  1. Visit: https://huggingface.co/meta-llama/Llama-3.2-1B
  2. Click "Agree and access repository"
  3. Get a token: https://huggingface.co/settings/tokens (read-only)
  4. Run: huggingface-cli login  (paste token)

ALTERNATIVE if you don't want to deal with gating:
  Use unsloth's mirror (no gating, same weights):
    --repo unsloth/Llama-3.2-1B
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path

from huggingface_hub import snapshot_download


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="unsloth/Llama-3.2-1B",
                        help="HF repo id. Use 'meta-llama/Llama-3.2-1B' for official "
                             "(requires license acceptance), or 'unsloth/Llama-3.2-1B' "
                             "for open mirror.")
    parser.add_argument("--out", default="./llama32_1b_weights",
                        help="Local dir to download into")
    parser.add_argument("--token", default=None,
                        help="HF token (or set HF_TOKEN env var, or use huggingface-cli login)")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {args.repo} → {out_dir}")
    print("This will take 2-5 minutes (~2.5 GB)\n")

    # Download only the files we actually need
    # Skip: original/ (full pickle files), examples, etc.
    snapshot_download(
        repo_id=args.repo,
        local_dir=str(out_dir),
        token=args.token,
        allow_patterns=[
            "*.safetensors",            # the actual weights
            "*.json",                   # config, tokenizer config, generation config
            "tokenizer.model",          # SentencePiece model (Llama tokenizer)
        ],
        # Skip large duplicate files
        ignore_patterns=[
            "original/*",                # ~5 GB of pth files we don't need
            "*.bin",                     # legacy pytorch_model.bin
        ],
    )

    print(f"\n✓ Download complete. Contents:")
    total_size = 0
    for p in sorted(out_dir.rglob("*")):
        if p.is_file():
            size = p.stat().st_size
            total_size += size
            rel = p.relative_to(out_dir)
            print(f"  {rel}  ({size / 1e6:.1f} MB)")
    print(f"\nTotal: {total_size / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
