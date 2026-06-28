"""
train.py
========
Training loop for toy GPT on Shakespeare.

Usage:
  # Step 1: Train tokenizer + tokenize corpus
  python train.py prepare --text shakespeare.txt --vocab 1024

  # Step 2: Train model
  python train.py train --steps 2000 --batch-size 32

  # Step 3: Generate samples
  python train.py generate --prompt "To be or not to be" --max-new 200

Files written:
  ./output/tokenizer.json    - trained BPE tokenizer
  ./output/tokens.bin        - tokenized corpus (uint16)
  ./output/checkpoints/      - saved model checkpoints
"""
from __future__ import annotations
import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import ModelConfig
from model import GPT
from tokenizer import BPETokenizer
from data import tokenize_to_file, TokenStreamDataset


OUTPUT_DIR = Path("./output")
OUTPUT_DIR.mkdir(exist_ok=True)
CKPT_DIR = OUTPUT_DIR / "checkpoints"
CKPT_DIR.mkdir(exist_ok=True)
TOKENIZER_PATH = OUTPUT_DIR / "tokenizer.json"
TOKENS_PATH = OUTPUT_DIR / "tokens.bin"


# ============================================================
# Step 1: Prepare data (train tokenizer, tokenize corpus)
# ============================================================
def prepare(text_path: str, vocab_size: int = 1024):
    print(f"=== Preparing data ===")
    print(f"Text: {text_path}")
    print(f"Target vocab: {vocab_size}")

    if not Path(text_path).exists():
        print(f"ERROR: {text_path} not found.")
        print("Download Shakespeare:")
        print("  curl -O https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt")
        print(f"  mv input.txt {text_path}")
        sys.exit(1)

    # Train tokenizer
    tok = BPETokenizer(vocab_size=vocab_size)
    tok.train(text_path)
    tok.save(str(TOKENIZER_PATH))

    # Tokenize entire corpus
    dtype = "uint16" if vocab_size < 65536 else "uint32"
    n_tokens = tokenize_to_file(text_path, tok, str(TOKENS_PATH), dtype=dtype)
    print(f"\nReady to train: {n_tokens:,} tokens, vocab={vocab_size}")


# ============================================================
# Step 2: Training
# ============================================================
def train(args):
    print(f"=== Training ===")
    if not TOKENIZER_PATH.exists() or not TOKENS_PATH.exists():
        print(f"ERROR: Run `prepare` first.")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load tokenizer for vocab size
    tok = BPETokenizer.load(str(TOKENIZER_PATH))
    vocab_size = len(tok.token_to_id)
    print(f"Vocab size: {vocab_size}")

    # Build config
    cfg = ModelConfig(
        vocab_size=vocab_size,
        dim=args.dim,
        n_layers=args.layers,
        n_heads=args.heads,
        n_kv_heads=args.kv_heads,
        ffn_hidden_dim=args.ffn_dim,
        block_size=args.block_size,
        rope_theta=10_000.0,
    )
    print(f"Config: dim={cfg.dim}, layers={cfg.n_layers}, "
          f"heads={cfg.n_heads}/{cfg.n_kv_heads}, block={cfg.block_size}")

    # Model
    model = GPT(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,}")

    # Datasets
    dtype = "uint16" if vocab_size < 65536 else "uint32"
    train_ds = TokenStreamDataset(str(TOKENS_PATH), cfg.block_size, dtype, split="train")
    val_ds = TokenStreamDataset(str(TOKENS_PATH), cfg.block_size, dtype, split="val")

    # Random sampling — use a generator-based approach since we don't want
    # to enumerate every window (too many)
    def random_batch(ds, batch_size):
        idxs = np.random.randint(0, len(ds), size=batch_size)
        xs, ys = [], []
        for i in idxs:
            x, y = ds[i]
            xs.append(x)
            ys.append(y)
        return torch.stack(xs).to(device), torch.stack(ys).to(device)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                   betas=(0.9, 0.95), weight_decay=0.1)

    # Cosine LR schedule with warmup
    warmup = max(50, args.steps // 20)
    def lr_at(step):
        if step < warmup:
            return args.lr * step / warmup
        progress = (step - warmup) / max(1, args.steps - warmup)
        return args.lr * 0.1 + 0.5 * (args.lr - args.lr * 0.1) * (1 + math.cos(math.pi * progress))

    # Mixed precision (CUDA only)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler() if use_amp else None

    # Training loop
    print(f"\nStarting training for {args.steps} steps")
    t_start = time.time()
    losses = []

    for step in range(args.steps):
        model.train()

        # LR
        lr = lr_at(step)
        for g in optimizer.param_groups:
            g["lr"] = lr

        # Forward + backward
        x, y = random_batch(train_ds, args.batch_size)
        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits, _ = model(x)
                loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits, _ = model(x)
            loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        losses.append(loss.item())

        # Logging
        if step % args.log_every == 0 or step == args.steps - 1:
            elapsed = time.time() - t_start
            tok_per_sec = (step + 1) * args.batch_size * cfg.block_size / elapsed
            avg_loss = np.mean(losses[-args.log_every:])
            print(f"  step {step:5d}/{args.steps} | loss {avg_loss:.4f} | "
                  f"lr {lr:.6f} | tok/s {tok_per_sec:,.0f}")

        # Eval
        if (step + 1) % args.eval_every == 0 or step == args.steps - 1:
            model.eval()
            with torch.no_grad():
                v_losses = []
                for _ in range(20):
                    xv, yv = random_batch(val_ds, args.batch_size)
                    if use_amp:
                        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                            logits, _ = model(xv)
                            v_loss = F.cross_entropy(logits.view(-1, vocab_size), yv.view(-1))
                    else:
                        logits, _ = model(xv)
                        v_loss = F.cross_entropy(logits.view(-1, vocab_size), yv.view(-1))
                    v_losses.append(v_loss.item())
                val_loss = np.mean(v_losses)
            print(f"    >> VAL loss {val_loss:.4f}")

            # Sample generation to check qualitative progress
            sample_generate(model, tok, device, prompt="To be or not to be", max_new=80)

    # Save final checkpoint
    ckpt_path = CKPT_DIR / "final.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": cfg.__dict__,
        "step": args.steps,
        "val_loss": float(val_loss),
    }, str(ckpt_path))
    print(f"\nFinal checkpoint saved: {ckpt_path}")
    print(f"Total time: {time.time() - t_start:.1f}s")


def sample_generate(model, tok, device, prompt: str, max_new: int = 100):
    """Generate a sample to monitor training progress."""
    model.eval()
    ids = tok.encode(prompt)
    x = torch.tensor([ids], device=device, dtype=torch.long)
    with torch.no_grad():
        out = model.generate(x, max_new_tokens=max_new, temperature=0.8,
                             top_k=50, top_p=0.9, repetition_penalty=1.15)
    text = tok.decode_str(out[0].tolist())
    print(f"    >> Sample: {text!r}")


# ============================================================
# Step 3: Generate from trained model
# ============================================================
def generate(args):
    print(f"=== Generate ===")
    ckpt_path = CKPT_DIR / "final.pt"
    if not ckpt_path.exists():
        print(f"ERROR: No checkpoint at {ckpt_path}. Run `train` first.")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = BPETokenizer.load(str(TOKENIZER_PATH))

    ckpt = torch.load(str(ckpt_path), map_location=device)
    cfg = ModelConfig(**ckpt["config"])
    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    print(f"Loaded checkpoint from step {ckpt['step']}, val_loss={ckpt['val_loss']:.4f}")
    print(f"\nPrompt: {args.prompt!r}")

    ids = tok.encode(args.prompt)
    x = torch.tensor([ids], device=device, dtype=torch.long)

    with torch.no_grad():
        out = model.generate(
            x,
            max_new_tokens=args.max_new,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.rep_penalty,
        )

    text = tok.decode_str(out[0].tolist())
    print(f"\n--- Generated ---\n{text}\n--- End ---")


# ============================================================
# CLI
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prepare = sub.add_parser("prepare", help="Train tokenizer + tokenize corpus")
    p_prepare.add_argument("--text", default="shakespeare.txt")
    p_prepare.add_argument("--vocab", type=int, default=1024)

    p_train = sub.add_parser("train", help="Train model")
    p_train.add_argument("--steps", type=int, default=2000)
    p_train.add_argument("--batch-size", type=int, default=32)
    p_train.add_argument("--block-size", type=int, default=128)
    p_train.add_argument("--dim", type=int, default=128)
    p_train.add_argument("--layers", type=int, default=4)
    p_train.add_argument("--heads", type=int, default=4)
    p_train.add_argument("--kv-heads", type=int, default=2)
    p_train.add_argument("--ffn-dim", type=int, default=512)
    p_train.add_argument("--lr", type=float, default=3e-4)
    p_train.add_argument("--log-every", type=int, default=50)
    p_train.add_argument("--eval-every", type=int, default=200)

    p_gen = sub.add_parser("generate", help="Generate from trained model")
    p_gen.add_argument("--prompt", default="To be or not to be")
    p_gen.add_argument("--max-new", type=int, default=200)
    p_gen.add_argument("--temperature", type=float, default=0.8)
    p_gen.add_argument("--top-k", type=int, default=50)
    p_gen.add_argument("--top-p", type=float, default=0.9)
    p_gen.add_argument("--rep-penalty", type=float, default=1.15)

    args = parser.parse_args()

    if args.cmd == "prepare":
        prepare(args.text, args.vocab)
    elif args.cmd == "train":
        train(args)
    elif args.cmd == "generate":
        generate(args)


if __name__ == "__main__":
    main()
