"""
data.py
=======
Memory-efficient streaming dataset for pre-tokenized text.

Workflow:
  1. Tokenize entire Shakespeare corpus once → save as .ids file (uint16)
  2. Stream sliding windows of (block_size + 1) tokens during training
     (input = first block_size, target = shifted by 1)

Why uint16: vocab < 65536, so each token fits in 2 bytes.
For Llama 3 (vocab=128256) we'll need uint32 — config detects automatically.
"""
from __future__ import annotations
import os
import struct
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset


# ============================================================
# Tokenize file → memmap-friendly binary
# ============================================================
def tokenize_to_file(text_path: str, tokenizer, output_path: str,
                     dtype: str = "uint16") -> int:
    """
    Read text, encode with tokenizer, save to binary .ids file.

    Format:
      First 4 bytes: dtype indicator (0 = uint16, 1 = uint32)
      Then: contiguous token IDs

    Returns total number of tokens.
    """
    with open(text_path, "rb") as f:
        data = f.read()

    print(f"Tokenizing {len(data):,} bytes from {text_path}")
    ids = tokenizer.encode(data)
    n_tokens = len(ids)
    print(f"Got {n_tokens:,} tokens")

    np_dtype = np.uint16 if dtype == "uint16" else np.uint32
    max_id = max(ids) if ids else 0
    if dtype == "uint16" and max_id >= 65536:
        raise ValueError(f"Max token ID {max_id} doesn't fit in uint16. Use uint32.")

    arr = np.array(ids, dtype=np_dtype)
    arr.tofile(output_path)
    print(f"Saved to {output_path} ({arr.nbytes:,} bytes, dtype={np_dtype.__name__})")
    return n_tokens


# ============================================================
# Streaming dataset
# ============================================================
class TokenStreamDataset(Dataset):
    """
    Reads pre-tokenized .ids file via numpy memmap.
    Each __getitem__ returns a (block_size + 1) chunk; train.py splits into x, y.

    For an N-token corpus and block_size B, we have N - B possible windows.
    With train/val split, we partition by token offset.
    """

    def __init__(self, ids_path: str, block_size: int, dtype: str = "uint16",
                 split: str = "train", train_frac: float = 0.9):
        self.ids_path = ids_path
        self.block_size = block_size
        np_dtype = np.uint16 if dtype == "uint16" else np.uint32

        # Memmap so we don't load everything into RAM
        self.tokens = np.memmap(ids_path, dtype=np_dtype, mode="r")
        n_total = len(self.tokens)
        split_idx = int(train_frac * n_total)

        if split == "train":
            self.start = 0
            self.end = split_idx
        elif split == "val":
            self.start = split_idx
            self.end = n_total
        else:
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")

        self.n_windows = max(0, (self.end - self.start) - block_size - 1)
        print(f"[{split}] {self.end - self.start:,} tokens → {self.n_windows:,} windows")

    def __len__(self):
        return self.n_windows

    def __getitem__(self, idx: int):
        # Pick a random offset for variety. (idx is just enumeration here.)
        offset = self.start + idx
        chunk = self.tokens[offset : offset + self.block_size + 1].astype(np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y


# ============================================================
# Quick sanity test
# ============================================================
if __name__ == "__main__":
    import tempfile
    from tokenizer import BPETokenizer

    # Make tiny corpus
    text = (b"To be or not to be, that is the question. "
            b"Whether 'tis nobler in the mind to suffer. ") * 50

    with tempfile.NamedTemporaryFile("wb", suffix=".txt", delete=False) as f:
        f.write(text)
        text_path = f.name

    # Train tokenizer
    tok = BPETokenizer(vocab_size=300)
    tok.train(text_path, verbose=False)

    # Tokenize to file
    ids_path = text_path + ".ids"
    n = tokenize_to_file(text_path, tok, ids_path, dtype="uint16")

    # Stream
    ds = TokenStreamDataset(ids_path, block_size=32, split="train")
    print(f"Train windows: {len(ds)}")
    x, y = ds[0]
    print(f"x shape: {x.shape}, y shape: {y.shape}")
    print(f"x[:8]: {x[:8].tolist()}")
    print(f"y[:8]: {y[:8].tolist()}")
    assert x.shape == (32,) and y.shape == (32,)
    # y should be x shifted by 1
    assert torch.equal(x[1:], y[:-1])

    print("\n✓ Data pipeline self-test passed")

    os.unlink(text_path)
    os.unlink(ids_path)
