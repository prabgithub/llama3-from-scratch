"""
tokenizer.py
============
Byte-level BPE tokenizer with:
  - Latin-1 byte encoding (Llama 3 / GPT-2 compatible approach)
  - Pre-tokenization regex (handles whitespace, punctuation, words)
  - Merge-rank based encoding (fast, O(N log N) per word)
  - Special tokens: <|bos|>, <|eos|>, <|pad|>, <|unk|>
  - JSON save/load with stable token ordering

KEY FIXES from notebook version:
  1. Vocab ordering: bytes 0-255 first, then merges in order, then specials.
     Original used sorted(set) which scrambled IDs across runs.
  2. Decoding: latin-1 byte mapping is reversible — `chr(b)` → `ord(c)`.
  3. Special tokens reserved with stable IDs.
  4. Pre-tokenization regex tightened (no extraneous whitespace inside class).

NOTE: This is byte-level BPE, NOT the same as Llama 3's tiktoken-based BPE.
That's intentional — we're training our own from Shakespeare corpus.
For Llama 3 weight loading later, we'll swap to its native tokenizer
(tiktoken with cl100k_base or Llama 3 specific vocab).
"""
from __future__ import annotations
import json
import re
from collections import Counter, defaultdict
from typing import List, Optional


# Special tokens — fixed at the END of vocab so byte IDs 0-255 stay clean
SPECIAL_TOKENS = ["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>"]


class BPETokenizer:
    """
    Byte-level BPE tokenizer.

    Vocab layout (stable across runs):
      IDs 0   - 255  : raw bytes (latin-1)
      IDs 256 - N    : learned merges in order
      IDs N+1 - N+4  : special tokens

    This makes the tokenizer deterministic — same training data → same IDs.
    """

    # Pre-tokenization regex (byte mode):
    #   [^\S\r\n]+   = whitespace except newlines (one or more)
    #   \r?\n        = newline (Windows or Unix)
    #   \S+          = any non-whitespace run
    _PRETOKEN_RE = re.compile(rb"[^\S\r\n]+|\r?\n|\S+")

    def __init__(self, vocab_size: int = 8000):
        if vocab_size < 256 + len(SPECIAL_TOKENS):
            raise ValueError(f"vocab_size must be >= {256 + len(SPECIAL_TOKENS)}")

        self.vocab_size = vocab_size
        self.target_merges = vocab_size - 256 - len(SPECIAL_TOKENS)

        self.merges: List[tuple] = []        # ordered list of (a, b) pairs
        self.merge_ranks: dict = {}          # {(a, b): rank} for fast lookup
        self.token_to_id: dict = {}
        self.id_to_token: dict = {}

        # Special token IDs (filled in after training)
        self.pad_id: Optional[int] = None
        self.bos_id: Optional[int] = None
        self.eos_id: Optional[int] = None
        self.unk_id: Optional[int] = None

    # ============================================================
    # Helpers
    # ============================================================
    @staticmethod
    def _read_bytes(path: str) -> bytes:
        with open(path, "rb") as f:
            return f.read()

    def _pre_tokenize(self, data: bytes) -> List[bytes]:
        """Split raw bytes into 'words' before BPE merging."""
        return self._PRETOKEN_RE.findall(data)

    @staticmethod
    def _word_to_symbols(word_bytes: bytes) -> List[str]:
        """Convert bytes to list of single-char strings via latin-1 (1-1 mapping)."""
        return [bytes([b]).decode("latin-1") for b in word_bytes]

    @staticmethod
    def _count_bigrams(word_freq: dict) -> dict:
        """Count adjacent symbol pairs across all words, weighted by word frequency."""
        bigrams = defaultdict(int)
        for symbols, freq in word_freq.items():
            for i in range(len(symbols) - 1):
                bigrams[(symbols[i], symbols[i + 1])] += freq
        return bigrams

    @staticmethod
    def _apply_merge(word_freq: dict, pair: tuple) -> dict:
        """Replace all occurrences of `pair` in word symbols with the merged token."""
        a, b = pair
        merged = a + b
        new_word_freq = {}
        for symbols, freq in word_freq.items():
            new_symbols = []
            i = 0
            while i < len(symbols):
                if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                    new_symbols.append(merged)
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            new_word_freq[tuple(new_symbols)] = new_word_freq.get(tuple(new_symbols), 0) + freq
        return new_word_freq

    # ============================================================
    # Training
    # ============================================================
    def train(self, path: str, verbose: bool = True):
        if verbose:
            print(f"Training tokenizer on: {path}")
            print(f"Target vocab: {self.vocab_size} (256 bytes + {self.target_merges} merges + {len(SPECIAL_TOKENS)} special)")

        data = self._read_bytes(path)
        words = self._pre_tokenize(data)
        if verbose:
            print(f"Pre-tokenized into {len(words):,} words ({len(set(words)):,} unique)")

        # Count word frequencies, store as tuple-of-symbols → freq
        word_freq = Counter()
        for w in words:
            symbols = tuple(self._word_to_symbols(w))
            word_freq[symbols] += 1

        # BPE training loop
        for step in range(self.target_merges):
            bigrams = self._count_bigrams(word_freq)
            if not bigrams:
                if verbose:
                    print(f"No more bigrams to merge at step {step}. Stopping early.")
                break

            best_pair, best_count = max(bigrams.items(), key=lambda kv: kv[1])
            if best_count < 2:
                if verbose:
                    print(f"Best bigram count = 1 at step {step}. Stopping early.")
                break

            self.merges.append(best_pair)
            self.merge_ranks[best_pair] = step
            word_freq = self._apply_merge(word_freq, best_pair)

            if verbose and (step + 1) % 500 == 0:
                print(f"  Merge {step + 1}/{self.target_merges}: {best_pair!r} (count={best_count})")

        self._build_vocab()
        if verbose:
            print(f"Training complete. Final vocab size: {len(self.token_to_id)}")

    def _build_vocab(self):
        """Build stable vocab: bytes (0-255) → merges → special tokens."""
        tokens = []

        # 1. Single-byte tokens (0-255)
        for i in range(256):
            tokens.append(bytes([i]).decode("latin-1"))

        # 2. Merged tokens, in merge order
        for a, b in self.merges:
            tokens.append(a + b)

        # 3. Special tokens
        for s in SPECIAL_TOKENS:
            tokens.append(s)

        # Build maps
        self.id_to_token = {i: t for i, t in enumerate(tokens)}
        self.token_to_id = {t: i for i, t in self.id_to_token.items()}

        # Cache special IDs
        self.pad_id = self.token_to_id["<|pad|>"]
        self.bos_id = self.token_to_id["<|bos|>"]
        self.eos_id = self.token_to_id["<|eos|>"]
        self.unk_id = self.token_to_id["<|unk|>"]

    # ============================================================
    # Encode / Decode
    # ============================================================
    def _encode_word(self, word_bytes: bytes) -> List[int]:
        """Apply BPE merges to a single word, return token IDs."""
        symbols = self._word_to_symbols(word_bytes)

        # Greedy lowest-rank merge until no more applicable
        while len(symbols) > 1:
            # Find pair with lowest rank
            best_pair = None
            best_rank = float("inf")
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                rank = self.merge_ranks.get(pair, float("inf"))
                if rank < best_rank:
                    best_rank = rank
                    best_pair = (i, pair)

            if best_pair is None or best_rank == float("inf"):
                break

            i, (a, b) = best_pair
            symbols = symbols[:i] + [a + b] + symbols[i + 2:]

        # Convert to IDs
        return [self.token_to_id.get(s, self.unk_id) for s in symbols]

    def encode(self, text, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        """
        Encode text (str or bytes) into token IDs.

        Args:
            text: str (will be UTF-8 encoded) or bytes
            add_bos: prepend <|bos|> token
            add_eos: append <|eos|> token
        """
        if isinstance(text, str):
            data = text.encode("utf-8")
        elif isinstance(text, bytes):
            data = text
        else:
            raise TypeError(f"text must be str or bytes, got {type(text)}")

        words = self._pre_tokenize(data)
        ids = []
        if add_bos:
            ids.append(self.bos_id)
        for w in words:
            ids.extend(self._encode_word(w))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, token_ids: List[int], skip_special: bool = True) -> bytes:
        """Decode token IDs back to raw bytes."""
        out = bytearray()
        for tid in token_ids:
            tok = self.id_to_token.get(tid)
            if tok is None:
                continue
            if skip_special and tok in SPECIAL_TOKENS:
                continue
            for ch in tok:
                out.append(ord(ch))
        return bytes(out)

    def decode_str(self, token_ids: List[int], skip_special: bool = True,
                   errors: str = "replace") -> str:
        """Decode token IDs to a UTF-8 string (for display)."""
        return self.decode(token_ids, skip_special).decode("utf-8", errors=errors)

    # ============================================================
    # Save / Load
    # ============================================================
    def save(self, path: str):
        obj = {
            "vocab_size": self.vocab_size,
            "merges": self.merges,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)
        print(f"Tokenizer saved to: {path}")

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        tok = cls(vocab_size=obj["vocab_size"])
        tok.merges = [tuple(m) for m in obj["merges"]]
        tok.merge_ranks = {pair: i for i, pair in enumerate(tok.merges)}
        tok._build_vocab()
        print(f"Tokenizer loaded from: {path}")
        return tok


# ============================================================
# Self-test
# ============================================================
if __name__ == "__main__":
    import os
    import tempfile

    # Create a tiny test corpus
    test_text = b"""To be or not to be, that is the question.
Whether 'tis nobler in the mind to suffer
the slings and arrows of outrageous fortune,
or to take arms against a sea of troubles.
"""

    with tempfile.NamedTemporaryFile("wb", suffix=".txt", delete=False) as f:
        f.write(test_text * 10)  # Repeat for more merges
        tmp_path = f.name

    try:
        # Train
        tok = BPETokenizer(vocab_size=512)  # 256 bytes + 252 merges + 4 specials
        tok.train(tmp_path, verbose=True)
        print(f"\nTrained vocab size: {len(tok.token_to_id)}")
        print(f"Special token IDs: pad={tok.pad_id}, bos={tok.bos_id}, "
              f"eos={tok.eos_id}, unk={tok.unk_id}")

        # Encode/decode roundtrip
        test_str = "To be or not to be"
        ids = tok.encode(test_str)
        decoded = tok.decode_str(ids)
        print(f"\nRound-trip test:")
        print(f"  Input:   {test_str!r}")
        print(f"  IDs:     {ids[:20]}{'...' if len(ids) > 20 else ''}")
        print(f"  Decoded: {decoded!r}")
        assert decoded == test_str, f"Round-trip failed: {decoded!r} != {test_str!r}"

        # Hindi + emoji test (latin-1 byte mapping should preserve)
        hindi = "हेलो hello 😊"
        ids2 = tok.encode(hindi)
        decoded2 = tok.decode_str(ids2)
        print(f"\nUTF-8 round-trip:")
        print(f"  Input:   {hindi!r}")
        print(f"  Decoded: {decoded2!r}")
        assert decoded2 == hindi, f"UTF-8 round-trip failed"

        # Save/load
        save_path = tmp_path + ".tok.json"
        tok.save(save_path)
        tok2 = BPETokenizer.load(save_path)
        assert tok2.encode(test_str) == ids, "Save/load mismatch"
        os.unlink(save_path)

        # BOS/EOS test
        ids_with_special = tok.encode(test_str, add_bos=True, add_eos=True)
        assert ids_with_special[0] == tok.bos_id
        assert ids_with_special[-1] == tok.eos_id
        # decode with skip_special should equal original
        assert tok.decode_str(ids_with_special, skip_special=True) == test_str

        print("\n✓ All tokenizer self-tests passed")

    finally:
        os.unlink(tmp_path)
