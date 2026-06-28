"""
config.py
=========
Single source of truth for model architecture.

Two presets:
- TOY: small, fast, for verifying training works on Shakespeare
- LLAMA3_8B: actual Llama 3 8B spec (for later weight loading)

Why this matters: by parameterizing everything, the SAME model code
runs in both modes. Once toy training proves the architecture works,
scaling to 8B is just a config change + more compute.
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    # Vocabulary
    vocab_size: int = 256       # toy: byte-level. Llama 3: 128_256

    # Architecture dimensions
    dim: int = 128              # embedding dim. Llama 3 8B: 4096
    n_layers: int = 4           # transformer blocks. Llama 3 8B: 32
    n_heads: int = 4            # attention heads. Llama 3 8B: 32
    n_kv_heads: int = 2         # GQA: kv heads (shared). Llama 3 8B: 8
    ffn_hidden_dim: int = 512   # MLP hidden. Llama 3 8B: 14_336 (SwiGLU specific)

    # Sequence length
    block_size: int = 128       # max context. Llama 3 8B: 8192

    # RoPE
    rope_theta: float = 10_000.0  # Llama 3: 500_000

    # Norms
    rms_norm_eps: float = 1e-5

    # Sliding window attention (optional)
    use_sliding_window: bool = False
    sliding_window_size: int = 128
    attention_sink_size: int = 4

    # Attention QKV bias
    # - Llama 3: False (no bias on Q/K/V projections)
    # - Qwen 2.5: True  (has bias on Q/K/V, but NOT on output projection)
    attention_qkv_bias: bool = False

    # Tied embeddings: lm_head shares weight with token embedding
    # - Llama 3 8B, 70B: False
    # - Llama 3.2 1B, 3B: True (saves vocab × dim params)
    # - Qwen 2.5 7B+: False
    # - Qwen 2.5 3B and smaller: True (need to verify per model)
    tie_word_embeddings: bool = False

    # RoPE scaling (Llama 3.1+ for long context)
    # None = vanilla RoPE
    # dict with rope_type="llama3" + factor/low_freq_factor/high_freq_factor/original_max_position_embeddings
    rope_scaling: Optional[dict] = None

    # Tied input/output embeddings
    # - Llama 3: False (separate lm_head)
    # - Qwen 2.5 7B: False
    # - Qwen 2.5 3B/1.5B: True (lm_head weight = embedding weight)
    # Saves ~vocab*dim params (~300M for Qwen 3B)
    tie_word_embeddings: bool = False

    @classmethod
    def toy(cls):
        """Tiny config for Shakespeare training verification."""
        return cls(
            vocab_size=256,        # byte-level
            dim=128,
            n_layers=4,
            n_heads=4,
            n_kv_heads=2,
            ffn_hidden_dim=512,
            block_size=128,
            rope_theta=10_000.0,
            use_sliding_window=False,
        )

    @classmethod
    def llama3_8b(cls):
        """Llama 3 8B exact specification (for future weight loading)."""
        return cls(
            vocab_size=128_256,
            dim=4_096,
            n_layers=32,
            n_heads=32,
            n_kv_heads=8,
            ffn_hidden_dim=14_336,
            block_size=8_192,
            rope_theta=500_000.0,
            use_sliding_window=False,  # Llama 3 base doesn't use SWA
            attention_qkv_bias=False,   # Llama 3 has NO bias
        )

    @classmethod
    def llama3_2_1b(cls):
        """Llama 3.2 1B — small, open-access, fits in 2 GB GPU.
        Uses tied embeddings (lm_head shares weight with token embedding).
        Uses Llama 3 RoPE scaling (factor=32 for long context)."""
        return cls(
            vocab_size=128_256,
            dim=2_048,
            n_layers=16,
            n_heads=32,
            n_kv_heads=8,
            ffn_hidden_dim=8_192,
            block_size=8_192,
            rope_theta=500_000.0,
            use_sliding_window=False,
            attention_qkv_bias=False,
            tie_word_embeddings=True,
            rope_scaling={
                "rope_type": "llama3",
                "factor": 32.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 8192,
            },
        )

    @classmethod
    def qwen25_7b(cls):
        """Qwen 2.5 7B exact specification (for future weight loading)."""
        return cls(
            vocab_size=152_064,
            dim=3_584,
            n_layers=28,
            n_heads=28,
            n_kv_heads=4,
            ffn_hidden_dim=18_944,
            block_size=32_768,
            rope_theta=1_000_000.0,
            use_sliding_window=False,
            attention_qkv_bias=True,    # Qwen 2.5 HAS bias on Q/K/V
        )

    @classmethod
    def qwen25_3b(cls):
        """Qwen 2.5 3B - good middle ground for limited GPU memory."""
        return cls(
            vocab_size=151_936,
            dim=2_048,
            n_layers=36,
            n_heads=16,
            n_kv_heads=2,
            ffn_hidden_dim=11_008,
            block_size=32_768,
            rope_theta=1_000_000.0,
            use_sliding_window=False,
            attention_qkv_bias=True,
            tie_word_embeddings=True,    # 3B has tied embeddings
        )

    @classmethod
    def qwen25_15b(cls):
        """Qwen 2.5 1.5B - most comfortable fit for 16GB GPU."""
        return cls(
            vocab_size=151_936,
            dim=1_536,
            n_layers=28,
            n_heads=12,
            n_kv_heads=2,
            ffn_hidden_dim=8_960,
            block_size=32_768,
            rope_theta=1_000_000.0,
            use_sliding_window=False,
            attention_qkv_bias=True,
            tie_word_embeddings=True,    # 1.5B has tied embeddings
        )

    def __post_init__(self):
        # Sanity checks
        assert self.dim % self.n_heads == 0, "dim must divide evenly by n_heads"
        assert self.n_heads % self.n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    @property
    def n_kv_groups(self) -> int:
        """How many query heads per kv head."""
        return self.n_heads // self.n_kv_heads

    def param_count_estimate(self) -> int:
        """Rough estimate of total parameters (excluding embeddings)."""
        # embedding: vocab * dim
        emb = self.vocab_size * self.dim
        # per block: 4 attn projections + 3 ffn projections (SwiGLU) + 2 norms
        attn_qkv_bias_extra = self.dim + 2 * (self.n_kv_heads * self.head_dim) if self.attention_qkv_bias else 0
        attn = self.dim * self.dim + 2 * self.dim * (self.n_kv_heads * self.head_dim) + self.dim * self.dim + attn_qkv_bias_extra
        ffn = 3 * self.dim * self.ffn_hidden_dim  # gate, up, down
        norms = 2 * self.dim
        per_block = attn + ffn + norms
        # final norm + lm head (tied or separate)
        head = self.dim + (0 if self.tie_word_embeddings else self.dim * self.vocab_size)
        return emb + self.n_layers * per_block + head


if __name__ == "__main__":
    toy = ModelConfig.toy()
    print(f"TOY config:")
    print(f"  dim={toy.dim}, layers={toy.n_layers}, heads={toy.n_heads}/{toy.n_kv_heads}")
    print(f"  vocab={toy.vocab_size}, block_size={toy.block_size}")
    print(f"  Estimated params: {toy.param_count_estimate():,}")

    print()
    llama = ModelConfig.llama3_8b()
    print(f"LLAMA 3 8B config:")
    print(f"  dim={llama.dim}, layers={llama.n_layers}, heads={llama.n_heads}/{llama.n_kv_heads}")
    print(f"  vocab={llama.vocab_size}, block_size={llama.block_size}")
    print(f"  Estimated params: {llama.param_count_estimate():,}")
