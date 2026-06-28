"""
model.py
========
Llama 3-style transformer with:
  - RoPE (rotary position embeddings)
  - GQA (grouped query attention)
  - RMSNorm
  - SwiGLU feed-forward
  - Optional KV cache for fast generation
  - Optional sliding window attention

KEY BUG FIXES from notebook version:
  1. `generate()` had `for token in set(x[0].tolist())` — `x` undefined.
     Fixed: use `idx` (the actual variable name).
  2. `forward()` had `self.pos += T` side-effect, causing position drift
     during training. Fixed: position tracking is ONLY in cache state,
     forward computes pos from cache state explicitly.
  3. Repetition penalty applied to ALL past tokens. Fixed: only last N tokens.
  4. KV cache truncation logic cleaned up.

DESIGN: Forward pass is PURE — no hidden state mutation. Cache passed
explicitly. This makes training deterministic and generation testable.
"""
from __future__ import annotations
import math
from typing import Optional, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig


# ============================================================
# RoPE — Rotary Position Embeddings
# ============================================================
def build_rope_cache(head_dim: int, max_seq: int, theta: float = 10_000.0,
                     device=None, dtype=torch.float32,
                     rope_scaling: Optional[dict] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Precompute sin/cos for RoPE.

    Standard RoPE: frequencies decay exponentially with dim index.
    For Llama 3: theta=500_000 instead of 10_000 (longer-context friendly).

    Llama 3.1+ also uses RoPE SCALING (rope_scaling config) for long context.
    When rope_scaling is provided with rope_type="llama3", we apply piecewise
    frequency adjustment to keep the model coherent at long contexts.

    Returns:
        sin: (max_seq, head_dim/2)
        cos: (max_seq, head_dim/2)
    """
    assert head_dim % 2 == 0, "head_dim must be even for RoPE"
    half = head_dim // 2

    # Base inverse frequencies (vanilla RoPE)
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=dtype, device=device) / half))

    # Apply Llama 3 RoPE scaling if configured
    if rope_scaling is not None and rope_scaling.get("rope_type") == "llama3":
        inv_freq = _apply_llama3_rope_scaling(inv_freq, rope_scaling)

    positions = torch.arange(max_seq, dtype=dtype, device=device)  # (max_seq,)
    angles = torch.outer(positions, inv_freq)  # (max_seq, half)
    return torch.sin(angles), torch.cos(angles)


def _apply_llama3_rope_scaling(inv_freq: torch.Tensor, rope_scaling: dict) -> torch.Tensor:
    """
    Apply Llama 3 piecewise RoPE frequency scaling.

    For each frequency, classify by wavelength:
      - High freq (short wavelength): keep as-is
      - Low freq (long wavelength):   divide by factor
      - Medium freq:                  smooth interpolation

    Reference: transformers/modeling_rope_utils.py (Llama 3 scaling type)
    """
    factor = rope_scaling["factor"]
    low_freq_factor = rope_scaling["low_freq_factor"]
    high_freq_factor = rope_scaling["high_freq_factor"]
    old_context_len = rope_scaling["original_max_position_embeddings"]

    low_freq_wavelen = old_context_len / low_freq_factor
    high_freq_wavelen = old_context_len / high_freq_factor

    wavelen = 2 * math.pi / inv_freq

    # Divide frequencies by factor where wavelength > low_freq_wavelen
    inv_freq_llama = torch.where(
        wavelen > low_freq_wavelen,
        inv_freq / factor,
        inv_freq,
    )

    # Smooth interpolation in the medium-frequency band
    smooth_factor = (old_context_len / wavelen - low_freq_factor) / (
        high_freq_factor - low_freq_factor
    )
    smoothed_inv_freq = (1 - smooth_factor) * inv_freq_llama / factor + smooth_factor * inv_freq_llama

    is_medium_freq = (wavelen >= high_freq_wavelen) & (wavelen <= low_freq_wavelen)
    inv_freq_llama = torch.where(is_medium_freq, smoothed_inv_freq, inv_freq_llama)

    return inv_freq_llama


def apply_rope(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor,
               positions: torch.Tensor) -> torch.Tensor:
    """
    Apply RoPE to query or key tensor.

    Args:
        x:   (B, n_heads, T, head_dim)
        sin: (max_seq, head_dim/2)
        cos: (max_seq, head_dim/2)
        positions: (T,) — absolute positions for each timestep

    Returns:
        Rotated tensor of same shape.
    """
    # Gather sin/cos at the requested positions
    sin_p = sin[positions]  # (T, head_dim/2)
    cos_p = cos[positions]

    # Reshape for broadcasting: (1, 1, T, head_dim/2)
    sin_p = sin_p.unsqueeze(0).unsqueeze(0)
    cos_p = cos_p.unsqueeze(0).unsqueeze(0)

    # Split x into pairs: (B, H, T, head_dim/2, 2)
    x1, x2 = x.chunk(2, dim=-1)  # split last dim in half

    # Rotation: [x1, x2] -> [x1*cos - x2*sin, x1*sin + x2*cos]
    rotated = torch.cat([
        x1 * cos_p - x2 * sin_p,
        x1 * sin_p + x2 * cos_p,
    ], dim=-1)
    return rotated


# ============================================================
# RMSNorm — root mean square normalization (Llama 3 standard)
# ============================================================
class RMSNorm(nn.Module):
    """
    RMSNorm = x / RMS(x) * weight
    where RMS(x) = sqrt(mean(x^2) + eps)

    Cheaper than LayerNorm (no mean subtraction, no bias).
    Used in Llama 1/2/3, Qwen, Mistral.
    """
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute in float32 for numerical stability, even when input is float16/bfloat16
        orig_dtype = x.dtype
        x_f32 = x.to(torch.float32)
        rms = x_f32.pow(2).mean(dim=-1, keepdim=True)
        x_normed = x_f32 * torch.rsqrt(rms + self.eps)
        return (self.weight * x_normed).to(orig_dtype)


# ============================================================
# SwiGLU Feed-Forward Network (Llama 3 standard)
# ============================================================
class SwiGLU(nn.Module):
    """
    SwiGLU(x) = (Swish(W_gate @ x)) * (W_up @ x), then W_down

    Three linear layers (gate, up, down) — no bias.
    Swish(x) = x * sigmoid(x) — same as SiLU in PyTorch.

    This replaces the standard 2-layer MLP. Empirically ~10-15% better
    perplexity at same param budget (per Touvron et al. 2023).
    """
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


# ============================================================
# Attention block with GQA + KV cache
# ============================================================
class Attention(nn.Module):
    """
    Grouped-Query Attention (GQA):
      - Q has n_heads
      - K, V have n_kv_heads (shared across multiple Q heads via repeat_interleave)

    Why GQA: reduces KV cache memory 4-8x with minimal quality loss.
    Llama 3 8B: 32 query heads, 8 kv heads (4:1 ratio).
    """
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.head_dim = cfg.head_dim
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_groups = cfg.n_kv_groups

        # QKV may have bias (Qwen 2.5) or not (Llama 3)
        # Output projection: NEVER has bias in either family
        qkv_bias = cfg.attention_qkv_bias
        self.q_proj = nn.Linear(cfg.dim, cfg.n_heads * cfg.head_dim, bias=qkv_bias)
        self.k_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * cfg.head_dim, bias=qkv_bias)
        self.v_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * cfg.head_dim, bias=qkv_bias)
        self.o_proj = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        sin: torch.Tensor,
        cos: torch.Tensor,
        positions: torch.Tensor,
        cache_k: Optional[torch.Tensor] = None,
        cache_v: Optional[torch.Tensor] = None,
        is_causal: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, T, dim)
            sin, cos: (max_seq, head_dim/2) RoPE precomputed
            positions: (T,) absolute positions
            cache_k, cache_v: optional previous KV cache, each (B, n_kv_heads, T_past, head_dim)
            is_causal: whether to apply causal mask

        Returns:
            out: (B, T, dim)
            new_cache_k, new_cache_v: updated cache (or None if cache disabled)
        """
        B, T, _ = x.shape

        # Project Q, K, V
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        # q: (B, n_heads, T, head_dim)
        # k, v: (B, n_kv_heads, T, head_dim)

        # Apply RoPE to Q and K (NOT to V)
        q = apply_rope(q, sin, cos, positions)
        k = apply_rope(k, sin, cos, positions)

        # Append to KV cache if provided
        if cache_k is not None:
            k = torch.cat([cache_k, k], dim=2)
            v = torch.cat([cache_v, v], dim=2)

        # Sliding window eviction (if configured)
        if self.cfg.use_sliding_window:
            window = self.cfg.sliding_window_size
            sink = self.cfg.attention_sink_size
            if k.size(2) > window + sink:
                k = torch.cat([k[:, :, :sink], k[:, :, -window:]], dim=2)
                v = torch.cat([v[:, :, :sink], v[:, :, -window:]], dim=2)

        # GQA: expand kv heads to match q heads via repeat
        k_expanded = k.repeat_interleave(self.n_groups, dim=1)
        v_expanded = v.repeat_interleave(self.n_groups, dim=1)

        # Causal attention via SDPA
        # Note: when cache present, key length > query length. SDPA's is_causal flag
        # assumes square attention, so we need to be careful. For T_q=1 (generation),
        # causal mask is trivially satisfied (single query attends to all past).
        # For T_q>1 (training), is_causal=True is correct because keys = queries.
        if cache_k is None or T == 1:
            attn_out = F.scaled_dot_product_attention(
                q, k_expanded, v_expanded,
                is_causal=(is_causal and cache_k is None and T > 1),
            )
        else:
            # Mixed case: T_q > 1 with cache. Build explicit mask.
            T_kv = k_expanded.size(2)
            T_past = T_kv - T
            # Allow each query to attend to all past + own self + earlier in current chunk
            mask = torch.ones(T, T_kv, device=x.device, dtype=torch.bool).tril(diagonal=T_past)
            attn_out = F.scaled_dot_product_attention(
                q, k_expanded, v_expanded,
                attn_mask=mask,
                is_causal=False,
            )

        # Reshape and project
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, -1)
        out = self.o_proj(attn_out)

        # Return updated cache (NOT detached — let caller decide)
        return out, k, v


# ============================================================
# Transformer Block
# ============================================================
class TransformerBlock(nn.Module):
    """Pre-norm transformer block: x = x + Attn(Norm(x)); x = x + FFN(Norm(x))"""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim, eps=cfg.rms_norm_eps)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.dim, eps=cfg.rms_norm_eps)
        self.ffn = SwiGLU(cfg.dim, cfg.ffn_hidden_dim)

    def forward(self, x, sin, cos, positions, cache_k=None, cache_v=None):
        attn_out, new_k, new_v = self.attn(
            self.attn_norm(x), sin, cos, positions, cache_k, cache_v
        )
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, new_k, new_v


# ============================================================
# Full GPT model
# ============================================================
class GPT(nn.Module):
    """
    Llama 3-style decoder-only transformer.

    Forward pass is PURE (no hidden state mutation). Caller manages KV cache
    explicitly via `init_cache` / passing `cache` to forward.
    """
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        self.tok_embeddings = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.dim, eps=cfg.rms_norm_eps)

        # LM head: either separate weight, or tied to embedding
        # Tied embedding saves vocab*dim params (huge for small models with big vocab)
        # Llama 3.2 1B uses tied; Llama 3 8B does not.
        if cfg.tie_word_embeddings:
            self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
            # Tie the weights — same tensor referenced by both
            self.lm_head.weight = self.tok_embeddings.weight
        else:
            self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)

        # Precompute RoPE sin/cos table once. Register as buffer (moves with .to(device))
        sin, cos = build_rope_cache(
            head_dim=cfg.head_dim,
            max_seq=cfg.block_size * 4,  # extra headroom for cached generation
            theta=cfg.rope_theta,
            rope_scaling=cfg.rope_scaling,
        )
        self.register_buffer("rope_sin", sin, persistent=False)
        self.register_buffer("rope_cos", cos, persistent=False)

        # Init weights (small std for stability)
        self.apply(self._init_weights)

        # Re-tie after init (apply may have re-initialized them separately)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, RMSNorm):
            # RMSNorm weights default to 1.0 (gain). After to_empty() they're
            # garbage, so we MUST re-initialize to 1.0 explicitly.
            nn.init.ones_(m.weight)

    def rebuild_rope_buffers(self):
        """
        Rebuild RoPE sin/cos buffers from scratch.

        CRITICAL: Must be called after to_empty() materialization, because
        register_buffer values created on meta device are NOT preserved by
        to_empty() — only shape/dtype is preserved, the values are
        uninitialized memory after materialization.

        This is the buffer equivalent of _init_weights for parameters.
        """
        device = self.rope_sin.device
        dtype = self.rope_sin.dtype
        sin, cos = build_rope_cache(
            head_dim=self.cfg.head_dim,
            max_seq=self.cfg.block_size * 4,
            theta=self.cfg.rope_theta,
            device=device,
            dtype=dtype,
            rope_scaling=self.cfg.rope_scaling,
        )
        # Copy values into existing buffers (preserve identity)
        self.rope_sin.copy_(sin)
        self.rope_cos.copy_(cos)

    def init_cache(self, batch_size: int, device, dtype=torch.float32) -> List:
        """Create empty KV cache list. Returns list of (k_cache, v_cache) tuples = (None, None)."""
        return [(None, None) for _ in range(self.cfg.n_layers)]

    def forward(
        self,
        idx: torch.Tensor,                          # (B, T)
        cache: Optional[List] = None,              # list of per-layer (k, v) tuples
        positions: Optional[torch.Tensor] = None,   # (T,) override; defaults to 0..T-1
    ) -> Tuple[torch.Tensor, List]:
        """
        Returns:
            logits: (B, T, vocab_size)
            new_cache: updated KV cache list (or None if cache wasn't provided)
        """
        B, T = idx.shape

        # Determine positions
        if positions is None:
            if cache is not None and cache[0][0] is not None:
                # Continue from where cache left off
                T_past = cache[0][0].size(2)
                positions = torch.arange(T_past, T_past + T, device=idx.device)
            else:
                positions = torch.arange(0, T, device=idx.device)

        x = self.tok_embeddings(idx)

        new_cache = [] if cache is not None else None
        for i, layer in enumerate(self.layers):
            ck, cv = cache[i] if cache is not None else (None, None)
            x, new_k, new_v = layer(x, self.rope_sin, self.rope_cos, positions, ck, cv)
            if cache is not None:
                new_cache.append((new_k, new_v))

        x = self.norm(x)
        logits = self.lm_head(x)
        return logits, new_cache

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,                # (B, T_prompt)
        max_new_tokens: int = 200,
        temperature: float = 1.0,
        top_k: Optional[int] = 50,
        top_p: Optional[float] = 0.9,
        repetition_penalty: float = 1.0, 
        repetition_context: int = 64,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Autoregressive generation with KV cache.

        Args:
            idx: (B, T_prompt) prompt token IDs
            max_new_tokens: how many tokens to generate
            temperature: sampling temperature (1.0 = no change, <1 = sharper, >1 = softer)
            top_k: keep only top-k logits per step (None = disabled)
            top_p: keep top tokens whose cumulative prob ≤ top_p (None = disabled)
            repetition_penalty: penalty for tokens in `repetition_context` recent ones
            repetition_context: how many recent tokens to apply rep penalty to
            eos_token_id: stop if generated

        Returns:
            (B, T_prompt + N_generated) — concatenated tokens
        """
        self.eval()
        B = idx.size(0)
        cache = self.init_cache(B, idx.device)

        # Prefill: process the entire prompt
        # We pass the full prompt; cache fills up.
        logits, cache = self.forward(idx, cache=cache)
        # Only need the last position's logits for next-token prediction
        next_logits = logits[:, -1, :]

        out_tokens = idx
        for step in range(max_new_tokens):  
            # Apply repetition penalty (only on recent tokens)
            if repetition_penalty != 1.0:
                recent = out_tokens[:, -repetition_context:]
                # FIX: use `out_tokens` (the actual variable), not undefined `x`
                for b in range(B):
                    for tok in set(recent[b].tolist()):
                        if next_logits[b, tok] > 0:
                            next_logits[b, tok] /= repetition_penalty
                        else:
                            next_logits[b, tok] *= repetition_penalty

            # Temperature
            if temperature != 1.0:
                next_logits = next_logits / temperature

            # Top-k filtering
            if top_k is not None and top_k > 0:
                vals, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                threshold = vals[:, -1:].expand_as(next_logits)
                next_logits = torch.where(next_logits < threshold,
                                          torch.full_like(next_logits, -float("inf")),
                                          next_logits)

            # Top-p (nucleus) filtering
            if top_p is not None and 0 < top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(next_logits, descending=True, dim=-1)
                probs = F.softmax(sorted_logits, dim=-1)
                cumprobs = probs.cumsum(dim=-1)
                # Keep at least 1 token; remove tokens past top-p
                remove = cumprobs > top_p
                # Shift right so first token always kept
                remove[:, 1:] = remove[:, :-1].clone()
                remove[:, 0] = False
                sorted_logits[remove] = -float("inf")
                # Scatter back to original order
                next_logits = torch.zeros_like(next_logits).scatter_(
                    -1, sorted_idx, sorted_logits
                )

            # Sample
            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)  # (B, 1)
            out_tokens = torch.cat([out_tokens, next_token], dim=1)

            # Early stop on EOS
            if eos_token_id is not None and (next_token == eos_token_id).all():
                break

            # Forward only the new token, with cache
            logits, cache = self.forward(next_token, cache=cache)
            next_logits = logits[:, -1, :]

        return out_tokens


# ============================================================
# Self-test
# ============================================================
if __name__ == "__main__":
    cfg = ModelConfig.toy()
    model = GPT(cfg)
    print(f"Created model with {sum(p.numel() for p in model.parameters()):,} parameters")

    # Forward pass test
    idx = torch.randint(0, cfg.vocab_size, (2, 16))
    logits, cache = model(idx, cache=model.init_cache(2, idx.device))
    print(f"Forward pass: input {idx.shape} -> logits {logits.shape}")
    assert logits.shape == (2, 16, cfg.vocab_size)

    # Generation test (should not crash with NameError now!)
    prompt = torch.randint(0, cfg.vocab_size, (1, 5))
    out = model.generate(prompt, max_new_tokens=20, temperature=1.0, top_k=10, top_p=0.9)
    print(f"Generation: prompt {prompt.shape} -> output {out.shape}")
    assert out.shape == (1, 25)

    print("\n✓ All architecture self-tests passed")
    print("*"*40)
    for name, p in model.state_dict().items():
        try:
            if name.split('.')[0] != 'layers':
                print(f"{name:30s}-->{str(tuple(p.shape)):10s},tp->{str(p.dtype):10s},dev->{str(p.device):10s}")
            elif name.split('.')[1] == '0':
                print(f"{name:30s}-->{str(tuple(p.shape)):10s},tp->{str(p.dtype):10s},dev->{str(p.device):10s}")
        except Exception as e:
            print(f"excep - {e}")
            
    print("*"*40)
