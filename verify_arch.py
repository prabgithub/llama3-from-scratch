"""
verify_arch.py — Phase 2A
=========================
Architecture parity verification for Llama 3 8B.

Goal: BEFORE downloading 16GB of weights, confirm our architecture
can correctly instantiate and forward-pass at Llama 3 8B scale.

What this checks:
1. Can we instantiate 8B model? (param count match)
2. Forward pass succeeds? (shapes propagate correctly)
3. KV cache works at scale?
4. Memory footprint reasonable?

If all pass: ready for Phase 2B (weight download + load)
If any fail: bug to fix before downloading

Run:
    python verify_arch.py
    python verify_arch.py --model llama3-8b   # explicit
    python verify_arch.py --model qwen2.5-7b  # alternative
"""
from __future__ import annotations
import argparse
import gc
import sys
import time

import torch

from config import ModelConfig
from model import GPT


def get_model_config(name: str):
    """Get config for the chosen reference model."""
    if name == "llama3-8b":
        cfg = ModelConfig.llama3_8b()
        expected_params = 8_030_261_248  # ~8.03B
        return cfg, expected_params
    elif name == "llama3.2-1b":
        cfg = ModelConfig.llama3_2_1b()
        expected_params = 1_235_814_400  # ~1.24B
        return cfg, expected_params
    elif name == "qwen2.5-7b":
        cfg = ModelConfig.qwen25_7b()
        expected_params = 7_615_616_512
        return cfg, expected_params
    elif name == "qwen2.5-3b":
        cfg = ModelConfig.qwen25_3b()
        expected_params = 3_085_938_688  # ~3.09B
        return cfg, expected_params
    elif name == "qwen2.5-1.5b":
        cfg = ModelConfig.qwen25_15b()
        expected_params = 1_543_714_304  # ~1.54B
        return cfg, expected_params
    else:
        raise ValueError(f"Unknown model: {name}")


def check_memory_fit(cfg: ModelConfig, expected_params: int):
    """Estimate memory requirements."""
    # Each parameter in FP16 = 2 bytes
    weights_gb = expected_params * 2 / 1e9

    # Forward pass activations rough estimate (depends on batch and seq length)
    # ~ batch * seq * dim * n_layers * 4 (rough multiplier for residuals)
    batch, seq = 1, 128  # conservative for verification
    activations_gb = batch * seq * cfg.dim * cfg.n_layers * 4 * 2 / 1e9  # FP16

    # KV cache: batch * n_layers * 2 (k, v) * n_kv_heads * head_dim * seq * 2 bytes
    kv_cache_gb = batch * cfg.n_layers * 2 * cfg.n_kv_heads * cfg.head_dim * seq * 2 / 1e9

    total_gb = weights_gb + activations_gb + kv_cache_gb

    print(f"\n=== MEMORY ESTIMATE (FP16, batch=1, seq={seq}) ===")
    print(f"  Weights      : {weights_gb:>6.2f} GB")
    print(f"  Activations  : {activations_gb:>6.2f} GB (very rough)")
    print(f"  KV cache     : {kv_cache_gb:>6.4f} GB")
    print(f"  Total        : {total_gb:>6.2f} GB")
    return total_gb


def check_param_count(cfg: ModelConfig, expected_params: int) -> bool:
    """Verify our config matches expected param count without instantiating."""
    estimated = cfg.param_count_estimate()
    diff_pct = abs(estimated - expected_params) / expected_params * 100

    print(f"\n=== PARAM COUNT CHECK ===")
    print(f"  Expected   : {expected_params:>15,}")
    print(f"  Estimated  : {estimated:>15,}")
    print(f"  Difference : {diff_pct:>14.2f}%")

    if diff_pct > 5.0:
        print(f"  ❌ FAIL: > 5% off. Architecture mismatch.")
        return False
    print(f"  ✓ PASS: within 5%")
    return True


def check_instantiation(cfg: ModelConfig, device: str, dtype: torch.dtype) -> torch.nn.Module:
    """Try to actually create the model in memory."""
    print(f"\n=== INSTANTIATING ON {device} (dtype={dtype}) ===")
    t0 = time.time()
    try:
        # For large models, use meta device + to_empty pattern to avoid 2x memory peak
        # NOTE: to_empty(device=...) only takes device. dtype set separately.
        if device == "cuda":
            with torch.device("meta"):
                model = GPT(cfg)
            model = model.to_empty(device=device)
            # Convert to target dtype AFTER materialization
            model = model.to(dtype=dtype)
            # Re-init weights since to_empty leaves them uninitialized (random garbage)
            model.apply(model._init_weights)
            # CRITICAL: Rebuild RoPE buffers (sin/cos) - they were on meta device
            # so to_empty() left them as uninitialized memory.
            model.rebuild_rope_buffers()
            # CRITICAL: Re-tie embeddings AFTER init (apply created separate tensors)
            if cfg.tie_word_embeddings:
                model.lm_head.weight = model.tok_embeddings.weight
        else:
            model = GPT(cfg).to(device=device, dtype=dtype)
        elapsed = time.time() - t0
    except torch.cuda.OutOfMemoryError as e:
        print(f"  ❌ OOM during instantiation: {e}")
        return None
    except Exception as e:
        print(f"  ❌ Failed: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return None

    n_params = sum(p.numel() for p in model.parameters())
    # For tied embeddings, p.numel() may double-count if not careful — use unique
    n_unique_params = sum(p.numel() for p in {id(p): p for p in model.parameters()}.values())
    print(f"  ✓ Created in {elapsed:.1f}s")
    print(f"  Total params (counted): {n_params:,}")
    print(f"  Unique params:          {n_unique_params:,}")
    if cfg.tie_word_embeddings:
        # Verify tying actually worked
        tied = (model.lm_head.weight.data_ptr() == model.tok_embeddings.weight.data_ptr())
        print(f"  Tied embeddings:        {'✓ TIED' if tied else '❌ NOT TIED (BUG!)'}")

    if device == "cuda":
        mem_gb = torch.cuda.memory_allocated() / 1e9
        free_gb = (torch.cuda.get_device_properties(0).total_memory -
                   torch.cuda.memory_allocated()) / 1e9
        print(f"  GPU memory used: {mem_gb:.2f} GB")
        print(f"  GPU memory free: {free_gb:.2f} GB")
    return model


def check_forward_pass(model, cfg: ModelConfig, device: str, dtype: torch.dtype):
    """Run a forward pass with realistic batch and verify output shape."""
    print(f"\n=== FORWARD PASS TEST ===")
    batch, seq = 1, 128
    idx = torch.randint(0, cfg.vocab_size, (batch, seq), device=device)

    # No cache (training-style)
    print(f"  Test 1: No cache, batch={batch}, seq={seq}")
    try:
        with torch.no_grad():
            t0 = time.time()
            logits, _ = model(idx)
            elapsed = time.time() - t0
        expected_shape = (batch, seq, cfg.vocab_size)
        assert logits.shape == expected_shape, f"Got {logits.shape}, expected {expected_shape}"
        assert logits.dtype == dtype, f"Got {logits.dtype}, expected {dtype}"
        assert torch.isfinite(logits).all(), "Logits contain NaN/Inf!"
        print(f"  ✓ Output shape: {logits.shape}, dtype: {logits.dtype}")
        print(f"  ✓ Forward time: {elapsed*1000:.0f}ms")
        print(f"  ✓ Logits range: [{logits.min().item():.3f}, {logits.max().item():.3f}]")
    except Exception as e:
        print(f"  ❌ FAIL: {type(e).__name__}: {e}")
        return False

    # With cache (generation-style)
    print(f"\n  Test 2: With KV cache (incremental decoding)")
    try:
        with torch.no_grad():
            cache = model.init_cache(batch, device)
            # Prefill
            logits, cache = model(idx, cache=cache)
            # Single-token decode (simulate generation step)
            next_idx = torch.randint(0, cfg.vocab_size, (batch, 1), device=device)
            t0 = time.time()
            logits2, cache = model(next_idx, cache=cache)
            elapsed = time.time() - t0
        assert logits2.shape == (batch, 1, cfg.vocab_size)
        # Cache should grow by 1
        cached_len = cache[0][0].size(2)
        assert cached_len == seq + 1, f"Cache length {cached_len}, expected {seq + 1}"
        print(f"  ✓ Cache grows correctly: {seq} → {cached_len}")
        print(f"  ✓ Single-token decode: {elapsed*1000:.1f}ms")
    except Exception as e:
        print(f"  ❌ FAIL: {type(e).__name__}: {e}")
        return False

    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="llama3.2-1b",
                        choices=["llama3-8b", "llama3.2-1b",
                                 "qwen2.5-7b", "qwen2.5-3b", "qwen2.5-1.5b"])
    parser.add_argument("--device", default="auto",
                        choices=["auto", "cuda", "cpu"])
    parser.add_argument("--dtype", default="float16",
                        choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--skip-instantiate", action="store_true",
                        help="Only do param count check, don't create model")
    args = parser.parse_args()

    # Resolve device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    dtype = {"float16": torch.float16,
             "bfloat16": torch.bfloat16,
             "float32": torch.float32}[args.dtype]

    print(f"╔════════════════════════════════════════════╗")
    print(f"║  Phase 2A: Architecture Parity Verification ║")
    print(f"╚════════════════════════════════════════════╝")
    print(f"Model:  {args.model}")
    print(f"Device: {device}")
    print(f"Dtype:  {dtype}")

    # Clear any prior GPU state
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        free = (total - torch.cuda.memory_allocated() / 1e9)
        print(f"\nGPU: {torch.cuda.get_device_name(0)}")
        print(f"  Total memory: {total:.2f} GB")
        print(f"  Free now    : {free:.2f} GB")

    cfg, expected = get_model_config(args.model)

    # Summary of config
    print(f"\n=== CONFIG ===")
    print(f"  vocab_size      : {cfg.vocab_size:>10,}")
    print(f"  dim             : {cfg.dim:>10,}")
    print(f"  n_layers        : {cfg.n_layers:>10}")
    print(f"  n_heads / n_kv  : {cfg.n_heads} / {cfg.n_kv_heads}")
    print(f"  head_dim        : {cfg.head_dim:>10}")
    print(f"  ffn_hidden_dim  : {cfg.ffn_hidden_dim:>10,}")
    print(f"  block_size      : {cfg.block_size:>10,}")
    print(f"  rope_theta      : {cfg.rope_theta:>10,.0f}")

    # Step 1: Param count
    if not check_param_count(cfg, expected):
        print("\n❌ Param count check failed. Fix architecture before proceeding.")
        sys.exit(1)

    # Step 2: Memory estimate
    check_memory_fit(cfg, expected)

    # Step 3: Instantiate (optional, can skip for quick check)
    if args.skip_instantiate:
        print("\n--skip-instantiate flag set, stopping here.")
        return

    if device == "cuda":
        torch.cuda.empty_cache()
        free_gb = (torch.cuda.get_device_properties(0).total_memory -
                   torch.cuda.memory_allocated()) / 1e9
        print(f"\n  Available GPU memory: {free_gb:.2f} GB")

    model = check_instantiation(cfg, device, dtype)
    if model is None:
        print("\n❌ Instantiation failed. Likely OOM.")
        print("Try: --dtype bfloat16 or --skip-instantiate")
        sys.exit(1)

    # Step 4: Forward pass
    if not check_forward_pass(model, cfg, device, dtype):
        print("\n❌ Forward pass failed.")
        sys.exit(1)

    # Cleanup
    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    print(f"\n╔════════════════════════════════════════════╗")
    print(f"║  ✓ ALL PHASE 2A CHECKS PASSED              ║")
    print(f"║  Architecture is ready for weight loading  ║")
    print(f"╚════════════════════════════════════════════╝")


if __name__ == "__main__":
    main()
