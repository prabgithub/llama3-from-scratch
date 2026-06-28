# Llama 3 From Scratch

Complete Llama 3 architecture implemented in pure PyTorch — from a toy training loop on Shakespeare up to loading real Llama 3.2 1B weights with **bit-exact parity against HuggingFace's reference implementation**.

No framework magic. No `AutoModel.from_pretrained()`. Every component built and verified from first principles.

---

## Parity Results

```
Model: Llama 3.2 1B  |  dtype: float32  |  device: CUDA

Embedding          max_diff = 0.000000  ✓
After layer  0     max_diff = 0.000000  ✓
After layer  1     max_diff = 0.000000  ✓
...
After layer 15     max_diff = 0.000000  ✓
Final norm         max_diff = 0.000000  ✓
Logits             max_diff = 0.000000  ✓
Top-1 next token:  MATCH               ✓
```

Zero divergence across all 16 layers. Every operation matches HuggingFace's `LlamaForCausalLM` to floating-point precision.

---

## What's Implemented

| Component | Details |
|---|---|
| **RoPE** | Vanilla + Llama 3.1 piecewise frequency scaling for long context |
| **GQA** | Grouped-Query Attention — n_heads Q, n_kv_heads K/V with repeat_interleave |
| **RMSNorm** | float32 upcast for numerical stability, works with fp16/bf16 input |
| **SwiGLU** | gate × SiLU(up), then down — no bias, as per Llama 3 spec |
| **KV Cache** | Explicit, pure — no hidden state mutation, fully testable |
| **Sliding Window Attention** | Optional, with attention sinks |
| **Tied Embeddings** | Supported (Llama 3.2 1B/3B) and untied (Llama 3 8B) |
| **BPE Tokenizer** | Byte-level, trained from scratch — stable vocab ordering across runs |
| **Weight Loading** | safetensors only — no `transformers` dependency for inference |
| **Multi-model configs** | Llama 3 8B, Llama 3.2 1B, Qwen 2.5 7B/3B/1.5B |

---

## Architecture

```
Input IDs (B, T)
      │
      ▼
 tok_embeddings                    ← nn.Embedding (vocab_size, dim)
      │
      ▼
 ┌─────────────────────────────┐
 │      TransformerBlock × N   │   (N = n_layers)
 │                             │
 │  x = x + Attn(RMSNorm(x))  │   ← pre-norm architecture
 │  x = x + FFN(RMSNorm(x))   │
 │                             │
 │  Attn: GQA + RoPE + KV cache│
 │  FFN:  SwiGLU (gate, up, down)│
 └─────────────────────────────┘
      │
      ▼
   RMSNorm
      │
      ▼
   lm_head                         ← nn.Linear (dim, vocab_size) [or tied to embed]
      │
      ▼
  Logits (B, T, vocab_size)
```

**RoPE** is applied per-head to Q and K after projection:
```
Q, K → reshape to (B, n_heads, T, head_dim) → apply_rope → scaled_dot_product_attention
```

**GQA** expands K/V to match Q heads via `repeat_interleave(n_kv_groups, dim=1)`.

---

## Bugs Fixed (vs. naive notebook implementation)

Nine concrete bugs found and fixed while achieving HF parity:

1. **`generate()` NameError** — repetition penalty loop used `x` (undefined). Fixed: use `idx` (the actual input variable).
2. **Position drift during training** — `self.pos += T` side-effect in `forward()` caused cumulative position errors across batches. Fixed: positions computed from cache state only, forward is stateless.
3. **Repetition penalty scope** — penalty applied over ALL past tokens, not a sliding window. Fixed: last `repetition_context` tokens only.
4. **RoPE sin/cos buffer corruption** — after `to_empty()` materialization on CUDA, `register_buffer` values are uninitialized memory. Fixed: explicit `rebuild_rope_buffers()` call after weight loading.
5. **Tied embedding re-tying** — `load_state_dict()` copies tensor data, breaking the tied reference. Fixed: re-tie `lm_head.weight = tok_embeddings.weight` after load.
6. **RMSNorm dtype** — computing RMS in fp16 causes underflow on small activations. Fixed: upcast to float32 for the norm computation, then cast back.
7. **BPE vocab ordering** — using `sorted(set(...))` scrambled token IDs across training runs (non-deterministic). Fixed: bytes 0–255 → merges in order → specials; stable across runs.
8. **KV cache truncation** — off-by-one in sliding window caused incorrect cache eviction. Fixed: explicit position tracking, cache sliced from the correct offset.
9. **Sliding window position plateau** — positions weren't updated correctly for evicted tokens, causing attention to attend to wrong sequence positions. Fixed: positions recomputed relative to current cache state.

---

## File Structure

```
.
├── config.py          # ModelConfig dataclass — single source of truth for arch params
│                      # Presets: toy, llama3_8b, llama3_2_1b, qwen25_7b/3b/1.5b
│
├── model.py           # Full architecture
│                      # RoPE, RMSNorm, SwiGLU, GQA Attention, TransformerBlock, GPT
│
├── tokenizer.py       # Byte-level BPE tokenizer (train-from-scratch)
│                      # Stable vocab ordering, JSON save/load, UTF-8 roundtrip
│
├── data.py            # Streaming dataset — memmap over pre-tokenized .ids files
│
├── train.py           # Training loop: prepare → train → generate
│                      # Cosine LR, AMP, gradient clipping, val eval
│
├── download_weights.py  # Download Llama 3.2 1B via huggingface_hub
│
├── load_hf_weights.py   # Load safetensors → our architecture
│                        # Key mapping, shape verification, tied embedding handling
│
├── generate_llama.py    # Text generation with loaded Llama weights
│                        # temp, top-k, top-p, repetition penalty
│
├── verify_arch.py       # Phase 2A: verify architecture before downloading 16GB
│                        # Param count, memory estimate, forward pass, KV cache
│
├── diagnose_parity.py   # Layer-by-layer parity vs HF reference
│
├── diagnose_layer0.py   # Surgical layer-0 breakdown: norm → QKV → RoPE → attn out
│
└── testing-modern-gpt.ipynb  # Original notebook — interactive walkthrough of
                               # the full build + bug discovery process
```

---

## Quickstart

### Option A: Train from scratch on Shakespeare (toy config)

```bash
pip install -r requirements.txt

# Download Shakespeare corpus
curl -O https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
mv input.txt shakespeare.txt

# Tokenize
python train.py prepare --text shakespeare.txt --vocab 1024

# Train (4-layer toy model, ~2 min on CPU)
python train.py train --steps 2000 --batch-size 32

# Generate
python train.py generate --prompt "To be or not to be" --max-new 200
```

### Option B: Load Llama 3.2 1B weights and generate

```bash
pip install -r requirements.txt

# Download weights (~2.5 GB, requires HF account)
python download_weights.py --out ./llama32_1b_weights

# Verify architecture before loading (sanity check)
python verify_arch.py --model llama3.2-1b

# Generate text
python generate_llama.py \
    --weights-dir ./llama32_1b_weights \
    --prompt "The capital of France is" \
    --max-new 50 \
    --greedy
```

### Option C: Run parity verification vs HuggingFace

```bash
# Requires: pip install transformers
python diagnose_parity.py --weights-dir ./llama32_1b_weights --dtype float32
```

---

## Design Principles

**Pure forward pass.** No hidden state mutation — `forward()` takes a cache, returns a new cache. Training is deterministic; generation is fully testable.

**No framework dependency for inference.** Weight loading uses only `safetensors` and `huggingface_hub`. The `transformers` library is used exclusively in `diagnose_*.py` for reference comparison.

**One config, multiple scales.** The same `GPT` class runs the toy 4-layer model and Llama 3 8B — only `ModelConfig` changes. Adding Qwen 2.5 support was a config addition, not an architecture change.

**Verified, not assumed.** Every architectural decision was validated against HuggingFace's reference implementation at the tensor level before being committed.

---

## Supported Configs

| Model | dim | layers | heads / kv | params |
|---|---|---|---|---|
| Toy (Shakespeare) | 128 | 4 | 4 / 2 | ~500K |
| Llama 3.2 1B | 2048 | 16 | 32 / 8 | 1.24B |
| Llama 3 8B | 4096 | 32 | 32 / 8 | 8.03B |
| Qwen 2.5 7B | 3584 | 28 | 28 / 4 | 7.6B |
| Qwen 2.5 3B | 2048 | 36 | 16 / 2 | 3.09B |
| Qwen 2.5 1.5B | 1536 | 28 | 12 / 2 | 1.54B |

---

## Dependencies

```
torch>=2.1.0
numpy>=1.24.0
safetensors>=0.4.0
huggingface-hub>=0.20.0
tokenizers>=0.19.0
transformers>=4.40.0   # diagnose_*.py only
```

---

## Author

Built as part of a deep-dive into LLM internals — architecture, training, inference, and weight loading — from first principles.

- IEEE Access publication (2026): instrument-agnostic plankton classification, Plymouth Marine Laboratory
- Chevening Scholar, MSc Data Science, University of Exeter
- Central Water Commission, Ministry of Jal Shakti, Government of India

[github.com/prabgithub](https://github.com/prabgithub)
