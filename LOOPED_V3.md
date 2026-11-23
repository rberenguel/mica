# Mica Looped v3 — Sequential Memory, Convergent Looping, Engram Memory & Muon

## Motivation

Looped v2.1 (`1 + *6 + 1`, 4.09M params) pushed Gutenberg to **`val 3.14`** and Noir to **`val 3.41`** — our best model yet. To break dramatically further at small scale, v3 attacks five structural bottlenecks that v1/v2 never touched:

1. **Sequential Book Memory (Transformer-XL KV Cache):**
   Instead of random 256-token confetti, training streams `B` books *sequentially* and passes detached previous-chunk `(K, V)` (`mem_len = 256`) into the next chunk — giving **512 tokens of chapter context at `T = 256` compute** with zero extra parameters.
2. **Convergent Looping (Zero Q-Learning):**
   During training, loop depth `K` is sampled randomly (`K ~ Uniform(4, 8)`) per step with light deep supervision on the final two passes. The shared core learns a true convergent refinement algorithm (not a hardcoded 6-step circuit), allowing variable test-time compute (`K = 6, 8, 12`) for free.
3. **Engram N-Gram Memory (Sparse Lookup without MoE Router Collapse):**
   Deterministic multiplicative hashing of `(tok_{t-1}, tok_t)` and `(tok_{t-2}, tok_{t-1}, tok_t)` into two compact tables (`8192 × 64` each, ~1.05M params), projected and gated into the residual stream via a learned context gate (`sigmoid(W_g h_t)`). Offloads static phrase, idiom, and character-name lookup out of the looped core with ~0.1 ms MPS overhead and zero router instability.
4. **Clean Narrative Data + Joint Multi-Domain Training (`data/v3/`):**
   Filters Gutenberg to clean narrative prose (dropping plays, poetry, indices, non-English, and heavy OCR noise), fixes space-after-period stripping, trains a balanced 5K BPE tokenizer with `<|lit|>` and `<|noir|>` domain tags, and trains **jointly** on both corpora (e.g. 80/20 → 30/70) so Noir never forgets Gutenberg grammar.
5. **Muon Optimizer + WSD Schedule:**
   Newton-Schulz orthogonalized momentum (Muon) on all 2D Transformer matrices (`qkv`, `proj`, `w12`, `w3`) paired with AdamW on embeddings, Engram tables, norms, and gates.

---

## Parameter Breakdown (`d=256`, `1 + *K + 1`)

| Component | Spec | Params |
|---|---|---:|
| **Tied Embeddings (`wte = lm_head`)** | `5000 × 256` | 1.28M |
| **Engram N-Gram Memory** | 2 tables × `8192 × 64` + `128 → 256` proj & gate | 1.11M *(sparse lookup)* |
| **Prelude + Looped Core + Coda** | 3 physical `d=256` Fused Multi-Res + SwiGLU blocks | 2.41M |
| **Loop Conditioning** | Per-loop RMSNorms (`max_loops=12`) + `loop_embed` + `inj_gate` + `v_gate` | 0.02M |
| **Total** | **~3.7M dense reasoning core + 1.1M sparse Engram memory** | **~4.82M** |

*(Active FLOPs per token are identical to a 3.7M model — Engram is a tiny O(1) table lookup!)*
