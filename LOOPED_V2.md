# Mica Looped v2 — Maximizing Perplexity-per-Parameter

## Motivation

Mica Looped v1 (`1 + *4 + 1`, 3.69M params, `d=256`) reached **val 3.21 (ppl 24.82)** on Gutenberg and **val 3.48 (ppl 32.52)** on Noir — beating the 5.4M Origami flagship at 32% fewer weights.

Looking closely at where those 3.69M weights were spent revealed four clear bottlenecks:
1. **35% of the model (1.28M params)** sat in the `5000 × 256` token embedding table.
2. **All 4 core loop passes shared identical linear projections** — only RMSNorm and a 256-dim bias changed per pass.
3. **Hard folding discarded per-layer specialization** (`W_k - W_mean`), causing a `+0.35` val-loss spike at the fold boundary.
4. **Pure next-token (`t+1`) supervision** gave myopic gradients rather than forcing multi-word phrase planning.

Looped v2 fixes all four while staying **smaller** (~3.45M inference params) and pushing effective depth from **6 → 8 layers** (`1 + *6 + 1`).

---

## Architecture (`1 + *6 + 1`, ~3.45M inference params)

| Component | Design | Inference Params |
|---|---|---:|
| **Factorized Embeddings** | `5000 × 96` + `96 × 256` projection (tied with `lm_head`) | 0.50M *(saves 0.78M)* |
| **Prelude (L0)** | 1 independent `d=256` Fused Multi-Res Attn (`2×64 + 2×32 + 4×16`) + SwiGLU | 0.80M |
| **Looped Core (L1–L6)** | 1 shared physical block looped **6×** with loop-specific RMSNorms + input injection | 0.80M |
| **Per-Loop Rank-16 LoRA** | Dedicated `(A_k, B_k)` adapters on `qkv, proj, w12, w3` for each loop `k = 0..5` | 0.40M |
| **Coda (L7)** | 1 independent block dedicated to next-token prediction | 0.80M |
| **Value Residuals + U-Net Skips** | Gated Prelude `V0` skip into every attention pass + symmetric loop skips (`L1→L6`, `L2→L5`, `L3→L4`) | ~0.00M |
| **Multi-Token Prediction (`n=4`)** | Auxiliary `t+2, t+3, t+4` heads (training only, dropped at inference) | 0.00M (inference) |
| **Total** | **8 effective layers, `d=256`** | **~3.35M** |

---

## Key Innovations

### 1. Factorized Tied Embeddings (ALBERT-style)
Vocabulary lookup tables are low-rank. Factorizing `5000 × 256` into `5000 × 96 → 96 × 256` (and reversing `256 → 96 → 5000` at `lm_head`, sharing both matrices) reclaims **0.78M parameters** for the Transformer stack.

### 2. Per-Loop Rank-16 LoRA + SVD-Aware Origami Hard Fold
Each loop iteration `k` computes:
```
y = W_shared(x) + (x @ A_k^T @ B_k^T) * (alpha / r)
```
When using the **Origami Kickstart** (`1 + 6 + 1` unfolded warmup → soft-fold → hard-fold into `1 + *6 + 1`):
- The shared weight is fused via precision-weighted mean `W_mean`.
- Each unfolded block's residual `ΔW_k = W_k - W_mean` is factorized via **truncated SVD (`rank=16`)** directly into `(A_k, B_k)`!
- Each block's RMSNorms copy directly into `ln_1[k]` and `ln_2[k]`.

Result: hard folding preserves the top-16 singular directions of every layer's specialization instead of throwing them away.

### 3. Value Residuals (`V0` Skip) & U-Net Loop Skips
- **Value Residuals (ResFormer):** Prelude's raw Value tensor `v0` is mixed into every subsequent block's attention `V` via a learned sigmoid gate `v = (1 - g) * v + g * v0`. Keeps lexical identity crisp through 8 layers at virtually zero parameter cost.
- **U-Net Skips:** The second half of core loops (`k = 3, 4, 5`) receive zero-initialized gated skips from their symmetric partners (`k = 2, 1, 0`), improving gradient flow through deep loops.

### 4. Multi-Token Prediction (`n = 4`: `t+1 .. t+4`)
During training, three lightweight residual projection heads predict `t+2`, `t+3`, and `t+4` using the same tied factorized `lm_head`, with geometric loss weights `[1.0, 0.30, 0.15, 0.08]`.
- Forces hidden states to plan 2–3 words ahead instead of myopic single-token prediction.
- Validation perplexity is always reported on pure **`t+1`** CE for apples-to-apples comparison against v1 (`3.21`).
- MTP heads are unused at inference (0 inference overhead).

### 5. WSD (Warmup-Stable-Decay) Schedule
Instead of committing to a fixed cosine horizon upfront:
- **Warmup** → **Stable high LR** (train as long as val keeps dropping!) → **Sharp cosine cooldown** over the final 15–20% of steps.

---

## Training & Evaluation Plan

1. **Gutenberg Pretraining** (`src/train_looped_v2.py`):
   - Default 40K steps: `4K unfolded + 1K soft_fold → SVD-LoRA hard fold → 28K stable + 7K decay` (WSD).
   - Target: break **< 3.00 val CE (ppl < 20)** on Gutenberg (`wiki_val.bin`) at ~3.35M inference params (vs. v1's `3.21 / ppl 24.8`).
2. **Noir Fine-Tuning:**
   - `--mode finetune` on `data/train.bin` (`t+1` or `n=2` MTP) + optional `MicaCritic` + GRPO polish.
