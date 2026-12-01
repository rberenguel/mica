# <img src="icon.png" alt="Mica Icon" width="32" height="32"> Mica

> *De mica en mica s'omple la pica.*
> — Catalan proverb

*Mica* means crumb in Catalan. The proverb translates roughly as "drop by drop the sink fills up" — which is also a fair description of how you train a language model on very little data.

It is also the title of one of the first (and one of my favourite) "hard boiled" detective novels I read, and one of the first written in Catalan, _De mica en mica s'omple la pica_, by Jaume Fuster. Sadly, there is no English translation (that I know of).

Mica is a small, hand-crafted Transformer trained **100% from scratch** on Project Gutenberg and hardboiled noir fiction — zero external LLMs, zero distillation. It is not meant to be useful. It is meant to sound like Dashiell Hammett.

![Mica generating noir prose in the browser](mica_typewriter.jpg)

---

## Architecture — Mica Looped v3

The default model is **Mica Looped v3** (`4.85M` parameters): a wider **Prelude → Convergent Looped Core (×6) → Coda** Transformer (`1 + *6 + 1 = 8` effective layers) that trades raw layer count for iterative latent refinement, lexical hash memory, and sequential context.

| Hyperparameter | Value |
|---|---|
| Structure | `1` Prelude + `*6` Looped Core + `1` Coda (8 effective layers) |
| Attention heads | 8 (fused multi-resolution) |
| Embedding dimension | 256 |
| Context window | 256 tokens + 256 sequential KV memory (512 effective) |
| Vocabulary | 5 000 (ByteLevel BPE, `<\|endoftext\|>`, `<\|lit\|>`, `<\|noir\|>`) |
| Positional encoding | RoPE + QK-Norm |
| Norms & MLP | RMSNorm + SwiGLU |
| Lexical memory | Engram 2-gram / 3-gram hash tables (`8192 × 64 × 2`, context-gated) |
| Parameters | ~4.85M |

The 256 embedding dimensions are split into three multi-resolution attention bands in a single fused projection:

| Band | Heads | Head size | Role |
|---|---|---|---|
| Large | 2 | 64 | Long-range narrative & semantic tracking |
| Medium | 2 | 32 | Clause & dialogue context |
| Small | 4 | 16 | Local syntax & punctuation |

### Key design pieces

- **Convergent random-depth looping:** During training, the shared core block runs for a random depth `K ∈ [4..8]` with per-loop RMSNorms, learned input injection, and deep supervision at the final two steps. At inference, `K = 6` hits the sweet spot of quality and speed.
- **Engram lexical memory:** Fast 2-gram and 3-gram hash tables inject idiomatic phrases and names at the Prelude through a context-gated projection, freeing the looped core's attention heads for plot and voice.
- **Value Residuals (`v0`):** The Prelude's value vectors are residually mixed into every core loop and the Coda, preventing feature drift across iterations.
- **Sequential Transformer-XL KV memory:** Training streams consecutive chunks across documents with detached KV cache carry-over (`mem_len = 256`), giving the model 512 tokens of effective context.
- **Muon + AdamW + WSD:** 2D hidden matrices are trained with Newton-Schulz orthogonalised **Muon**, embeddings/norms/Engram with AdamW, on a Warmup-Stable-Decay schedule.
- **Co-evolving critic & trust-region RL:** A lightweight from-scratch `MicaCriticV3` co-evolves alongside the LM, scoring real vs. generated prose and driving periodic KL-anchored GRPO updates to curb repetition and tighten cadence.

### Earlier model lineage (kept in the browser demo)

- **Mica Looped v1 + RL (3.7M):** First `1 + *4 + 1` looped core (`d=256`, Origami kickstart + co-evolving critic RL).
- **Mica Origami (5.4M):** 10-layer (`d=192`, 11 heads) cyclic fold/unfold Transformer. See the [n=10 cyclic training visualisation](https://mostlymaths.net/mica/plots/training_n10.html).
- **Cromulent Noir (2.5M) & Student (2.5M):** Compact Origami variants, including an EMA teacher-student latent regularisation run.

Design notes live in [`LOOPED_V3.md`](LOOPED_V3.md), [`LOOPED_V2.md`](LOOPED_V2.md), and [`rl_plan.md`](rl_plan.md).

---

## Corpus

The training corpus combines two public-domain sources, tagged with `<|lit|>` and `<|noir|>` so the model learns clean English narrative structure alongside hardboiled voice:

**Project Gutenberg (`<|lit|>`)** — ~157M tokens across 1,401 narrative-filtered books (poetry, dictionaries, plays, and non-fiction filtered out; 43 unseen books held out for validation).

**Hardboiled Noir (`<|noir|>`)** — ~6.1M train / 634K val tokens:
- **Dashiell Hammett:** *The Continental Op* stories, *Red Harvest*, *The Dain Curse*, *The Maltese Falcon*
- **Pre-1928 pulp magazines (via archive.org):** *Black Mask*, *Detective Story Magazine*, *Dime Detective*, *True Detective Mysteries*, *Hooded Detective*

`clean_corpus.py` strips OCR artifacts, magazine headers, table-of-contents lines, and Gutenberg boilerplate from raw downloads.

---

## Setup

```bash
uv sync
```

Python 3.13+, PyTorch with MPS backend (Apple Silicon). CPU fallback works but is slower.

---

## Training (Looped v3)

**Step 1 — Build the balanced v3 tokenizer and encode both corpora**

Trains a 5 000-token BPE tokenizer (`data/v3/tokenizer_v3.json`) on a balanced 50/50 sample of filtered Gutenberg narrative and Noir, then encodes `lit_{train,val}.bin` and `noir_{train,val}.bin`.

```bash
uv run python src/prepare_v3.py
```

**Step 2 — Phase 1: Joint `<|lit|>` + `<|noir|>` pre-training**

Trains the `1 + *6 + 1` convergent looped architecture with Muon + WSD + Sequential KV memory + live `MicaCriticV3` + interleaved GRPO (`models/experiments/looped_v3/`).

```bash
uv run python src/train_looped_v3.py \
  --steps 21000 --batch-size 16 --grad-accum 2 \
  --save-dir models/experiments/looped_v3 \
  --log-csv logs/v3_joint.csv
```

**Step 3 — Phase 2: Noir specialisation with 25% `<|lit|>` replay**

Shifts the mixture to 75% Noir / 25% Gutenberg at lower learning rate so the model locks into 1920s pulp voice without losing grammatical range (`noir_val = 3.5235`, ppl `33.90`).

```bash
uv run python src/train_looped_v3.py \
  --resume models/experiments/looped_v3_ext/best.pt \
  --noir-only --lit-replay-prob 0.25 \
  --steps 10000 --lr-muon 0.004 --lr-adam 2e-4 \
  --save-dir models/experiments/looped_v3_noir_ext \
  --log-csv logs/v3_noir_ext.csv
```

---

## Examples (Mica Looped v3)

| Prompt | Output |
|---|---|
| `The rain came down hard on` | The rain came down hard on the side. A little while later, the light was burning, a light came down the dark. The shadow of a road drove up to the top of the hill. The mist was bright as it was, and the moonlight had shone through a window. ... The storm sprawled off. The moon was in a big building. |
| `The fat man leaned back` | The fat man leaned back in a chair and looked at the young man. "I am going to take care of you," he said, "and I shall let you see that you are not going out." He took the hand from the man's pocket and put it on... |

Generation uses top-k (`k = 40`), light repetition penalty (`1.15`), and OCR artifact filtering. Lower temperature is more grounded; higher is more hallucinatory.

---

## Browser demo

Export Mica Looped v3 to ONNX and serve the `llm/` folder locally:

```bash
# Export to ONNX (inference + trace with attention weights & logit lens)
uv run python src/export_onnx_looped_v3.py

# Serve locally
python -m http.server 8080 --directory llm
```

Open `http://localhost:8080` for the 3-wing triptych chooser between **Mica Noir** (`/mica-noir/` — 1928 typewriter with [`orhun/daktilo`](https://github.com/orhun/daktilo) audio), **The Poet** (`/the-poet/` — candlelit vellum with live single-stroke cursive), and **Haiku** (`/haiku/` — handmade washi rice paper with physical Xuan capillary sumi-e ink diffusion), or jump to `/serious.html` (all-models workbench) and `/trace.html` (token trace viewer). All default to **Looped v3 (4.85M)**.

The trace viewer shows:
- **Attention maps** — per-head weights across all 8 multi-resolution heads (`2×64d + 2×32d + 4×16d`)
- **Logit lens** — top prediction at each layer (`L0` Prelude → `L1..L6` Looped Core → `L7` Coda → final)
- **Attention entropy** — focus vs. diffusion per head × layer
- **Residual stream** — L2 norm evolution from embedding through each loop to final output

---

## The Poet — Romantic Verse & Sonnets (`llm/the-poet/`)

Using the same 4.85M Looped v3 Gutenberg foundation (`models/experiments/looped_v3_ext/best.pt`), a companion poetry branch was fine-tuned on 22 public-domain Romantic & lyric volumes (John Keats, Byron, Wordsworth, Blake, Milton, Shakespeare's Sonnets, Emily Dickinson, Christina Rossetti, Elizabeth & Robert Browning, Yeats, Spenser, Swinburne, Poe, Burns, Wilde), followed by a rhymed-only SFT pass (`src/prepare_keats_rhymed.py`).

![The Poet inscribing a sonnet in cursive on vellum](the_poet.jpg)

Open `http://localhost:8080/the-poet/` (when serving `llm/`) for the candlelit vellum & goose-quill UI:
- **Continuous single-stroke cursive (`llm/the-poet/cursive.js`):** Renders every word directly onto `<canvas>` using Chaikin spline smoothing, organic hand jitter, and angled broad-nib pressure modulation.
- **Rhyme- & meter-guided decoding (`llm/the-poet/poet.js`, `src/generate_keats.py`):** Supports Shakespearean (`4·4·4·2`, `ABAB CDCD EFEF GG`), Petrarchan (`8·6`, `ABBAABBA CDCDCD`), and Free Ode modes from any opening word or phrase.

---

## Haiku — Modern Short–Long–Short (`llm/haiku/`)

Fine-tuned from the same 4.85M Looped v3 Gutenberg foundation on 15,562 literary modern English haikus (`haiku_val = 3.3417`, ppl `28.27`), with each poem bounded by `<|endoftext|>` so the model learns to land line 3 on a complete thought.

![Haiku painted over handmade washi paper with a sumi-e ink wash and vermilion QR seal](haiku.jpg)

Open `http://localhost:8080/haiku/` (when serving `llm/`) for the handmade *washi* & sumi-e studio:
- **Daily Haiku:** Deterministically seeded by `YYYY-MM-DD` with a curated sensory concept (`quality + object`) and date stepper (`← · today · →`).
- **Live streaming & sumi-e ink wash:** Streams letter by letter with zoom-in ink condensation over layered misty mountains, multi-bristle *feibai* brush strokes, and a scannable vermilion red-seal QR chop (plus native Web Share & PNG export).

---

## Project layout

```
src/
├── prepare_v3.py                  # v3 narrative filter, tokenizer & binary encoder
├── model_looped_v3.py             # Looped v3 architecture (Engram, XL-KV, ValueRes, Critic)
├── train_looped_v3.py             # Muon + AdamW + WSD + co-evolving critic & GRPO
├── export_onnx_looped_v3.py       # Export v3 inference + trace ONNX + tokenizer_v3.json
├── model_looped.py                # Looped v1 architecture
├── train_origami_cyclic.py        # Legacy Origami cyclic trainer
└── ...

models/
├── experiments/
│   ├── looped_v3_noir_ext/        # Default Mica Looped v3 checkpoint (best.pt)
│   ├── looped_v3/                 # Phase 1 joint checkpoint
│   ├── looped_v2_1_noir/          # Looped v2.1 experiment
│   ├── origami/                   # Legacy Origami checkpoints
│   └── ...
└── current/                       # Legacy Origami default weights

data/
├── v3/                            # v3 tokenizer_v3.json + lit/noir train & val binaries
└── ...                            # Legacy v1/Origami binaries

llm/                               # Self-contained browser demo (ONNX + onnxruntime-web)
├── index.html                     # Two-way split-screen chooser (Mica Noir / The Poet)
├── mica-noir/                     # 1928 typewriter UI (Mica Looped v3 + daktilo audio)
│   ├── index.html / typewriter.js / typewriter.css
│   └── sounds/                    # Mechanical typewriter samples (from orhun/daktilo)
├── the-poet/                      # Regency vellum & cursive sonnet demo (Keats Looped v3)
│   ├── index.html / poet.js / poet.css / cursive.js
│   ├── keats_looped_v3.onnx       # Rhymed-SFT Keats Looped v3 model (24.2 MB)
│   └── tokenizer_v3.json / tokenizer.js
├── img/                           # Preview thumbnails for the chooser
├── serious.html                   # Clean workbench UI (all 5 models)
├── trace.html                     # Token trace & attention visualiser
├── mica.js / trace.js / tokenizer.js
├── mica_looped_v3.onnx            # v3 inference model (24.2 MB)
├── mica_looped_v3_trace.onnx      # v3 trace model (24.2 MB)
├── tokenizer_v3.json              # v3 tokenizer
└── ...                            # Archived v1 / Origami / Cromulent ONNX models

corpus/                            # Raw and cleaned noir & poetry text files
```

---

## Extending the corpus

`download_corpus.py` fetches plain-text OCR from archive.org magazine issues defined in the `ITEMS` list. Already-downloaded files are skipped.

```bash
uv run python src/download_corpus.py          # download everything in ITEMS
uv run python src/clean_corpus.py --rebuild   # clean all corpus/raw/*.txt → corpus/corpus.txt
uv run python src/prepare_v3.py               # rebuild v3 tokenizer & binaries
```

---

## Static hosting

The `llm/` folder is a self-contained static site. Both `index.html` and `trace.html` load the ONNX models via `onnxruntime-web` and run entirely in the browser — no backend server required after the initial page load.
