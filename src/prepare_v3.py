#!/usr/bin/env python3
"""
Build clean, narrative-filtered, properly-spaced v3 datasets & tokenizer in data/v3/.

Fixes & upgrades over v1/v2 data prep:
  1. Filters Gutenberg to clean narrative English prose (drops plays, poetry,
     indices, dictionaries, non-English, and noisy OCR dumps).
  2. Unwraps mid-paragraph hard line breaks while PRESERVING real spaces after
     periods and double-newline paragraph breaks (no more space-stripping!).
  3. Trains a fresh 5,000-token BPE tokenizer on balanced Noir + clean Gutenberg
     with domain tags: <|endoftext|>, <|lit|>, <|noir|>.
  4. Saves separate sequential book/story streams so training can mix both
     domains jointly (preventing catastrophic forgetting) and carry sequential
     Transformer-XL KV memory across consecutive chunks.

Outputs (all in data/v3/ — existing data/*.bin and mica_tokenizer.json untouched):
  data/v3/tokenizer_v3.json
  data/v3/lit_train.bin,  data/v3/lit_val.bin
  data/v3/noir_train.bin, data/v3/noir_val.bin
"""
from __future__ import annotations

import argparse
import random
import re
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from clean_corpus import clean_text

COMMON_EN = {
    "the", "and", "to", "of", "a", "in", "that", "was", "he", "his",
    "it", "with", "had", "for", "as", "not", "you", "she", "her", "at",
}


def is_clean_narrative(text: str) -> tuple[bool, str]:
    """Filter out plays, poetry, indices, tables, and non-English books."""
    if len(text) < 20_000:
        return False, "too_short"

    # Digit / symbol density (indices, tables, math, OCR junk)
    sample = text[:60_000]
    digits = sum(c.isdigit() for c in sample)
    if digits / len(sample) > 0.025:
        return False, "high_digits"

    # Common English narrative word check (drops non-English / Latin / archaic)
    words = re.findall(r"[a-zA-Z]+", sample.lower())
    if len(words) < 1000:
        return False, "few_words"
    en_ratio = sum(1 for w in words if w in COMMON_EN) / len(words)
    if en_ratio < 0.22:
        return False, "low_english"

    # Paragraph & line structure checks (drops verse/poetry and plays)
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    if len(paras) < 40:
        return False, "few_paras"

    # Play detection: many paragraphs starting with ALL-CAPS speaker names (e.g. "HAMLET.")
    caps_starts = sum(1 for p in paras[:300] if re.match(r"^[A-Z]{2,}(?:\s+[A-Z]{2,})?[.:]", p))
    if caps_starts / min(len(paras), 300) > 0.15:
        return False, "play_script"

    # Poetry detection: median unwrapped paragraph length very short + many internal newlines
    raw_lines = [ln.strip() for ln in sample.split("\n") if ln.strip()]
    short_lines = sum(1 for ln in raw_lines if len(ln) < 48)
    if raw_lines and (short_lines / len(raw_lines)) > 0.65:
        return False, "poetry_or_lists"

    return True, "ok"


def normalize_prose(text: str) -> str:
    """Unwrap mid-paragraph line breaks while keeping clean paragraph breaks & spacing."""
    out_paras = []
    for para in text.split("\n\n"):
        # Unwrap single newlines inside paragraphs into spaces
        p = " ".join(para.split())
        if len(p) < 2:
            continue
        p = p.replace("_", "")
        p = re.sub(r" +", " ", p).strip()
        if p:
            out_paras.append(p)
    return "\n\n".join(out_paras)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vocab-size", type=int, default=5000)
    p.add_argument("--out-dir", default="data/v3")
    p.add_argument("--gutenberg-dir", default="corpus/raw/gutenberg")
    p.add_argument("--noir-corpus", default="corpus/corpus.txt")
    p.add_argument("--val-book-frac", type=float, default=0.03)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Filter Gutenberg to clean narrative prose ──────────────────────────
    gut_paths = sorted(Path(args.gutenberg_dir).glob("gut_*.txt"))
    if not gut_paths:
        raise FileNotFoundError(f"No Gutenberg files in {args.gutenberg_dir}")

    print(f"Scanning {len(gut_paths):,} Gutenberg books for clean narrative prose...")
    kept_books: list[str] = []
    reject_counts: dict[str, int] = {}

    for i, path in enumerate(gut_paths):
        raw = path.read_text(encoding="utf-8", errors="replace")
        cleaned, _ = clean_text(raw)
        ok, reason = is_clean_narrative(cleaned)
        if ok:
            kept_books.append(normalize_prose(cleaned))
        else:
            reject_counts[reason] = reject_counts.get(reason, 0) + 1
        if (i + 1) % 300 == 0 or (i + 1) == len(gut_paths):
            print(f"  scanned {i+1:,}/{len(gut_paths):,} | kept {len(kept_books):,} | rejected {reject_counts}")

    rng.shuffle(kept_books)
    n_val_books = max(10, int(len(kept_books) * args.val_book_frac))
    val_books = kept_books[:n_val_books]
    train_books = kept_books[n_val_books:]
    print(f"Clean Gutenberg split: {len(train_books):,} train books, {len(val_books):,} unseen val books")

    # ── 2. Load & normalize Noir corpus ───────────────────────────────────────
    noir_raw = Path(args.noir_corpus).read_text(encoding="utf-8", errors="replace")
    noir_clean = normalize_prose(noir_raw)
    print(f"Noir corpus normalized: {len(noir_clean)/1e6:.2f}M chars")

    # ── 3. Train balanced 5,000-token BPE tokenizer ───────────────────────────
    tok_path = out_dir / "tokenizer_v3.json"
    print(f"\nTraining fresh {args.vocab_size}-token BPE tokenizer on Noir + clean Gutenberg...")
    tok_sample = out_dir / "_tok_train_tmp.txt"
    # Balance ~22MB Noir + ~25MB sampled clean Gutenberg so both domains tokenize cleanly
    gut_sample_chunks = []
    acc = 0
    for b in train_books:
        if acc >= 25_000_000:
            break
        gut_sample_chunks.append(b[:200_000])
        acc += min(len(b), 200_000)
    tok_sample.write_text(noir_clean + "\n\n" + "\n\n".join(gut_sample_chunks), encoding="utf-8")

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        special_tokens=["<|endoftext|>", "<|lit|>", "<|noir|>"],
    )
    tokenizer.train([str(tok_sample)], trainer=trainer)
    tokenizer.save(str(tok_path))
    tok_sample.unlink(missing_ok=True)
    print(f"Saved tokenizer -> {tok_path}")

    eot_id = tokenizer.token_to_id("<|endoftext|>")
    lit_id = tokenizer.token_to_id("<|lit|>")
    noir_id = tokenizer.token_to_id("<|noir|>")

    # ── 4. Encode Gutenberg (sequential books with <|lit|> ... <|endoftext|>) ─
    def encode_books(books: list[str], tag_id: int, label: str) -> np.ndarray:
        chunks = []
        total = 0
        for idx, text in enumerate(books):
            ids = tokenizer.encode(text).ids
            arr = np.empty(len(ids) + 2, dtype=np.uint16)
            arr[0] = tag_id
            arr[1:-1] = ids
            arr[-1] = eot_id
            chunks.append(arr)
            total += len(arr)
            if (idx + 1) % 200 == 0:
                print(f"  [{label}] {idx+1:,}/{len(books):,} books ({total:,} tokens)")
        return np.concatenate(chunks)

    print("\nEncoding clean Gutenberg books...")
    lit_train = encode_books(train_books, lit_id, "lit_train")
    lit_val = encode_books(val_books, lit_id, "lit_val")
    lit_train.tofile(out_dir / "lit_train.bin")
    lit_val.tofile(out_dir / "lit_val.bin")
    print(f"Saved lit_train.bin ({len(lit_train):,} tok) & lit_val.bin ({len(lit_val):,} tok)")

    # ── 5. Encode Noir (90/10 split with <|noir|> ... <|endoftext|>) ──────────
    print("\nEncoding Noir corpus...")
    noir_paras = noir_clean.split("\n\n")
    # Group into ~150-paragraph story-sized documents with <|noir|> / <|endoftext|> boundaries
    doc_size = 150
    noir_docs = ["\n\n".join(noir_paras[i : i + doc_size]) for i in range(0, len(noir_paras), doc_size)]
    n_split = int(len(noir_docs) * 0.9)
    noir_train = encode_books(noir_docs[:n_split], noir_id, "noir_train")
    noir_val = encode_books(noir_docs[n_split:], noir_id, "noir_val")
    noir_train.tofile(out_dir / "noir_train.bin")
    noir_val.tofile(out_dir / "noir_val.bin")
    print(f"Saved noir_train.bin ({len(noir_train):,} tok) & noir_val.bin ({len(noir_val):,} tok)")
    print("\nDone! Ready for train_looped_v3.py.")


if __name__ == "__main__":
    main()
