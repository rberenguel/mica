#!/usr/bin/env python3
"""
Prepare clean Romantic & Keats poetry binaries,
using data/v3/tokenizer_v3.json so we can warm-start directly from the
Mica Looped v3 Gutenberg foundation (models/experiments/looped_v3_ext/best.pt).

Preserves every verse line break (\n) and stanza break (\n\n) while stripping
Project Gutenberg boilerplate, tables of contents, prose prefaces, footnotes,
and editorial line numbers.

Tag convention (reusing tokenizer_v3.json special tokens):
  <|endoftext|> (id 0) — poem/document boundary
  <|lit|>       (id 1) — general Romantic & lyric verse circle (Shelley, Milton, Byron, ...)
  <|noir|>      (id 2) — John Keats target voice (Hyperion, Odes, Endymion, Lamia, Sonnets)

Outputs:
  data/keats/verse_train.bin, data/keats/verse_val.bin
  data/keats/keats_train.bin, data/keats/keats_val.bin
"""
from __future__ import annotations

import argparse
import random
import re
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer


START_RE = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG.*?\*\*\*", re.IGNORECASE)
END_RE = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG.*?\*\*\*", re.IGNORECASE)
LINE_NUM_RE = re.compile(r"\s+\d{1,4}\s*$")
BRACKET_NOTE_RE = re.compile(r"\[[^\]]{1,60}\]")
ROMAN_ONLY_RE = re.compile(r"^[IVXLCDM]+\.?$")


def strip_gutenberg_boilerplate(text: str) -> str:
    m = START_RE.search(text)
    if m:
        text = text[m.end():]
    m = END_RE.search(text)
    if m:
        text = text[:m.start()]
    return text


def clean_verse_volume(raw: str) -> list[str]:
    """Extract clean poetic stanzas from a Gutenberg poetry volume."""
    text = strip_gutenberg_boilerplate(raw)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2014", " -- ").replace("\u2013", "-")
    text = text.replace("_", "")

    raw_blocks = re.split(r"\n{2,}", text)
    kept_stanzas: list[str] = []

    for blk in raw_blocks:
        lines = []
        for ln in blk.split("\n"):
            ln = BRACKET_NOTE_RE.sub("", ln)
            ln = LINE_NUM_RE.sub("", ln)
            ln = re.sub(r"\s+", " ", ln).strip()
            if not ln:
                continue
            # Drop page numbers, editorial notes, TOC lines with dots
            if ln.isdigit() or "..." in ln or ". . ." in ln:
                continue
            if re.match(r"^(?:NOTE|FOOTNOTE|PREFACE|CONTENTS|INTRODUCTION|INDEX|APPENDIX)\b", ln, re.I):
                lines = []
                break
            lines.append(ln)

        if not lines:
            continue

        # Keep blocks that look like actual verse stanzas (2+ lines, mostly <= 85 chars)
        if len(lines) == 1:
            # Skip isolated headers / Roman numerals / TOC entries
            if len(lines[0]) < 24 or ROMAN_ONLY_RE.match(lines[0]):
                continue
            continue

        avg_len = sum(len(l) for l in lines) / len(lines)
        max_len = max(len(l) for l in lines)
        alpha_chars = sum(c.isalpha() for l in lines for c in l)
        total_chars = sum(len(l) for l in lines)
        if total_chars == 0 or alpha_chars / total_chars < 0.65:
            continue
        # Verse lines are typically 18–78 chars; skip dense prose prefaces/notes
        if avg_len < 16 or avg_len > 78 or max_len > 110:
            continue

        # Drop blocks that are mostly ALL CAPS (TOC / title pages)
        upper_lines = sum(1 for l in lines if l.isupper())
        if upper_lines / len(lines) > 0.4:
            continue

        kept_stanzas.append("\n".join(lines))

    return kept_stanzas


def group_stanzas_into_docs(stanzas: list[str], stanzas_per_doc: int = 8) -> list[str]:
    docs = []
    for i in range(0, len(stanzas), stanzas_per_doc):
        chunk = stanzas[i : i + stanzas_per_doc]
        if chunk:
            docs.append("\n\n".join(chunk))
    return docs


def encode_docs(tok: Tokenizer, docs: list[str], tag_id: int, eot_id: int) -> np.ndarray:
    ids: list[int] = []
    for d in docs:
        ids.append(tag_id)
        ids.extend(tok.encode(d).ids)
        ids.append(eot_id)
    return np.array(ids, dtype=np.uint16)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in-dir", default="corpus/keats")
    p.add_argument("--out-dir", default="data/keats")
    p.add_argument("--tokenizer", default="data/v3/tokenizer_v3.json")
    p.add_argument("--val-frac", type=float, default=0.08)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rng = random.Random(args.seed)
    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file(args.tokenizer)
    eot_id = tok.token_to_id("<|endoftext|>")
    verse_tag = tok.token_to_id("<|lit|>")
    keats_tag = tok.token_to_id("<|noir|>")
    assert None not in (eot_id, verse_tag, keats_tag)

    keats_files = sorted(in_dir.glob("keats_*.txt"))
    verse_files = sorted(in_dir.glob("verse_*.txt"))
    if not keats_files and not verse_files:
        raise FileNotFoundError(f"No poetry files found in {in_dir}")

    keats_stanzas: list[str] = []
    for f in keats_files:
        st = clean_verse_volume(f.read_text(encoding="utf-8", errors="replace"))
        print(f"  [keats] {f.name:24s} -> {len(st):5d} stanzas")
        keats_stanzas.extend(st)

    verse_stanzas: list[str] = []
    for f in verse_files:
        st = clean_verse_volume(f.read_text(encoding="utf-8", errors="replace"))
        print(f"  [verse] {f.name:24s} -> {len(st):5d} stanzas")
        verse_stanzas.extend(st)

    # Deduplicate exact stanzas (since keats_complete overlaps with poems_1820/endymion)
    keats_stanzas = list(dict.fromkeys(keats_stanzas))
    verse_stanzas = list(dict.fromkeys(verse_stanzas))

    keats_docs = group_stanzas_into_docs(keats_stanzas, stanzas_per_doc=6)
    verse_docs = group_stanzas_into_docs(verse_stanzas, stanzas_per_doc=8)
    rng.shuffle(keats_docs)
    rng.shuffle(verse_docs)

    n_k_val = max(4, int(len(keats_docs) * args.val_frac))
    n_v_val = max(10, int(len(verse_docs) * args.val_frac))

    k_val, k_train = keats_docs[:n_k_val], keats_docs[n_k_val:]
    v_val, v_train = verse_docs[:n_v_val], verse_docs[n_v_val:]

    arr_k_tr = encode_docs(tok, k_train, keats_tag, eot_id)
    arr_k_va = encode_docs(tok, k_val,   keats_tag, eot_id)
    arr_v_tr = encode_docs(tok, v_train, verse_tag, eot_id)
    arr_v_va = encode_docs(tok, v_val,   verse_tag, eot_id)

    arr_k_tr.tofile(out_dir / "keats_train.bin")
    arr_k_va.tofile(out_dir / "keats_val.bin")
    arr_v_tr.tofile(out_dir / "verse_train.bin")
    arr_v_va.tofile(out_dir / "verse_val.bin")

    print("\nSaved Keats / Romantic verse binaries to", out_dir)
    print(f"  keats_train: {len(arr_k_tr):>9,} tok ({len(k_train)} docs)")
    print(f"  keats_val:   {len(arr_k_va):>9,} tok ({len(k_val)} docs)")
    print(f"  verse_train: {len(arr_v_tr):>9,} tok ({len(v_train)} docs)")
    print(f"  verse_val:   {len(arr_v_va):>9,} tok ({len(v_val)} docs)")


if __name__ == "__main__":
    main()
