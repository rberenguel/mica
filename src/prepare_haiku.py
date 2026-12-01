#!/usr/bin/env python3
"""
Prepare a clean, literary Modern English Haiku dataset in data/haiku/
from corpus/haiku/haikurnn_haikus.csv (keeping only the 4 literary sources:
tempslibres, sballas, gutenberg, haikuzao; dropping noisy Twitter/twaiku).

Every haiku is encoded as:
  <|noir|> (tag id 2) + "line0\nline1\nline2" + <|endoftext|> (id 0)
so the 4.85M Looped v3 model sees <|endoftext|> right after every complete
3-line thought and learns to terminate naturally on line 3.

Outputs:
  data/haiku/haiku_train.bin
  data/haiku/haiku_val.bin
"""
from __future__ import annotations

import csv
import random
import re
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from train_keats import count_line_syllables

LITERARY_SOURCES = {"tempslibres", "sballas", "gutenberg", "haikuzao"}

DANGLING_END_WORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "by", "from",
    "and", "or", "but", "nor", "as", "if", "than", "that", "which", "who", "whom",
    "whose", "my", "your", "his", "her", "its", "our", "their", "this", "these",
    "those", "into", "onto", "upon", "through", "about", "between", "among",
    "is", "are", "was", "were", "be", "been", "being", "will", "shall", "would",
    "could", "should", "may", "might", "must", "can", "do", "does", "did", "not",
    "like", "without", "within", "under", "over", "after", "before", "while",
}

WORD_RE = re.compile(r"[a-zA-Z']+")


def clean_line(s: str) -> str:
    s = s.replace("\r", " ").replace("\n", " ").strip()
    s = s.strip('"').strip()
    s = re.sub(r"\s+", " ", s)
    # Normalize spaced dashes to clean em-dash or --
    s = re.sub(r"\s*--\s*", " — ", s)
    s = re.sub(r"\s+-\s+", " — ", s)
    return s.strip()


def last_word(line: str) -> str:
    words = WORD_RE.findall(line.lower())
    return words[-1].strip("'") if words else ""


def is_clean_haiku(l0: str, l1: str, l2: str) -> bool:
    if not (l0 and l1 and l2):
        return False
    # Reject URLs, hashtags, handles, digits, excessive symbols
    full = f"{l0}\n{l1}\n{l2}"
    if any(ch in full for ch in ("#", "@", "http", "_", "[", "]", "*")):
        return False
    if sum(c.isdigit() for c in full) > 0:
        return False
    # Ensure line 3 ends on a real content word, not a dangling preposition/article
    end_w = last_word(l2)
    if not end_w or end_w in DANGLING_END_WORDS:
        return False
    # Modern English haiku syllable range: 7 to 18 total, each line 1 to 8
    s0, s1, s2 = count_line_syllables(l0), count_line_syllables(l1), count_line_syllables(l2)
    if not (1 <= s0 <= 8 and 2 <= s1 <= 9 and 1 <= s2 <= 8):
        return False
    total = s0 + s1 + s2
    if not (7 <= total <= 18):
        return False
    return True


def main():
    rng = random.Random(42)
    src_csv = Path("corpus/haiku/haikurnn_haikus.csv")
    out_dir = Path("data/haiku")
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file("data/v3/tokenizer_v3.json")
    eot_id = tok.token_to_id("<|endoftext|>")
    haiku_tag = tok.token_to_id("<|noir|>")

    seen: set[str] = set()
    poems: list[str] = []
    by_src: dict[str, int] = {}

    with open(src_csv, encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            src = (row.get("source") or "").strip()
            if src not in LITERARY_SOURCES:
                continue
            l0 = clean_line(row.get("0", ""))
            l1 = clean_line(row.get("1", ""))
            l2 = clean_line(row.get("2", ""))
            if not is_clean_haiku(l0, l1, l2):
                continue
            poem = f"{l0}\n{l1}\n{l2}"
            key = poem.lower()
            if key in seen:
                continue
            seen.add(key)
            poems.append(poem)
            by_src[src] = by_src.get(src, 0) + 1

    rng.shuffle(poems)
    n_val = max(500, int(len(poems) * 0.08))
    val_poems, tr_poems = poems[:n_val], poems[n_val:]

    def encode_list(plist: list[str]) -> np.ndarray:
        ids: list[int] = []
        for p in plist:
            ids.append(haiku_tag)
            ids.extend(tok.encode(p).ids)
            ids.append(eot_id)
        return np.array(ids, dtype=np.uint16)

    arr_tr = encode_list(tr_poems)
    arr_va = encode_list(val_poems)
    arr_tr.tofile(out_dir / "haiku_train.bin")
    arr_va.tofile(out_dir / "haiku_val.bin")

    print(f"Kept {len(poems):,} clean literary haikus ({by_src})")
    print(f"  haiku_train.bin: {len(arr_tr):>8,} tok ({len(tr_poems):,} poems)")
    print(f"  haiku_val.bin:   {len(arr_va):>8,} tok ({len(val_poems):,} poems)")
    print("\nSample cleaned haikus:")
    for sample in val_poems[:4]:
        print("  ---")
        for ln in sample.split("\n"):
            print("  ", ln)


if __name__ == "__main__":
    main()
