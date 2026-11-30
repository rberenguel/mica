#!/usr/bin/env python3
"""
Build a strictly rhymed-verse dataset (data/keats/rhymed_{train,val}.bin) from
corpus/keats/*.txt by filtering out blank verse (Hyperion, Milton, Whitman)
and keeping only stanzas that contain real phonetic end-rhymes.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from prepare_keats import clean_verse_volume, encode_docs, group_stanzas_into_docs
from rl_keats_sonnet import phonetic_rhyme_key


def stanza_has_rhymes(stanza: str) -> bool:
    lines = [ln.strip() for ln in stanza.split("\n") if ln.strip()]
    if len(lines) < 4:
        return False
    keys = [phonetic_rhyme_key(ln) for ln in lines]
    hits = 0
    matched = set()
    for i in range(len(lines)):
        if i in matched:
            continue
        w1, k1 = keys[i]
        if not k1:
            continue
        for d in (1, 2, 3):
            j = i + d
            if j < len(lines) and j not in matched:
                w2, k2 = keys[j]
                if k2 and k1 == k2 and w1 != w2:
                    hits += 1
                    matched.add(i)
                    matched.add(j)
                    break
    return hits >= max(1, len(lines) // 4)


def main():
    rng = random.Random(42)
    in_dir = Path("corpus/keats")
    out_dir = Path("data/keats")
    tok = Tokenizer.from_file("data/v3/tokenizer_v3.json")
    eot_id = tok.token_to_id("<|endoftext|>")
    keats_tag = tok.token_to_id("<|noir|>")

    rhymed_stanzas: list[str] = []
    for path in sorted(in_dir.glob("*.txt")):
        stanzas = clean_verse_volume(path.read_text(encoding="utf-8", errors="replace"))
        kept = [s for s in stanzas if stanza_has_rhymes(s)]
        if kept:
            print(f"  {path.name:24s} -> {len(kept):4d}/{len(stanzas):4d} rhymed stanzas")
            # Upweight Keats rhymed stanzas 2x
            mult = 2 if path.name.startswith("keats_") else 1
            rhymed_stanzas.extend(kept * mult)

    docs = group_stanzas_into_docs(rhymed_stanzas, stanzas_per_doc=6)
    rng.shuffle(docs)
    n_val = max(12, int(len(docs) * 0.08))
    val_docs, tr_docs = docs[:n_val], docs[n_val:]

    arr_tr = encode_docs(tok, tr_docs, keats_tag, eot_id)
    arr_va = encode_docs(tok, val_docs, keats_tag, eot_id)
    arr_tr.tofile(out_dir / "rhymed_train.bin")
    arr_va.tofile(out_dir / "rhymed_val.bin")

    print(f"\nSaved rhymed verse binaries to {out_dir}/")
    print(f"  rhymed_train: {len(arr_tr):>9,} tok ({len(tr_docs)} docs)")
    print(f"  rhymed_val:   {len(arr_va):>9,} tok ({len(val_docs)} docs)")


if __name__ == "__main__":
    main()
