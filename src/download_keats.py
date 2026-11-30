#!/usr/bin/env python3
"""
Download curated public-domain Romantic & Lyric poetry from Project Gutenberg
for training a small poetry LM.

Saves raw texts into:
  corpus/keats/keats_*.txt    (John Keats — primary target voice)
  corpus/keats/verse_*.txt    (Romantic & lyric circle — Shelley, Byron, Milton,
                               Coleridge, Wordsworth, Blake, Tennyson, Poe, etc.)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import subprocess
import time
from pathlib import Path

# (filename_stem, gutenberg_id, description)
KEATS_BOOKS = [
    ("keats_complete",     23684, "John Keats — Complete Poetical Works"),
    ("keats_poems_1820",   2490,  "John Keats — Lamia, Isabella, Eve of St. Agnes, Hyperion, Odes"),
    ("keats_endymion",     24280, "John Keats — Endymion"),
]

VERSE_BOOKS = [
    ("verse_shelley",      4800,  "Percy Bysshe Shelley — Complete Poetical Works"),
    ("verse_byron_childe", 5131,  "Lord Byron — Childe Harold's Pilgrimage"),
    ("verse_byron_juan",   21700, "Lord Byron — Don Juan"),
    ("verse_coleridge",    29090, "Samuel Taylor Coleridge — Complete Poetical Works"),
    ("verse_wordsworth",   9622,  "William Wordsworth — Lyrical Ballads"),
    ("verse_wordsworth_p", 12383, "William Wordsworth — Poems in Two Volumes"),
    ("verse_blake",        1934,  "William Blake — Songs of Innocence and of Experience"),
    ("verse_milton",       26,    "John Milton — Paradise Lost"),
    ("verse_milton_reg",   58,    "John Milton — Paradise Regained"),
    ("verse_tennyson",     8601,  "Alfred, Lord Tennyson — Poems"),
    ("verse_tennyson_id",  610,   "Alfred, Lord Tennyson — Idylls of the King"),
    ("verse_poe",          10031, "Edgar Allan Poe — Complete Poetical Works"),
    ("verse_shakespeare",  1041,  "William Shakespeare — Sonnets"),
    ("verse_dickinson",    12242, "Emily Dickinson — Poems"),
    ("verse_rossetti",     16950, "Christina Rossetti — Goblin Market and Other Poems"),
    ("verse_ebrowning",    2002,  "Elizabeth Barrett Browning — Sonnets from the Portuguese"),
    ("verse_rbrowning",    4252,  "Robert Browning — Dramatic Lyrics & Poems"),
    ("verse_yeats",        38877, "W. B. Yeats — The Wind Among the Reeds"),
    ("verse_whitman",      1322,  "Walt Whitman — Leaves of Grass"),
    ("verse_swinburne",    35402, "Algernon Charles Swinburne — Poems and Ballads"),
    ("verse_spenser",      15272, "Edmund Spenser — The Faerie Queene (Book I-III)"),
    ("verse_longfellow",   1365,  "Henry Wadsworth Longfellow — Complete Poetical Works"),
    ("verse_burns",        1279,  "Robert Burns — Poems and Songs"),
    ("verse_wilde",        1057,  "Oscar Wilde — Poems"),
]


def fetch_gutenberg(pg_id: int) -> str | None:
    url = f"https://aleph.pglaf.org/cache/epub/{pg_id}/pg{pg_id}.txt"
    try:
        res = subprocess.run(
            ["curl", "-4", "-fsSL", "--connect-timeout", "15", "--max-time", "360", url],
            capture_output=True,
            timeout=370,
        )
        if res.returncode == 0 and len(res.stdout) > 1000:
            return res.stdout.decode("utf-8", errors="replace")
    except Exception:
        pass
    return None


def main():
    out_dir = Path("corpus/keats")
    out_dir.mkdir(parents=True, exist_ok=True)

    all_books = KEATS_BOOKS + VERSE_BOOKS
    ok = 0
    todo = []
    for stem, pg_id, desc in all_books:
        dst = out_dir / f"{stem}.txt"
        if dst.exists() and dst.stat().st_size > 1000:
            print(f"[skip] {dst.name:24s} ({dst.stat().st_size // 1024:4d} KB) — {desc}", flush=True)
            ok += 1
        else:
            todo.append((stem, pg_id, desc, dst))

    if todo:
        print(f"\nFetching {len(todo)} remaining volumes (4 parallel workers, 6 min timeout)...", flush=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = {pool.submit(fetch_gutenberg, pg_id): (stem, pg_id, desc, dst) for stem, pg_id, desc, dst in todo}
            for fut in as_completed(futs):
                stem, pg_id, desc, dst = futs[fut]
                text = fut.result()
                if text:
                    dst.write_text(text, encoding="utf-8")
                    print(f"[ ok ] {dst.name:24s} ({len(text) // 1024:4d} KB) — {desc}", flush=True)
                    ok += 1
                else:
                    print(f"[FAIL] {dst.name:24s} (PG #{pg_id}) — {desc}", flush=True)

    print(f"\nDownloaded {ok}/{len(all_books)} poetry volumes into {out_dir}/", flush=True)


if __name__ == "__main__":
    main()
