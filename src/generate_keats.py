#!/usr/bin/env python3
"""
Rhyme- & Meter-Guided Sonnet Generator for Keats Looped v3.

Precomputes phonetic rhyme buckets over all 5,000 BPE tokens in tokenizer_v3.json,
then generates structured 14-line Shakespearean sonnets (ABAB CDCD EFEF GG) or
quatrains (ABAB) by:
  - Gently nudging newline probability around 9–11 syllables (iambic pentameter)
  - On target rhyme lines (e.g. line 3 matching line 1, line 4 matching line 2,
    line 14 matching line 13), applying a targeted logit boost to whole-word
    vocabulary tokens sharing the target phonetic rhyme key (excluding the
    exact same word so it never self-rhymes).

Usage:
  uv run python src/generate_keats.py "When I have fears that I may cease to be"
  uv run python src/generate_keats.py --weights models/experiments/keats_rhymed/best.pt --lines 14
"""
from __future__ import annotations

import argparse
import re
from collections import defaultdict

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from model_looped_v3 import LoopedV3Transformer
from rl_keats_sonnet import phonetic_rhyme_key, sonnet_reward
from train_keats import count_line_syllables

WORD_TOK_RE = re.compile(r"^ [a-zA-Z]{2,}$")
SHORT_VALID_WORDS = {"be", "me", "he", "we", "by", "my", "so", "go", "no", "do", "to", "in", "on", "up"}
STOP_NON_WORDS = {"com", "aw", "sto", "ing", "ed", "er", "es", "ly", "ti", "th", "wh", "ch", "sh", "qu"}
BAD_CHARS = ("¬", "^", "■", "<|")

# Sonnet schemes & stanza breaks
SONNET_FORMS = {
    "shakespeare": ("ABABCDCDEFEFGG", {4, 8, 12}, {13, 14}),   # 4 + 4 + 4 + 2 (indented couplet)
    "petrarchan":  ("ABBAABBACDCDCD", {8}, set()),              # 8 + 6 (octave + sestet)
}


def build_rhyme_index(tok: Tokenizer) -> tuple[dict[str, list[int]], dict[int, str], list[int]]:
    """Map phonetic rhyme_key -> list of clean whole-word token IDs (with leading space)."""
    rhyme_to_ids: dict[str, list[int]] = defaultdict(list)
    id_to_word: dict[int, str] = {}
    bad_ids: list[int] = [1, 2]

    for tid in range(tok.get_vocab_size()):
        s = tok.decode([tid])
        if any(c in s for c in BAD_CHARS):
            bad_ids.append(tid)
            continue
        if WORD_TOK_RE.match(s):
            w, key = phonetic_rhyme_key(s)
            if not w or not key or w in STOP_NON_WORDS:
                continue
            if len(w) == 2 and w not in SHORT_VALID_WORDS:
                continue
            rhyme_to_ids[key].append(tid)
            id_to_word[tid] = w
    return rhyme_to_ids, id_to_word, bad_ids


@torch.no_grad()
def _sample_one_line(
    model: LoopedV3Transformer,
    tok: Tokenizer,
    prefix_ids: list[int],
    device: str,
    need_rhyme: bool,
    target_word: str,
    target_key: str,
    cand_rhyme_ids: list[int],
    nl_ids: list[int],
    punct_end_ids: list[int],
    bad_ids: list[int],
    eot_id: int,
    temperature: float,
    rhyme_boost: float,
    rep_penalty: float,
    n_loops: int,
) -> tuple[list[int], str, float, bool]:
    """Sample a single pentameter line with soft rhyme steering; returns (new_ids, text, avg_lp, rhymed)."""
    ids = list(prefix_ids)
    line_tokens: list[int] = []
    lps: list[float] = []
    rhyme_landed = False

    for _ in range(22):
        idx = torch.tensor([ids[-model.config.block_size :]], dtype=torch.long, device=device)
        logits, _, _, _ = model(idx, n_loops=n_loops)
        raw_logits = logits[0, -1, :].clone()
        raw_lp = F.log_softmax(raw_logits, dim=-1)
        logits = raw_logits

        for bid in bad_ids:
            logits[bid] = -float("inf")
        logits[eot_id] = -float("inf")

        for t in set(ids[-64:]):
            if logits[t] > 0:
                logits[t] /= rep_penalty
            else:
                logits[t] *= rep_penalty

        cur_line = tok.decode(line_tokens)
        syls = count_line_syllables(cur_line)

        if syls < 8:
            for nid in nl_ids:
                logits[nid] -= 8.0

        # Soft rhyme boost in the 8–10 syllable landing zone (keeps grammar intact!)
        if need_rhyme and not rhyme_landed and 8 <= syls <= 10 and cand_rhyme_ids:
            boost = rhyme_boost if syls == 8 else rhyme_boost + 1.8
            for rid in cand_rhyme_ids:
                logits[rid] += boost

        if rhyme_landed:
            if not cur_line.rstrip().endswith((".", ",", ";", "!", "?", ":")):
                for nid in nl_ids:
                    logits[nid] += 5.0
                for pid in punct_end_ids:
                    logits[pid] += 2.5
            else:
                ids.extend(tok.encode("\n").ids)
                break
        elif syls >= 10:
            if syls >= 11:
                ids.extend(tok.encode("\n").ids)
                break
            for nid in nl_ids:
                logits[nid] += 4.5

        scaled = logits / max(temperature, 1e-5)
        v, _ = torch.topk(scaled, 45)
        scaled[scaled < v[-1]] = -float("inf")
        nxt = torch.multinomial(F.softmax(scaled, dim=-1), num_samples=1).item()

        lps.append(raw_lp[nxt].item())
        tok_str = tok.decode([nxt])
        ids.append(nxt)

        if "\n" in tok_str:
            if tok_str.split("\n")[0]:
                line_tokens.append(nxt)
            break

        line_tokens.append(nxt)
        if need_rhyme and nxt in cand_rhyme_ids:
            rhyme_landed = True

    finished = tok.decode(line_tokens).replace("\n", "").strip()
    if finished:
        finished = finished[0].upper() + finished[1:]
    w_end, k_end = phonetic_rhyme_key(finished)
    rhymed = bool(need_rhyme and k_end and k_end == target_key and w_end != target_word)
    avg_lp = sum(lps) / max(len(lps), 1)
    if ids[-1] not in nl_ids:
        ids.extend(tok.encode("\n").ids)
    return ids[len(prefix_ids) :], finished, avg_lp, rhymed


@torch.no_grad()
def generate_sonnet(
    model: LoopedV3Transformer,
    tok: Tokenizer,
    prompt_line: str,
    device: str,
    form: str = "shakespeare",
    temperature: float = 0.78,
    rhyme_boost: float = 3.8,
    rep_penalty: float = 1.18,
    n_loops: int = 6,
    candidates_per_line: int = 4,
) -> str:
    model.eval()
    rhyme_to_ids, id_to_word, bad_ids = build_rhyme_index(tok)
    keats_tag = tok.token_to_id("<|noir|>")
    eot_id = tok.token_to_id("<|endoftext|>")
    nl_ids = [tid for tid in range(tok.get_vocab_size()) if "\n" in tok.decode([tid]) and tok.decode([tid]).strip() == ""]
    punct_end_ids = [tid for tid in range(tok.get_vocab_size()) if tok.decode([tid]) in (".", ",", ";", "!", "?", ":")]

    scheme, stanza_breaks, indent_lines = SONNET_FORMS[form]
    n_lines = len(scheme)

    first_line = prompt_line.strip()
    scheme_targets: dict[str, tuple[str, str]] = {}

    w0, k0 = phonetic_rhyme_key(first_line)
    if k0:
        scheme_targets[scheme[0]] = (w0, k0)

    lines = [first_line]
    ids = [keats_tag] + tok.encode(first_line + "\n").ids

    for line_idx in range(1, n_lines):
        letter = scheme[line_idx]
        need_rhyme = letter in scheme_targets
        target_word, target_key = scheme_targets.get(letter, ("", ""))
        cand_rhyme_ids = [
            tid for tid in rhyme_to_ids.get(target_key, [])
            if id_to_word.get(tid, "") != target_word
        ] if need_rhyme else []

        n_cands = candidates_per_line if need_rhyme else 2
        best = None
        best_score = -1e9
        for _ in range(n_cands):
            new_ids, text, avg_lp, rhymed = _sample_one_line(
                model, tok, ids, device,
                need_rhyme, target_word, target_key, cand_rhyme_ids,
                nl_ids, punct_end_ids, bad_ids, eot_id,
                temperature, rhyme_boost, rep_penalty, n_loops,
            )
            if not text:
                continue
            syls = count_line_syllables(text)
            meter_bonus = 0.6 if 9 <= syls <= 11 else -0.3 * abs(syls - 10)
            score = avg_lp + (2.4 if rhymed else 0.0) + meter_bonus
            if score > best_score:
                best_score = score
                best = (new_ids, text)

        if best is None:
            continue
        new_ids, finished_line = best
        ids.extend(new_ids)
        lines.append(finished_line)

        if letter not in scheme_targets:
            wi, ki = phonetic_rhyme_key(finished_line)
            if ki:
                scheme_targets[letter] = (wi, ki)

    out_lines: list[str] = []
    for idx_1, ln in enumerate(lines, start=1):
        prefix = "  " if idx_1 in indent_lines else ""
        out_lines.append(prefix + ln)
        if idx_1 in stanza_breaks and idx_1 < len(lines):
            out_lines.append("")
    return "\n".join(out_lines)


def main():
    p = argparse.ArgumentParser(description="Rhyme- & Meter-Guided Sonnet Generator")
    p.add_argument("prompt", nargs="?", default="When I have fears that I may cease to be")
    p.add_argument("--weights", default="models/experiments/keats_v2_p2/best.pt")
    p.add_argument("--tokenizer", default="data/v3/tokenizer_v3.json")
    p.add_argument("--form", choices=["shakespeare", "petrarchan"], default="shakespeare")
    p.add_argument("--temperature", type=float, default=0.78)
    p.add_argument("--rhyme-boost", type=float, default=4.2)
    p.add_argument("--samples", type=int, default=2)
    args = p.parse_args()

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    model = LoopedV3Transformer.from_checkpoint(args.weights, device=device)
    tok = Tokenizer.from_file(args.tokenizer)

    for i in range(args.samples):
        poem = generate_sonnet(
            model, tok, args.prompt, device,
            form=args.form, temperature=args.temperature, rhyme_boost=args.rhyme_boost,
        )
        sc, info = sonnet_reward(poem)
        print(f"── Sonnet {i + 1} ({args.form} | score={sc:+.2f} | rhymes={info['pairs']:.0f} | lines={info['lines']:.0f} | meter={info['meter']:+.2f}) ──")
        print(poem)
        print()


if __name__ == "__main__":
    main()
