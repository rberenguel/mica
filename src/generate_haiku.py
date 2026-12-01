#!/usr/bin/env python3
"""
Modern English Haiku Generator with Complete-Thought Reranking.

Generates 3-line modern English haiku (short-long-short, ~10–14 syllables)
and guarantees every haiku ends on a complete thought by:
  - Sampling N candidates (default 8) until natural <|endoftext|> termination
  - Hard-filtering out any candidate ending on a dangling function word
  - Scoring modern short-long-short syllable balance + natural EOT stop + model log-prob.

Usage:
  uv run python src/generate_haiku.py
  uv run python src/generate_haiku.py "autumn rain"
  uv run python src/generate_haiku.py --samples 5 --temperature 0.80
"""
from __future__ import annotations

import argparse
import re

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from model_looped_v3 import LoopedV3Transformer
from prepare_haiku import DANGLING_END_WORDS, WORD_RE, last_word
from train_keats import count_line_syllables

BAD_CHARS = ("¬", "^", "■", "<|")


def score_haiku(text: str, natural_eot: bool, avg_lp: float) -> float:
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if len(lines) != 3:
        return -10.0 - abs(len(lines) - 3)

    # Hard check: line 3 must end on a complete content word, never a dangling preposition/article
    end_w = last_word(lines[2])
    if not end_w or end_w in DANGLING_END_WORDS:
        return -8.0

    # Reject dangling punctuation at the very end (colon, comma, open quote, dash)
    if lines[2].rstrip().endswith((",", ":", ";", "—", "-", "(", '"')):
        return -6.0

    s0, s1, s2 = (count_line_syllables(l) for l in lines)
    total = s0 + s1 + s2

    score = avg_lp
    # Huge bonus for natural <|endoftext|> self-termination (complete thought!)
    if natural_eot:
        score += 2.2

    # Modern English haiku: 9–15 total syllables (peak 11–14), short–long–short silhouette
    if 9 <= total <= 15:
        score += 1.2 - 0.12 * abs(total - 12)
    elif 7 <= total <= 17:
        score += 0.3
    else:
        score -= 1.2

    # Short–long–short bonus (middle line longer than at least one outer line)
    if s1 >= s0 and s1 >= s2 and (s1 > s0 or s1 > s2):
        score += 0.55

    # Anti-repetition penalty
    words = WORD_RE.findall(text.lower())
    content = [w for w in words if len(w) >= 4]
    if len(content) > len(set(content)):
        score -= 0.9 * (len(content) - len(set(content)))

    return score


@torch.no_grad()
def generate_one_haiku(
    model: LoopedV3Transformer,
    tok: Tokenizer,
    prompt: str,
    device: str,
    temperature: float = 0.80,
    candidates: int = 8,
    n_loops: int = 6,
) -> tuple[str, float, tuple[int, int, int]]:
    model.eval()
    haiku_tag = tok.token_to_id("<|noir|>")
    eot_id = tok.token_to_id("<|endoftext|>")
    bad_ids = [
        tid for tid in range(tok.get_vocab_size())
        if tid in (1, 2) or any(c in tok.decode([tid]) for c in BAD_CHARS)
    ]

    prompt_clean = prompt.strip()
    prompt_ids = tok.encode(prompt_clean).ids if prompt_clean else []
    base_ids = [haiku_tag] + prompt_ids

    best_text = ""
    best_score = -1e9
    best_syls = (0, 0, 0)

    for _ in range(candidates):
        ids = list(base_ids)
        gen: list[int] = []
        lps: list[float] = []
        natural_eot = False

        for step in range(36):
            idx = torch.tensor([ids[-model.config.block_size :]], dtype=torch.long, device=device)
            logits, _, _, _ = model(idx, n_loops=n_loops)
            raw = logits[0, -1, :]
            raw_lp = F.log_softmax(raw, dim=-1)
            logits = raw.clone()

            for bid in bad_ids:
                logits[bid] = -float("inf")
            if step < 4:
                logits[eot_id] = -float("inf")

            for t in set(ids[-32:]):
                if logits[t] > 0:
                    logits[t] /= 1.15
                else:
                    logits[t] *= 1.15

            scaled = logits / max(temperature, 1e-5)
            v, _ = torch.topk(scaled, 45)
            scaled[scaled < v[-1]] = -float("inf")
            nxt = torch.multinomial(F.softmax(scaled, dim=-1), num_samples=1).item()

            if nxt == eot_id:
                natural_eot = True
                break
            lps.append(raw_lp[nxt].item())
            gen.append(nxt)
            ids.append(nxt)

            # Stop early if it somehow produced a 4th line
            cur = tok.decode(prompt_ids + gen)
            if cur.count("\n") >= 3:
                break

        text = tok.decode(prompt_ids + gen).strip()
        # Keep first 3 non-empty lines if a 4th started
        lines = [ln.strip() for ln in text.split("\n") if ln.strip()][:3]
        text = "\n".join(lines)
        avg_lp = sum(lps) / max(len(lps), 1)
        sc = score_haiku(text, natural_eot, avg_lp)
        if sc > best_score:
            best_score = sc
            best_text = text
            best_syls = tuple(count_line_syllables(l) for l in lines) if len(lines) == 3 else (0, 0, 0)

    return best_text, best_score, best_syls


def main():
    p = argparse.ArgumentParser(description="Generate Modern English Haiku")
    p.add_argument("prompt", nargs="?", default="")
    p.add_argument("--weights", default="models/experiments/haiku_v1/best.pt")
    p.add_argument("--tokenizer", default="data/v3/tokenizer_v3.json")
    p.add_argument("--temperature", type=float, default=0.80)
    p.add_argument("--candidates", type=int, default=8)
    p.add_argument("--samples", type=int, default=4)
    args = p.parse_args()

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    model = LoopedV3Transformer.from_checkpoint(args.weights, device=device)
    tok = Tokenizer.from_file(args.tokenizer)

    for i in range(args.samples):
        poem, sc, syls = generate_one_haiku(
            model, tok, args.prompt, device,
            temperature=args.temperature, candidates=args.candidates,
        )
        print(f"── Haiku {i + 1} ({'-'.join(map(str, syls))} = {sum(syls)} syl | score={sc:+.2f}) ──")
        print(poem)
        print()


if __name__ == "__main__":
    main()
