#!/usr/bin/env python3
"""
Dedicated Sonnet & Rhyme GRPO RL for Keats Looped v3.

Starts from models/experiments/keats_v2_p2/best.pt and optimizes directly for:
  1. True phonetic end-rhymes (ABAB / ABBA / AABB / closing couplet, no self-rhymes)
  2. Pentameter line cadence (9–11 syllables, peak 10; balanced line widths)
  3. Sonnet / quatrain structure (clean line breaks, target 8–14 lines, no prose walls)
  4. Anti-repetition (penalizes 3-gram loops, close word echoes, duplicate lines)

Uses Group Size G=8 rollouts per prompt so GRPO reliably finds rhyming winners
and reinforces them under a KL trust region to the reference checkpoint.

Usage:
  uv run python src/rl_keats_sonnet.py \
    --init-from models/experiments/keats_v2_p2/best.pt \
    --out-dir models/experiments/keats_sonnet_rl \
    --log-csv logs/keats/sonnet_rl.csv \
    --steps 400
"""
from __future__ import annotations

import argparse
import copy
import csv
import dataclasses
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from model_looped_v3 import LoopedV3Transformer
from train_looped_v3 import (
    completion_logprobs_v3,
    evaluate_sequential,
    sample_rollouts_v3,
    set_dropout,
)
from train_keats import count_line_syllables, sample_poem


WORD_RE = re.compile(r"[a-zA-Z']+")
PROSE_DIALOGUE_RE = re.compile(r"\b(?:said he|said she|she said|he said|cried he|asked she)\b", re.I)

# Phonetic rhyme-tail normalizations (order matters: longest suffixes first)
PHONETIC_RULES = [
    (re.compile(r"eigh$"), "AY"),
    (re.compile(r"igh$"), "AY_I"),
    (re.compile(r"ight$"), "AYT"),
    (re.compile(r"ite$"), "AYT"),
    (re.compile(r"ign$"), "AYN"),
    (re.compile(r"ine$"), "AYN"),
    (re.compile(r"aind?$"), "AYN"),
    (re.compile(r"ain$"), "EYN"),
    (re.compile(r"ane$"), "EYN"),
    (re.compile(r"ay$"), "EY"),
    (re.compile(r"ey$"), "EY"),
    (re.compile(r"air$"), "EHR"),
    (re.compile(r"are$"), "EHR"),
    (re.compile(r"ear$"), "EER"),
    (re.compile(r"ere$"), "EER"),
    (re.compile(r"eer$"), "EER"),
    (re.compile(r"ore$"), "OAR"),
    (re.compile(r"oar$"), "OAR"),
    (re.compile(r"oor$"), "OAR"),
    (re.compile(r"our$"), "OAR"),
    (re.compile(r"ow$"), "OH"),
    (re.compile(r"oe$"), "OH"),
    (re.compile(r"ew$"), "OO"),
    (re.compile(r"ue$"), "OO"),
    (re.compile(r"oo$"), "OO"),
    (re.compile(r"all$"), "AWL"),
    (re.compile(r"awl$"), "AWL"),
    (re.compile(r"ee([a-z]?)$"), r"EE\1"),
    (re.compile(r"ea([a-z]?)$"), r"EE\1"),
    (re.compile(r"([aeiou])([bcdfghjklmnpqrstvwxz])e$"), r"\1\2_LONG"),
]
VOWEL_TAIL_RE = re.compile(r"([aeiouy][a-z]*)$")


def phonetic_rhyme_key(line: str) -> tuple[str, str]:
    """Return (last_word, phonetic_rhyme_key) for end-rhyme matching."""
    words = WORD_RE.findall(line.lower())
    if not words:
        return "", ""
    w = words[-1].replace("'", "")
    if len(w) < 2:
        return w, w
    # Strip trailing plural/possessive 's' only when matching base? Keep exact 's' so rhymes agree in number
    for pat, repl in PHONETIC_RULES:
        m = pat.search(w)
        if m:
            return w, pat.sub(repl, w[m.start():])
    m = VOWEL_TAIL_RE.search(w)
    tail = m.group(1) if m else w[-2:]
    if len(tail) == 1 and len(w) >= 2:
        tail = w[-2:]
    return w, tail


def sonnet_reward(text: str, natural_stop: bool = False) -> tuple[float, dict[str, float]]:
    """
    Verifiable reward for rhymed Romantic sonnets / quatrains.
    Returns (total_reward, breakdown_dict).
    """
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    n_lines = len(lines)
    if n_lines < 3:
        return -1.5, {"rhyme": 0.0, "meter": 0.0, "form": -1.5, "rep": 0.0, "pairs": 0.0, "lines": float(n_lines)}

    # 1. Form & line-count structure (sweet spot: 8–14 lines, peak at 14 = sonnet)
    if 12 <= n_lines <= 14:
        form_score = 1.0 - 0.1 * abs(14 - n_lines)
    elif 8 <= n_lines < 12:
        form_score = 0.6 + 0.08 * (n_lines - 8)
    elif 4 <= n_lines < 8:
        form_score = 0.25 + 0.08 * (n_lines - 4)
    else:
        form_score = max(-0.5, 0.7 - 0.15 * abs(n_lines - 14))

    # Penalize prose walls and novel dialogue tags
    prose_walls = sum(1 for ln in lines if len(ln) > 76)
    tiny_frags = sum(1 for ln in lines if len(ln) < 16)
    form_score -= 0.35 * prose_walls + 0.18 * tiny_frags
    if PROSE_DIALOGUE_RE.search(text):
        form_score -= 0.6

    # 2. Meter & phrase-length balance (pentameter: 9–11 syllables, peak 10)
    syls = [count_line_syllables(ln) for ln in lines]
    meter_per_line = []
    for s in syls:
        if 9 <= s <= 11:
            meter_per_line.append(1.0 - 0.2 * abs(s - 10))
        elif 7 <= s <= 13:
            meter_per_line.append(0.35)
        else:
            meter_per_line.append(-0.35)
    meter_score = 1.1 * (sum(meter_per_line) / n_lines)

    # Reward consistent line widths (low std dev of char lengths)
    lengths = [len(ln) for ln in lines]
    mean_len = sum(lengths) / n_lines
    std_len = (sum((l - mean_len) ** 2 for l in lengths) / n_lines) ** 0.5
    if 32 <= mean_len <= 56 and std_len < 12:
        meter_score += 0.25

    # 3. Phonetic end-rhyme scheme (ABAB, ABBA, AABB, plus closing couplet bonus!)
    keys = [phonetic_rhyme_key(ln) for ln in lines]
    rhyme_pairs = 0
    matched = set()
    for i in range(n_lines):
        if i in matched:
            continue
        w1, k1 = keys[i]
        if not k1:
            continue
        # Check ABAB (i+2), AABB (i+1), ABBA (i+3)
        for delta in (2, 1, 3):
            j = i + delta
            if j < n_lines and j not in matched:
                w2, k2 = keys[j]
                if k2 and k1 == k2 and w1 != w2:
                    rhyme_pairs += 1
                    matched.add(i)
                    matched.add(j)
                    break

    rhyme_ratio = (2 * rhyme_pairs) / n_lines  # 0.0 to 1.0 (1.0 = every line rhymes!)
    rhyme_score = 2.2 * rhyme_ratio

    # Extra bonus for a true closing rhyming couplet (Shakespearean sonnet finish!)
    if n_lines >= 4:
        wa, ka = keys[-2]
        wb, kb = keys[-1]
        if ka and ka == kb and wa != wb:
            rhyme_score += 0.35

    # 4. Anti-repetition & hygiene
    rep_pen = 0.0
    words = WORD_RE.findall(text.lower())
    if len(words) >= 10:
        trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
        uniq = len(set(trigrams)) / len(trigrams)
        if uniq < 0.88:
            rep_pen -= (0.88 - uniq) * 5.0

    # Content-word echoes within 10 words
    echoes = 0
    for i, w in enumerate(words):
        if len(w) >= 4 and w in words[max(0, i - 10) : i]:
            echoes += 1
    rep_pen -= min(1.5, echoes * 0.22)

    # Duplicate lines or identical end-word repetition
    norm_lines = [ln.lower() for ln in lines]
    if len(norm_lines) > len(set(norm_lines)):
        rep_pen -= 0.8 * (len(norm_lines) - len(set(norm_lines)))
    end_words = [w for w, _ in keys if w]
    if len(end_words) > len(set(end_words)):
        rep_pen -= 0.4 * (len(end_words) - len(set(end_words)))

    # Clean ending punctuation bonus
    if text.rstrip().endswith((".", "!", "?")):
        form_score += 0.2

    total = form_score + meter_score + rhyme_score + rep_pen
    return total, {
        "rhyme": rhyme_score,
        "meter": meter_score,
        "form": form_score,
        "rep": rep_pen,
        "pairs": float(rhyme_pairs),
        "lines": float(n_lines),
    }


SONNET_PROMPTS = [
    "Season of mists and mellow fruitfulness,\n",
    "When I have fears that I may cease to be\n",
    "Bright star, would I were stedfast as thou art--\n",
    "Much have I travell'd in the realms of gold,\n",
    "To one who has been long in city pent,\n",
    "The poetry of earth is never dead:\n",
    "O soft embalmer of the still midnight,\n",
    "Deep in the shady sadness of a vale\n",
    "A thing of beauty is a joy for ever:\n",
    "Shall I compare thee to a summer's day?\n",
    "O wild West Wind, thou breath of Autumn's being,\n",
    "The moon has risen o'er the silent sea,\n",
    "Upon the shore where ancient shadows sleep,\n",
    "In autumn twilight when the roses fade,\n",
    "Beneath the cypress where the nightingale\n",
    "Through silver clouds the lonely starlight falls,\n",
]


def parse_args():
    p = argparse.ArgumentParser(description="Sonnet & Rhyme GRPO RL for Keats Looped v3")
    p.add_argument("--init-from", default="models/experiments/keats_v2_p2/best.pt")
    p.add_argument("--tokenizer", default="data/v3/tokenizer_v3.json")
    p.add_argument("--keats-val", default="data/keats/keats_val.bin")
    p.add_argument("--out-dir", default="models/experiments/keats_sonnet_rl")
    p.add_argument("--log-csv", default="logs/keats/sonnet_rl.csv")

    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.88)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--kl-beta", type=float, default=0.08)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-loops", type=int, default=6)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Keats Sonnet & Rhyme GRPO (G={args.group_size}, max_new={args.max_new_tokens})")

    tok = Tokenizer.from_file(args.tokenizer)
    keats_tag = tok.token_to_id("<|noir|>")
    keats_va = np.memmap(args.keats_val, dtype=np.uint16, mode="r")

    model = LoopedV3Transformer.from_checkpoint(args.init_from, device=device)
    set_dropout(model, 0.0)
    cfg = model.config

    ref_model = copy.deepcopy(model).eval()
    set_dropout(ref_model, 0.0)
    for p in ref_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log_csv)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["step", "ce_loss", "keats_val", "muon_lr", "critic_acc", "prosody", "kl", "rhyme_pairs", "avg_lines"])

    rng = random.Random(args.seed)
    best_reward = -1e9
    t0 = time.time()

    ema_rew = 0.0
    ema_pairs = 0.0
    ema_lines = 0.0
    ema_kl = 0.0

    for step in range(1, args.steps + 1):
        prompt_str = rng.choice(SONNET_PROMPTS)
        prompt_ids = [keats_tag] + tok.encode(prompt_str).ids

        # 1. Sample G=8 rollouts
        gen_lists, nat_stops = sample_rollouts_v3(
            model, tok, prompt_ids, args.group_size, args.max_new_tokens,
            args.temperature, device, args.eval_loops, top_k=50,
        )

        # 2. Score every rollout with verifiable sonnet/rhyme/meter reward
        rewards = []
        pairs_list = []
        lines_list = []
        full_seqs = []
        for g, nat in zip(gen_lists, nat_stops):
            full = prompt_ids + g
            full_seqs.append(full)
            text = tok.decode(full[1:])
            r, info = sonnet_reward(text, natural_stop=nat)
            rewards.append(r)
            pairs_list.append(info["pairs"])
            lines_list.append(info["lines"])

        r_t = torch.tensor(rewards, dtype=torch.float32, device=device)
        mean_r = r_t.mean().item()
        mean_p = sum(pairs_list) / len(pairs_list)
        mean_l = sum(lines_list) / len(lines_list)

        # 3. GRPO update with KL trust region
        step_kl = 0.0
        if r_t.std().item() > 1e-4:
            adv = (r_t - r_t.mean()) / (r_t.std() + 1e-6)
            model.train()
            opt.zero_grad(set_to_none=True)
            rl_loss = torch.tensor(0.0, device=device)
            valid = 0
            kls = []
            for full, a_val in zip(full_seqs, adv.tolist()):
                if len(full) <= len(prompt_ids) + 4:
                    continue
                lp = completion_logprobs_v3(model, full, len(prompt_ids), device, args.eval_loops)
                with torch.no_grad():
                    ref_lp = completion_logprobs_v3(ref_model, full, len(prompt_ids), device, args.eval_loops)
                kl = (lp - ref_lp).mean()
                kls.append(kl.abs().item())
                rl_loss = rl_loss + (-a_val * lp.mean() + args.kl_beta * kl.abs())
                valid += 1
            if valid > 0:
                (rl_loss / valid).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()
                step_kl = sum(kls) / len(kls)

        alpha = 0.15 if step > 1 else 1.0
        ema_rew = (1 - alpha) * ema_rew + alpha * mean_r
        ema_pairs = (1 - alpha) * ema_pairs + alpha * mean_p
        ema_lines = (1 - alpha) * ema_lines + alpha * mean_l
        ema_kl = (1 - alpha) * ema_kl + alpha * step_kl

        if step % args.log_every == 0 or step == 1:
            dt = time.time() - t0
            print(
                f"step {step:4d}/{args.steps} | rew={mean_r:+.2f} (ema {ema_rew:+.2f}) | "
                f"rhymes={mean_p:.1f} (ema {ema_pairs:.2f}) | lines={mean_l:.1f} | kl={step_kl:.3f} | {dt:.0f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            k_val = evaluate_sequential(model, keats_va, 8, cfg.block_size, device, n_chunks=10, n_loops=args.eval_loops)
            print(f"\n══ Eval @ step {step} | keats_val={k_val:.4f} | ema_rew={ema_rew:+.2f} | ema_rhymes={ema_pairs:.2f} ══")
            poem = sample_poem(model, tok, keats_tag, "When I have fears that I may cease to be\n", device, max_new=128, temp=0.75, n_loops=args.eval_loops)
            sc, info = sonnet_reward(poem)
            print(poem)
            print(f"[score={sc:+.2f} | rhymes={info['pairs']:.0f} | lines={info['lines']:.0f} | meter={info['meter']:+.2f} | form={info['form']:+.2f}]")
            print("══════════════════════════════════════════════════\n", flush=True)

            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([step, f"{k_val:.4f}", f"{k_val:.4f}", f"{args.lr:.6f}", f"{min(1.0, ema_pairs/5.0):.3f}", f"{ema_rew:.3f}", f"{ema_kl:.4f}", f"{ema_pairs:.2f}", f"{ema_lines:.1f}"])

            ckpt = {"model": model.state_dict(), "config": dataclasses.asdict(cfg), "step": step, "keats_val": k_val, "ema_rew": ema_rew, "ema_rhymes": ema_pairs}
            torch.save(ckpt, out_dir / "latest.pt")
            if ema_rew > best_reward and k_val < 3.85:
                best_reward = ema_rew
                torch.save(ckpt, out_dir / "best.pt")
                print(f"  ★ New best sonnet RL checkpoint (rew={best_reward:+.2f}, val={k_val:.4f}) -> {out_dir / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
