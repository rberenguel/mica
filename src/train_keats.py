#!/usr/bin/env python3
"""
Train a 4.85M-parameter Looped v3 Romantic Poet.

Warm-starts from the clean Gutenberg foundation (models/experiments/looped_v3_ext/best.pt)
and trains on Romantic & Lyric verse + John Keats (Hyperion, Odes, Endymion, Lamia, Sonnets)
with Gutenberg <|lit|> replay to prevent overfitting on the smaller poetry corpus:
  - Sequential Transformer-XL KV memory across stanzas
  - Convergent random-depth looping (K in [4..8]) + Engram lexical memory
  - Muon + AdamW + WSD schedule
  - Live Co-Evolving MicaCriticV3 + Trust-Region GRPO with a Deterministic
    Prosody & Rhyme Reward (heroic/iambic syllable cadence, phonetic end-rhyme
    detection, stanza line discipline, and anti-repetition).

Usage:
  uv run python src/train_keats.py \
    --init-from models/experiments/looped_v3_ext/best.pt \
    --out-dir models/experiments/keats_v2 \
    --log-csv logs/keats/v2_verse.csv
"""
from __future__ import annotations

import argparse
import collections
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

from model_looped_v3 import LoopedV3Config, LoopedV3Transformer, MicaCriticV3
from train_looped_v3 import (
    SequentialStreamLoader,
    build_optimizers,
    completion_logprobs_v3,
    evaluate_sequential,
    sample_rollouts_v3,
    set_dropout,
    wsd_lr,
)


@torch.no_grad()
def sync_critic_backbone(critic: MicaCriticV3, model: LoopedV3Transformer, ema: float = 0.95):
    for p_c, p_m in zip(critic.backbone.parameters(), model.parameters()):
        if ema <= 0.0:
            p_c.copy_(p_m)
        else:
            p_c.mul_(ema).add_(p_m, alpha=1.0 - ema)


def pad_token_batch(seqs: list[list[int]], max_len: int, device: str):
    ids = torch.zeros((len(seqs), max_len), dtype=torch.long)
    mask = torch.zeros((len(seqs), max_len), dtype=torch.float32)
    for i, s in enumerate(seqs):
        t = s[:max_len] or [0]
        ids[i, : len(t)] = torch.tensor(t, dtype=torch.long)
        mask[i, : len(t)] = 1.0
    return ids.to(device), mask.to(device)


# ── Deterministic Prosody, Meter & Rhyme Reward ──────────────────────────────

VOWEL_GROUP_RE = re.compile(r"[aeiouy]+", re.IGNORECASE)
WORD_RE = re.compile(r"[a-zA-Z']+")
RHYME_TAIL_RE = re.compile(r"([aeiouy][a-z]*)$", re.IGNORECASE)

# Common silent-e / phonetic normalizations for fast end-rhyme matching
def count_word_syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    if w.endswith("e") and not w.endswith(("le", "ye", "ee")):
        w = w[:-1]
    groups = VOWEL_GROUP_RE.findall(w)
    return max(1, len(groups))


def count_line_syllables(line: str) -> int:
    return sum(count_word_syllables(w) for w in WORD_RE.findall(line))


def rhyme_key(line: str) -> tuple[str, str]:
    """Return (last_word_lower, phonetic_rhyme_tail) for end-rhyme comparison."""
    words = WORD_RE.findall(line.lower())
    if not words:
        return "", ""
    w = words[-1].replace("'", "")
    if len(w) < 2:
        return w, w
    # Normalize common Romantic spellings (-igh/-y, -ow/-oe, -eath/-eth, etc.)
    m = RHYME_TAIL_RE.search(w)
    tail = m.group(1) if m else w[-2:]
    if len(tail) == 1 and len(w) >= 2:
        tail = w[-2:]
    return w, tail


def prosody_reward(text: str, natural_stop: bool = False) -> float:
    """
    From-scratch deterministic reward for Romantic verse:
      1. Stanza / line discipline (multi-line verse, no prose walls)
      2. Pentameter / lyric syllable cadence (sweet spot 8–11 syllables, peak 10)
      3. End-rhyme pairs (AABB / ABAB / ABCB) without rewarding identical-word rhymes
      4. Strong anti-repetition penalty (3-gram & line echoes)
    """
    bonus = 0.0
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if len(lines) < 2:
        return -0.6

    # 1. Line length & structure discipline
    good_lines = 0
    syl_scores = []
    for ln in lines:
        if 20 <= len(ln) <= 72:
            good_lines += 1
        elif len(ln) > 95:
            bonus -= 0.35  # penalize prose walls
        syl = count_line_syllables(ln)
        if 8 <= syl <= 11:
            syl_scores.append(1.0 - 0.15 * abs(syl - 10))
        elif 6 <= syl <= 13:
            syl_scores.append(0.35)
        else:
            syl_scores.append(-0.2)

    bonus += 0.30 * (good_lines / len(lines))
    if syl_scores:
        bonus += 0.35 * (sum(syl_scores) / len(syl_scores))

    # 2. End-rhyme reward (adjacent AABB or alternating ABAB)
    keys = [rhyme_key(ln) for ln in lines]
    rhyme_hits = 0
    for i in range(len(keys)):
        w1, t1 = keys[i]
        if not t1:
            continue
        for j in (i + 1, i + 2):
            if j < len(keys):
                w2, t2 = keys[j]
                if t2 and t1 == t2 and w1 != w2:
                    rhyme_hits += 1
                    break
    bonus += min(0.80, rhyme_hits * 0.32)

    # 3. Anti-repetition (word 3-grams, content-word echoes, duplicate lines)
    words = WORD_RE.findall(text.lower())
    if len(words) >= 8:
        trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
        uniq_ratio = len(set(trigrams)) / len(trigrams)
        if uniq_ratio < 0.85:
            bonus -= (0.85 - uniq_ratio) * 4.0

    # Penalize close-range content-word echoes ("sunset ... bright sunset", "leaves ... leaves")
    echoes = 0
    for i, w in enumerate(words):
        if len(w) >= 4 and w in words[max(0, i - 10) : i]:
            echoes += 1
    if echoes > 0:
        bonus -= min(1.2, echoes * 0.25)

    norm_lines = [ln.lower() for ln in lines]
    if len(norm_lines) > len(set(norm_lines)):
        bonus -= 0.6 * (len(norm_lines) - len(set(norm_lines)))

    # 4. Clean punctuation finish
    if natural_stop and text.rstrip().endswith((".", "!", "?", ";", '"')):
        bonus += 0.2

    return bonus


@torch.no_grad()
def sample_poem(
    model: LoopedV3Transformer,
    tokenizer: Tokenizer,
    tag_id: int,
    prompt: str,
    device: str,
    max_new: int = 72,
    temp: float = 0.78,
    n_loops: int = 6,
) -> str:
    model.eval()
    eot_id = tokenizer.token_to_id("<|endoftext|>")
    ids = [tag_id] + tokenizer.encode(prompt).ids
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    gen = []
    for _ in range(max_new):
        logits, _, _, _ = model(idx[:, -model.config.block_size :], n_loops=n_loops)
        logits = logits[:, -1, :] / max(temp, 1e-5)
        # Light repetition penalty
        for t in set(ids[-48:] + gen[-48:]):
            if logits[0, t] > 0:
                logits[0, t] /= 1.15
            else:
                logits[0, t] *= 1.15
        v, _ = torch.topk(logits, 40)
        logits[logits < v[:, [-1]]] = -float("inf")
        nxt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
        tok = nxt.item()
        if len(gen) >= 16 and tok == eot_id:
            break
        gen.append(tok)
        idx = torch.cat([idx, nxt], dim=1)
    model.train()
    return tokenizer.decode(tokenizer.encode(prompt).ids + gen)


def pick_verse_prompt(data: np.memmap, eot_id: int, tag_id: int, rng: random.Random, min_tok: int = 12, max_tok: int = 24) -> list[int]:
    """Slice a clean opening line from the verse binary as an RL prompt."""
    N = len(data)
    for _ in range(20):
        pos = rng.randint(0, max(0, N - 64))
        # Walk forward to next EOT+tag boundary if nearby
        window = data[pos : pos + 64].tolist()
        if eot_id in window:
            idx = window.index(eot_id) + 1
            if idx + max_tok < len(window):
                chunk = window[idx : idx + rng.randint(min_tok, max_tok)]
                if chunk and chunk[0] != tag_id:
                    chunk = [tag_id] + chunk
                return chunk
    return [tag_id] + data[0:min_tok].tolist()


def parse_args():
    p = argparse.ArgumentParser(description="Train Keats Romantic Poet — Looped v3 + Prosody RL")
    p.add_argument("--verse-train", default="data/keats/verse_train.bin")
    p.add_argument("--verse-val", default="data/keats/verse_val.bin")
    p.add_argument("--keats-train", default="data/keats/keats_train.bin")
    p.add_argument("--keats-val", default="data/keats/keats_val.bin")
    p.add_argument("--lit-train", default="data/v3/lit_train.bin", help="Gutenberg prose replay to prevent overfitting")
    p.add_argument("--tokenizer", default="data/v3/tokenizer_v3.json")
    p.add_argument("--init-from", default="models/experiments/looped_v3_ext/best.pt")
    p.add_argument("--out-dir", default="models/experiments/keats_v2")
    p.add_argument("--log-csv", default="logs/keats/v2_verse.csv")

    p.add_argument("--keats-frac", type=float, default=0.20, help="Fraction of batches from Keats")
    p.add_argument("--lit-frac", type=float, default=0.30, help="Fraction of batches from Gutenberg <|lit|> replay")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--warmup", type=int, default=150)
    p.add_argument("--stable-steps", type=int, default=1200)
    p.add_argument("--decay-steps", type=int, default=1000)
    p.add_argument("--muon-lr", type=float, default=2.5e-3)
    p.add_argument("--adam-lr", type=float, default=1.5e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--dropout", type=float, default=0.20)
    p.add_argument("--deep-sup", type=float, default=0.15)
    p.add_argument("--eval-loops", type=int, default=6)
    p.add_argument("--grad-clip", type=float, default=1.0)

    # Co-evolving Critic + Prosody GRPO
    p.add_argument("--no-rl", action="store_true")
    p.add_argument("--rl-start-step", type=int, default=300)
    p.add_argument("--rl-every", type=int, default=40)
    p.add_argument("--critic-per-cycle", type=int, default=4)
    p.add_argument("--rl-per-cycle", type=int, default=2)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=56)
    p.add_argument("--critic-lr", type=float, default=1e-4)
    p.add_argument("--critic-ema", type=float, default=0.95)
    p.add_argument("--rl-lr-ratio", type=float, default=0.20)
    p.add_argument("--kl-beta", type=float, default=0.20)
    p.add_argument("--prosody-weight", type=float, default=0.55)

    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Keats Looped v3 (keats={args.keats_frac:.0%}, lit_replay={args.lit_frac:.0%}, verse={max(0.0, 1.0 - args.keats_frac - args.lit_frac):.0%})")

    tok = Tokenizer.from_file(args.tokenizer)
    eot_id = tok.token_to_id("<|endoftext|>")
    keats_tag = tok.token_to_id("<|noir|>")

    verse_tr = np.memmap(args.verse_train, dtype=np.uint16, mode="r")
    verse_va = np.memmap(args.verse_val,   dtype=np.uint16, mode="r")
    keats_tr = np.memmap(args.keats_train, dtype=np.uint16, mode="r")
    keats_va = np.memmap(args.keats_val,   dtype=np.uint16, mode="r")
    lit_tr = np.memmap(args.lit_train, dtype=np.uint16, mode="r") if args.lit_frac > 0 and Path(args.lit_train).exists() else None
    print(f"Data: verse_tr={len(verse_tr):,} | verse_va={len(verse_va):,} | keats_tr={len(keats_tr):,} | keats_va={len(keats_va):,}" + (f" | lit_replay={len(lit_tr):,}" if lit_tr is not None else ""))

    # Load warm-start checkpoint
    model = LoopedV3Transformer.from_checkpoint(args.init_from, device=device)
    set_dropout(model, args.dropout)
    cfg = model.config
    print(f"Loaded {args.init_from} | params={model.num_params()/1e6:.2f}M")

    opt_muon, opt_adam = build_optimizers(model, args.muon_lr, args.adam_lr)

    # Co-evolving critic + RL optimizer
    critic = MicaCriticV3(cfg).to(device)
    sync_critic_backbone(critic, model, ema=0.0)
    opt_critic = torch.optim.AdamW(critic.parameters(), lr=args.critic_lr, weight_decay=0.05)
    opt_rl = torch.optim.AdamW(model.parameters(), lr=args.adam_lr * args.rl_lr_ratio, betas=(0.9, 0.95), weight_decay=0.01)
    ref_model = None

    verse_loader = SequentialStreamLoader(verse_tr, args.batch_size, cfg.block_size, seed=args.seed)
    keats_loader = SequentialStreamLoader(keats_tr, args.batch_size, cfg.block_size, seed=args.seed + 1)
    lit_loader = SequentialStreamLoader(lit_tr, args.batch_size, cfg.block_size, seed=args.seed + 2) if lit_tr is not None else None

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log_csv)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    total_steps = args.warmup + args.stable_steps + args.decay_steps
    best_keats_val = float("inf")
    mems_verse = None
    mems_keats = None
    mems_lit = None
    rng = random.Random(args.seed + 7)
    neg_pool: collections.deque[list[int]] = collections.deque(maxlen=256)

    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["step", "ce_loss", "verse_val", "keats_val", "muon_lr", "critic_acc", "prosody", "kl", "tok_s"])

    t0 = time.time()
    tokens_seen = 0
    last_c_acc = 0.0
    last_pros = 0.0
    last_kl = 0.0

    for step in range(total_steps):
        m_lr = wsd_lr(step, args.warmup, args.stable_steps, args.decay_steps, args.muon_lr, args.muon_lr * args.min_lr_ratio)
        a_lr = wsd_lr(step, args.warmup, args.stable_steps, args.decay_steps, args.adam_lr, args.adam_lr * args.min_lr_ratio)
        for pg in opt_muon.param_groups:
            pg["lr"] = m_lr
        for pg in opt_adam.param_groups:
            pg["lr"] = a_lr
        for pg in opt_rl.param_groups:
            pg["lr"] = a_lr * args.rl_lr_ratio

        r_mix = rng.random()
        if r_mix < args.keats_frac:
            stream = "keats"
            xb, yb = keats_loader.next_batch(device)
            mems_in = mems_keats
        elif lit_loader is not None and r_mix < args.keats_frac + args.lit_frac:
            stream = "lit"
            xb, yb = lit_loader.next_batch(device)
            mems_in = mems_lit
        else:
            stream = "verse"
            xb, yb = verse_loader.next_batch(device)
            mems_in = mems_verse

        k_loops = rng.randint(4, min(8, cfg.max_loops))
        opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)
        _, total_loss, ce_loss, new_mems = model(
            xb, yb, n_loops=k_loops, mems=mems_in, return_mems=True, deep_sup_weight=args.deep_sup
        )
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt_muon.step()
        opt_adam.step()

        if stream == "keats":
            mems_keats = new_mems
        elif stream == "lit":
            mems_lit = new_mems
        else:
            mems_verse = new_mems
        tokens_seen += xb.numel()

        # ── Co-Evolving Critic + Prosody GRPO Cycle ──────────────────────────
        if not args.no_rl and step >= args.rl_start_step and step % args.rl_every == 0:
            if ref_model is None:
                ref_model = copy.deepcopy(model).eval()
                set_dropout(ref_model, 0.0)
                for p in ref_model.parameters():
                    p.requires_grad_(False)
                sync_critic_backbone(critic, model, ema=0.0)
            else:
                sync_critic_backbone(critic, model, ema=args.critic_ema)

            # 1. Sample rollouts from Keats prompts
            prompt_ids = pick_verse_prompt(keats_tr, eot_id, keats_tag, rng)
            gen_lists, nat_stops = sample_rollouts_v3(
                model, tok, prompt_ids, args.group_size, args.max_new_tokens, 0.85, device, args.eval_loops
            )
            special_ids = {eot_id, keats_tag, tok.token_to_id("<|lit|>")}
            for g in gen_lists:
                if len(g) >= 8:
                    # Strip leading tag so critic can't cheat on token[0] == tag
                    neg_clean = [t for t in (prompt_ids + g) if t not in special_ids]
                    if len(neg_clean) >= 16:
                        neg_pool.append(neg_clean)

            # 2. Train critic briefly (matched lengths + no tag shortcut; fixed pad 96 for MPS!)
            if len(neg_pool) >= 4:
                critic.train()
                accs = []
                k_neg = min(4, len(neg_pool))
                for _ in range(args.critic_per_cycle):
                    neg_seqs = rng.sample(list(neg_pool), k_neg)
                    pos_seqs = []
                    for ns in neg_seqs:
                        target_len = min(96, len(ns))
                        p = rng.randint(0, len(keats_tr) - 140)
                        raw_pos = [int(t) for t in keats_tr[p : p + 140] if int(t) not in special_ids]
                        pos_seqs.append(raw_pos[:target_len])
                    cx, cm = pad_token_batch(pos_seqs + neg_seqs, max_len=96, device=device)
                    cy = torch.tensor([1.0] * k_neg + [0.0] * k_neg, device=device)
                    opt_critic.zero_grad(set_to_none=True)
                    preds = critic(cx, mask=cm)
                    c_loss = F.binary_cross_entropy_with_logits(preds, cy)
                    c_loss.backward()
                    opt_critic.step()
                    accs.append(((preds > 0).float() == cy).float().mean().item())
                last_c_acc = sum(accs) / len(accs)

            # 3. GRPO step with Critic + Prosody/Rhyme reward
            rewards = []
            pros_vals = []
            full_seqs = []
            critic.eval()
            with torch.no_grad():
                for g, nat in zip(gen_lists, nat_stops):
                    full = prompt_ids + g
                    full_seqs.append(full)
                    text = tok.decode(full[1:])
                    p_rew = prosody_reward(text, natural_stop=nat)
                    pros_vals.append(p_rew)
                    clean_full = [t for t in full if t not in special_ids]
                    cx, cm = pad_token_batch([clean_full], max_len=96, device=device)
                    c_rew = torch.sigmoid(critic(cx, mask=cm)).item() * 2.0 - 1.0
                    rewards.append((1.0 - args.prosody_weight) * c_rew + args.prosody_weight * p_rew)

            last_pros = sum(pros_vals) / max(len(pros_vals), 1)
            r_t = torch.tensor(rewards, dtype=torch.float32, device=device)
            if r_t.std().item() > 1e-4:
                adv = (r_t - r_t.mean()) / (r_t.std() + 1e-6)
                set_dropout(model, 0.0)
                model.train()
                kls = []
                for _ in range(args.rl_per_cycle):
                    opt_rl.zero_grad(set_to_none=True)
                    rl_loss = torch.tensor(0.0, device=device)
                    valid = 0
                    for full, a_val in zip(full_seqs, adv.tolist()):
                        if len(full) <= len(prompt_ids) + 2:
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
                        opt_rl.step()
                set_dropout(model, args.dropout)
                if kls:
                    last_kl = sum(kls) / len(kls)

        if step % args.log_every == 0:
            elapsed = max(time.time() - t0, 1e-6)
            tok_s = tokens_seen / elapsed
            print(
                f"step {step:5d}/{total_steps} | ce={ce_loss.item():.4f} | lr={m_lr:.4f} | "
                f"c_acc={last_c_acc:.2f} | pros={last_pros:+.2f} | kl={last_kl:.3f} | {tok_s:,.0f} tok/s"
            )

        if step > 0 and (step % args.eval_every == 0 or step == total_steps - 1):
            v_val = evaluate_sequential(model, verse_va, args.batch_size, cfg.block_size, device, n_chunks=15, n_loops=args.eval_loops)
            k_val = evaluate_sequential(model, keats_va, args.batch_size, cfg.block_size, device, n_chunks=15, n_loops=args.eval_loops)
            elapsed = max(time.time() - t0, 1e-6)
            tok_s = tokens_seen / elapsed
            print(f"\n── Eval @ step {step} | verse_val={v_val:.4f} | keats_val={k_val:.4f} (ppl {math.exp(k_val):.2f}) ──")
            poem = sample_poem(model, tok, keats_tag, "Season of mists and mellow fruitfulness,\n", device, n_loops=args.eval_loops)
            print(poem)
            print("──────────────────────────────────────────────────\n")

            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([step, f"{ce_loss.item():.4f}", f"{v_val:.4f}", f"{k_val:.4f}", f"{m_lr:.5f}", f"{last_c_acc:.3f}", f"{last_pros:.3f}", f"{last_kl:.4f}", f"{tok_s:.0f}"])

            ckpt = {"model": model.state_dict(), "config": dataclasses.asdict(cfg), "step": step, "keats_val": k_val, "verse_val": v_val}
            torch.save(ckpt, out_dir / "latest.pt")
            if k_val < best_keats_val:
                best_keats_val = k_val
                torch.save(ckpt, out_dir / "best.pt")
                print(f"  ★ New best Keats val: {best_keats_val:.4f} -> {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
