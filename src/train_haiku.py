#!/usr/bin/env python3
"""
Train a 4.85M-parameter Looped v3 Modern English Haiku model.

Warm-starts from models/experiments/looped_v3_ext/best.pt and fine-tunes on
~19K clean literary English haikus (each bounded by <|noir|> ... <|endoftext|>)
mixed with 20% Gutenberg <|lit|> replay to prevent overfitting.

Usage:
  uv run python src/train_haiku.py \
    --init-from models/experiments/looped_v3_ext/best.pt \
    --out-dir models/experiments/haiku_v1 \
    --log-csv logs/haiku/v1.csv
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from model_looped_v3 import LoopedV3Transformer
from train_looped_v3 import (
    SequentialStreamLoader,
    build_optimizers,
    evaluate_sequential,
    set_dropout,
    wsd_lr,
)
from generate_haiku import generate_one_haiku


def parse_args():
    p = argparse.ArgumentParser(description="Train Modern English Haiku — Looped v3")
    p.add_argument("--haiku-train", default="data/haiku/haiku_train.bin")
    p.add_argument("--haiku-val", default="data/haiku/haiku_val.bin")
    p.add_argument("--lit-train", default="data/v3/lit_train.bin")
    p.add_argument("--tokenizer", default="data/v3/tokenizer_v3.json")
    p.add_argument("--init-from", default="models/experiments/looped_v3_ext/best.pt")
    p.add_argument("--out-dir", default="models/experiments/haiku_v1")
    p.add_argument("--log-csv", default="logs/haiku/v1.csv")

    p.add_argument("--lit-frac", type=float, default=0.30, help="Gutenberg replay fraction")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--warmup", type=int, default=60)
    p.add_argument("--stable-steps", type=int, default=340)
    p.add_argument("--decay-steps", type=int, default=300)
    p.add_argument("--muon-lr", type=float, default=2.0e-3)
    p.add_argument("--adam-lr", type=float, default=1.2e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--deep-sup", type=float, default=0.15)
    p.add_argument("--eval-loops", type=int, default=6)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Modern Haiku Looped v3 (haiku={1 - args.lit_frac:.0%}, lit_replay={args.lit_frac:.0%})")

    tok = Tokenizer.from_file(args.tokenizer)
    haiku_tr = np.memmap(args.haiku_train, dtype=np.uint16, mode="r")
    haiku_va = np.memmap(args.haiku_val,   dtype=np.uint16, mode="r")
    lit_tr = np.memmap(args.lit_train, dtype=np.uint16, mode="r") if args.lit_frac > 0 and Path(args.lit_train).exists() else None
    print(f"Data: haiku_tr={len(haiku_tr):,} | haiku_va={len(haiku_va):,}" + (f" | lit_replay={len(lit_tr):,}" if lit_tr is not None else ""))

    model = LoopedV3Transformer.from_checkpoint(args.init_from, device=device)
    set_dropout(model, args.dropout)
    cfg = model.config

    opt_muon, opt_adam = build_optimizers(model, args.muon_lr, args.adam_lr)
    haiku_loader = SequentialStreamLoader(haiku_tr, args.batch_size, cfg.block_size, seed=args.seed)
    lit_loader = SequentialStreamLoader(lit_tr, args.batch_size, cfg.block_size, seed=args.seed + 1) if lit_tr is not None else None

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log_csv)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["step", "ce_loss", "keats_val", "muon_lr", "tok_s"])

    total_steps = args.warmup + args.stable_steps + args.decay_steps
    best_val = float("inf")
    mems_h = None
    mems_l = None
    rng = random.Random(args.seed + 3)
    t0 = time.time()
    tokens_seen = 0

    for step in range(total_steps):
        m_lr = wsd_lr(step, args.warmup, args.stable_steps, args.decay_steps, args.muon_lr, args.muon_lr * args.min_lr_ratio)
        a_lr = wsd_lr(step, args.warmup, args.stable_steps, args.decay_steps, args.adam_lr, args.adam_lr * args.min_lr_ratio)
        for pg in opt_muon.param_groups:
            pg["lr"] = m_lr
        for pg in opt_adam.param_groups:
            pg["lr"] = a_lr

        use_lit = lit_loader is not None and rng.random() < args.lit_frac
        if use_lit:
            xb, yb = lit_loader.next_batch(device)
            mems_in = mems_l
        else:
            xb, yb = haiku_loader.next_batch(device)
            mems_in = mems_h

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

        if use_lit:
            mems_l = new_mems
        else:
            mems_h = new_mems
        tokens_seen += xb.numel()

        if step % args.log_every == 0:
            tok_s = tokens_seen / max(time.time() - t0, 1e-6)
            print(f"step {step:4d}/{total_steps} | ce={ce_loss.item():.4f} | lr={m_lr:.4f} | {tok_s:,.0f} tok/s", flush=True)

        if step > 0 and (step % args.eval_every == 0 or step == total_steps - 1):
            h_val = evaluate_sequential(model, haiku_va, args.batch_size, cfg.block_size, device, n_chunks=12, n_loops=args.eval_loops)
            tok_s = tokens_seen / max(time.time() - t0, 1e-6)
            print(f"\n── Eval @ step {step} | haiku_val={h_val:.4f} (ppl {math.exp(h_val):.2f}) ──")
            for prompt in ("", "autumn rain", "winter moon"):
                poem, sc, syls = generate_one_haiku(model, tok, prompt, device, temperature=0.80, candidates=6, n_loops=args.eval_loops)
                print(f"[{prompt or 'unprompted'} | {'-'.join(map(str, syls))}]")
                print(poem)
                print()
            print("──────────────────────────────────────────────────\n", flush=True)

            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([step, f"{ce_loss.item():.4f}", f"{h_val:.4f}", f"{m_lr:.5f}", f"{tok_s:.0f}"])

            ckpt = {"model": model.state_dict(), "config": dataclasses.asdict(cfg), "step": step, "haiku_val": h_val}
            torch.save(ckpt, out_dir / "latest.pt")
            if h_val < best_val:
                best_val = h_val
                torch.save(ckpt, out_dir / "best.pt")
                print(f"  ★ New best haiku val: {best_val:.4f} -> {out_dir / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
