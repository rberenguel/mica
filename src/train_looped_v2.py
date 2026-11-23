#!/usr/bin/env python3
"""
Train Mica Looped v2 (1 + *6 + 1, ~3.35M inference params) with:
  - Factorized tied embeddings (5000 x 96 -> 96 x 256)
  - Per-loop Rank-16 LoRA + SVD-Aware Origami Hard Fold
  - Value Residuals (Prelude V0 skip) + U-Net symmetric loop skips
  - Multi-Token Prediction (MTP, n=4: t+1..t+4)
  - WSD (Warmup-Stable-Decay) LR schedule

Usage:
  # Phase 1: Gutenberg pretraining (40k steps: 4k unfolded + 1k soft_fold + 28k stable + 7k decay)
  uv run python src/train_looped_v2.py

  # Phase 2: Noir fine-tuning
  uv run python src/train_looped_v2.py --mode finetune \
    --init-from models/experiments/looped_v2/best.pt \
    --data data/train.bin --val data/val.bin \
    --out-dir models/experiments/looped_v2_noir \
    --log-csv logs/looped/v2_noir.csv \
    --stable-steps 5500 --decay-steps 2500 --lr 1.5e-4 --min-lr 1e-6 --dropout 0.15 --mtp-n 2
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from model_looped_v2 import (
    LoopedV2Config,
    LoopedV2Transformer,
    hard_fold_core_v2,
    soft_tie_loss_v2,
)


def parse_args():
    p = argparse.ArgumentParser(description="Train Mica Looped v2 Transformer")
    p.add_argument("--mode", choices=["pretrain", "finetune"], default="pretrain")
    p.add_argument("--data", default=None)
    p.add_argument("--val", default=None)
    p.add_argument("--tokenizer", default="mica_tokenizer.json")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--log-csv", default=None)

    # Architecture
    p.add_argument("--n-embd", type=int, default=256)
    p.add_argument("--emb-rank", type=int, default=0, help="0 = full tied embeddings (no softmax bottleneck)")
    p.add_argument("--ffn-hidden", type=int, default=704)
    p.add_argument("--n-loops", type=int, default=6)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--mtp-n", type=int, default=2, help="Predict t+1..t+n (2 = light lookahead, 1 = off)")
    p.add_argument("--dropout", type=float, default=None)

    # Origami Kickstart + WSD schedule (fold later at 10k once unfolded blocks are mature)
    p.add_argument("--no-kickstart", action="store_true")
    p.add_argument("--unfolded-steps", type=int, default=8000)
    p.add_argument("--soft-fold-steps", type=int, default=2000)
    p.add_argument("--stable-steps", type=int, default=20000, help="WSD stable-LR steps after fold")
    p.add_argument("--decay-steps", type=int, default=10000, help="WSD cosine cooldown steps at end")
    p.add_argument("--tie-weight", type=float, default=500.0)

    # Optimization
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--min-lr", type=float, default=None)
    p.add_argument("--warmup", type=int, default=None)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)

    # Checkpointing / eval
    p.add_argument("--init-from", default=None)
    p.add_argument("--resume", default=None)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-iters", type=int, default=40)
    p.add_argument("--ckpt-every", type=int, default=2000)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--sample-prompt", default="The rain came down hard on")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def get_batch(data: np.memmap, batch_size: int, block_size: int, device: str):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + block_size].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, batch_size, block_size, device, eval_iters):
    """Evaluates pure t+1 cross-entropy (apples-to-apples with Looped v1)."""
    model.eval()
    out = {}
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch(data, batch_size, block_size, device)
            _, _, ce_loss = model(xb, yb)
            losses[k] = ce_loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


@torch.no_grad()
def quick_sample(model, tokenizer, prompt: str, device: str, max_new: int = 40, temp: float = 0.72):
    model.eval()
    ids = tokenizer.encode(prompt).ids
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    eot_id = tokenizer.token_to_id("<|endoftext|>")
    eos_id = tokenizer.token_to_id("<|eos|>")
    gen = []
    for _ in range(max_new):
        logits, _, _ = model(idx[:, -model.config.block_size :])
        logits = logits[:, -1, :] / max(temp, 1e-5)
        v, _ = torch.topk(logits, 40)
        logits[logits < v[:, [-1]]] = -float("inf")
        nxt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
        tok = nxt.item()
        if len(gen) >= 8 and tok in (eot_id, eos_id):
            break
        gen.append(tok)
        idx = torch.cat([idx, nxt], dim=1)
    model.train()
    return tokenizer.decode(ids + gen).replace("\n", " ")


def build_optimizer(model: LoopedV2Transformer, lr: float, weight_decay: float):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and not name.endswith(("wte_low.weight", "loop_embed.weight")):
            decay.append(p)
        else:
            no_decay.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )


def wsd_lr(step: int, warmup: int, stable: int, decay: int, max_lr: float, min_lr: float) -> float:
    """Warmup -> Stable high LR -> Cosine Decay."""
    if step < warmup:
        return max_lr * (step + 1) / max(warmup, 1)
    if step < warmup + stable:
        return max_lr
    d_step = step - (warmup + stable)
    if d_step >= decay:
        return min_lr
    prog = d_step / max(decay, 1)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def save_weights(path: Path, model: LoopedV2Transformer, step: int, val_loss: float):
    torch.save(
        {
            "config": dataclasses.asdict(model.config),
            "folded": model.folded,
            "layout": model.layout,
            "step": step,
            "val_loss": val_loss,
            "model": model.state_dict(),
        },
        path,
    )


def save_ckpt(path: Path, model, optimizer, step: int, stage: str, best_val: float):
    torch.save(
        {
            "config": dataclasses.asdict(model.config),
            "folded": model.folded,
            "layout": model.layout,
            "step": step,
            "stage": stage,
            "best_val": best_val,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        path,
    )


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    if args.mode == "pretrain":
        data_path = args.data or "data/wiki_train.bin"
        val_path = args.val or "data/wiki_val.bin"
        out_dir = Path(args.out_dir or "models/experiments/looped_v2_1")
        log_csv = Path(args.log_csv or "logs/looped/v2_1_pretrain.csv")
        dropout = args.dropout if args.dropout is not None else 0.1
        max_lr = args.lr if args.lr is not None else 1.2e-3
        min_lr = args.min_lr if args.min_lr is not None else 1e-5
        warmup = args.warmup if args.warmup is not None else 500
    else:
        data_path = args.data or "data/train.bin"
        val_path = args.val or "data/val.bin"
        out_dir = Path(args.out_dir or "models/experiments/looped_v2_noir")
        log_csv = Path(args.log_csv or "logs/looped/v2_noir.csv")
        dropout = args.dropout if args.dropout is not None else 0.15
        max_lr = args.lr if args.lr is not None else 1.5e-4
        min_lr = args.min_lr if args.min_lr is not None else 1e-6
        warmup = args.warmup if args.warmup is not None else 200

    out_dir.mkdir(parents=True, exist_ok=True)
    log_csv.parent.mkdir(parents=True, exist_ok=True)

    train_data = np.memmap(data_path, dtype=np.uint16, mode="r")
    val_data = np.memmap(val_path, dtype=np.uint16, mode="r")
    tokenizer = Tokenizer.from_file(args.tokenizer)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    start_step = 0
    best_val = float("inf")

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        cfg = LoopedV2Config(**ckpt["config"])
        cfg.device = device
        cfg.dropout = dropout
        model = LoopedV2Transformer(cfg, folded=ckpt["folded"]).to(device)
        model.load_state_dict(ckpt["model"])
        optimizer = build_optimizer(model, max_lr, args.weight_decay)
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"]
        best_val = ckpt.get("best_val", float("inf"))
        print(f"Resumed from {args.resume} at step {start_step} (layout={model.layout}, best_val={best_val:.4f})")
    elif args.mode == "finetune":
        if not args.init_from:
            raise ValueError("--mode finetune requires --init-from <checkpoint>")
        model = LoopedV2Transformer.from_checkpoint(args.init_from, device=device)
        model.config.dropout = dropout
        for m in model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.p = dropout
            if hasattr(m, "attn_dropout"):
                m.attn_dropout = dropout
        optimizer = build_optimizer(model, max_lr, args.weight_decay)
        print(
            f"Loaded {args.init_from} for fine-tuning "
            f"(layout={model.layout}, inf_params={model.num_params(False)/1e6:.2f}M)"
        )
    else:
        cfg = LoopedV2Config(
            vocab_size=tokenizer.get_vocab_size(),
            block_size=args.block_size,
            n_embd=args.n_embd,
            emb_rank=args.emb_rank,
            ffn_hidden=args.ffn_hidden,
            n_loops=args.n_loops,
            lora_rank=args.lora_rank,
            mtp_n=args.mtp_n,
            dropout=dropout,
            device=device,
        )
        model = LoopedV2Transformer(cfg, folded=args.no_kickstart).to(device)
        optimizer = build_optimizer(model, max_lr, args.weight_decay)

    if args.mode == "finetune" or args.no_kickstart:
        unfolded_end = 0
        soft_fold_end = 0
    else:
        unfolded_end = args.unfolded_steps
        soft_fold_end = args.unfolded_steps + args.soft_fold_steps

    looped_total = args.stable_steps + args.decay_steps
    total_steps = soft_fold_end + looped_total

    print(
        f"LoopedV2 ({args.mode}) | Device={device} | Layout={model.layout} | "
        f"InfParams={model.num_params(False)/1e6:.2f}M (w/MTP={model.num_params(True)/1e6:.2f}M) | "
        f"MTP n={model.config.mtp_n} | Tokens/step={args.batch_size * model.config.block_size:,}"
    )
    print(
        f"Schedule (WSD): unfolded={unfolded_end}, soft_fold={soft_fold_end - unfolded_end}, "
        f"stable={args.stable_steps}, decay={args.decay_steps} (total={total_steps})"
    )

    write_header = not log_csv.exists() or start_step == 0
    csv_f = open(log_csv, "a" if not write_header else "w", newline="")
    writer = csv.writer(csv_f)
    if write_header:
        writer.writerow(["step", "stage", "layout", "lr", "train_ce", "tie_loss", "val_ce", "val_ppl", "tok_s"])

    t_log = time.perf_counter()
    steps_since_log = 0
    running_ce = 0.0
    running_tot = 0.0

    for step in range(start_step, total_steps):
        if step < unfolded_end:
            stage = "unfolded"
            lr = wsd_lr(step, min(warmup, max(1, unfolded_end // 4)), max(0, unfolded_end - warmup), args.soft_fold_steps, max_lr, max_lr * 0.35)
            tie_w = 0.0
        elif step < soft_fold_end:
            stage = "soft_fold"
            lr = wsd_lr(step, min(warmup, max(1, unfolded_end // 4)), max(0, unfolded_end - warmup), args.soft_fold_steps, max_lr, max_lr * 0.35)
            frac = (step - unfolded_end + 1) / max(args.soft_fold_steps, 1)
            tie_w = args.tie_weight * frac
        else:
            # SVD-Aware Origami Hard Fold right at the boundary!
            if not model.folded:
                pre = estimate_loss(
                    model, train_data, val_data, args.batch_size,
                    model.config.block_size, device, eval_iters=20,
                )
                print(
                    f"\n>>> SVD-LORA HARD FOLD at step {step}: {model.layout} -> 1 + *{model.config.n_loops} + 1 "
                    f"(pre-fold val={pre['val']:.4f})"
                )
                hard_fold_core_v2(model, optimizer=optimizer)
                post = estimate_loss(
                    model, train_data, val_data, args.batch_size,
                    model.config.block_size, device, eval_iters=20,
                )
                print(
                    f">>> Fold complete! InfParams={model.num_params(False)/1e6:.2f}M | "
                    f"post-fold val={post['val']:.4f} (delta={post['val'] - pre['val']:+.4f})\n"
                )
                optimizer = build_optimizer(model, max_lr * 0.85, args.weight_decay)
                t_log = time.perf_counter()

            loop_step = step - soft_fold_end
            loop_max_lr = max_lr if (args.mode == "finetune" or args.no_kickstart) else max_lr * 0.85
            stage = "wsd_stable" if loop_step < args.stable_steps else "wsd_decay"
            if args.mode == "finetune":
                stage = "finetune"
            lr = wsd_lr(
                loop_step,
                warmup=min(warmup, max(1, args.stable_steps // 4)),
                stable=max(0, args.stable_steps - min(warmup, max(1, args.stable_steps // 4))),
                decay=args.decay_steps,
                max_lr=loop_max_lr,
                min_lr=min_lr,
            )
            tie_w = 0.0

        for pg in optimizer.param_groups:
            pg["lr"] = lr

        xb, yb = get_batch(train_data, args.batch_size, model.config.block_size, device)
        optimizer.zero_grad(set_to_none=True)
        _, total_loss, ce_loss = model(xb, yb)

        loss = total_loss + tie_w * soft_tie_loss_v2(model) if tie_w > 0.0 else total_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        running_ce += ce_loss.item()
        running_tot += total_loss.item()
        steps_since_log += 1

        if (step + 1) % args.log_every == 0 or step == 0:
            if device == "mps":
                torch.mps.synchronize()
            dt = time.perf_counter() - t_log
            tok_s = (steps_since_log * args.batch_size * model.config.block_size) / max(dt, 1e-6)
            print(
                f"step {step+1:>6}/{total_steps} [{stage:<10}] "
                f"lr={lr:.2e}  ce={running_ce/steps_since_log:.4f}  mtp_tot={running_tot/steps_since_log:.4f}  {tok_s:,.0f} tok/s"
            )
            running_ce = 0.0
            running_tot = 0.0
            steps_since_log = 0
            t_log = time.perf_counter()

        if (step + 1) % args.eval_every == 0 or (step + 1) == total_steps:
            losses = estimate_loss(
                model, train_data, val_data, args.batch_size,
                model.config.block_size, device, args.eval_iters,
            )
            val_ppl = math.exp(min(losses["val"], 20.0))
            sample = quick_sample(model, tokenizer, args.sample_prompt, device)
            print(
                f"── EVAL step {step+1} ({model.layout}): "
                f"train={losses['train']:.4f}  val={losses['val']:.4f} (ppl {val_ppl:.2f})"
            )
            print(f"   sample: {sample}")

            writer.writerow([
                step + 1, stage, model.layout, f"{lr:.6g}",
                f"{losses['train']:.4f}", f"{tie_w:.1f}",
                f"{losses['val']:.4f}", f"{val_ppl:.2f}", "",
            ])
            csv_f.flush()

            if model.folded and losses["val"] < best_val:
                best_val = losses["val"]
                save_weights(out_dir / "best.pt", model, step + 1, best_val)
                print(f"   ★ New best val={best_val:.4f} -> {out_dir / 'best.pt'}")
            t_log = time.perf_counter()

        if (step + 1) % args.ckpt_every == 0:
            save_ckpt(out_dir / "ckpt.pt", model, optimizer, step + 1, stage, best_val)

    final_losses = estimate_loss(
        model, train_data, val_data, args.batch_size,
        model.config.block_size, device, args.eval_iters,
    )
    save_weights(out_dir / "final.pt", model, total_steps, final_losses["val"])
    save_ckpt(out_dir / "ckpt.pt", model, optimizer, total_steps, stage, best_val)
    csv_f.close()
    print(f"\nDone! Final val={final_losses['val']:.4f} | Best val={best_val:.4f}")


if __name__ == "__main__":
    main()
