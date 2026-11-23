#!/usr/bin/env python3
"""
Train Mica Looped v3 with:
  - Sequential Book Memory (Transformer-XL KV cache across consecutive 256-tok chunks)
  - Convergent Looping (random K in [min_loops, max_train_loops] + deep supervision)
  - Engram N-Gram Memory (8192 x 64 x 2 deterministic hash tables)
  - Joint <|lit|> + <|noir|> multi-domain streaming (zero catastrophic forgetting!)
  - Muon optimizer (Newton-Schulz orthogonalized momentum on 2D matrices) + AdamW + WSD
  - Live Co-Evolving MicaCriticV3 (EMA backbone sync) + Trust-Region GRPO (starts at --rl-start-step)

Usage:
  # Phase 1: Joint pretraining + live co-evolving RL (85% clean Gutenberg + 15% Noir, 35k steps)
  uv run python src/train_looped_v3.py

  # Phase 2: Joint Noir specialization + live co-evolving RL (75% Noir + 25% Gutenberg replay, 8k steps)
  uv run python src/train_looped_v3.py --mode noir \
    --init-from models/experiments/looped_v3/best.pt \
    --out-dir models/experiments/looped_v3_noir \
    --log-csv logs/looped/v3_noir.csv \
    --noir-frac 0.75 --stable-steps 4000 --decay-steps 4000 \
    --rl-start-step 0 --muon-lr 3e-3 --adam-lr 2e-4 --dropout 0.15
"""
from __future__ import annotations

import argparse
import collections
import copy
import csv
import dataclasses
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from model_looped_v3 import LoopedV3Config, LoopedV3Transformer, MicaCriticV3


# ── Muon Optimizer (Newton-Schulz-5 Orthogonalized Momentum) ──────────────────

def newton_schulz_5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95, weight_decay: float = 0.01):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            mu = group["momentum"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(g)
                buf = state["buf"]
                buf.mul_(mu).add_(g)
                g_nesterov = g.add(buf, alpha=mu)
                orth = newton_schulz_5(g_nesterov)
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth, alpha=-lr * scale)


# ── Sequential Multi-Stream Book Loader ───────────────────────────────────────

class SequentialStreamLoader:
    def __init__(self, data: np.memmap, batch_size: int, block_size: int, seed: int = 42):
        self.data = data
        self.B = batch_size
        self.T = block_size
        self.N = len(data)
        self.rng = np.random.default_rng(seed)
        stride = max(1, (self.N - self.T - 2) // max(self.B, 1))
        self.pos = np.array([
            (i * stride + int(self.rng.integers(0, max(1, stride)))) % (self.N - self.T - 2)
            for i in range(self.B)
        ], dtype=np.int64)

    def next_batch(self, device: str):
        xs, ys = [], []
        for i in range(self.B):
            p = int(self.pos[i])
            if p + self.T + 1 >= self.N:
                p = int(self.rng.integers(0, max(1, self.N - self.T - 2)))
            xs.append(torch.from_numpy(self.data[p : p + self.T].astype(np.int64)))
            ys.append(torch.from_numpy(self.data[p + 1 : p + 1 + self.T].astype(np.int64)))
            self.pos[i] = p + self.T
        return torch.stack(xs).to(device), torch.stack(ys).to(device)


# ── RL & Critic Helpers ───────────────────────────────────────────────────────

def set_dropout(model: torch.nn.Module, p: float):
    if hasattr(model, "config"):
        model.config.dropout = p
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = p
        if hasattr(m, "attn_dropout"):
            m.attn_dropout = p


def sample_real_passage(
    data: np.memmap,
    tokenizer: Tokenizer,
    special_ids: set[int],
    py_rng: random.Random,
    min_words: int = 12,
    max_words: int = 50,
) -> str:
    max_start = len(data) - 160
    for _ in range(10):
        start = py_rng.randint(0, max_start)
        chunk = data[start : start + 120].tolist()
        toks = [t for t in chunk if t not in special_ids]
        txt = " ".join(tokenizer.decode(toks).split())
        # Trim to clean sentence start if possible
        m_dot = txt.find(". ")
        if 0 < m_dot < len(txt) // 2:
            txt = txt[m_dot + 2 :]
        words = txt.split()
        if len(words) > max_words:
            txt = " ".join(words[:max_words])
            words = txt.split()
        if len(words) >= min_words:
            return txt
    toks = [int(t) for t in data[start : start + 56] if int(t) not in special_ids]
    return " ".join(tokenizer.decode(toks).split())


def corrupt_passage(text: str, py_rng: random.Random) -> str:
    words = text.split()
    if len(words) < 6:
        return text
    mode = py_rng.choice(["repeat", "shuffle", "truncate", "drop"])
    if mode == "repeat":
        span_len = py_rng.randint(2, min(5, len(words) // 2))
        pos = py_rng.randint(2, len(words) - span_len)
        span = words[pos : pos + span_len]
        reps = py_rng.randint(2, 3)
        return " ".join((words[:pos] + span * reps + words[pos + span_len :])[: len(words) + 8])
    elif mode == "shuffle":
        win = py_rng.randint(5, min(10, len(words)))
        pos = py_rng.randint(0, len(words) - win)
        chunk = words[pos : pos + win]
        py_rng.shuffle(chunk)
        return " ".join(words[:pos] + chunk + words[pos + win :])
    elif mode == "truncate":
        cut = py_rng.randint(3, max(4, len(words) // 2))
        return " ".join(words[:cut]).rstrip(".!?\"'")
    else:
        kept = [w for w in words if py_rng.random() > 0.35]
        return " ".join(kept) if len(kept) >= 3 else " ".join(words[:3])


def encode_critic_batch(pairs: list[tuple[str, str]], tokenizer: Tokenizer, max_len: int, device: str):
    c_list = [tokenizer.encode(c).ids[:max_len] or [0] for c, _ in pairs]
    r_list = [tokenizer.encode(r).ids[:max_len] or [0] for _, r in pairs]

    def pad(seqs):
        # Fixed-length padding prevents MPSGraph from caching a separate compiled
        # Metal graph for every sequence length (keeps Wired Memory low on M1).
        L = max_len
        ids = torch.zeros((len(seqs), L), dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.float32)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, : len(s)] = 1.0
        return ids.to(device), mask.to(device)

    c_ids, c_mask = pad(c_list)
    r_ids, r_mask = pad(r_list)
    return c_ids, c_mask, r_ids, r_mask


def guardrail_reward(text: str, n_new_tokens: int, natural_stop: bool) -> float:
    bonus = 0.0
    words = [w.lower().strip(".,!?;:\"'") for w in text.split() if w.strip()]
    if n_new_tokens < 6:
        bonus -= 1.0
    if len(words) >= 6:
        bigrams = list(zip(words, words[1:]))
        uniq_ratio = len(set(bigrams)) / max(len(bigrams), 1)
        if uniq_ratio < 0.85:
            bonus -= (0.85 - uniq_ratio) * 4.0
    # 14-word content-word echo penalty ("a bell rang for the bell")
    content_repeats = 0
    for i, w in enumerate(words):
        if len(w) >= 4 and w in words[max(0, i - 14) : i]:
            content_repeats += 1
    if content_repeats > 0:
        bonus -= min(2.0, content_repeats * 0.35)
    if natural_stop and text.rstrip().endswith((".", "!", "?", '"')):
        bonus += 0.25
    return bonus


@torch.no_grad()
def sample_rollouts_v3(
    model: LoopedV3Transformer,
    tokenizer: Tokenizer,
    prompt_ids: list[int],
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    device: str,
    n_loops: int,
    top_k: int = 40,
):
    model.eval()
    eot_id = tokenizer.token_to_id("<|endoftext|>")
    idx = torch.tensor([prompt_ids] * group_size, dtype=torch.long, device=device)
    finished = [False] * group_size
    gen_lists: list[list[int]] = [[] for _ in range(group_size)]
    natural_stops = [False] * group_size

    for _ in range(max_new_tokens):
        logits, _, _, _ = model(idx[:, -model.config.block_size :], n_loops=n_loops)
        logits = logits[:, -1, :] / max(temperature, 1e-5)
        if top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("inf")
        nxt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)

        all_done = True
        for g in range(group_size):
            if finished[g]:
                continue
            tok = nxt[g, 0].item()
            if tok == eot_id:
                finished[g] = True
                natural_stops[g] = True
            else:
                gen_lists[g].append(tok)
                all_done = False
        idx = torch.cat([idx, nxt], dim=1)
        if all_done:
            break

    return gen_lists, natural_stops


def completion_logprobs_v3(
    model: LoopedV3Transformer,
    full_ids: list[int],
    prompt_len: int,
    device: str,
    n_loops: int,
) -> torch.Tensor:
    seq = full_ids[-model.config.block_size :]
    shift = len(full_ids) - len(seq)
    eff_prompt_len = max(1, prompt_len - shift)

    inp = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
    tgt = torch.tensor([seq[1:]], dtype=torch.long, device=device)

    logits, _, _, _ = model(inp, targets=tgt, n_loops=n_loops, deep_sup_weight=0.0)
    log_probs = F.log_softmax(logits, dim=-1)
    tok_lp = log_probs.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).squeeze(0)
    return tok_lp[eff_prompt_len - 1 :]


# ── Eval & Sampling ───────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_sequential(
    model: LoopedV3Transformer,
    data: np.memmap,
    batch_size: int,
    block_size: int,
    device: str,
    n_chunks: int = 20,
    n_loops: int | None = None,
) -> float:
    model.eval()
    loader = SequentialStreamLoader(data, batch_size, block_size, seed=123)
    mems = None
    losses = []
    for _ in range(n_chunks):
        xb, yb = loader.next_batch(device)
        _, _, ce, mems = model(xb, yb, n_loops=n_loops, mems=mems, return_mems=True, deep_sup_weight=0.0)
        losses.append(ce.item())
    model.train()
    return sum(losses) / max(len(losses), 1)


@torch.no_grad()
def quick_sample(
    model: LoopedV3Transformer,
    tokenizer: Tokenizer,
    tag: str,
    prompt: str,
    device: str,
    max_new: int = 50,
    temp: float = 0.72,
    n_loops: int | None = None,
) -> str:
    model.eval()
    tag_id = tokenizer.token_to_id(tag)
    eot_id = tokenizer.token_to_id("<|endoftext|>")
    ids = ([tag_id] if tag_id is not None else []) + tokenizer.encode(prompt).ids
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    gen = []
    for _ in range(max_new):
        logits, _, _, _ = model(idx[:, -model.config.block_size :], n_loops=n_loops)
        logits = logits[:, -1, :] / max(temp, 1e-5)
        v, _ = torch.topk(logits, 40)
        logits[logits < v[:, [-1]]] = -float("inf")
        nxt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
        tok = nxt.item()
        if len(gen) >= 10 and tok == eot_id:
            break
        gen.append(tok)
        idx = torch.cat([idx, nxt], dim=1)
    model.train()
    return tokenizer.decode(tokenizer.encode(prompt).ids + gen).replace("\n", " ")


def wsd_lr(step: int, warmup: int, stable: int, decay: int, max_lr: float, min_lr: float) -> float:
    if step < warmup:
        return max_lr * (step + 1) / max(warmup, 1)
    if step < warmup + stable:
        return max_lr
    d = step - (warmup + stable)
    if d >= decay:
        return min_lr
    prog = d / max(decay, 1)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def build_optimizers(model: LoopedV3Transformer, muon_lr: float, adam_lr: float):
    muon_params, adam_decay, adam_nodecay = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_emb = name.startswith(("wte.", "lm_head.", "engram.emb", "loop_embed."))
        if p.ndim == 2 and not is_emb:
            muon_params.append(p)
        elif p.ndim >= 2 and not is_emb:
            adam_decay.append(p)
        else:
            adam_nodecay.append(p)

    opt_muon = Muon(muon_params, lr=muon_lr, momentum=0.95, weight_decay=0.01)
    opt_adam = torch.optim.AdamW(
        [
            {"params": adam_decay, "weight_decay": 0.1},
            {"params": adam_nodecay, "weight_decay": 0.0},
        ],
        lr=adam_lr,
        betas=(0.9, 0.95),
    )
    return opt_muon, opt_adam


def parse_args():
    p = argparse.ArgumentParser(description="Train Mica Looped v3 (+ Co-Evolving RL)")
    p.add_argument("--mode", choices=["joint", "noir"], default="joint")
    p.add_argument("--lit-train", default="data/v3/lit_train.bin")
    p.add_argument("--lit-val", default="data/v3/lit_val.bin")
    p.add_argument("--noir-train", default="data/v3/noir_train.bin")
    p.add_argument("--noir-val", default="data/v3/noir_val.bin")
    p.add_argument("--tokenizer", default="data/v3/tokenizer_v3.json")
    p.add_argument("--out-dir", default="models/experiments/looped_v3")
    p.add_argument("--log-csv", default="logs/looped/v3_joint.csv")

    # Architecture
    p.add_argument("--n-embd", type=int, default=256)
    p.add_argument("--ffn-hidden", type=int, default=704)
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--mem-len", type=int, default=256)
    p.add_argument("--engram-size", type=int, default=8192)
    p.add_argument("--engram-dim", type=int, default=64)
    p.add_argument("--min-loops", type=int, default=4)
    p.add_argument("--max-train-loops", type=int, default=8)
    p.add_argument("--eval-loops", type=int, default=6)
    p.add_argument("--deep-sup", type=float, default=0.15)
    p.add_argument("--dropout", type=float, default=0.1)

    # Joint mixing & WSD schedule
    p.add_argument("--noir-frac", type=float, default=0.15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--stable-steps", type=int, default=27000)
    p.add_argument("--decay-steps", type=int, default=8000)
    p.add_argument("--muon-lr", type=float, default=0.02)
    p.add_argument("--adam-lr", type=float, default=1.2e-3)
    p.add_argument("--min-lr-ratio", type=float, default=0.02)
    p.add_argument("--grad-clip", type=float, default=1.0)

    # Live Co-Evolving Critic + Trust-Region GRPO (enabled by default!)
    p.add_argument("--no-rl", action="store_true", help="Disable interleaved co-evolving RL")
    p.add_argument("--rl-start-step", type=int, default=5000, help="Warmup steps before Critic+RL starts")
    p.add_argument("--rl-every", type=int, default=50, help="Run 1 Critic+GRPO cycle every N CE steps")
    p.add_argument("--critic-warmup-steps", type=int, default=100)
    p.add_argument("--critic-per-cycle", type=int, default=4)
    p.add_argument("--rl-per-cycle", type=int, default=3)
    p.add_argument("--prompts-per-cycle", type=int, default=4)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=44)
    p.add_argument("--critic-lr", type=float, default=1e-4)
    p.add_argument("--critic-ema", type=float, default=0.95)
    p.add_argument("--rl-lr-ratio", type=float, default=0.20, help="RL AdamW LR as fraction of current adam_lr")
    p.add_argument("--kl-beta", type=float, default=0.15)

    # Resume / init
    p.add_argument("--init-from", default=None)
    p.add_argument("--init-critic", default=None, help="Restore critic weights when resuming")
    p.add_argument("--resume", action="store_true", help="Resume step counter, best_metric, and append CSV from --init-from")
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def save_weights(path: Path, model: LoopedV3Transformer, step: int, lit_val: float, noir_val: float):
    torch.save(
        {
            "config": dataclasses.asdict(model.config),
            "step": step,
            "lit_val": lit_val,
            "noir_val": noir_val,
            "model": model.state_dict(),
        },
        path,
    )


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    py_rng = random.Random(args.seed)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_csv = Path(args.log_csv)
    log_csv.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = Tokenizer.from_file(args.tokenizer)
    special_ids = {
        tid for tid in (
            tokenizer.token_to_id("<|endoftext|>"),
            tokenizer.token_to_id("<|lit|>"),
            tokenizer.token_to_id("<|noir|>"),
        ) if tid is not None
    }
    lit_tag_id = tokenizer.token_to_id("<|lit|>")
    noir_tag_id = tokenizer.token_to_id("<|noir|>")

    lit_train = np.memmap(args.lit_train, dtype=np.uint16, mode="r")
    lit_val = np.memmap(args.lit_val, dtype=np.uint16, mode="r")
    noir_train = np.memmap(args.noir_train, dtype=np.uint16, mode="r")
    noir_val = np.memmap(args.noir_val, dtype=np.uint16, mode="r")

    start_step = 0
    best_metric = float("inf")
    if args.init_from:
        ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        cfg_dict = ckpt["config"]
        cfg = cfg_dict if isinstance(cfg_dict, LoopedV3Config) else LoopedV3Config(**cfg_dict)
        cfg.device = device
        model = LoopedV3Transformer(cfg).to(device)
        model.load_state_dict(ckpt["model"])
        set_dropout(model, args.dropout)
        if args.resume:
            start_step = int(ckpt.get("step", 0))
            best_metric = float(ckpt.get("lit_val" if args.mode == "joint" else "noir_val", float("inf")))
            print(f"Resumed {args.init_from} at step {start_step} (best={best_metric:.4f}, {model.num_params()/1e6:.2f}M params)")
        else:
            print(f"Loaded {args.init_from} ({model.num_params()/1e6:.2f}M params)")
    else:
        cfg = LoopedV3Config(
            vocab_size=tokenizer.get_vocab_size(),
            block_size=args.block_size,
            mem_len=args.mem_len,
            n_embd=args.n_embd,
            ffn_hidden=args.ffn_hidden,
            default_loops=args.eval_loops,
            engram_size=args.engram_size,
            engram_dim=args.engram_dim,
            dropout=args.dropout,
            device=device,
        )
        model = LoopedV3Transformer(cfg).to(device)

    opt_muon, opt_adam = build_optimizers(model, args.muon_lr, args.adam_lr)

    n_noir = max(1, int(round(args.batch_size * args.noir_frac)))
    n_lit = args.batch_size - n_noir
    lit_loader = SequentialStreamLoader(lit_train, n_lit, cfg.block_size, seed=args.seed) if n_lit > 0 else None
    noir_loader = SequentialStreamLoader(noir_train, n_noir, cfg.block_size, seed=args.seed + 1)

    total_steps = args.stable_steps + args.decay_steps
    use_rl = not args.no_rl
    print(
        f"LoopedV3 ({args.mode}) | Device={device} | Params={model.num_params()/1e6:.2f}M "
        f"(Engram={cfg.engram_size}x{cfg.engram_dim}x2) | K~[{args.min_loops}..{args.max_train_loops}] | "
        f"Mem={cfg.mem_len} -> {cfg.block_size + cfg.mem_len} ctx"
    )
    print(
        f"Streams: {n_lit} Lit + {n_noir} Noir ({args.noir_frac*100:.0f}% Noir) | "
        f"RL={'ON (from step ' + str(args.rl_start_step) + ', every ' + str(args.rl_every) + ')' if use_rl else 'OFF'} | "
        f"Total steps={total_steps}"
    )

    append_csv = args.resume and log_csv.exists()
    csv_f = open(log_csv, "a" if append_csv else "w", newline="")
    writer = csv.writer(csv_f)
    if not append_csv:
        writer.writerow(["step", "stage", "layout", "lr", "train_ce", "tie_loss", "val_ce", "val_ppl", "critic_acc", "reward", "kl", "noir_val", "lit_val"])

    # Lazy-initialized co-evolving critic & RL objects (born at rl_start_step)
    critic: MicaCriticV3 | None = None
    critic_opt = None
    rl_opt = None
    ref_model: LoopedV3Transformer | None = None
    selfplay_buf: collections.deque[tuple[str, str]] = collections.deque(maxlen=512)
    last_critic_acc: float | None = None
    last_reward: float | None = None
    last_kl: float | None = None

    def pick_rl_source():
        if args.mode == "noir" or py_rng.random() < args.noir_frac:
            return noir_train, noir_tag_id
        return lit_train, lit_tag_id

    def make_critic_batch(batch_sz: int = 24) -> list[tuple[str, str]]:
        pairs = []
        for _ in range(batch_sz):
            if len(selfplay_buf) >= 8 and py_rng.random() < 0.55:
                pairs.append(py_rng.choice(selfplay_buf))
            elif args.mode == "noir" and py_rng.random() < 0.25:
                p = sample_real_passage(noir_train, tokenizer, special_ids, py_rng)
                g = sample_real_passage(lit_val, tokenizer, special_ids, py_rng)
                pairs.append((p, g))
            else:
                src, _ = pick_rl_source()
                p = sample_real_passage(src, tokenizer, special_ids, py_rng)
                pairs.append((p, corrupt_passage(p, py_rng)))
        return pairs

    @torch.no_grad()
    def eval_critic_quick() -> float:
        critic.eval()
        val_src = noir_val if args.mode == "noir" else lit_val
        val_b = []
        for _ in range(64):
            p = sample_real_passage(val_src, tokenizer, special_ids, py_rng)
            val_b.append((p, corrupt_passage(p, py_rng)))
        c_ids, c_mask, r_ids, r_mask = encode_critic_batch(val_b, tokenizer, 96, device)
        acc = (critic(c_ids, c_mask, n_loops=args.eval_loops) > critic(r_ids, r_mask, n_loops=args.eval_loops)).float().mean().item()
        critic.train()
        return acc

    mems = None
    t_log = time.perf_counter()
    running_ce = 0.0
    steps_since = 0

    for step in range(start_step, total_steps):
        stage = "wsd_stable" if step < args.stable_steps else "wsd_decay"
        m_lr = wsd_lr(step, args.warmup, max(0, args.stable_steps - args.warmup), args.decay_steps, args.muon_lr, args.muon_lr * args.min_lr_ratio)
        a_lr = wsd_lr(step, args.warmup, max(0, args.stable_steps - args.warmup), args.decay_steps, args.adam_lr, args.adam_lr * args.min_lr_ratio)
        for pg in opt_muon.param_groups:
            pg["lr"] = m_lr
        for pg in opt_adam.param_groups:
            pg["lr"] = a_lr

        # ── CE + Deep Supervision step (Sequential Book Memory) ──────────
        set_dropout(model, args.dropout)
        model.train()
        if lit_loader is not None:
            xl, yl = lit_loader.next_batch(device)
            xn, yn = noir_loader.next_batch(device)
            xb = torch.cat([xl, xn], dim=0)
            yb = torch.cat([yl, yn], dim=0)
        else:
            xb, yb = noir_loader.next_batch(device)

        K = int(rng.integers(args.min_loops, args.max_train_loops + 1))

        opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)
        _, total_loss, ce_loss, mems = model(
            xb, yb, n_loops=K, mems=mems, return_mems=True, deep_sup_weight=args.deep_sup
        )
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt_muon.step()
        opt_adam.step()

        running_ce += ce_loss.item()
        steps_since += 1

        # ── Birth (or restore) of Co-Evolving Critic at rl_start_step ────
        if use_rl and critic is None and (step + 1) >= args.rl_start_step:
            critic = MicaCriticV3(copy.deepcopy(cfg)).to(device)
            if args.init_critic:
                c_ckpt = torch.load(args.init_critic, map_location=device, weights_only=False)
                critic.load_state_dict(c_ckpt["critic"])
                print(f"\n>>> Restored MicaCriticV3 from {args.init_critic} at step {step+1}")
            else:
                print(f"\n>>> Spawning co-evolving MicaCriticV3 at step {step+1}...")
                critic.backbone.load_state_dict(model.state_dict())
            set_dropout(critic, args.dropout)
            critic_opt = torch.optim.AdamW(critic.parameters(), lr=args.critic_lr, weight_decay=0.05)
            rl_opt = torch.optim.AdamW(model.parameters(), lr=a_lr * args.rl_lr_ratio, weight_decay=0.01)
            ref_model = LoopedV3Transformer(copy.deepcopy(cfg)).to(device)
            set_dropout(ref_model, 0.0)
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)

            # Seed self-play buffer
            for _ in range(8):
                src, tag_id = pick_rl_source()
                real_p = sample_real_passage(src, tokenizer, special_ids, py_rng)
                words = real_p.split()
                p_ids = ([tag_id] if tag_id is not None else []) + tokenizer.encode(" ".join(words[: py_rng.randint(4, min(7, max(4, len(words) // 2)))])).ids
                gens, _ = sample_rollouts_v3(model, tokenizer, p_ids, 2, args.max_new_tokens, 0.8, device, args.eval_loops)
                for g in gens:
                    fake = " ".join(tokenizer.decode(p_ids + g).split())
                    if fake != real_p and len(fake.split()) >= 4:
                        selfplay_buf.append((real_p, fake))

            if not args.init_critic:
                critic.train()
                for _ in range(args.critic_warmup_steps):
                    batch = make_critic_batch(24)
                    c_ids, c_mask, r_ids, r_mask = encode_critic_batch(batch, tokenizer, 96, device)
                    critic_opt.zero_grad(set_to_none=True)
                    rc = critic(c_ids, c_mask, n_loops=args.eval_loops)
                    rr = critic(r_ids, r_mask, n_loops=args.eval_loops)
                    loss_c = (-F.logsigmoid(rc - rr)).mean() + 1e-3 * (rc.pow(2).mean() + rr.pow(2).mean())
                    loss_c.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    critic_opt.step()

            last_critic_acc = eval_critic_quick()
            print(f">>> Critic ready | quick val acc = {last_critic_acc*100:.1f}%\n")
            if device == "mps":
                torch.mps.empty_cache()
            t_log = time.perf_counter()

        # ── Periodic Co-Evolving Critic + Trust-Region GRPO Cycle ────────
        if use_rl and critic is not None and (step + 1) > args.rl_start_step and (step + 1) % args.rl_every == 0:
            # 1. Snapshot trust-region ref
            ref_model.load_state_dict(model.state_dict())
            ref_model.eval()

            # 2. Speak: fresh rollouts
            rollout_groups = []
            for _ in range(args.prompts_per_cycle):
                src, tag_id = pick_rl_source()
                real_p = sample_real_passage(src, tokenizer, special_ids, py_rng)
                words = real_p.split()
                k_w = py_rng.randint(4, min(7, max(4, len(words) // 2)))
                p_ids = ([tag_id] if tag_id is not None else []) + tokenizer.encode(" ".join(words[:k_w])).ids
                if len(p_ids) < 2:
                    continue
                gens, nat_stops = sample_rollouts_v3(
                    model, tokenizer, p_ids, args.group_size, args.max_new_tokens, 0.8, device, args.eval_loops
                )
                rollout_groups.append((real_p, p_ids, gens, nat_stops))
                for g in gens:
                    fake = " ".join(tokenizer.decode(p_ids + g).split())
                    if fake != real_p and len(fake.split()) >= 4:
                        selfplay_buf.append((real_p, fake))

            # 3. Critic co-evolves: EMA backbone sync + Bradley-Terry steps
            with torch.no_grad():
                tau = args.critic_ema
                for p_c, p_m in zip(critic.backbone.parameters(), model.parameters()):
                    p_c.data.mul_(tau).add_(p_m.data, alpha=1.0 - tau)

            critic.train()
            for _ in range(args.critic_per_cycle):
                batch = make_critic_batch(24)
                c_ids, c_mask, r_ids, r_mask = encode_critic_batch(batch, tokenizer, 96, device)
                critic_opt.zero_grad(set_to_none=True)
                rc = critic(c_ids, c_mask, n_loops=args.eval_loops)
                rr = critic(r_ids, r_mask, n_loops=args.eval_loops)
                c_loss = (-F.logsigmoid(rc - rr)).mean() + 1e-3 * (rc.pow(2).mean() + rr.pow(2).mean())
                c_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                critic_opt.step()

            # 4. Reinforce: Trust-region GRPO
            for pg in rl_opt.param_groups:
                pg["lr"] = a_lr * args.rl_lr_ratio
            critic.eval()
            set_dropout(model, 0.0)
            cyc_r, cyc_kl = [], []

            for rl_i in range(args.rl_per_cycle):
                if rl_i > 0:
                    rollout_groups = []
                    for _ in range(args.prompts_per_cycle):
                        src, tag_id = pick_rl_source()
                        real_p = sample_real_passage(src, tokenizer, special_ids, py_rng)
                        words = real_p.split()
                        k_w = py_rng.randint(4, min(7, max(4, len(words) // 2)))
                        p_ids = ([tag_id] if tag_id is not None else []) + tokenizer.encode(" ".join(words[:k_w])).ids
                        if len(p_ids) < 2:
                            continue
                        gens, nat_stops = sample_rollouts_v3(
                            model, tokenizer, p_ids, args.group_size, args.max_new_tokens, 0.8, device, args.eval_loops
                        )
                        rollout_groups.append((real_p, p_ids, gens, nat_stops))

                rl_opt.zero_grad(set_to_none=True)
                total_rl = torch.zeros((), device=device)
                n_val = 0

                for _, p_ids, gens, nat_stops in rollout_groups:
                    full_seqs = [p_ids + g for g in gens]
                    max_l = max(len(s) for s in full_seqs)
                    c_ids = torch.zeros((len(full_seqs), max_l), dtype=torch.long, device=device)
                    c_mask = torch.zeros((len(full_seqs), max_l), dtype=torch.float32, device=device)
                    for g, s in enumerate(full_seqs):
                        c_ids[g, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                        c_mask[g, : len(s)] = 1.0

                    with torch.no_grad():
                        c_scores = critic(c_ids, c_mask, n_loops=args.eval_loops).cpu().tolist()

                    rewards = [
                        c_scores[g] + guardrail_reward(tokenizer.decode(full_seqs[g]), len(gens[g]), nat_stops[g])
                        for g in range(len(full_seqs))
                    ]
                    r_t = torch.tensor(rewards, dtype=torch.float32)
                    r_std = r_t.std().item()
                    advs = [0.0] * len(rewards) if r_std < 1e-6 else [(r - r_t.mean().item()) / (r_std + 1e-6) for r in rewards]
                    cyc_r.extend(rewards)

                    model.train()
                    for g in range(len(full_seqs)):
                        if len(gens[g]) == 0:
                            continue
                        log_pi = completion_logprobs_v3(model, full_seqs[g], len(p_ids), device, args.eval_loops)
                        with torch.no_grad():
                            log_ref = completion_logprobs_v3(ref_model, full_seqs[g], len(p_ids), device, args.eval_loops)
                        diff = log_ref - log_pi
                        kl = (torch.exp(diff) - diff - 1.0).mean()
                        pg = -(advs[g] * log_pi).mean()
                        total_rl = total_rl + pg + args.kl_beta * kl
                        cyc_kl.append(kl.item())
                        n_val += 1

                if n_val > 0:
                    (total_rl / n_val).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    rl_opt.step()

            last_reward = sum(cyc_r) / max(len(cyc_r), 1)
            last_kl = sum(cyc_kl) / max(len(cyc_kl), 1)
            mems = None  # Reset sequential KV mem after RL weight shift
            if device == "mps":
                torch.mps.empty_cache()

        if device == "mps" and (step + 1) % 50 == 0:
            torch.mps.empty_cache()

        if (step + 1) % args.log_every == 0 or step == 0:
            if device == "mps":
                torch.mps.synchronize()
            dt = time.perf_counter() - t_log
            tok_s = (steps_since * args.batch_size * cfg.block_size) / max(dt, 1e-6)
            rl_str = f" r={last_reward:+.2f} kl={last_kl:.4f}" if last_reward is not None else ""
            print(
                f"step {step+1:>6}/{total_steps} [{stage:<10}] K={K} "
                f"muon={m_lr:.2e} adam={a_lr:.2e} ce={running_ce/steps_since:.4f}{rl_str} {tok_s:,.0f} tok/s"
            )
            running_ce = 0.0
            steps_since = 0
            t_log = time.perf_counter()

        if (step + 1) % args.eval_every == 0 or (step + 1) == total_steps:
            lv = evaluate_sequential(model, lit_val, 16, cfg.block_size, device, n_chunks=20, n_loops=args.eval_loops)
            nv = evaluate_sequential(model, noir_val, 16, cfg.block_size, device, n_chunks=20, n_loops=args.eval_loops)
            tr_ce = evaluate_sequential(model, lit_train if args.mode == "joint" else noir_train, 16, cfg.block_size, device, n_chunks=12, n_loops=args.eval_loops)
            primary_val = lv if args.mode == "joint" else nv
            ppl = math.exp(min(primary_val, 20.0))

            if critic is not None:
                last_critic_acc = eval_critic_quick()
            c_str = f" | critic={last_critic_acc*100:.1f}%" if last_critic_acc is not None else ""

            s_noir = quick_sample(model, tokenizer, "<|noir|>", "The fat man leaned back", device, n_loops=args.eval_loops)
            print(
                f"── EVAL step {step+1} (K={args.eval_loops}): "
                f"lit_val={lv:.4f} (ppl {math.exp(min(lv,20)):.2f}) | "
                f"noir_val={nv:.4f} (ppl {math.exp(min(nv,20)):.2f}){c_str}"
            )
            print(f"   [<|noir|>] {s_noir}")

            writer.writerow([
                step + 1, stage, f"1+*{args.eval_loops}+1", f"{a_lr:.6g}",
                f"{tr_ce:.4f}", "0.0", f"{primary_val:.4f}", f"{ppl:.2f}",
                f"{last_critic_acc:.3f}" if last_critic_acc is not None else "",
                f"{last_reward:.4f}" if last_reward is not None else "",
                f"{last_kl:.5f}" if last_kl is not None else "",
                f"{nv:.4f}", f"{lv:.4f}",
            ])
            csv_f.flush()

            if primary_val < best_metric:
                best_metric = primary_val
                save_weights(out_dir / "best.pt", model, step + 1, lv, nv)
                if critic is not None:
                    critic.save(str(out_dir / "critic_best.pt"), step=step + 1, acc=last_critic_acc)
                print(f"   ★ New best ({'lit' if args.mode=='joint' else 'noir'})={best_metric:.4f} -> {out_dir / 'best.pt'}")
            if device == "mps":
                torch.mps.empty_cache()
            t_log = time.perf_counter()

    save_weights(out_dir / "final.pt", model, total_steps, lv, nv)
    if critic is not None:
        critic.save(str(out_dir / "critic_final.pt"), step=total_steps)
    csv_f.close()
    print(f"\nDone! Best {'lit' if args.mode=='joint' else 'noir'} val={best_metric:.4f} | Saved to {out_dir}")


if __name__ == "__main__":
    main()
