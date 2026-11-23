#!/usr/bin/env python3
"""
Export Mica Looped v3 (1 + *6 + 1, Engram N-Gram Memory, Value Residuals) to ONNX.

Produces:
  llm/mica_looped_v3.onnx       — inference only (last-position logits)
  llm/mica_looped_v3_trace.onnx — full trace (logits, embedding, 8 residuals, 8x8 attn maps, final, 8 logit_lens)
  llm/tokenizer_v3.json         — copied from data/v3/tokenizer_v3.json

Uses pure opset-17 primitives and shares wte.weight with lm_head (no 5MB duplication).

Usage:
  uv run python src/export_onnx_looped_v3.py
"""
from __future__ import annotations

import argparse
import math
import shutil
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F

from model_looped_v3 import LoopedV3Transformer

OPSET = 17


def onnx_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * weight


def _onnx_engram(engram, idx: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    # Pure opset-17 shift + remainder hash (no bitwise ops)
    B = idx.shape[0]
    zeros1 = torch.zeros((B, 1), dtype=idx.dtype, device=idx.device)
    idx_m1 = torch.cat([zeros1, idx[:, :-1]], dim=1)
    idx_m2 = torch.cat([zeros1, idx_m1[:, :-1]], dim=1)

    m = engram.table_size
    h2 = torch.remainder(idx_m1 * 5003 + idx * 1009, m)
    h3 = torch.remainder(idx_m2 * 10007 + idx_m1 * 5003 + idx * 1009, m)

    mem = engram.proj(torch.cat([engram.emb2(h2), engram.emb3(h3)], dim=-1))
    g = torch.sigmoid(engram.gate(onnx_rms_norm(h, engram.norm_h.weight, engram.norm_h.eps)))
    return g * onnx_rms_norm(mem, engram.norm_m.weight, engram.norm_m.eps)


def _onnx_attn(attn_mod, normed: torch.Tensor, v0: torch.Tensor | None, causal_mask: torch.Tensor, loop_idx: int, return_weights: bool, return_v: bool):
    B, T, _ = normed.shape
    q, k, v = attn_mod.qkv(normed).chunk(3, dim=-1)
    v_raw = v

    if v0 is not None:
        g = torch.sigmoid(attn_mod.v_gate[loop_idx])
        v = (1.0 - g) * v + g * v0

    ql, qm, qs = q.split([128, 64, 64], dim=-1)
    kl, km, ks = k.split([128, 64, 64], dim=-1)
    vl, vm, vs = v.split([128, 64, 64], dim=-1)

    def _group(qg, kg, vg, qn, kn, rope, nh, hs):
        qg = onnx_rms_norm(qg.view(B, T, nh, hs).transpose(1, 2), qn.weight, qn.eps)
        kg = onnx_rms_norm(kg.view(B, T, nh, hs).transpose(1, 2), kn.weight, kn.eps)
        vg = vg.view(B, T, nh, hs).transpose(1, 2)
        qg = rope.apply_one(qg, 0)
        kg = rope.apply_one(kg, 0)
        w = (qg @ kg.transpose(-2, -1)) * (1.0 / math.sqrt(hs))
        w = w.masked_fill(causal_mask[:T, :T].unsqueeze(0).unsqueeze(0), float("-inf"))
        w = F.softmax(w, dim=-1)
        out = (w @ vg).transpose(1, 2).contiguous().view(B, T, nh * hs)
        return w, out

    wl, ol = _group(ql, kl, vl, attn_mod.qn_l, attn_mod.kn_l, attn_mod.rope_l, 2, 64)
    wm, om = _group(qm, km, vm, attn_mod.qn_m, attn_mod.kn_m, attn_mod.rope_m, 2, 32)
    ws, os_ = _group(qs, ks, vs, attn_mod.qn_s, attn_mod.kn_s, attn_mod.rope_s, 4, 16)

    y = attn_mod.proj(torch.cat([ol, om, os_], dim=-1))
    w_cat = torch.cat([wl, wm, ws], dim=1) if return_weights else None
    return y, (v_raw if return_v else None), w_cat


def _onnx_block(block, x: torch.Tensor, v0: torch.Tensor | None, causal_mask: torch.Tensor, loop_idx: int, return_weights: bool, return_v: bool):
    ln1 = block.ln_1[loop_idx]
    ln2 = block.ln_2[loop_idx]
    y, v_raw, w = _onnx_attn(block.attn, onnx_rms_norm(x, ln1.weight, ln1.eps), v0, causal_mask, loop_idx, return_weights, return_v)
    x = x + y
    h = onnx_rms_norm(x, ln2.weight, ln2.eps)
    a, b = block.mlp.w12(h).chunk(2, dim=-1)
    x = x + block.mlp.w3(F.silu(a) * b)
    return x, v_raw, w


class LoopedV3ForONNX(nn.Module):
    def __init__(self, model: LoopedV3Transformer, n_loops: int = 6):
        super().__init__()
        self.model = model
        self.n_loops = n_loops

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        m = self.model
        T = input_ids.shape[1]
        causal_mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=input_ids.device), diagonal=1)

        x = m.wte(input_ids)
        x, v0, _ = _onnx_block(m.prelude, x, None, causal_mask, 0, False, True)
        if m.engram is not None:
            x = x + _onnx_engram(m.engram, input_ids, x)
        x_pre = x
        for k in range(self.n_loops):
            x = x + m.inj_gate[k] * x_pre + m.loop_embed.weight[k]
            x, _, _ = _onnx_block(m.core, x, v0, causal_mask, k, False, False)
        x, _, _ = _onnx_block(m.coda, x, v0, causal_mask, 0, False, False)
        x = onnx_rms_norm(x, m.ln_f.weight, m.ln_f.eps)
        return F.linear(x[:, -1, :], m.wte.weight)


class LoopedV3TraceONNX(nn.Module):
    def __init__(self, model: LoopedV3Transformer, n_loops: int = 6):
        super().__init__()
        self.model = model
        self.n_loops = n_loops

    def forward(self, input_ids: torch.Tensor):
        m = self.model
        T = input_ids.shape[1]
        causal_mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=input_ids.device), diagonal=1)

        x = m.wte(input_ids)
        embedding = x

        residuals = []
        attn_weights = []

        # L0: Prelude + Engram
        x, v0, w = _onnx_block(m.prelude, x, None, causal_mask, 0, True, True)
        if m.engram is not None:
            x = x + _onnx_engram(m.engram, input_ids, x)
        residuals.append(x)
        attn_weights.append(w)
        x_pre = x

        # L1..LK: Looped Core
        for k in range(self.n_loops):
            x = x + m.inj_gate[k] * x_pre + m.loop_embed.weight[k]
            x, _, w = _onnx_block(m.core, x, v0, causal_mask, k, True, False)
            residuals.append(x)
            attn_weights.append(w)

        # L{K+1}: Coda
        x, _, w = _onnx_block(m.coda, x, v0, causal_mask, 0, True, False)
        residuals.append(x)
        attn_weights.append(w)

        final_norm = onnx_rms_norm(x, m.ln_f.weight, m.ln_f.eps)
        logits = F.linear(final_norm, m.wte.weight)
        logit_lens = [F.linear(onnx_rms_norm(r, m.ln_f.weight, m.ln_f.eps), m.wte.weight) for r in residuals]

        return (
            (logits, embedding)
            + tuple(residuals)
            + tuple(attn_weights)
            + (final_norm,)
            + tuple(logit_lens)
        )


def main():
    p = argparse.ArgumentParser(description="Export Mica Looped v3 to ONNX")
    p.add_argument("--weights", default="models/experiments/looped_v3_noir_ext/best.pt")
    p.add_argument("--tokenizer", default="data/v3/tokenizer_v3.json")
    p.add_argument("--output", default="llm/mica_looped_v3.onnx")
    p.add_argument("--trace-output", default="llm/mica_looped_v3_trace.onnx")
    p.add_argument("--n-loops", type=int, default=6)
    args = p.parse_args()

    weights = Path(args.weights)
    if not weights.exists():
        print(f"Weights not found: {weights}", file=sys.stderr)
        sys.exit(1)

    model = LoopedV3Transformer.from_checkpoint(str(weights), device="cpu")
    model.eval()
    print(f"Loaded {weights} | params={model.num_params()/1e6:.2f}M | n_loops={args.n_loops}")

    # Copy v3 tokenizer into llm/
    tok_src = Path(args.tokenizer)
    tok_dst = Path(args.output).parent / "tokenizer_v3.json"
    if tok_src.exists():
        shutil.copy2(tok_src, tok_dst)
        print(f"Copied tokenizer -> {tok_dst}")

    # 1. Inference ONNX
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    wrapper = LoopedV3ForONNX(model, n_loops=args.n_loops).eval()
    dummy = torch.randint(0, 5000, (1, 16), dtype=torch.long)

    with torch.no_grad():
        ref_logits, _, _, _ = model(dummy, n_loops=args.n_loops)
        onnx_logits = wrapper(dummy)
        max_diff = (ref_logits[:, -1, :] - onnx_logits).abs().max().item()
        print(f"Sanity check max logit diff vs PyTorch: {max_diff:.2e}")

        torch.onnx.export(
            wrapper, (dummy,), str(out),
            input_names=["input_ids"],
            output_names=["logits"],
            dynamic_axes={"input_ids": {0: "batch", 1: "seq_len"}, "logits": {0: "batch"}},
            opset_version=OPSET,
            dynamo=False,
            external_data=False,
        )
    print(f"Exported inference ONNX: {out} ({out.stat().st_size / 1024 / 1024:.1f} MB)")

    # 2. Trace ONNX
    trace_out = Path(args.trace_output)
    trace_wrapper = LoopedV3TraceONNX(model, n_loops=args.n_loops).eval()
    dummy_t = torch.randint(0, 5000, (1, 8), dtype=torch.long)
    n_logical = 2 + args.n_loops

    output_names = (
        ["logits", "embedding"]
        + [f"residual_{i}" for i in range(n_logical)]
        + [f"attn_{i}" for i in range(n_logical)]
        + ["final"]
        + [f"logit_lens_{i}" for i in range(n_logical)]
    )
    dynamic_axes = {
        "input_ids": {0: "batch", 1: "seq_len"},
        "logits": {0: "batch", 1: "seq_len"},
        "embedding": {0: "batch", 1: "seq_len"},
        "final": {0: "batch", 1: "seq_len"},
        **{f"residual_{i}": {0: "batch", 1: "seq_len"} for i in range(n_logical)},
        **{f"attn_{i}": {0: "batch", 2: "seq_len", 3: "seq_len"} for i in range(n_logical)},
        **{f"logit_lens_{i}": {0: "batch", 1: "seq_len"} for i in range(n_logical)},
    }

    with torch.no_grad():
        torch.onnx.export(
            trace_wrapper, (dummy_t,), str(trace_out),
            input_names=["input_ids"],
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=OPSET,
            dynamo=False,
            external_data=False,
        )
    print(f"Exported trace ONNX:     {trace_out} ({trace_out.stat().st_size / 1024 / 1024:.1f} MB, {len(output_names)} outputs)")


if __name__ == "__main__":
    main()
