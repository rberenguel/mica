"""
Mica Looped v2 Transformer — Maximizing Perplexity-per-Parameter.

Upgrades over Looped v1:
  1. Factorized tied embeddings (5000 x 96 -> 96 x 256): saves ~0.78M params
  2. Per-loop Rank-16 LoRA inside the looped core (1 + *6 + 1 = 8 effective layers)
  3. SVD-aware Origami hard fold: factorizes (W_k - W_mean) into per-loop LoRA (A_k, B_k)
  4. Value residuals (Prelude V0 skip) + U-Net symmetric loop skips (0 extra params)
  5. Multi-Token Prediction (MTP, n=4: t+1..t+4) auxiliary heads (training only)
"""
from __future__ import annotations

import dataclasses
import math
import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclasses.dataclass
class LoopedV2Config:
    vocab_size: int = 5000
    block_size: int = 256
    n_embd: int = 256
    emb_rank: int = 0            # 0 = full tied embeddings (no softmax bottleneck); >0 = factorized
    ffn_hidden: int = 704        # SwiGLU hidden dim
    n_loops: int = 6             # Core loop count -> 1 + *6 + 1 = 8 effective layers
    lora_rank: int = 16          # Per-loop LoRA rank inside folded core
    lora_alpha: float = 16.0
    mtp_n: int = 2               # Predict t+1 .. t+n during training (n=2 light lookahead, n=1 off)
    dropout: float = 0.1
    device: str = "mps" if torch.backends.mps.is_available() else "cpu"


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_seq_len)
        freqs = torch.outer(t, inv_freq)
        cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1)
        sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1)
        self.register_buffer("cos_cache", cos, persistent=False)
        self.register_buffer("sin_cache", sin, persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor, start_pos: int = 0):
        T = q.shape[2]
        cos = self.cos_cache[start_pos : start_pos + T].unsqueeze(0).unsqueeze(0).to(q.dtype)
        sin = self.sin_cache[start_pos : start_pos + T].unsqueeze(0).unsqueeze(0).to(q.dtype)
        return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


class LoRALinear(nn.Module):
    """
    Linear layer with optional per-loop low-rank adapters (A_k, B_k).
    When n_adapters == 0, behaves identically to a plain bias-free nn.Linear.
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        n_adapters: int = 0,
        rank: int = 16,
        alpha: float = 16.0,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.n_adapters = n_adapters
        self.rank = rank
        self.scale = alpha / max(rank, 1)

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

        if n_adapters > 0 and rank > 0:
            self.lora_A = nn.Parameter(torch.empty(n_adapters, rank, in_features))
            self.lora_B = nn.Parameter(torch.zeros(n_adapters, out_features, rank))
            for k in range(n_adapters):
                nn.init.kaiming_uniform_(self.lora_A[k], a=math.sqrt(5))
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

    def forward(self, x: torch.Tensor, loop_idx: int = 0) -> torch.Tensor:
        out = F.linear(x, self.weight)
        if self.lora_A is not None:
            # x: (B, T, in) -> (B, T, r) -> (B, T, out)
            delta = F.linear(F.linear(x, self.lora_A[loop_idx]), self.lora_B[loop_idx])
            out = out + delta * self.scale
        return out


class SwiGLUv2(nn.Module):
    def __init__(self, config: LoopedV2Config, n_adapters: int = 0):
        super().__init__()
        self.w12 = LoRALinear(
            config.n_embd, 2 * config.ffn_hidden,
            n_adapters=n_adapters, rank=config.lora_rank, alpha=config.lora_alpha,
        )
        self.w3 = LoRALinear(
            config.ffn_hidden, config.n_embd,
            n_adapters=n_adapters, rank=config.lora_rank, alpha=config.lora_alpha,
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, loop_idx: int = 0) -> torch.Tensor:
        a, b = self.w12(x, loop_idx).chunk(2, dim=-1)
        return self.dropout(self.w3(F.silu(a) * b, loop_idx))


class FusedMultiResAttnV2(nn.Module):
    """
    Fused QKV Multi-Resolution Attention with:
      - d=256: 2x64 (128) + 2x32 (64) + 4x16 (64)
      - d=320: 3x64 (192) + 2x32 (64) + 4x16 (64)
      - Per-loop LoRA on qkv and proj
      - QK-Norm (RMSNorm per head dim)
      - Optional Value Residual mixing from Prelude's V0
    """
    def __init__(self, config: LoopedV2Config, n_adapters: int = 0, max_loops: int = 1):
        super().__init__()
        d = config.n_embd
        assert d in (256, 320), f"FusedMultiResAttnV2 supports n_embd in (256, 320), got {d}"
        self.d_large = d - 128
        self.n_large = self.d_large // 64
        self.splits = [self.d_large, 64, 64]

        self.qkv = LoRALinear(
            d, 3 * d, n_adapters=n_adapters, rank=config.lora_rank, alpha=config.lora_alpha
        )
        self.proj = LoRALinear(
            d, d, n_adapters=n_adapters, rank=config.lora_rank, alpha=config.lora_alpha
        )

        # Learned per-loop Value Residual gate: sigmoid(-1.1) ≈ 0.25 at init
        self.v_gate = nn.Parameter(torch.full((max_loops,), -1.1))

        self.qn_l, self.kn_l = RMSNorm(64), RMSNorm(64)
        self.qn_m, self.kn_m = RMSNorm(32), RMSNorm(32)
        self.qn_s, self.kn_s = RMSNorm(16), RMSNorm(16)

        self.rope_l = RotaryEmbedding(64, config.block_size)
        self.rope_m = RotaryEmbedding(32, config.block_size)
        self.rope_s = RotaryEmbedding(16, config.block_size)

        self.attn_dropout = config.dropout
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        v0: torch.Tensor | None = None,
        start_pos: int = 0,
        loop_idx: int = 0,
        return_v: bool = False,
    ):
        B, T, _ = x.shape
        dp = self.attn_dropout if self.training else 0.0
        q, k, v = self.qkv(x, loop_idx).chunk(3, dim=-1)
        v_raw = v

        if v0 is not None:
            g = torch.sigmoid(self.v_gate[loop_idx])
            v = (1.0 - g) * v + g * v0

        ql, qm, qs = q.split(self.splits, dim=-1)
        kl, km, ks = k.split(self.splits, dim=-1)
        vl, vm, vs = v.split(self.splits, dim=-1)

        ql = self.qn_l(ql.view(B, T, self.n_large, 64).transpose(1, 2))
        kl = self.kn_l(kl.view(B, T, self.n_large, 64).transpose(1, 2))
        vl = vl.view(B, T, self.n_large, 64).transpose(1, 2)
        ql, kl = self.rope_l(ql, kl, start_pos)
        ol = F.scaled_dot_product_attention(ql, kl, vl, dropout_p=dp, is_causal=True)
        ol = ol.transpose(1, 2).contiguous().view(B, T, self.d_large)

        qm = self.qn_m(qm.view(B, T, 2, 32).transpose(1, 2))
        km = self.kn_m(km.view(B, T, 2, 32).transpose(1, 2))
        vm = vm.view(B, T, 2, 32).transpose(1, 2)
        qm, km = self.rope_m(qm, km, start_pos)
        om = F.scaled_dot_product_attention(qm, km, vm, dropout_p=dp, is_causal=True)
        om = om.transpose(1, 2).contiguous().view(B, T, 64)

        qs = self.qn_s(qs.view(B, T, 4, 16).transpose(1, 2))
        ks = self.kn_s(ks.view(B, T, 4, 16).transpose(1, 2))
        vs = vs.view(B, T, 4, 16).transpose(1, 2)
        qs, ks = self.rope_s(qs, ks, start_pos)
        os_ = F.scaled_dot_product_attention(qs, ks, vs, dropout_p=dp, is_causal=True)
        os_ = os_.transpose(1, 2).contiguous().view(B, T, 64)

        out = self.resid_dropout(self.proj(torch.cat([ol, om, os_], dim=-1), loop_idx))
        if return_v:
            return out, v_raw
        return out, None


class LoopedV2Block(nn.Module):
    def __init__(self, config: LoopedV2Config, max_loops: int = 1, use_lora: bool = False):
        super().__init__()
        self.max_loops = max_loops
        n_adapters = max_loops if use_lora else 0
        self.ln_1 = nn.ModuleList([RMSNorm(config.n_embd) for _ in range(max_loops)])
        self.ln_2 = nn.ModuleList([RMSNorm(config.n_embd) for _ in range(max_loops)])
        self.attn = FusedMultiResAttnV2(config, n_adapters=n_adapters, max_loops=max_loops)
        self.mlp = SwiGLUv2(config, n_adapters=n_adapters)

    def forward(
        self,
        x: torch.Tensor,
        v0: torch.Tensor | None = None,
        start_pos: int = 0,
        loop_idx: int = 0,
        return_v: bool = False,
    ):
        attn_out, v_raw = self.attn(
            self.ln_1[loop_idx](x), v0=v0, start_pos=start_pos, loop_idx=loop_idx, return_v=return_v
        )
        x = x + attn_out
        x = x + self.mlp(self.ln_2[loop_idx](x), loop_idx=loop_idx)
        return x, v_raw


class MTPHead(nn.Module):
    """Lightweight sequential lookahead head for t+h prediction (training only)."""
    def __init__(self, dim: int):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.proj = nn.Linear(dim, dim, bias=False)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + F.silu(self.proj(self.norm(x)))


class LoopedV2Transformer(nn.Module):
    def __init__(self, config: LoopedV2Config, folded: bool = False):
        super().__init__()
        self.config = config
        self.folded = folded

        # 1. Tied embeddings: full (emb_rank == 0) or factorized (emb_rank > 0)
        if config.emb_rank > 0:
            self.wte_low = nn.Embedding(config.vocab_size, config.emb_rank)
            self.emb_up = nn.Linear(config.emb_rank, config.n_embd, bias=False)
        else:
            self.wte_low = nn.Embedding(config.vocab_size, config.n_embd)
            self.emb_up = None
        self.drop = nn.Dropout(config.dropout)

        # 2. Prelude -> Core -> Coda
        self.prelude = LoopedV2Block(config, max_loops=1, use_lora=False)
        if folded:
            self.core = nn.ModuleList([
                LoopedV2Block(config, max_loops=config.n_loops, use_lora=config.lora_rank > 0)
            ])
        else:
            self.core = nn.ModuleList([
                LoopedV2Block(config, max_loops=1, use_lora=False) for _ in range(config.n_loops)
            ])
        self.coda = LoopedV2Block(config, max_loops=1, use_lora=False)

        # Loop conditioning + input injection + U-Net symmetric skip gates
        self.loop_embed = nn.Embedding(config.n_loops, config.n_embd)
        self.inj_gate = nn.Parameter(torch.zeros(config.n_loops))
        self.unet_gate = nn.Parameter(torch.zeros(config.n_loops // 2))

        self.ln_f = RMSNorm(config.n_embd)

        # 3. Training-only Multi-Token Prediction heads (for t+2 .. t+n)
        n_aux = max(0, config.mtp_n - 1)
        self.mtp_heads = nn.ModuleList([MTPHead(config.n_embd) for _ in range(n_aux)])

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.wte_low.weight, mean=0.0, std=0.02)
        if self.emb_up is not None:
            nn.init.normal_(self.emb_up.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.loop_embed.weight)
        eff_depth = 2 + self.config.n_loops
        resid_std = 0.02 / math.sqrt(2 * eff_depth)
        for name, p in self.named_parameters():
            if name.endswith("attn.proj.weight") or name.endswith("mlp.w3.weight"):
                nn.init.normal_(p, mean=0.0, std=resid_std)

    def embed_tokens(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.wte_low(idx)
        return self.emb_up(x) if self.emb_up is not None else x

    def project_to_vocab(self, h: torch.Tensor) -> torch.Tensor:
        """Tied LM head (full or factorized)."""
        if self.emb_up is not None:
            h = F.linear(h, self.emb_up.weight.t())
        return F.linear(h, self.wte_low.weight)

    @property
    def layout(self) -> str:
        k = self.config.n_loops
        return f"1 + *{k} + 1" if self.folded else f"1 + {k} + 1"

    def num_params(self, include_mtp: bool = False) -> int:
        total = sum(p.numel() for p in self.parameters())
        if not include_mtp:
            mtp = sum(p.numel() for p in self.mtp_heads.parameters())
            return total - mtp
        return total

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        start_pos: int = 0,
        mtp_weights: tuple[float, ...] = (1.0, 0.10, 0.05, 0.025),
    ):
        x = self.drop(self.embed_tokens(idx))
        x, v0 = self.prelude(x, v0=None, start_pos=start_pos, loop_idx=0, return_v=True)
        x_pre = x

        k_loops = self.config.n_loops
        half = k_loops // 2
        saved_states: list[torch.Tensor] = []

        for k in range(k_loops):
            x = x + self.inj_gate[k] * x_pre + self.loop_embed.weight[k]
            if k >= half and (k_loops - 1 - k) < len(saved_states):
                mirror = k_loops - 1 - k
                x = x + self.unet_gate[k - half] * saved_states[mirror]

            if self.folded:
                x, _ = self.core[0](x, v0=v0, start_pos=start_pos, loop_idx=k)
            else:
                x, _ = self.core[k](x, v0=v0, start_pos=start_pos, loop_idx=0)

            if k < half:
                saved_states.append(x)

        x, _ = self.coda(x, v0=v0, start_pos=start_pos, loop_idx=0)
        h_final = self.ln_f(x)

        if targets is None:
            logits = self.project_to_vocab(h_final[:, [-1], :])
            return logits, None, None

        # Primary t+1 cross-entropy loss (always reported as val_ce)
        logits = self.project_to_vocab(h_final)
        ce_loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1
        )

        # Auxiliary Multi-Token Prediction (t+2 .. t+n)
        # targets[:, t] is token at pos t+1; so target for t+1+h at pos t is targets[:, t+h]
        total_loss = mtp_weights[0] * ce_loss
        if self.training and len(self.mtp_heads) > 0:
            h_mtp = h_final
            T = targets.size(1)
            for h_idx, head in enumerate(self.mtp_heads):
                shift = h_idx + 1  # shift=1 -> t+2, shift=2 -> t+3, shift=3 -> t+4
                if T <= shift:
                    break
                h_mtp = head(h_mtp)
                w = mtp_weights[shift] if shift < len(mtp_weights) else 0.05
                aux_logits = self.project_to_vocab(h_mtp[:, :-shift, :])
                aux_targets = targets[:, shift:]
                aux_loss = F.cross_entropy(
                    aux_logits.reshape(-1, aux_logits.size(-1)),
                    aux_targets.reshape(-1),
                    ignore_index=-1,
                )
                total_loss = total_loss + w * aux_loss

        return logits, total_loss, ce_loss

    @classmethod
    def from_checkpoint(cls, path: str, device: str | None = None) -> "LoopedV2Transformer":
        map_loc = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        ckpt = torch.load(path, map_location=map_loc, weights_only=False)
        cfg_dict = ckpt["config"]
        cfg = cfg_dict if isinstance(cfg_dict, LoopedV2Config) else LoopedV2Config(**cfg_dict)
        if device is not None:
            cfg.device = device
        folded = ckpt.get("folded", True)
        model = cls(cfg, folded=folded).to(cfg.device)
        state = ckpt["model"] if "model" in ckpt else ckpt["state_dict"]
        model.load_state_dict(state)
        return model


# ── Origami Kickstart: Soft-Fold & SVD-LoRA Hard-Fold ─────────────────────────

_SHARED_LINEARS = ("attn.qkv", "attn.proj", "mlp.w12", "mlp.w3")


def _other_shared_params(block: LoopedV2Block) -> list[str]:
    """Non-LN, non-LoRA-linear shared parameters (e.g. QK-Norm weights)."""
    return [
        name for name, _ in block.named_parameters()
        if not name.startswith(("ln_1.", "ln_2.", "attn.v_gate"))
        and not any(name == f"{ln}.weight" for ln in _SHARED_LINEARS)
    ]


def soft_tie_loss_v2(model: LoopedV2Transformer) -> torch.Tensor:
    """Pull unfolded core blocks' attn+mlp weights smoothly toward their mean."""
    if model.folded or len(model.core) <= 1:
        return torch.zeros((), device=model.wte_low.weight.device)

    core_dicts = [dict(blk.named_parameters()) for blk in model.core]
    target_names = [f"{ln}.weight" for ln in _SHARED_LINEARS] + _other_shared_params(model.core[0])

    total = torch.zeros((), device=model.wte_low.weight.device)
    for name in target_names:
        stacked = torch.stack([d[name] for d in core_dicts], dim=0)
        mean_w = stacked.mean(dim=0, keepdim=True).detach()
        total = total + F.mse_loss(stacked, mean_w.expand_as(stacked))
    return total / max(len(target_names), 1)


@torch.no_grad()
def hard_fold_core_v2(
    model: LoopedV2Transformer,
    optimizer: torch.optim.Optimizer | None = None,
    eps: float = 1e-8,
    max_precision_ratio: float = 10.0,
) -> LoopedV2Transformer:
    """
    SVD-Aware Origami Hard Fold:
      1. Copy each unfolded block's RMSNorms and v_gate into exact loop_idx slots.
      2. Compute precision-weighted mean W_mean for each shared linear.
      3. Factorize each block's residual (W_k - W_mean) via truncated SVD into
         its per-loop Rank-r LoRA (lora_A[k], lora_B[k])!
    """
    if model.folded:
        return model

    k_loops = len(model.core)
    device = model.wte_low.weight.device
    cfg = model.config
    folded_blk = LoopedV2Block(cfg, max_loops=k_loops, use_lora=cfg.lora_rank > 0).to(device)

    # 1. Exact copy of per-loop norms and v_gate
    for k in range(k_loops):
        folded_blk.ln_1[k].load_state_dict(model.core[k].ln_1[0].state_dict())
        folded_blk.ln_2[k].load_state_dict(model.core[k].ln_2[0].state_dict())
        folded_blk.attn.v_gate.data[k].copy_(model.core[k].attn.v_gate.data[0])

    core_dicts = [dict(blk.named_parameters()) for blk in model.core]
    folded_params = dict(folded_blk.named_parameters())

    def _fuse(name: str) -> torch.Tensor:
        tensors = [d[name].data for d in core_dicts]
        use_prec = (
            optimizer is not None
            and tensors[0].ndim >= 2
            and all("exp_avg_sq" in optimizer.state.get(d[name], {}) for d in core_dicts)
        )
        if use_prec:
            precs = [1.0 / (optimizer.state[d[name]]["exp_avg_sq"].data + eps) for d in core_dicts]
            min_p = torch.stack(precs, dim=0).min(dim=0).values
            precs = [torch.clamp(p, max=min_p * max_precision_ratio) for p in precs]
            return sum(w * p for w, p in zip(tensors, precs)) / sum(precs)
        return torch.stack(tensors, dim=0).mean(dim=0)

    # 2. Fuse other shared params (QK-Norms)
    for name in _other_shared_params(model.core[0]):
        folded_params[name].data.copy_(_fuse(name))

    # 3. Fuse each major linear + SVD-factorize residual (W_k - W_mean) into per-loop LoRA!
    def _get_submod(root, dotted: str) -> LoRALinear:
        obj = root
        for part in dotted.split("."):
            obj = getattr(obj, part)
        return obj

    for dotted in _SHARED_LINEARS:
        w_name = f"{dotted}.weight"
        w_mean = _fuse(w_name)
        target_lin = _get_submod(folded_blk, dotted)
        target_lin.weight.data.copy_(w_mean)

        if target_lin.lora_A is not None:
            r = target_lin.rank
            inv_scale = 1.0 / target_lin.scale
            for k in range(k_loops):
                delta = (core_dicts[k][w_name].data - w_mean).float().cpu()
                # delta: (out, in) ≈ (B_k @ A_k) * scale
                U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
                r_eff = min(r, S.shape[0])
                sqrt_s = torch.sqrt(S[:r_eff].clamp(min=0.0))
                B_k = U[:, :r_eff] * sqrt_s.unsqueeze(0)             # (out, r_eff)
                A_k = (sqrt_s.unsqueeze(1) * Vh[:r_eff, :]) * inv_scale  # (r_eff, in)
                target_lin.lora_B.data[k, :, :r_eff].copy_(B_k.to(device))
                target_lin.lora_A.data[k, :r_eff, :].copy_(A_k.to(device))

    model.core = nn.ModuleList([folded_blk])
    model.folded = True
    return model
