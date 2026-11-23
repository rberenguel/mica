"""
Mica Looped v3 — Sequential Book Memory + Convergent Looping + Engram N-Gram Memory.

Key upgrades:
  1. Sequential KV Memory (Transformer-XL with exact relative RoPE):
     Carries detached pre-RoPE (K, V) from the previous chunk (mem_len=256)
     -> 512 tokens of effective context at T=256 compute, zero extra params.
  2. Convergent Looped Core (zero Q-learning):
     Samples K ~ Uniform(min_loops, max_train_loops) per training step with
     light deep supervision on loop K-1 -> learns a true convergent refinement.
  3. Engram N-Gram Memory:
     Deterministic 2-gram + 3-gram hashed lookup tables (8192 x 64 each)
     gated by hidden-state context -> offloads lexical/phrase memory out of
     the looped reasoning core with zero MoE router overhead.
  4. Value Residuals (Prelude V0 skip) + Fused Multi-Resolution Attention + SwiGLU.
"""
from __future__ import annotations

import dataclasses
import math
import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclasses.dataclass
class LoopedV3Config:
    vocab_size: int = 5000
    block_size: int = 256
    mem_len: int = 256           # Cached KV tokens from previous sequential chunk
    n_embd: int = 256
    ffn_hidden: int = 704
    max_loops: int = 12          # Headroom for test-time scaling (K up to 12)
    default_loops: int = 6       # Default K at eval / inference
    engram_size: int = 8192      # Hash table size per n-gram order (power of 2)
    engram_dim: int = 64         # Embedding dim per n-gram table (2 tables -> 128)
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

    def apply_one(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        T = x.shape[2]
        cos = self.cos_cache[start_pos : start_pos + T].unsqueeze(0).unsqueeze(0).to(x.dtype)
        sin = self.sin_cache[start_pos : start_pos + T].unsqueeze(0).unsqueeze(0).to(x.dtype)
        return x * cos + _rotate_half(x) * sin


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


class SwiGLU(nn.Module):
    def __init__(self, config: LoopedV3Config):
        super().__init__()
        self.w12 = nn.Linear(config.n_embd, 2 * config.ffn_hidden, bias=False)
        self.w3 = nn.Linear(config.ffn_hidden, config.n_embd, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.dropout(self.w3(F.silu(a) * b))


class EngramMemory(nn.Module):
    """
    Deterministic 2-gram & 3-gram hash lookup memory with context-aware gating.
    Uses pure integer modular hashing (no bitwise ops) for fast native MPS execution.
    """
    def __init__(self, config: LoopedV3Config):
        super().__init__()
        self.table_size = config.engram_size
        self.emb2 = nn.Embedding(config.engram_size, config.engram_dim)
        self.emb3 = nn.Embedding(config.engram_size, config.engram_dim)
        nn.init.normal_(self.emb2.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.emb3.weight, mean=0.0, std=0.02)

        self.proj = nn.Linear(2 * config.engram_dim, config.n_embd, bias=False)
        self.gate = nn.Linear(config.n_embd, config.n_embd, bias=True)
        self.norm_h = RMSNorm(config.n_embd)
        self.norm_m = RMSNorm(config.n_embd)
        # Start gate slightly closed (sigmoid(-2) ≈ 0.12) so early training is smooth
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.0)

    def forward(self, idx: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        # idx: (B, T) int64
        B, T = idx.shape
        zeros1 = torch.zeros((B, 1), dtype=idx.dtype, device=idx.device)
        idx_m1 = torch.cat([zeros1, idx[:, :-1]], dim=1)
        idx_m2 = torch.cat([zeros1, idx_m1[:, :-1]], dim=1)

        # Modular polynomial hashes (MPS-native, collision-spread)
        m = self.table_size
        h2 = (idx_m1 * 5003 + idx * 1009) % m
        h3 = (idx_m2 * 10007 + idx_m1 * 5003 + idx * 1009) % m

        mem = self.proj(torch.cat([self.emb2(h2), self.emb3(h3)], dim=-1))
        g = torch.sigmoid(self.gate(self.norm_h(h)))
        return g * self.norm_m(mem)


class FusedMultiResAttnV3(nn.Module):
    """
    Fused Multi-Resolution Attention (2x64 + 2x32 + 4x16) with:
      - QK-Norm (applied before RoPE so cached K is already normalized)
      - Sequential Transformer-XL KV memory with exact relative RoPE
      - Value Residuals (Prelude V0 skip)
    """
    def __init__(self, config: LoopedV3Config, max_loops: int = 1):
        super().__init__()
        assert config.n_embd == 256
        d = config.n_embd
        self.mem_len = config.mem_len
        max_total_len = config.block_size + config.mem_len + 16

        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.v_gate = nn.Parameter(torch.full((max_loops,), -1.1))

        self.qn_l, self.kn_l = RMSNorm(64), RMSNorm(64)
        self.qn_m, self.kn_m = RMSNorm(32), RMSNorm(32)
        self.qn_s, self.kn_s = RMSNorm(16), RMSNorm(16)

        self.rope_l = RotaryEmbedding(64, max_total_len)
        self.rope_m = RotaryEmbedding(32, max_total_len)
        self.rope_s = RotaryEmbedding(16, max_total_len)

        self.attn_dropout = config.dropout
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        v0: torch.Tensor | None = None,
        mem: tuple[torch.Tensor, torch.Tensor] | None = None,
        loop_idx: int = 0,
        return_v: bool = False,
        return_mem: bool = False,
    ):
        B, T, _ = x.shape
        dp = self.attn_dropout if self.training else 0.0
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        v_raw = v

        if v0 is not None:
            g = torch.sigmoid(self.v_gate[loop_idx])
            v = (1.0 - g) * v + g * v0

        # Pre-RoPE QK-Normed K and V are what we cache across chunks
        ql, qm, qs = q.split([128, 64, 64], dim=-1)
        kl, km, ks = k.split([128, 64, 64], dim=-1)
        vl, vm, vs = v.split([128, 64, 64], dim=-1)

        ql = self.qn_l(ql.view(B, T, 2, 64).transpose(1, 2))
        kl = self.kn_l(kl.view(B, T, 2, 64).transpose(1, 2))
        vl = vl.view(B, T, 2, 64).transpose(1, 2)

        qm = self.qn_m(qm.view(B, T, 2, 32).transpose(1, 2))
        km = self.kn_m(km.view(B, T, 2, 32).transpose(1, 2))
        vm = vm.view(B, T, 2, 32).transpose(1, 2)

        qs = self.qn_s(qs.view(B, T, 4, 16).transpose(1, 2))
        ks = self.kn_s(ks.view(B, T, 4, 16).transpose(1, 2))
        vs = vs.view(B, T, 4, 16).transpose(1, 2)

        # Re-pack pre-RoPE normalized K & V for clean single-tensor caching: (B, T, 256)
        k_normed = torch.cat([
            kl.transpose(1, 2).contiguous().view(B, T, 128),
            km.transpose(1, 2).contiguous().view(B, T, 64),
            ks.transpose(1, 2).contiguous().view(B, T, 64),
        ], dim=-1)

        if mem is not None and mem[0].shape[0] == B and mem[0].shape[1] > 0:
            k_mem, v_mem = mem
            M = k_mem.shape[1]
            k_all = torch.cat([k_mem, k_normed], dim=1)  # (B, M+T, 256)
            v_all = torch.cat([v_mem, v], dim=1)
            S = M + T

            kl_a, km_a, ks_a = k_all.split([128, 64, 64], dim=-1)
            vl_a, vm_a, vs_a = v_all.split([128, 64, 64], dim=-1)

            kl = kl_a.view(B, S, 2, 64).transpose(1, 2)
            vl = vl_a.view(B, S, 2, 64).transpose(1, 2)
            km = km_a.view(B, S, 2, 32).transpose(1, 2)
            vm = vm_a.view(B, S, 2, 32).transpose(1, 2)
            ks = ks_a.view(B, S, 4, 16).transpose(1, 2)
            vs = vs_a.view(B, S, 4, 16).transpose(1, 2)

            # Exact relative RoPE: memory at [0..M-1], current queries/keys at [M..M+T-1]
            ql = self.rope_l.apply_one(ql, start_pos=M)
            kl = self.rope_l.apply_one(kl, start_pos=0)
            qm = self.rope_m.apply_one(qm, start_pos=M)
            km = self.rope_m.apply_one(km, start_pos=0)
            qs = self.rope_s.apply_one(qs, start_pos=M)
            ks = self.rope_s.apply_one(ks, start_pos=0)

            # Causal mask: query i attends to all M memory tokens + current tokens <= i
            q_idx = torch.arange(T, device=x.device).unsqueeze(1) + M
            k_idx = torch.arange(S, device=x.device).unsqueeze(0)
            attn_mask = k_idx <= q_idx  # bool (T, M+T)

            ol = F.scaled_dot_product_attention(ql, kl, vl, attn_mask=attn_mask, dropout_p=dp)
            om = F.scaled_dot_product_attention(qm, km, vm, attn_mask=attn_mask, dropout_p=dp)
            os_ = F.scaled_dot_product_attention(qs, ks, vs, attn_mask=attn_mask, dropout_p=dp)
        else:
            ql = self.rope_l.apply_one(ql, start_pos=0)
            kl = self.rope_l.apply_one(kl, start_pos=0)
            qm = self.rope_m.apply_one(qm, start_pos=0)
            km = self.rope_m.apply_one(km, start_pos=0)
            qs = self.rope_s.apply_one(qs, start_pos=0)
            ks = self.rope_s.apply_one(ks, start_pos=0)

            ol = F.scaled_dot_product_attention(ql, kl, vl, dropout_p=dp, is_causal=True)
            om = F.scaled_dot_product_attention(qm, km, vm, dropout_p=dp, is_causal=True)
            os_ = F.scaled_dot_product_attention(qs, ks, vs, dropout_p=dp, is_causal=True)

        ol = ol.transpose(1, 2).contiguous().view(B, T, 128)
        om = om.transpose(1, 2).contiguous().view(B, T, 64)
        os_ = os_.transpose(1, 2).contiguous().view(B, T, 64)
        out = self.resid_dropout(self.proj(torch.cat([ol, om, os_], dim=-1)))

        new_mem = None
        if return_mem and self.mem_len > 0:
            new_mem = (k_normed[:, -self.mem_len :].detach(), v[:, -self.mem_len :].detach())

        return out, (v_raw if return_v else None), new_mem


class LoopedV3Block(nn.Module):
    def __init__(self, config: LoopedV3Config, max_loops: int = 1):
        super().__init__()
        self.ln_1 = nn.ModuleList([RMSNorm(config.n_embd) for _ in range(max_loops)])
        self.ln_2 = nn.ModuleList([RMSNorm(config.n_embd) for _ in range(max_loops)])
        self.attn = FusedMultiResAttnV3(config, max_loops=max_loops)
        self.mlp = SwiGLU(config)

    def forward(
        self,
        x: torch.Tensor,
        v0: torch.Tensor | None = None,
        mem: tuple[torch.Tensor, torch.Tensor] | None = None,
        loop_idx: int = 0,
        return_v: bool = False,
        return_mem: bool = False,
    ):
        attn_out, v_raw, new_mem = self.attn(
            self.ln_1[loop_idx](x),
            v0=v0,
            mem=mem,
            loop_idx=loop_idx,
            return_v=return_v,
            return_mem=return_mem,
        )
        x = x + attn_out
        x = x + self.mlp(self.ln_2[loop_idx](x))
        return x, v_raw, new_mem


class LoopedV3Transformer(nn.Module):
    def __init__(self, config: LoopedV3Config):
        super().__init__()
        self.config = config

        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.engram = EngramMemory(config) if config.engram_size > 0 else None

        self.prelude = LoopedV3Block(config, max_loops=1)
        self.core = LoopedV3Block(config, max_loops=config.max_loops)
        self.coda = LoopedV3Block(config, max_loops=1)

        self.loop_embed = nn.Embedding(config.max_loops, config.n_embd)
        self.inj_gate = nn.Parameter(torch.zeros(config.max_loops))

        self.ln_f = RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.wte.weight = self.lm_head.weight

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.wte.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.loop_embed.weight)
        eff_depth = 2 + self.config.default_loops
        resid_std = 0.02 / math.sqrt(2 * eff_depth)
        for name, p in self.named_parameters():
            if name.endswith(("attn.proj.weight", "mlp.w3.weight")):
                nn.init.normal_(p, mean=0.0, std=resid_std)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        n_loops: int | None = None,
        mems: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        return_mems: bool = False,
        deep_sup_weight: float = 0.15,
    ):
        K = n_loops if n_loops is not None else self.config.default_loops
        assert 1 <= K <= self.config.max_loops
        mems = mems or {}
        new_mems: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

        x = self.drop(self.wte(idx))
        x, v0, m_pre = self.prelude(
            x, v0=None, mem=mems.get("pre"), loop_idx=0, return_v=True, return_mem=return_mems
        )
        if return_mems and m_pre is not None:
            new_mems["pre"] = m_pre

        # Inject gated Engram n-gram memory right after Prelude
        if self.engram is not None:
            x = x + self.engram(idx, x)

        x_pre = x
        x_prev_loop = None

        for k in range(K):
            x = x + self.inj_gate[k] * x_pre + self.loop_embed.weight[k]
            key = f"core_{k}"
            x, _, m_k = self.core(
                x, v0=v0, mem=mems.get(key), loop_idx=k, return_mem=return_mems
            )
            if return_mems and m_k is not None:
                new_mems[key] = m_k
            if k == K - 2:
                x_prev_loop = x

        x, _, m_coda = self.coda(
            x, v0=v0, mem=mems.get("coda"), loop_idx=0, return_mem=return_mems
        )
        if return_mems and m_coda is not None:
            new_mems["coda"] = m_coda

        h_final = self.ln_f(x)

        if targets is None:
            logits = self.lm_head(h_final[:, [-1], :])
            return logits, None, None, (new_mems if return_mems else None)

        logits = self.lm_head(h_final)
        ce_loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1
        )
        total_loss = ce_loss

        # Light deep supervision on loop K-1 (encourages convergent refinement)
        if self.training and deep_sup_weight > 0.0 and x_prev_loop is not None:
            x_aux, _, _ = self.coda(x_prev_loop, v0=v0, mem=mems.get("coda"), loop_idx=0)
            aux_logits = self.lm_head(self.ln_f(x_aux))
            aux_ce = F.cross_entropy(
                aux_logits.view(-1, aux_logits.size(-1)), targets.view(-1), ignore_index=-1
            )
            total_loss = ce_loss + deep_sup_weight * aux_ce

        return logits, total_loss, ce_loss, (new_mems if return_mems else None)

    @classmethod
    def from_checkpoint(cls, path: str, device: str | None = None) -> "LoopedV3Transformer":
        map_loc = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        ckpt = torch.load(path, map_location=map_loc, weights_only=False)
        cfg_dict = ckpt["config"]
        cfg = cfg_dict if isinstance(cfg_dict, LoopedV3Config) else LoopedV3Config(**cfg_dict)
        if device is not None:
            cfg.device = device
        model = cls(cfg).to(cfg.device)
        model.load_state_dict(ckpt["model"])
        return model


class MicaCriticV3(nn.Module):
    """Bradley-Terry scalar reward model wrapping LoopedV3Transformer."""
    def __init__(self, config: LoopedV3Config):
        super().__init__()
        self.config = config
        self.backbone = LoopedV3Transformer(config)
        self.head_norm = RMSNorm(config.n_embd)
        self.score_head = nn.Linear(config.n_embd, 1, bias=True)
        nn.init.normal_(self.score_head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.score_head.bias)

    def forward(
        self,
        idx: torch.Tensor,
        mask: torch.Tensor | None = None,
        n_loops: int | None = None,
    ) -> torch.Tensor:
        b = self.backbone
        K = n_loops if n_loops is not None else b.config.default_loops
        x = b.drop(b.wte(idx))
        x, v0, _ = b.prelude(x, v0=None, mem=None, loop_idx=0, return_v=True)
        if b.engram is not None:
            x = x + b.engram(idx, x)
        x_pre = x
        for k in range(K):
            x = x + b.inj_gate[k] * x_pre + b.loop_embed.weight[k]
            x, _, _ = b.core(x, v0=v0, mem=None, loop_idx=k)
        x, _, _ = b.coda(x, v0=v0, mem=None, loop_idx=0)
        h = b.ln_f(x)
        if mask is None:
            pooled = h.mean(dim=1)
        else:
            m = mask.to(h.dtype).unsqueeze(-1)
            pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return self.score_head(self.head_norm(pooled)).squeeze(-1)

    def save(self, path: str, **meta):
        payload = {"config": dataclasses.asdict(self.config), "critic": self.state_dict()}
        payload.update(meta)
        torch.save(payload, path)

