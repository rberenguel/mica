"""
Mica-as-Critic v2 — 100% from-scratch Bradley-Terry reward model on LoopedV2Transformer.
"""
from __future__ import annotations

import dataclasses
import torch
import torch.nn as nn

from model_looped_v2 import LoopedV2Config, LoopedV2Transformer, RMSNorm


class MicaCriticV2(nn.Module):
    def __init__(self, config: LoopedV2Config, folded: bool = True):
        super().__init__()
        self.config = config
        self.folded = folded
        self.backbone = LoopedV2Transformer(config, folded=folded)
        self.head_norm = RMSNorm(config.n_embd)
        self.score_head = nn.Linear(config.n_embd, 1, bias=True)
        nn.init.normal_(self.score_head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.score_head.bias)

    def encode_hidden(self, idx: torch.Tensor) -> torch.Tensor:
        b = self.backbone
        x = b.drop(b.embed_tokens(idx))
        x, v0 = b.prelude(x, v0=None, start_pos=0, loop_idx=0, return_v=True)
        x_pre = x

        k_loops = b.config.n_loops
        half = k_loops // 2
        saved_states: list[torch.Tensor] = []

        for k in range(k_loops):
            x = x + b.inj_gate[k] * x_pre + b.loop_embed.weight[k]
            if k >= half and (k_loops - 1 - k) < len(saved_states):
                x = x + b.unet_gate[k - half] * saved_states[k_loops - 1 - k]
            if b.folded:
                x, _ = b.core[0](x, v0=v0, start_pos=0, loop_idx=k)
            else:
                x, _ = b.core[k](x, v0=v0, start_pos=0, loop_idx=0)
            if k < half:
                saved_states.append(x)

        x, _ = b.coda(x, v0=v0, start_pos=0, loop_idx=0)
        return b.ln_f(x)

    def forward(self, idx: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.encode_hidden(idx)
        if mask is None:
            pooled = h.mean(dim=1)
        else:
            m = mask.to(h.dtype).unsqueeze(-1)
            pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return self.score_head(self.head_norm(pooled)).squeeze(-1)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @classmethod
    def from_checkpoint(cls, path: str, device: str | None = None) -> "MicaCriticV2":
        map_loc = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        ckpt = torch.load(path, map_location=map_loc, weights_only=False)
        cfg_dict = ckpt["config"]
        cfg = cfg_dict if isinstance(cfg_dict, LoopedV2Config) else LoopedV2Config(**cfg_dict)
        if device is not None:
            cfg.device = device
        folded = ckpt.get("folded", True)
        critic = cls(cfg, folded=folded).to(cfg.device)
        critic.load_state_dict(ckpt["critic"])
        return critic

    def save(self, path: str, **meta):
        payload = {
            "config": dataclasses.asdict(self.config),
            "folded": self.folded,
            "critic": self.state_dict(),
        }
        payload.update(meta)
        torch.save(payload, path)
