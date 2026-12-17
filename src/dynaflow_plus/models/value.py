"""Cost-to-go Value Function V_psi(s_k, S_ref_k) >= 0 in PyTorch."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ValueNet(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dims: tuple[int, ...] = (1024, 512, 256),
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        layers = []
        norms = []
        curr = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(curr, h))
            norms.append(nn.LayerNorm(h))
            curr = h
        self.layers = nn.ModuleList(layers)
        self.norms = nn.ModuleList(norms)
        self.out_proj = nn.Linear(curr, 1)

    def forward(self, obs: torch.Tensor, ref_win: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, ref_win], dim=-1)
        for fc, ln in zip(self.layers, self.norms, strict=True):
            x = F.silu(ln(fc(x)))
        return F.softplus(self.out_proj(x)).squeeze(-1)
