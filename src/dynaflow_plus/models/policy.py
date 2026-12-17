"""Action-chunking DiT1d Flow-Matching Policy pi_theta(X_t, o, c, t) in PyTorch."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPosEmb(nn.Module):
    freqs: torch.Tensor

    def __init__(self, dim: int, scale: float = 100.0) -> None:
        super().__init__()
        self.dim = dim
        self.scale = scale
        half_dim = dim // 2
        emb = math.log(10000.0) / max(half_dim - 1, 1)
        freqs = torch.exp(torch.arange(half_dim, dtype=torch.float32) * -emb)
        self.register_buffer("freqs", freqs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.scale
        args = x.unsqueeze(-1) * self.freqs
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class FlowTimeEmbedder(nn.Module):
    def __init__(self, d_model: int, freq_dim: int = 256) -> None:
        super().__init__()
        self.sin = SinusoidalPosEmb(freq_dim, scale=1000.0)
        self.fc1 = nn.Linear(freq_dim, d_model)
        self.fc2 = nn.Linear(d_model, d_model)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_1d = t.reshape(-1)
        h = self.sin(t_1d)
        h = F.silu(self.fc1(h))
        return self.fc2(h)


class MLPBlock(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.ln1(self.fc1(x))))


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiTBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.mlp1 = nn.Linear(d_model, d_model * 4)
        self.mlp2 = nn.Linear(d_model * 4, d_model)
        self.adaln_proj = nn.Linear(d_model, d_model * 6)

    def zero_init(self) -> None:
        nn.init.zeros_(self.adaln_proj.weight)
        nn.init.zeros_(self.adaln_proj.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        params = self.adaln_proj(F.silu(cond))
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = params.chunk(6, dim=-1)

        h = modulate(self.norm1(x), shift_msa, scale_msa)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + gate_msa.unsqueeze(1) * attn_out

        h2 = modulate(self.norm2(x), shift_mlp, scale_mlp)
        mlp_out = self.mlp2(F.gelu(self.mlp1(h2), approximate="tanh"))
        x = x + gate_mlp.unsqueeze(1) * mlp_out
        return x


class FinalLayer1D(nn.Module):
    def __init__(self, d_model: int, out_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.adaln_proj = nn.Linear(d_model, 2 * d_model)
        self.out_proj = nn.Linear(d_model, out_dim)

    def zero_init(self) -> None:
        nn.init.zeros_(self.adaln_proj.weight)
        nn.init.zeros_(self.adaln_proj.bias)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaln_proj(F.silu(cond)).chunk(2, dim=-1)
        x = modulate(self.norm(x), shift, scale)
        return self.out_proj(x)


class DynaFlowPolicy(nn.Module):
    """Action-chunking DiT1d policy: (X_t, obs, cond, t) -> A_hat in R^{B x H x 29}."""

    def __init__(
        self,
        flow_state_dim: int = 73,
        obs_dim: int = 97,
        cond_dim: int = 42,
        act_dim: int = 29,
        d_model: int = 512,
        n_heads: int = 8,
        depth: int = 6,
        action_clip: float = 1.0,
    ) -> None:
        super().__init__()
        self.flow_state_dim = flow_state_dim
        self.obs_dim = obs_dim
        self.cond_dim = cond_dim
        self.act_dim = act_dim
        self.d_model = d_model
        self.action_clip = float(action_clip)

        self.x_proj = nn.Linear(flow_state_dim, d_model)
        self.pos_emb = SinusoidalPosEmb(d_model, scale=100.0)
        self.t_emb = FlowTimeEmbedder(d_model)
        self.obs_emb = MLPBlock(obs_dim, d_model, d_model)
        self.cond_emb = MLPBlock(cond_dim, d_model, d_model)

        self.blocks = nn.ModuleList([DiTBlock(d_model, n_heads) for _ in range(depth)])
        self.final_layer = FinalLayer1D(d_model, act_dim)

    def initialize_weights(self) -> None:
        for blk in self.blocks:
            blk.zero_init()
        self.final_layer.zero_init()

    def forward(
        self,
        x_t: torch.Tensor,
        obs: torch.Tensor,
        cond: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        H = x_t.shape[1]
        idx = torch.arange(H, dtype=torch.float32, device=x_t.device)
        pos = self.pos_emb(idx).unsqueeze(0)
        h = self.x_proj(x_t) + pos
        c = self.t_emb(t) + self.obs_emb(obs) + self.cond_emb(cond)
        for blk in self.blocks:
            h = blk(h, c)
        raw = self.final_layer(h, c)
        return self.action_clip * torch.tanh(raw)
