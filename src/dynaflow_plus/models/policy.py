"""Action-chunking DiT1d Flow-Matching Policy pi_theta(X_t, o, c, t) in Flax NNX."""

from __future__ import annotations

import math
import jax
import jax.numpy as jnp
from flax import nnx


def _module_list(items):
    return nnx.List(items) if hasattr(nnx, "List") else list(items)


class SinusoidalPosEmb(nnx.Module):
    def __init__(self, dim: int, scale: float = 100.0):
        self.dim = dim
        self.scale = scale

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        x = x * self.scale
        half_dim = self.dim // 2
        emb = math.log(10000.0) / max(half_dim - 1, 1)
        freqs = jnp.exp(jnp.arange(half_dim, dtype=jnp.float32) * -emb)
        args = x[..., None] * freqs
        return jnp.concatenate([jnp.sin(args), jnp.cos(args)], axis=-1)


class FlowTimeEmbedder(nnx.Module):
    def __init__(self, d_model: int, freq_dim: int = 256, *, rngs: nnx.Rngs):
        self.sin = SinusoidalPosEmb(freq_dim, scale=1000.0)
        self.fc1 = nnx.Linear(freq_dim, d_model, rngs=rngs)
        self.fc2 = nnx.Linear(d_model, d_model, rngs=rngs)

    def __call__(self, t: jnp.ndarray) -> jnp.ndarray:
        t_1d = t.reshape(-1)
        h = self.sin(t_1d)
        h = nnx.silu(self.fc1(h))
        return self.fc2(h)


class MLPBlock(nnx.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, *, rngs: nnx.Rngs):
        self.fc1 = nnx.Linear(in_dim, hidden_dim, rngs=rngs)
        self.ln1 = nnx.LayerNorm(hidden_dim, rngs=rngs)
        self.fc2 = nnx.Linear(hidden_dim, out_dim, rngs=rngs)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.fc2(nnx.silu(self.ln1(self.fc1(x))))


def modulate(x: jnp.ndarray, shift: jnp.ndarray, scale: jnp.ndarray) -> jnp.ndarray:
    return x * (1.0 + scale[:, None, :]) + shift[:, None, :]


class DiTBlock(nnx.Module):
    def __init__(self, d_model: int, n_heads: int, *, rngs: nnx.Rngs):
        self.norm1 = nnx.LayerNorm(d_model, use_bias=False, use_scale=False, epsilon=1e-6, rngs=rngs)
        self.attn = nnx.MultiHeadAttention(
            num_heads=n_heads, in_features=d_model, decode=False, rngs=rngs
        )
        self.norm2 = nnx.LayerNorm(d_model, use_bias=False, use_scale=False, epsilon=1e-6, rngs=rngs)
        self.mlp1 = nnx.Linear(d_model, d_model * 4, rngs=rngs)
        self.mlp2 = nnx.Linear(d_model * 4, d_model, rngs=rngs)
        self.adaln_proj = nnx.Linear(d_model, d_model * 6, rngs=rngs)

    def zero_init(self) -> None:
        self.adaln_proj.kernel[...] = jnp.zeros_like(self.adaln_proj.kernel[...])
        self.adaln_proj.bias[...] = jnp.zeros_like(self.adaln_proj.bias[...])

    def __call__(self, x: jnp.ndarray, cond: jnp.ndarray) -> jnp.ndarray:
        params = self.adaln_proj(nnx.silu(cond))
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = jnp.split(params, 6, axis=-1)

        h = modulate(self.norm1(x), shift_msa, scale_msa)
        x = x + gate_msa[:, None, :] * self.attn(h)

        h2 = modulate(self.norm2(x), shift_mlp, scale_mlp)
        mlp_out = self.mlp2(nnx.gelu(self.mlp1(h2), approximate=True))
        x = x + gate_mlp[:, None, :] * mlp_out
        return x


class FinalLayer1D(nnx.Module):
    def __init__(self, d_model: int, out_dim: int, *, rngs: nnx.Rngs):
        self.norm = nnx.LayerNorm(d_model, use_bias=False, use_scale=False, epsilon=1e-6, rngs=rngs)
        self.adaln_proj = nnx.Linear(d_model, 2 * d_model, rngs=rngs)
        self.out_proj = nnx.Linear(d_model, out_dim, rngs=rngs)

    def zero_init(self) -> None:
        self.adaln_proj.kernel[...] = jnp.zeros_like(self.adaln_proj.kernel[...])
        self.adaln_proj.bias[...] = jnp.zeros_like(self.adaln_proj.bias[...])
        self.out_proj.kernel[...] = jnp.zeros_like(self.out_proj.kernel[...])
        self.out_proj.bias[...] = jnp.zeros_like(self.out_proj.bias[...])

    def __call__(self, x: jnp.ndarray, cond: jnp.ndarray) -> jnp.ndarray:
        shift, scale = jnp.split(self.adaln_proj(nnx.silu(cond)), 2, axis=-1)
        x = modulate(self.norm(x), shift, scale)
        return self.out_proj(x)


class DynaFlowPolicy(nnx.Module):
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
        action_clip: float = 4.0,
        *,
        rngs: nnx.Rngs,
    ):
        self.flow_state_dim = flow_state_dim
        self.obs_dim = obs_dim
        self.cond_dim = cond_dim
        self.act_dim = act_dim
        self.d_model = d_model
        self.action_clip = float(action_clip)

        self.x_proj = nnx.Linear(flow_state_dim, d_model, rngs=rngs)
        self.pos_emb = SinusoidalPosEmb(d_model, scale=100.0)
        self.t_emb = FlowTimeEmbedder(d_model, rngs=rngs)
        self.obs_emb = MLPBlock(obs_dim, d_model, d_model, rngs=rngs)
        self.cond_emb = MLPBlock(cond_dim, d_model, d_model, rngs=rngs)

        self.blocks = _module_list([DiTBlock(d_model, n_heads, rngs=rngs) for _ in range(depth)])
        self.final_layer = FinalLayer1D(d_model, act_dim, rngs=rngs)

    def initialize_weights(self) -> None:
        for blk in self.blocks:
            blk.zero_init()
        self.final_layer.zero_init()

    def __call__(
        self,
        x_t: jnp.ndarray,
        obs: jnp.ndarray,
        cond: jnp.ndarray,
        t: jnp.ndarray,
    ) -> jnp.ndarray:
        # x_t: (B, H, flow_state_dim), obs: (B, obs_dim), cond: (B, cond_dim), t: (B, 1) or (B,)
        H = x_t.shape[1]
        pos = self.pos_emb(jnp.arange(H, dtype=jnp.float32))[None, :, :]
        h = self.x_proj(x_t) + pos
        c = self.t_emb(t) + self.obs_emb(obs) + self.cond_emb(cond)
        for blk in self.blocks:
            h = blk(h, c)
        raw = self.final_layer(h, c)
        return self.action_clip * jnp.tanh(raw)
