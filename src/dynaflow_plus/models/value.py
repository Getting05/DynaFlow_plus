"""Cost-to-go Value Function V_psi(s_k, S_ref_k) >= 0 in Flax NNX."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx


def _module_list(items):
    return nnx.List(items) if hasattr(nnx, "List") else list(items)


class ValueNet(nnx.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dims: tuple[int, ...] = (1024, 512, 256),
        *,
        rngs: nnx.Rngs,
    ):
        self.in_dim = in_dim
        layers = []
        norms = []
        curr = in_dim
        for h in hidden_dims:
            layers.append(nnx.Linear(curr, h, rngs=rngs))
            norms.append(nnx.LayerNorm(h, rngs=rngs))
            curr = h
        self.layers = _module_list(layers)
        self.norms = _module_list(norms)
        self.out_proj = nnx.Linear(curr, 1, rngs=rngs)

    def __call__(self, obs: jnp.ndarray, ref_win: jnp.ndarray) -> jnp.ndarray:
        x = jnp.concatenate([obs, ref_win], axis=-1)
        for fc, ln in zip(self.layers, self.norms):
            x = nnx.silu(ln(fc(x)))
        # Non-negative cost-to-go prediction
        return jax.nn.softplus(self.out_proj(x)).squeeze(-1)
