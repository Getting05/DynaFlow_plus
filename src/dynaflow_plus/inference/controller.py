"""Unified Multi-Mode Control Interface (Paper Sec IV-D).

Supports from a single checkpoint:
  - Full-body tracking: t0 ~ 1.0, mask = 1, num_euler_steps = 1 (no dynamics at inference)
  - Sparse keypoint generation (1/3/5/6-pt): t0 = 0.0, mask = target sites, Euler 1..5 steps
  - Unconditional generation: t0 = 0.0, mask = 0, Euler 1..5 steps
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from dynaflow_plus.data.motion_lib import MotionLibJAX
from dynaflow_plus.sim.coords import build_keypoint_condition, encode_segment, state_to_obs
from dynaflow_plus.sim.mjx_env import G1MJXEnv


class UnifiedController:
    def __init__(
        self,
        policy,
        env: G1MJXEnv,
        flow_mean: jnp.ndarray,
        flow_std: jnp.ndarray,
        kp_mean: jnp.ndarray,
        kp_std: jnp.ndarray,
        chunk_horizon: int = 5,
        flow_state_dim: int = 73,
    ) -> None:
        self.policy = policy
        self.env = env
        self.flow_mean = flow_mean
        self.flow_std = flow_std
        self.kp_mean = kp_mean
        self.kp_std = kp_std
        self.H = chunk_horizon
        self.flow_state_dim = flow_state_dim

    @classmethod
    def from_motion_lib(cls, policy, env: G1MJXEnv, ml: MotionLibJAX, chunk_horizon: int = 5) -> "UnifiedController":
        return cls(
            policy=policy,
            env=env,
            flow_mean=ml.flow_mean,
            flow_std=ml.flow_std,
            kp_mean=ml.kp_mean,
            kp_std=ml.kp_std,
            chunk_horizon=chunk_horizon,
            flow_state_dim=int(ml.flow_mean.shape[0]),
        )

    def _normalize_flow(self, x: jnp.ndarray) -> jnp.ndarray:
        return (x - self.flow_mean) / self.flow_std

    def predict_chunk(
        self,
        qpos: jnp.ndarray,
        qvel: jnp.ndarray,
        prev_action: jnp.ndarray,
        ref_qpos_seg: jnp.ndarray | None,
        ref_qvel_seg: jnp.ndarray | None,
        kp_pos: jnp.ndarray,
        kp_vel: jnp.ndarray,
        kp_mask: jnp.ndarray,
        t0: float,
        num_euler_steps: int,
        rng: jax.Array,
    ) -> jnp.ndarray:
        """Predict an H-step normalized action chunk (B, H, 29).

        When num_euler_steps == 1, does a single policy forward pass with NO dynamics calls.
        When num_euler_steps > 1, integrates flow ODE from t0 -> 1 via forward MJX rollouts,
        returning only the final step's action chunk (Paper Sec IV-D).
        """
        B = qpos.shape[0]
        obs = state_to_obs(qpos, qvel, prev_action, self.env.default_q)
        cond = build_keypoint_condition(kp_pos, kp_vel, qpos, kp_mask, self.kp_mean, self.kp_std)

        x0 = jax.random.normal(rng, (B, self.H, self.flow_state_dim))
        if ref_qpos_seg is not None and ref_qvel_seg is not None and t0 > 0.0:
            s_ref_norm = self._normalize_flow(encode_segment(ref_qpos_seg, ref_qvel_seg, qpos))
            xt = (1.0 - t0) * x0 + t0 * s_ref_norm
        else:
            xt = x0

        if num_euler_steps <= 1:
            t_vec = jnp.full((B, 1), float(t0), dtype=jnp.float32)
            return self.policy(xt, obs, cond, t_vec)

        # Multi-step Euler flow integration from t0 to 1.0 using forward dynamics
        init_data = jax.vmap(self.env.make_data)(qpos, qvel)
        dt = (1.0 - float(t0)) / float(num_euler_steps)

        actions = jnp.zeros((B, self.H, 29), dtype=jnp.float32)
        for step_idx in range(num_euler_steps):
            t_cur = float(t0) + step_idx * dt
            t_vec = jnp.full((B, 1), t_cur, dtype=jnp.float32)
            actions = self.policy(xt, obs, cond, t_vec)

            if step_idx < num_euler_steps - 1:
                # Forward rollout through dynamics to compute physically consistent X_hat_1
                _, traces = jax.vmap(self.env.rollout_chunk)(init_data, actions)
                x1_hat = self._normalize_flow(encode_segment(traces.qpos, traces.qvel, qpos))
                vel = (x1_hat - xt) / max(1.0 - t_cur, 1e-4)
                xt = xt + vel * dt

        return actions
