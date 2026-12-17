"""Unified Multi-Mode Control Interface (Paper Sec IV-D) backed by Neural World Model.

Supports from a single checkpoint:
  - Full-body tracking: t0 ~ 1.0, mask = 1, num_euler_steps = 1 (no dynamics at inference)
  - Sparse keypoint generation (1/3/5/6-pt): t0 = 0.0, mask = target sites, Euler 1..5 steps via WM
  - Unconditional generation: t0 = 0.0, mask = 0, Euler 1..5 steps via WM
"""

from __future__ import annotations

import torch

from dynaflow_plus.data.motion_lib import MotionLibTorch
from dynaflow_plus.sim.coords import build_keypoint_condition, encode_segment, state_to_obs
from dynaflow_plus.world_model.dynamics import G1WorldModel


class UnifiedController:
    def __init__(
        self,
        policy,
        world_model: G1WorldModel,
        flow_mean: torch.Tensor,
        flow_std: torch.Tensor,
        kp_mean: torch.Tensor,
        kp_std: torch.Tensor,
        chunk_horizon: int = 5,
        flow_state_dim: int = 73,
        use_bf16: bool = True,
    ) -> None:
        self.policy = policy
        self.world_model = world_model
        self.device = world_model.default_q.device
        self.flow_mean = flow_mean.to(self.device, dtype=torch.float32)
        self.flow_std = flow_std.to(self.device, dtype=torch.float32)
        self.kp_mean = kp_mean.to(self.device, dtype=torch.float32)
        self.kp_std = kp_std.to(self.device, dtype=torch.float32)
        self.H = int(chunk_horizon)
        self.flow_state_dim = int(flow_state_dim)
        self.use_bf16 = bool(use_bf16 and self.device.type == "cuda")

    @classmethod
    def from_motion_lib(
        cls,
        policy,
        world_model: G1WorldModel,
        ml: MotionLibTorch,
        chunk_horizon: int = 5,
        use_bf16: bool = True,
    ) -> "UnifiedController":
        return cls(
            policy=policy,
            world_model=world_model,
            flow_mean=ml.flow_mean,
            flow_std=ml.flow_std,
            kp_mean=ml.kp_mean,
            kp_std=ml.kp_std,
            chunk_horizon=chunk_horizon,
            flow_state_dim=int(ml.flow_mean.shape[0]),
            use_bf16=use_bf16,
        )

    def _normalize_flow(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.flow_mean) / self.flow_std

    @torch.no_grad()
    def predict_chunk(
        self,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        prev_action: torch.Tensor,
        ref_qpos_seg: torch.Tensor | None,
        ref_qvel_seg: torch.Tensor | None,
        kp_pos: torch.Tensor,
        kp_vel: torch.Tensor,
        kp_mask: torch.Tensor,
        t0: float,
        num_euler_steps: int,
    ) -> torch.Tensor:
        """Predict an H-step normalized action chunk (B, H, 29).

        When num_euler_steps == 1, does a single policy forward pass with NO dynamics calls.
        When num_euler_steps > 1, integrates flow ODE from t0 -> 1 via G1WorldModel rollouts,
        returning only the final step's action chunk (Paper Sec IV-D).
        """
        self.policy.eval()
        self.world_model.eval()

        B = qpos.shape[0]
        obs = state_to_obs(qpos, qvel, prev_action, self.world_model.default_q)
        cond = build_keypoint_condition(kp_pos, kp_vel, qpos, kp_mask, self.kp_mean, self.kp_std)

        x0 = torch.randn((B, self.H, self.flow_state_dim), device=self.device, dtype=torch.float32)
        if ref_qpos_seg is not None and ref_qvel_seg is not None and t0 > 0.0:
            s_ref_norm = self._normalize_flow(encode_segment(ref_qpos_seg, ref_qvel_seg, qpos))
            xt = (1.0 - t0) * x0 + t0 * s_ref_norm
        else:
            xt = x0

        if num_euler_steps <= 1:
            t_vec = torch.full((B, 1), float(t0), dtype=torch.float32, device=self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                return self.policy(xt, obs, cond, t_vec).float()

        dt = (1.0 - float(t0)) / float(num_euler_steps)
        actions = torch.zeros((B, self.H, 29), dtype=torch.float32, device=self.device)
        for step_idx in range(num_euler_steps):
            t_cur = float(t0) + step_idx * dt
            t_vec = torch.full((B, 1), t_cur, dtype=torch.float32, device=self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                actions = self.policy(xt, obs, cond, t_vec).float()

            if step_idx < num_euler_steps - 1:
                pred_qpos, pred_qvel = self.world_model.rollout_chunk_fast_qpos_qvel(
                    qpos, qvel, actions, use_bf16=self.use_bf16
                )
                x1_hat = self._normalize_flow(encode_segment(pred_qpos, pred_qvel, qpos))
                vel = (x1_hat - xt) / max(1.0 - t_cur, 1e-4)
                xt = xt + vel * dt

        return actions
