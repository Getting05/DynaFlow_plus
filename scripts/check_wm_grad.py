"""Verify TorchG1FK accuracy vs MuJoCo and 20-step BPTT gradients through G1WorldModel."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import torch

from dynaflow_plus.config import SimConfig
from dynaflow_plus.sim.g1_constants import (
    DEFAULT_ROOT_POS,
    DEFAULT_ROOT_QUAT_WXYZ,
    NUM_JOINTS,
    get_joint_specs,
)
from dynaflow_plus.sim.real_env import G1RealEnv
from dynaflow_plus.world_model.dynamics import G1WorldModel


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = G1RealEnv(SimConfig(), project_root=root, device=device)
    wm = G1WorldModel.from_real_env(env, hidden_dims=(512, 512, 512)).to(device)
    wm.eval()
    wm.requires_grad_(False)

    specs = get_joint_specs()
    q0_np = np.concatenate([DEFAULT_ROOT_POS, DEFAULT_ROOT_QUAT_WXYZ, specs["default_joint_pos"]]).astype(np.float32)
    dq0_np = np.zeros(env.mj_model.nv, dtype=np.float32)

    # 1. FK parity vs MuJoCo CPU
    mj_data = mujoco.MjData(env.mj_model)
    mj_data.qpos[:] = q0_np
    mj_data.qpos[7:] += np.linspace(-0.2, 0.2, NUM_JOINTS, dtype=np.float32)
    mujoco.mj_kinematics(env.mj_model, mj_data)

    q_t = torch.from_numpy(mj_data.qpos.astype(np.float32)).to(device).unsqueeze(0)
    body_t, foot_t, kp_t, cov_t = env.fk(q_t)
    max_body_err = float(np.max(np.abs(body_t[0].detach().cpu().numpy() - mj_data.xpos[env.tracked_body_ids_np])))
    max_kp_err = float(np.max(np.abs(kp_t[0].detach().cpu().numpy() - mj_data.site_xpos[env.kp_site_ids_np])))
    print(f"[FK Check] max_body_err={max_body_err:.2e} m | max_kp_err={max_kp_err:.2e} m")
    assert max_body_err < 1e-5 and max_kp_err < 1e-5

    # 2. 20-step differentiable rollout check
    B, H = 8, 20
    qpos_b = torch.from_numpy(q0_np).to(device).unsqueeze(0).expand(B, -1).clone()
    qvel_b = torch.from_numpy(dq0_np).to(device).unsqueeze(0).expand(B, -1).clone()
    actions = torch.zeros((B, H, NUM_JOINTS), device=device, dtype=torch.float32, requires_grad=True)

    nq, ndq, trace = wm.rollout_chunk(qpos_b, qvel_b, actions, use_bf16=(device.type == "cuda"))
    loss = ((trace.body_pos - trace.body_pos.detach() * 0.0 - 0.5) ** 2).mean() + (nq[:, 2] - 0.76).pow(2).mean()
    loss.backward()

    assert actions.grad is not None
    assert torch.isfinite(actions.grad).all().item()
    grad_norm = float(actions.grad.norm().item())
    print(f"[BPTT 20-step Check] device={device} | loss={loss.item():.4f} | action_grad_norm={grad_norm:.4f}")
    assert grad_norm > 1e-6


if __name__ == "__main__":
    main()
