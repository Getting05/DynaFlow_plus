import numpy as np
import pytest
import torch

from dynaflow_plus.config import SimConfig
from dynaflow_plus.sim.g1_constants import (
    DEFAULT_ROOT_POS,
    DEFAULT_ROOT_QUAT_WXYZ,
    NUM_JOINTS,
    get_joint_specs,
)
from dynaflow_plus.sim.real_env import G1RealEnv


def _run_env_rollout_check(backend: str, device: str) -> None:
    env = G1RealEnv(SimConfig(backend=backend), device=device)
    specs = get_joint_specs()
    q0 = torch.tensor(
        np.concatenate([DEFAULT_ROOT_POS, DEFAULT_ROOT_QUAT_WXYZ, specs["default_joint_pos"]]),
        dtype=torch.float32,
        device=device,
    )
    dq0 = torch.zeros(35, dtype=torch.float32, device=device)

    B, H = 4, 5
    q_b = q0.unsqueeze(0).expand(B, -1).clone()
    dq_b = dq0.unsqueeze(0).expand(B, -1).clone()
    acts = torch.zeros((B, H, NUM_JOINTS), dtype=torch.float32, device=device)

    nq, ndq, trace, kps, covs = env.rollout_chunk_batch(q_b, dq_b, acts)
    assert nq.shape == (B, 36) and ndq.shape == (B, 35)
    assert trace.qpos.shape == (B, H, 36)
    assert trace.body_pos.shape == (B, H, 14, 3)
    assert kps.shape == (B, H, 6, 3)
    assert covs.shape == (B, H, 12, 3)
    assert torch.isfinite(nq).all() and torch.isfinite(trace.torque).all()


def test_real_env_cpu():
    _run_env_rollout_check("cpu", "cpu")


def test_real_env_mujoco_warp_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    try:
        import mujoco_warp  # noqa: F401
    except Exception:
        pytest.skip("mujoco_warp not available")
    _run_env_rollout_check("mujoco_warp", "cuda")
