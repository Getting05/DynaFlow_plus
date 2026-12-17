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


def test_torch_fk_matches_mujoco_and_differentiable():
    env = G1RealEnv(SimConfig(backend="cpu"), device="cpu")
    specs = get_joint_specs()
    rng = np.random.default_rng(7)

    B = 6
    q_batch = np.zeros((B, 36), dtype=np.float32)
    mj_body = np.zeros((B, len(env.tracked_body_ids_np), 3), dtype=np.float32)
    mj_foot = np.zeros((B, len(env.foot_site_ids_np), 3), dtype=np.float32)
    mj_kp = np.zeros((B, len(env.kp_site_ids_np), 3), dtype=np.float32)
    mj_cov = np.zeros((B, len(env.coverage_body_ids_np), 3), dtype=np.float32)

    mj_data = mujoco.MjData(env.mj_model)
    for i in range(B):
        q = np.concatenate([DEFAULT_ROOT_POS, DEFAULT_ROOT_QUAT_WXYZ, specs["default_joint_pos"]]).astype(np.float32)
        q[:3] += rng.normal(0.0, 0.3, size=3).astype(np.float32)
        quat = rng.normal(0.0, 1.0, size=4).astype(np.float32)
        quat /= np.linalg.norm(quat)
        q[3:7] = quat
        q[7:] += rng.uniform(-0.3, 0.3, size=NUM_JOINTS).astype(np.float32)
        q_batch[i] = q

        mj_data.qpos[:] = q
        mujoco.mj_kinematics(env.mj_model, mj_data)
        mj_body[i] = mj_data.xpos[env.tracked_body_ids_np]
        mj_foot[i] = mj_data.site_xpos[env.foot_site_ids_np]
        mj_kp[i] = mj_data.site_xpos[env.kp_site_ids_np]
        mj_cov[i] = mj_data.xpos[env.coverage_body_ids_np]

    q_t = torch.from_numpy(q_batch).requires_grad_(True)
    body_t, foot_t, kp_t, cov_t = env.fk(q_t)

    assert np.max(np.abs(body_t.detach().numpy() - mj_body)) < 1e-5
    assert np.max(np.abs(foot_t.detach().numpy() - mj_foot)) < 1e-5
    assert np.max(np.abs(kp_t.detach().numpy() - mj_kp)) < 1e-5
    assert np.max(np.abs(cov_t.detach().numpy() - mj_cov)) < 1e-5

    loss = body_t.pow(2).sum() + foot_t.pow(2).sum()
    loss.backward()
    assert q_t.grad is not None
    assert torch.isfinite(q_t.grad).all()
    assert float(q_t.grad.norm().item()) > 1e-3
