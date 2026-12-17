"""Unconditional motion generation evaluation (Paper Sec V-C & Fig. 2)."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
import torch

from dynaflow_plus.data.motion_lib import MotionLibTorch
from dynaflow_plus.inference.controller import UnifiedController
from dynaflow_plus.sim.coords import projected_gravity, q_inv, quat_to_rotmat, rotate_vec_by_mat, yaw_quat
from dynaflow_plus.sim.g1_constants import (
    DEFAULT_ROOT_POS,
    DEFAULT_ROOT_QUAT_WXYZ,
    NUM_JOINTS,
    get_joint_specs,
)
from dynaflow_plus.sim.real_env import G1RealEnv


def compute_coverage_and_density(
    real_features: np.ndarray,
    fake_features: np.ndarray,
    nearest_k: int = 5,
    max_samples: int = 100000,
    seed: int = 0,
) -> tuple[float, float]:
    """Naeem et al. (ICML 2020) Coverage & Density metrics using k-NN manifolds."""
    rng = np.random.default_rng(seed)
    if len(real_features) > max_samples:
        real_features = real_features[rng.choice(len(real_features), max_samples, replace=False)]
    if len(fake_features) > max_samples:
        fake_features = fake_features[rng.choice(len(fake_features), max_samples, replace=False)]

    tree_real = cKDTree(real_features)
    real_dists, _ = tree_real.query(real_features, k=nearest_k + 1, workers=-1)
    radii = real_dists[:, -1]

    tree_fake = cKDTree(fake_features)
    nearest_fake_dist, _ = tree_fake.query(real_features, k=1, workers=-1)
    coverage = float(np.mean(nearest_fake_dist < radii))

    counts = tree_fake.query_ball_point(real_features, r=radii, return_length=True, workers=-1)
    density = float(np.sum(counts) / (nearest_k * len(fake_features)))
    return coverage, density


def _bodies_to_heading_features(qpos: np.ndarray, cov_body_pos: np.ndarray) -> np.ndarray:
    """12 body positions expressed in pelvis heading frame -> (N, 36)."""
    with torch.no_grad():
        q_t = torch.from_numpy(qpos)
        b_t = torch.from_numpy(cov_body_pos)
        R_inv = quat_to_rotmat(q_inv(yaw_quat(q_t[:, 3:7])))
        p_xy0 = torch.stack([q_t[:, 0], q_t[:, 1], torch.zeros_like(q_t[:, 2])], dim=-1).unsqueeze(1)
        rel = rotate_vec_by_mat(R_inv.unsqueeze(1), b_t - p_xy0)
        return rel.numpy().reshape(len(qpos), -1)


@torch.no_grad()
def evaluate_unconditional(
    controller: UnifiedController,
    env: G1RealEnv,
    ref_lib: MotionLibTorch,
    num_euler_steps: int = 3,
    n_rollouts: int = 128,
    duration_s: float = 20.0,
    perturb_vel: float = 0.0,
    perturb_time_s: float = 4.0,
    batch_size: int = 128,
    seed: int = 0,
) -> dict[str, float]:
    """Run unconditional rollouts (m=0, t0=0) and compute Survival, Coverage, Density."""
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)
    device = env.device
    H = controller.H
    total_steps = int(round(duration_s / env.control_dt))
    perturb_step = int(round(perturb_time_s / env.control_dt))
    specs = get_joint_specs()
    q0_stand = np.concatenate([DEFAULT_ROOT_POS, DEFAULT_ROOT_QUAT_WXYZ, specs["default_joint_pos"]]).astype(np.float32)
    dq0_stand = np.zeros(env.mj_model.nv, dtype=np.float32)

    survived_all = []
    gen_feats_list = []

    for b0 in range(0, n_rollouts, batch_size):
        B = min(batch_size, n_rollouts - b0)
        q_init = torch.from_numpy(np.broadcast_to(q0_stand[None, :], (B, 36)).copy()).to(device)
        dq_init = torch.from_numpy(np.broadcast_to(dq0_stand[None, :], (B, 35)).copy()).to(device)
        prev_act = torch.zeros((B, NUM_JOINTS), dtype=torch.float32, device=device)
        alive = np.ones(B, dtype=bool)

        env.init_batch(B)
        env.reset_batch(q_init, dq_init)

        kp_p = torch.zeros((B, 6, 3), dtype=torch.float32, device=device)
        kp_v = torch.zeros((B, 6, 3), dtype=torch.float32, device=device)
        mask_b = torch.zeros((B, 6), dtype=torch.float32, device=device)

        for step_t in range(0, total_steps, H):
            q_cur, dq_cur = env.get_batch_state()
            if perturb_vel > 0.0 and step_t <= perturb_step < step_t + H:
                angles = np_rng.uniform(0.0, 2.0 * np.pi, size=B)
                dv = torch.zeros((B, 2), dtype=torch.float32, device=device)
                dv[:, 0] = torch.from_numpy((perturb_vel * np.cos(angles)).astype(np.float32)).to(device)
                dv[:, 1] = torch.from_numpy((perturb_vel * np.sin(angles)).astype(np.float32)).to(device)
                dq_cur[:, :2] += dv
                env.reset_batch(q_cur, dq_cur)

            actions = controller.predict_chunk(
                q_cur, dq_cur, prev_act, None, None, kp_p, kp_v, mask_b, 0.0, num_euler_steps
            )
            q_list, cov_list = [], []
            for h in range(H):
                tr = env.step_batch(actions[:, h])
                _, cov_h = env.get_batch_sites_and_cov()
                q_list.append(tr.qpos)
                cov_list.append(cov_h)

            pred_qs = torch.stack(q_list, dim=1)
            covs = torch.stack(cov_list, dim=1)
            g_z = projected_gravity(pred_qs[..., 3:7])[..., 2]
            fallen = (
                (pred_qs[..., 2] < 0.40)
                | (g_z > -0.5)
                | (~torch.all(torch.isfinite(pred_qs), dim=-1))
            )

            fallen_np = fallen.cpu().numpy()
            alive &= ~fallen_np.any(axis=1)

            if np.any(alive):
                qs_alive = pred_qs[alive][:, ::2].reshape(-1, 36).cpu().numpy()
                cov_alive = covs[alive][:, ::2].reshape(-1, 12, 3).cpu().numpy()
                gen_feats_list.append(_bodies_to_heading_features(qs_alive, cov_alive))

            prev_act = actions[:, -1, :]

        survived_all.append(alive)

    survival_rate = 100.0 * float(np.mean(np.concatenate(survived_all)))
    if len(gen_feats_list) == 0:
        return {
            "euler_steps": float(num_euler_steps),
            "perturb_vel": float(perturb_vel),
            "survival_pct": survival_rate,
            "coverage": 0.0,
            "density": 0.0,
        }

    fake_feats = np.concatenate(gen_feats_list, axis=0)
    n_ref = min(100000, ref_lib.num_frames)
    ref_idx = np_rng.choice(ref_lib.num_frames, size=n_ref, replace=False)
    real_feats = _bodies_to_heading_features(ref_lib.qpos_np[ref_idx], ref_lib.cov_pos_np[ref_idx])

    cov, dens = compute_coverage_and_density(real_feats, fake_feats, nearest_k=5, max_samples=100000, seed=seed)
    return {
        "euler_steps": float(num_euler_steps),
        "perturb_vel": float(perturb_vel),
        "survival_pct": survival_rate,
        "coverage": cov,
        "density": dens,
    }
