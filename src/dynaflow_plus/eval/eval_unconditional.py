"""Unconditional motion generation evaluation (Paper Sec V-C & Fig. 2).

Runs rollouts from standing pose with m=0, t0=0 across Euler steps 1..5 under
nominal and perturbed (3 m/s horizontal pelvis push at t=4s) conditions,
computing Survival Rate, Coverage, and Density [Naeem et al., ICML 2020].
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial import cKDTree

from dynaflow_plus.data.motion_lib import MotionLibJAX
from dynaflow_plus.inference.controller import UnifiedController
from dynaflow_plus.sim.coords import projected_gravity, q_inv, quat_to_rotmat, rotate_vec_by_mat, yaw_quat
from dynaflow_plus.sim.g1_constants import (
    DEFAULT_ROOT_POS,
    DEFAULT_ROOT_QUAT_WXYZ,
    NUM_JOINTS,
    get_joint_specs,
)
from dynaflow_plus.sim.mjx_env import G1MJXEnv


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
    # k+1 because the nearest neighbor of a real point in real_features is itself (dist=0)
    real_dists, _ = tree_real.query(real_features, k=nearest_k + 1, workers=-1)
    radii = real_dists[:, -1]  # (N_real,)

    # Distance from each fake point to nearest real points
    tree_fake = cKDTree(fake_features)
    # Coverage: fraction of real points whose nearest fake point lies within its k-NN ball
    nearest_fake_dist, _ = tree_fake.query(real_features, k=1, workers=-1)
    coverage = float(np.mean(nearest_fake_dist < radii))

    # Density: (1 / (k * N_fake)) * sum_{j in fake} #{i in real : ||fake_j - real_i|| < radii_i}
    # Equivalent to summing #{j in fake : ||fake_j - real_i|| < radii_i} over all i in real!
    counts = tree_fake.query_ball_point(real_features, r=radii, return_length=True, workers=-1)
    density = float(np.sum(counts) / (nearest_k * len(fake_features)))
    return coverage, density


def _bodies_to_heading_features(qpos: np.ndarray, cov_body_pos: np.ndarray) -> np.ndarray:
    """12 body positions expressed in pelvis heading frame -> (N, 36)."""
    q_j = jnp.asarray(qpos)
    b_j = jnp.asarray(cov_body_pos)
    R_inv = quat_to_rotmat(q_inv(yaw_quat(q_j[:, 3:7])))
    p_xy0 = jnp.stack([q_j[:, 0], q_j[:, 1], jnp.zeros_like(q_j[:, 2])], axis=-1)[:, None, :]
    rel = rotate_vec_by_mat(R_inv[:, None, :, :], b_j - p_xy0)
    return np.asarray(rel).reshape(len(qpos), -1)


def evaluate_unconditional(
    controller: UnifiedController,
    env: G1MJXEnv,
    ref_lib: MotionLibJAX,
    num_euler_steps: int = 3,
    n_rollouts: int = 128,
    duration_s: float = 20.0,
    perturb_vel: float = 0.0,
    perturb_time_s: float = 4.0,
    batch_size: int = 128,
    seed: int = 0,
) -> dict[str, float]:
    """Run unconditional rollouts (m=0, t0=0) and compute Survival, Coverage, Density."""
    H = controller.H
    total_steps = int(round(duration_s / env.control_dt))
    perturb_step = int(round(perturb_time_s / env.control_dt))
    specs = get_joint_specs()
    q0_stand = np.concatenate([DEFAULT_ROOT_POS, DEFAULT_ROOT_QUAT_WXYZ, specs["default_joint_pos"]]).astype(np.float32)
    dq0_stand = np.zeros(env.mj_model.nv, dtype=np.float32)

    zero_kp = jnp.zeros((1, 6, 3), dtype=jnp.float32)
    zero_mask = jnp.zeros((1, 6), dtype=jnp.float32)

    @jax.jit
    def rollout_chunk_uncond(qpos, qvel, prev_act, rng):
        B = qpos.shape[0]
        kp_p = jnp.broadcast_to(zero_kp, (B, 6, 3))
        kp_v = jnp.broadcast_to(zero_kp, (B, 6, 3))
        mask_b = jnp.broadcast_to(zero_mask, (B, 6))
        actions = controller.predict_chunk(
            qpos, qvel, prev_act, None, None, kp_p, kp_v, mask_b, 0.0, num_euler_steps, rng
        )
        init_data = jax.vmap(env.make_data)(qpos, qvel)

        def step_cov(d, a):
            d_n, tr = env.control_step(d, a)
            return d_n, (tr.qpos, d_n.xpos[env.coverage_body_ids])

        def roll_one(d0, a_seq):
            d_end, (qs, covs) = jax.lax.scan(step_cov, d0, a_seq)
            return d_end, qs, covs

        final_data, qs, covs = jax.vmap(roll_one)(init_data, actions)
        g_z = projected_gravity(qs[..., 3:7])[..., 2]  # -1 when upright, -cos(60deg) = -0.5
        fallen = (qs[..., 2] < 0.40) | (g_z > -0.5) | (~jnp.all(jnp.isfinite(qs), axis=-1))
        return final_data.qpos, final_data.qvel, actions[:, -1, :], qs, covs, fallen

    rng = jax.random.PRNGKey(seed)
    np_rng = np.random.default_rng(seed)

    survived_all = []
    gen_feats_list = []

    for b0 in range(0, n_rollouts, batch_size):
        B = min(batch_size, n_rollouts - b0)
        qpos = np.broadcast_to(q0_stand[None, :], (B, 36)).copy()
        qvel = np.broadcast_to(dq0_stand[None, :], (B, 35)).copy()
        prev_act = np.zeros((B, NUM_JOINTS), dtype=np.float32)
        alive = np.ones(B, dtype=bool)

        for step_t in range(0, total_steps, H):
            if perturb_vel > 0.0 and step_t <= perturb_step < step_t + H:
                angles = np_rng.uniform(0.0, 2.0 * np.pi, size=B)
                qvel[:, 0] += (perturb_vel * np.cos(angles)).astype(np.float32)
                qvel[:, 1] += (perturb_vel * np.sin(angles)).astype(np.float32)

            rng, k = jax.random.split(rng)
            nq, ndq, npa, qs, covs, fallen = rollout_chunk_uncond(
                jnp.asarray(qpos), jnp.asarray(qvel), jnp.asarray(prev_act), k
            )
            nq, ndq, npa, qs, covs, fallen = jax.device_get((nq, ndq, npa, qs, covs, fallen))

            alive &= ~fallen.any(axis=1)
            # Collect surviving poses (subsample every 2nd step for speed/diversity)
            if np.any(alive):
                qs_alive = qs[alive][:, ::2].reshape(-1, 36)
                cov_alive = covs[alive][:, ::2].reshape(-1, 12, 3)
                gen_feats_list.append(_bodies_to_heading_features(qs_alive, cov_alive))

            qpos, qvel, prev_act = np.array(nq, copy=True), np.array(ndq, copy=True), np.array(npa, copy=True)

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
    # Reference dataset features (subsample up to 100k)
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
