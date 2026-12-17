"""Per-step tracking & regularization cost l_k and termination/reward helpers."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from dynaflow_plus.config import LossWeightsConfig
from dynaflow_plus.sim.coords import (
    q_inv,
    quat_to_rotmat,
    rotate_vec_by_mat,
    rotmat_frobenius_sq,
    tilt_angle_rad,
    yaw_quat,
)
from dynaflow_plus.sim.mjx_env import G1MJXEnv, StepTrace


class CostBreakdown(NamedTuple):
    total: jnp.ndarray
    base_pos: jnp.ndarray
    base_ori: jnp.ndarray
    joint_pos: jnp.ndarray
    base_linvel: jnp.ndarray
    base_angvel: jnp.ndarray
    joint_vel: jnp.ndarray
    body_pos_local: jnp.ndarray
    body_pos_global: jnp.ndarray
    torque: jnp.ndarray
    foot_slip: jnp.ndarray
    action_smooth: jnp.ndarray
    joint_limit: jnp.ndarray


def compute_step_cost(
    trace: StepTrace,
    prev_action: jnp.ndarray,
    ref_qpos: jnp.ndarray,
    ref_qvel: jnp.ndarray,
    ref_body_pos: jnp.ndarray,
    env: G1MJXEnv,
    w: LossWeightsConfig,
) -> CostBreakdown:
    """Compute per-step cost l_k = ||s_hat - s_ref||_W^2 + l_aux_k (Paper Sec IV-C).

    Works on arbitrary leading batch/time dimensions matching trace.qpos[..., 36].
    """
    qpos = trace.qpos
    qvel = trace.qvel

    # 1. State reconstruction costs
    c_base_pos = jnp.sum((qpos[..., 0:3] - ref_qpos[..., 0:3]) ** 2, axis=-1)

    R_pred = quat_to_rotmat(qpos[..., 3:7])
    R_ref = quat_to_rotmat(ref_qpos[..., 3:7])
    c_base_ori = rotmat_frobenius_sq(R_pred, R_ref)

    c_joint_pos = jnp.sum((qpos[..., 7:36] - ref_qpos[..., 7:36]) ** 2, axis=-1)
    c_base_linvel = jnp.sum((qvel[..., 0:3] - ref_qvel[..., 0:3]) ** 2, axis=-1)
    c_base_angvel = jnp.sum((qvel[..., 3:6] - ref_qvel[..., 3:6]) ** 2, axis=-1)
    c_joint_vel = jnp.sum((qvel[..., 6:35] - ref_qvel[..., 6:35]) ** 2, axis=-1)

    # 2. Auxiliary body-position tracking (global + root-heading-relative)
    body_global_sq = jnp.sum((trace.body_pos - ref_body_pos) ** 2, axis=-1)  # (..., 14)
    c_body_global = jnp.mean(body_global_sq, axis=-1)

    # Pelvis-relative heading-frame body positions (for MPJPE alignment)
    R_yaw_pred_inv = quat_to_rotmat(q_inv(yaw_quat(qpos[..., 3:7])))
    R_yaw_ref_inv = quat_to_rotmat(q_inv(yaw_quat(ref_qpos[..., 3:7])))
    pred_rel = rotate_vec_by_mat(
        R_yaw_pred_inv[..., None, :, :], trace.body_pos - qpos[..., None, 0:3]
    )
    ref_rel = rotate_vec_by_mat(
        R_yaw_ref_inv[..., None, :, :], ref_body_pos - ref_qpos[..., None, 0:3]
    )
    c_body_local = jnp.mean(jnp.sum((pred_rel - ref_rel) ** 2, axis=-1), axis=-1)

    # 3. Torque regularizer (normalized by motor effort limits)
    norm_torque = trace.torque / env.effort_limit
    c_torque = jnp.mean(norm_torque ** 2, axis=-1)

    # 4. Smoothly differentiable foot-slip regularizer
    foot_z = trace.foot_pos[..., 2]  # (..., 2)
    contact_gate = jax.nn.sigmoid((w.foot_contact_height - foot_z) / w.foot_contact_beta)
    foot_xy_vel_sq = jnp.sum(trace.foot_vel[..., :2] ** 2, axis=-1)  # (..., 2)
    c_foot_slip = jnp.sum(contact_gate * foot_xy_vel_sq, axis=-1)

    # 5. Action smoothness
    c_action_smooth = jnp.mean((trace.action - prev_action) ** 2, axis=-1)

    # 6. Soft joint limit penalty
    q_j = qpos[..., 7:36]
    lo_viol = jax.nn.relu(env.soft_joint_lo - q_j)
    hi_viol = jax.nn.relu(q_j - env.soft_joint_hi)
    c_joint_limit = jnp.sum(lo_viol ** 2 + hi_viol ** 2, axis=-1)

    total = (
        w.w_base_pos * c_base_pos
        + w.w_base_ori * c_base_ori
        + w.w_joint_pos * c_joint_pos
        + w.w_base_linvel * c_base_linvel
        + w.w_base_angvel * c_base_angvel
        + w.w_joint_vel * c_joint_vel
        + w.w_body_pos_local * c_body_local
        + w.w_body_pos_global * c_body_global
        + w.w_torque * c_torque
        + w.w_foot_slip * c_foot_slip
        + w.w_action_smooth * c_action_smooth
        + w.w_joint_limit * c_joint_limit
    )

    return CostBreakdown(
        total=total,
        base_pos=c_base_pos,
        base_ori=c_base_ori,
        joint_pos=c_joint_pos,
        base_linvel=c_base_linvel,
        base_angvel=c_base_angvel,
        joint_vel=c_joint_vel,
        body_pos_local=c_body_local,
        body_pos_global=c_body_global,
        torque=c_torque,
        foot_slip=c_foot_slip,
        action_smooth=c_action_smooth,
        joint_limit=c_joint_limit,
    )


def compute_termination(
    qpos: jnp.ndarray,
    ref_qpos: jnp.ndarray,
    height_thresh: float = 0.35,
    tilt_deg_thresh: float = 60.0,
) -> jnp.ndarray:
    """Paper Sec V-B failure criterion: height_err > 0.35m OR tilt > 60 deg OR non-finite."""
    h_err = jnp.abs(qpos[..., 2] - ref_qpos[..., 2])
    t_err = tilt_angle_rad(qpos[..., 3:7], ref_qpos[..., 3:7])
    tilt_rad = jnp.deg2rad(tilt_deg_thresh)
    nonfinite = ~jnp.all(jnp.isfinite(qpos), axis=-1)
    return (h_err > height_thresh) | (t_err > tilt_rad) | nonfinite


def compute_bounded_tracking_reward(
    body_pos: jnp.ndarray,
    ref_body_pos: jnp.ndarray,
    sigma: float = 0.25,
) -> jnp.ndarray:
    """Bounded tracking score r in (0, 1] for ReturnSampler bin difficulty tracking."""
    mse = jnp.mean(jnp.sum((body_pos - ref_body_pos) ** 2, axis=-1), axis=-1)
    return jnp.exp(-mse / (sigma ** 2))
