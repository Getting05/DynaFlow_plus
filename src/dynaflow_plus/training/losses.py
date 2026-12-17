"""Per-step tracking & regularization cost l_k and termination/reward helpers in PyTorch."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F

from dynaflow_plus.config import LossWeightsConfig
from dynaflow_plus.sim.coords import (
    q_inv,
    quat_to_rotmat,
    rotate_vec_by_mat,
    rotmat_frobenius_sq,
    tilt_angle_rad,
    yaw_quat,
)
from dynaflow_plus.sim.real_env import StepTrace


class CostBreakdown(NamedTuple):
    total: torch.Tensor
    base_pos: torch.Tensor
    base_ori: torch.Tensor
    joint_pos: torch.Tensor
    base_linvel: torch.Tensor
    base_angvel: torch.Tensor
    joint_vel: torch.Tensor
    body_pos_local: torch.Tensor
    body_pos_global: torch.Tensor
    torque: torch.Tensor
    foot_slip: torch.Tensor
    action_smooth: torch.Tensor
    joint_limit: torch.Tensor


def compute_step_cost(
    trace: StepTrace,
    prev_action: torch.Tensor,
    ref_qpos: torch.Tensor,
    ref_qvel: torch.Tensor,
    ref_body_pos: torch.Tensor,
    effort_limit: torch.Tensor,
    soft_joint_lo: torch.Tensor,
    soft_joint_hi: torch.Tensor,
    w: LossWeightsConfig,
) -> CostBreakdown:
    """Compute per-step cost l_k = ||s_hat - s_ref||_W^2 + l_aux_k (Paper Sec IV-C)."""
    qpos = trace.qpos
    qvel = trace.qvel

    c_base_pos = torch.sum((qpos[..., 0:3] - ref_qpos[..., 0:3]) ** 2, dim=-1)

    R_pred = quat_to_rotmat(qpos[..., 3:7])
    R_ref = quat_to_rotmat(ref_qpos[..., 3:7])
    c_base_ori = rotmat_frobenius_sq(R_pred, R_ref)

    c_joint_pos = torch.sum((qpos[..., 7:36] - ref_qpos[..., 7:36]) ** 2, dim=-1)
    c_base_linvel = torch.sum((qvel[..., 0:3] - ref_qvel[..., 0:3]) ** 2, dim=-1)
    c_base_angvel = torch.sum((qvel[..., 3:6] - ref_qvel[..., 3:6]) ** 2, dim=-1)
    c_joint_vel = torch.sum((qvel[..., 6:35] - ref_qvel[..., 6:35]) ** 2, dim=-1)

    body_global_sq = torch.sum((trace.body_pos - ref_body_pos) ** 2, dim=-1)
    c_body_global = torch.mean(body_global_sq, dim=-1)

    R_yaw_pred_inv = quat_to_rotmat(q_inv(yaw_quat(qpos[..., 3:7])))
    R_yaw_ref_inv = quat_to_rotmat(q_inv(yaw_quat(ref_qpos[..., 3:7])))
    pred_rel = rotate_vec_by_mat(
        R_yaw_pred_inv.unsqueeze(-3), trace.body_pos - qpos[..., 0:3].unsqueeze(-2)
    )
    ref_rel = rotate_vec_by_mat(
        R_yaw_ref_inv.unsqueeze(-3), ref_body_pos - ref_qpos[..., 0:3].unsqueeze(-2)
    )
    c_body_local = torch.mean(torch.sum((pred_rel - ref_rel) ** 2, dim=-1), dim=-1)

    norm_torque = trace.torque / effort_limit
    c_torque = torch.mean(norm_torque ** 2, dim=-1)

    foot_z = trace.foot_pos[..., 2]
    contact_gate = torch.sigmoid((w.foot_contact_height - foot_z) / w.foot_contact_beta)
    foot_xy_vel_sq = torch.sum(trace.foot_vel[..., :2] ** 2, dim=-1)
    c_foot_slip = torch.sum(contact_gate * foot_xy_vel_sq, dim=-1)

    c_action_smooth = torch.mean((trace.action - prev_action) ** 2, dim=-1)

    q_j = qpos[..., 7:36]
    lo_viol = F.relu(soft_joint_lo - q_j)
    hi_viol = F.relu(q_j - soft_joint_hi)
    c_joint_limit = torch.sum(lo_viol ** 2 + hi_viol ** 2, dim=-1)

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
    qpos: torch.Tensor,
    ref_qpos: torch.Tensor,
    height_thresh: float = 0.35,
    tilt_deg_thresh: float = 60.0,
) -> torch.Tensor:
    """Paper Sec V-B failure criterion: height_err > 0.35m OR tilt > 60 deg OR non-finite."""
    h_err = torch.abs(qpos[..., 2] - ref_qpos[..., 2])
    t_err = tilt_angle_rad(qpos[..., 3:7], ref_qpos[..., 3:7])
    tilt_rad = torch.deg2rad(qpos.new_tensor(tilt_deg_thresh))
    nonfinite = ~torch.all(torch.isfinite(qpos), dim=-1)
    return (h_err > height_thresh) | (t_err > tilt_rad) | nonfinite


def compute_bounded_tracking_reward(
    body_pos: torch.Tensor,
    ref_body_pos: torch.Tensor,
    sigma: float = 0.25,
) -> torch.Tensor:
    """Bounded tracking score r in (0, 1] for ReturnSampler bin difficulty tracking."""
    mse = torch.mean(torch.sum((body_pos - ref_body_pos) ** 2, dim=-1), dim=-1)
    return torch.exp(-mse / (sigma ** 2))
