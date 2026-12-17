"""Differentiable PyTorch coordinate transforms, heading-frame encoding, and keypoint conditioning."""

from __future__ import annotations

import math

import torch


def q_normalize(q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return q / (torch.linalg.norm(q, dim=-1, keepdim=True) + eps)


def q_inv(q: torch.Tensor) -> torch.Tensor:
    sign = q.new_tensor([1.0, -1.0, -1.0, -1.0])
    return q * sign


def q_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    q1, q2 = torch.broadcast_tensors(q1, q2)
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def quat_apply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vector(s) v by unit wxyz quaternion(s) q (body -> world)."""
    q = q_normalize(q)
    xyz = q[..., 1:4]
    w = q[..., 0:1]
    xyz_b, v_b = torch.broadcast_tensors(xyz, v)
    t = 2.0 * torch.cross(xyz_b, v_b, dim=-1)
    return v_b + w * t + torch.cross(xyz_b, t, dim=-1)


def quat_apply_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vector(s) v by q^{-1} (world -> body)."""
    return quat_apply(q_inv(q), v)


def quat_integrate(q: torch.Tensor, ang_vel_world: torch.Tensor, dt: float) -> torch.Tensor:
    """Integrate orientation q by world-frame angular velocity over dt (Taylor-safe at w=0)."""
    w_dt = ang_vel_world * dt
    theta_sq = (w_dt * w_dt).sum(dim=-1, keepdim=True)
    theta = torch.sqrt(theta_sq + 1e-12)
    half_theta = 0.5 * theta
    cos_h = torch.cos(half_theta)
    # torch.sinc(x) = sin(pi * x) / (pi * x), so 0.5 * sinc(half_theta / pi) = sin(theta/2) / theta
    sinc_h = 0.5 * torch.sinc(half_theta / math.pi)
    dq = torch.cat([cos_h, sinc_h * w_dt], dim=-1)
    return q_normalize(q_mul(dq, q))


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """Quaternion (..., 4) wxyz -> rotation matrix (..., 3, 3) (body->world)."""
    q = q_normalize(q)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    x2, y2, z2 = x * x, y * y, z * z
    wx, wy, wz = w * x, w * y, w * z
    xy, xz, yz = x * y, x * z, y * z
    r0 = torch.stack([1.0 - 2.0 * (y2 + z2), 2.0 * (xy - wz), 2.0 * (xz + wy)], dim=-1)
    r1 = torch.stack([2.0 * (xy + wz), 1.0 - 2.0 * (x2 + z2), 2.0 * (yz - wx)], dim=-1)
    r2 = torch.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (x2 + y2)], dim=-1)
    return torch.stack([r0, r1, r2], dim=-2)


def rotmat_to_rot6d(R: torch.Tensor) -> torch.Tensor:
    """Rotation matrix (..., 3, 3) -> 6D continuous representation (first two columns)."""
    return torch.cat([R[..., :, 0], R[..., :, 1]], dim=-1)


def quat_to_rot6d(q: torch.Tensor) -> torch.Tensor:
    return rotmat_to_rot6d(quat_to_rotmat(q))


def yaw_quat(q: torch.Tensor) -> torch.Tensor:
    """Extract pure-yaw wxyz quaternion from body->world quaternion q."""
    q = q_normalize(q)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = torch.atan2(siny_cosp, cosy_cosp + 1e-8)
    half = 0.5 * yaw
    zeros = torch.zeros_like(half)
    return torch.stack([torch.cos(half), zeros, zeros, torch.sin(half)], dim=-1)


def rotate_vec_by_mat(R: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return torch.einsum("...ij,...j->...i", R, v)


def projected_gravity(quat_wxyz: torch.Tensor) -> torch.Tensor:
    """Unit gravity [0, 0, -1] expressed in body frame."""
    R_wb = quat_to_rotmat(quat_wxyz)
    return -R_wb[..., 2, :]


def tilt_angle_rad(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Angle (rad) between the body up-vectors of q1 and q2."""
    g1 = projected_gravity(q1)
    g2 = projected_gravity(q2)
    cos_a = torch.clamp(torch.sum(g1 * g2, dim=-1), -1.0 + 1e-6, 1.0 - 1e-6)
    return torch.acos(cos_a)


def rotmat_frobenius_sq(R1: torch.Tensor, R2: torch.Tensor) -> torch.Tensor:
    """0.5 * ||R1 - R2||_F^2 = 2(1 - cos theta) ~ theta^2."""
    return 0.5 * torch.sum((R1 - R2) ** 2, dim=(-2, -1))


def state_to_obs(
    qpos: torch.Tensor,
    qvel: torch.Tensor,
    prev_action: torch.Tensor,
    default_q: torch.Tensor,
) -> torch.Tensor:
    """Proprioceptive policy observation o(s) of dimension 97."""
    z = qpos[..., 2:3]
    quat = qpos[..., 3:7]
    q_joints = qpos[..., 7:36]
    v_world = qvel[..., 0:3]
    w_local = qvel[..., 3:6]
    qd_joints = qvel[..., 6:35]

    R_yaw_inv = quat_to_rotmat(q_inv(yaw_quat(quat)))
    g_body = projected_gravity(quat)
    v_heading = rotate_vec_by_mat(R_yaw_inv, v_world)

    return torch.cat(
        [
            z,
            g_body,
            v_heading,
            w_local * 0.25,
            q_joints - default_q,
            qd_joints * 0.05,
            prev_action,
        ],
        dim=-1,
    )


def encode_segment(
    qpos_seq: torch.Tensor,
    qvel_seq: torch.Tensor,
    anchor_qpos: torch.Tensor,
) -> torch.Tensor:
    """Encode a length-H state segment in the anchor's heading frame -> (..., H, 73).

    Layout per step (73 dims):
      [dp_xy_heading(2), p_z(1), rot6d_heading(6), q_joints(29),
       v_heading(3), w_local(3), qd_joints(29)]
    """
    anchor_p = anchor_qpos[..., 0:3]
    anchor_q = anchor_qpos[..., 3:7]
    q_yaw_inv = q_inv(yaw_quat(anchor_q))
    R_yaw_inv = quat_to_rotmat(q_yaw_inv)

    anchor_p_xy0 = torch.stack(
        [anchor_p[..., 0], anchor_p[..., 1], torch.zeros_like(anchor_p[..., 2])], dim=-1
    ).unsqueeze(-2)
    R_yaw_inv_h = R_yaw_inv.unsqueeze(-3)
    q_yaw_inv_h = q_yaw_inv.unsqueeze(-2).expand_as(qpos_seq[..., 3:7])

    dp = rotate_vec_by_mat(R_yaw_inv_h, qpos_seq[..., 0:3] - anchor_p_xy0)
    q_heading = q_mul(q_yaw_inv_h, qpos_seq[..., 3:7])
    rot6d = quat_to_rot6d(q_heading)
    q_joints = qpos_seq[..., 7:36]

    v_heading = rotate_vec_by_mat(R_yaw_inv_h, qvel_seq[..., 0:3])
    w_local = qvel_seq[..., 3:6]
    qd_joints = qvel_seq[..., 6:35]

    return torch.cat([dp, rot6d, q_joints, v_heading, w_local, qd_joints], dim=-1)


def build_keypoint_condition(
    ref_kp_pos: torch.Tensor,
    ref_kp_vel: torch.Tensor,
    anchor_qpos: torch.Tensor,
    mask: torch.Tensor,
    kp_mean: torch.Tensor | None = None,
    kp_std: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build sparse keypoint condition c = (m * y, m) in robot's egocentric heading frame.

    Returns:
      (..., K * 7) = (..., 42) flattened condition vector.
    """
    anchor_p = anchor_qpos[..., 0:3]
    anchor_q = anchor_qpos[..., 3:7]
    R_yaw_inv = quat_to_rotmat(q_inv(yaw_quat(anchor_q)))

    anchor_p_xy0 = torch.stack(
        [anchor_p[..., 0], anchor_p[..., 1], torch.zeros_like(anchor_p[..., 2])], dim=-1
    ).unsqueeze(-2)
    R_yaw_inv_k = R_yaw_inv.unsqueeze(-3)

    rel_pos = rotate_vec_by_mat(R_yaw_inv_k, ref_kp_pos - anchor_p_xy0)
    rel_vel = rotate_vec_by_mat(R_yaw_inv_k, ref_kp_vel)
    y = torch.cat([rel_pos, rel_vel], dim=-1)  # (..., K, 6)

    if kp_mean is not None and kp_std is not None:
        y = (y - kp_mean) / (kp_std + 1e-6)

    m = mask.unsqueeze(-1)  # (..., K, 1)
    y_masked = y * m
    c = torch.cat([y_masked, m], dim=-1)  # (..., K, 7)
    return c.reshape(*c.shape[:-2], -1)


def encode_critic_ref_window(
    ref_qpos_win: torch.Tensor,
    ref_qvel_win: torch.Tensor,
    curr_qpos: torch.Tensor,
) -> torch.Tensor:
    """Compact heading-frame future reference window for V_psi(s_k, S_ref_k).

    Uses [dp(3), rot6d(6), q_joints(29)] = 38 dims per frame, flattened across window.
    """
    seg = encode_segment(ref_qpos_win, ref_qvel_win, curr_qpos)
    compact = seg[..., :38]
    return compact.reshape(*compact.shape[:-2], -1)
