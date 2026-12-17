"""Differentiable JAX coordinate transforms, heading-frame encoding, and keypoint conditioning."""

from __future__ import annotations

import jax
import jax.numpy as jnp


def q_normalize(q: jnp.ndarray, eps: float = 1e-8) -> jnp.ndarray:
    return q / (jnp.linalg.norm(q, axis=-1, keepdims=True) + eps)


def q_inv(q: jnp.ndarray) -> jnp.ndarray:
    return q * jnp.array([1.0, -1.0, -1.0, -1.0], dtype=q.dtype)


def q_mul(q1: jnp.ndarray, q2: jnp.ndarray) -> jnp.ndarray:
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return jnp.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def quat_to_rotmat(q: jnp.ndarray) -> jnp.ndarray:
    """Quaternion (..., 4) wxyz -> rotation matrix (..., 3, 3) (body->world)."""
    q = q_normalize(q)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    x2, y2, z2 = x * x, y * y, z * z
    wx, wy, wz = w * x, w * y, w * z
    xy, xz, yz = x * y, x * z, y * z
    r0 = jnp.stack([1.0 - 2.0 * (y2 + z2), 2.0 * (xy - wz), 2.0 * (xz + wy)], axis=-1)
    r1 = jnp.stack([2.0 * (xy + wz), 1.0 - 2.0 * (x2 + z2), 2.0 * (yz - wx)], axis=-1)
    r2 = jnp.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (x2 + y2)], axis=-1)
    return jnp.stack([r0, r1, r2], axis=-2)


def rotmat_to_rot6d(R: jnp.ndarray) -> jnp.ndarray:
    """Rotation matrix (..., 3, 3) -> 6D continuous representation (first two columns)."""
    return jnp.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1)


def quat_to_rot6d(q: jnp.ndarray) -> jnp.ndarray:
    return rotmat_to_rot6d(quat_to_rotmat(q))


def yaw_quat(q: jnp.ndarray) -> jnp.ndarray:
    """Extract pure-yaw wxyz quaternion from body->world quaternion q."""
    q = q_normalize(q)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = jnp.arctan2(siny_cosp, cosy_cosp + 1e-8)
    half = 0.5 * yaw
    zeros = jnp.zeros_like(half)
    return jnp.stack([jnp.cos(half), zeros, zeros, jnp.sin(half)], axis=-1)


def rotate_vec_by_mat(R: jnp.ndarray, v: jnp.ndarray) -> jnp.ndarray:
    return jnp.einsum("...ij,...j->...i", R, v, precision=jax.lax.Precision.HIGHEST)


def projected_gravity(quat_wxyz: jnp.ndarray) -> jnp.ndarray:
    """Unit gravity [0, 0, -1] expressed in body frame."""
    R_wb = quat_to_rotmat(quat_wxyz)
    # R_bw @ [0, 0, -1] = -R_bw[:, 2] = -R_wb[2, :]
    return -R_wb[..., 2, :]


def tilt_angle_rad(q1: jnp.ndarray, q2: jnp.ndarray) -> jnp.ndarray:
    """Angle (rad) between the body up-vectors of q1 and q2 (or gravity tilt deviation)."""
    g1 = projected_gravity(q1)
    g2 = projected_gravity(q2)
    cos_a = jnp.clip(jnp.sum(g1 * g2, axis=-1), -1.0 + 1e-6, 1.0 - 1e-6)
    return jnp.arccos(cos_a)


def rotmat_frobenius_sq(R1: jnp.ndarray, R2: jnp.ndarray) -> jnp.ndarray:
    """0.5 * ||R1 - R2||_F^2 = 2(1 - cos theta) ~ theta^2."""
    return 0.5 * jnp.sum((R1 - R2) ** 2, axis=(-2, -1))


def state_to_obs(
    qpos: jnp.ndarray,
    qvel: jnp.ndarray,
    prev_action: jnp.ndarray,
    default_q: jnp.ndarray,
) -> jnp.ndarray:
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

    return jnp.concatenate(
        [
            z,
            g_body,
            v_heading,
            w_local * 0.25,
            q_joints - default_q,
            qd_joints * 0.05,
            prev_action,
        ],
        axis=-1,
    )


def encode_segment(
    qpos_seq: jnp.ndarray,
    qvel_seq: jnp.ndarray,
    anchor_qpos: jnp.ndarray,
) -> jnp.ndarray:
    """Encode a length-H state segment in the anchor's heading frame -> (..., H, 73).

    Layout per step (73 dims):
      [dp_xy_heading(2), p_z(1), rot6d_heading(6), q_joints(29),
       v_heading(3), w_local(3), qd_joints(29)]
    """
    anchor_p = anchor_qpos[..., 0:3]
    anchor_q = anchor_qpos[..., 3:7]
    q_yaw_inv = q_inv(yaw_quat(anchor_q))
    R_yaw_inv = quat_to_rotmat(q_yaw_inv)

    # Expand anchor across H axis (-2)
    anchor_p_xy0 = jnp.stack(
        [anchor_p[..., 0], anchor_p[..., 1], jnp.zeros_like(anchor_p[..., 2])], axis=-1
    )[..., None, :]
    R_yaw_inv_h = R_yaw_inv[..., None, :, :]
    q_yaw_inv_h = jnp.broadcast_to(q_yaw_inv[..., None, :], qpos_seq[..., 3:7].shape)

    dp = rotate_vec_by_mat(R_yaw_inv_h, qpos_seq[..., 0:3] - anchor_p_xy0)
    q_heading = q_mul(q_yaw_inv_h, qpos_seq[..., 3:7])
    rot6d = quat_to_rot6d(q_heading)
    q_joints = qpos_seq[..., 7:36]

    v_heading = rotate_vec_by_mat(R_yaw_inv_h, qvel_seq[..., 0:3])
    w_local = qvel_seq[..., 3:6]
    qd_joints = qvel_seq[..., 6:35]

    return jnp.concatenate([dp, rot6d, q_joints, v_heading, w_local, qd_joints], axis=-1)


def build_keypoint_condition(
    ref_kp_pos: jnp.ndarray,
    ref_kp_vel: jnp.ndarray,
    anchor_qpos: jnp.ndarray,
    mask: jnp.ndarray,
    kp_mean: jnp.ndarray | None = None,
    kp_std: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Build sparse keypoint condition c = (m * y, m) in robot's egocentric heading frame.

    Args:
      ref_kp_pos: (..., K, 3) target keypoint positions (0.14s ahead, world frame)
      ref_kp_vel: (..., K, 3) target keypoint velocities (world frame)
      anchor_qpos: (..., 36) current robot qpos
      mask: (..., K) binary mask in {0, 1}
      kp_mean, kp_std: optional (K, 6) normalization stats

    Returns:
      (..., K * 7) = (..., 42) flattened condition vector.
    """
    anchor_p = anchor_qpos[..., 0:3]
    anchor_q = anchor_qpos[..., 3:7]
    R_yaw_inv = quat_to_rotmat(q_inv(yaw_quat(anchor_q)))

    anchor_p_xy0 = jnp.stack(
        [anchor_p[..., 0], anchor_p[..., 1], jnp.zeros_like(anchor_p[..., 2])], axis=-1
    )[..., None, :]
    R_yaw_inv_k = R_yaw_inv[..., None, :, :]

    rel_pos = rotate_vec_by_mat(R_yaw_inv_k, ref_kp_pos - anchor_p_xy0)
    rel_vel = rotate_vec_by_mat(R_yaw_inv_k, ref_kp_vel)
    y = jnp.concatenate([rel_pos, rel_vel], axis=-1)  # (..., K, 6)

    if kp_mean is not None and kp_std is not None:
        y = (y - kp_mean) / (kp_std + 1e-6)

    m = mask[..., None]  # (..., K, 1)
    y_masked = y * m
    c = jnp.concatenate([y_masked, m], axis=-1)  # (..., K, 7)
    return c.reshape(c.shape[:-2] + (-1,))


def encode_critic_ref_window(
    ref_qpos_win: jnp.ndarray,
    ref_qvel_win: jnp.ndarray,
    curr_qpos: jnp.ndarray,
) -> jnp.ndarray:
    """Compact heading-frame future reference window for V_psi(s_k, S_ref_k).

    Uses [dp(3), rot6d(6), q_joints(29)] = 38 dims per frame, flattened across window.
    """
    seg = encode_segment(ref_qpos_win, ref_qvel_win, curr_qpos)
    compact = seg[..., :38]  # pos(3) + rot6d(6) + q_joints(29)
    return compact.reshape(compact.shape[:-2] + (-1,))
