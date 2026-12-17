import jax
import jax.numpy as jnp
import numpy as np

from dynaflow_plus.sim.coords import (
    build_keypoint_condition,
    encode_segment,
    projected_gravity,
    q_inv,
    q_mul,
    quat_to_rotmat,
    rotate_vec_by_mat,
    tilt_angle_rad,
    yaw_quat,
)


def test_heading_frame_invariance_encode_segment():
    rng = jax.random.PRNGKey(0)
    B, H = 8, 5
    qpos = jnp.zeros((B, H, 36))
    qpos = qpos.at[..., 0:3].set(jax.random.normal(rng, (B, H, 3)))
    qpos = qpos.at[..., 3:7].set(jnp.array([1.0, 0.0, 0.0, 0.0]))
    qpos = qpos.at[..., 7:].set(0.2 * jax.random.normal(jax.random.PRNGKey(1), (B, H, 29)))
    qvel = 0.5 * jax.random.normal(jax.random.PRNGKey(2), (B, H, 35))
    anchor = qpos[:, 0, :]

    enc1 = encode_segment(qpos, qvel, anchor)
    assert enc1.shape == (B, H, 73)

    # Apply arbitrary horizontal translation + yaw rotation to both segment and anchor
    shift = jnp.array([3.5, -2.1, 0.0])
    yaw = 1.23
    q_yaw = jnp.array([jnp.cos(yaw / 2), 0.0, 0.0, jnp.sin(yaw / 2)])
    R_yaw = quat_to_rotmat(q_yaw)

    qpos2 = qpos.at[..., 0:3].set(rotate_vec_by_mat(R_yaw, qpos[..., 0:3]) + shift)
    qpos2 = qpos2.at[..., 3:7].set(q_mul(q_yaw, qpos[..., 3:7]))
    qvel2 = qvel.at[..., 0:3].set(rotate_vec_by_mat(R_yaw, qvel[..., 0:3]))
    anchor2 = qpos2[:, 0, :]

    enc2 = encode_segment(qpos2, qvel2, anchor2)
    np.testing.assert_allclose(np.asarray(enc1), np.asarray(enc2), atol=1e-4)


def test_keypoint_masking_invariance():
    B, K = 4, 6
    anchor = jnp.zeros((B, 36)).at[:, 3].set(1.0)
    kp_pos = jax.random.normal(jax.random.PRNGKey(0), (B, K, 3))
    kp_vel = jax.random.normal(jax.random.PRNGKey(1), (B, K, 3))
    mask = jnp.array([[1, 0, 1, 0, 0, 1]] * B, dtype=jnp.float32)

    c1 = build_keypoint_condition(kp_pos, kp_vel, anchor, mask)
    # Perturb ONLY masked-out keypoints (indices 1, 3, 4) -> output must be identical
    kp_pos2 = kp_pos.at[:, [1, 3, 4], :].add(100.0)
    kp_vel2 = kp_vel.at[:, [1, 3, 4], :].add(-50.0)
    c2 = build_keypoint_condition(kp_pos2, kp_vel2, anchor, mask)
    np.testing.assert_allclose(np.asarray(c1), np.asarray(c2), atol=1e-6)
    assert c1.shape == (B, 42)


def test_projected_gravity_and_tilt():
    q_up = jnp.array([1.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(np.asarray(projected_gravity(q_up)), [0.0, 0.0, -1.0], atol=1e-6)
    # 90 deg pitch about y
    q_90 = jnp.array([np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0])
    ang = float(tilt_angle_rad(q_up, q_90))
    assert abs(ang - np.pi / 2) < 1e-4
