import numpy as np
import torch

from dynaflow_plus.sim.coords import (
    build_keypoint_condition,
    encode_segment,
    projected_gravity,
    q_mul,
    quat_integrate,
    quat_to_rotmat,
    rotate_vec_by_mat,
    tilt_angle_rad,
)


def test_heading_frame_invariance_encode_segment():
    torch.manual_seed(0)
    B, H = 8, 5
    qpos = torch.zeros((B, H, 36))
    qpos[..., 0:3] = torch.randn((B, H, 3))
    qpos[..., 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    qpos[..., 7:] = 0.2 * torch.randn((B, H, 29))
    qvel = 0.5 * torch.randn((B, H, 35))
    anchor = qpos[:, 0, :]

    enc1 = encode_segment(qpos, qvel, anchor)
    assert enc1.shape == (B, H, 73)

    shift = torch.tensor([3.5, -2.1, 0.0])
    yaw = 1.23
    q_yaw = torch.tensor([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)], dtype=torch.float32)
    R_yaw = quat_to_rotmat(q_yaw)

    qpos2 = qpos.clone()
    qpos2[..., 0:3] = rotate_vec_by_mat(R_yaw, qpos[..., 0:3]) + shift
    qpos2[..., 3:7] = q_mul(q_yaw.view(1, 1, 4).expand_as(qpos[..., 3:7]), qpos[..., 3:7])
    qvel2 = qvel.clone()
    qvel2[..., 0:3] = rotate_vec_by_mat(R_yaw, qvel[..., 0:3])
    anchor2 = qpos2[:, 0, :]

    enc2 = encode_segment(qpos2, qvel2, anchor2)
    np.testing.assert_allclose(enc1.numpy(), enc2.numpy(), atol=1e-4)


def test_keypoint_masking_invariance():
    torch.manual_seed(1)
    B, K = 4, 6
    anchor = torch.zeros((B, 36))
    anchor[:, 3] = 1.0
    kp_pos = torch.randn((B, K, 3))
    kp_vel = torch.randn((B, K, 3))
    mask = torch.tensor([[1, 0, 1, 0, 0, 1]] * B, dtype=torch.float32)

    c1 = build_keypoint_condition(kp_pos, kp_vel, anchor, mask)
    kp_pos2 = kp_pos.clone()
    kp_vel2 = kp_vel.clone()
    kp_pos2[:, [1, 3, 4], :] += 100.0
    kp_vel2[:, [1, 3, 4], :] -= 50.0
    c2 = build_keypoint_condition(kp_pos2, kp_vel2, anchor, mask)
    np.testing.assert_allclose(c1.numpy(), c2.numpy(), atol=1e-6)
    assert c1.shape == (B, 42)


def test_projected_gravity_and_tilt():
    q_up = torch.tensor([1.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(projected_gravity(q_up).numpy(), [0.0, 0.0, -1.0], atol=1e-6)
    q_90 = torch.tensor([np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0], dtype=torch.float32)
    ang = float(tilt_angle_rad(q_up, q_90).item())
    assert abs(ang - np.pi / 2) < 1e-4


def test_quat_integrate_zero_velocity_grad_finite():
    q = torch.tensor([[1.0, 0.0, 0.0, 0.0]], requires_grad=True)
    w = torch.zeros((1, 3), requires_grad=True)
    q_next = quat_integrate(q, w, dt=0.02)
    loss = q_next.sum()
    loss.backward()
    assert torch.isfinite(w.grad).all()
    assert torch.isfinite(q.grad).all()
