import numpy as np
import torch

from dynaflow_plus.config import Config
from dynaflow_plus.data.motion_lib import MotionLibTorch
from dynaflow_plus.models.policy import DynaFlowPolicy
from dynaflow_plus.models.value import ValueNet
from dynaflow_plus.sim.g1_constants import DEFAULT_ROOT_POS, DEFAULT_ROOT_QUAT_WXYZ, get_joint_specs
from dynaflow_plus.sim.real_env import G1RealEnv
from dynaflow_plus.training.lambda_return import compute_truncated_lambda_return, rollout_multi_chunk
from dynaflow_plus.world_model.dynamics import G1WorldModel


def test_lambda_return_endpoints():
    costs = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    values = torch.tensor([[10.0, 20.0, 30.0, 40.0, 50.0]])
    dones = torch.zeros((1, 4), dtype=torch.bool)
    gamma = 0.9

    g0 = compute_truncated_lambda_return(costs, values, dones, gamma=gamma, lam=0.0)
    expected_0 = costs + gamma * values[:, 1:]
    np.testing.assert_allclose(g0.numpy(), expected_0.numpy(), atol=1e-5)

    g1 = compute_truncated_lambda_return(costs, values, dones, gamma=gamma, lam=1.0)
    expected_g1_0 = 1.0 + 0.9 * (2.0 + 0.9 * (3.0 + 0.9 * (4.0 + 0.9 * 50.0)))
    assert abs(float(g1[0, 0].item()) - expected_g1_0) < 1e-4

    g_noval = compute_truncated_lambda_return(
        costs, values, dones, gamma=gamma, lam=1.0, use_value_bootstrap=False
    )
    expected_noval_0 = 1.0 + 0.9 * (2.0 + 0.9 * (3.0 + 0.9 * 4.0))
    assert abs(float(g_noval[0, 0].item()) - expected_noval_0) < 1e-4


def test_rollout_multi_chunk_through_frozen_world_model(tmp_path):
    cfg = Config()
    cfg.sim.backend = "cpu"
    cfg.model.d_model = 64
    cfg.model.n_heads = 4
    cfg.model.depth = 2
    cfg.model.value_hidden_dims = (64, 32)
    cfg.world_model.hidden_dims = (64, 64)
    cfg.train.n_chunks = 4
    cfg.train.use_bf16 = False

    env = G1RealEnv(cfg.sim, device="cpu")
    wm = G1WorldModel.from_real_env(env, hidden_dims=cfg.world_model.hidden_dims)
    wm.eval()
    wm.requires_grad_(False)

    specs = get_joint_specs()
    q0 = np.concatenate([DEFAULT_ROOT_POS, DEFAULT_ROOT_QUAT_WXYZ, specs["default_joint_pos"]]).astype(np.float32)
    dq0 = np.zeros(35, dtype=np.float32)
    T = 80
    qpos_arr = np.broadcast_to(q0[None], (T, 36)).copy()
    qvel_arr = np.broadcast_to(dq0[None], (T, 35)).copy()
    body_pos, kp_pos, cov_pos = env.forward_kinematics_cpu(qpos_arr, qvel_arr)
    kp_vel = np.zeros_like(kp_pos)

    cache_path = tmp_path / "dummy.npz"
    np.savez(
        cache_path,
        qpos=qpos_arr,
        qvel=qvel_arr,
        body_pos=body_pos,
        kp_pos=kp_pos,
        kp_vel=kp_vel,
        cov_pos=cov_pos,
        clip_start=np.array([0], dtype=np.int32),
        clip_end=np.array([T - 1], dtype=np.int32),
        clip_len=np.array([T], dtype=np.int32),
        clip_names=np.array(["stand"]),
        frame_to_clip=np.zeros(T, dtype=np.int32),
        frame_to_bin=np.zeros(T, dtype=np.int32),
        bin_starts=np.array([0], dtype=np.int32),
        bin_ends=np.array([T - 1], dtype=np.int32),
        bin_clips=np.array([0], dtype=np.int32),
        flow_mean=np.zeros(73, dtype=np.float32),
        flow_std=np.ones(73, dtype=np.float32),
        kp_mean=np.zeros((6, 6), dtype=np.float32),
        kp_std=np.ones((6, 6), dtype=np.float32),
    )
    ml = MotionLibTorch(cache_path, load_to_device=True, device="cpu")

    policy = DynaFlowPolicy(d_model=64, n_heads=4, depth=2, action_clip=1.0)
    policy.initialize_weights()
    vnet = ValueNet(in_dim=(97 - 29) + len(cfg.data.critic_lookahead_offsets) * 38, hidden_dims=(64, 32))

    B = 4
    out = rollout_multi_chunk(
        policy=policy,
        value_fn=vnet,
        world_model=wm,
        motion_lib=ml,
        cfg=cfg,
        init_qpos=torch.from_numpy(q0).unsqueeze(0).expand(B, -1).clone(),
        init_qvel=torch.from_numpy(dq0).unsqueeze(0).expand(B, -1).clone(),
        init_prev_action=torch.zeros((B, 29)),
        start_frames=torch.zeros((B,), dtype=torch.long),
        clip_ids=torch.zeros((B,), dtype=torch.long),
    )
    out["policy_loss"].backward()

    p_grads = [p.grad for p in policy.parameters() if p.grad is not None]
    assert len(p_grads) > 0
    assert all(torch.isfinite(g).all() for g in p_grads)
    assert sum(float(g.norm().item()) for g in p_grads) > 1e-6
    assert all(p.grad is None for p in wm.parameters())
