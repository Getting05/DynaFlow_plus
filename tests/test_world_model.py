import numpy as np
import torch

from dynaflow_plus.config import SimConfig, WorldModelConfig
from dynaflow_plus.sim.g1_constants import (
    DEFAULT_ROOT_POS,
    DEFAULT_ROOT_QUAT_WXYZ,
    NUM_JOINTS,
    get_joint_specs,
)
from dynaflow_plus.sim.real_env import G1RealEnv
from dynaflow_plus.world_model import (
    G1WorldModel,
    GenCoordRepresentation,
    ReplayBuffer,
    WorldModelLearner,
)


def test_gencoord_roundtrip_and_semi_implicit_integration():
    rep = GenCoordRepresentation(num_joints=NUM_JOINTS, dt=0.02, n_substeps=4)
    torch.manual_seed(0)
    B = 5
    qpos = torch.zeros((B, 36))
    qpos[:, 0:3] = torch.randn((B, 3))
    q = torch.randn((B, 4))
    qpos[:, 3:7] = q / torch.linalg.norm(q, dim=-1, keepdim=True)
    qpos[:, 7:] = 0.2 * torch.randn((B, NUM_JOINTS))
    qvel = 0.5 * torch.randn((B, 35))

    full = rep.pack_full_state(qpos, qvel)
    aux = rep.extract_aux_state(full)
    rep_s = rep.represent(full)
    assert rep_s.shape == (B, 68)

    qpos_rec, qvel_rec = rep.reconstruct_qpos_qvel(aux, rep_s)
    np.testing.assert_allclose(qpos.numpy(), qpos_rec.numpy(), atol=1e-5)
    np.testing.assert_allclose(qvel.numpy(), qvel_rec.numpy(), atol=1e-5)

    # Zero delta prediction should advance root_pos by v_world*dt and qj by vj*dt
    zero_pred = torch.zeros((B, 35))
    next_aux, next_rep = rep.apply_prediction(aux, rep_s, zero_pred)
    nq, ndq = rep.reconstruct_qpos_qvel(next_aux, next_rep)
    np.testing.assert_allclose(nq[:, :3].numpy(), (qpos[:, :3] + qvel[:, :3] * 0.02).numpy(), atol=1e-5)
    np.testing.assert_allclose(nq[:, 7:].numpy(), (qpos[:, 7:] + qvel[:, 6:] * 0.02).numpy(), atol=1e-5)


def test_replay_buffer_done_free_sampling():
    buf = ReplayBuffer(buffer_size=12, num_envs=3, state_dim=71, action_dim=29, device="cpu")
    for t in range(12):
        # Put a termination at t=5 for all envs -> sequences of L=4 must never cross t=5 in [0..L-2]
        term = torch.full((3,), t == 5, dtype=torch.bool)
        trunc = torch.zeros((3,), dtype=torch.bool)
        state = torch.full((3, 71), float(t))
        action = torch.full((3, 29), float(t))
        buf.insert(
            state=state,
            action=action,
            prev_action=action,
            frame=torch.full((3,), t, dtype=torch.long),
            clip_id=torch.zeros((3,), dtype=torch.long),
            terminated=term,
            truncated=trunc,
        )

    batch = buf.sample_sequences(sequence_length=4, batch_size=64)
    assert batch["state"].shape == (64, 4, 71)
    frames = batch["frame"]  # (64, 4)
    # Every sequence must be strictly consecutive in time and never have t=5 inside slots 0, 1, 2
    diffs = frames[:, 1:] - frames[:, :-1]
    assert torch.all(diffs == 1)
    assert not torch.any(frames[:, :-1] == 5)


def test_world_model_learner_learns_short_real_traj():
    torch.manual_seed(42)
    env = G1RealEnv(SimConfig(backend="cpu"), device="cpu")
    wm = G1WorldModel.from_real_env(env, hidden_dims=(128, 128))
    cfg = WorldModelConfig(hidden_dims=(128, 128), horizon=6, batch_size=16, num_batches=2, lr=1e-3, use_muon=False)
    learner = WorldModelLearner(wm.dynamics, wm.representation, cfg, device="cpu", use_bf16=False)

    specs = get_joint_specs()
    q0 = np.concatenate([DEFAULT_ROOT_POS, DEFAULT_ROOT_QUAT_WXYZ, specs["default_joint_pos"]]).astype(np.float32)
    dq0 = np.zeros(35, dtype=np.float32)

    E, T = 4, 16
    buf = ReplayBuffer(buffer_size=T, num_envs=E, state_dim=71, action_dim=29, device="cpu")
    env.init_batch(E)
    env.reset_batch(
        torch.from_numpy(q0).unsqueeze(0).expand(E, -1).clone(),
        torch.from_numpy(dq0).unsqueeze(0).expand(E, -1).clone(),
    )

    states_l, acts_l = [], []
    prev_a = torch.zeros((E, 29))
    for t in range(T):
        q, dq = env.get_batch_state()
        s = wm.representation.pack_full_state(q, dq)
        a = 0.05 * torch.randn((E, 29))
        env.step_batch(a)
        buf.insert(s, a, prev_a, torch.full((E,), t, dtype=torch.long), torch.zeros(E, dtype=torch.long), torch.zeros(E, dtype=torch.bool), torch.zeros(E, dtype=torch.bool))
        states_l.append(s)
        acts_l.append(a)
        prev_a = a

    learner.update_normalization(torch.cat(states_l, dim=0), torch.cat(acts_l, dim=0))
    m0 = learner.update(buf, num_batches=1)["wm/loss_state"]
    for _ in range(15):
        m_last = learner.update(buf, num_batches=2)["wm/loss_state"]
    assert np.isfinite(m0) and np.isfinite(m_last)
    assert m_last < m0 * 0.5
