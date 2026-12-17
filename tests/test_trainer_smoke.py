from pathlib import Path

import numpy as np
import torch

from dynaflow_plus.config import Config
from dynaflow_plus.data.motion_lib import MotionLibTorch
from dynaflow_plus.inference.controller import UnifiedController
from dynaflow_plus.sim.g1_constants import DEFAULT_ROOT_POS, DEFAULT_ROOT_QUAT_WXYZ, get_joint_specs
from dynaflow_plus.sim.real_env import G1RealEnv
from dynaflow_plus.training.trainer import DynaFlowPlusWMTrainer, load_checkpoint_for_eval


def _make_dummy_npz(path: Path, env: G1RealEnv, length: int = 80) -> Path:
    specs = get_joint_specs()
    q0 = np.concatenate([DEFAULT_ROOT_POS, DEFAULT_ROOT_QUAT_WXYZ, specs["default_joint_pos"]]).astype(np.float32)
    dq0 = np.zeros(35, dtype=np.float32)
    qpos_arr = np.broadcast_to(q0[None], (length, 36)).copy()
    qvel_arr = np.broadcast_to(dq0[None], (length, 35)).copy()
    body_pos, kp_pos, cov_pos = env.forward_kinematics_cpu(qpos_arr, qvel_arr)
    np.savez(
        path,
        qpos=qpos_arr,
        qvel=qvel_arr,
        body_pos=body_pos,
        kp_pos=kp_pos,
        kp_vel=np.zeros_like(kp_pos),
        cov_pos=cov_pos,
        clip_start=np.array([0], dtype=np.int32),
        clip_end=np.array([length - 1], dtype=np.int32),
        clip_len=np.array([length], dtype=np.int32),
        clip_names=np.array(["stand"]),
        frame_to_clip=np.zeros(length, dtype=np.int32),
        frame_to_bin=np.zeros(length, dtype=np.int32),
        bin_starts=np.array([0], dtype=np.int32),
        bin_ends=np.array([length - 1], dtype=np.int32),
        bin_clips=np.array([0], dtype=np.int32),
        flow_mean=np.zeros(73, dtype=np.float32),
        flow_std=np.ones(73, dtype=np.float32),
        kp_mean=np.zeros((6, 6), dtype=np.float32),
        kp_std=np.ones((6, 6), dtype=np.float32),
    )
    return path


def test_trainer_end_to_end_smoke_and_controller(tmp_path):
    root = Path(__file__).resolve().parents[1]
    cfg = Config()
    cfg.sim.backend = "cpu"
    cfg.train.device = "cpu"
    cfg.train.use_bf16 = False
    cfg.model.d_model = 64
    cfg.model.n_heads = 4
    cfg.model.depth = 2
    cfg.model.value_hidden_dims = (64, 32)
    cfg.world_model.hidden_dims = (64, 64)
    cfg.world_model.horizon = 6
    cfg.world_model.batch_size = 8
    cfg.world_model.num_batches = 2
    cfg.world_model.use_muon = False
    cfg.replay.buffer_size = 32
    cfg.train.num_envs = 4
    cfg.train.collect_num_envs = 4
    cfg.train.policy_batch_size = 4
    cfg.train.warmup_collect_steps = 10
    cfg.train.wm_warmup_updates = 2
    cfg.train.collect_steps_per_iter = 5
    cfg.train.total_iters = 3
    cfg.train.log_interval = 1
    cfg.train.save_interval = 3
    cfg.train.critic_updates_per_step = 2
    cfg.train.critic_minibatches = 2
    cfg.train.output_dir = str(tmp_path / "ckpts")

    env_tmp = G1RealEnv(cfg.sim, project_root=root, device="cpu")
    npz_path = _make_dummy_npz(tmp_path / "dummy.npz", env_tmp)
    cfg.data.train_cache = str(npz_path)
    cfg.data.eval_cache = str(npz_path)

    trainer = DynaFlowPlusWMTrainer(cfg, project_root=root)
    ckpt_path = trainer.train()
    assert ckpt_path.exists()

    policy, wm, real_env, loaded_cfg, norm_stats, step = load_checkpoint_for_eval(
        ckpt_path, project_root=root, use_ema=True, device="cpu"
    )
    assert step == 3
    ml = MotionLibTorch(npz_path, load_to_device=True, device="cpu")
    ctrl = UnifiedController.from_motion_lib(policy, wm, ml, chunk_horizon=loaded_cfg.model.chunk_horizon, use_bf16=False)

    q0 = ml.qpos[:2]
    dq0 = ml.qvel[:2]
    pa = torch.zeros((2, 29))
    ref_q, ref_dq, _ = ml.get_segment(torch.tensor([1, 1]), torch.tensor([0, 0]), 5)
    kp_p, kp_v = ml.get_kp_targets(torch.tensor([0, 0]), torch.tensor([0, 0]), 7)
    mask1 = torch.ones((2, 6))
    mask0 = torch.zeros((2, 6))

    a_track = ctrl.predict_chunk(q0, dq0, pa, ref_q, ref_dq, kp_p, kp_v, mask1, t0=1.0, num_euler_steps=1)
    a_uncond = ctrl.predict_chunk(q0, dq0, pa, None, None, kp_p, kp_v, mask0, t0=0.0, num_euler_steps=3)
    assert a_track.shape == (2, 5, 29) and torch.isfinite(a_track).all()
    assert a_uncond.shape == (2, 5, 29) and torch.isfinite(a_uncond).all()
