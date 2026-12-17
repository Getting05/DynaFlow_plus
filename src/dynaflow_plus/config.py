"""Typed configuration dataclasses for DynaFlow+ with SuperMimic-style World Model."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class SimConfig:
    scene_xml: str = "assets/g1/scene.xml"
    sim_dt: float = 0.005
    control_dt: float = 0.02
    n_substeps: int = 4
    action_clip: float = 1.0  # clip normalized action before scaling around default_q
    backend: str = "auto"     # "auto" | "mujoco_warp" | "cpu"
    solver_iterations: int = 10


@dataclass
class DataConfig:
    train_cache: str = "data/amass_train_50hz.npz"
    eval_cache: str = "data/lafan1_50hz.npz"
    kp_lookahead_steps: int = 7       # 0.14 s at 50 Hz (Paper Sec IV-B)
    critic_lookahead_offsets: tuple[int, ...] = (0, 2, 5, 10, 15, 25, 35, 45)
    bin_frames: int = 50              # 1.0 s bins for ReturnSampler


@dataclass
class ModelConfig:
    chunk_horizon: int = 5            # H = 5 control steps (Paper Sec III)
    flow_state_dim: int = 73          # heading-frame encoded state per step
    obs_dim: int = 97                 # proprioceptive obs + prev_action
    cond_dim: int = 42                # 6 keypoints * (pos3 + vel3 + mask1)
    act_dim: int = 29                 # Unitree G1 29 DoF
    d_model: int = 512
    n_heads: int = 8
    depth: int = 6
    value_hidden_dims: tuple[int, ...] = (1024, 512, 256)
    ema_decay: float = 0.995
    target_critic_tau: float = 0.05


@dataclass
class WorldModelConfig:
    representation: str = "gencoord"
    hidden_dims: tuple[int, ...] = (2048, 2048, 2048)
    lr: float = 2e-4
    use_muon: bool = True
    grad_clip_norm: float = 1.0
    horizon: int = 8                  # multi-step WM rollout horizon (horizon - 1 transitions scored)
    batch_size: int = 2048
    num_batches: int = 10
    # Bryson's Rule nominal errors (SuperMimic WorldModelLearnerCfg)
    nominal_error_root_pos: float = 0.01
    nominal_error_root_ori: float = 0.02
    nominal_error_joint_pos: float = 0.1
    nominal_error_joint_vel: float = 3.14


@dataclass
class ReplayBufferConfig:
    buffer_size: int = 1000           # circular transitions per collect env


@dataclass
class LossWeightsConfig:
    w_base_pos: float = 20.0
    w_base_ori: float = 15.0
    w_joint_pos: float = 1.5
    w_base_linvel: float = 0.5
    w_base_angvel: float = 0.2
    w_joint_vel: float = 0.02
    w_body_pos_local: float = 40.0
    w_body_pos_global: float = 20.0
    w_torque: float = 0.005
    w_foot_slip: float = 0.05
    w_action_smooth: float = 0.02
    w_joint_limit: float = 1.0
    foot_contact_height: float = 0.015
    foot_contact_beta: float = 0.005


@dataclass
class ReturnSamplerConfig:
    gamma: float = 0.99
    horizon: int = 20
    memory: int = 256
    steepness: float = 25.0
    explore: float = 0.5
    keep: float = 0.1
    reward_sigma: float = 0.25        # bounded tracking score exp(-body_err / sigma^2)


@dataclass
class TrainConfig:
    experiment_name: str = "dynaflow_plus_wm_g1"
    output_dir: str = "checkpoints"
    seed: int = 42
    num_envs: int = 512               # default batch size / fallback for collect_num_envs
    collect_num_envs: int = 512       # real-sim parallel environments
    policy_batch_size: int = 512      # imagination batch size sampled from ReplayBuffer
    n_chunks: int = 4                 # n = 4 consecutive chunks -> N = n * H = 20 steps
    advance_steps: int = 5            # chunk execution horizon in real sim
    collect_steps_per_iter: int = 5   # real-sim steps collected per outer iter
    wm_updates_per_iter: int = 1
    policy_updates_per_iter: int = 1
    warmup_collect_steps: int = 32    # initial real-sim steps before WM warmup
    wm_warmup_updates: int = 50       # WM warmup updates before policy training begins
    collect_explore_noise: float = 0.0      # noise-free on-policy collection by default
    collect_mixed_mode_prob: float = 0.0    # pure 1-step tracking collection by default
    detach_future_chunks: bool = True
    state_grad_decay: float = 1.0
    state_grad_max_norm: float = 50.0
    use_bf16: bool = True
    use_torch_compile: bool = False
    device: str = "auto"
    max_episode_steps: int = 500      # 10 s max episode before timeout reset
    term_height_err: float = 0.35     # Paper Sec V-B failure threshold (m)
    term_tilt_deg: float = 60.0       # Paper Sec V-B failure threshold (deg)
    use_value_bootstrap: bool = True  # False for w/o value ablation
    use_window_continuation: bool = True  # kept for config compatibility
    use_return_sampler: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    kp_drop_prob: float = 0.5         # independent per-site dropout
    p_uncond: float = 0.1             # explicit m = 0 probability
    p_full: float = 0.1               # explicit m = 1 probability
    t_tracking_prob: float = 0.0      # optional extra weight near t=1 (0.0 = pure U(0,1))
    policy_lr: float = 3e-4
    value_lr: float = 5e-4
    weight_decay: float = 1e-4
    beta2: float = 0.95
    grad_clip_norm: float = 10.0
    grad_clip_value: float = 1.0
    critic_updates_per_step: int = 5
    critic_minibatches: int = 4
    total_iters: int = 50000
    warmup_iters: int = 500
    ema_start_iter: int = 500
    log_interval: int = 50
    eval_interval: int = 2000
    save_interval: int = 2000
    init_state_noise: float = 0.01
    weights: LossWeightsConfig = field(default_factory=LossWeightsConfig)
    sampler: ReturnSamplerConfig = field(default_factory=ReturnSamplerConfig)


@dataclass
class Config:
    sim: SimConfig = field(default_factory=SimConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    world_model: WorldModelConfig = field(default_factory=WorldModelConfig)
    replay: ReplayBufferConfig = field(default_factory=ReplayBufferConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Config":
        sim = SimConfig(**raw.get("sim", {}))

        data_d = dict(raw.get("data", {}))
        if "critic_lookahead_offsets" in data_d:
            data_d["critic_lookahead_offsets"] = tuple(data_d["critic_lookahead_offsets"])
        data = DataConfig(**data_d)

        model_d = dict(raw.get("model", {}))
        if "value_hidden_dims" in model_d:
            model_d["value_hidden_dims"] = tuple(model_d["value_hidden_dims"])
        model = ModelConfig(**model_d)

        wm_d = dict(raw.get("world_model", {}))
        if "hidden_dims" in wm_d:
            wm_d["hidden_dims"] = tuple(wm_d["hidden_dims"])
        world_model = WorldModelConfig(**wm_d)

        replay = ReplayBufferConfig(**raw.get("replay", {}))

        train_d = dict(raw.get("train", {}))
        weights = LossWeightsConfig(**train_d.pop("weights", {}))
        sampler = ReturnSamplerConfig(**train_d.pop("sampler", {}))
        if "collect_num_envs" not in train_d and "num_envs" in train_d:
            train_d["collect_num_envs"] = train_d["num_envs"]
        if "policy_batch_size" not in train_d and "num_envs" in train_d:
            train_d["policy_batch_size"] = train_d["num_envs"]
        train = TrainConfig(**train_d, weights=weights, sampler=sampler)
        return cls(
            sim=sim,
            data=data,
            model=model,
            world_model=world_model,
            replay=replay,
            train=train,
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        raw = yaml.safe_load(Path(path).read_text()) or {}
        return cls.from_dict(raw)
