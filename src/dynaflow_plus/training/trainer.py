"""End-to-end DynaFlow+ trainer in PyTorch with SuperMimic-style Differentiable World Model."""

from __future__ import annotations

import copy
import datetime
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from dynaflow_plus.config import Config
from dynaflow_plus.data.motion_lib import MotionLibTorch
from dynaflow_plus.models.policy import DynaFlowPolicy
from dynaflow_plus.models.value import ValueNet
from dynaflow_plus.sim.real_env import G1RealEnv
from dynaflow_plus.training.collector import RealSimCollector
from dynaflow_plus.training.lambda_return import rollout_multi_chunk
from dynaflow_plus.world_model.dynamics import G1WorldModel
from dynaflow_plus.world_model.replay_buffer import ReplayBuffer
from dynaflow_plus.world_model.wm_learner import WorldModelLearner


def resolve_device(device_spec: str) -> torch.device:
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_spec)


class SimpleTBLogger:
    """Lightweight TensorBoard scalar + JSONL logger."""

    def __init__(self, log_dir: Path) -> None:
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.log_dir / "metrics.jsonl"
        self._tb = None
        try:
            from torch.utils.tensorboard import SummaryWriter

            self._writer = SummaryWriter(log_dir=str(log_dir))
            self._tb = True
        except Exception:
            self._tb = False

    def log_dict(self, metrics: dict[str, float], step: int) -> None:
        row = {"step": int(step), **{k: float(v) for k, v in metrics.items()}}
        with self.jsonl_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        if self._tb:
            for k, v in metrics.items():
                if math.isfinite(float(v)):
                    self._writer.add_scalar(k, float(v), int(step))

    def close(self) -> None:
        if self._tb:
            self._writer.close()


def build_policy_and_value(cfg: Config, device: torch.device) -> tuple[DynaFlowPolicy, ValueNet]:
    policy = DynaFlowPolicy(
        flow_state_dim=cfg.model.flow_state_dim,
        obs_dim=cfg.model.obs_dim,
        cond_dim=cfg.model.cond_dim,
        act_dim=cfg.model.act_dim,
        d_model=cfg.model.d_model,
        n_heads=cfg.model.n_heads,
        depth=cfg.model.depth,
        action_clip=cfg.sim.action_clip,
    ).to(device)
    policy.initialize_weights()

    ref_win_dim = len(cfg.data.critic_lookahead_offsets) * 38
    value_net = ValueNet(
        in_dim=(cfg.model.obs_dim - cfg.model.act_dim) + ref_win_dim,
        hidden_dims=cfg.model.value_hidden_dims,
    ).to(device)
    return policy, value_net


def _make_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    base_lr: float,
    warmup_steps: int,
    total_steps: int,
    end_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    del base_lr
    warmup = max(1, min(warmup_steps, max(total_steps // 10, 1)))
    total = max(total_steps, warmup + 1)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return 0.1 + 0.9 * (float(step) / float(warmup))
        progress = min(1.0, float(step - warmup) / float(max(total - warmup, 1)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return end_ratio + (1.0 - end_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def save_checkpoint(
    ckpt_dir: Path,
    step: int,
    cfg: Config,
    policy: DynaFlowPolicy,
    ema_policy: DynaFlowPolicy,
    value_net: ValueNet,
    target_value_net: ValueNet,
    world_model: G1WorldModel,
    policy_opt: torch.optim.Optimizer,
    value_opt: torch.optim.Optimizer,
    policy_sched: torch.optim.lr_scheduler.LambdaLR,
    value_sched: torch.optim.lr_scheduler.LambdaLR,
    wm_optimizers: list[torch.optim.Optimizer],
    sampler_state: dict[str, np.ndarray],
    motion_lib: MotionLibTorch,
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / f"ckpt_{step:07d}.pt"
    payload = {
        "step": int(step),
        "config": cfg.to_dict(),
        "policy": policy.state_dict(),
        "ema_policy": ema_policy.state_dict(),
        "value_net": value_net.state_dict(),
        "target_value_net": target_value_net.state_dict(),
        "world_model": world_model.state_dict(),
        "policy_opt": policy_opt.state_dict(),
        "value_opt": value_opt.state_dict(),
        "policy_sched": policy_sched.state_dict(),
        "value_sched": value_sched.state_dict(),
        "wm_optimizers": [opt.state_dict() for opt in wm_optimizers],
        "sampler_state": sampler_state,
        "norm_stats": {
            "flow_mean": motion_lib.flow_mean.detach().cpu().numpy(),
            "flow_std": motion_lib.flow_std.detach().cpu().numpy(),
            "kp_mean": motion_lib.kp_mean.detach().cpu().numpy(),
            "kp_std": motion_lib.kp_std.detach().cpu().numpy(),
        },
    }
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    latest = ckpt_dir / "latest.pt"
    if latest.exists() or latest.is_symlink():
        latest.unlink()
    latest.symlink_to(path.name)
    return path


def load_checkpoint_for_eval(
    ckpt_path: str | Path,
    project_root: str | Path | None = None,
    use_ema: bool = True,
    device: str = "auto",
) -> tuple[DynaFlowPolicy, G1WorldModel, G1RealEnv, Config, dict[str, np.ndarray], int]:
    """Load policy, G1WorldModel, and G1RealEnv from a unified .pt checkpoint."""
    dev = resolve_device(device)
    payload = torch.load(Path(ckpt_path), map_location=dev, weights_only=False)
    cfg = Config.from_dict(payload["config"])

    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[3]
    real_env = G1RealEnv(cfg.sim, project_root=root, device=dev)
    world_model = G1WorldModel.from_real_env(real_env, hidden_dims=cfg.world_model.hidden_dims).to(dev)
    world_model.load_state_dict(payload["world_model"])
    world_model.eval()
    world_model.requires_grad_(False)

    policy, _ = build_policy_and_value(cfg, dev)
    key = "ema_policy" if use_ema and "ema_policy" in payload else "policy"
    policy.load_state_dict(payload[key])
    policy.eval()
    policy.requires_grad_(False)

    return policy, world_model, real_env, cfg, payload["norm_stats"], int(payload["step"])


class DynaFlowPlusWMTrainer:
    """Online DynaFlow+ trainer using real physics for data collection & SuperMimic WM for BPTT."""

    def __init__(
        self,
        cfg: Config,
        project_root: str | Path,
        resume_from: str | Path | None = None,
    ) -> None:
        self.cfg = cfg
        self.root = Path(project_root)
        self.device = resolve_device(cfg.train.device)

        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        random.seed(cfg.train.seed)
        np.random.seed(cfg.train.seed)
        torch.manual_seed(cfg.train.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(cfg.train.seed)

        self.real_env = G1RealEnv(cfg.sim, project_root=self.root, device=self.device)
        train_cache = Path(cfg.data.train_cache)
        if not train_cache.is_absolute():
            train_cache = self.root / train_cache
        self.motion_lib = MotionLibTorch(train_cache, load_to_device=True, device=self.device)

        self.world_model = G1WorldModel.from_real_env(
            self.real_env, hidden_dims=cfg.world_model.hidden_dims
        ).to(self.device)

        self.replay_buffer = ReplayBuffer(
            buffer_size=cfg.replay.buffer_size,
            num_envs=cfg.train.collect_num_envs,
            state_dim=self.world_model.representation.full_state_dim,
            action_dim=cfg.model.act_dim,
            device=self.device,
        )

        self.wm_learner = WorldModelLearner(
            dynamics=self.world_model.dynamics,
            representation=self.world_model.representation,
            cfg=cfg.world_model,
            device=self.device,
            use_bf16=cfg.train.use_bf16,
            use_torch_compile=cfg.train.use_torch_compile,
        )

        self.collector = RealSimCollector(
            cfg=cfg,
            real_env=self.real_env,
            motion_lib=self.motion_lib,
            replay_buffer=self.replay_buffer,
            seed=cfg.train.seed,
        )

        self.policy, self.value_net = build_policy_and_value(cfg, self.device)
        self.ema_policy = copy.deepcopy(self.policy).eval()
        self.ema_policy.requires_grad_(False)
        self.target_value_net = copy.deepcopy(self.value_net).eval()
        self.target_value_net.requires_grad_(False)

        self._policy_params = list(self.policy.parameters())
        self._ema_params = list(self.ema_policy.parameters())
        self._value_params = list(self.value_net.parameters())
        self._target_value_params = list(self.target_value_net.parameters())

        self.policy_opt = torch.optim.AdamW(
            self._policy_params,
            lr=cfg.train.policy_lr,
            betas=(0.9, cfg.train.beta2),
            weight_decay=cfg.train.weight_decay,
            fused=(self.device.type == "cuda"),
        )
        self.value_opt = torch.optim.AdamW(
            self._value_params,
            lr=cfg.train.value_lr,
            betas=(0.9, 0.99),
            weight_decay=1e-4,
            fused=(self.device.type == "cuda"),
        )
        self.policy_sched = _make_cosine_warmup_scheduler(
            self.policy_opt, cfg.train.policy_lr, cfg.train.warmup_iters, cfg.train.total_iters, 0.05
        )
        self.value_sched = _make_cosine_warmup_scheduler(
            self.value_opt, cfg.train.value_lr, cfg.train.warmup_iters, cfg.train.total_iters, 0.1
        )
        self.start_iter = 0

        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_base = Path(cfg.train.output_dir)
        if not out_base.is_absolute():
            out_base = self.root / out_base
        self.run_dir = out_base / f"{ts}_{cfg.train.experiment_name}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
        self.logger = SimpleTBLogger(self.run_dir)

        if resume_from is not None:
            ckpt = torch.load(Path(resume_from), map_location=self.device, weights_only=False)
            self.policy.load_state_dict(ckpt["policy"])
            self.ema_policy.load_state_dict(ckpt["ema_policy"])
            self.value_net.load_state_dict(ckpt["value_net"])
            self.target_value_net.load_state_dict(ckpt["target_value_net"])
            self.world_model.load_state_dict(ckpt["world_model"])
            self.policy_opt.load_state_dict(ckpt["policy_opt"])
            self.value_opt.load_state_dict(ckpt["value_opt"])
            self.policy_sched.load_state_dict(ckpt["policy_sched"])
            self.value_sched.load_state_dict(ckpt["value_sched"])
            for opt, st in zip(self.wm_learner.optimizers, ckpt["wm_optimizers"], strict=True):
                opt.load_state_dict(st)
            self.collector.sampler.load_state_dict(ckpt["sampler_state"])
            self.start_iter = int(ckpt["step"])
            print(f"[Trainer] Resumed from {resume_from} at step {self.start_iter}")

        # Keep compiled callables separate from raw nn.Modules so state_dict() keys stay clean
        if cfg.train.use_torch_compile and self.device.type == "cuda":
            self._rollout_policy = torch.compile(self.policy)
            self._collect_policy = torch.compile(self.ema_policy)
            self._rollout_value = torch.compile(self.value_net)
            self._rollout_target_value = torch.compile(self.target_value_net)
            self._rollout_dynamics = torch.compile(self.world_model.dynamics)
            self._rollout_fk = torch.compile(self.world_model.fk.compute_body_and_foot)
        else:
            self._rollout_policy = self.policy
            self._collect_policy = self.ema_policy
            self._rollout_value = self.value_net
            self._rollout_target_value = self.target_value_net
            self._rollout_dynamics = self.world_model.dynamics
            self._rollout_fk = self.world_model.fk.compute_body_and_foot

    def _fit_critic(self, out: dict[str, torch.Tensor]) -> torch.Tensor:
        cfg = self.cfg
        obs_flat = out["obs_critic"].reshape(-1, out["obs_critic"].shape[-1])
        ref_flat = out["ref_critic"].reshape(-1, out["ref_critic"].shape[-1])
        targ_flat = out["G_lambda"].reshape(-1)
        valid_flat = out["env_valid"].unsqueeze(1).expand_as(out["G_lambda"]).reshape(-1).float()

        M = targ_flat.shape[0]
        n_mb = max(1, cfg.train.critic_minibatches)
        mb_size = max(1, M // n_mb)
        use_M = mb_size * n_mb

        self.value_net.train()
        losses: list[torch.Tensor] = []
        for _ in range(cfg.train.critic_updates_per_step):
            perm = torch.randperm(M, device=self.device)[:use_M].reshape(n_mb, mb_size)
            for b in range(n_mb):
                idxs = perm[b]
                pred = self._rollout_value(obs_flat[idxs], ref_flat[idxs])
                w = valid_flat[idxs]
                err = F.huber_loss(pred, targ_flat[idxs], reduction="none", delta=10.0)
                loss = torch.sum(err * w) / torch.clamp(torch.sum(w), min=1.0)

                self.value_opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._value_params, max_norm=1.0)
                self.value_opt.step()
                losses.append(loss.detach())

        tau = cfg.model.target_critic_tau
        with torch.no_grad():
            torch._foreach_mul_(self._target_value_params, 1.0 - tau)
            torch._foreach_add_(self._target_value_params, self._value_params, alpha=tau)
        return torch.stack(losses).mean() if losses else torch.zeros((), device=self.device)

    def _update_policy_and_critic(self, return_host_metrics: bool = True) -> dict[str, float] | dict[str, torch.Tensor]:
        cfg = self.cfg
        self.policy.train()
        self.world_model.eval()
        self.world_model.requires_grad_(False)

        starts = self.replay_buffer.sample_starts(cfg.train.policy_batch_size)
        init_qpos, init_qvel = self.world_model.representation.unpack_full_state(starts["state"])
        init_pa = starts["prev_action"]
        start_frames = starts["frame"]
        clip_ids = starts["clip_id"]

        out = rollout_multi_chunk(
            policy=self._rollout_policy,
            value_fn=self._rollout_target_value,
            world_model=self.world_model,
            motion_lib=self.motion_lib,
            cfg=cfg,
            init_qpos=init_qpos,
            init_qvel=init_qvel,
            init_prev_action=init_pa,
            start_frames=start_frames,
            clip_ids=clip_ids,
            dynamics_fn=self._rollout_dynamics,
            fk_fn=self._rollout_fk,
        )

        self.policy_opt.zero_grad(set_to_none=True)
        out["policy_loss"].backward()

        for p in self._policy_params:
            if p.grad is not None:
                p.grad.data = torch.where(
                    torch.isfinite(p.grad.data), p.grad.data, torch.zeros_like(p.grad.data)
                )
        grad_norm = torch.nn.utils.clip_grad_norm_(self._policy_params, max_norm=cfg.train.grad_clip_norm)
        if cfg.train.grad_clip_value > 0.0:
            torch.nn.utils.clip_grad_value_(self._policy_params, clip_value=cfg.train.grad_clip_value)
        self.policy_opt.step()

        if cfg.train.use_value_bootstrap:
            v_loss = self._fit_critic(out)
        else:
            v_loss = torch.zeros((), device=self.device)

        metrics_t = {
            "policy_loss": out["policy_loss"].detach(),
            "value_loss": v_loss.detach(),
            "grad_norm": grad_norm.detach(),
            "cost_total": out["cost_total"],
            "cost_body_local": out["cost_body_local"],
            "cost_body_global": out["cost_body_global"],
            "cost_torque": out["cost_torque"],
            "cost_foot_slip": out["cost_foot_slip"],
            "cost_smooth": out["cost_smooth"],
            "mpjpe_mm": out["mpjpe_mm"],
            "g_mpjpe_mm": out["g_mpjpe_mm"],
            "valid_frac": out["env_valid"].float().mean(),
        }
        if not return_host_metrics:
            return metrics_t
        return {k: float(v.item()) for k, v in metrics_t.items()}

    def _update_ema(self, it: int) -> None:
        with torch.no_grad():
            if it < self.cfg.train.ema_start_iter:
                torch._foreach_copy_(self._ema_params, self._policy_params)
            else:
                d = self.cfg.model.ema_decay
                torch._foreach_mul_(self._ema_params, d)
                torch._foreach_add_(self._ema_params, self._policy_params, alpha=1.0 - d)

    def _warmup(self) -> None:
        cfg = self.cfg
        warmup_steps = max(int(cfg.train.warmup_collect_steps), int(cfg.world_model.horizon) + 1)
        states, actions, sim_stats = self.collector.collect_steps(self._collect_policy, warmup_steps)
        self.wm_learner.update_normalization(states, actions)

        wm_metrics: dict[str, float] = {}
        if cfg.train.wm_warmup_updates > 0:
            wm_metrics = self.wm_learner.update(
                self.replay_buffer, num_batches=cfg.train.wm_warmup_updates, return_host_metrics=True
            )  # type: ignore[assignment]
        print(
            f"[Warmup] collected={warmup_steps}x{self.collector.B} | "
            f"cuda_graph={self.real_env._use_cuda_graph} | "
            f"wm_warmup_batches={cfg.train.wm_warmup_updates} | "
            f"wm_loss={wm_metrics.get('wm/loss_state', 0.0):.4f} | "
            f"sim_mpjpe={sim_stats['sim/mpjpe_mm']:.1f}mm",
            flush=True,
        )

    def train(self) -> Path:
        cfg = self.cfg
        print(
            f"[Trainer] Starting {cfg.train.experiment_name} | device={self.device} | "
            f"sim_backend={self.real_env.backend} (cuda_graph={self.real_env._use_cuda_graph}) | "
            f"compile={cfg.train.use_torch_compile} | run_dir={self.run_dir} | "
            f"collect_envs={cfg.train.collect_num_envs}, policy_bs={cfg.train.policy_batch_size}, "
            f"n_chunks={cfg.train.n_chunks}, H={cfg.model.chunk_horizon}, "
            f"wm_H={cfg.world_model.horizon}, clips={self.motion_lib.num_clips}",
            flush=True,
        )

        if self.replay_buffer.num_transitions < cfg.world_model.horizon:
            self._warmup()

        t_start = time.time()
        t_last = t_start
        for it in range(self.start_iter + 1, cfg.train.total_iters + 1):
            should_log = (it == self.start_iter + 1) or (it % cfg.train.log_interval == 0)

            states_c, actions_c, sim_stats = self.collector.collect_steps(
                self._collect_policy, cfg.train.collect_steps_per_iter
            )
            self.wm_learner.update_normalization(states_c, actions_c)

            wm_metrics: dict[str, float] | dict[str, torch.Tensor] = {}
            for u_idx in range(cfg.train.wm_updates_per_iter):
                is_last = u_idx == cfg.train.wm_updates_per_iter - 1
                wm_metrics = self.wm_learner.update(
                    self.replay_buffer, return_host_metrics=bool(should_log and is_last)
                )

            pol_metrics: dict[str, float] | dict[str, torch.Tensor] = {}
            for u_idx in range(cfg.train.policy_updates_per_iter):
                is_last = u_idx == cfg.train.policy_updates_per_iter - 1
                pol_metrics = self._update_policy_and_critic(return_host_metrics=bool(should_log and is_last))

            self.policy_sched.step()
            self.value_sched.step()
            self._update_ema(it)

            if should_log:
                wm_host = {k: float(v) for k, v in wm_metrics.items()}
                pol_host = {k: float(v) for k, v in pol_metrics.items()}
                now = time.time()
                dt_log = now - t_last
                t_last = now
                steps_done = cfg.train.log_interval if it > self.start_iter + 1 else 1
                ms_per_iter = 1000.0 * dt_log / steps_done
                payload = {
                    **{f"train/{k}": v for k, v in pol_host.items()},
                    **wm_host,
                    **sim_stats,
                    "perf/ms_per_iter": ms_per_iter,
                }
                self.logger.log_dict(payload, it)
                print(
                    f"[Iter {it:6d}/{cfg.train.total_iters}] "
                    f"loss={pol_host['policy_loss']:.3f} v_loss={pol_host['value_loss']:.3f} "
                    f"wm_loss={wm_host.get('wm/loss_state', 0.0):.4f} "
                    f"imag_mpjpe={pol_host['mpjpe_mm']:.1f}mm "
                    f"sim_mpjpe={sim_stats['sim/mpjpe_mm']:.1f}mm "
                    f"gnorm={pol_host['grad_norm']:.2f} "
                    f"term={sim_stats['sim/term_rate']:.3f} ({ms_per_iter:.1f}ms/it)",
                    flush=True,
                )

            if it % cfg.train.save_interval == 0 or it == cfg.train.total_iters:
                ckpt_path = save_checkpoint(
                    self.run_dir / "ckpts",
                    it,
                    cfg,
                    self.policy,
                    self.ema_policy,
                    self.value_net,
                    self.target_value_net,
                    self.world_model,
                    self.policy_opt,
                    self.value_opt,
                    self.policy_sched,
                    self.value_sched,
                    self.wm_learner.optimizers,
                    self.collector.sampler.state_dict(),
                    self.motion_lib,
                )
                print(f"[Trainer] Saved checkpoint: {ckpt_path}", flush=True)

        self.logger.close()
        total_min = (time.time() - t_start) / 60.0
        print(f"[Trainer] Finished {cfg.train.total_iters} iters in {total_min:.2f} min.")
        return self.run_dir / "ckpts" / "latest.pt"


DynaFlowPlusTrainer = DynaFlowPlusWMTrainer
