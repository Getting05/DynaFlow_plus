"""End-to-end DynaFlow+ trainer in JAX + Flax NNX + Optax + MuJoCo MJX."""

from __future__ import annotations

import datetime
import json
import os
import pickle
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
import yaml

from dynaflow_plus.config import Config
from dynaflow_plus.data.motion_lib import MotionLibJAX
from dynaflow_plus.models.policy import DynaFlowPolicy
from dynaflow_plus.models.value import ValueNet
from dynaflow_plus.sim.mjx_env import G1MJXEnv
from dynaflow_plus.training.lambda_return import rollout_multi_chunk
from dynaflow_plus.training.window_state import WindowContinuationManager


class SimpleTBLogger:
    """Lightweight TensorBoard scalar logger using tensorboard's pure-Python SummaryWriter or TFRecord."""

    def __init__(self, log_dir: Path) -> None:
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.log_dir / "metrics.jsonl"
        self._tb = None
        try:
            from tensorboard.summary.writer.event_file_writer import EventFileWriter
            from tensorboard.compat.proto import event_pb2, summary_pb2
            self._event_writer = EventFileWriter(str(log_dir))
            self._event_pb2 = event_pb2
            self._summary_pb2 = summary_pb2
            self._tb = True
        except Exception:
            self._tb = False

    def log_dict(self, metrics: dict[str, float], step: int) -> None:
        row = {"step": int(step), **{k: float(v) for k, v in metrics.items()}}
        with self.jsonl_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        if self._tb:
            now = time.time()
            vals = [
                self._summary_pb2.Summary.Value(tag=k, simple_value=float(v))
                for k, v in metrics.items()
                if np.isfinite(v)
            ]
            ev = self._event_pb2.Event(
                wall_time=now,
                step=int(step),
                summary=self._summary_pb2.Summary(value=vals),
            )
            self._event_writer.add_event(ev)

    def close(self) -> None:
        if self._tb:
            self._event_writer.close()


def _tree_to_numpy(tree):
    return jax.tree_util.tree_map(lambda x: np.asarray(x), tree)


def _tree_to_jax(tree):
    return jax.tree_util.tree_map(lambda x: jnp.asarray(x), tree)


def build_models(cfg: Config, seed: int) -> tuple[DynaFlowPolicy, ValueNet]:
    rngs = nnx.Rngs(default=seed)
    policy = DynaFlowPolicy(
        flow_state_dim=cfg.model.flow_state_dim,
        obs_dim=cfg.model.obs_dim,
        cond_dim=cfg.model.cond_dim,
        act_dim=cfg.model.act_dim,
        d_model=cfg.model.d_model,
        n_heads=cfg.model.n_heads,
        depth=cfg.model.depth,
        action_clip=cfg.sim.action_clip,
        rngs=rngs,
    )
    policy.initialize_weights()

    ref_win_dim = len(cfg.data.critic_lookahead_offsets) * 38
    value_net = ValueNet(
        in_dim=(cfg.model.obs_dim - cfg.model.act_dim) + ref_win_dim,
        hidden_dims=cfg.model.value_hidden_dims,
        rngs=nnx.Rngs(default=seed + 1),
    )
    return policy, value_net


def save_checkpoint(
    ckpt_dir: Path,
    step: int,
    cfg: Config,
    policy_params,
    ema_policy_params,
    value_params,
    target_value_params,
    policy_opt_state,
    value_opt_state,
    sampler_state: dict[str, np.ndarray],
    motion_lib: MotionLibJAX,
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / f"ckpt_{step:07d}.pkl"
    payload = {
        "step": int(step),
        "config": cfg.to_dict(),
        "policy_params": _tree_to_numpy(policy_params),
        "ema_policy_params": _tree_to_numpy(ema_policy_params),
        "value_params": _tree_to_numpy(value_params),
        "target_value_params": _tree_to_numpy(target_value_params),
        "policy_opt_state": _tree_to_numpy(policy_opt_state),
        "value_opt_state": _tree_to_numpy(value_opt_state),
        "sampler_state": sampler_state,
        "norm_stats": {
            "flow_mean": np.asarray(motion_lib.flow_mean),
            "flow_std": np.asarray(motion_lib.flow_std),
            "kp_mean": np.asarray(motion_lib.kp_mean),
            "kp_std": np.asarray(motion_lib.kp_std),
        },
    }
    tmp = path.with_suffix(".pkl.tmp")
    with tmp.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)
    latest = ckpt_dir / "latest.pkl"
    if latest.exists() or latest.is_symlink():
        latest.unlink()
    latest.symlink_to(path.name)
    return path


def load_policy_from_checkpoint(ckpt_path: str | Path, use_ema: bool = True):
    with Path(ckpt_path).open("rb") as f:
        payload = pickle.load(f)
    raw_cfg = payload["config"]
    # Reconstruct Config via yaml round-trip
    tmp_cfg_d = raw_cfg
    from dynaflow_plus.config import (
        DataConfig,
        LossWeightsConfig,
        ModelConfig,
        ReturnSamplerConfig,
        SimConfig,
        TrainConfig,
    )
    sim = SimConfig(**tmp_cfg_d["sim"])
    data_d = dict(tmp_cfg_d["data"])
    data_d["critic_lookahead_offsets"] = tuple(data_d["critic_lookahead_offsets"])
    data = DataConfig(**data_d)
    model_d = dict(tmp_cfg_d["model"])
    model_d["value_hidden_dims"] = tuple(model_d["value_hidden_dims"])
    model = ModelConfig(**model_d)
    train_d = dict(tmp_cfg_d["train"])
    w = LossWeightsConfig(**train_d.pop("weights"))
    s = ReturnSamplerConfig(**train_d.pop("sampler"))
    train = TrainConfig(**train_d, weights=w, sampler=s)
    cfg = Config(sim=sim, data=data, model=model, train=train)

    policy, value_net = build_models(cfg, seed=0)
    policy_graphdef, _ = nnx.split(policy, nnx.Param)
    params_key = "ema_policy_params" if use_ema else "policy_params"
    policy = nnx.merge(policy_graphdef, _tree_to_jax(payload[params_key]))
    return policy, cfg, payload["norm_stats"], int(payload["step"])


class DynaFlowPlusTrainer:
    def __init__(self, cfg: Config, project_root: str | Path, resume_from: str | Path | None = None) -> None:
        self.cfg = cfg
        self.root = Path(project_root)

        # Enable persistent JAX XLA cache so repeated launches compile in seconds
        cache_dir = self.root / ".jax_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", str(cache_dir))

        self.env = G1MJXEnv(cfg.sim, project_root=self.root)
        train_cache = Path(cfg.data.train_cache)
        if not train_cache.is_absolute():
            train_cache = self.root / train_cache
        self.motion_lib = MotionLibJAX(train_cache, load_to_device=True)

        self.window_mgr = WindowContinuationManager(cfg, self.motion_lib, seed=cfg.train.seed)

        policy, value_net = build_models(cfg, seed=cfg.train.seed)
        self.policy_graphdef, self.policy_params = nnx.split(policy, nnx.Param)
        self.value_graphdef, self.value_params = nnx.split(value_net, nnx.Param)
        self.ema_policy_params = jax.tree_util.tree_map(lambda x: x.copy(), self.policy_params)
        self.target_value_params = jax.tree_util.tree_map(lambda x: x.copy(), self.value_params)

        # Optimizers (cosine decay with warmup + global norm clip + elementwise clip)
        p_sched = optax.warmup_cosine_decay_schedule(
            init_value=cfg.train.policy_lr * 0.1,
            peak_value=cfg.train.policy_lr,
            warmup_steps=min(cfg.train.warmup_iters, max(cfg.train.total_iters // 10, 1)),
            decay_steps=max(cfg.train.total_iters, 10),
            end_value=cfg.train.policy_lr * 0.05,
        )
        v_sched = optax.warmup_cosine_decay_schedule(
            init_value=cfg.train.value_lr * 0.1,
            peak_value=cfg.train.value_lr,
            warmup_steps=min(cfg.train.warmup_iters, max(cfg.train.total_iters // 10, 1)),
            decay_steps=max(cfg.train.total_iters, 10),
            end_value=cfg.train.value_lr * 0.1,
        )

        self.policy_tx = optax.chain(
            optax.clip_by_global_norm(cfg.train.grad_clip_norm),
            optax.adamw(learning_rate=p_sched, b1=0.9, b2=cfg.train.beta2, weight_decay=cfg.train.weight_decay),
        )
        self.value_tx = optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.adamw(learning_rate=v_sched, b1=0.9, b2=0.99, weight_decay=1e-4),
        )
        self.policy_opt_state = self.policy_tx.init(self.policy_params)
        self.value_opt_state = self.value_tx.init(self.value_params)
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
            with Path(resume_from).open("rb") as f:
                ckpt = pickle.load(f)
            self.policy_params = _tree_to_jax(ckpt["policy_params"])
            self.ema_policy_params = _tree_to_jax(ckpt["ema_policy_params"])
            self.value_params = _tree_to_jax(ckpt["value_params"])
            self.target_value_params = _tree_to_jax(ckpt["target_value_params"])
            self.policy_opt_state = _tree_to_jax(ckpt["policy_opt_state"])
            self.value_opt_state = _tree_to_jax(ckpt["value_opt_state"])
            self.window_mgr.sampler.load_state_dict(ckpt["sampler_state"])
            self.start_iter = int(ckpt["step"])
            print(f"[Trainer] Resumed from {resume_from} at step {self.start_iter}")

        self._compile_train_step()

    def _compile_train_step(self) -> None:
        cfg = self.cfg
        env = self.env
        ml = self.motion_lib
        p_graph = self.policy_graphdef
        v_graph = self.value_graphdef
        p_tx = self.policy_tx
        v_tx = self.value_tx
        n_v_epochs = cfg.train.critic_updates_per_step
        n_v_mb = cfg.train.critic_minibatches
        tau = cfg.model.target_critic_tau
        use_value = cfg.train.use_value_bootstrap

        @jax.jit
        def train_step(
            p_params,
            v_params,
            tv_params,
            p_opt_state,
            v_opt_state,
            init_qpos,
            init_qvel,
            init_prev_action,
            start_frames,
            clip_ids,
            rng,
        ):
            rng, k_roll, k_v = jax.random.split(rng, 3)

            def actor_loss_fn(p_par):
                policy = nnx.merge(p_graph, p_par)
                target_val = nnx.merge(v_graph, jax.lax.stop_gradient(tv_params))
                out = rollout_multi_chunk(
                    policy=policy,
                    value_fn=target_val,
                    env=env,
                    motion_lib=ml,
                    cfg=cfg,
                    init_qpos=init_qpos,
                    init_qvel=init_qvel,
                    init_prev_action=init_prev_action,
                    start_frames=start_frames,
                    clip_ids=clip_ids,
                    rng=k_roll,
                )
                return out["policy_loss"], out

            (p_loss, out), p_grads = jax.value_and_grad(actor_loss_fn, has_aux=True)(p_params)

            # Sanitize any non-finite grads
            p_grads = jax.tree_util.tree_map(
                lambda g: jnp.where(jnp.isfinite(g), g, jnp.zeros_like(g)), p_grads
            )
            p_grad_norm = optax.global_norm(p_grads)
            p_updates, new_p_opt = p_tx.update(p_grads, p_opt_state, p_params)
            new_p_params = optax.apply_updates(p_params, p_updates)

            # Critic update on detached (obs_critic, ref_critic, G_lambda)
            def fit_critic(v_par, v_opt, tv_par, key):
                obs_flat = out["obs_critic"].reshape(-1, out["obs_critic"].shape[-1])
                ref_flat = out["ref_critic"].reshape(-1, out["ref_critic"].shape[-1])
                targ_flat = out["G_lambda"].reshape(-1)
                valid_flat = jnp.broadcast_to(
                    out["env_valid"][:, None], out["G_lambda"].shape
                ).reshape(-1)
                M = targ_flat.shape[0]
                mb_size = M // n_v_mb
                use_M = mb_size * n_v_mb

                def epoch_body(carry, e_key):
                    vp, vo = carry
                    perm = jax.random.permutation(e_key, M)[:use_M].reshape(n_v_mb, mb_size)

                    def mb_body(c, idxs):
                        vp_i, vo_i = c

                        def v_loss_fn(params):
                            vnet = nnx.merge(v_graph, params)
                            pred = vnet(obs_flat[idxs], ref_flat[idxs])
                            w = valid_flat[idxs].astype(jnp.float32)
                            err = optax.huber_loss(pred, targ_flat[idxs], delta=10.0)
                            return jnp.sum(err * w) / jnp.maximum(jnp.sum(w), 1.0)

                        vl, vg = jax.value_and_grad(v_loss_fn)(vp_i)
                        vg = jax.tree_util.tree_map(
                            lambda g: jnp.where(jnp.isfinite(g), g, jnp.zeros_like(g)), vg
                        )
                        vu, vo_n = v_tx.update(vg, vo_i, vp_i)
                        vp_n = optax.apply_updates(vp_i, vu)
                        return (vp_n, vo_n), vl

                    (vp, vo), losses = jax.lax.scan(mb_body, (vp, vo), perm)
                    return (vp, vo), jnp.mean(losses)

                e_keys = jax.random.split(key, n_v_epochs)
                (new_vp, new_vo), epoch_losses = jax.lax.scan(epoch_body, (v_par, v_opt), e_keys)
                new_tvp = jax.tree_util.tree_map(
                    lambda t, o: (1.0 - tau) * t + tau * o, tv_par, new_vp
                )
                return new_vp, new_vo, new_tvp, jnp.mean(epoch_losses)

            if use_value:
                new_v_params, new_v_opt, new_tv_params, v_loss = fit_critic(
                    v_params, v_opt_state, tv_params, k_v
                )
            else:
                new_v_params, new_v_opt, new_tv_params, v_loss = (
                    v_params, v_opt_state, tv_params, jnp.array(0.0, dtype=jnp.float32)
                )

            metrics = {
                "policy_loss": p_loss,
                "value_loss": v_loss,
                "grad_norm": p_grad_norm,
                "cost_total": out["cost_total"],
                "cost_body_local": out["cost_body_local"],
                "cost_body_global": out["cost_body_global"],
                "cost_torque": out["cost_torque"],
                "cost_foot_slip": out["cost_foot_slip"],
                "cost_smooth": out["cost_smooth"],
                "mpjpe_mm": out["mpjpe_mm"],
                "g_mpjpe_mm": out["g_mpjpe_mm"],
                "valid_frac": jnp.mean(out["env_valid"].astype(jnp.float32)),
            }
            carry_out = (
                out["next_qpos"],
                out["next_qvel"],
                out["next_prev_action"],
                out["term_adv"],
                out["rew_adv"],
                out["env_valid"],
            )
            return new_p_params, new_v_params, new_tv_params, new_p_opt, new_v_opt, metrics, carry_out, rng

        self._train_step = train_step

    def train(self) -> Path:
        cfg = self.cfg
        rng = jax.random.PRNGKey(cfg.train.seed)
        print(
            f"[Trainer] Starting {cfg.train.experiment_name} | run_dir={self.run_dir} | "
            f"envs={cfg.train.num_envs}, n_chunks={cfg.train.n_chunks}, H={cfg.model.chunk_horizon}, "
            f"clips={self.motion_lib.num_clips}, frames={self.motion_lib.num_frames}, bins={self.motion_lib.num_bins}"
        )

        t_start = time.time()
        t_last = t_start
        for it in range(self.start_iter + 1, cfg.train.total_iters + 1):
            wm = self.window_mgr
            (
                self.policy_params,
                self.value_params,
                self.target_value_params,
                self.policy_opt_state,
                self.value_opt_state,
                metrics,
                carry_out,
                rng,
            ) = self._train_step(
                self.policy_params,
                self.value_params,
                self.target_value_params,
                self.policy_opt_state,
                self.value_opt_state,
                jnp.asarray(wm.qpos),
                jnp.asarray(wm.qvel),
                jnp.asarray(wm.prev_action),
                jnp.asarray(wm.frames),
                jnp.asarray(wm.clip_ids),
                rng,
            )

            # EMA policy update
            if it < cfg.train.ema_start_iter:
                self.ema_policy_params = self.policy_params
            else:
                d = cfg.model.ema_decay
                self.ema_policy_params = jax.tree_util.tree_map(
                    lambda e, o: d * e + (1.0 - d) * o, self.ema_policy_params, self.policy_params
                )

            # Advance closed-loop window continuation buffer
            next_q, next_dq, next_pa, term_adv, rew_adv, env_valid = jax.device_get(carry_out)
            win_stats = wm.step_and_update(next_q, next_dq, next_pa, term_adv, rew_adv, env_valid)

            if it == self.start_iter + 1 or it % cfg.train.log_interval == 0:
                m_host = {k: float(v) for k, v in jax.device_get(metrics).items()}
                now = time.time()
                dt_log = now - t_last
                t_last = now
                steps_done = cfg.train.log_interval if it > self.start_iter + 1 else 1
                ms_per_iter = 1000.0 * dt_log / steps_done
                log_payload = {
                    **{f"train/{k}": v for k, v in m_host.items()},
                    "window/term_rate": win_stats["term_rate"],
                    "window/reset_rate": win_stats["reset_rate"],
                    "window/sampler_entropy": win_stats["sampler_entropy"],
                    "perf/ms_per_iter": ms_per_iter,
                }
                self.logger.log_dict(log_payload, it)
                print(
                    f"[Iter {it:6d}/{cfg.train.total_iters}] "
                    f"loss={m_host['policy_loss']:.3f} v_loss={m_host['value_loss']:.3f} "
                    f"cost={m_host['cost_total']:.3f} mpjpe={m_host['mpjpe_mm']:.1f}mm "
                    f"g_mpjpe={m_host['g_mpjpe_mm']:.1f}mm gnorm={m_host['grad_norm']:.2f} "
                    f"term={win_stats['term_rate']:.3f} ({ms_per_iter:.1f}ms/it)",
                    flush=True,
                )

            if it % cfg.train.save_interval == 0 or it == cfg.train.total_iters:
                ckpt_path = save_checkpoint(
                    self.run_dir / "ckpts",
                    it,
                    cfg,
                    self.policy_params,
                    self.ema_policy_params,
                    self.value_params,
                    self.target_value_params,
                    self.policy_opt_state,
                    self.value_opt_state,
                    wm.sampler.state_dict(),
                    self.motion_lib,
                )
                print(f"[Trainer] Saved checkpoint: {ckpt_path}", flush=True)

        self.logger.close()
        total_min = (time.time() - t_start) / 60.0
        print(f"[Trainer] Finished {cfg.train.total_iters} iters in {total_min:.2f} min.")
        return self.run_dir / "ckpts" / "latest.pkl"
