"""Unified CLI evaluation script for DynaFlow+ (Tracking, Sparse, Unconditional, Video)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp

from dynaflow_plus.data.motion_lib import MotionLibJAX
from dynaflow_plus.eval.eval_sparse import evaluate_sparse_keypoints
from dynaflow_plus.eval.eval_tracking import evaluate_tracking
from dynaflow_plus.eval.eval_unconditional import evaluate_unconditional
from dynaflow_plus.eval.render_video import rollout_and_render
from dynaflow_plus.inference.controller import UnifiedController
from dynaflow_plus.sim.mjx_env import G1MJXEnv
from dynaflow_plus.training.trainer import load_policy_from_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--eval-cache", type=str, required=True)
    parser.add_argument("--tasks", nargs="+", default=["tracking", "sparse", "unconditional"])
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--uncond-rollouts", type=int, default=128)
    parser.add_argument("--euler-steps", type=int, default=3)
    parser.add_argument("--render-dir", type=str, default=None)
    parser.add_argument("--out-json", type=str, default=None)
    parser.add_argument("--no-ema", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    jax.config.update("jax_compilation_cache_dir", str(root / ".jax_cache"))

    policy, cfg, norm_stats, step = load_policy_from_checkpoint(args.ckpt, use_ema=not args.no_ema)
    env = G1MJXEnv(cfg.sim, project_root=root)
    eval_lib = MotionLibJAX(args.eval_cache, load_to_device=True)
    controller = UnifiedController(
        policy=policy,
        env=env,
        flow_mean=jnp.asarray(norm_stats["flow_mean"]),
        flow_std=jnp.asarray(norm_stats["flow_std"]),
        kp_mean=jnp.asarray(norm_stats["kp_mean"]),
        kp_std=jnp.asarray(norm_stats["kp_std"]),
        chunk_horizon=cfg.model.chunk_horizon,
        flow_state_dim=cfg.model.flow_state_dim,
    )

    results = {"ckpt": args.ckpt, "step": step, "eval_cache": args.eval_cache}

    if "tracking" in args.tasks:
        res_t = evaluate_tracking(
            controller, env, eval_lib, t0=1.0, num_euler_steps=1, max_clips=args.max_clips
        )
        print("[Tracking]", res_t, flush=True)
        results["tracking"] = res_t

    if "sparse" in args.tasks:
        results["sparse"] = {}
        for mode in ["5pt", "3pt", "1pt", "6pt"]:
            res_s = evaluate_sparse_keypoints(
                controller, env, eval_lib, mode=mode, num_euler_steps=args.euler_steps, max_clips=args.max_clips
            )
            print(f"[Sparse {mode}]", res_s, flush=True)
            results["sparse"][mode] = res_s

    if "unconditional" in args.tasks:
        res_u_nom = evaluate_unconditional(
            controller, env, eval_lib, num_euler_steps=args.euler_steps, n_rollouts=args.uncond_rollouts, perturb_vel=0.0
        )
        res_u_pert = evaluate_unconditional(
            controller, env, eval_lib, num_euler_steps=args.euler_steps, n_rollouts=args.uncond_rollouts, perturb_vel=3.0
        )
        print("[Unconditional Nominal]", res_u_nom, flush=True)
        print("[Unconditional Perturbed 3m/s]", res_u_pert, flush=True)
        results["unconditional_nominal"] = res_u_nom
        results["unconditional_perturbed"] = res_u_pert

    if args.render_dir is not None:
        rdir = Path(args.render_dir)
        rdir.mkdir(parents=True, exist_ok=True)
        rollout_and_render(controller, env, eval_lib, "tracking", rdir / "tracking.mp4", clip_idx=0, num_euler_steps=1)
        rollout_and_render(controller, env, eval_lib, "5pt", rdir / "sparse_5pt.mp4", clip_idx=0, num_euler_steps=args.euler_steps)
        rollout_and_render(controller, env, eval_lib, "unconditional", rdir / "uncond_nominal.mp4", num_euler_steps=args.euler_steps)
        rollout_and_render(controller, env, eval_lib, "unconditional", rdir / "uncond_perturbed.mp4", num_euler_steps=args.euler_steps, perturb_vel=3.0)

    if args.out_json is not None:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2))
        print(f"Saved evaluation results to {out_p}")


if __name__ == "__main__":
    main()
