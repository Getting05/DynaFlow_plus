"""Unified CLI evaluation script for DynaFlow+ (Tracking, Sparse, Unconditional, Video)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from dynaflow_plus.data.motion_lib import MotionLibTorch
from dynaflow_plus.eval.eval_sparse import evaluate_sparse_keypoints
from dynaflow_plus.eval.eval_tracking import evaluate_tracking
from dynaflow_plus.eval.eval_unconditional import evaluate_unconditional
from dynaflow_plus.inference.controller import UnifiedController
from dynaflow_plus.training.trainer import load_checkpoint_for_eval


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--eval-cache", type=str, required=True)
    parser.add_argument("--tasks", nargs="+", default=["tracking", "sparse", "unconditional"])
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--uncond-rollouts", type=int, default=128)
    parser.add_argument("--euler-steps", type=int, default=3)
    parser.add_argument("--render-dir", type=str, default=None)
    parser.add_argument("--out-json", type=str, default=None)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    policy, world_model, real_env, cfg, norm_stats, step = load_checkpoint_for_eval(
        args.ckpt, project_root=root, use_ema=not args.no_ema, device=args.device
    )
    eval_lib = MotionLibTorch(args.eval_cache, load_to_device=True, device=real_env.device)
    controller = UnifiedController(
        policy=policy,
        world_model=world_model,
        flow_mean=torch.as_tensor(norm_stats["flow_mean"]),
        flow_std=torch.as_tensor(norm_stats["flow_std"]),
        kp_mean=torch.as_tensor(norm_stats["kp_mean"]),
        kp_std=torch.as_tensor(norm_stats["kp_std"]),
        chunk_horizon=cfg.model.chunk_horizon,
        flow_state_dim=cfg.model.flow_state_dim,
        use_bf16=cfg.train.use_bf16,
    )

    results: dict[str, object] = {"ckpt": args.ckpt, "step": step, "eval_cache": args.eval_cache}

    if "tracking" in args.tasks:
        res_t = evaluate_tracking(
            controller, real_env, eval_lib, t0=1.0, num_euler_steps=1, max_clips=args.max_clips, max_steps=args.max_steps
        )
        print("[Tracking]", res_t, flush=True)
        results["tracking"] = res_t

    if "sparse" in args.tasks:
        sparse_res: dict[str, dict[str, float]] = {}
        for mode in ["5pt", "3pt", "1pt", "6pt"]:
            res_s = evaluate_sparse_keypoints(
                controller, real_env, eval_lib, mode=mode, num_euler_steps=args.euler_steps, max_clips=args.max_clips, max_steps=args.max_steps
            )
            print(f"[Sparse {mode}]", res_s, flush=True)
            sparse_res[mode] = res_s
        results["sparse"] = sparse_res

    if "unconditional" in args.tasks:
        res_u_nom = evaluate_unconditional(
            controller, real_env, eval_lib, num_euler_steps=args.euler_steps, n_rollouts=args.uncond_rollouts, perturb_vel=0.0
        )
        res_u_pert = evaluate_unconditional(
            controller, real_env, eval_lib, num_euler_steps=args.euler_steps, n_rollouts=args.uncond_rollouts, perturb_vel=3.0
        )
        print("[Unconditional Nominal]", res_u_nom, flush=True)
        print("[Unconditional Perturbed 3m/s]", res_u_pert, flush=True)
        results["unconditional_nominal"] = res_u_nom
        results["unconditional_perturbed"] = res_u_pert

    if args.render_dir is not None:
        from dynaflow_plus.eval.render_video import rollout_and_render

        rdir = Path(args.render_dir)
        rdir.mkdir(parents=True, exist_ok=True)
        rollout_and_render(controller, real_env, eval_lib, "tracking", rdir / "tracking.mp4", clip_idx=0, num_euler_steps=1)
        rollout_and_render(controller, real_env, eval_lib, "5pt", rdir / "sparse_5pt.mp4", clip_idx=0, num_euler_steps=args.euler_steps)
        rollout_and_render(controller, real_env, eval_lib, "unconditional", rdir / "uncond_nominal.mp4", num_euler_steps=args.euler_steps)
        rollout_and_render(controller, real_env, eval_lib, "unconditional", rdir / "uncond_perturbed.mp4", num_euler_steps=args.euler_steps, perturb_vel=3.0)

    if args.out_json is not None:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2))
        print(f"Saved evaluation results to {out_p}")


if __name__ == "__main__":
    main()
