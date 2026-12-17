"""CLI entry point for DynaFlow+ (SuperMimic World Model) training."""

from __future__ import annotations

import argparse
from pathlib import Path

from dynaflow_plus.config import Config
from dynaflow_plus.training.trainer import DynaFlowPlusWMTrainer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--resume", type=str, default=None, help="Optional checkpoint .pt to resume")
    parser.add_argument("--total-iters", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--solver-iterations", type=int, default=None)
    parser.add_argument("--policy-batch-size", type=int, default=None)
    parser.add_argument("--train-cache", type=str, default=None)
    parser.add_argument("--eval-cache", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--experiment-name", type=str, default=None)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = Config.from_yaml(args.config)
    if args.total_iters is not None:
        cfg.train.total_iters = args.total_iters
    if args.num_envs is not None:
        cfg.train.num_envs = args.num_envs
        cfg.train.collect_num_envs = args.num_envs
        cfg.train.policy_batch_size = args.num_envs
    if args.solver_iterations is not None:
        cfg.sim.solver_iterations = args.solver_iterations
    if args.policy_batch_size is not None:
        cfg.train.policy_batch_size = args.policy_batch_size
    if args.train_cache is not None:
        cfg.data.train_cache = args.train_cache
    if args.eval_cache is not None:
        cfg.data.eval_cache = args.eval_cache
    if args.output_dir is not None:
        cfg.train.output_dir = args.output_dir
    if args.experiment_name is not None:
        cfg.train.experiment_name = args.experiment_name

    trainer = DynaFlowPlusWMTrainer(cfg, project_root=root, resume_from=args.resume)
    trainer.train()


if __name__ == "__main__":
    main()
