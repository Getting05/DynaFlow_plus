"""CLI entry point for DynaFlow+ training."""

from __future__ import annotations

import argparse
from pathlib import Path

from dynaflow_plus.config import Config
from dynaflow_plus.training.trainer import DynaFlowPlusTrainer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--resume", type=str, default=None, help="Optional checkpoint .pkl to resume")
    parser.add_argument("--total-iters", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--experiment-name", type=str, default=None)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = Config.from_yaml(args.config)
    if args.total_iters is not None:
        cfg.train.total_iters = args.total_iters
    if args.num_envs is not None:
        cfg.train.num_envs = args.num_envs
    if args.experiment_name is not None:
        cfg.train.experiment_name = args.experiment_name

    trainer = DynaFlowPlusTrainer(cfg, project_root=root, resume_from=args.resume)
    trainer.train()


if __name__ == "__main__":
    main()
