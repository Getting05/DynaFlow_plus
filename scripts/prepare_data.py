"""Build 50Hz FK-cached .npz motion libraries for single-clip, LAFAN1, AMASS, and BONES-SEED."""

from __future__ import annotations

import argparse
from pathlib import Path

from dynaflow_plus.config import SimConfig
from dynaflow_plus.data.converters import build_motion_cache
from dynaflow_plus.sim.real_env import G1RealEnv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["single_lafan1", "lafan1", "amass_train", "amass_heldout", "bones_seed"])
    parser.add_argument("--input-dir", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--bones-euler-seq", type=str, default="xyz")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    env = G1RealEnv(SimConfig(backend="cpu"), project_root=root, device="cpu")

    if args.dataset == "single_lafan1":
        in_dir = Path(args.input_dir or "/root/code/supermimic_vibed/data/lafan1_g1")
        files = [in_dir / "dance1_subject1.csv"]
        out = Path(args.out or root / "data/single_lafan1_50hz.npz")
        fmt = "headerless_30hz"
    elif args.dataset == "lafan1":
        in_dir = Path(args.input_dir or "/root/code/supermimic_vibed/data/lafan1_g1")
        files = sorted(in_dir.glob("*.csv"))
        out = Path(args.out or root / "data/lafan1_50hz.npz")
        fmt = "headerless_30hz"
    elif args.dataset == "amass_train":
        in_dir = Path(args.input_dir or "/root/code/supermimic_vibed/data/amass_g1_formal/train")
        files = sorted(in_dir.glob("*.csv"))
        out = Path(args.out or root / "data/amass_train_50hz.npz")
        fmt = "headerless_30hz"
    elif args.dataset == "amass_heldout":
        in_dir = Path(args.input_dir or "/root/code/supermimic_vibed/data/amass_g1_formal/heldout")
        files = sorted(in_dir.glob("*.csv"))
        out = Path(args.out or root / "data/amass_heldout_50hz.npz")
        fmt = "headerless_30hz"
    else:
        in_dir = Path(args.input_dir or str(root / "data/bones_seed_raw"))
        files = sorted(in_dir.rglob("*.csv"))
        out = Path(args.out or root / "data/bones_seed_50hz.npz")
        fmt = "bones_120hz"

    if args.max_clips is not None:
        files = files[: args.max_clips]
    print(f"Found {len(files)} CSV files for {args.dataset}")
    build_motion_cache(files, out, env, fmt=fmt, bones_euler_seq=args.bones_euler_seq)


if __name__ == "__main__":
    main()
