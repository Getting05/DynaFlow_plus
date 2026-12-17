"""Multiprocess converter for Unitree G1 BONES-SEED 120Hz CSVs -> 50Hz FK-cached .npz."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import mujoco
import numpy as np
import torch
from tqdm import tqdm

from dynaflow_plus.data.converters import load_bones_seed_g1_csv
from dynaflow_plus.sim.coords import build_keypoint_condition, encode_segment
from dynaflow_plus.sim.g1_constants import (
    COVERAGE_BODY_NAMES,
    KEYPOINT_SITE_NAMES,
    TRACKED_BODY_NAMES,
)

_WORKER_MODEL = None
_WORKER_DATA = None
_WORKER_IDS = None


def _init_worker(scene_xml: str) -> None:
    global _WORKER_MODEL, _WORKER_DATA, _WORKER_IDS
    _WORKER_MODEL = mujoco.MjModel.from_xml_path(scene_xml)
    _WORKER_DATA = mujoco.MjData(_WORKER_MODEL)
    tracked = np.array(
        [mujoco.mj_name2id(_WORKER_MODEL, mujoco.mjtObj.mjOBJ_BODY, n) for n in TRACKED_BODY_NAMES],
        dtype=np.int32,
    )
    kps = np.array(
        [mujoco.mj_name2id(_WORKER_MODEL, mujoco.mjtObj.mjOBJ_SITE, n) for n in KEYPOINT_SITE_NAMES],
        dtype=np.int32,
    )
    covs = np.array(
        [mujoco.mj_name2id(_WORKER_MODEL, mujoco.mjtObj.mjOBJ_BODY, n) for n in COVERAGE_BODY_NAMES],
        dtype=np.int32,
    )
    _WORKER_IDS = (tracked, kps, covs)


def _process_one(args_tuple: tuple[str, str, int]):
    csv_path, euler_seq, min_frames = args_tuple
    p = Path(csv_path)
    try:
        qpos, qvel = load_bones_seed_g1_csv(p, src_fps=120.0, target_fps=50.0, euler_seq=euler_seq)
    except Exception:
        return None
    if qpos.shape[0] < min_frames:
        return None
    if not (np.all(np.isfinite(qpos)) and np.all(np.isfinite(qvel))):
        return None

    tracked, kps, covs = _WORKER_IDS
    T = qpos.shape[0]
    body_pos = np.empty((T, len(tracked), 3), dtype=np.float32)
    kp_pos = np.empty((T, len(kps), 3), dtype=np.float32)
    cov_pos = np.empty((T, len(covs), 3), dtype=np.float32)
    for t in range(T):
        _WORKER_DATA.qpos[:] = qpos[t]
        _WORKER_DATA.qvel[:] = qvel[t]
        mujoco.mj_kinematics(_WORKER_MODEL, _WORKER_DATA)
        body_pos[t] = _WORKER_DATA.xpos[tracked]
        kp_pos[t] = _WORKER_DATA.site_xpos[kps]
        cov_pos[t] = _WORKER_DATA.xpos[covs]
    kp_vel = np.gradient(kp_pos, 0.02, axis=0).astype(np.float32)
    return (p.stem, qpos, qvel, body_pos, kp_pos, kp_vel, cov_pos)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 8))
    parser.add_argument("--euler-seq", type=str, default="xyz")
    parser.add_argument("--bin-frames", type=int, default=50)
    parser.add_argument("--min-frames", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    scene_xml = str(root / "assets/g1/scene.xml")

    files = sorted(Path(args.input_dir).rglob("*.csv"))
    files = [f for f in files if "lafan" not in f.name.lower()]
    if args.max_clips is not None and len(files) > args.max_clips:
        rng = np.random.default_rng(args.seed)
        sel = sorted(rng.choice(len(files), size=args.max_clips, replace=False))
        files = [files[i] for i in sel]

    print(f"Converting {len(files)} BONES-SEED clips with {args.workers} workers (euler={args.euler_seq})...")
    tasks = [(str(f), args.euler_seq, args.min_frames) for f in files]

    qpos_l, qvel_l, body_l, kpp_l, kpv_l, cov_l = [], [], [], [], [], []
    names, lens = [], []

    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=_init_worker, initargs=(scene_xml,)
    ) as ex:
        for res in tqdm(ex.map(_process_one, tasks, chunksize=8), total=len(tasks)):
            if res is None:
                continue
            stem, q, dq, bp, kp, kv, cp = res
            names.append(stem)
            lens.append(q.shape[0])
            qpos_l.append(q)
            qvel_l.append(dq)
            body_l.append(bp)
            kpp_l.append(kp)
            kpv_l.append(kv)
            cov_l.append(cp)

    assert len(lens) > 0, "No valid BONES-SEED clips converted!"
    qpos_all = np.concatenate(qpos_l, axis=0)
    qvel_all = np.concatenate(qvel_l, axis=0)
    body_all = np.concatenate(body_l, axis=0)
    kp_pos_all = np.concatenate(kpp_l, axis=0)
    kp_vel_all = np.concatenate(kpv_l, axis=0)
    cov_all = np.concatenate(cov_l, axis=0)

    clip_len = np.asarray(lens, dtype=np.int32)
    clip_start = np.zeros_like(clip_len)
    if len(clip_len) > 1:
        clip_start[1:] = np.cumsum(clip_len[:-1])
    clip_end = clip_start + clip_len - 1
    num_frames = int(qpos_all.shape[0])
    frame_to_clip = np.repeat(np.arange(len(clip_len), dtype=np.int32), clip_len)

    bin_starts_l, bin_ends_l, bin_clips_l = [], [], []
    frame_to_bin = np.zeros(num_frames, dtype=np.int32)
    for c_idx in range(len(clip_len)):
        s0, e0, length = int(clip_start[c_idx]), int(clip_end[c_idx]), int(clip_len[c_idx])
        n_bins = max(1, int(np.ceil(length / args.bin_frames)))
        for b in range(n_bins):
            bs = s0 + b * args.bin_frames
            be = min(bs + args.bin_frames - 1, e0)
            b_id = len(bin_starts_l)
            bin_starts_l.append(bs)
            bin_ends_l.append(be)
            bin_clips_l.append(c_idx)
            frame_to_bin[bs : be + 1] = b_id

    rng = np.random.default_rng(0)
    sample_n = min(30000, num_frames)
    sample_idx = rng.choice(num_frames, size=sample_n, replace=False)
    sample_ends = clip_end[frame_to_clip[sample_idx]]
    offsets_h = np.arange(1, 6, dtype=np.int32)[None, :]
    seg_idx = np.minimum(sample_idx[:, None] + offsets_h, sample_ends[:, None])
    with torch.no_grad():
        seg_enc = encode_segment(
            torch.from_numpy(qpos_all[seg_idx]),
            torch.from_numpy(qvel_all[seg_idx]),
            torch.from_numpy(qpos_all[sample_idx]),
        ).numpy()
    flow_flat = seg_enc.reshape(-1, seg_enc.shape[-1])
    flow_mean = flow_flat.mean(axis=0).astype(np.float32)
    flow_std = np.maximum(flow_flat.std(axis=0), 0.05).astype(np.float32)

    kp_idx = np.minimum(sample_idx + 7, sample_ends)
    ones_mask = torch.ones((sample_n, kp_pos_all.shape[1]), dtype=torch.float32)
    with torch.no_grad():
        c_raw = (
            build_keypoint_condition(
                torch.from_numpy(kp_pos_all[kp_idx]),
                torch.from_numpy(kp_vel_all[kp_idx]),
                torch.from_numpy(qpos_all[sample_idx]),
                ones_mask,
            )
            .numpy()
            .reshape(sample_n, kp_pos_all.shape[1], 7)[..., :6]
        )
    kp_mean = c_raw.mean(axis=0).astype(np.float32)
    kp_std = np.maximum(c_raw.std(axis=0), 0.05).astype(np.float32)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        qpos=qpos_all,
        qvel=qvel_all,
        body_pos=body_all,
        kp_pos=kp_pos_all,
        kp_vel=kp_vel_all,
        cov_pos=cov_all,
        clip_start=clip_start,
        clip_end=clip_end,
        clip_len=clip_len,
        clip_names=np.asarray(names),
        frame_to_clip=frame_to_clip,
        frame_to_bin=frame_to_bin,
        bin_starts=np.asarray(bin_starts_l, dtype=np.int32),
        bin_ends=np.asarray(bin_ends_l, dtype=np.int32),
        bin_clips=np.asarray(bin_clips_l, dtype=np.int32),
        flow_mean=flow_mean,
        flow_std=flow_std,
        kp_mean=kp_mean,
        kp_std=kp_std,
    )
    print(f"Saved {out}: {len(clip_len)} clips, {num_frames} frames ({num_frames/50/3600:.2f} h), {len(bin_starts_l)} bins")


if __name__ == "__main__":
    main()
