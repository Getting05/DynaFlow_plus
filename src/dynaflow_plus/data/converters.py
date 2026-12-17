"""Convert G1 29-DoF motion CSVs (LAFAN1/AMASS 30Hz and BONES-SEED 120Hz) to 50Hz FK-cached .npz."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from tqdm import tqdm

from dynaflow_plus.sim.coords import build_keypoint_condition, encode_segment
from dynaflow_plus.sim.mjx_env import G1MJXEnv


def _so3_log(R: np.ndarray) -> np.ndarray:
    """Batch (T, 3, 3) rotation matrices -> (T, 3) axis-angle rotation vectors."""
    return Rotation.from_matrix(R).as_rotvec().astype(np.float32)


def _quat_wxyz_to_rotmat_np(q: np.ndarray) -> np.ndarray:
    # scipy uses xyzw
    q_xyzw = np.concatenate([q[:, 1:4], q[:, 0:1]], axis=-1)
    return Rotation.from_quat(q_xyzw).as_matrix().astype(np.float32)


def _fix_quat_continuity(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    dots = np.sum(out[1:] * out[:-1], axis=-1)
    flips = np.cumprod(np.where(dots < 0.0, -1.0, 1.0))
    out[1:] *= flips[:, None]
    norms = np.linalg.norm(out, axis=-1, keepdims=True)
    return out / np.maximum(norms, 1e-8)


def _resample_and_differentiate(
    root_pos: np.ndarray,
    root_quat_wxyz: np.ndarray,
    joint_pos: np.ndarray,
    src_fps: float,
    target_fps: float = 50.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample (T_src, ...) to target_fps and compute MuJoCo (qpos[36], qvel[35])."""
    T_src = root_pos.shape[0]
    if T_src < 3:
        raise ValueError(f"Clip too short ({T_src} frames)")

    dt = 1.0 / target_fps
    dur = (T_src - 1) / src_fps
    n = int(np.floor(dur * target_fps)) + 1
    if n < 3:
        raise ValueError(f"Resampled clip too short ({n} frames)")

    t_src = np.arange(T_src, dtype=np.float64) / src_fps
    t_dst = np.minimum(np.arange(n, dtype=np.float64) * dt, t_src[-1])

    # Linear interpolation for positions & joint angles
    idx_hi = np.clip(np.searchsorted(t_src, t_dst, side="right"), 1, T_src - 1)
    idx_lo = idx_hi - 1
    alpha = ((t_dst - t_src[idx_lo]) / np.maximum(t_src[idx_hi] - t_src[idx_lo], 1e-12))[:, None]

    p = ((1.0 - alpha) * root_pos[idx_lo] + alpha * root_pos[idx_hi]).astype(np.float32)
    j = ((1.0 - alpha) * joint_pos[idx_lo] + alpha * joint_pos[idx_hi]).astype(np.float32)

    # SLERP for root orientation
    q_cont = _fix_quat_continuity(root_quat_wxyz.astype(np.float64))
    q_xyzw = np.concatenate([q_cont[:, 1:4], q_cont[:, 0:1]], axis=-1)
    slerp = Slerp(t_src, Rotation.from_quat(q_xyzw))
    q_dst_xyzw = slerp(t_dst).as_quat()
    q_dst_wxyz = np.concatenate([q_dst_xyzw[:, 3:4], q_dst_xyzw[:, 0:3]], axis=-1)
    q_dst_wxyz = _fix_quat_continuity(q_dst_wxyz).astype(np.float32)

    # Velocities in MuJoCo freejoint convention:
    # qvel[0:3] = world linear vel, qvel[3:6] = body-local angular vel, qvel[6:35] = joint vel
    v_world = np.gradient(p, dt, axis=0).astype(np.float32)
    qd = np.gradient(j, dt, axis=0).astype(np.float32)

    R = _quat_wxyz_to_rotmat_np(q_dst_wxyz)  # body->world
    w_world = np.zeros_like(p, dtype=np.float32)
    w_world[1:-1] = _so3_log(np.einsum("tij,tkj->tik", R[2:], R[:-2])) / (2.0 * dt)
    w_world[0] = _so3_log((R[1] @ R[0].T)[None])[0] / dt
    w_world[-1] = _so3_log((R[-1] @ R[-2].T)[None])[0] / dt
    # Convert world angular vel to body-local angular vel: w_local = R^T @ w_world
    w_local = np.einsum("tji,tj->ti", R, w_world).astype(np.float32)

    qpos = np.concatenate([p, q_dst_wxyz, j], axis=-1).astype(np.float32)
    qvel = np.concatenate([v_world, w_local, qd], axis=-1).astype(np.float32)
    return qpos, qvel


def load_headerless_g1_csv(
    csv_path: str | Path, src_fps: float = 30.0, target_fps: float = 50.0
) -> tuple[np.ndarray, np.ndarray]:
    """Load LAFAN1/AMASS headerless CSV: root_pos(3), root_quat_xyzw(4), joint_pos(29)."""
    raw = np.loadtxt(csv_path, delimiter=",", dtype=np.float32)
    if raw.ndim == 1:
        raw = raw[None, :]
    p = raw[:, 0:3]
    q_xyzw = raw[:, 3:7]
    q_wxyz = np.concatenate([q_xyzw[:, 3:4], q_xyzw[:, 0:3]], axis=-1)
    j = raw[:, 7:36]
    return _resample_and_differentiate(p, q_wxyz, j, src_fps=src_fps, target_fps=target_fps)


def load_bones_seed_g1_csv(
    csv_path: str | Path,
    src_fps: float = 120.0,
    target_fps: float = 50.0,
    euler_seq: str = "xyz",
    pos_scale: float = 0.01,
    angle_scale: float = np.pi / 180.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Load BONES-SEED 120Hz CSV with header: Frame, root_tXYZ(cm), root_rXYZ(deg), 29 joints(deg)."""
    raw = np.loadtxt(csv_path, delimiter=",", skiprows=1, dtype=np.float32)
    if raw.ndim == 1:
        raw = raw[None, :]
    p = raw[:, 1:4] * pos_scale
    euler_rad = raw[:, 4:7] * angle_scale
    q_xyzw = Rotation.from_euler(euler_seq, euler_rad, degrees=False).as_quat()
    q_wxyz = np.concatenate([q_xyzw[:, 3:4], q_xyzw[:, 0:3]], axis=-1).astype(np.float32)
    j = raw[:, 7:36] * angle_scale
    return _resample_and_differentiate(p, q_wxyz, j, src_fps=src_fps, target_fps=target_fps)


def build_motion_cache(
    csv_files: Sequence[str | Path],
    out_path: str | Path,
    env: G1MJXEnv,
    fmt: str = "headerless_30hz",
    bin_frames: int = 50,
    kp_lookahead: int = 7,
    min_clip_frames: int = 30,
    bones_euler_seq: str = "xyz",
) -> Path:
    """Preprocess motion CSVs into a single 50Hz FK-cached .npz library with normalization stats."""
    import jax.numpy as jnp

    qpos_list, qvel_list = [], []
    body_list, kp_pos_list, kp_vel_list, cov_list = [], [], [], []
    clip_names, clip_lens = [], []
    dt = 0.02

    for path in tqdm(csv_files, desc=f"Building {Path(out_path).name}"):
        p = Path(path)
        try:
            if fmt == "headerless_30hz":
                qpos, qvel = load_headerless_g1_csv(p, src_fps=30.0, target_fps=50.0)
            elif fmt == "bones_120hz":
                qpos, qvel = load_bones_seed_g1_csv(
                    p, src_fps=120.0, target_fps=50.0, euler_seq=bones_euler_seq
                )
            else:
                raise ValueError(f"Unknown format: {fmt}")
        except Exception as exc:
            print(f"[WARN] Skipping {p.name}: {exc}")
            continue

        if qpos.shape[0] < min_clip_frames:
            continue
        if not (np.all(np.isfinite(qpos)) and np.all(np.isfinite(qvel))):
            print(f"[WARN] Skipping non-finite clip {p.name}")
            continue

        body_pos, kp_pos, cov_pos = env.forward_kinematics_cpu(qpos, qvel)
        kp_vel = np.gradient(kp_pos, dt, axis=0).astype(np.float32)

        qpos_list.append(qpos)
        qvel_list.append(qvel)
        body_list.append(body_pos)
        kp_pos_list.append(kp_pos)
        kp_vel_list.append(kp_vel)
        cov_list.append(cov_pos)
        clip_names.append(p.stem)
        clip_lens.append(qpos.shape[0])

    assert len(clip_lens) > 0, "No valid motion clips loaded!"

    qpos_all = np.concatenate(qpos_list, axis=0)
    qvel_all = np.concatenate(qvel_list, axis=0)
    body_all = np.concatenate(body_list, axis=0)
    kp_pos_all = np.concatenate(kp_pos_list, axis=0)
    kp_vel_all = np.concatenate(kp_vel_list, axis=0)
    cov_all = np.concatenate(cov_list, axis=0)

    clip_len = np.asarray(clip_lens, dtype=np.int32)
    clip_start = np.zeros_like(clip_len)
    if len(clip_len) > 1:
        clip_start[1:] = np.cumsum(clip_len[:-1])
    clip_end = clip_start + clip_len - 1
    num_frames = int(qpos_all.shape[0])

    frame_to_clip = np.repeat(np.arange(len(clip_len), dtype=np.int32), clip_len)

    # 1-second bins per clip
    bin_starts_l, bin_ends_l, bin_clips_l = [], [], []
    frame_to_bin = np.zeros(num_frames, dtype=np.int32)
    for c_idx in range(len(clip_len)):
        s0 = int(clip_start[c_idx])
        e0 = int(clip_end[c_idx])
        length = int(clip_len[c_idx])
        n_bins = max(1, int(np.ceil(length / bin_frames)))
        for b in range(n_bins):
            bs = s0 + b * bin_frames
            be = min(bs + bin_frames - 1, e0)
            b_id = len(bin_starts_l)
            bin_starts_l.append(bs)
            bin_ends_l.append(be)
            bin_clips_l.append(c_idx)
            frame_to_bin[bs : be + 1] = b_id

    bin_starts = np.asarray(bin_starts_l, dtype=np.int32)
    bin_ends = np.asarray(bin_ends_l, dtype=np.int32)
    bin_clips = np.asarray(bin_clips_l, dtype=np.int32)

    # Compute normalization statistics on up to 20,000 uniformly sampled frames
    rng = np.random.default_rng(0)
    sample_n = min(20000, num_frames)
    sample_idx = rng.choice(num_frames, size=sample_n, replace=False)
    sample_clips = frame_to_clip[sample_idx]
    sample_ends = clip_end[sample_clips]

    # Sample H=5 heading-frame segments
    offsets_h = np.arange(1, 6, dtype=np.int32)[None, :]
    seg_idx = np.minimum(sample_idx[:, None] + offsets_h, sample_ends[:, None])
    seg_enc = np.asarray(
        encode_segment(
            jnp.asarray(qpos_all[seg_idx]),
            jnp.asarray(qvel_all[seg_idx]),
            jnp.asarray(qpos_all[sample_idx]),
        )
    )  # (sample_n, 5, 73)
    flow_flat = seg_enc.reshape(-1, seg_enc.shape[-1])
    flow_mean = flow_flat.mean(axis=0).astype(np.float32)
    flow_std = np.maximum(flow_flat.std(axis=0), 0.05).astype(np.float32)

    # Sample keypoint targets at +kp_lookahead steps in heading frame
    kp_idx = np.minimum(sample_idx + kp_lookahead, sample_ends)
    ones_mask = jnp.ones((sample_n, kp_pos_all.shape[1]), dtype=jnp.float32)
    c_raw = np.asarray(
        build_keypoint_condition(
            jnp.asarray(kp_pos_all[kp_idx]),
            jnp.asarray(kp_vel_all[kp_idx]),
            jnp.asarray(qpos_all[sample_idx]),
            ones_mask,
        )
    ).reshape(sample_n, kp_pos_all.shape[1], 7)[..., :6]  # (sample_n, 6, 6)
    kp_mean = c_raw.mean(axis=0).astype(np.float32)
    kp_std = np.maximum(c_raw.std(axis=0), 0.05).astype(np.float32)

    out = Path(out_path)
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
        clip_names=np.asarray(clip_names),
        frame_to_clip=frame_to_clip,
        frame_to_bin=frame_to_bin,
        bin_starts=bin_starts,
        bin_ends=bin_ends,
        bin_clips=bin_clips,
        flow_mean=flow_mean,
        flow_std=flow_std,
        kp_mean=kp_mean,
        kp_std=kp_std,
    )
    hours = num_frames / 50.0 / 3600.0
    print(f"Saved {out}: {len(clip_len)} clips, {num_frames} frames ({hours:.2f} h), {len(bin_starts)} bins")
    return out
