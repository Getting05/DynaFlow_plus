"""Sparse keypoint-conditioned generation evaluation (Paper Table II)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from dynaflow_plus.data.motion_lib import MotionLibJAX
from dynaflow_plus.inference.controller import UnifiedController
from dynaflow_plus.sim.coords import tilt_angle_rad
from dynaflow_plus.sim.g1_constants import KEYPOINT_MASKS, NUM_JOINTS
from dynaflow_plus.sim.mjx_env import G1MJXEnv


def evaluate_sparse_keypoints(
    controller: UnifiedController,
    env: G1MJXEnv,
    eval_lib: MotionLibJAX,
    mode: str = "5pt",
    num_euler_steps: int = 3,
    kp_lookahead: int = 7,
    height_thresh: float = 0.35,
    tilt_deg_thresh: float = 60.0,
    max_clips: int | None = None,
    batch_size: int = 64,
    seed: int = 0,
) -> dict[str, float]:
    """Evaluate 1pt / 3pt / 5pt / 6pt sparse keypoint generation from t0 = 0."""
    assert mode in KEYPOINT_MASKS and mode != "unconditional", f"Invalid sparse mode: {mode}"
    H = controller.H
    n_clips = eval_lib.num_clips if max_clips is None else min(eval_lib.num_clips, max_clips)
    clip_ids_all = np.arange(n_clips, dtype=np.int32)
    mask_vec = jnp.asarray(KEYPOINT_MASKS[mode], dtype=jnp.float32)
    mask_np = np.asarray(KEYPOINT_MASKS[mode], dtype=np.float32)
    n_active_kp = float(np.sum(mask_np))

    @jax.jit
    def eval_chunk_step(qpos, qvel, prev_act, frames, c_ids, rng):
        B = qpos.shape[0]
        ref_q, _, _ = eval_lib.get_segment(frames + 1, c_ids, H)
        # Future keypoint target 0.14 s ahead (no dense reference passed, t0 = 0.0)
        kp_p, kp_v = eval_lib.get_kp_targets(frames, c_ids, kp_lookahead)
        mask_b = jnp.broadcast_to(mask_vec[None, :], (B, 6))
        actions = controller.predict_chunk(
            qpos, qvel, prev_act, None, None, kp_p, kp_v, mask_b, 0.0, num_euler_steps, rng
        )
        init_data = jax.vmap(env.make_data)(qpos, qvel)

        def step_with_kp(d, a):
            d_n, tr = env.control_step(d, a)
            return d_n, (tr.qpos, d_n.site_xpos[env.kp_site_ids])

        def rollout_one(d0, a_seq):
            d_end, (qs, kps) = jax.lax.scan(step_with_kp, d0, a_seq)
            return d_end, qs, kps

        final_data, pred_qs, pred_kps = jax.vmap(rollout_one)(init_data, actions)

        # Reference keypoints at the executed steps frames + 1..H
        offsets = jnp.arange(1, H + 1, dtype=jnp.int32)[None, :]
        idx = jnp.clip(
            frames[:, None] + offsets,
            eval_lib.clip_start[c_ids][:, None],
            eval_lib.clip_end[c_ids][:, None],
        )
        ref_kps = eval_lib.kp_pos[idx]  # (B, H, 6, 3)

        g_kp_err = jnp.linalg.norm(pred_kps - ref_kps, axis=-1)  # (B, H, 6)
        g_mpkpe = jnp.sum(g_kp_err * mask_vec[None, None, :], axis=-1) / n_active_kp

        rel_pred_kp = pred_kps - pred_qs[:, :, None, 0:3]
        rel_ref_kp = ref_kps - ref_q[:, :, None, 0:3]
        l_kp_err = jnp.linalg.norm(rel_pred_kp - rel_ref_kp, axis=-1)
        # Pelvis-relative MPKPE excludes pelvis (index 0) for 3pt/5pt/6pt
        non_pelvis_mask = mask_vec.at[0].set(0.0)
        n_non_pelvis = jnp.maximum(jnp.sum(non_pelvis_mask), 1.0)
        l_mpkpe = jnp.sum(l_kp_err * non_pelvis_mask[None, None, :], axis=-1) / n_non_pelvis

        h_err = jnp.abs(pred_qs[..., 2] - ref_q[..., 2])
        t_err = tilt_angle_rad(pred_qs[..., 3:7], ref_q[..., 3:7])
        failed = (
            (h_err > height_thresh)
            | (t_err > jnp.deg2rad(tilt_deg_thresh))
            | (~jnp.all(jnp.isfinite(pred_qs), axis=-1))
        )
        return final_data.qpos, final_data.qvel, actions[:, -1, :], l_mpkpe, g_mpkpe, failed

    rng = jax.random.PRNGKey(seed)
    clip_failed = np.zeros(n_clips, dtype=bool)
    sum_mpkpe = 0.0
    sum_gmpkpe = 0.0
    total_steps = 0

    for b0 in range(0, n_clips, batch_size):
        b1 = min(b0 + batch_size, n_clips)
        c_batch = clip_ids_all[b0:b1]
        B = len(c_batch)
        starts = eval_lib.clip_start_np[c_batch]
        ends = eval_lib.clip_end_np[c_batch]
        max_len = int(np.max(ends - starts))

        frames = starts.copy()
        qpos = eval_lib.qpos_np[frames].copy()
        qvel = eval_lib.qvel_np[frames].copy()
        prev_act = np.zeros((B, NUM_JOINTS), dtype=np.float32)

        for _ in range(0, max_len, H):
            active = (frames + H) <= ends
            if not np.any(active):
                break
            rng, k = jax.random.split(rng)
            nq, ndq, npa, l_err, g_err, failed = eval_chunk_step(
                jnp.asarray(qpos),
                jnp.asarray(qvel),
                jnp.asarray(prev_act),
                jnp.asarray(frames),
                jnp.asarray(c_batch),
                k,
            )
            nq, ndq, npa, l_err, g_err, failed = jax.device_get((nq, ndq, npa, l_err, g_err, failed))

            for i in range(B):
                if not active[i]:
                    continue
                valid_h = min(H, int(ends[i] - frames[i]))
                if valid_h <= 0:
                    continue
                if np.any(failed[i, :valid_h]):
                    clip_failed[b0 + i] = True
                sum_mpkpe += float(np.sum(l_err[i, :valid_h]))
                sum_gmpkpe += float(np.sum(g_err[i, :valid_h]))
                total_steps += valid_h

            any_fail = failed.any(axis=1)
            next_frames = np.minimum(frames + H, ends)
            qpos = np.where(any_fail[:, None], eval_lib.qpos_np[next_frames], nq)
            qvel = np.where(any_fail[:, None], eval_lib.qvel_np[next_frames], ndq)
            prev_act = np.where(any_fail[:, None], 0.0, npa)
            frames = next_frames

    sr = 100.0 * float(np.mean(~clip_failed))
    gmpkpe_mm = 1000.0 * sum_gmpkpe / max(total_steps, 1)
    mpkpe_mm = float("nan") if mode == "1pt" else 1000.0 * sum_mpkpe / max(total_steps, 1)
    return {
        "mode": mode,
        "euler_steps": float(num_euler_steps),
        "n_clips": float(n_clips),
        "SR_pct": sr,
        "MPKPE_mm": mpkpe_mm,
        "G_MPKPE_mm": gmpkpe_mm,
    }
