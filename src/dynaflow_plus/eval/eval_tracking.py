"""Motion tracking evaluation (Paper Table I): SR (%), MPJPE (mm), G-MPJPE (mm)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from dynaflow_plus.data.motion_lib import MotionLibJAX
from dynaflow_plus.inference.controller import UnifiedController
from dynaflow_plus.sim.coords import tilt_angle_rad
from dynaflow_plus.sim.g1_constants import KEYPOINT_MASKS, NUM_JOINTS
from dynaflow_plus.sim.mjx_env import G1MJXEnv


def evaluate_tracking(
    controller: UnifiedController,
    env: G1MJXEnv,
    eval_lib: MotionLibJAX,
    t0: float = 1.0,
    num_euler_steps: int = 1,
    kp_lookahead: int = 7,
    height_thresh: float = 0.35,
    tilt_deg_thresh: float = 60.0,
    max_clips: int | None = None,
    batch_size: int = 64,
    seed: int = 0,
) -> dict[str, float]:
    """Closed-loop full-body motion tracking evaluation matching Paper Sec V-B."""
    H = controller.H
    n_clips = eval_lib.num_clips if max_clips is None else min(eval_lib.num_clips, max_clips)
    clip_ids_all = np.arange(n_clips, dtype=np.int32)
    mask_full = jnp.asarray(KEYPOINT_MASKS["6pt"], dtype=jnp.float32)

    @jax.jit
    def eval_chunk_step(qpos, qvel, prev_act, frames, c_ids, rng):
        B = qpos.shape[0]
        ref_q, ref_dq, ref_body = eval_lib.get_segment(frames + 1, c_ids, H)
        kp_p, kp_v = eval_lib.get_kp_targets(frames, c_ids, kp_lookahead)
        mask_b = jnp.broadcast_to(mask_full[None, :], (B, 6))
        actions = controller.predict_chunk(
            qpos, qvel, prev_act, ref_q, ref_dq, kp_p, kp_v, mask_b, t0, num_euler_steps, rng
        )
        init_data = jax.vmap(env.make_data)(qpos, qvel)
        final_data, traces = jax.vmap(env.rollout_chunk)(init_data, actions)

        # Errors vs reference over H steps
        g_err = jnp.linalg.norm(traces.body_pos - ref_body, axis=-1)  # (B, H, 14)
        rel_pred = traces.body_pos - traces.qpos[:, :, None, 0:3]
        rel_ref = ref_body - ref_q[:, :, None, 0:3]
        l_err = jnp.linalg.norm(rel_pred - rel_ref, axis=-1)          # (B, H, 14)

        h_err = jnp.abs(traces.qpos[..., 2] - ref_q[..., 2])
        t_err = tilt_angle_rad(traces.qpos[..., 3:7], ref_q[..., 3:7])
        failed = (
            (h_err > height_thresh)
            | (t_err > jnp.deg2rad(tilt_deg_thresh))
            | (~jnp.all(jnp.isfinite(traces.qpos), axis=-1))
        )  # (B, H)

        return (
            final_data.qpos,
            final_data.qvel,
            actions[:, -1, :],
            jnp.mean(l_err, axis=-1),
            jnp.mean(g_err, axis=-1),
            failed,
        )

    rng = jax.random.PRNGKey(seed)
    clip_failed = np.zeros(n_clips, dtype=bool)
    sum_mpjpe = 0.0
    sum_gmpjpe = 0.0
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

        for step_t in range(0, max_len, H):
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

            # Accumulate errors only on active frames
            for i in range(B):
                if not active[i]:
                    continue
                valid_h = min(H, int(ends[i] - frames[i]))
                if valid_h <= 0:
                    continue
                if np.any(failed[i, :valid_h]):
                    clip_failed[b0 + i] = True
                sum_mpjpe += float(np.sum(l_err[i, :valid_h]))
                sum_gmpjpe += float(np.sum(g_err[i, :valid_h]))
                total_steps += valid_h

            # Paper Sec V-B: reset to reference on failure
            any_fail = failed.any(axis=1)
            next_frames = np.minimum(frames + H, ends)
            qpos = np.where(any_fail[:, None], eval_lib.qpos_np[next_frames], nq)
            qvel = np.where(any_fail[:, None], eval_lib.qvel_np[next_frames], ndq)
            prev_act = np.where(any_fail[:, None], 0.0, npa)
            frames = next_frames

    sr = 100.0 * float(np.mean(~clip_failed))
    mpjpe_mm = 1000.0 * sum_mpjpe / max(total_steps, 1)
    gmpjpe_mm = 1000.0 * sum_gmpjpe / max(total_steps, 1)
    return {
        "n_clips": float(n_clips),
        "SR_pct": sr,
        "MPJPE_mm": mpjpe_mm,
        "G_MPJPE_mm": gmpjpe_mm,
    }
