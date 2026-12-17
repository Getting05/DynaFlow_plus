"""Sparse keypoint-conditioned generation evaluation (Paper Table II)."""

from __future__ import annotations

import numpy as np
import torch

from dynaflow_plus.data.motion_lib import MotionLibTorch
from dynaflow_plus.inference.controller import UnifiedController
from dynaflow_plus.sim.coords import tilt_angle_rad
from dynaflow_plus.sim.g1_constants import KEYPOINT_MASKS, NUM_JOINTS
from dynaflow_plus.sim.real_env import G1RealEnv


@torch.no_grad()
def evaluate_sparse_keypoints(
    controller: UnifiedController,
    env: G1RealEnv,
    eval_lib: MotionLibTorch,
    mode: str = "5pt",
    num_euler_steps: int = 3,
    kp_lookahead: int = 7,
    height_thresh: float = 0.35,
    tilt_deg_thresh: float = 60.0,
    max_clips: int | None = None,
    max_steps: int | None = None,
    batch_size: int = 64,
    seed: int = 0,
) -> dict[str, float]:
    """Evaluate 1pt / 3pt / 5pt / 6pt sparse keypoint generation from t0 = 0 (ODE via WM)."""
    assert mode in KEYPOINT_MASKS and mode != "unconditional", f"Invalid sparse mode: {mode}"
    torch.manual_seed(seed)
    device = env.device
    H = controller.H
    n_clips = eval_lib.num_clips if max_clips is None else min(eval_lib.num_clips, max_clips)
    clip_ids_all = np.arange(n_clips, dtype=np.int64)
    mask_vec = torch.tensor(KEYPOINT_MASKS[mode], dtype=torch.float32, device=device)
    n_active_kp = float(mask_vec.sum().item())
    non_pelvis_mask = mask_vec.clone()
    non_pelvis_mask[0] = 0.0
    n_non_pelvis = float(max(non_pelvis_mask.sum().item(), 1.0))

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
        if max_steps is not None:
            max_len = min(max_len, int(max_steps))

        frames = starts.copy()
        qpos = torch.from_numpy(eval_lib.qpos_np[frames]).to(device=device, dtype=torch.float32)
        qvel = torch.from_numpy(eval_lib.qvel_np[frames]).to(device=device, dtype=torch.float32)
        prev_act = torch.zeros((B, NUM_JOINTS), dtype=torch.float32, device=device)

        env.init_batch(B)
        env.reset_batch(qpos, qvel)

        c_t = torch.from_numpy(c_batch).to(device=device, dtype=torch.long)
        mask_b = mask_vec.unsqueeze(0).expand(B, -1)
        ends_t = torch.from_numpy(ends).to(device=device, dtype=torch.long)

        batch_mpkpe = torch.zeros((), dtype=torch.float64, device=device)
        batch_gmpkpe = torch.zeros((), dtype=torch.float64, device=device)
        batch_steps = 0
        batch_failed = torch.zeros(B, dtype=torch.bool, device=device)

        for _ in range(0, max_len, H):
            active_np = (frames + H) <= ends
            if not np.any(active_np):
                break
            active_t = torch.from_numpy(active_np).to(device=device)
            f_t = torch.from_numpy(frames).to(device=device, dtype=torch.long)
            q_cur, dq_cur = env.get_batch_state()

            ref_q, _, _ = eval_lib.get_segment(f_t + 1, c_t, H)
            kp_p, kp_v = eval_lib.get_kp_targets(f_t, c_t, kp_lookahead)
            actions = controller.predict_chunk(
                q_cur, dq_cur, prev_act, None, None, kp_p, kp_v, mask_b, 0.0, num_euler_steps
            )

            q_list, kp_list = [], []
            for h in range(H):
                tr = env.step_batch(actions[:, h])
                kp_h, _ = env.get_batch_sites_and_cov()
                q_list.append(tr.qpos)
                kp_list.append(kp_h)
            pred_qpos = torch.stack(q_list, dim=1)
            pred_kps = torch.stack(kp_list, dim=1)

            offsets = torch.arange(1, H + 1, dtype=torch.long, device=device).unsqueeze(0)
            idx = torch.clamp(
                f_t.unsqueeze(1) + offsets,
                eval_lib.clip_start[c_t].unsqueeze(1),
                eval_lib.clip_end[c_t].unsqueeze(1),
            )
            ref_kps = eval_lib.kp_pos[idx]

            g_kp_err = torch.linalg.norm(pred_kps - ref_kps, dim=-1)
            g_mpkpe = torch.sum(g_kp_err * mask_vec.view(1, 1, -1), dim=-1) / n_active_kp

            rel_pred_kp = pred_kps - pred_qpos[:, :, None, 0:3]
            rel_ref_kp = ref_kps - ref_q[:, :, None, 0:3]
            l_kp_err = torch.linalg.norm(rel_pred_kp - rel_ref_kp, dim=-1)
            l_mpkpe = torch.sum(l_kp_err * non_pelvis_mask.view(1, 1, -1), dim=-1) / n_non_pelvis

            h_err = torch.abs(pred_qpos[..., 2] - ref_q[..., 2])
            t_err = tilt_angle_rad(pred_qpos[..., 3:7], ref_q[..., 3:7])
            failed = (
                (h_err > height_thresh)
                | (t_err > np.deg2rad(tilt_deg_thresh))
                | (~torch.all(torch.isfinite(pred_qpos), dim=-1))
            )

            h_idx = torch.arange(H, device=device).unsqueeze(0)
            valid_mask = active_t.unsqueeze(1) & ((f_t.unsqueeze(1) + h_idx) < ends_t.unsqueeze(1))
            batch_mpkpe += torch.sum(torch.where(valid_mask, l_mpkpe, torch.zeros_like(l_mpkpe))).double()
            batch_gmpkpe += torch.sum(torch.where(valid_mask, g_mpkpe, torch.zeros_like(g_mpkpe))).double()
            batch_steps += int(valid_mask.sum().item())

            chunk_fail = (failed & valid_mask).any(dim=1)
            batch_failed |= chunk_fail

            frames = np.minimum(frames + H, ends)
            prev_act = actions[:, -1, :]
            if bool(chunk_fail.any().item()):
                fail_ids = torch.nonzero(chunk_fail, as_tuple=False).squeeze(-1)
                fail_frames = frames[fail_ids.cpu().numpy()]
                env.reset_batch(
                    torch.from_numpy(eval_lib.qpos_np[fail_frames]).to(device=device),
                    torch.from_numpy(eval_lib.qvel_np[fail_frames]).to(device=device),
                    env_ids=fail_ids,
                )
                prev_act[fail_ids] = 0.0

        clip_failed[b0:b1] = batch_failed.cpu().numpy()
        sum_mpkpe += float(batch_mpkpe.item())
        sum_gmpkpe += float(batch_gmpkpe.item())
        total_steps += batch_steps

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
