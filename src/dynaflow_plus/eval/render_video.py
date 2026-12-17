"""Headless EGL MuJoCo MP4 renderer for tracking, sparse keypoint, and unconditional rollouts."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import torch

from dynaflow_plus.data.motion_lib import MotionLibTorch
from dynaflow_plus.inference.controller import UnifiedController
from dynaflow_plus.sim.g1_constants import (
    DEFAULT_ROOT_POS,
    DEFAULT_ROOT_QUAT_WXYZ,
    KEYPOINT_MASKS,
    NUM_JOINTS,
    get_joint_specs,
)
from dynaflow_plus.sim.real_env import G1RealEnv


def render_qpos_video(
    env: G1RealEnv,
    qpos_traj: np.ndarray,
    out_mp4: str | Path,
    fps: int = 50,
    width: int = 1280,
    height: int = 720,
    target_markers: np.ndarray | None = None,
) -> Path:
    """Render a (T, 36) qpos trajectory to MP4 with optional (T, M, 3) target spheres."""
    out = Path(out_mp4)
    out.parent.mkdir(parents=True, exist_ok=True)

    mj_model = env.mj_model
    mj_data = mujoco.MjData(mj_model)
    renderer = mujoco.Renderer(mj_model, width=width, height=height)

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(mj_model, cam)
    cam.distance = 3.2
    cam.elevation = -15.0
    cam.azimuth = 135.0

    scene_opt = mujoco.MjvOption()
    scene_opt.geomgroup[3] = 0

    import cv2

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, fps, (width, height))

    for t in range(len(qpos_traj)):
        mj_data.qpos[:] = qpos_traj[t]
        mj_data.qvel[:] = 0.0
        mujoco.mj_forward(mj_model, mj_data)
        cam.lookat[:] = mj_data.xpos[env.pelvis_body_id]
        renderer.update_scene(mj_data, camera=cam, scene_option=scene_opt)

        if target_markers is not None:
            scn = renderer.scene
            for pt in target_markers[t]:
                if scn.ngeom >= scn.maxgeom:
                    break
                mujoco.mjv_initGeom(
                    scn.geoms[scn.ngeom],
                    type=mujoco.mjtGeom.mjGEOM_SPHERE,
                    size=np.array([0.04, 0.0, 0.0], dtype=np.float64),
                    pos=pt.astype(np.float64),
                    mat=np.eye(3, dtype=np.float64).ravel(),
                    rgba=np.array([0.1, 0.9, 0.3, 0.85], dtype=np.float32),
                )
                scn.ngeom += 1

        frame_rgb = renderer.render()
        writer.write(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))

    writer.release()
    renderer.close()
    print(f"Rendered video: {out} ({len(qpos_traj)} frames)")
    return out


@torch.no_grad()
def rollout_and_render(
    controller: UnifiedController,
    env: G1RealEnv,
    eval_lib: MotionLibTorch,
    mode: str,
    out_mp4: str | Path,
    clip_idx: int = 0,
    max_steps: int = 400,
    num_euler_steps: int = 1,
    perturb_vel: float = 0.0,
    perturb_step: int = 200,
    seed: int = 0,
) -> Path:
    """Roll out a single trajectory in tracking / sparse (1pt/3pt/5pt/6pt) / unconditional mode."""
    torch.manual_seed(seed)
    device = env.device
    H = controller.H

    if mode == "unconditional":
        specs = get_joint_specs()
        qpos = np.concatenate([DEFAULT_ROOT_POS, DEFAULT_ROOT_QUAT_WXYZ, specs["default_joint_pos"]]).astype(np.float32)[None]
        qvel = np.zeros((1, env.mj_model.nv), dtype=np.float32)
        mask_vec = torch.zeros((1, 6), dtype=torch.float32, device=device)
        t0 = 0.0
        n_steps = max_steps
        cur_frame = 0
    else:
        s0 = int(eval_lib.clip_start_np[clip_idx])
        e0 = int(eval_lib.clip_end_np[clip_idx])
        qpos = eval_lib.qpos_np[s0 : s0 + 1].copy()
        qvel = eval_lib.qvel_np[s0 : s0 + 1].copy()
        mask_key = "6pt" if mode == "tracking" else mode
        mask_vec = torch.tensor(KEYPOINT_MASKS[mask_key], dtype=torch.float32, device=device).unsqueeze(0)
        t0 = 1.0 if mode == "tracking" else 0.0
        n_steps = min(max_steps, e0 - s0)
        cur_frame = s0

    prev_act = np.zeros((1, NUM_JOINTS), dtype=np.float32)
    q_hist = [qpos[0].copy()]
    marker_hist = []

    for step_t in range(0, n_steps, H):
        if mode == "unconditional" and perturb_vel > 0.0 and step_t <= perturb_step < step_t + H:
            qvel[:, 0] += perturb_vel

        if mode == "unconditional":
            ref_q, ref_dq = None, None
            kp_p = torch.zeros((1, 6, 3), dtype=torch.float32, device=device)
            kp_v = torch.zeros((1, 6, 3), dtype=torch.float32, device=device)
        else:
            f_arr = torch.tensor([cur_frame], dtype=torch.long, device=device)
            c_arr = torch.tensor([clip_idx], dtype=torch.long, device=device)
            if mode == "tracking":
                ref_q, ref_dq, _ = eval_lib.get_segment(f_arr + 1, c_arr, H)
            else:
                ref_q, ref_dq = None, None
            kp_p, kp_v = eval_lib.get_kp_targets(f_arr, c_arr, 7)

        q_t = torch.from_numpy(qpos).to(device=device, dtype=torch.float32)
        dq_t = torch.from_numpy(qvel).to(device=device, dtype=torch.float32)
        pa_t = torch.from_numpy(prev_act).to(device=device, dtype=torch.float32)

        acts = controller.predict_chunk(
            q_t, dq_t, pa_t, ref_q, ref_dq, kp_p, kp_v, mask_vec, t0, num_euler_steps
        )
        nq, ndq, traces, _, _ = env.rollout_chunk_batch(q_t, dq_t, acts)
        qpos = nq.cpu().numpy()
        qvel = ndq.cpu().numpy()
        prev_act = acts[:, -1, :].cpu().numpy()
        tr_q = traces.qpos[0].cpu().numpy()

        for h_i in range(H):
            q_hist.append(tr_q[h_i])
            if mode != "unconditional":
                f_ref = min(cur_frame + h_i + 1, int(eval_lib.clip_end_np[clip_idx]))
                active_idx = np.nonzero(mask_vec[0].cpu().numpy() > 0.5)[0]
                marker_hist.append(eval_lib.kp_pos[f_ref].cpu().numpy()[active_idx])
        if mode != "unconditional":
            cur_frame = min(cur_frame + H, int(eval_lib.clip_end_np[clip_idx]))

    q_arr = np.stack(q_hist, axis=0)
    markers = None
    if mode != "unconditional" and len(marker_hist) > 0:
        markers = np.stack([marker_hist[0]] + marker_hist, axis=0)
    return render_qpos_video(env, q_arr, out_mp4, target_markers=markers)
