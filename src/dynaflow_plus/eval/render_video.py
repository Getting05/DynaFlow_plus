"""Headless EGL MuJoCo MP4 renderer for tracking, sparse keypoint, and unconditional rollouts."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from dynaflow_plus.data.motion_lib import MotionLibJAX
from dynaflow_plus.inference.controller import UnifiedController
from dynaflow_plus.sim.g1_constants import (
    DEFAULT_ROOT_POS,
    DEFAULT_ROOT_QUAT_WXYZ,
    KEYPOINT_MASKS,
    NUM_JOINTS,
    get_joint_specs,
)
from dynaflow_plus.sim.mjx_env import G1MJXEnv


def render_qpos_video(
    env: G1MJXEnv,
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
    scene_opt.geomgroup[3] = 0  # hide collision debug spheres, show clean robot meshes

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


def rollout_and_render(
    controller: UnifiedController,
    env: G1MJXEnv,
    eval_lib: MotionLibJAX,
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
    H = controller.H
    rng = jax.random.PRNGKey(seed)

    if mode == "unconditional":
        specs = get_joint_specs()
        qpos = np.concatenate([DEFAULT_ROOT_POS, DEFAULT_ROOT_QUAT_WXYZ, specs["default_joint_pos"]]).astype(np.float32)[None]
        qvel = np.zeros((1, env.mj_model.nv), dtype=np.float32)
        mask_vec = jnp.zeros((1, 6), dtype=jnp.float32)
        t0 = 0.0
        n_steps = max_steps
    else:
        s0 = int(eval_lib.clip_start_np[clip_idx])
        e0 = int(eval_lib.clip_end_np[clip_idx])
        qpos = eval_lib.qpos_np[s0 : s0 + 1].copy()
        qvel = eval_lib.qvel_np[s0 : s0 + 1].copy()
        mask_vec = jnp.asarray(KEYPOINT_MASKS["6pt" if mode == "tracking" else mode], dtype=jnp.float32)[None]
        t0 = 1.0 if mode == "tracking" else 0.0
        n_steps = min(max_steps, e0 - s0)
        cur_frame = s0

    prev_act = np.zeros((1, NUM_JOINTS), dtype=np.float32)
    q_hist = [qpos[0].copy()]
    marker_hist = []

    @jax.jit
    def step_fn(q, dq, pa, ref_q, ref_dq, kp_p, kp_v, mask_b, k):
        acts = controller.predict_chunk(q, dq, pa, ref_q, ref_dq, kp_p, kp_v, mask_b, t0, num_euler_steps, k)
        d0 = jax.vmap(env.make_data)(q, dq)
        d_end, tr = jax.vmap(env.rollout_chunk)(d0, acts)
        return d_end.qpos, d_end.qvel, acts[:, -1, :], tr.qpos[0]

    for step_t in range(0, n_steps, H):
        if mode == "unconditional" and perturb_vel > 0.0 and step_t <= perturb_step < step_t + H:
            qvel[:, 0] += perturb_vel

        rng, k = jax.random.split(rng)
        if mode == "unconditional":
            ref_q, ref_dq = None, None
            kp_p = jnp.zeros((1, 6, 3), dtype=jnp.float32)
            kp_v = jnp.zeros((1, 6, 3), dtype=jnp.float32)
        else:
            f_arr = jnp.asarray([cur_frame], dtype=jnp.int32)
            c_arr = jnp.asarray([clip_idx], dtype=jnp.int32)
            if mode == "tracking":
                ref_q, ref_dq, _ = eval_lib.get_segment(f_arr + 1, c_arr, H)
            else:
                ref_q, ref_dq = None, None
            kp_p, kp_v = eval_lib.get_kp_targets(f_arr, c_arr, 7)

        nq, ndq, npa, tr_q = step_fn(
            jnp.asarray(qpos), jnp.asarray(qvel), jnp.asarray(prev_act),
            ref_q, ref_dq, kp_p, kp_v, mask_vec, k
        )
        qpos, qvel, prev_act, tr_q = [np.array(x, copy=True) for x in jax.device_get((nq, ndq, npa, tr_q))]
        for h_i in range(H):
            q_hist.append(tr_q[h_i])
            if mode != "unconditional":
                f_ref = min(cur_frame + h_i + 1, int(eval_lib.clip_end_np[clip_idx]))
                active_idx = np.nonzero(np.asarray(mask_vec[0]) > 0.5)[0]
                marker_hist.append(np.asarray(eval_lib.kp_pos[f_ref])[active_idx])
        if mode != "unconditional":
            cur_frame = min(cur_frame + H, int(eval_lib.clip_end_np[clip_idx]))

    q_arr = np.stack(q_hist, axis=0)
    markers = None
    if mode != "unconditional" and len(marker_hist) > 0:
        markers = np.stack([marker_hist[0]] + marker_hist, axis=0)
    return render_qpos_video(env, q_arr, out_mp4, target_markers=markers)
