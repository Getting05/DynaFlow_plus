"""Differentiable 200Hz/50Hz MuJoCo MJX environment for Unitree G1 29-DoF."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx
import numpy as np

from dynaflow_plus.config import SimConfig
from dynaflow_plus.sim.g1_constants import (
    COVERAGE_BODY_NAMES,
    FOOT_SITE_NAMES,
    G1_JOINT_NAMES,
    KEYPOINT_SITE_NAMES,
    NUM_JOINTS,
    TRACKED_BODY_NAMES,
    get_joint_specs,
)


class StepTrace(NamedTuple):
    qpos: jnp.ndarray            # (..., 36)
    qvel: jnp.ndarray            # (..., 35)
    body_pos: jnp.ndarray        # (..., 14, 3)
    foot_pos: jnp.ndarray        # (..., 2, 3)
    foot_vel: jnp.ndarray        # (..., 2, 3)
    torque: jnp.ndarray          # (..., 29)
    action: jnp.ndarray          # (..., 29) raw normalized action


class G1MJXEnv:
    """Holds MuJoCo & MJX models, body/site IDs, and differentiable rollout ops."""

    def __init__(self, cfg: SimConfig, project_root: str | Path | None = None) -> None:
        self.cfg = cfg
        root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[3]
        scene_path = Path(cfg.scene_xml)
        if not scene_path.is_absolute():
            scene_path = root / scene_path
        self.scene_path = scene_path

        self.mj_model = mujoco.MjModel.from_xml_path(str(scene_path))
        self.mj_data = mujoco.MjData(self.mj_model)
        self.mjx_model = mjx.put_model(self.mj_model)

        self.sim_dt = float(self.mj_model.opt.timestep)
        self.control_dt = float(cfg.control_dt)
        self.n_substeps = int(cfg.n_substeps)
        assert abs(self.sim_dt * self.n_substeps - self.control_dt) < 1e-6, (
            f"sim_dt ({self.sim_dt}) * n_substeps ({self.n_substeps}) != control_dt ({self.control_dt})"
        )

        # Verify joint ordering
        xml_joints = tuple(
            mujoco.mj_id2name(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, i)
            for i in range(1, self.mj_model.njnt)
        )
        assert xml_joints == G1_JOINT_NAMES, f"XML joint order mismatch: {xml_joints}"

        specs = get_joint_specs()
        self.default_q = jnp.asarray(specs["default_joint_pos"])
        self.action_scale = jnp.asarray(specs["action_scale"])
        self.effort_limit = jnp.asarray(specs["effort_limit"])
        self.action_clip = float(cfg.action_clip)

        # Joint limits from XML (29, 2)
        jnt_range = np.asarray(self.mj_model.jnt_range[1:], dtype=np.float32)
        self.joint_pos_lo = jnp.asarray(jnt_range[:, 0])
        self.joint_pos_hi = jnp.asarray(jnt_range[:, 1])
        mid = 0.5 * (self.joint_pos_lo + self.joint_pos_hi)
        half = 0.5 * (self.joint_pos_hi - self.joint_pos_lo) * 0.9
        self.soft_joint_lo = mid - half
        self.soft_joint_hi = mid + half
        # Full physical range from default_q to joint limits (DynaFlow convention)
        self.action_range = jnp.maximum(
            self.joint_pos_hi - self.default_q,
            self.default_q - self.joint_pos_lo,
        )

        # Body & site IDs
        self.tracked_body_ids = jnp.asarray(
            [mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, n) for n in TRACKED_BODY_NAMES],
            dtype=jnp.int32,
        )
        self.coverage_body_ids = jnp.asarray(
            [mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, n) for n in COVERAGE_BODY_NAMES],
            dtype=jnp.int32,
        )
        self.kp_site_ids = jnp.asarray(
            [mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_SITE, n) for n in KEYPOINT_SITE_NAMES],
            dtype=jnp.int32,
        )
        self.foot_site_ids = jnp.asarray(
            [mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_SITE, n) for n in FOOT_SITE_NAMES],
            dtype=jnp.int32,
        )
        self.pelvis_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")

    def scale_action(self, action_norm: jnp.ndarray) -> jnp.ndarray:
        a = jnp.clip(action_norm, -self.action_clip, self.action_clip)
        q_targ = self.default_q + self.action_range * a
        return jnp.clip(q_targ, self.joint_pos_lo, self.joint_pos_hi)

    def make_data(self, qpos: jnp.ndarray, qvel: jnp.ndarray) -> mjx.Data:
        """Create and run mjx.forward for a single (36,), (35,) state."""
        d = mjx.make_data(self.mjx_model).replace(qpos=qpos, qvel=qvel)
        return mjx.forward(self.mjx_model, d)

    def control_step(self, data: mjx.Data, action_norm: jnp.ndarray) -> tuple[mjx.Data, StepTrace]:
        """Advance one 50 Hz control step (4 x 200 Hz substeps) differentiably."""
        prev_foot_pos = data.site_xpos[self.foot_site_ids]
        q_targ = self.scale_action(action_norm)
        data = data.replace(
            ctrl=q_targ,
            qacc_warmstart=jax.lax.stop_gradient(data.qacc_warmstart),
        )
        next_data = jax.lax.fori_loop(
            0, self.n_substeps, lambda _, d: mjx.step(self.mjx_model, d), data
        )
        foot_pos = next_data.site_xpos[self.foot_site_ids]
        foot_vel = (foot_pos - prev_foot_pos) / self.control_dt
        trace = StepTrace(
            qpos=next_data.qpos,
            qvel=next_data.qvel,
            body_pos=next_data.xpos[self.tracked_body_ids],
            foot_pos=foot_pos,
            foot_vel=foot_vel,
            torque=next_data.actuator_force,
            action=action_norm,
        )
        return next_data, trace

    def rollout_chunk(
        self, init_data: mjx.Data, action_chunk: jnp.ndarray
    ) -> tuple[mjx.Data, StepTrace]:
        """Roll out H control steps from init_data -> (final_data, StepTrace[H, ...])."""
        return jax.lax.scan(self.control_step, init_data, action_chunk)

    def forward_kinematics_cpu(
        self, qpos_arr: np.ndarray, qvel_arr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fast CPU MuJoCo FK for offline dataset preprocessing.

        Returns:
          body_pos: (T, 14, 3)
          kp_pos:   (T, 6, 3)
          cov_pos:  (T, 12, 3)
        """
        T = qpos_arr.shape[0]
        tracked_ids = np.asarray(self.tracked_body_ids)
        kp_ids = np.asarray(self.kp_site_ids)
        cov_ids = np.asarray(self.coverage_body_ids)
        body_pos = np.empty((T, len(tracked_ids), 3), dtype=np.float32)
        kp_pos = np.empty((T, len(kp_ids), 3), dtype=np.float32)
        cov_pos = np.empty((T, len(cov_ids), 3), dtype=np.float32)
        mj_data = mujoco.MjData(self.mj_model)
        for t in range(T):
            mj_data.qpos[:] = qpos_arr[t]
            mj_data.qvel[:] = qvel_arr[t]
            mujoco.mj_kinematics(self.mj_model, mj_data)
            body_pos[t] = mj_data.xpos[tracked_ids]
            kp_pos[t] = mj_data.site_xpos[kp_ids]
            cov_pos[t] = mj_data.xpos[cov_ids]
        return body_pos, kp_pos, cov_pos
