"""Real MuJoCo physics environment (mujoco_warp GPU + Warp CUDA Graph + CPU fallback)."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import mujoco
import numpy as np
import torch

from dynaflow_plus.config import SimConfig
from dynaflow_plus.sim.fk import TorchG1FK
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
    qpos: torch.Tensor            # (..., 36)
    qvel: torch.Tensor            # (..., 35)
    body_pos: torch.Tensor        # (..., 14, 3)
    foot_pos: torch.Tensor        # (..., 2, 3)
    foot_vel: torch.Tensor        # (..., 2, 3)
    torque: torch.Tensor          # (..., 29)
    action: torch.Tensor          # (..., 29) raw normalized action


def _has_mujoco_warp() -> bool:
    try:
        import mujoco_warp  # noqa: F401
        import warp  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


class G1RealEnv:
    """Holds MuJoCo model, G1 constants, TorchG1FK, and batched real-physics execution."""

    def __init__(
        self,
        cfg: SimConfig,
        project_root: str | Path | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[3]
        scene_path = Path(cfg.scene_xml)
        if not scene_path.is_absolute():
            scene_path = root / scene_path
        self.scene_path = scene_path

        self.mj_model = mujoco.MjModel.from_xml_path(str(scene_path))
        self.mj_model.opt.iterations = int(cfg.solver_iterations)
        self.mj_model.opt.ls_iterations = max(5, int(cfg.solver_iterations))
        self.mj_data = mujoco.MjData(self.mj_model)

        self.sim_dt = float(self.mj_model.opt.timestep)
        self.control_dt = float(cfg.control_dt)
        self.n_substeps = int(cfg.n_substeps)
        assert abs(self.sim_dt * self.n_substeps - self.control_dt) < 1e-6, (
            f"sim_dt ({self.sim_dt}) * n_substeps ({self.n_substeps}) != control_dt ({self.control_dt})"
        )

        xml_joints = tuple(
            mujoco.mj_id2name(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, i)
            for i in range(1, self.mj_model.njnt)
        )
        assert xml_joints == G1_JOINT_NAMES, f"XML joint order mismatch: {xml_joints}"

        specs = get_joint_specs()
        self.default_q = torch.as_tensor(specs["default_joint_pos"], dtype=torch.float32, device=self.device)
        self.action_scale = torch.as_tensor(specs["action_scale"], dtype=torch.float32, device=self.device)
        self.effort_limit = torch.as_tensor(specs["effort_limit"], dtype=torch.float32, device=self.device)
        self.kp = torch.as_tensor(specs["kp"], dtype=torch.float32, device=self.device)
        self.kd = torch.as_tensor(specs["kd"], dtype=torch.float32, device=self.device)
        self.action_clip = float(cfg.action_clip)

        jnt_range = np.asarray(self.mj_model.jnt_range[1:], dtype=np.float32)
        self.joint_pos_lo = torch.as_tensor(jnt_range[:, 0], dtype=torch.float32, device=self.device)
        self.joint_pos_hi = torch.as_tensor(jnt_range[:, 1], dtype=torch.float32, device=self.device)
        mid = 0.5 * (self.joint_pos_lo + self.joint_pos_hi)
        half = 0.5 * (self.joint_pos_hi - self.joint_pos_lo) * 0.9
        self.soft_joint_lo = mid - half
        self.soft_joint_hi = mid + half
        self.action_range = torch.maximum(
            self.joint_pos_hi - self.default_q,
            self.default_q - self.joint_pos_lo,
        )

        self.tracked_body_ids_np = np.asarray(
            [mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, n) for n in TRACKED_BODY_NAMES],
            dtype=np.int64,
        )
        self.coverage_body_ids_np = np.asarray(
            [mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, n) for n in COVERAGE_BODY_NAMES],
            dtype=np.int64,
        )
        self.kp_site_ids_np = np.asarray(
            [mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_SITE, n) for n in KEYPOINT_SITE_NAMES],
            dtype=np.int64,
        )
        self.foot_site_ids_np = np.asarray(
            [mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_SITE, n) for n in FOOT_SITE_NAMES],
            dtype=np.int64,
        )
        self.tracked_body_ids = torch.as_tensor(self.tracked_body_ids_np, dtype=torch.long, device=self.device)
        self.coverage_body_ids = torch.as_tensor(self.coverage_body_ids_np, dtype=torch.long, device=self.device)
        self.kp_site_ids = torch.as_tensor(self.kp_site_ids_np, dtype=torch.long, device=self.device)
        self.foot_site_ids = torch.as_tensor(self.foot_site_ids_np, dtype=torch.long, device=self.device)
        self.pelvis_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")

        self.fk = TorchG1FK(
            self.mj_model,
            tracked_body_ids=self.tracked_body_ids_np,
            foot_site_ids=self.foot_site_ids_np,
            kp_site_ids=self.kp_site_ids_np,
            coverage_body_ids=self.coverage_body_ids_np,
        ).to(self.device)

        if cfg.backend == "auto":
            self.backend = "mujoco_warp" if (self.device.type == "cuda" and _has_mujoco_warp()) else "cpu"
        else:
            self.backend = cfg.backend
        if self.backend == "mujoco_warp" and not _has_mujoco_warp():
            raise RuntimeError("SimConfig.backend='mujoco_warp' requested, but CUDA/mujoco_warp is unavailable")

        self._batch_size: int = 0
        self._mjw_model = None
        self._mjw_data = None
        self._wp_dev: str = ""
        self._use_cuda_graph: bool = False
        self._forward_graph = None
        self._step_graph = None
        self._cpu_datas: list[mujoco.MjData] = []
        self._qpos_t: torch.Tensor | None = None
        self._qvel_t: torch.Tensor | None = None
        self._ctrl_t: torch.Tensor | None = None
        self._xpos_t: torch.Tensor | None = None
        self._site_xpos_t: torch.Tensor | None = None
        self._act_force_t: torch.Tensor | None = None
        self._warmstart_t: torch.Tensor | None = None

    def scale_action(self, action_norm: torch.Tensor) -> torch.Tensor:
        a = torch.clamp(action_norm, -self.action_clip, self.action_clip)
        q_targ = self.default_q + self.action_range * a
        return torch.clamp(q_targ, self.joint_pos_lo, self.joint_pos_hi)

    def compute_pd_torque(
        self, q_joints: torch.Tensor, qd_joints: torch.Tensor, q_targ: torch.Tensor
    ) -> torch.Tensor:
        raw = self.kp * (q_targ - q_joints) - self.kd * qd_joints
        return torch.clamp(raw, -self.effort_limit, self.effort_limit)

    def init_batch(self, num_envs: int) -> None:
        """Allocate persistent batched simulation buffers and capture Warp CUDA Graphs."""
        if self._batch_size == num_envs:
            return
        self._batch_size = int(num_envs)
        self._forward_graph = None
        self._step_graph = None
        self._use_cuda_graph = False

        if self.backend == "mujoco_warp":
            import mujoco_warp as mjw
            import warp as wp

            wp.init()
            dev_idx = self.device.index if self.device.index is not None else 0
            wp_dev = f"cuda:{dev_idx}"
            self._wp_dev = wp_dev
            with wp.ScopedDevice(wp_dev):
                if self._mjw_model is None:
                    self._mjw_model = mjw.put_model(self.mj_model)
                    if hasattr(self._mjw_model.opt, "warn_overflow"):
                        self._mjw_model.opt.warn_overflow = 0
                self._mjw_data = mjw.make_data(self.mj_model, nworld=self._batch_size)
                self._qpos_t = wp.to_torch(self._mjw_data.qpos)
                self._qvel_t = wp.to_torch(self._mjw_data.qvel)
                self._ctrl_t = wp.to_torch(self._mjw_data.ctrl)
                self._xpos_t = wp.to_torch(self._mjw_data.xpos)
                self._site_xpos_t = wp.to_torch(self._mjw_data.site_xpos)
                self._act_force_t = wp.to_torch(self._mjw_data.actuator_force)
                self._warmstart_t = wp.to_torch(self._mjw_data.qacc_warmstart)

                # Warmup kernels eagerly once, then capture forward & n_substeps step CUDA graphs
                mjw.forward(self._mjw_model, self._mjw_data)
                mjw.step(self._mjw_model, self._mjw_data)
                wp.synchronize_device(wp_dev)
                try:
                    with wp.ScopedCapture(device=wp_dev) as cap_fwd:
                        mjw.forward(self._mjw_model, self._mjw_data)
                    with wp.ScopedCapture(device=wp_dev) as cap_step:
                        for _ in range(self.n_substeps):
                            mjw.step(self._mjw_model, self._mjw_data)
                    self._forward_graph = cap_fwd.graph
                    self._step_graph = cap_step.graph
                    self._use_cuda_graph = True
                except Exception:
                    self._forward_graph = None
                    self._step_graph = None
                    self._use_cuda_graph = False
        else:
            self._cpu_datas = [mujoco.MjData(self.mj_model) for _ in range(self._batch_size)]

    def reset_batch(
        self,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        env_ids: torch.Tensor | np.ndarray | None = None,
    ) -> None:
        """Set qpos/qvel on all or selected environments and run mj_forward."""
        if self._batch_size == 0:
            self.init_batch(int(qpos.shape[0]))

        if self.backend == "mujoco_warp":
            import mujoco_warp as mjw
            import warp as wp

            assert self._qpos_t is not None and self._qvel_t is not None
            assert self._ctrl_t is not None and self._warmstart_t is not None
            qpos_d = qpos.to(device=self._qpos_t.device, dtype=torch.float32)
            qvel_d = qvel.to(device=self._qvel_t.device, dtype=torch.float32)
            if env_ids is None:
                self._qpos_t.copy_(qpos_d)
                self._qvel_t.copy_(qvel_d)
                self._warmstart_t.zero_()
                self._ctrl_t.copy_(self.default_q.unsqueeze(0).expand(self._batch_size, -1))
            else:
                idx = torch.as_tensor(env_ids, dtype=torch.long, device=self._qpos_t.device)
                if idx.numel() == 0:
                    return
                self._qpos_t[idx] = qpos_d
                self._qvel_t[idx] = qvel_d
                self._warmstart_t[idx] = 0.0
                self._ctrl_t[idx] = self.default_q.unsqueeze(0).expand(idx.numel(), -1)

            if self._use_cuda_graph and self._forward_graph is not None:
                wp.capture_launch(self._forward_graph)
            else:
                with wp.ScopedDevice(self._wp_dev):
                    mjw.forward(self._mjw_model, self._mjw_data)
        else:
            q_np = qpos.detach().cpu().numpy()
            dq_np = qvel.detach().cpu().numpy()
            def_q_np = self.default_q.detach().cpu().numpy()
            if env_ids is None:
                for k, d in enumerate(self._cpu_datas):
                    d.qpos[:] = q_np[k]
                    d.qvel[:] = dq_np[k]
                    d.qacc_warmstart[:] = 0.0
                    d.ctrl[:] = def_q_np
                    mujoco.mj_forward(self.mj_model, d)
            else:
                idx_np = np.asarray(env_ids.detach().cpu() if isinstance(env_ids, torch.Tensor) else env_ids, dtype=np.int64)
                for k, i in enumerate(idx_np):
                    d = self._cpu_datas[int(i)]
                    d.qpos[:] = q_np[k]
                    d.qvel[:] = dq_np[k]
                    d.qacc_warmstart[:] = 0.0
                    d.ctrl[:] = def_q_np
                    mujoco.mj_forward(self.mj_model, d)

    def get_batch_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return current (qpos[B,36], qvel[B,35]) on self.device."""
        assert self._batch_size > 0, "Call init_batch/reset_batch first"
        if self.backend == "mujoco_warp":
            assert self._qpos_t is not None and self._qvel_t is not None
            return self._qpos_t.clone(), self._qvel_t.clone()
        q = np.stack([d.qpos for d in self._cpu_datas], axis=0).astype(np.float32)
        dq = np.stack([d.qvel for d in self._cpu_datas], axis=0).astype(np.float32)
        return (
            torch.from_numpy(q).to(self.device),
            torch.from_numpy(dq).to(self.device),
        )

    def get_batch_sites_and_cov(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (kp_pos[B,6,3], cov_pos[B,12,3]) at current simulator state."""
        assert self._batch_size > 0
        if self.backend == "mujoco_warp":
            assert self._site_xpos_t is not None and self._xpos_t is not None
            return (
                self._site_xpos_t[:, self.kp_site_ids].clone(),
                self._xpos_t[:, self.coverage_body_ids].clone(),
            )
        kp = np.stack([d.site_xpos[self.kp_site_ids_np] for d in self._cpu_datas], axis=0).astype(np.float32)
        cov = np.stack([d.xpos[self.coverage_body_ids_np] for d in self._cpu_datas], axis=0).astype(np.float32)
        return torch.from_numpy(kp).to(self.device), torch.from_numpy(cov).to(self.device)

    def step_batch(self, action_norm: torch.Tensor) -> StepTrace:
        """Advance all batched environments by 1 control step (`n_substeps` physics substeps)."""
        assert self._batch_size == action_norm.shape[0], (
            f"Expected action batch {self._batch_size}, got {action_norm.shape[0]}"
        )
        q_targ = self.scale_action(action_norm)

        if self.backend == "mujoco_warp":
            import mujoco_warp as mjw
            import warp as wp

            assert self._site_xpos_t is not None and self._ctrl_t is not None
            assert self._qpos_t is not None and self._qvel_t is not None
            assert self._xpos_t is not None and self._act_force_t is not None

            prev_foot_pos = self._site_xpos_t[:, self.foot_site_ids].clone()
            self._ctrl_t.copy_(q_targ.to(device=self._ctrl_t.device, dtype=torch.float32))
            if self._use_cuda_graph and self._step_graph is not None:
                wp.capture_launch(self._step_graph)
            else:
                with wp.ScopedDevice(self._wp_dev):
                    for _ in range(self.n_substeps):
                        mjw.step(self._mjw_model, self._mjw_data)

            foot_pos = self._site_xpos_t[:, self.foot_site_ids].clone()
            foot_vel = (foot_pos - prev_foot_pos) / self.control_dt
            return StepTrace(
                qpos=self._qpos_t.clone(),
                qvel=self._qvel_t.clone(),
                body_pos=self._xpos_t[:, self.tracked_body_ids].clone(),
                foot_pos=foot_pos,
                foot_vel=foot_vel,
                torque=self._act_force_t.clone(),
                action=action_norm.to(device=self.device, dtype=torch.float32).clone(),
            )

        q_targ_np = q_targ.detach().cpu().numpy()
        B = self._batch_size
        qpos_out = np.empty((B, self.mj_model.nq), dtype=np.float32)
        qvel_out = np.empty((B, self.mj_model.nv), dtype=np.float32)
        body_out = np.empty((B, len(self.tracked_body_ids_np), 3), dtype=np.float32)
        foot_out = np.empty((B, len(self.foot_site_ids_np), 3), dtype=np.float32)
        prev_foot = np.empty((B, len(self.foot_site_ids_np), 3), dtype=np.float32)
        torque_out = np.empty((B, NUM_JOINTS), dtype=np.float32)

        for i, d in enumerate(self._cpu_datas):
            prev_foot[i] = d.site_xpos[self.foot_site_ids_np]
            d.ctrl[:] = q_targ_np[i]
            for _ in range(self.n_substeps):
                mujoco.mj_step(self.mj_model, d)
            qpos_out[i] = d.qpos
            qvel_out[i] = d.qvel
            body_out[i] = d.xpos[self.tracked_body_ids_np]
            foot_out[i] = d.site_xpos[self.foot_site_ids_np]
            torque_out[i] = d.actuator_force

        foot_vel_np = (foot_out - prev_foot) / self.control_dt
        return StepTrace(
            qpos=torch.from_numpy(qpos_out).to(self.device),
            qvel=torch.from_numpy(qvel_out).to(self.device),
            body_pos=torch.from_numpy(body_out).to(self.device),
            foot_pos=torch.from_numpy(foot_out).to(self.device),
            foot_vel=torch.from_numpy(foot_vel_np).to(self.device),
            torque=torch.from_numpy(torque_out).to(self.device),
            action=action_norm.to(device=self.device, dtype=torch.float32).clone(),
        )

    def rollout_chunk_batch(
        self,
        init_qpos: torch.Tensor,
        init_qvel: torch.Tensor,
        action_chunk: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, StepTrace, torch.Tensor, torch.Tensor]:
        """Reset to (init_qpos, init_qvel) and roll out H actions in real physics."""
        B, H, _ = action_chunk.shape
        self.init_batch(B)
        self.reset_batch(init_qpos, init_qvel)
        traces: list[StepTrace] = []
        kps: list[torch.Tensor] = []
        covs: list[torch.Tensor] = []
        for h in range(H):
            tr = self.step_batch(action_chunk[:, h])
            kp, cov = self.get_batch_sites_and_cov()
            traces.append(tr)
            kps.append(kp)
            covs.append(cov)

        stacked = StepTrace(
            qpos=torch.stack([t.qpos for t in traces], dim=1),
            qvel=torch.stack([t.qvel for t in traces], dim=1),
            body_pos=torch.stack([t.body_pos for t in traces], dim=1),
            foot_pos=torch.stack([t.foot_pos for t in traces], dim=1),
            foot_vel=torch.stack([t.foot_vel for t in traces], dim=1),
            torque=torch.stack([t.torque for t in traces], dim=1),
            action=torch.stack([t.action for t in traces], dim=1),
        )
        final_qpos, final_qvel = self.get_batch_state()
        return (
            final_qpos,
            final_qvel,
            stacked,
            torch.stack(kps, dim=1),
            torch.stack(covs, dim=1),
        )

    def forward_kinematics_cpu(
        self, qpos_arr: np.ndarray, qvel_arr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fast CPU MuJoCo FK for offline dataset preprocessing."""
        T = qpos_arr.shape[0]
        body_pos = np.empty((T, len(self.tracked_body_ids_np), 3), dtype=np.float32)
        kp_pos = np.empty((T, len(self.kp_site_ids_np), 3), dtype=np.float32)
        cov_pos = np.empty((T, len(self.coverage_body_ids_np), 3), dtype=np.float32)
        mj_data = mujoco.MjData(self.mj_model)
        for t in range(T):
            mj_data.qpos[:] = qpos_arr[t]
            mj_data.qvel[:] = qvel_arr[t]
            mujoco.mj_kinematics(self.mj_model, mj_data)
            body_pos[t] = mj_data.xpos[self.tracked_body_ids_np]
            kp_pos[t] = mj_data.site_xpos[self.kp_site_ids_np]
            cov_pos[t] = mj_data.xpos[self.coverage_body_ids_np]
        return body_pos, kp_pos, cov_pos
