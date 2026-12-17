"""Pure PyTorch differentiable forward kinematics matching MuJoCo kinematic tree."""

from __future__ import annotations

import mujoco
import numpy as np
import torch
import torch.nn as nn

from dynaflow_plus.sim.coords import q_mul, q_normalize, quat_apply


class TorchG1FK(nn.Module):
    """Differentiable forward kinematics for Unitree G1 (29-DoF) from MjModel."""

    body_pos: torch.Tensor
    body_quat: torch.Tensor
    jnt_axis: torch.Tensor
    jnt_pos: torch.Tensor
    qpos0: torch.Tensor
    site_pos: torch.Tensor
    tracked_body_ids: torch.Tensor
    foot_site_ids: torch.Tensor
    kp_site_ids: torch.Tensor
    coverage_body_ids: torch.Tensor

    def __init__(
        self,
        mj_model: mujoco.MjModel,
        tracked_body_ids: list[int] | np.ndarray,
        foot_site_ids: list[int] | np.ndarray,
        kp_site_ids: list[int] | np.ndarray,
        coverage_body_ids: list[int] | np.ndarray,
    ) -> None:
        super().__init__()
        self.nbody = int(mj_model.nbody)

        self.register_buffer("body_pos", torch.tensor(mj_model.body_pos, dtype=torch.float32))
        self.register_buffer("body_quat", torch.tensor(mj_model.body_quat, dtype=torch.float32))
        self.register_buffer("jnt_axis", torch.tensor(mj_model.jnt_axis, dtype=torch.float32))
        self.register_buffer("jnt_pos", torch.tensor(mj_model.jnt_pos, dtype=torch.float32))
        self.register_buffer("qpos0", torch.tensor(mj_model.qpos0, dtype=torch.float32))
        self.register_buffer("site_pos", torch.tensor(mj_model.site_pos, dtype=torch.float32))

        self.register_buffer(
            "tracked_body_ids", torch.as_tensor(tracked_body_ids, dtype=torch.long)
        )
        self.register_buffer(
            "foot_site_ids", torch.as_tensor(foot_site_ids, dtype=torch.long)
        )
        self.register_buffer(
            "kp_site_ids", torch.as_tensor(kp_site_ids, dtype=torch.long)
        )
        self.register_buffer(
            "coverage_body_ids", torch.as_tensor(coverage_body_ids, dtype=torch.long)
        )

        # Static Python tuples so forward never calls .tolist() (compile-safe & zero GPU syncs)
        self._foot_site_ids = tuple(int(x) for x in foot_site_ids)
        self._kp_site_ids = tuple(int(x) for x in kp_site_ids)
        self._site_bodyid = tuple(int(x) for x in mj_model.site_bodyid)

        # Static topological kinematic schedule: (body_id, parent_id, jtype, jid, qadr, has_jnt_pos)
        schedule: list[tuple[int, int, int, int, int, bool]] = []
        for b in range(1, self.nbody):
            parent = int(mj_model.body_parentid[b])
            assert parent < b, f"Body {b} parent {parent} is not topologically before {b}"
            jnum = int(mj_model.body_jntnum[b])
            if jnum == 0:
                schedule.append((b, parent, -1, -1, -1, False))
            elif jnum == 1:
                jid = int(mj_model.body_jntadr[b])
                jtype = int(mj_model.jnt_type[jid])
                qadr = int(mj_model.jnt_qposadr[jid])
                assert jtype in (
                    int(mujoco.mjtJoint.mjJNT_FREE),
                    int(mujoco.mjtJoint.mjJNT_HINGE),
                ), f"Unsupported joint type {jtype} on body {b}"
                has_jpos = bool(np.any(mj_model.jnt_pos[jid] != 0.0))
                schedule.append((b, parent, jtype, jid, qadr, has_jpos))
            else:
                raise ValueError(f"Unsupported body_jntnum={jnum} on body {b}")

        self._schedule = tuple(schedule)
        self._free_jtype = int(mujoco.mjtJoint.mjJNT_FREE)
        self._hinge_jtype = int(mujoco.mjtJoint.mjJNT_HINGE)

    def _compute_all_bodies(self, qpos: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Compute world (pos, quat_wxyz) for every body 0..nbody-1."""
        lead = qpos.shape[:-1]
        world_pos = qpos.new_zeros(*lead, 3)
        world_quat = qpos.new_zeros(*lead, 4)
        world_quat[..., 0] = 1.0

        pos_list: list[torch.Tensor | None] = [None] * self.nbody
        quat_list: list[torch.Tensor | None] = [None] * self.nbody
        pos_list[0] = world_pos
        quat_list[0] = world_quat

        for b, parent, jtype, jid, qadr, has_jpos in self._schedule:
            p_pos = pos_list[parent]
            p_quat = quat_list[parent]
            assert p_pos is not None and p_quat is not None

            if jtype == self._free_jtype:
                b_pos = qpos[..., qadr : qadr + 3]
                b_quat = q_normalize(qpos[..., qadr + 3 : qadr + 7])
            else:
                frame_pos = p_pos + quat_apply(p_quat, self.body_pos[b])
                frame_quat = q_mul(p_quat, self.body_quat[b])
                if jtype == self._hinge_jtype:
                    theta = qpos[..., qadr] - self.qpos0[qadr]
                    half = (0.5 * theta).unsqueeze(-1)
                    q_j = torch.cat([torch.cos(half), torch.sin(half) * self.jnt_axis[jid]], dim=-1)
                    b_quat = q_mul(frame_quat, q_j)
                    if has_jpos:
                        jpos_local = self.jnt_pos[jid]
                        b_pos = frame_pos + quat_apply(frame_quat, jpos_local) - quat_apply(b_quat, jpos_local)
                    else:
                        b_pos = frame_pos
                else:
                    b_pos = frame_pos
                    b_quat = frame_quat

            pos_list[b] = b_pos
            quat_list[b] = b_quat

        return pos_list, quat_list  # type: ignore[return-value]

    def _gather_sites(
        self,
        pos_list: list[torch.Tensor],
        quat_list: list[torch.Tensor],
        site_ids: tuple[int, ...],
    ) -> torch.Tensor:
        out = []
        for s_idx in site_ids:
            b = self._site_bodyid[s_idx]
            out.append(pos_list[b] + quat_apply(quat_list[b], self.site_pos[s_idx]))
        return torch.stack(out, dim=-2)

    def compute_body_and_foot(self, qpos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute tracked body positions (..., 14, 3) and foot site positions (..., 2, 3)."""
        pos_list, quat_list = self._compute_all_bodies(qpos)
        all_pos = torch.stack(pos_list, dim=-2)
        body_pos = all_pos[..., self.tracked_body_ids, :]
        foot_pos = self._gather_sites(pos_list, quat_list, self._foot_site_ids)
        return body_pos, foot_pos

    def compute_sites(self, qpos: torch.Tensor) -> torch.Tensor:
        """Compute 6 keypoint site positions (..., 6, 3)."""
        pos_list, quat_list = self._compute_all_bodies(qpos)
        return self._gather_sites(pos_list, quat_list, self._kp_site_ids)

    def compute_cov_bodies(self, qpos: torch.Tensor) -> torch.Tensor:
        """Compute 12 coverage body positions (..., 12, 3)."""
        pos_list, _ = self._compute_all_bodies(qpos)
        all_pos = torch.stack(pos_list, dim=-2)
        return all_pos[..., self.coverage_body_ids, :]

    def forward(self, qpos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (body_pos[14,3], foot_pos[2,3], kp_pos[6,3], cov_pos[12,3])."""
        pos_list, quat_list = self._compute_all_bodies(qpos)
        all_pos = torch.stack(pos_list, dim=-2)
        body_pos = all_pos[..., self.tracked_body_ids, :]
        cov_pos = all_pos[..., self.coverage_body_ids, :]
        foot_pos = self._gather_sites(pos_list, quat_list, self._foot_site_ids)
        kp_pos = self._gather_sites(pos_list, quat_list, self._kp_site_ids)
        return body_pos, foot_pos, kp_pos, cov_pos
