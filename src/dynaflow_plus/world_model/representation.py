"""SuperMimic-style GenCoord state representation aligned with MuJoCo qpos/qvel conventions."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from dynaflow_plus.sim.coords import (
    q_normalize,
    quat_apply,
    quat_apply_inverse,
    quat_integrate,
    quat_to_rotmat,
)
from dynaflow_plus.sim.g1_constants import NQ, NUM_JOINTS, NV


class GenCoordRepresentation(nn.Module):
    """Generalized-coordinate representation for Unitree G1 (29-DoF) in MuJoCo conventions.

    MuJoCo full state (dim 71 = NQ(36) + NV(35)):
      qpos(36): [root_pos_w(3), root_quat_wxyz(4), q_joints(29)]
      qvel(35): [root_linvel_world(3), root_angvel_body(3), qd_joints(29)]

    GenCoord rep_state (dim 68 = 10 + 2*29):
      [z(1), g_body(3), v_body(3), w_body(3), q_joints(29), qd_joints(29)]

    Aux state (dim 7):
      [root_pos_w(3), root_quat_wxyz(4)]

    Dynamics prediction (dim 35 = 6 + 29):
      [dv_body(3), dw_body(3), dv_joints(29)] in current root body frame.
    """

    LOSS_WEIGHT_CONFIG: dict[str, str] = {
        "root_pos": "nominal_error_root_pos",
        "root_ori": "nominal_error_root_ori",
        "joint_pos": "nominal_error_joint_pos",
        "joint_vel": "nominal_error_joint_vel",
    }

    def __init__(
        self,
        num_joints: int = NUM_JOINTS,
        dt: float = 0.02,
        n_substeps: int = 4,
    ) -> None:
        super().__init__()
        self.num_joints = int(num_joints)
        self.nq = 7 + self.num_joints
        self.nv = 6 + self.num_joints
        assert self.nq == NQ and self.nv == NV
        self.full_state_dim = self.nq + self.nv          # 71
        self.rep_state_dim = 10 + 2 * self.num_joints    # 68
        self.prediction_dim = 6 + self.num_joints        # 35
        self.dt = float(dt)
        self.substep_coeff = float(n_substeps + 1) / float(2 * n_substeps)

    @staticmethod
    def pack_full_state(qpos: torch.Tensor, qvel: torch.Tensor) -> torch.Tensor:
        return torch.cat([qpos, qvel], dim=-1)

    def unpack_full_state(self, full_state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return full_state[..., : self.nq], full_state[..., self.nq : self.full_state_dim]

    def extract_aux_state(self, full_state: torch.Tensor) -> torch.Tensor:
        return full_state[..., :7]

    def represent_qpos_qvel(self, qpos: torch.Tensor, qvel: torch.Tensor) -> torch.Tensor:
        """Convert MuJoCo (qpos, qvel) -> GenCoord rep_state (..., 68)."""
        z = qpos[..., 2:3]
        root_quat = q_normalize(qpos[..., 3:7])
        qj = qpos[..., 7 : 7 + self.num_joints]

        v_world = qvel[..., 0:3]
        w_body = qvel[..., 3:6]  # MuJoCo freejoint qvel[3:6] is ALREADY in body frame
        vj = qvel[..., 6 : 6 + self.num_joints]

        world_down = v_world.new_zeros(*v_world.shape[:-1], 3)
        world_down[..., 2] = -1.0
        g_body = quat_apply_inverse(root_quat, world_down)
        v_body = quat_apply_inverse(root_quat, v_world)
        return torch.cat([z, g_body, v_body, w_body, qj, vj], dim=-1)

    def represent(self, full_state: torch.Tensor) -> torch.Tensor:
        qpos, qvel = self.unpack_full_state(full_state)
        return self.represent_qpos_qvel(qpos, qvel)

    def decompose_rep_state(
        self, rep_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        J = self.num_joints
        z = rep_state[..., 0:1]
        g_b = rep_state[..., 1:4]
        v_b = rep_state[..., 4:7]
        w_b = rep_state[..., 7:10]
        qj = rep_state[..., 10 : 10 + J]
        vj = rep_state[..., 10 + J : 10 + 2 * J]
        return z, g_b, v_b, w_b, qj, vj

    def apply_prediction(
        self,
        aux_state: torch.Tensor,
        curr_rep_state: torch.Tensor,
        prediction: torch.Tensor,
        dt: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Semi-implicit joint-space integration of acceleration-level deltas (SuperMimic)."""
        step_dt = self.dt if dt is None else float(dt)
        J = self.num_joints
        c = self.substep_coeff

        _, _, v_b, w_b, qj, vj = self.decompose_rep_state(curr_rep_state)
        dv_b = prediction[..., 0:3]
        dw_b = prediction[..., 3:6]
        dvj = prediction[..., 6 : 6 + J]

        next_v_cur = v_b + dv_b
        next_w_cur = w_b + dw_b
        next_vj = vj + dvj
        next_qj = qj + (vj + c * dvj) * step_dt

        root_pos = aux_state[..., :3]
        root_quat = q_normalize(aux_state[..., 3:7])

        v_global = quat_apply(root_quat, next_v_cur)
        w_global = quat_apply(root_quat, next_w_cur)
        v_pose = quat_apply(root_quat, v_b + c * dv_b)
        w_pose = quat_apply(root_quat, w_b + c * dw_b)

        next_root_pos = root_pos + v_pose * step_dt
        next_root_quat = quat_integrate(root_quat, w_pose, step_dt)

        next_v_b = quat_apply_inverse(next_root_quat, v_global)
        next_w_b = quat_apply_inverse(next_root_quat, w_global)

        world_down = v_global.new_zeros(*v_global.shape[:-1], 3)
        world_down[..., 2] = -1.0
        next_g_b = quat_apply_inverse(next_root_quat, world_down)

        next_aux = torch.cat([next_root_pos, next_root_quat], dim=-1)
        next_rep = torch.cat(
            [next_root_pos[..., 2:3], next_g_b, next_v_b, next_w_b, next_qj, next_vj],
            dim=-1,
        )
        return next_aux, next_rep

    def reconstruct_qpos_qvel(
        self, aux_state: torch.Tensor, rep_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct MuJoCo (qpos[36], qvel[35]) from (aux_state, rep_state)."""
        z, _, v_b, w_b, qj, vj = self.decompose_rep_state(rep_state)
        root_pos = torch.cat([aux_state[..., 0:2], z], dim=-1)
        root_quat = q_normalize(aux_state[..., 3:7])
        v_world = quat_apply(root_quat, v_b)
        qpos = torch.cat([root_pos, root_quat, qj], dim=-1)
        qvel = torch.cat([v_world, w_b, vj], dim=-1)
        return qpos, qvel

    def reconstruct_full_state(
        self, aux_state: torch.Tensor, rep_state: torch.Tensor
    ) -> torch.Tensor:
        qpos, qvel = self.reconstruct_qpos_qvel(aux_state, rep_state)
        return self.pack_full_state(qpos, qvel)

    def loss_blocks(
        self, rep_state: torch.Tensor, aux_state: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Bryson's-rule loss channels matching SuperMimic GenCoordRepresentation."""
        _, _, _, _, joint_pos, joint_vel = self.decompose_rep_state(rep_state)
        rot = quat_to_rotmat(aux_state[..., 3:7]).flatten(-2, -1)
        return {
            "root_pos": aux_state[..., :3],
            "root_ori": rot * math.sqrt(0.5),
            "joint_pos": joint_pos,
            "joint_vel": joint_vel,
        }
