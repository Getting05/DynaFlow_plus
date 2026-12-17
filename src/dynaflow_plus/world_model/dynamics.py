"""SuperMimic-style Dynamics MLP + G1WorldModel differentiable rollout wrapper."""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn

from dynaflow_plus.sim.fk import TorchG1FK
from dynaflow_plus.sim.real_env import G1RealEnv, StepTrace
from dynaflow_plus.world_model.normalization import EmpiricalNormalization
from dynaflow_plus.world_model.representation import GenCoordRepresentation


def build_mlp(
    input_dim: int,
    hidden_dims: tuple[int, ...],
    output_dim: int,
) -> nn.Sequential:
    """Build MLP: input_dim -> (Linear -> LayerNorm -> GELU)* -> Linear(output_dim)."""
    layers: list[nn.Module] = []
    curr = input_dim
    for h in hidden_dims:
        layers += [nn.Linear(curr, h), nn.LayerNorm(h), nn.GELU()]
        curr = h
    layers.append(nn.Linear(curr, output_dim))
    return nn.Sequential(*layers)


class Dynamics(nn.Module):
    """Differentiable forward dynamics: (rep_state, action_norm, aux_state) -> (next_aux, next_rep)."""

    default_q: torch.Tensor
    action_range: torch.Tensor
    joint_pos_lo: torch.Tensor
    joint_pos_hi: torch.Tensor

    def __init__(
        self,
        representation: GenCoordRepresentation,
        num_actions: int,
        default_q: torch.Tensor,
        action_range: torch.Tensor,
        joint_pos_lo: torch.Tensor,
        joint_pos_hi: torch.Tensor,
        action_clip: float = 1.0,
        hidden_dims: tuple[int, ...] = (2048, 2048, 2048),
    ) -> None:
        super().__init__()
        self.representation = representation
        self.num_rep_state = representation.rep_state_dim
        self.num_actions = int(num_actions)
        self.dt = representation.dt
        self.action_clip = float(action_clip)

        self.register_buffer("default_q", default_q.detach().clone().float())
        self.register_buffer("action_range", action_range.detach().clone().float())
        self.register_buffer("joint_pos_lo", joint_pos_lo.detach().clone().float())
        self.register_buffer("joint_pos_hi", joint_pos_hi.detach().clone().float())

        self.state_normalizer = EmpiricalNormalization(self.num_rep_state)
        self.action_normalizer = EmpiricalNormalization(self.num_actions)
        self.mlp = build_mlp(
            self.num_rep_state + self.num_actions,
            hidden_dims,
            output_dim=representation.prediction_dim,
        )

    def proc(self, action_norm: torch.Tensor) -> torch.Tensor:
        """Map raw normalized policy action to clipped PD joint target q_targ."""
        a = torch.clamp(action_norm, -self.action_clip, self.action_clip)
        q_targ = self.default_q + self.action_range * a
        return torch.clamp(q_targ, self.joint_pos_lo, self.joint_pos_hi)

    def forward(
        self,
        rep_state: torch.Tensor,
        action_norm: torch.Tensor,
        aux_state: torch.Tensor,
        use_bf16: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        state_norm = self.state_normalizer(rep_state)
        action_normed = self.action_normalizer(self.proc(action_norm))
        x = torch.cat([state_norm, action_normed], dim=-1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(use_bf16 and x.is_cuda)):
            prediction = self.mlp(x).float()
        return self.representation.apply_prediction(aux_state, rep_state, prediction, self.dt)

    def normalizers(self) -> list[EmpiricalNormalization]:
        return [self.state_normalizer, self.action_normalizer]


class G1WorldModel(nn.Module):
    """Complete differentiable World Model: Dynamics + GenCoordRepresentation + TorchG1FK + PD torque."""

    kp: torch.Tensor
    kd: torch.Tensor
    effort_limit: torch.Tensor
    default_q: torch.Tensor
    soft_joint_lo: torch.Tensor
    soft_joint_hi: torch.Tensor

    def __init__(
        self,
        dynamics: Dynamics,
        representation: GenCoordRepresentation,
        fk: TorchG1FK,
        kp: torch.Tensor,
        kd: torch.Tensor,
        effort_limit: torch.Tensor,
        default_q: torch.Tensor,
        soft_joint_lo: torch.Tensor,
        soft_joint_hi: torch.Tensor,
    ) -> None:
        super().__init__()
        self.dynamics = dynamics
        self.representation = representation
        self.fk = fk
        self.dt = representation.dt

        self.register_buffer("kp", kp.detach().clone().float())
        self.register_buffer("kd", kd.detach().clone().float())
        self.register_buffer("effort_limit", effort_limit.detach().clone().float())
        self.register_buffer("default_q", default_q.detach().clone().float())
        self.register_buffer("soft_joint_lo", soft_joint_lo.detach().clone().float())
        self.register_buffer("soft_joint_hi", soft_joint_hi.detach().clone().float())

    @classmethod
    def from_real_env(
        cls,
        env: G1RealEnv,
        hidden_dims: tuple[int, ...] = (2048, 2048, 2048),
    ) -> "G1WorldModel":
        rep = GenCoordRepresentation(
            num_joints=env.default_q.shape[0],
            dt=env.control_dt,
            n_substeps=env.n_substeps,
        ).to(env.device)
        dyn = Dynamics(
            representation=rep,
            num_actions=env.default_q.shape[0],
            default_q=env.default_q,
            action_range=env.action_range,
            joint_pos_lo=env.joint_pos_lo,
            joint_pos_hi=env.joint_pos_hi,
            action_clip=env.action_clip,
            hidden_dims=hidden_dims,
        ).to(env.device)
        return cls(
            dynamics=dyn,
            representation=rep,
            fk=env.fk,
            kp=env.kp,
            kd=env.kd,
            effort_limit=env.effort_limit,
            default_q=env.default_q,
            soft_joint_lo=env.soft_joint_lo,
            soft_joint_hi=env.soft_joint_hi,
        )

    def compute_pd_torque(
        self, q_joints: torch.Tensor, qd_joints: torch.Tensor, q_targ: torch.Tensor
    ) -> torch.Tensor:
        raw = self.kp * (q_targ - q_joints) - self.kd * qd_joints
        return torch.clamp(raw, -self.effort_limit, self.effort_limit)

    def step(
        self,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        action_norm: torch.Tensor,
        prev_foot_pos: torch.Tensor | None = None,
        use_bf16: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, StepTrace]:
        """Advance one 50 Hz step differentiably through the neural World Model."""
        if prev_foot_pos is None:
            _, prev_foot_pos = self.fk.compute_body_and_foot(qpos)
        aux = qpos[..., :7]
        rep = self.representation.represent_qpos_qvel(qpos, qvel)
        next_aux, next_rep = self.dynamics(rep, action_norm, aux, use_bf16=use_bf16)
        next_qpos, next_qvel = self.representation.reconstruct_qpos_qvel(next_aux, next_rep)
        body_pos, foot_pos = self.fk.compute_body_and_foot(next_qpos)
        foot_vel = (foot_pos - prev_foot_pos) / self.dt
        q_targ = self.dynamics.proc(action_norm)
        torque = self.compute_pd_torque(qpos[..., 7:36], qvel[..., 6:35], q_targ)
        trace = StepTrace(
            qpos=next_qpos,
            qvel=next_qvel,
            body_pos=body_pos,
            foot_pos=foot_pos,
            foot_vel=foot_vel,
            torque=torque,
            action=action_norm,
        )
        return next_qpos, next_qvel, trace

    def rollout_chunk_kinematics_free(
        self,
        init_qpos: torch.Tensor,
        init_qvel: torch.Tensor,
        action_chunk: torch.Tensor,
        use_bf16: bool = True,
        state_grad_hook: Callable[[torch.Tensor], torch.Tensor] | None = None,
        dynamics_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Differentiable H-step dynamics+torque rollout WITHOUT FK inside the loop."""
        H = action_chunk.shape[1]
        dyn = self.dynamics if dynamics_fn is None else dynamics_fn
        aux = init_qpos[..., :7]
        rep = self.representation.represent_qpos_qvel(init_qpos, init_qvel)

        qpos_l, qvel_l, torque_l = [], [], []
        curr_qpos, curr_qvel = init_qpos, init_qvel

        for h in range(H):
            if state_grad_hook is not None:
                aux = state_grad_hook(aux)
                rep = state_grad_hook(rep)
            act_h = action_chunk[:, h]
            q_targ = self.dynamics.proc(act_h)
            torque_h = self.compute_pd_torque(curr_qpos[..., 7:36], curr_qvel[..., 6:35], q_targ)

            aux, rep = dyn(rep, act_h, aux, use_bf16=use_bf16)
            curr_qpos, curr_qvel = self.representation.reconstruct_qpos_qvel(aux, rep)

            qpos_l.append(curr_qpos)
            qvel_l.append(curr_qvel)
            torque_l.append(torque_h)

        return (
            curr_qpos,
            curr_qvel,
            torch.stack(qpos_l, dim=1),
            torch.stack(qvel_l, dim=1),
            torch.stack(torque_l, dim=1),
        )

    def rollout_chunk(
        self,
        init_qpos: torch.Tensor,
        init_qvel: torch.Tensor,
        action_chunk: torch.Tensor,
        use_bf16: bool = True,
        state_grad_hook: Callable[[torch.Tensor], torch.Tensor] | None = None,
        init_foot_pos: torch.Tensor | None = None,
        dynamics_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None,
        fk_fn: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, StepTrace]:
        """Differentiable H-step rollout using single batched FK call."""
        B, H, _ = action_chunk.shape
        curr_qpos, curr_qvel, qpos_seq, qvel_seq, torque_seq = self.rollout_chunk_kinematics_free(
            init_qpos,
            init_qvel,
            action_chunk,
            use_bf16=use_bf16,
            state_grad_hook=state_grad_hook,
            dynamics_fn=dynamics_fn,
        )
        fk_callable = self.fk.compute_body_and_foot if fk_fn is None else fk_fn

        if init_foot_pos is None:
            all_q = torch.cat([init_qpos.unsqueeze(1), qpos_seq], dim=1)
            all_body, all_foot = fk_callable(all_q.reshape(-1, 36))
            all_body = all_body.reshape(B, H + 1, -1, 3)
            all_foot = all_foot.reshape(B, H + 1, -1, 3)
            body_seq = all_body[:, 1:]
            foot_seq = all_foot[:, 1:]
            foot_vel_seq = (all_foot[:, 1:] - all_foot[:, :-1]) / self.dt
        else:
            body_seq, foot_seq = fk_callable(qpos_seq.reshape(-1, 36))
            body_seq = body_seq.reshape(B, H, -1, 3)
            foot_seq = foot_seq.reshape(B, H, -1, 3)
            prev_foot = torch.cat([init_foot_pos.unsqueeze(1), foot_seq[:, :-1]], dim=1)
            foot_vel_seq = (foot_seq - prev_foot) / self.dt

        trace = StepTrace(
            qpos=qpos_seq,
            qvel=qvel_seq,
            body_pos=body_seq,
            foot_pos=foot_seq,
            foot_vel=foot_vel_seq,
            torque=torque_seq,
            action=action_chunk,
        )
        return curr_qpos, curr_qvel, trace

    @torch.no_grad()
    def rollout_chunk_fast_qpos_qvel(
        self,
        init_qpos: torch.Tensor,
        init_qvel: torch.Tensor,
        action_chunk: torch.Tensor,
        use_bf16: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fast inference-only rollout returning (qpos_seq[B,H,36], qvel_seq[B,H,35]) without FK."""
        H = action_chunk.shape[1]
        aux = init_qpos[..., :7]
        rep = self.representation.represent_qpos_qvel(init_qpos, init_qvel)
        qpos_l, qvel_l = [], []
        for h in range(H):
            aux, rep = self.dynamics(rep, action_chunk[:, h], aux, use_bf16=use_bf16)
            qp, qv = self.representation.reconstruct_qpos_qvel(aux, rep)
            qpos_l.append(qp)
            qvel_l.append(qv)
        return torch.stack(qpos_l, dim=1), torch.stack(qvel_l, dim=1)
