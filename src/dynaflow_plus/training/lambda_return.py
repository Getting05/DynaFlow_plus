"""Truncated lambda-return (Eq. 2), optional gradient damping hook, and WM multi-chunk rollout."""

from __future__ import annotations

from typing import Callable

import torch

from dynaflow_plus.config import Config
from dynaflow_plus.data.motion_lib import MotionLibTorch
from dynaflow_plus.sim.coords import (
    build_keypoint_condition,
    encode_critic_ref_window,
    encode_segment,
    state_to_obs,
)
from dynaflow_plus.sim.real_env import StepTrace
from dynaflow_plus.training.losses import compute_step_cost, compute_termination
from dynaflow_plus.world_model.dynamics import G1WorldModel


class _DampAndClipGradFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, decay: float, max_norm: float) -> torch.Tensor:
        ctx.decay = decay
        ctx.max_norm = max_norm
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        g = torch.where(torch.isfinite(grad_out), grad_out, torch.zeros_like(grad_out))
        if ctx.decay != 1.0:
            g = g * ctx.decay
        norm = torch.linalg.norm(g, dim=-1, keepdim=True)
        scale = torch.clamp(ctx.max_norm / (norm + 1e-8), max=1.0)
        return g * scale, None, None


def make_damp_and_clip_fn(decay: float = 0.85, max_norm: float = 50.0):
    def _hook(x: torch.Tensor) -> torch.Tensor:
        return _DampAndClipGradFn.apply(x, float(decay), float(max_norm))

    return _hook


def compute_truncated_lambda_return(
    costs: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    lam: float,
    use_value_bootstrap: bool = True,
) -> torch.Tensor:
    """Truncated lambda-return for costs (Paper Eq. 2)."""
    del dones  # cost-to-go formulation carries full discounted cost across rollout
    N = costs.shape[1]
    if not use_value_bootstrap:
        values = torch.zeros_like(values)

    G_next = values[:, N]
    G_list: list[torch.Tensor | None] = [None] * N
    for k in reversed(range(N)):
        v_next = values[:, k + 1]
        G_next = costs[:, k] + gamma * ((1.0 - lam) * v_next + lam * G_next)
        G_list[k] = G_next
    return torch.stack(G_list, dim=1)  # type: ignore[arg-type]


def sample_keypoint_masks(
    batch_size: int,
    num_kp: int,
    p_drop: float,
    p_uncond: float,
    p_full: float,
    device: torch.device,
) -> torch.Tensor:
    """Per-site independent dropout + explicit m=0 (uncond) and m=1 (full) modes."""
    site_keep = (torch.rand((batch_size, num_kp), device=device) >= p_drop).float()
    mode_u = torch.rand((batch_size, 1), device=device)
    mask = torch.where(mode_u < p_uncond, torch.zeros_like(site_keep), site_keep)
    mask = torch.where(
        (mode_u >= p_uncond) & (mode_u < p_uncond + p_full),
        torch.ones_like(site_keep),
        mask,
    )
    return mask


def rollout_multi_chunk(
    policy,
    value_fn,
    world_model: G1WorldModel,
    motion_lib: MotionLibTorch,
    cfg: Config,
    init_qpos: torch.Tensor,
    init_qvel: torch.Tensor,
    init_prev_action: torch.Tensor,
    start_frames: torch.Tensor,
    clip_ids: torch.Tensor,
    dynamics_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None,
    fk_fn: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> dict[str, torch.Tensor]:
    """Differentiable n-chunk (n=4, H=5 -> N=20) imagination rollout with single batched FK."""
    device = init_qpos.device
    B = init_qpos.shape[0]
    H = cfg.model.chunk_horizon
    n_chunks = cfg.train.n_chunks
    N = n_chunks * H
    kp_lookahead = cfg.data.kp_lookahead_steps
    critic_offsets = torch.as_tensor(cfg.data.critic_lookahead_offsets, dtype=torch.long, device=device)
    use_bf16 = bool(cfg.train.use_bf16 and device.type == "cuda")

    t = torch.rand((B, 1), device=device)
    if cfg.train.t_tracking_prob > 0.0:
        is_trk = torch.rand((B, 1), device=device) < cfg.train.t_tracking_prob
        t = torch.where(is_trk, torch.ones_like(t), t)

    kp_mask = sample_keypoint_masks(
        B, 6, cfg.train.kp_drop_prob, cfg.train.p_uncond, cfg.train.p_full, device
    )
    eps_all = torch.randn((n_chunks, B, H, cfg.model.flow_state_dim), device=device)

    state_hook = None
    if cfg.train.state_grad_decay < 1.0 or cfg.train.state_grad_max_norm < 1e4:
        state_hook = make_damp_and_clip_fn(
            decay=cfg.train.state_grad_decay, max_norm=cfg.train.state_grad_max_norm
        )

    def eval_policy_for_chunk(
        curr_q: torch.Tensor,
        curr_dq: torch.Tensor,
        curr_pa: torch.Tensor,
        chunk_start: torch.Tensor,
        eps_j: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ref_qpos_j, ref_qvel_j, ref_body_j = motion_lib.get_segment(chunk_start + 1, clip_ids, H)
        obs_j = state_to_obs(curr_q, curr_dq, curr_pa, world_model.default_q)
        S_ref_enc = motion_lib.normalize_flow(encode_segment(ref_qpos_j, ref_qvel_j, curr_q))
        X_t = (1.0 - t.unsqueeze(-1)) * eps_j + t.unsqueeze(-1) * S_ref_enc
        kp_pos_j, kp_vel_j = motion_lib.get_kp_targets(chunk_start, clip_ids, kp_lookahead)
        cond_j = build_keypoint_condition(
            kp_pos_j, kp_vel_j, curr_q, kp_mask, motion_lib.kp_mean, motion_lib.kp_std
        )
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            actions_j = policy(X_t, obs_j, cond_j, t).float()
        return actions_j, ref_qpos_j, ref_qvel_j, ref_body_j

    qpos_l, qvel_l, torque_l, acts_l, prev_acts_l = [], [], [], [], []
    ref_q_l, ref_dq_l, ref_b_l = [], [], []

    curr_q, curr_dq, curr_pa = init_qpos, init_qvel, init_prev_action
    for c_idx in range(n_chunks):
        c_start = start_frames + c_idx * H
        if c_idx == 0:
            actions_j, ref_qj, ref_dqj, ref_bj = eval_policy_for_chunk(
                curr_q, curr_dq, curr_pa, c_start, eps_all[c_idx]
            )
        else:
            if cfg.train.detach_future_chunks:
                actions_j, ref_qj, ref_dqj, ref_bj = eval_policy_for_chunk(
                    curr_q.detach(), curr_dq.detach(), curr_pa.detach(), c_start, eps_all[c_idx]
                )
                actions_j = actions_j.detach()
            else:
                actions_j, ref_qj, ref_dqj, ref_bj = eval_policy_for_chunk(
                    curr_q, curr_dq, curr_pa, c_start, eps_all[c_idx]
                )

        prev_chunk_pa = torch.cat([curr_pa.unsqueeze(1), actions_j[:, :-1, :]], dim=1)
        curr_q, curr_dq, qp_j, qv_j, tq_j = world_model.rollout_chunk_kinematics_free(
            curr_q,
            curr_dq,
            actions_j,
            use_bf16=use_bf16,
            state_grad_hook=state_hook,
            dynamics_fn=dynamics_fn,
        )
        curr_pa = actions_j[:, -1, :]

        qpos_l.append(qp_j)
        qvel_l.append(qv_j)
        torque_l.append(tq_j)
        acts_l.append(actions_j)
        prev_acts_l.append(prev_chunk_pa)
        ref_q_l.append(ref_qj)
        ref_dq_l.append(ref_dqj)
        ref_b_l.append(ref_bj)

    pred_qpos = torch.cat(qpos_l, dim=1)
    pred_qvel = torch.cat(qvel_l, dim=1)
    pred_torque = torch.cat(torque_l, dim=1)
    actions_seq = torch.cat(acts_l, dim=1)
    prev_acts_seq = torch.cat(prev_acts_l, dim=1)
    ref_qpos_seq = torch.cat(ref_q_l, dim=1)
    ref_qvel_seq = torch.cat(ref_dq_l, dim=1)
    ref_body_seq = torch.cat(ref_b_l, dim=1)

    all_qpos = torch.cat([init_qpos.unsqueeze(1), pred_qpos], dim=1)
    all_qvel = torch.cat([init_qvel.unsqueeze(1), pred_qvel], dim=1)
    all_pa = torch.cat([init_prev_action.unsqueeze(1), actions_seq], dim=1)

    # Single batched FK across the entire (B, N+1) horizon instead of N+1 sequential FK calls
    fk_callable = world_model.fk.compute_body_and_foot if fk_fn is None else fk_fn
    all_body, all_foot = fk_callable(all_qpos.reshape(-1, 36))
    all_body = all_body.reshape(B, N + 1, -1, 3)
    all_foot = all_foot.reshape(B, N + 1, -1, 3)

    stacked_trace = StepTrace(
        qpos=pred_qpos,
        qvel=pred_qvel,
        body_pos=all_body[:, 1:],
        foot_pos=all_foot[:, 1:],
        foot_vel=(all_foot[:, 1:] - all_foot[:, :-1]) / world_model.dt,
        torque=pred_torque,
        action=actions_seq,
    )

    cost_bd = compute_step_cost(
        stacked_trace,
        prev_acts_seq,
        ref_qpos_seq,
        ref_qvel_seq,
        ref_body_seq,
        world_model.effort_limit,
        world_model.soft_joint_lo,
        world_model.soft_joint_hi,
        cfg.train.weights,
    )

    term_seq = compute_termination(
        stacked_trace.qpos, ref_qpos_seq, cfg.train.term_height_err, cfg.train.term_tilt_deg
    )
    fallen_cum = torch.cumsum(term_seq.to(torch.int32), dim=1) > 0

    obs_all = state_to_obs(all_qpos, all_qvel, all_pa, world_model.default_q)

    step_frames_all = start_frames.unsqueeze(1) + torch.arange(N + 1, dtype=torch.long, device=device).unsqueeze(0)
    c_ids_all = clip_ids.unsqueeze(1).expand(B, N + 1)
    rq_w, rv_w = motion_lib.get_critic_window(
        step_frames_all.reshape(-1), c_ids_all.reshape(-1), critic_offsets
    )
    ref_win_all = encode_critic_ref_window(
        rq_w, rv_w, all_qpos.reshape(-1, 36)
    ).reshape(B, N + 1, -1)

    critic_obs_all = obs_all[..., :68]
    with torch.no_grad():
        values_all = value_fn(
            critic_obs_all.reshape(-1, critic_obs_all.shape[-1]),
            ref_win_all.reshape(-1, ref_win_all.shape[-1]),
        ).reshape(B, N + 1)

    sanitized_cost = torch.where(torch.isfinite(cost_bd.total), cost_bd.total, torch.full_like(cost_bd.total, 50.0))
    step_costs = torch.clamp(sanitized_cost, 0.0, 50.0) * 0.1
    G_lambda = compute_truncated_lambda_return(
        costs=step_costs,
        values=values_all,
        dones=fallen_cum,
        gamma=cfg.train.gamma,
        lam=cfg.train.gae_lambda,
        use_value_bootstrap=cfg.train.use_value_bootstrap,
    )

    env_valid = torch.all(torch.isfinite(G_lambda), dim=1) & torch.all(
        torch.isfinite(stacked_trace.qpos), dim=(1, 2)
    )
    safe_G0 = torch.where(env_valid, G_lambda[:, 0], torch.zeros_like(G_lambda[:, 0]))
    policy_loss = torch.sum(safe_G0) / torch.clamp(torch.sum(env_valid.float()), min=1.0)

    with torch.no_grad():
        c0_body_pred = stacked_trace.body_pos[:, :H]
        c0_body_ref = ref_body_seq[:, :H]
        g_mpjpe_mm = 1000.0 * torch.mean(torch.linalg.norm(c0_body_pred - c0_body_ref, dim=-1))
        rel_pred = c0_body_pred - stacked_trace.qpos[:, :H, None, 0:3]
        rel_ref = c0_body_ref - ref_qpos_seq[:, :H, None, 0:3]
        mpjpe_mm = 1000.0 * torch.mean(torch.linalg.norm(rel_pred - rel_ref, dim=-1))

    return {
        "policy_loss": policy_loss,
        "G_lambda": G_lambda.detach(),
        "obs_critic": critic_obs_all[:, :N].detach(),
        "ref_critic": ref_win_all[:, :N].detach(),
        "env_valid": env_valid.detach(),
        "cost_total": torch.mean(cost_bd.total[:, :H]).detach(),
        "cost_body_local": torch.mean(cost_bd.body_pos_local[:, :H]).detach(),
        "cost_body_global": torch.mean(cost_bd.body_pos_global[:, :H]).detach(),
        "cost_torque": torch.mean(cost_bd.torque[:, :H]).detach(),
        "cost_foot_slip": torch.mean(cost_bd.foot_slip[:, :H]).detach(),
        "cost_smooth": torch.mean(cost_bd.action_smooth[:, :H]).detach(),
        "mpjpe_mm": mpjpe_mm.detach(),
        "g_mpjpe_mm": g_mpjpe_mm.detach(),
    }
