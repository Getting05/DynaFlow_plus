"""Truncated lambda-return (Eq. 2), gradient damping hook, and scan-based multi-chunk rollout."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from mujoco import mjx

from dynaflow_plus.config import Config
from dynaflow_plus.data.motion_lib import MotionLibJAX
from dynaflow_plus.sim.coords import (
    build_keypoint_condition,
    encode_critic_ref_window,
    encode_segment,
    state_to_obs,
)
from dynaflow_plus.sim.mjx_env import G1MJXEnv, StepTrace
from dynaflow_plus.training.losses import (
    compute_bounded_tracking_reward,
    compute_step_cost,
    compute_termination,
)


def make_damp_and_clip_fn(decay: float = 0.85, max_norm: float = 50.0):
    """Identity in forward pass; in backward pass damps & norm-clips state cotangents.

    Prevents exponential Lyapunov amplification across 80 MJX contact substeps while
    keeping forward physics 100% exact and preserving smooth long-horizon gradients.
    """

    @jax.custom_vjp
    def _hook(x: jnp.ndarray) -> jnp.ndarray:
        return x

    def _fwd(x: jnp.ndarray):
        return x, ()

    def _bwd(_, g: jnp.ndarray):
        g = jnp.where(jnp.isfinite(g), g, jnp.zeros_like(g))
        g = g * decay
        norm = jnp.linalg.norm(g, axis=-1, keepdims=True)
        scale = jnp.minimum(1.0, max_norm / (norm + 1e-8))
        return (g * scale,)

    _hook.defvjp(_fwd, _bwd)
    return _hook


_STEP_GRAD_HOOK = make_damp_and_clip_fn(decay=0.85, max_norm=20.0)
_ACTION_GRAD_HOOK = make_damp_and_clip_fn(decay=1.0, max_norm=5.0)


def compute_truncated_lambda_return(
    costs: jnp.ndarray,
    values: jnp.ndarray,
    dones: jnp.ndarray,
    gamma: float,
    lam: float,
    use_value_bootstrap: bool = True,
) -> jnp.ndarray:
    """Truncated lambda-return for costs (Paper Eq. 2)."""
    N = costs.shape[1]
    if not use_value_bootstrap:
        values = jnp.zeros_like(values)

    alive = 1.0 - dones.astype(costs.dtype)
    G_next = values[:, N]

    def scan_back(carry_G, inputs):
        c_k, v_next, alive_k = inputs
        G_k = c_k + gamma * ((1.0 - lam) * v_next + lam * carry_G)
        return G_k, G_k

    inputs = (
        jnp.swapaxes(costs, 0, 1)[::-1],
        jnp.swapaxes(values[:, 1:], 0, 1)[::-1],
        jnp.swapaxes(alive, 0, 1)[::-1],
    )
    _, G_rev = jax.lax.scan(scan_back, G_next, inputs)
    return jnp.swapaxes(G_rev[::-1], 0, 1)


def sample_keypoint_masks(
    rng: jax.Array,
    batch_size: int,
    num_kp: int,
    p_drop: float,
    p_uncond: float,
    p_full: float,
) -> jnp.ndarray:
    """Per-site independent dropout + explicit m=0 (uncond) and m=1 (full) modes."""
    k_site, k_mode = jax.random.split(rng)
    site_keep = (jax.random.uniform(k_site, (batch_size, num_kp)) >= p_drop).astype(jnp.float32)
    mode_u = jax.random.uniform(k_mode, (batch_size, 1))
    mask = jnp.where(mode_u < p_uncond, jnp.zeros_like(site_keep), site_keep)
    mask = jnp.where(
        (mode_u >= p_uncond) & (mode_u < p_uncond + p_full),
        jnp.ones_like(site_keep),
        mask,
    )
    return mask


def rollout_multi_chunk(
    policy,
    value_fn,
    env: G1MJXEnv,
    motion_lib: MotionLibJAX,
    cfg: Config,
    init_qpos: jnp.ndarray,
    init_qvel: jnp.ndarray,
    init_prev_action: jnp.ndarray,
    start_frames: jnp.ndarray,
    clip_ids: jnp.ndarray,
    rng: jax.Array,
) -> dict[str, jnp.ndarray]:
    """Scan-based differentiable n-chunk (n=4, H=5 -> N=20) rollout with detached chunks 1..n-1."""
    B = init_qpos.shape[0]
    H = cfg.model.chunk_horizon
    n_chunks = cfg.train.n_chunks
    N = n_chunks * H
    kp_lookahead = cfg.data.kp_lookahead_steps
    critic_offsets = jnp.asarray(cfg.data.critic_lookahead_offsets, dtype=jnp.int32)

    rng, k_t, k_mask, k_eps = jax.random.split(rng, 4)

    t = jax.random.uniform(k_t, (B, 1))
    if cfg.train.t_tracking_prob > 0.0:
        rng, k_tb = jax.random.split(rng)
        is_trk = jax.random.uniform(k_tb, (B, 1)) < cfg.train.t_tracking_prob
        t = jnp.where(is_trk, jnp.ones_like(t), t)

    kp_mask = sample_keypoint_masks(
        k_mask, B, 6, cfg.train.kp_drop_prob, cfg.train.p_uncond, cfg.train.p_full
    )
    eps_all = jax.random.normal(k_eps, (n_chunks, B, H, cfg.model.flow_state_dim))

    init_data = jax.vmap(env.make_data)(init_qpos, init_qvel)

    def rollout_h_steps(data_b: mjx.Data, prev_act_b: jnp.ndarray, actions_b: jnp.ndarray):
        acts_hb = jnp.swapaxes(actions_b, 0, 1)  # (H, B, 29)

        def step_body(carry, a_b):
            d_b, pa_b = carry
            d_b = d_b.replace(
                qpos=_STEP_GRAD_HOOK(d_b.qpos),
                qvel=_STEP_GRAD_HOOK(d_b.qvel),
            )
            d_next, tr = jax.vmap(env.control_step)(d_b, a_b)
            return (d_next, a_b), (tr, pa_b)

        (d_end, pa_end), (tr_hb, pa_hb) = jax.lax.scan(step_body, (data_b, prev_act_b), acts_hb)
        tr_bh = jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 0, 1), tr_hb)
        pa_bh = jnp.swapaxes(pa_hb, 0, 1)
        return d_end, pa_end, tr_bh, pa_bh

    def eval_policy_for_chunk(curr_q, curr_dq, curr_pa, chunk_start, eps_j):
        ref_qpos_j, ref_qvel_j, ref_body_j = motion_lib.get_segment(chunk_start + 1, clip_ids, H)
        obs_j = state_to_obs(curr_q, curr_dq, curr_pa, env.default_q)
        S_ref_enc = motion_lib.normalize_flow(encode_segment(ref_qpos_j, ref_qvel_j, curr_q))
        X_t = (1.0 - t[:, None, :]) * eps_j + t[:, None, :] * S_ref_enc
        kp_pos_j, kp_vel_j = motion_lib.get_kp_targets(chunk_start, clip_ids, kp_lookahead)
        cond_j = build_keypoint_condition(
            kp_pos_j, kp_vel_j, curr_q, kp_mask, motion_lib.kp_mean, motion_lib.kp_std
        )
        actions_j = policy(X_t, obs_j, cond_j, t)
        return actions_j, ref_qpos_j, ref_qvel_j, ref_body_j

    # Chunk 0 (differentiable wrt policy parameters theta)
    actions_0, ref_q0, ref_dq0, ref_b0 = eval_policy_for_chunk(
        init_data.qpos, init_data.qvel, init_prev_action, start_frames, eps_all[0]
    )
    actions_0_clipped = _ACTION_GRAD_HOOK(actions_0.reshape(B, -1)).reshape(B, H, -1)
    data_1, pa_1, tr_0, prev_0 = rollout_h_steps(init_data, init_prev_action, actions_0_clipped)

    # Chunks 1 .. n_chunks-1 via jax.lax.scan (actions detached; physics carry differentiable!)
    if n_chunks > 1:
        chunk_indices = jnp.arange(1, n_chunks, dtype=jnp.int32)
        eps_rest = eps_all[1:]

        def rest_chunk_body(carry, chunk_in):
            d_b, pa_b = carry
            c_idx, eps_j = chunk_in
            c_start = start_frames + c_idx * H
            actions_j, ref_qj, ref_dqj, ref_bj = eval_policy_for_chunk(
                jax.lax.stop_gradient(d_b.qpos),
                jax.lax.stop_gradient(d_b.qvel),
                jax.lax.stop_gradient(pa_b),
                c_start,
                eps_j,
            )
            actions_j = jax.lax.stop_gradient(actions_j)
            d_next, pa_next, tr_j, prev_j = rollout_h_steps(d_b, pa_b, actions_j)
            return (d_next, pa_next), (tr_j, prev_j, ref_qj, ref_dqj, ref_bj)

        _, (tr_rest, prev_rest, ref_q_rest, ref_dq_rest, ref_b_rest) = jax.lax.scan(
            rest_chunk_body, (data_1, pa_1), (chunk_indices, eps_rest)
        )

        def merge_chunks(c0, crest):
            crest_b = jnp.swapaxes(crest, 0, 1)
            crest_flat = crest_b.reshape((B, (n_chunks - 1) * H) + crest_b.shape[3:])
            return jnp.concatenate([c0, crest_flat], axis=1)

        stacked_trace = jax.tree_util.tree_map(merge_chunks, tr_0, tr_rest)
        prev_acts_seq = merge_chunks(prev_0, prev_rest)
        ref_qpos_seq = merge_chunks(ref_q0, ref_q_rest)
        ref_qvel_seq = merge_chunks(ref_dq0, ref_dq_rest)
        ref_body_seq = merge_chunks(ref_b0, ref_b_rest)
    else:
        stacked_trace = tr_0
        prev_acts_seq = prev_0
        ref_qpos_seq = ref_q0
        ref_qvel_seq = ref_dq0
        ref_body_seq = ref_b0

    cost_bd = compute_step_cost(
        stacked_trace, prev_acts_seq, ref_qpos_seq, ref_qvel_seq, ref_body_seq, env, cfg.train.weights
    )

    term_seq = compute_termination(
        stacked_trace.qpos, ref_qpos_seq, cfg.train.term_height_err, cfg.train.term_tilt_deg
    )
    fallen_cum = jnp.cumsum(term_seq.astype(jnp.int32), axis=1) > 0

    all_qpos = jnp.concatenate([init_qpos[:, None, :], stacked_trace.qpos], axis=1)
    all_qvel = jnp.concatenate([init_qvel[:, None, :], stacked_trace.qvel], axis=1)
    all_pa = jnp.concatenate([init_prev_action[:, None, :], stacked_trace.action], axis=1)
    obs_all = state_to_obs(all_qpos, all_qvel, all_pa, env.default_q)

    step_frames_all = start_frames[:, None] + jnp.arange(N + 1, dtype=jnp.int32)[None, :]
    c_ids_all = jnp.broadcast_to(clip_ids[:, None], (B, N + 1))
    rq_w, rv_w = motion_lib.get_critic_window(
        step_frames_all.reshape(-1), c_ids_all.reshape(-1), critic_offsets
    )
    ref_win_all = encode_critic_ref_window(
        rq_w, rv_w, all_qpos.reshape(-1, 36)
    ).reshape(B, N + 1, -1)

    critic_obs_all = obs_all[..., :68]  # state-only s_hat (no prev_action leak)
    values_all = value_fn(
        critic_obs_all.reshape(-1, critic_obs_all.shape[-1]),
        ref_win_all.reshape(-1, ref_win_all.shape[-1]),
    ).reshape(B, N + 1)

    step_costs = jnp.clip(jnp.where(jnp.isfinite(cost_bd.total), cost_bd.total, 50.0), 0.0, 50.0) * 0.1
    G_lambda = compute_truncated_lambda_return(
        costs=step_costs,
        values=values_all,
        dones=fallen_cum,
        gamma=cfg.train.gamma,
        lam=cfg.train.gae_lambda,
        use_value_bootstrap=cfg.train.use_value_bootstrap,
    )

    env_valid = jnp.all(jnp.isfinite(G_lambda), axis=1) & jnp.all(
        jnp.isfinite(stacked_trace.qpos), axis=(1, 2)
    )
    safe_G0 = jnp.where(env_valid, G_lambda[:, 0], 0.0)
    policy_loss = jnp.sum(safe_G0) / jnp.maximum(jnp.sum(env_valid), 1.0)

    track_rew = compute_bounded_tracking_reward(
        stacked_trace.body_pos, ref_body_seq, sigma=cfg.train.sampler.reward_sigma
    )
    track_rew = jnp.where(jnp.isfinite(track_rew), track_rew, 0.0)

    adv = cfg.train.advance_steps
    next_qpos = all_qpos[:, adv, :]
    next_qvel = all_qvel[:, adv, :]
    next_prev_action = stacked_trace.action[:, adv - 1, :]

    c0_body_pred = stacked_trace.body_pos[:, :H]
    c0_body_ref = ref_body_seq[:, :H]
    g_mpjpe_mm = 1000.0 * jnp.mean(jnp.linalg.norm(c0_body_pred - c0_body_ref, axis=-1))
    rel_pred = c0_body_pred - stacked_trace.qpos[:, :H, None, 0:3]
    rel_ref = c0_body_ref - ref_qpos_seq[:, :H, None, 0:3]
    mpjpe_mm = 1000.0 * jnp.mean(jnp.linalg.norm(rel_pred - rel_ref, axis=-1))

    return {
        "policy_loss": policy_loss,
        "G_lambda": jax.lax.stop_gradient(G_lambda),
        "obs_critic": jax.lax.stop_gradient(critic_obs_all[:, :N]),
        "ref_critic": jax.lax.stop_gradient(ref_win_all[:, :N]),
        "env_valid": jax.lax.stop_gradient(env_valid),
        "next_qpos": jax.lax.stop_gradient(next_qpos),
        "next_qvel": jax.lax.stop_gradient(next_qvel),
        "next_prev_action": jax.lax.stop_gradient(next_prev_action),
        "term_adv": jax.lax.stop_gradient(term_seq[:, :adv]),
        "rew_adv": jax.lax.stop_gradient(track_rew[:, :adv]),
        "cost_total": jax.lax.stop_gradient(jnp.mean(cost_bd.total[:, :H])),
        "cost_body_local": jax.lax.stop_gradient(jnp.mean(cost_bd.body_pos_local[:, :H])),
        "cost_body_global": jax.lax.stop_gradient(jnp.mean(cost_bd.body_pos_global[:, :H])),
        "cost_torque": jax.lax.stop_gradient(jnp.mean(cost_bd.torque[:, :H])),
        "cost_foot_slip": jax.lax.stop_gradient(jnp.mean(cost_bd.foot_slip[:, :H])),
        "cost_smooth": jax.lax.stop_gradient(jnp.mean(cost_bd.action_smooth[:, :H])),
        "mpjpe_mm": jax.lax.stop_gradient(mpjpe_mm),
        "g_mpjpe_mm": jax.lax.stop_gradient(g_mpjpe_mm),
    }
