"""Real-simulator online experience collector + ReturnSampler RSI + ReplayBuffer writer."""

from __future__ import annotations

import numpy as np
import torch

from dynaflow_plus.config import Config
from dynaflow_plus.data.motion_lib import MotionLibTorch
from dynaflow_plus.data.return_sampler import ReturnSampler
from dynaflow_plus.sim.coords import build_keypoint_condition, encode_segment, state_to_obs
from dynaflow_plus.sim.g1_constants import NUM_JOINTS
from dynaflow_plus.sim.real_env import G1RealEnv
from dynaflow_plus.training.lambda_return import sample_keypoint_masks
from dynaflow_plus.training.losses import compute_bounded_tracking_reward, compute_termination
from dynaflow_plus.world_model.replay_buffer import ReplayBuffer
from dynaflow_plus.world_model.representation import GenCoordRepresentation


class RealSimCollector:
    """Collects real-physics transitions in G1RealEnv into ReplayBuffer and drives ReturnSampler."""

    def __init__(
        self,
        cfg: Config,
        real_env: G1RealEnv,
        motion_lib: MotionLibTorch,
        replay_buffer: ReplayBuffer,
        seed: int = 0,
    ) -> None:
        self.cfg = cfg
        self.env = real_env
        self.ml = motion_lib
        self.buffer = replay_buffer
        self.device = real_env.device
        self.B = int(cfg.train.collect_num_envs)
        self.H = int(cfg.model.chunk_horizon)
        self.horizon_total = int(cfg.train.n_chunks * self.H)
        self.max_ep = int(cfg.train.max_episode_steps)
        self.margin = self.horizon_total + int(cfg.data.kp_lookahead_steps) + 2
        self.np_rng = np.random.default_rng(seed)

        self.sampler = ReturnSampler(
            cfg=cfg.train.sampler,
            bin_count=motion_lib.num_bins,
            frame_count=motion_lib.num_frames,
            num_envs=self.B,
            max_step_reward=1.0,
            frame_to_bin=motion_lib.frame_to_bin_np,
        )

        self.frames = np.zeros((self.B,), dtype=np.int64)
        self.clip_ids = np.zeros((self.B,), dtype=np.int64)
        self.ep_steps = np.zeros((self.B,), dtype=np.int64)

        self.prev_action = torch.zeros((self.B, NUM_JOINTS), dtype=torch.float32, device=self.device)
        self._chunk_actions = torch.zeros((self.B, self.H, NUM_JOINTS), dtype=torch.float32, device=self.device)
        self._chunk_pos = np.full((self.B,), self.H, dtype=np.int64)

        self.env.init_batch(self.B)
        self.reset_envs(np.ones(self.B, dtype=bool))

    def reset_envs(self, reset_mask: np.ndarray) -> None:
        idx = np.nonzero(reset_mask)[0]
        if idx.size == 0:
            return
        if self.cfg.train.use_return_sampler:
            bins = self.sampler.sample_bins(self.np_rng, idx.size)
        else:
            bins = self.np_rng.integers(0, self.ml.num_bins, size=idx.size)
        frames, c_ids = self.ml.sample_frames_from_bins(self.np_rng, bins, margin_end=self.margin)

        qpos = self.ml.qpos_np[frames].copy()
        qvel = self.ml.qvel_np[frames].copy()

        noise_std = self.cfg.train.init_state_noise
        if noise_std > 0.0:
            qpos[:, 7:] += self.np_rng.normal(0.0, noise_std, size=(idx.size, NUM_JOINTS)).astype(np.float32)
            qvel[:, 6:] += self.np_rng.normal(0.0, noise_std * 2.0, size=(idx.size, NUM_JOINTS)).astype(np.float32)

        qpos_t = torch.from_numpy(qpos).to(self.device)
        qvel_t = torch.from_numpy(qvel).to(self.device)
        self.env.reset_batch(qpos_t, qvel_t, env_ids=idx)

        self.frames[idx] = frames
        self.clip_ids[idx] = c_ids
        self.ep_steps[idx] = 0
        self.prev_action[idx] = 0.0
        self._chunk_pos[idx] = self.H  # force replan on next collect step

    @torch.no_grad()
    def _plan_chunks(self, policy, qpos: torch.Tensor, qvel: torch.Tensor, idx_np: np.ndarray) -> None:
        """Query policy (no_grad) for envs in `idx_np` whose action chunk finished or reset."""
        idx_t = torch.as_tensor(idx_np, dtype=torch.long, device=self.device)
        sub_B = idx_t.numel()
        q_sub = qpos[idx_t]
        dq_sub = qvel[idx_t]
        pa_sub = self.prev_action[idx_t]
        f_sub = torch.as_tensor(self.frames[idx_np], dtype=torch.long, device=self.device)
        c_sub = torch.as_tensor(self.clip_ids[idx_np], dtype=torch.long, device=self.device)

        ref_q, ref_dq, _ = self.ml.get_segment(f_sub + 1, c_sub, self.H)
        obs = state_to_obs(q_sub, dq_sub, pa_sub, self.env.default_q)
        s_ref = self.ml.normalize_flow(encode_segment(ref_q, ref_dq, q_sub))
        eps = torch.randn((sub_B, self.H, self.cfg.model.flow_state_dim), device=self.device)

        mix_p = float(self.cfg.train.collect_mixed_mode_prob)
        if mix_p > 0.0:
            is_mix = torch.rand((sub_B, 1), device=self.device) < mix_p
            t = torch.where(is_mix, torch.rand((sub_B, 1), device=self.device), torch.ones((sub_B, 1), device=self.device))
            rand_mask = sample_keypoint_masks(
                sub_B,
                6,
                self.cfg.train.kp_drop_prob,
                self.cfg.train.p_uncond,
                self.cfg.train.p_full,
                self.device,
            )
            kp_mask = torch.where(is_mix, rand_mask, torch.ones((sub_B, 6), device=self.device))
        else:
            t = torch.ones((sub_B, 1), device=self.device)
            kp_mask = torch.ones((sub_B, 6), device=self.device)

        x_t = (1.0 - t.unsqueeze(-1)) * eps + t.unsqueeze(-1) * s_ref
        kp_p, kp_v = self.ml.get_kp_targets(f_sub, c_sub, self.cfg.data.kp_lookahead_steps)
        cond = build_keypoint_condition(kp_p, kp_v, q_sub, kp_mask, self.ml.kp_mean, self.ml.kp_std)

        use_bf16 = bool(self.cfg.train.use_bf16 and self.device.type == "cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            acts = policy(x_t, obs, cond, t).float()

        self._chunk_actions[idx_t] = acts
        self._chunk_pos[idx_np] = 0

    @torch.no_grad()
    def collect_steps(
        self, policy, num_steps: int
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """Step G1RealEnv `num_steps` times, fill ReplayBuffer & ReturnSampler, return norm batches."""
        policy.eval()
        states_q: list[torch.Tensor] = []
        actions_q: list[torch.Tensor] = []

        term_sum = 0.0
        reset_sum = 0.0
        rew_sum = 0.0
        mpjpe_sum = torch.zeros((), dtype=torch.float32, device=self.device)

        env_idx_t = torch.arange(self.B, dtype=torch.long, device=self.device)
        noise_std = float(self.cfg.train.collect_explore_noise)
        clip_lim = float(self.cfg.sim.action_clip)

        for _ in range(int(num_steps)):
            curr_qpos, curr_qvel = self.env.get_batch_state()
            need_plan = np.nonzero(self._chunk_pos >= self.H)[0]
            if need_plan.size > 0:
                self._plan_chunks(policy, curr_qpos, curr_qvel, need_plan)

            pos_t = torch.as_tensor(self._chunk_pos, dtype=torch.long, device=self.device)
            action = self._chunk_actions[env_idx_t, pos_t]
            if noise_std > 0.0:
                action = torch.clamp(action + noise_std * torch.randn_like(action), -clip_lim, clip_lim)

            state_before = GenCoordRepresentation.pack_full_state(curr_qpos, curr_qvel)
            trace = self.env.step_batch(action)

            f_t = torch.as_tensor(self.frames, dtype=torch.long, device=self.device)
            c_t = torch.as_tensor(self.clip_ids, dtype=torch.long, device=self.device)
            ref_q, _, ref_body = self.ml.get_segment(f_t + 1, c_t, 1)
            ref_q1 = ref_q[:, 0]
            ref_body1 = ref_body[:, 0]

            track_rew = compute_bounded_tracking_reward(
                trace.body_pos, ref_body1, sigma=self.cfg.train.sampler.reward_sigma
            )
            track_rew = torch.where(torch.isfinite(track_rew), track_rew, torch.zeros_like(track_rew))
            term_t = compute_termination(
                trace.qpos, ref_q1, self.cfg.train.term_height_err, self.cfg.train.term_tilt_deg
            )

            rel_pred = trace.body_pos - trace.qpos[:, None, 0:3]
            rel_ref = ref_body1 - ref_q1[:, None, 0:3]
            step_mpjpe_mm = 1000.0 * torch.mean(torch.linalg.norm(rel_pred - rel_ref, dim=-1))

            term_np = term_t.cpu().numpy().astype(bool)
            clip_ends = self.ml.clip_end_np[self.clip_ids]
            clip_end_np = (self.frames + self.margin) >= clip_ends
            timeout_np = (self.ep_steps + 1) >= self.max_ep
            truncated_np = (clip_end_np | timeout_np) & (~term_np)

            self.buffer.insert(
                state=state_before,
                action=action,
                prev_action=self.prev_action,
                frame=f_t,
                clip_id=c_t,
                terminated=term_t,
                truncated=torch.from_numpy(truncated_np).to(self.device),
            )
            states_q.append(state_before)
            actions_q.append(action)

            rew_np = track_rew.cpu().numpy().astype(np.float32)
            safe_frames = np.minimum(self.frames, clip_ends)
            self.sampler.record(
                safe_frames,
                rew_np,
                term_np,
                clip_end_np,
                timeout_np & (~clip_end_np),
            )

            self.prev_action = action
            self.frames += 1
            self.ep_steps += 1
            self._chunk_pos += 1

            reset_mask = term_np | clip_end_np | timeout_np
            if np.any(reset_mask):
                self.reset_envs(reset_mask)

            term_sum += float(term_np.mean())
            reset_sum += float(reset_mask.mean())
            rew_sum += float(rew_np.mean())
            mpjpe_sum += step_mpjpe_mm

        n = max(int(num_steps), 1)
        stats = {
            "sim/term_rate": term_sum / n,
            "sim/reset_rate": reset_sum / n,
            "sim/track_rew": rew_sum / n,
            "sim/mpjpe_mm": float(mpjpe_sum.item()) / n,
            "sim/sampler_entropy": self.sampler.entropy(),
        }
        return torch.cat(states_q, dim=0), torch.cat(actions_q, dim=0), stats
