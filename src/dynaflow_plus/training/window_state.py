"""Closed-loop Window Continuation state manager + ReturnSampler resets (Paper Sec IV-C)."""

from __future__ import annotations

import numpy as np

from dynaflow_plus.config import Config
from dynaflow_plus.data.motion_lib import MotionLibJAX
from dynaflow_plus.data.return_sampler import ReturnSampler
from dynaflow_plus.sim.g1_constants import NUM_JOINTS


class WindowContinuationManager:
    """Maintains persistent vectorized env states across training iterations."""

    def __init__(
        self,
        cfg: Config,
        motion_lib: MotionLibJAX,
        seed: int = 0,
    ) -> None:
        self.cfg = cfg
        self.ml = motion_lib
        self.B = cfg.train.num_envs
        self.adv = cfg.train.advance_steps
        self.horizon_total = cfg.train.n_chunks * cfg.model.chunk_horizon
        self.max_ep = cfg.train.max_episode_steps
        self.rng = np.random.default_rng(seed)

        self.sampler = ReturnSampler(
            cfg=cfg.train.sampler,
            bin_count=motion_lib.num_bins,
            frame_count=motion_lib.num_frames,
            num_envs=self.B,
            max_step_reward=1.0,
            frame_to_bin=motion_lib.frame_to_bin_np,
        )

        self.qpos = np.zeros((self.B, 36), dtype=np.float32)
        self.qvel = np.zeros((self.B, 35), dtype=np.float32)
        self.prev_action = np.zeros((self.B, NUM_JOINTS), dtype=np.float32)
        self.frames = np.zeros((self.B,), dtype=np.int32)
        self.clip_ids = np.zeros((self.B,), dtype=np.int32)
        self.ep_steps = np.zeros((self.B,), dtype=np.int32)

        self.reset_envs(np.ones(self.B, dtype=bool))

    def reset_envs(self, reset_mask: np.ndarray) -> None:
        idx = np.nonzero(reset_mask)[0]
        if idx.size == 0:
            return
        if self.cfg.train.use_return_sampler:
            bins = self.sampler.sample_bins(self.rng, idx.size)
        else:
            bins = self.rng.integers(0, self.ml.num_bins, size=idx.size)
        margin = self.horizon_total + self.cfg.data.kp_lookahead_steps + 2
        frames, c_ids = self.ml.sample_frames_from_bins(self.rng, bins, margin_end=margin)

        qpos = self.ml.qpos_np[frames].copy()
        qvel = self.ml.qvel_np[frames].copy()

        # Mild initial state perturbation on reset (like DynaFlow)
        noise_std = self.cfg.train.init_state_noise
        if noise_std > 0.0:
            qpos[:, 7:] += self.rng.normal(0.0, noise_std, size=(idx.size, NUM_JOINTS)).astype(np.float32)
            qvel[:, 6:] += self.rng.normal(0.0, noise_std * 2.0, size=(idx.size, NUM_JOINTS)).astype(np.float32)

        self.qpos[idx] = qpos
        self.qvel[idx] = qvel
        self.prev_action[idx] = 0.0
        self.frames[idx] = frames
        self.clip_ids[idx] = c_ids
        self.ep_steps[idx] = 0

    def step_and_update(
        self,
        next_qpos: np.ndarray,
        next_qvel: np.ndarray,
        next_prev_action: np.ndarray,
        term_adv: np.ndarray,
        rew_adv: np.ndarray,
        env_valid: np.ndarray,
    ) -> dict[str, float]:
        """Advance persistent window states and record transitions into ReturnSampler."""
        # Per-step frames/clip_ends/timeouts over the executed `adv` steps
        step_offsets = np.arange(self.adv, dtype=np.int32)[None, :]  # (1, adv)
        step_frames = self.frames[:, None] + step_offsets
        clip_ends = self.ml.clip_end_np[self.clip_ids][:, None]
        margin = self.horizon_total + self.cfg.data.kp_lookahead_steps + 2

        clip_end_flags = (step_frames + margin) >= clip_ends
        step_ep = self.ep_steps[:, None] + step_offsets + 1
        timeout_flags = step_ep >= self.max_ep
        term_flags = term_adv.astype(bool) | (~env_valid[:, None])

        # Clip step_frames safely before recording into ReturnSampler
        safe_frames = np.minimum(step_frames, clip_ends)
        self.sampler.record_chunk(
            safe_frames, rew_adv.astype(np.float32), term_flags, clip_end_flags, timeout_flags
        )

        # Carry state forward if window continuation is enabled; else reset all (ablation)
        if not self.cfg.train.use_window_continuation:
            self.reset_envs(np.ones(self.B, dtype=bool))
            return {
                "term_rate": float(term_flags.any(axis=1).mean()),
                "reset_rate": 1.0,
                "sampler_entropy": self.sampler.entropy(),
            }

        env_term = term_flags.any(axis=1)
        env_clip_end = clip_end_flags.any(axis=1)
        env_timeout = timeout_flags.any(axis=1)
        reset_mask = env_term | env_clip_end | env_timeout

        keep = ~reset_mask
        self.qpos[keep] = next_qpos[keep]
        self.qvel[keep] = next_qvel[keep]
        self.prev_action[keep] = next_prev_action[keep]
        self.frames[keep] += self.adv
        self.ep_steps[keep] += self.adv

        self.reset_envs(reset_mask)
        return {
            "term_rate": float(env_term.mean()),
            "reset_rate": float(reset_mask.mean()),
            "sampler_entropy": self.sampler.entropy(),
        }
