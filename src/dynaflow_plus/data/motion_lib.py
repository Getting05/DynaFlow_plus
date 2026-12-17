"""GPU-resident 50Hz Motion Library for JAX/MJX training and evaluation."""

from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import numpy as np


class MotionLibJAX:
    def __init__(self, cache_path: str | Path, load_to_device: bool = True) -> None:
        self.cache_path = Path(cache_path)
        data = np.load(self.cache_path, allow_pickle=False)

        self.num_frames = int(data["qpos"].shape[0])
        self.num_clips = int(data["clip_len"].shape[0])
        self.num_bins = int(data["bin_starts"].shape[0])

        # CPU copies for fast ReturnSampler / sampling / indexing
        self.clip_start_np = data["clip_start"].astype(np.int32)
        self.clip_end_np = data["clip_end"].astype(np.int32)
        self.clip_len_np = data["clip_len"].astype(np.int32)
        self.clip_names = [str(x) for x in data["clip_names"]]
        self.frame_to_clip_np = data["frame_to_clip"].astype(np.int32)
        self.frame_to_bin_np = data["frame_to_bin"].astype(np.int32)
        self.bin_starts_np = data["bin_starts"].astype(np.int32)
        self.bin_ends_np = data["bin_ends"].astype(np.int32)
        self.bin_clips_np = data["bin_clips"].astype(np.int32)
        self.qpos_np = data["qpos"].astype(np.float32)
        self.qvel_np = data["qvel"].astype(np.float32)
        self.cov_pos_np = data["cov_pos"].astype(np.float32)

        to_arr = jnp.asarray if load_to_device else np.asarray
        self.qpos = to_arr(data["qpos"].astype(np.float32))
        self.qvel = to_arr(data["qvel"].astype(np.float32))
        self.body_pos = to_arr(data["body_pos"].astype(np.float32))
        self.kp_pos = to_arr(data["kp_pos"].astype(np.float32))
        self.kp_vel = to_arr(data["kp_vel"].astype(np.float32))
        self.clip_start = to_arr(self.clip_start_np)
        self.clip_end = to_arr(self.clip_end_np)
        self.frame_to_clip = to_arr(self.frame_to_clip_np)

        self.flow_mean = to_arr(data["flow_mean"].astype(np.float32))
        self.flow_std = to_arr(data["flow_std"].astype(np.float32))
        self.kp_mean = to_arr(data["kp_mean"].astype(np.float32))
        self.kp_std = to_arr(data["kp_std"].astype(np.float32))

    def normalize_flow(self, x: jnp.ndarray) -> jnp.ndarray:
        return (x - self.flow_mean) / self.flow_std

    def unnormalize_flow(self, x_norm: jnp.ndarray) -> jnp.ndarray:
        return x_norm * self.flow_std + self.flow_mean

    def clamp_to_clip(self, frames: jnp.ndarray, clip_ids: jnp.ndarray) -> jnp.ndarray:
        lo = self.clip_start[clip_ids]
        hi = self.clip_end[clip_ids]
        return jnp.clip(frames, lo, hi)

    def get_segment(
        self, start_frames: jnp.ndarray, clip_ids: jnp.ndarray, length: int
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Fetch length frames starting at start_frames + [0..length-1], clamped at clip_end."""
        offsets = jnp.arange(length, dtype=jnp.int32)
        idx = start_frames[..., None] + offsets
        lo = self.clip_start[clip_ids][..., None]
        hi = self.clip_end[clip_ids][..., None]
        idx = jnp.clip(idx, lo, hi)
        return self.qpos[idx], self.qvel[idx], self.body_pos[idx]

    def get_kp_targets(
        self, frames: jnp.ndarray, clip_ids: jnp.ndarray, lookahead: int = 7
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        idx = self.clamp_to_clip(frames + lookahead, clip_ids)
        return self.kp_pos[idx], self.kp_vel[idx]

    def get_critic_window(
        self, frames: jnp.ndarray, clip_ids: jnp.ndarray, offsets: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        idx = frames[..., None] + offsets
        lo = self.clip_start[clip_ids][..., None]
        hi = self.clip_end[clip_ids][..., None]
        idx = jnp.clip(idx, lo, hi)
        return self.qpos[idx], self.qvel[idx]

    def sample_frames_from_bins(
        self,
        rng: np.random.Generator,
        bins: np.ndarray,
        margin_end: int = 25,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Given sampled bin IDs, sample a valid start frame inside each bin."""
        b_starts = self.bin_starts_np[bins]
        b_ends = self.bin_ends_np[bins]
        c_ids = self.bin_clips_np[bins]
        c_starts = self.clip_start_np[c_ids]
        c_max_start = np.maximum(c_starts, self.clip_end_np[c_ids] - margin_end)
        hi = np.minimum(b_ends, c_max_start)
        lo = np.minimum(b_starts, hi)
        span = np.maximum(hi - lo + 1, 1)
        frames = lo + (rng.integers(0, 1 << 30, size=len(bins)) % span)
        return frames.astype(np.int32), c_ids.astype(np.int32)
