"""GPU-resident 50Hz Motion Library for PyTorch training and evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class MotionLibTorch:
    def __init__(
        self,
        cache_path: str | Path,
        load_to_device: bool = True,
        device: str | torch.device = "cpu",
    ) -> None:
        self.cache_path = Path(cache_path)
        self.device = torch.device(device) if load_to_device else torch.device("cpu")
        data = np.load(self.cache_path, allow_pickle=False)

        self.num_frames = int(data["qpos"].shape[0])
        self.num_clips = int(data["clip_len"].shape[0])
        self.num_bins = int(data["bin_starts"].shape[0])

        # CPU copies for ReturnSampler / sampling / indexing
        self.clip_start_np = data["clip_start"].astype(np.int64)
        self.clip_end_np = data["clip_end"].astype(np.int64)
        self.clip_len_np = data["clip_len"].astype(np.int64)
        self.clip_names = [str(x) for x in data["clip_names"]]
        self.frame_to_clip_np = data["frame_to_clip"].astype(np.int64)
        self.frame_to_bin_np = data["frame_to_bin"].astype(np.int64)
        self.bin_starts_np = data["bin_starts"].astype(np.int64)
        self.bin_ends_np = data["bin_ends"].astype(np.int64)
        self.bin_clips_np = data["bin_clips"].astype(np.int64)
        self.qpos_np = data["qpos"].astype(np.float32)
        self.qvel_np = data["qvel"].astype(np.float32)
        self.cov_pos_np = data["cov_pos"].astype(np.float32)

        def to_t(arr: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
            return torch.as_tensor(arr, dtype=dtype, device=self.device)

        self.qpos = to_t(self.qpos_np, torch.float32)
        self.qvel = to_t(self.qvel_np, torch.float32)
        self.body_pos = to_t(data["body_pos"].astype(np.float32), torch.float32)
        self.kp_pos = to_t(data["kp_pos"].astype(np.float32), torch.float32)
        self.kp_vel = to_t(data["kp_vel"].astype(np.float32), torch.float32)
        self.clip_start = to_t(self.clip_start_np, torch.long)
        self.clip_end = to_t(self.clip_end_np, torch.long)
        self.frame_to_clip = to_t(self.frame_to_clip_np, torch.long)

        self.flow_mean = to_t(data["flow_mean"].astype(np.float32), torch.float32)
        self.flow_std = to_t(data["flow_std"].astype(np.float32), torch.float32)
        self.kp_mean = to_t(data["kp_mean"].astype(np.float32), torch.float32)
        self.kp_std = to_t(data["kp_std"].astype(np.float32), torch.float32)

    def normalize_flow(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.flow_mean) / self.flow_std

    def unnormalize_flow(self, x_norm: torch.Tensor) -> torch.Tensor:
        return x_norm * self.flow_std + self.flow_mean

    def clamp_to_clip(self, frames: torch.Tensor, clip_ids: torch.Tensor) -> torch.Tensor:
        lo = self.clip_start[clip_ids]
        hi = self.clip_end[clip_ids]
        return torch.clamp(frames, min=lo, max=hi)

    def get_segment(
        self, start_frames: torch.Tensor, clip_ids: torch.Tensor, length: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fetch length frames starting at start_frames + [0..length-1], clamped at clip_end."""
        offsets = torch.arange(length, dtype=torch.long, device=self.device)
        idx = start_frames.unsqueeze(-1) + offsets
        lo = self.clip_start[clip_ids].unsqueeze(-1)
        hi = self.clip_end[clip_ids].unsqueeze(-1)
        idx = torch.clamp(idx, min=lo, max=hi)
        return self.qpos[idx], self.qvel[idx], self.body_pos[idx]

    def get_kp_targets(
        self, frames: torch.Tensor, clip_ids: torch.Tensor, lookahead: int = 7
    ) -> tuple[torch.Tensor, torch.Tensor]:
        idx = self.clamp_to_clip(frames + lookahead, clip_ids)
        return self.kp_pos[idx], self.kp_vel[idx]

    def get_critic_window(
        self, frames: torch.Tensor, clip_ids: torch.Tensor, offsets: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        idx = frames.unsqueeze(-1) + offsets
        lo = self.clip_start[clip_ids].unsqueeze(-1)
        hi = self.clip_end[clip_ids].unsqueeze(-1)
        idx = torch.clamp(idx, min=lo, max=hi)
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
        return frames.astype(np.int64), c_ids.astype(np.int64)


MotionLib = MotionLibTorch
