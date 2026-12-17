"""Return-based adaptive reset sampling, ported from SuperMimic (reset_sampling.py).

Tracks discounted tracking return V[b] per motion bin b and produces a reset
distribution combining uniform exploration, softmax focus on low-return bins,
and an effort-based keep share so mastered hard motions retain practice.
"""

from __future__ import annotations

import numpy as np

from dynaflow_plus.config import ReturnSamplerConfig


class ReturnSampler:
    def __init__(
        self,
        cfg: ReturnSamplerConfig,
        bin_count: int,
        frame_count: int,
        num_envs: int,
        max_step_reward: float = 1.0,
        frame_to_bin: np.ndarray | None = None,
    ) -> None:
        assert 0.0 < cfg.gamma < 1.0, f"gamma must be in (0, 1), got {cfg.gamma}"
        assert cfg.explore + cfg.keep < 1.0, "explore + keep must be < 1.0"
        self.cfg = cfg
        self.bin_count = int(bin_count)
        self.frame_count = int(frame_count)
        self.num_envs = int(num_envs)
        self.v_max = float(max_step_reward) / (1.0 - cfg.gamma)
        self._frame_to_bin = None if frame_to_bin is None else np.asarray(frame_to_bin, dtype=np.int64)

        self.value = np.full((self.bin_count,), self.v_max, dtype=np.float32)
        self.count = np.zeros((self.bin_count,), dtype=np.float32)
        self.effort = np.zeros((self.bin_count,), dtype=np.float64)
        self.probs = np.full((self.bin_count,), 1.0 / self.bin_count, dtype=np.float32)

        shape = (self.num_envs, cfg.horizon)
        self._frames = np.zeros(shape, dtype=np.int64)
        self._rewards = np.zeros(shape, dtype=np.float32)
        self._terminated = np.zeros(shape, dtype=bool)
        self._clip_end = np.zeros(shape, dtype=bool)
        self._timed_out = np.zeros(shape, dtype=bool)
        self._step = 0

    def _bins(self, frames: np.ndarray) -> np.ndarray:
        if self._frame_to_bin is not None:
            return self._frame_to_bin[np.clip(frames, 0, self.frame_count - 1)]
        return (frames * self.bin_count) // self.frame_count

    def record(
        self,
        frames: np.ndarray,
        rewards: np.ndarray,
        terminated: np.ndarray,
        clip_end: np.ndarray,
        timed_out: np.ndarray,
    ) -> np.ndarray | None:
        """Record one step across all envs; every horizon steps update V & probs."""
        col = self._step
        self._frames[:, col] = frames
        self._rewards[:, col] = np.nan_to_num(rewards, nan=0.0, posinf=0.0, neginf=0.0)
        self._terminated[:, col] = terminated
        self._clip_end[:, col] = clip_end
        self._timed_out[:, col] = timed_out
        self._step += 1
        if self._step < self.cfg.horizon:
            return None
        self._step = 0
        self._update()
        self.probs = self._distribution()
        return self.probs

    def record_chunk(
        self,
        frames: np.ndarray,
        rewards: np.ndarray,
        terminated: np.ndarray,
        clip_end: np.ndarray,
        timed_out: np.ndarray,
    ) -> np.ndarray | None:
        """Record a sequence of T steps: arrays of shape (num_envs, T)."""
        out = None
        T = frames.shape[1]
        for t in range(T):
            res = self.record(
                frames[:, t], rewards[:, t], terminated[:, t], clip_end[:, t], timed_out[:, t]
            )
            if res is not None:
                out = res
        return out

    def sample_bins(self, rng: np.random.Generator, n: int) -> np.ndarray:
        p = self.probs.astype(np.float64)
        p = p / p.sum()
        return rng.choice(self.bin_count, size=n, replace=True, p=p)

    def _dones(self) -> np.ndarray:
        return self._terminated | self._clip_end | self._timed_out

    def _returns(self) -> np.ndarray:
        gamma = self.cfg.gamma
        rewards = self._rewards
        next_frames = np.minimum(self._frames + 1, self.frame_count - 1)
        next_value = np.where(
            self._terminated,
            0.0,
            np.where(
                self._clip_end,
                float(self.value.mean()),
                self.value[self._bins(next_frames)],
            ),
        ).astype(np.float32)
        dones = self._dones()
        returns = np.empty_like(rewards)
        next_return = next_value[:, -1].copy()
        for t in reversed(range(self.cfg.horizon)):
            next_return = np.where(dones[:, t], next_value[:, t], next_return)
            returns[:, t] = rewards[:, t] + gamma * next_return
            next_return = returns[:, t]
        return returns

    def _update(self) -> None:
        returns = self._returns()
        dones = self._dones()
        num_envs, horizon = dones.shape
        dones_i = dones.astype(np.int64)
        episode = np.cumsum(dones_i, axis=1) - dones_i
        envs = np.arange(num_envs, dtype=np.int64)[:, None]
        key = (envs * horizon + episode) * self.bin_count + self._bins(self._frames)

        keys, inverse, visits = np.unique(
            key.reshape(-1), return_inverse=True, return_counts=True
        )
        samples = np.zeros(keys.shape[0], dtype=np.float64)
        np.add.at(samples, inverse, returns.reshape(-1).astype(np.float64))
        samples /= visits.astype(np.float64)

        bins = keys % self.bin_count
        new = np.zeros_like(self.count, dtype=np.float64)
        total = np.zeros_like(self.value, dtype=np.float64)
        np.add.at(new, bins, 1.0)
        np.add.at(total, bins, samples)

        self.count = (np.minimum(self.count, float(self.cfg.memory)) + new).astype(np.float32)
        mask = new > 0
        self.value[mask] = (
            self.value[mask] + (total[mask] - new[mask] * self.value[mask]) / self.count[mask]
        ).astype(np.float32)

    def _distribution(self) -> np.ndarray:
        cfg = self.cfg
        logits = (-cfg.steepness * self.value / self.v_max).astype(np.float64)
        logits -= logits.max()
        exp_l = np.exp(logits)
        focus = exp_l / exp_l.sum()
        self.effort += focus ** 2
        keep = self.effort / self.effort.sum()
        explore = cfg.explore / self.bin_count
        probs = explore + (1.0 - cfg.explore - cfg.keep) * focus + cfg.keep * keep
        return (probs / probs.sum()).astype(np.float32)

    def entropy(self) -> float:
        p = np.clip(self.probs.astype(np.float64), 1e-12, 1.0)
        return float(-np.sum(p * np.log(p)))

    def state_dict(self) -> dict[str, np.ndarray]:
        return {
            "value": self.value.copy(),
            "count": self.count.copy(),
            "effort": self.effort.copy(),
            "probs": self.probs.copy(),
        }

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        self.value = state["value"].astype(np.float32).copy()
        self.count = state["count"].astype(np.float32).copy()
        self.effort = state["effort"].astype(np.float64).copy()
        self.probs = state["probs"].astype(np.float32).copy()
