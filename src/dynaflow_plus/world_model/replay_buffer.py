"""GPU circular ReplayBuffer with done-free trajectory sampling (ported from SuperMimic)."""

from __future__ import annotations

import torch


class ReplayBuffer:
    """Per-env circular replay buffer storing real simulator transitions."""

    def __init__(
        self,
        buffer_size: int,
        num_envs: int,
        state_dim: int = 71,
        action_dim: int = 29,
        device: str | torch.device = "cpu",
    ) -> None:
        self.buffer_size = int(buffer_size)
        self.num_envs = int(num_envs)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.device = torch.device(device)
        self.num_transitions = 0
        self._step = 0

        E, T = self.num_envs, self.buffer_size
        self.state = torch.zeros((E, T, state_dim), dtype=torch.float32, device=self.device)
        self.action = torch.zeros((E, T, action_dim), dtype=torch.float32, device=self.device)
        self.prev_action = torch.zeros((E, T, action_dim), dtype=torch.float32, device=self.device)
        self.frame = torch.zeros((E, T), dtype=torch.long, device=self.device)
        self.clip_id = torch.zeros((E, T), dtype=torch.long, device=self.device)
        self.terminated = torch.zeros((E, T), dtype=torch.bool, device=self.device)
        self.truncated = torch.zeros((E, T), dtype=torch.bool, device=self.device)

    def insert(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor,
        frame: torch.Tensor,
        clip_id: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
    ) -> None:
        assert state.shape == (self.num_envs, self.state_dim)
        idx = self._step
        self.state[:, idx] = state.to(self.device, dtype=torch.float32)
        self.action[:, idx] = action.to(self.device, dtype=torch.float32)
        self.prev_action[:, idx] = prev_action.to(self.device, dtype=torch.float32)
        self.frame[:, idx] = frame.to(self.device, dtype=torch.long)
        self.clip_id[:, idx] = clip_id.to(self.device, dtype=torch.long)
        self.terminated[:, idx] = terminated.to(self.device, dtype=torch.bool)
        self.truncated[:, idx] = truncated.to(self.device, dtype=torch.bool)

        self._step = (self._step + 1) % self.buffer_size
        self.num_transitions = min(self.buffer_size, self.num_transitions + 1)

    def sample_sequences(
        self, sequence_length: int, batch_size: int, num_batches: int = 1
    ) -> dict[str, torch.Tensor]:
        """Sample done-free trajectory windows (no terminated|truncated in [0..L-2]).

        When num_batches == 1, returns tensors of shape (batch_size, L, ...).
        When num_batches > 1, computes validity once and returns (num_batches, batch_size, L, ...).
        """
        L, B, K, E, T = int(sequence_length), int(batch_size), int(num_batches), self.num_envs, self.buffer_size
        dev, n = self.device, self.num_transitions
        if L > T:
            raise ValueError(f"sequence_length {L} exceeds buffer_size {T}")
        if n < L:
            raise RuntimeError(f"ReplayBuffer has {n} transitions < sequence_length {L}")

        base = self._step if n == T else 0
        ages = torch.arange(T, device=dev)
        ring_idx = (base + ages) % T
        ended = (self.terminated | self.truncated)[:, ring_idx].long()

        c = torch.cat(
            [ended.new_zeros(E, 1), ended.cumsum(dim=1), ended.new_zeros(E, L - 1)],
            dim=1,
        )
        valid = (c[:, L - 1 : L - 1 + T] == c[:, :T]) & (ages + L - 1 < n)
        csum = valid.cumsum(dim=1, dtype=torch.long)
        total = csum[:, -1]
        if not (total > 0).any():
            raise RuntimeError(f"No valid done-free sequences of length L={L} in buffer (n={n})")

        total_samples = B * K
        env_idx = torch.multinomial((total > 0).float(), total_samples, replacement=True)
        u = (torch.rand(total_samples, device=dev) * total[env_idx].float()).long()
        age_start = torch.searchsorted(csum[env_idx], u.unsqueeze(-1), right=True).squeeze(-1)
        slot = (base + age_start.unsqueeze(-1) + torch.arange(L, device=dev)) % T
        e_col = env_idx.unsqueeze(-1)

        out = {
            "state": self.state[e_col, slot],
            "action": self.action[e_col, slot],
            "prev_action": self.prev_action[e_col, slot],
            "frame": self.frame[e_col, slot],
            "clip_id": self.clip_id[e_col, slot],
        }
        if K > 1:
            out = {k: v.reshape(K, B, L, *v.shape[2:]) for k, v in out.items()}
        return out

    def sample_starts(self, batch_size: int) -> dict[str, torch.Tensor]:
        """Sample B single start states uniformly from valid filled replay slots."""
        B, E, T, n = int(batch_size), self.num_envs, self.buffer_size, self.num_transitions
        if n < 1:
            raise RuntimeError("sample_starts called on empty ReplayBuffer")
        dev = self.device
        base = self._step if n == T else 0
        env_idx = torch.randint(E, (B,), device=dev)
        age = torch.randint(n, (B,), device=dev)
        slot = (base + age) % T
        return {
            "state": self.state[env_idx, slot],
            "prev_action": self.prev_action[env_idx, slot],
            "frame": self.frame[env_idx, slot],
            "clip_id": self.clip_id[env_idx, slot],
        }
