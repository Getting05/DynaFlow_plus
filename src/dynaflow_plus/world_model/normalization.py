"""FP32 running EmpiricalNormalization with in-place buffer updates (CUDA-graph safe)."""

from __future__ import annotations

import torch
import torch.nn as nn


class EmpiricalNormalization(nn.Module):
    """Running mean/std normalizer updated via in-place Welford accumulation."""

    _mean: torch.Tensor
    _var: torch.Tensor
    _std: torch.Tensor
    count: torch.Tensor

    def __init__(self, shape: int | tuple[int, ...], eps: float = 1e-2, until: int | None = None) -> None:
        super().__init__()
        if isinstance(shape, int):
            shape = (shape,)
        self.eps = float(eps)
        self.until = until
        self.register_buffer("_mean", torch.zeros(1, *shape, dtype=torch.float32))
        self.register_buffer("_var", torch.ones(1, *shape, dtype=torch.float32))
        self.register_buffer("_std", torch.ones(1, *shape, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(0, dtype=torch.long))

    @property
    def mean(self) -> torch.Tensor:
        return self._mean.squeeze(0)

    @property
    def std(self) -> torch.Tensor:
        return self._std.squeeze(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() - self._mean) / (self._std + self.eps)

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if not self.training or x.numel() == 0:
            return
        if self.until is not None and int(self.count.item()) >= self.until:
            return

        x_f = x.detach().float()
        if not torch.isfinite(x_f).all():
            mask = torch.isfinite(x_f).all(dim=-1)
            x_f = x_f[mask]
            if x_f.numel() == 0:
                return

        batch_count = x_f.shape[0]
        batch_mean = x_f.mean(dim=0, keepdim=True)
        batch_var = x_f.var(dim=0, unbiased=False, keepdim=True) if batch_count > 1 else torch.zeros_like(batch_mean)

        old_count = self.count.item()
        new_count = old_count + batch_count
        if old_count == 0:
            new_mean = batch_mean
            new_var = torch.clamp(batch_var, min=1e-6)
        else:
            delta = batch_mean - self._mean
            new_mean = self._mean + delta * (batch_count / new_count)
            m_a = self._var * old_count
            m_b = batch_var * batch_count
            m2 = m_a + m_b + (delta ** 2) * (old_count * batch_count / new_count)
            new_var = torch.clamp(m2 / new_count, min=1e-6)

        self._mean.copy_(new_mean)
        self._var.copy_(new_var)
        self._std.copy_(torch.sqrt(new_var))
        self.count.fill_(new_count)
