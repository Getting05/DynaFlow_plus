"""Supervised World Model trainer (SuperMimic Bryson's-rule multi-step MSE + Muon/Adam)."""

from __future__ import annotations

import torch
import torch.nn as nn

from dynaflow_plus.config import WorldModelConfig
from dynaflow_plus.world_model.dynamics import Dynamics
from dynaflow_plus.world_model.replay_buffer import ReplayBuffer
from dynaflow_plus.world_model.representation import GenCoordRepresentation


def _build_wm_optimizers(
    dynamics: Dynamics, lr: float, use_muon: bool, device: torch.device
) -> list[torch.optim.Optimizer]:
    hidden: list[torch.Tensor] = []
    if use_muon and device.type == "cuda" and hasattr(torch.optim, "Muon"):
        linears = [m for m in dynamics.mlp if isinstance(m, nn.Linear)]
        if len(linears) > 2:
            hidden = [lin.weight for lin in linears[1:-1]]

    hidden_ids = {id(p) for p in hidden}
    rest = [p for p in dynamics.parameters() if id(p) not in hidden_ids]

    if not hidden:
        return [torch.optim.AdamW(rest, lr=lr, betas=(0.9, 0.999), weight_decay=0.0)]

    adam = torch.optim.Adam(rest, lr=lr, betas=(0.9, 0.999), fused=(device.type == "cuda"))
    muon = torch.optim.Muon(hidden, lr=lr, adjust_lr_fn="match_rms_adamw")
    return [adam, muon]


class WorldModelLearner:
    """Supervised autoregressive multi-step trainer for SuperMimic Dynamics."""

    def __init__(
        self,
        dynamics: Dynamics,
        representation: GenCoordRepresentation,
        cfg: WorldModelConfig,
        device: str | torch.device = "cpu",
        use_bf16: bool = True,
        use_torch_compile: bool = False,
    ) -> None:
        self.dynamics = dynamics
        self.representation = representation
        self.cfg = cfg
        self.device = torch.device(device)
        self.use_bf16 = bool(use_bf16)

        self._all_params = list(dynamics.parameters())
        self.optimizers = _build_wm_optimizers(
            dynamics, lr=cfg.lr, use_muon=cfg.use_muon, device=self.device
        )

        self.loss_group_weights = {
            name: 1.0 / (getattr(cfg, attr) ** 2)
            for name, attr in representation.LOSS_WEIGHT_CONFIG.items()
        }

        if use_torch_compile and self.device.type == "cuda":
            self._compiled_rollout = torch.compile(self._rollout)
            self._compiled_compute_losses = torch.compile(self._compute_losses)
            self._compiled_represent = torch.compile(self.representation.represent)
        else:
            self._compiled_rollout = self._rollout
            self._compiled_compute_losses = self._compute_losses
            self._compiled_represent = self.representation.represent

    @torch.no_grad()
    def update_normalization(self, states: torch.Tensor, actions: torch.Tensor) -> None:
        """Update running state/action normalizers from freshly collected real-sim data."""
        if states.numel() == 0:
            return
        rep_states = self.representation.represent(states.to(self.device, dtype=torch.float32))
        rep_flat = rep_states.reshape(-1, rep_states.shape[-1])
        act_flat = actions.to(self.device, dtype=torch.float32).reshape(-1, actions.shape[-1])

        normalizers = self.dynamics.normalizers()
        for n in normalizers:
            n.train()
        self.dynamics.state_normalizer.update(rep_flat)
        self.dynamics.action_normalizer.update(self.dynamics.proc(act_flat))
        for n in normalizers:
            n.eval()

    def _rollout(
        self,
        init_rep: torch.Tensor,
        actions: torch.Tensor,
        init_aux: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Autoregressive rollout over actions[:, :-1]; stops one step short of window end."""
        rep_state, aux = init_rep, init_aux
        pred_reps: list[torch.Tensor] = []
        pred_auxs: list[torch.Tensor] = []
        for k in range(actions.shape[1] - 1):
            aux, rep_state = self.dynamics(rep_state, actions[:, k], aux, use_bf16=self.use_bf16)
            pred_reps.append(rep_state)
            pred_auxs.append(aux)
        return torch.stack(pred_reps, dim=1), torch.stack(pred_auxs, dim=1)

    def _compute_losses(
        self,
        pred_rep: torch.Tensor,
        pred_aux: torch.Tensor,
        gt_rep: torch.Tensor,
        gt_aux: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        pred_blocks = self.representation.loss_blocks(pred_rep, pred_aux)
        gt_blocks = self.representation.loss_blocks(gt_rep, gt_aux)

        sq_errs = {name: (pred_blocks[name] - gt_blocks[name]) ** 2 for name in pred_blocks}
        group_mse = {name: sq.mean() for name, sq in sq_errs.items()}
        total_w_channels = sum(sq.shape[-1] for sq in sq_errs.values())
        loss_state = sum(
            group_mse[name] * self.loss_group_weights[name] * sq_errs[name].shape[-1]
            for name in sq_errs
        ) / float(total_w_channels)
        return loss_state, group_mse

    def train_batch(self, full_states: torch.Tensor, actions: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run one supervised WM gradient step on a (B, L, ...) trajectory batch."""
        self.dynamics.train()
        for n in self.dynamics.normalizers():
            n.eval()
        for p in self._all_params:
            p.requires_grad_(True)

        full_states = full_states.to(self.device, dtype=torch.float32)
        actions = actions.to(self.device, dtype=torch.float32)

        all_rep = self._compiled_represent(full_states)
        all_aux = self.representation.extract_aux_state(full_states)

        pred_rep, pred_aux = self._compiled_rollout(all_rep[:, 0], actions, all_aux[:, 0])
        loss_state, group_mse = self._compiled_compute_losses(
            pred_rep, pred_aux, all_rep[:, 1:], all_aux[:, 1:]
        )

        for opt in self.optimizers:
            opt.zero_grad(set_to_none=True)
        loss_state.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self._all_params, max_norm=self.cfg.grad_clip_norm)
        for opt in self.optimizers:
            opt.step()

        metrics = {"loss_state": loss_state.detach(), "grad_norm": grad_norm.detach()}
        for name, mse in group_mse.items():
            metrics[f"rmse_{name}"] = torch.sqrt(torch.clamp(mse.detach(), min=0.0))
        return metrics

    def update(
        self,
        replay_buffer: ReplayBuffer,
        num_batches: int | None = None,
        return_host_metrics: bool = True,
    ) -> dict[str, float] | dict[str, torch.Tensor]:
        """Sample `num_batches` trajectories in one shot and update Dynamics."""
        n_batches = self.cfg.num_batches if num_batches is None else int(num_batches)
        td = replay_buffer.sample_sequences(self.cfg.horizon, self.cfg.batch_size, num_batches=n_batches)
        states_all = td["state"] if n_batches > 1 else td["state"].unsqueeze(0)
        actions_all = td["action"] if n_batches > 1 else td["action"].unsqueeze(0)

        acc: dict[str, torch.Tensor] = {}
        for b in range(n_batches):
            stats = self.train_batch(states_all[b], actions_all[b])
            for k, v in stats.items():
                acc[k] = acc[k] + v if k in acc else v

        out_t = {f"wm/{k}": v / n_batches for k, v in acc.items()}
        if not return_host_metrics:
            return out_t
        return {k: float(v.item()) for k, v in out_t.items()}
