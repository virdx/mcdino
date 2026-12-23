# The Muon update is adapted from Muon (MIT, Copyright 2024 Keller Jordan); see NOTICE.
"""The optimizer recipe of the paper: Muon on the LoRA matrices, AdamW on all
other trainable parameters, both with learning rate 5e-4.

Muon (Jordan et al., 2024) replaces the momentum buffer of a 2-D weight with
an approximately semi-orthogonal matrix (a fixed-step Newton-Schulz iteration)
before the update, so the step is spread evenly over all singular directions.
The update is scaled by ``0.2 * sqrt(max(rows, cols))``, which gives it the
per-element RMS of an AdamW step (Liu et al., 2025, "Muon is Scalable for LLM
Training"). This is why Muon and AdamW can share one learning rate here.

:class:`MuonAdamW` is one ``torch.optim.Optimizer`` with two parameter groups,
so a trainer and a learning-rate scheduler see a single object.

Usage::

    optimizer = build_optimizer(model, OptimizerConfig())

To use another optimizer, ignore this module: ``split_lora_parameters`` gives
the two parameter lists, and any ``torch.optim.Optimizer`` can take them.
"""

import math
from typing import Any

import torch
import torch.nn as nn
from pydantic import Field

from mcdino.config import ConfigBase

# Newton-Schulz iterations, and the per-element RMS of the Muon update
# relative to its learning rate (0.2 matches AdamW).
NS_STEPS = 5
RMS_TARGET = 0.2


class OptimizerConfig(ConfigBase):
    """Muon on the LoRA matrices, AdamW on the rest.

    The paper states the two learning rates (both 5e-4) and nothing else. The
    other defaults are those of the runs behind the paper.
    """

    muon_lr: float = Field(default=5e-4, gt=0.0)
    adamw_lr: float = Field(default=5e-4, gt=0.0)
    # Decoupled weight decay for both groups. Parameters with fewer than two
    # dimensions (biases, norm weights) are not decayed.
    weight_decay: float = Field(default=0.005, ge=0.0)
    muon_momentum: float = Field(default=0.95, ge=0.0, lt=1.0)
    adamw_betas: tuple[float, float] = (0.9, 0.999)


def split_lora_parameters(
    model: nn.Module,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Split the trainable parameters into ``(lora_matrices, rest)``.

    A parameter is a LoRA matrix if PEFT named it (``lora_`` in its name) and
    it is 2-D. Every trainable parameter is in exactly one of the two lists;
    frozen parameters are in neither.
    """
    lora: list[nn.Parameter] = []
    rest: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "lora_" in name and param.ndim == 2:
            lora.append(param)
        else:
            rest.append(param)
    return lora, rest


def build_optimizer(model: nn.Module, cfg: OptimizerConfig) -> "MuonAdamW":
    """Build the paper's optimizer for ``model``."""
    lora, rest = split_lora_parameters(model)
    return MuonAdamW(lora, rest, cfg)


@torch.no_grad()
def newton_schulz_orthogonalize(G: torch.Tensor, steps: int = NS_STEPS) -> torch.Tensor:
    """Approximate the orthogonal polar factor of a 2-D ``G``.

    Quintic Newton-Schulz iteration with the coefficients of Jordan et al.:
    the singular values converge into roughly [0.7, 1.3], not exactly 1, which
    is cheaper and works as well in practice.
    """
    if G.ndim != 2:
        raise ValueError(f"expected a 2-D tensor, got shape {tuple(G.shape)}")
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    X = X / (X.norm() + 1e-7)
    transposed = G.size(0) > G.size(1)
    if transposed:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class MuonAdamW(torch.optim.Optimizer):
    """Muon on one list of 2-D parameters, AdamW on another.

    Param groups, in this order when not empty: ``"muon"``, ``"adamw"`` (the
    ``>= 2``-D AdamW parameters, with weight decay) and ``"adamw_no_decay"``
    (biases and norm weights). A scheduler that scales ``group["lr"]`` scales
    all of them.

    Args:
        muon_params: 2-D parameters for Muon (the LoRA matrices).
        adamw_params: all other trainable parameters.
        cfg: learning rates, weight decay and momentum terms.
    """

    def __init__(
        self,
        muon_params: list[nn.Parameter],
        adamw_params: list[nn.Parameter],
        cfg: OptimizerConfig | None = None,
    ) -> None:
        cfg = cfg or OptimizerConfig()
        weight_decay = cfg.weight_decay
        not_2d = [tuple(p.shape) for p in muon_params if p.ndim != 2]
        if not_2d:
            raise ValueError(f"Muon takes 2-D parameters only; got shapes {not_2d}")
        decay = [p for p in adamw_params if p.ndim >= 2]
        no_decay = [p for p in adamw_params if p.ndim < 2]
        adamw = {"lr": cfg.adamw_lr, "betas": cfg.adamw_betas, "eps": 1e-8}
        groups: list[dict[str, Any]] = []
        if muon_params:
            groups.append(
                {
                    "name": "muon",
                    "params": muon_params,
                    "lr": cfg.muon_lr,
                    "weight_decay": weight_decay,
                    "momentum": cfg.muon_momentum,
                }
            )
        if decay:
            groups.append(
                {"name": "adamw", "params": decay, "weight_decay": weight_decay} | adamw
            )
        if no_decay:
            groups.append(
                {"name": "adamw_no_decay", "params": no_decay, "weight_decay": 0.0}
                | adamw
            )
        if not groups:
            raise ValueError("MuonAdamW got no parameters.")
        super().__init__(groups, defaults={})

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            if group["name"] == "muon":
                self._muon_step(group)
            else:
                self._adamw_step(group)
        return loss

    def _muon_step(self, group: dict[str, Any]) -> None:
        lr, momentum = group["lr"], group["momentum"]
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(p.grad)
            buf = state["momentum_buffer"]
            buf.mul_(momentum).add_(p.grad)
            update = p.grad.add(buf, alpha=momentum)  # Nesterov
            update = newton_schulz_orthogonalize(update, steps=NS_STEPS)
            scale = RMS_TARGET * math.sqrt(max(p.shape))
            if group["weight_decay"]:
                p.mul_(1 - lr * group["weight_decay"])
            p.add_(update, alpha=-lr * scale)

    def _adamw_step(self, group: dict[str, Any]) -> None:
        lr, (beta1, beta2), eps = group["lr"], group["betas"], group["eps"]
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if "step" not in state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            state["step"] += 1
            m, v = state["exp_avg"], state["exp_avg_sq"]
            m.mul_(beta1).add_(p.grad, alpha=1 - beta1)
            v.mul_(beta2).addcmul_(p.grad, p.grad, value=1 - beta2)
            bias1 = 1 - beta1 ** state["step"]
            bias2 = 1 - beta2 ** state["step"]
            if group["weight_decay"]:
                p.mul_(1 - lr * group["weight_decay"])
            p.addcdiv_(m / bias1, (v / bias2).sqrt().add_(eps), value=-lr)
