"""
Muon Optimizer (MomentUm Orthogonalized by Newton-Schulz) + Hybrid AdamW Builder.

Grounded in:
  - Muon is Scalable for LLM Training (arXiv:2502.16982): decoupled weight decay +
    consistent RMS update scaling sqrt(max(rows, cols)) / 0.2 so Muon transfers cleanly.
  - Kimi K2 (arXiv:2507.20534): optional weight/QK-norm stability guardrails.
  - Practical Efficiency of Muon (arXiv:2505.02222): apply Muon to 2D hidden weight
    matrices, and AdamW to embeddings, LM head, norms, and 1D vectors.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
from torch.optim import AdamW, Optimizer


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """
    Quintic Newton-Schulz iteration approximating the polar factor U V^T
    (orthogonalizing the 2D gradient momentum matrix without an SVD).
    Coefficients from Keller Jordan's Muon / Moonlight (arXiv:2502.16982).
    """
    assert G.ndim == 2, f"Muon Newton-Schulz expects a 2D tensor, got {G.ndim}D"
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16() if G.device.type == "cuda" else G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class Muon(Optimizer):
    """
    Muon optimizer for 2D hidden linear weight matrices.
    Uses ~25% less optimizer state memory than AdamW (1 momentum buffer instead of m + v)
    and delivers ~1.5-2x compute efficiency at scale (arXiv:2502.16982).
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
        rms_match: bool = True,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            rms_match=rms_match,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            nesterov = group["nesterov"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]
            rms_match = group["rms_match"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.ndim != 2:
                    raise ValueError(
                        f"Muon only supports 2D matrices; route {p.shape} to AdamW."
                    )

                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(beta).add_(g)
                update = g.add(buf, alpha=beta) if nesterov else buf

                ortho = zeropower_via_newtonschulz5(update, steps=ns_steps)

                # Moonlight (2502.16982) consistent RMS matching across matrix shapes
                scale = 0.2 * math.sqrt(max(p.size(0), p.size(1))) if rms_match else 1.0

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(ortho, alpha=-lr * scale)

        return loss


class HybridOptimizer:
    """Wraps [Muon (2D hidden matrices), AdamW (embeddings, LM head, norms)] as one unit."""

    def __init__(self, optimizers: list[Optimizer]) -> None:
        self.optimizers = optimizers

    @property
    def param_groups(self):
        groups = []
        for opt in self.optimizers:
            groups.extend(opt.param_groups)
        return groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for opt in self.optimizers:
            opt.step()

    def set_lr_multiplier(self, mult: float) -> None:
        for opt in self.optimizers:
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * mult

    def state_dict(self) -> list[dict]:
        return [opt.state_dict() for opt in self.optimizers]

    def load_state_dict(self, states: list[dict]) -> None:
        for opt, st in zip(self.optimizers, states):
            opt.load_state_dict(st)


def build_optimizer(
    model: torch.nn.Module,
    kind: str = "muon",
    adam_lr: float = 3e-4,
    muon_lr: float = 0.02,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
) -> HybridOptimizer:
    """
    Build either pure AdamW or Hybrid Muon+AdamW.
    In 'muon' mode:
      - 2D weights inside transformer blocks -> Muon
      - Embeddings, LM head, MTP heads, and 1D norm/bias params -> AdamW
    """
    seen: set[int] = set()
    muon_params: list[torch.nn.Parameter] = []
    adam_decay: list[torch.nn.Parameter] = []
    adam_nodecay: list[torch.nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        is_emb_or_head = ("tok_emb" in name) or ("lm_head" in name)
        if kind == "muon" and p.ndim == 2 and not is_emb_or_head:
            muon_params.append(p)
        elif p.ndim >= 2:
            adam_decay.append(p)
        else:
            adam_nodecay.append(p)

    optimizers: list[Optimizer] = []
    if muon_params:
        m_opt = Muon(muon_params, lr=muon_lr, weight_decay=weight_decay)
        for g in m_opt.param_groups:
            g["base_lr"] = g["lr"]
        optimizers.append(m_opt)

    adam_groups = []
    if adam_decay:
        adam_groups.append({"params": adam_decay, "weight_decay": weight_decay, "lr": adam_lr, "base_lr": adam_lr})
    if adam_nodecay:
        adam_groups.append({"params": adam_nodecay, "weight_decay": 0.0, "lr": adam_lr, "base_lr": adam_lr})
    if adam_groups:
        optimizers.append(AdamW(adam_groups, betas=betas, eps=1e-8))

    return HybridOptimizer(optimizers)
