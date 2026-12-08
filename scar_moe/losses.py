"""Pure loss functions for the SCAR-MoE training stages ; no state, no side effects."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch.nn.functional as F
from torch import Tensor

if TYPE_CHECKING:
    from .model import ScarMoE


def ortho_loss(scar: ScarMoE) -> Tensor:
    """Orthogonality regulariser `L_ortho` over the falsifier and all mounted organs (organ training)."""
    return scar.ortho_loss()


def counterfactual_margin_loss(d_pos: Tensor, d_neg: Tensor, margin: float = 0.2) -> Tensor:
    """`L_CF = mean(max(0, margin - D_clash(x, y-) + D_clash(x, y+)))`.

    `d_pos` / `d_neg` are clash scores of the causal and the spurious continuation (broadcastable shapes), e.g.
    `scar.last_outputs.final_d_clash()` pooled over the answer span of each example.
    """
    loss = F.relu(margin - d_neg + d_pos)
    return loss.mean() if loss.numel() else loss.sum()


def ponder_budget_loss(u: Tensor, budget: float, mask: Tensor | None = None) -> Tensor:
    """`max(0, mean(u) - budget)`: the gate may only loop on a `budget` fraction of the (unmasked) tokens."""
    if mask is None:
        mean = u.mean() if u.numel() else u.sum()
    else:
        weights = mask.to(u.dtype)
        mean = (u * weights).sum() / weights.sum().clamp_min(1.0)
    return F.relu(mean - budget)


def distill_kl(
    student_logits: Tensor, teacher_logits: Tensor, mask: Tensor | None = None, temperature: float = 1.0
) -> Tensor:
    """`KL(teacher || student)` over the vocabulary, averaged over the masked positions, scaled by `temperature^2`.

    Logits are `(..., V)`; `mask` is a bool / 0-1 tensor over the leading dimensions (`None` = every position). The
    teacher is treated as a constant.
    """
    student = F.log_softmax(student_logits.float() / temperature, dim=-1)
    teacher = F.log_softmax(teacher_logits.detach().float() / temperature, dim=-1)
    kl = (teacher.exp() * (teacher - student)).sum(dim=-1)
    if mask is None:
        mean = kl.mean() if kl.numel() else kl.sum()
    else:
        weights = mask.to(kl.dtype)
        mean = (kl * weights).sum() / weights.sum().clamp_min(1.0)
    return mean * temperature**2


__all__ = ["counterfactual_margin_loss", "distill_kl", "ortho_loss", "ponder_budget_loss"]
