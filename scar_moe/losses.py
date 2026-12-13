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


def depth1_anchor_kl_loss(
    relayed_logits: Tensor,
    base_logits: Tensor,
    *,
    confidence_threshold: float = 0.70,
    mask: Tensor | None = None,
    temperature: float = 1.0,
) -> Tensor:
    """Anti-overshoot KL anchor penalising relay divergence strictly on high-confidence Pass-0 (1-hop) tokens.

    Tokens where detached Pass-0 `max_v softmax(base_logits)` exceeds `confidence_threshold` receive smooth linear
    ramp weights `clamp((p_max - tau) / (1 - tau), 0, 1)`, whereas uncertain multi-hop tokens (`p_max <= tau`)
    receive exact 0.0 weight and remain completely free for multi-cycle Latent Relay refinement.
    """
    if not 0.0 <= float(confidence_threshold) < 1.0:
        raise ValueError(f"confidence_threshold must lie in [0, 1), got {confidence_threshold!r}")
    if float(temperature) <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature!r}")
    if relayed_logits.numel() == 0:
        return relayed_logits.float().sum() * 0.0
    base_det = base_logits.detach().float()
    raw_max_p = F.softmax(base_det, dim=-1).amax(dim=-1)
    anchor_w = (raw_max_p - float(confidence_threshold)).div(1.0 - float(confidence_threshold)).clamp(0.0, 1.0)
    if mask is not None:
        anchor_w = anchor_w * mask.to(anchor_w.dtype)
    denom = anchor_w.sum()
    if float(denom.detach().item()) <= 0.0:
        return relayed_logits.float().sum() * 0.0
    student_log_p = F.log_softmax(relayed_logits.float() / temperature, dim=-1)
    teacher_log_p = F.log_softmax(base_det / temperature, dim=-1)
    kl = (teacher_log_p.exp() * (teacher_log_p - student_log_p)).sum(dim=-1)
    return ((kl * anchor_w).sum() / denom.clamp_min(1e-8)) * (temperature**2)


__all__ = [
    "counterfactual_margin_loss",
    "depth1_anchor_kl_loss",
    "distill_kl",
    "ortho_loss",
    "ponder_budget_loss",
]
