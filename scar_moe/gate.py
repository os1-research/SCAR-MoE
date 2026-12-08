"""Entropy gate, exit probe, mode classifier, relay-row selection and decision rows ."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

SMALL_INIT_STD = 0.01  # "small non-zero" init of everything that sits behind a zero-init write gate (A9)
_MASK32 = 0xFFFFFFFF


class StreamSummary(nn.Module):
    """`sfeat(H) = RMSNorm_g(mean_s unflat(H))`: a d-dim float32 summary of the `hc_count` residual streams."""

    def __init__(self, hidden_size: int, hc_count: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_size, self.hc_count, self.eps = hidden_size, hc_count, eps
        self.gain = nn.Parameter(torch.ones(hidden_size))

    def forward(self, state: Tensor) -> Tensor:
        x = state.to(device=self.gain.device, dtype=torch.float32)
        x = x.unflatten(-1, (self.hc_count, self.hidden_size)).mean(dim=-2)
        x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * self.gain


class UncertaintyProbe(nn.Module):
    """`u = sigmoid(w . SiLU(W sfeat(H)) + b)`; `b = logit(init_prob)` and a tiny `w` give `u ~ init_prob` at init."""

    def __init__(self, hidden_size: int, hc_count: int, rank: int, init_prob: float) -> None:
        super().__init__()
        self.summary = StreamSummary(hidden_size, hc_count)
        self.proj = nn.Parameter(torch.empty(rank, hidden_size))
        self.weight = nn.Parameter(torch.empty(rank))
        self.bias = nn.Parameter(torch.tensor(math.log(init_prob / (1.0 - init_prob))))
        nn.init.normal_(self.proj, std=1.0 / math.sqrt(hidden_size))
        nn.init.normal_(self.weight, std=SMALL_INIT_STD)

    def forward(self, state: Tensor) -> Tensor:
        hidden = F.silu(F.linear(self.summary(state), self.proj))
        return torch.sigmoid(hidden @ self.weight + self.bias)


class ModeClassifier(nn.Module):
    """`pi = softmax(W_c SiLU(W_m sfeat(H)))`; returns the logits."""

    def __init__(self, hidden_size: int, hc_count: int, bottleneck: int, num_domains: int) -> None:
        super().__init__()
        self.summary = StreamSummary(hidden_size, hc_count)
        self.proj = nn.Parameter(torch.empty(bottleneck, hidden_size))
        self.head = nn.Parameter(torch.empty(num_domains, bottleneck))
        nn.init.normal_(self.proj, std=1.0 / math.sqrt(hidden_size))
        nn.init.normal_(self.head, std=1.0 / math.sqrt(bottleneck))

    def forward(self, state: Tensor) -> Tensor:
        return F.linear(F.silu(F.linear(self.summary(state), self.proj)), self.head)


def position_hash(positions: Tensor, seed: int) -> Tensor:
    """Deterministic 32-bit mix of `(absolute position, seed)` (murmur3 finaliser), as an int64 tensor in [0, 2^32)."""
    x = (positions.to(torch.int64) + (int(seed) * 0x9E3779B1 & _MASK32)) & _MASK32
    x = ((x ^ (x >> 16)) * 0x85EBCA6B) & _MASK32
    x = ((x ^ (x >> 13)) * 0xC2B2AE35) & _MASK32
    return x ^ (x >> 16)


def audit_mask(positions: Tensor, seed: int, fraction: float) -> Tensor:
    """Pseudo-random Bernoulli(`fraction`) choice per token that depends only on its absolute position and the seed."""
    if fraction <= 0.0:
        return torch.zeros_like(positions, dtype=torch.bool)
    return position_hash(positions, seed) < int(round(min(fraction, 1.0) * 2**32))


def valid_rows(kwargs: Mapping[str, Any], batch_size: int, seq_len: int) -> Tensor | None:
    """Non-padding mask `(B*T,)` from the masks that reach a decoder layer, or `None` when nothing is padded.

    `conv_mask` is the 2-D padding mask of the current tokens. Without it, the padding is recovered from the
    right-aligned cumulative valid-token counts the backbone passes as `attention_mask` (their last `T + 1` entries
    describe the current tokens).
    """
    conv_mask = kwargs.get("conv_mask")
    if isinstance(conv_mask, Tensor) and tuple(conv_mask.shape) == (batch_size, seq_len):
        return conv_mask.reshape(-1).bool()
    counts = kwargs.get("attention_mask")
    if (
        isinstance(counts, Tensor)
        and counts.ndim == 2
        and counts.shape[0] == batch_size
        and counts.shape[1] > seq_len
        and not counts.is_floating_point()
        and counts.dtype != torch.bool
    ):
        tail = counts[:, -(seq_len + 1) :]
        return ((tail[:, 1:] - tail[:, :-1]) > 0).reshape(-1)
    return None


def decision_window_rows(batch_size: int, seq_len: int, window: int, valid: Tensor | None = None) -> Tensor:
    """`(B*T,)` bool mask of the last `window` non-padding positions of every sequence .

    `valid` is the flat non-padding mask (`None`: nothing is padded); left and right padding are both handled.
    """
    if valid is None:
        mask = torch.zeros(batch_size, seq_len, dtype=torch.bool)
        mask[:, max(seq_len - window, 0) :] = window > 0
        return mask.reshape(-1)
    keep = valid.reshape(batch_size, seq_len).bool()
    after = keep.flip(1).cumsum(1).flip(1)  # valid tokens at or after each position
    return (keep & (after <= window)).reshape(-1)


@dataclass
class GateDecision:
    """Which flat rows enter the relay, and why."""

    rows: Tensor  # (G,) sorted flat indices into B*T
    gated: Tensor  # (N,) bool: selected by the gate, exploration, the control mode, a force mask or as decision row
    audited: Tensor  # (N,) bool: fast-path rows relayed only because of audit sampling
    deciding: Tensor | None = None  # (N,) bool: decision rows (always relayed; where the brake may act)


def select_relay_rows(
    u: Tensor,
    tau_loop: float,
    *,
    valid: Tensor | None = None,
    force: bool | Tensor | None = None,
    training: bool = False,
    explore_prob: float = 0.0,
    max_rows: int | None = None,
    audit: Tensor | None = None,
    generator: torch.Generator | None = None,
    decision: Tensor | None = None,
) -> GateDecision:
    """Gated set `G` over flat rows; every decision is per-token independent (A4).

    force:    `True` (all rows), `False` (none) or an explicit `(N,)` bool mask override the gate.
    training: `G = {u >= tau_loop} | Bernoulli(explore_prob)`; `max_rows` is a memory safety valve that keeps a
              uniform random subsample.
    audit:    inference only, `(N,)` bool fast-path rows forced through the relay in addition to the gated ones.
    decision: `(N,)` bool decision rows: always relayed, whatever the gate, `force` or `max_rows` say (the valve
              then subsamples the other rows only).
    Padding rows (`valid == False`) are never selected.
    """
    n, device = u.shape[0], u.device
    valid = torch.ones(n, dtype=torch.bool, device=device) if valid is None else valid.to(device)
    audited = torch.zeros(n, dtype=torch.bool, device=device)
    deciding = torch.zeros(n, dtype=torch.bool, device=device)
    if decision is not None:
        deciding = decision.to(device=device, dtype=torch.bool) & valid
    if force is not None:
        if isinstance(force, bool):
            gated = valid.clone() if force else torch.zeros_like(valid)
        else:
            gated = force.to(device=device, dtype=torch.bool) & valid
    else:
        gated = (u >= tau_loop) & valid
        if training:
            if explore_prob > 0.0:
                gated = gated | ((torch.rand(n, generator=generator) < explore_prob).to(device) & valid)
        elif audit is not None:
            audited = audit.to(device) & valid & ~gated & ~deciding
    if training and max_rows is not None:
        chosen = (gated & ~deciding).nonzero(as_tuple=False).squeeze(-1)
        budget = max(max_rows - int(deciding.sum()), 0)
        if chosen.numel() > budget:
            keep = torch.randperm(chosen.numel(), generator=generator)[:budget].to(device)
            gated = torch.zeros_like(gated).index_fill_(0, chosen[keep], True)
    gated = gated | deciding
    rows = (gated | audited).nonzero(as_tuple=False).squeeze(-1)
    return GateDecision(rows=rows, gated=gated, audited=audited, deciding=deciding)
