"""Epistemic verdict head: clash score, decision table, fusion, brake and commit ."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .gate import SMALL_INIT_STD

VERDICT_FAST, VERDICT_CONSENSUS, VERDICT_UNRESOLVED, VERDICT_BRAKE = 0, 1, 2, 3
VERDICT_NAMES = ("fast", "consensus", "unresolved", "brake")


class LowRankInject(nn.Module):
    """Low-rank map `d -> d` broadcast to the residual streams with per-stream scalars.

    `inject(v) = (s[:, None] * v[None]).flatten()` with `s` initialised to 1; output is float32 `(n, hc * d)`.
    The map writes into the residual stream, so it starts silent (`up = 0`, LoRA-style) and reads the
    RMS-normalised input: a freshly trained falsifier must not inject noise the moment the commit gain is non-zero
    (measured on the real model: +5.4 nats with a random `up` and raw `q_acc`).
    """

    def __init__(self, hidden_size: int, hc_count: int, rank: int) -> None:
        super().__init__()
        self.down = nn.Parameter(torch.empty(rank, hidden_size))
        self.up = nn.Parameter(torch.empty(hidden_size, rank))
        self.stream_scale = nn.Parameter(torch.ones(hc_count))
        nn.init.normal_(self.down, std=1.0 / math.sqrt(hidden_size))
        nn.init.zeros_(self.up)

    def forward(self, v: Tensor) -> Tensor:
        v = v.to(device=self.down.device, dtype=torch.float32)
        v = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + 1e-6)
        y = F.linear(F.linear(v, self.down), self.up)
        return (self.stream_scale.unsqueeze(-1) * y.unsqueeze(-2)).flatten(-2)


class VerdictHead(nn.Module):
    """`D_t = 0.5 * (1 - cos(P p_acc, Q q_acc))` plus the refine / feedback maps driven by the falsifier stream."""

    def __init__(self, hidden_size: int, hc_count: int, clash_dim: int, refine_rank: int) -> None:
        super().__init__()
        self.P = nn.Parameter(torch.empty(clash_dim, hidden_size))
        self.Q = nn.Parameter(torch.empty(clash_dim, hidden_size))
        self.refine = LowRankInject(hidden_size, hc_count, refine_rank)
        self.feedback = LowRankInject(hidden_size, hc_count, refine_rank)
        nn.init.normal_(self.P, std=1.0 / math.sqrt(hidden_size))
        nn.init.normal_(self.Q, std=1.0 / math.sqrt(hidden_size))

    def clash(self, p_acc: Tensor, q_acc: Tensor) -> Tensor:
        """Normalised directional conflict in [0, 1] between the hypothesis and falsifier streams, float32 `(n,)`."""
        a = F.linear(p_acc.to(device=self.P.device, dtype=torch.float32), self.P)
        b = F.linear(q_acc.to(device=self.Q.device, dtype=torch.float32), self.Q)
        return 0.5 * (1.0 - F.cosine_similarity(a, b, dim=-1, eps=1e-8))

    def fuse(self, proposal: Tensor, d_clash: Tensor, q_acc: Tensor | None, eta: float) -> Tensor:
        """`fused = proposal - eta * (1 - D) * inject(W_refine q_acc)`, float32 `(n, hc * d)`."""
        fused = proposal.to(device=self.P.device, dtype=torch.float32)
        if q_acc is None:
            return fused
        return fused - (eta * (1.0 - d_clash)).unsqueeze(-1) * self.refine(q_acc)

    @staticmethod
    def halting_probability(
        d_clash: Tensor, u_end: Tensor, tau_safe: float, tau_loop: float, temperature: float
    ) -> Tensor:
        """Soft consensus `h = sigmoid((tau_safe - D) / temp) * sigmoid((tau_loop - u_end) / temp)`."""
        return torch.sigmoid((tau_safe - d_clash) / temperature) * torch.sigmoid((tau_loop - u_end) / temperature)

    @staticmethod
    def decide(
        d_clash: Tensor,
        u_end: Tensor,
        cycle: int,
        *,
        t_min: int,
        t_max: int,
        tau_safe: float,
        tau_loop: float,
        tau_danger: float,
    ) -> tuple[Tensor, Tensor]:
        """Hard decision table after cycle `cycle` (1-based): `(halt (n,) bool, verdict code (n,) long)`.

        | D < tau_safe and u < tau_loop (and cycle >= t_min) | consensus halt, fuse   |
        | otherwise, cycle < t_max                           | next cycle             |
        | cycle = t_max and D >= tau_danger                  | brake                  |
        | cycle = t_max otherwise                            | fuse, unresolved       |

        The code is only meaningful for rows that halt.
        """
        consensus = (d_clash < tau_safe) & (u_end < tau_loop)
        if cycle < t_min:
            consensus = torch.zeros_like(consensus)
        code = torch.full_like(consensus, VERDICT_CONSENSUS, dtype=torch.long)
        if cycle < t_max:
            return consensus, code
        code = torch.where(d_clash >= tau_danger, VERDICT_BRAKE, VERDICT_UNRESOLVED)
        code = torch.where(consensus, VERDICT_CONSENSUS, code)
        return torch.ones_like(consensus), code

    # --- critic role : the answer path halts on the exit probe alone, `D_clash` only drives the brake
    @staticmethod
    def exit_probability(u_end: Tensor, tau_loop: float, temperature: float) -> Tensor:
        """Soft halting of the critic role: `lam = sigmoid((tau_loop - u_end) / temp)`."""
        return torch.sigmoid((tau_loop - u_end) / temperature)

    @staticmethod
    def decide_exit(u_end: Tensor, cycle: int, *, t_min: int, t_max: int, tau_loop: float) -> tuple[Tensor, Tensor]:
        """Hard halting of the critic role after cycle `cycle` (1-based): `(halt (n,) bool, verdict code (n,) long)`.

        | u < tau_loop (and t_min <= cycle < t_max) | halt, consensus (halted before T_max) |
        | cycle = t_max                             | halt, unresolved (ran T_max)          |

        The relay turns the code into `brake` for the rows whose brake gate is open.
        """
        if cycle >= t_max:
            halt = torch.ones_like(u_end, dtype=torch.bool)
            return halt, torch.full_like(halt, VERDICT_UNRESOLVED, dtype=torch.long)
        halt = u_end < tau_loop
        if cycle < t_min:
            halt = torch.zeros_like(halt)
        return halt, torch.full_like(halt, VERDICT_CONSENSUS, dtype=torch.long)


class EpistemicBrake(nn.Module):
    """Steering vector `v_brake in R^{hc * d}` (zero-init) injected at the zone end."""

    def __init__(self, state_size: int) -> None:
        super().__init__()
        self.v_brake = nn.Parameter(torch.zeros(state_size))

    @staticmethod
    def strength(d_clash: Tensor, tau_danger: float, alpha_b: float) -> Tensor:
        """Sigmoid gate of legacy: `sigmoid(alpha_b * (D - tau_danger))`, never exactly closed."""
        return torch.sigmoid(alpha_b * (d_clash - tau_danger))

    @staticmethod
    def hinge(d_clash: Tensor, tau_danger: float, width: float) -> Tensor:
        """Hinge gate : `clamp((D - tau_danger) / width, 0, 1)`.

        Exactly 0 for `D <= tau_danger` (a closed brake adds nothing at all), 1 from `tau_danger + width` on, and
        differentiable in `D` inside the ramp.
        """
        return torch.clamp((d_clash - tau_danger) / width, 0.0, 1.0)

    @classmethod
    def gate(cls, d_clash: Tensor, tau_danger: float, *, kind: str, alpha_b: float, width: float) -> Tensor:
        """Gate value in [0, 1] per row for `brake_gate = kind`."""
        if kind == "hinge":
            return cls.hinge(d_clash, tau_danger, width)
        if kind == "sigmoid":
            return cls.strength(d_clash, tau_danger, alpha_b)
        raise ValueError(f"unknown brake_gate {kind!r}")

    def forward(self, weight: Tensor, kappa: float) -> Tensor:
        """`kappa * weight[:, None] * v_brake`, float32 `(n, hc * d)`."""
        return kappa * weight.to(self.v_brake).unsqueeze(-1) * self.v_brake


def commit_gain(
    u0: Tensor,
    rho: Tensor,
    weighting: str = "straight_through",
    *,
    u_final: Tensor | None = None,
) -> Tensor:
    """Per-row commit gain (A13), float32 `(n,)`.

    straight_through:     `rho * (1 + u - u.detach())`: exact `rho` value while keeping entry-gate gradient.
    soft:                 `rho * u` (the relay is committed in proportion to the entry-gate uncertainty).
    hard:                 `rho`, with no gradient to the gate.
    adaptive_uncertainty: `rho * clamp(2 * min(u0, u_final), 0, 1)`: suppresses 1-hop Relay Overshoot when the
                          post-cycle exit probe `u_final` settles low while committing full `rho` on genuinely
                          uncertain multi-hop tokens.
    """
    u = u0.to(rho)
    if weighting == "straight_through":
        return rho * (1.0 + (u - u.detach()))  # (u - u.detach()) is exactly 0, so the value is exactly rho
    if weighting == "soft":
        return rho * u
    if weighting == "hard":
        return rho * torch.ones_like(u)
    if weighting == "adaptive_uncertainty":
        uf = u if u_final is None else u_final.to(rho)
        return rho * torch.clamp(2.0 * torch.minimum(u, uf), 0.0, 1.0)
    raise ValueError(f"unknown commit_weighting {weighting!r}")


def commit(
    h_end0: Tensor,
    fused: Tensor,
    u0: Tensor,
    rho: Tensor,
    brake_term: Tensor,
    weighting: str = "straight_through",
    *,
    u_final: Tensor | None = None,
) -> Tensor:
    """`H_out = H_end0 + gain * (fused - H_end0) + brake_term` with `gain = commit_gain(u0, rho, weighting)`.

    The same rule applies to every relayed row (gated, forced, audited, `strict_causal`). The whole expression is
    evaluated in float32 and rounded once to the stream dtype; with `rho = 0` and a zero brake vector the result is
    `H_end0` bit for bit (a bf16 -> float32 -> bf16 round trip is exact).
    """
    base = h_end0.to(fused)
    gain = commit_gain(u0, rho, weighting, u_final=u_final).to(fused).unsqueeze(-1)
    delta = gain * (fused - base) + brake_term.to(fused)
    return (base + delta).to(h_end0)
