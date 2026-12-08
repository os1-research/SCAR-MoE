"""Per-forward telemetry: detached CPU tensors plus scalar summaries ."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .gate import GateDecision
from .relay import RelayResult
from .verdict import VERDICT_BRAKE, VERDICT_CONSENSUS, VERDICT_UNRESOLVED


@dataclass(frozen=True)
class ActiveParamCost:
    """Parameter counts used for the estimated active-parameter multiple."""

    base_per_token: float  # parameters touched by one token in one base pass
    expert: float  # parameters of one routed expert
    sublayer: float  # non-routed parameters of one re-entered MoE sub-layer (shared expert, router, mixer gates)

    def overhead(self, expert_evals: int, row_layers: int, tokens: int) -> float:
        """Parameters touched on top of the base pass, as a fraction of what `tokens` tokens touch in it."""
        spent = expert_evals * self.expert + row_layers * self.sublayer
        return spent / (max(tokens, 1) * max(self.base_per_token, 1.0))


@dataclass
class ScarTelemetry:
    """What the adapter did in the last forward. Per-token tensors are `(B, T)`; per-cycle ones `(T_max, B, T)`."""

    mode: str
    soft: bool
    batch_size: int
    seq_len: int
    u0: Tensor  # entry-gate uncertainty
    valid: Tensor  # non-padding tokens
    gated: Tensor  # relayed because of the gate, exploration, the control mode or a force mask
    audited: Tensor  # fast-path tokens relayed by audit sampling
    cycles: Tensor  # relay cycles executed
    verdict: Tensor  # 0 fast, 1 consensus, 2 unresolved, 3 brake
    domain: Tensor  # arg-max domain of the mode posterior (or the explicit domain)
    d_clash: Tensor  # NaN where the cycle did not run, and where the critic was not run on the token
    u_end: Tensor  # NaN where the cycle did not run
    fresh_experts: Tensor  # experts recruited in the cycle that were not used before at the same layer
    extra_expert_evals: int = 0  # relay experts (routed, falsifier, relay organ, organs) + organ experts of pass 0
    active_param_multiple: float = 1.0
    slots_per_cycle: int = 0  # hypothesis expert slots per relayed token and cycle (all zone layers)
    decision: Tensor | None = None  # decision rows (always relayed; where a decision-scoped brake may act)
    brake_gate: Tensor | None = None  # gate value in [0, 1] (0 where the token was not relayed)
    brake_weight: Tensor | None = None  # what multiplied `kappa * v_brake` in the commit
    brake_score: Tensor | None = None  # (B,) mean D_clash of the decision rows of each sequence; NaN without
    brake_alarm: Tensor | None = None  # (B,) the brake gate is open on the sequence
    decision_u0: Tensor | None = None  # (B,) mean entry-gate u0 of the decision rows of each sequence; NaN without
    wemg_specialist_mass: Tensor | None = None  # (B,) zero-extra-pass W-EMG specialist routing mass (MoE)
    wemg_dark_room_share: Tensor | None = None  # (B,) zero-extra-pass W-EMG dark-room routing share (MoE)

    def __post_init__(self) -> None:
        shape = (self.batch_size, self.seq_len)
        if self.decision is None:
            self.decision = torch.zeros(shape, dtype=torch.bool)
        if self.brake_gate is None:
            self.brake_gate = torch.zeros(shape)
        if self.brake_weight is None:
            self.brake_weight = torch.zeros(shape)
        if self.brake_score is None:
            self.brake_score = torch.full((self.batch_size,), float("nan"))
        if self.brake_alarm is None:
            self.brake_alarm = torch.zeros(self.batch_size, dtype=torch.bool)
        if self.decision_u0 is None:
            self.decision_u0 = torch.full((self.batch_size,), float("nan"))

    @property
    def relayed(self) -> Tensor:
        return self.gated | self.audited

    @property
    def braked(self) -> Tensor:
        """Tokens on which the brake term was applied (a non-zero brake weight)."""
        return self.brake_weight > 0

    @property
    def judged(self) -> Tensor:
        """Tokens with a critic value: relayed, and `D_clash` was computed at their final cycle."""
        return ~torch.isnan(self.final_d_clash)

    @property
    def final_d_clash(self) -> Tensor:
        """`D_clash` of every token at the last cycle it ran, `(B, T)`; NaN where there is none."""
        last = self.cycles.clamp_min(1) - 1
        final = self.d_clash.gather(0, last.unsqueeze(0)).squeeze(0)
        return torch.where(self.relayed, final, torch.full_like(final, float("nan")))

    def add_expert_evals(self, count: int, cost: ActiveParamCost) -> None:
        """Account for expert evaluations made after this record was built (organ layers above the relay zone)."""
        self.extra_expert_evals += count
        self.active_param_multiple += cost.overhead(count, 0, int(self.valid.sum()))

    def summary(self) -> dict[str, float | int | str]:
        """Scalar summary; every value is finite. Means over an empty set are reported as 0.0.

        `mean_d_clash` and `mean_brake_score` average what has a critic value only (`critic_rows` tokens,
        `scored_sequences` sequences): tokens the critic was not run on are NaN in `d_clash` and are left out.
        """
        tokens = int(self.valid.sum())
        denom = max(tokens, 1)
        relayed = self.relayed
        count = int(relayed.sum())
        ran = ~torch.isnan(self.u_end)  # the exit probe reads every cycle that ran, the critic may not
        final_d = self.final_d_clash
        judged = ~torch.isnan(final_d)
        scored = ~torch.isnan(self.brake_score)
        fresh = float(self.fresh_experts[ran].float().mean()) if bool(ran.any()) else 0.0
        return {
            "mode": self.mode,
            "tokens": tokens,
            "gated_fraction": int(self.gated.sum()) / denom,
            "audited_fraction": int(self.audited.sum()) / denom,
            "relay_fraction": count / denom,
            "mean_u0": float(self.u0[self.valid].mean()) if tokens else 0.0,
            "mean_cycles": float(self.cycles[relayed].float().mean()) if count else 0.0,
            "mean_cycles_per_token": float(self.cycles.sum()) / denom,
            "mean_d_clash": float(final_d[judged].mean()) if bool(judged.any()) else 0.0,
            "critic_rows": int(judged.sum()),
            "mean_fresh_experts": fresh,
            "fresh_fraction": fresh / self.slots_per_cycle if self.slots_per_cycle else 0.0,
            "verdict_consensus": int((self.verdict == VERDICT_CONSENSUS).sum()),
            "verdict_unresolved": int((self.verdict == VERDICT_UNRESOLVED).sum()),
            "verdict_brake": int((self.verdict == VERDICT_BRAKE).sum()),
            "decision_rows": int(self.decision.sum()),
            "brake_rows": int(self.braked.sum()),
            "scored_sequences": int(scored.sum()),
            "mean_brake_score": float(self.brake_score[scored].mean()) if bool(scored.any()) else 0.0,
            "brake_alarms": int(self.brake_alarm.sum()),
            "extra_expert_evals": self.extra_expert_evals,
            "active_param_multiple": self.active_param_multiple,
        }


def _scatter(values: Tensor, rows: Tensor, size: int, fill: float | int | bool) -> Tensor:
    out = torch.full((*values.shape[:-1], size), fill, dtype=values.dtype)
    out[..., rows] = values
    return out


@torch.no_grad()
def build_telemetry(
    *,
    mode: str,
    soft: bool,
    batch_size: int,
    seq_len: int,
    t_max: int,
    u0: Tensor,
    valid: Tensor | None,
    domain: Tensor,
    decision: GateDecision,
    result: RelayResult | None,
    cost: ActiveParamCost,
    pass0_evals: int = 0,
    brake_score: Tensor | None = None,
    brake_alarm: Tensor | None = None,
    decision_u0: Tensor | None = None,
    wemg_specialist_mass: Tensor | None = None,
    wemg_dark_room_share: Tensor | None = None,
) -> ScarTelemetry:
    """Assemble the telemetry of one forward from the flat per-row state (cheap: a few small CPU copies).

    `pass0_evals` counts the domain-organ virtual experts evaluated outside the relay (pass 0), which cost extra
    parameters whether or not a token is relayed. `brake_score`, `brake_alarm` and `decision_u0` are the
    per-sequence outputs `(B,)` of the forward.
    """
    n = batch_size * seq_len
    shape = (batch_size, seq_len)
    rows = decision.rows.detach().cpu()
    valid_cpu = torch.ones(n, dtype=torch.bool) if valid is None else valid.detach().cpu()
    cycles = torch.zeros(n, dtype=torch.long)
    verdict = torch.zeros(n, dtype=torch.long)
    d_clash = torch.full((t_max, n), float("nan"))
    u_end = torch.full((t_max, n), float("nan"))
    fresh = torch.zeros((t_max, n), dtype=torch.long)
    brake_gate, brake_weight = torch.zeros(n), torch.zeros(n)
    deciding = torch.zeros(n, dtype=torch.bool) if decision.deciding is None else decision.deciding.detach().cpu()
    extra, row_layers, slots = pass0_evals, 0, 0
    if result is not None and rows.numel():
        slots = result.slots_per_cycle
        active = result.active.detach().cpu()
        nan = torch.full(active.shape, float("nan"))
        cycles[rows] = result.cycles.detach().cpu()
        verdict[rows] = result.verdict.detach().cpu()
        d_clash = _scatter(torch.where(active, result.d_clash.detach().float().cpu(), nan), rows, n, float("nan"))
        u_end = _scatter(torch.where(active, result.u_end.detach().float().cpu(), nan), rows, n, float("nan"))
        if result.fresh is not None:
            fresh = _scatter(result.fresh.detach().cpu(), rows, n, 0)
        brake_weight[rows] = result.brake_weight.detach().float().cpu()
        if result.brake_gate is not None:
            brake_gate[rows] = result.brake_gate.detach().float().cpu()
        extra += result.expert_evals + result.virtual_evals
        row_layers = result.row_layers
    return ScarTelemetry(
        mode=mode,
        soft=soft,
        batch_size=batch_size,
        seq_len=seq_len,
        u0=u0.detach().float().cpu().view(shape),
        valid=valid_cpu.view(shape),
        gated=decision.gated.detach().cpu().view(shape),
        audited=decision.audited.detach().cpu().view(shape),
        cycles=cycles.view(shape),
        verdict=verdict.view(shape),
        domain=domain.detach().cpu().view(shape),
        d_clash=d_clash.view(t_max, *shape),
        u_end=u_end.view(t_max, *shape),
        fresh_experts=fresh.view(t_max, *shape),
        extra_expert_evals=extra,
        active_param_multiple=1.0 + cost.overhead(extra, row_layers, int(valid_cpu.sum())),
        slots_per_cycle=slots,
        decision=deciding.view(shape),
        brake_gate=brake_gate.view(shape),
        brake_weight=brake_weight.view(shape),
        brake_score=None if brake_score is None else brake_score.detach().float().cpu(),
        brake_alarm=None if brake_alarm is None else brake_alarm.detach().cpu(),
        decision_u0=None if decision_u0 is None else decision_u0.detach().float().cpu(),
        wemg_specialist_mass=(
            None if wemg_specialist_mass is None else wemg_specialist_mass.detach().float().cpu()
        ),
        wemg_dark_room_share=(
            None if wemg_dark_room_share is None else wemg_dark_room_share.detach().float().cpu()
        ),
    )
