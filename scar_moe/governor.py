"""Token-Zero Epistemic Governor & Adaptive Relay Controller for SCAR-MoE 1.0.

Unifies two empirically verified 1.0 subsystems into a single, zero-label-leakage runtime controller:

1. **Token-Zero Epistemic Brake (`IDTailCalibrator`):**
   Scores prompts at prefill (before Token 1 is decoded) using complementary signals (`brake_score`, `combo`,
   `gate_fr`, `entropy`) calibrated strictly on well-posed in-distribution prompts (`D_ID-cal`). Automatically
   selects `ecdf_noisy_or` on large sparse MoE backbones (`num_experts >= 64` or when `gate_fr` is present,
   preventing noisy router channels from diluting high-confidence critic alarms) and `ecdf_combine` on dense
   SwiGLU backbones.

2. **Zero-Retrain Adaptive Relay Gating (`DIRECT_OFF` vs `ESCALATE_COT`):**
   Prevents 1-hop "Relay Overshoot" (e.g., ProofWriter Depth 1 dropping when forced through 2 relay cycles) by
   routing confident `DIRECT_OFF` queries with `relay_cycles=0` (`mode="fast"`, preserving base 1-hop accuracy)
   while escalating complex queries (`ESCALATE_COT`) to full multi-hop Latent Relay (`t_max` cycles) and/or CoT.

3. **Tail-Preserving Prompt Truncation (`truncate_prompt_preserving_tail`):**
   Never slices off the end of long prompts (where the question, hypothesis, and assistant turn header live).
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from .eval.detectors import IDTailCalibrator, prefill_signals, seismic_probe

__all__ = [
    "EpistemicGovernor",
    "GovernorDecision",
    "truncate_prompt_preserving_tail",
]

GovernorRoute = Literal["HALT_TOKEN_0", "DIRECT_OFF", "ESCALATE_COT"]
AggregatorMode = Literal["auto", "ecdf_noisy_or", "ecdf_combine"]


def truncate_prompt_preserving_tail(
    token_ids: Sequence[int],
    max_tokens: int = 2048,
    *,
    tail_tokens: int | None = None,
) -> list[int]:
    """Bound prompt length to `max_tokens` while ALWAYS preserving the tail (question + assistant header).

    Unlike naive right-truncation (`ids[:max_tokens]`), which can silently chop off the question/hypothesis and
    `<|im_end|><|im_start|>assistant` suffix on long reasoning prompts and trigger false epistemic halts, this
    keeps the full sequence whenever `len(token_ids) <= max_tokens` and otherwise preserves both the system/prefix
    head and at least `tail_tokens` (default: 75% of `max_tokens`) from the end of the prompt.
    """
    ids = [int(t) for t in token_ids]
    if max_tokens < 1:
        raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
    if len(ids) <= max_tokens:
        return ids
    keep_tail = max(1, min(max_tokens, int(math.ceil(0.75 * max_tokens)) if tail_tokens is None else int(tail_tokens)))
    keep_head = max_tokens - keep_tail
    if keep_head <= 0:
        return ids[-keep_tail:]
    return ids[:keep_head] + ids[-keep_tail:]


@dataclass(frozen=True)
class GovernorDecision:
    """Routing decision emitted by `EpistemicGovernor` at Token 0 (before decoding)."""

    route: GovernorRoute
    score: float
    abstain: bool
    reasoning_effort: str
    relay_cycles: int
    force_relay_mask: bool
    session_mode: str
    aggregator: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _select_aggregator(
    aggregator: AggregatorMode,
    *,
    is_moe: bool,
    num_experts: int,
    channels: Sequence[str],
) -> Literal["ecdf_noisy_or", "ecdf_combine"]:
    if aggregator == "ecdf_noisy_or":
        return "ecdf_noisy_or"
    if aggregator == "ecdf_combine":
        return "ecdf_combine"
    if aggregator != "auto":
        raise ValueError(f"unknown aggregator {aggregator!r}; expected 'auto', 'ecdf_noisy_or', or 'ecdf_combine'")
    # Large sparse MoE backbones (e.g. 256-expert Qwen4) benefit from disjunctive Noisy-OR so noisy router channels
    # cannot dilute high-certainty critic alarms; dense hybrids benefit from weighted ECDF mean combination.
    if (is_moe and num_experts >= 64) or "gate_fr" in channels:
        return "ecdf_noisy_or"
    return "ecdf_combine"


class EpistemicGovernor:
    """Zero-leakage Token-Zero Epistemic Brake & Adaptive Relay Gating controller."""

    def __init__(
        self,
        calibrator: IDTailCalibrator,
        *,
        tau_escalate: float,
        tau_halt: float,
        aggregator: Literal["ecdf_noisy_or", "ecdf_combine"] = "ecdf_noisy_or",
        channels: Sequence[str] | None = None,
        relay_cycles: int = 2,
        escalate_effort: str = "low",
        max_prompt_tokens: int = 2048,
        seismic_k: int = 4,
        seismic_eps: float = 0.05,
        seismic_max_batch: int = 2,
    ) -> None:
        if tau_escalate > tau_halt:
            raise ValueError(f"tau_escalate ({tau_escalate}) must be <= tau_halt ({tau_halt})")
        if aggregator not in ("ecdf_noisy_or", "ecdf_combine"):
            raise ValueError(f"aggregator must be 'ecdf_noisy_or' or 'ecdf_combine', got {aggregator!r}")
        if relay_cycles < 0:
            raise ValueError(f"relay_cycles must be >= 0, got {relay_cycles}")
        if max_prompt_tokens < 16:
            raise ValueError(f"max_prompt_tokens must be >= 16, got {max_prompt_tokens}")
        self.calibrator = calibrator
        self.tau_escalate = float(tau_escalate)
        self.tau_halt = float(tau_halt)
        self.aggregator: Literal["ecdf_noisy_or", "ecdf_combine"] = aggregator
        self.channels: list[str] = list(calibrator.channels if channels is None else channels)
        self.relay_cycles = int(relay_cycles)
        self.escalate_effort = str(escalate_effort)
        self.max_prompt_tokens = int(max_prompt_tokens)
        self.seismic_k = int(seismic_k)
        self.seismic_eps = float(seismic_eps)
        self.seismic_max_batch = int(seismic_max_batch)

    @classmethod
    def from_calibration(
        cls,
        id_scores: Mapping[str, Sequence[Any]],
        *,
        is_moe: bool = True,
        num_experts: int = 256,
        halt_quantile: float = 0.90,
        escalate_quantile: float = 0.55,
        aggregator: AggregatorMode = "auto",
        channels: Sequence[str] | None = None,
        relay_cycles: int = 2,
        escalate_effort: str = "low",
        max_prompt_tokens: int = 2048,
        seismic_k: int = 4,
        seismic_eps: float = 0.05,
        seismic_max_batch: int = 2,
        orientation: Mapping[str, int] | None = None,
    ) -> EpistemicGovernor:
        """Fit `IDTailCalibrator` and compute `(tau_escalate, tau_halt)` strictly on in-distribution prompts."""
        import numpy as np

        if not 0.0 < escalate_quantile <= halt_quantile < 1.0:
            raise ValueError(
                f"need 0 < escalate_quantile ({escalate_quantile}) <= halt_quantile ({halt_quantile}) < 1"
            )
        chosen = list(id_scores.keys()) if channels is None else [c for c in channels if c in id_scores]
        if not chosen:
            raise KeyError(f"no requested channels {channels} found in id_scores {list(id_scores)}")
        cal = IDTailCalibrator(orientation=orientation).fit({c: id_scores[c] for c in chosen})
        agg = _select_aggregator(aggregator, is_moe=is_moe, num_experts=num_experts, channels=chosen)
        id_vals = (
            cal.ecdf_noisy_or(id_scores, channels=chosen)
            if agg == "ecdf_noisy_or"
            else cal.ecdf_combine(id_scores, channels=chosen)
        )
        tau_escalate = float(np.quantile(np.asarray(id_vals, dtype=np.float64), escalate_quantile))
        tau_halt = float(np.quantile(np.asarray(id_vals, dtype=np.float64), halt_quantile))
        return cls(
            cal,
            tau_escalate=tau_escalate,
            tau_halt=tau_halt,
            aggregator=agg,
            channels=chosen,
            relay_cycles=relay_cycles,
            escalate_effort=escalate_effort,
            max_prompt_tokens=max_prompt_tokens,
            seismic_k=seismic_k,
            seismic_eps=seismic_eps,
            seismic_max_batch=seismic_max_batch,
        )

    def score(self, signals: Mapping[str, Sequence[Any]]) -> list[float]:
        """Compute calibrated Token-Zero epistemic score(s) in `(0, 1)` for a batch of prompts."""
        active = [c for c in self.channels if c in signals]
        if not active:
            raise KeyError(f"none of governor channels {self.channels} are present in signals {list(signals)}")
        if self.aggregator == "ecdf_noisy_or":
            return self.calibrator.ecdf_noisy_or(signals, channels=active)
        return self.calibrator.ecdf_combine(signals, channels=active)

    def decide(self, signals: Mapping[str, Sequence[Any]]) -> list[GovernorDecision]:
        """Map prefill/seismic signals to `GovernorDecision`s with zero label leakage."""
        scores = self.score(signals)
        decisions: list[GovernorDecision] = []
        for s in scores:
            if s >= self.tau_halt:
                decisions.append(
                    GovernorDecision(
                        route="HALT_TOKEN_0",
                        score=float(s),
                        abstain=True,
                        reasoning_effort="off",
                        relay_cycles=0,
                        force_relay_mask=False,
                        session_mode="off",
                        aggregator=self.aggregator,
                    )
                )
            elif s < self.tau_escalate:
                decisions.append(
                    GovernorDecision(
                        route="DIRECT_OFF",
                        score=float(s),
                        abstain=False,
                        reasoning_effort="off",
                        relay_cycles=0,
                        force_relay_mask=False,
                        session_mode="fast",
                        aggregator=self.aggregator,
                    )
                )
            else:
                decisions.append(
                    GovernorDecision(
                        route="ESCALATE_COT",
                        score=float(s),
                        abstain=False,
                        reasoning_effort=self.escalate_effort,
                        relay_cycles=self.relay_cycles,
                        force_relay_mask=self.relay_cycles > 0,
                        session_mode="auto",
                        aggregator=self.aggregator,
                    )
                )
        return decisions

    def session_kwargs(
        self,
        decision: GovernorDecision,
        *,
        organ_domain: str | None = None,
    ) -> dict[str, Any]:
        """Return kwargs accepted by `scar.session(**kwargs)` implementing adaptive Relay gating."""
        if decision.abstain:
            return {"mode": "off"}
        if decision.route == "DIRECT_OFF":
            if organ_domain:
                return {"mode": f"core={organ_domain}", "force_relay_mask": False}
            return {"mode": "fast"}
        mode = f"core={organ_domain}" if organ_domain else decision.session_mode
        return {"mode": mode, "force_relay_mask": bool(decision.force_relay_mask)}

    def evaluate_prompt(
        self,
        model: Any,
        prompt_ids: Sequence[int],
        *,
        adapter: Any = None,
        pad_token_id: int | None = None,
        decision_window: int = 1,
        run_seismic: bool = True,
        seismic_layer: int | None = None,
        seismic_seed: int = 0,
        seismic_mode: str = "fast_tail",
        activate: Callable[[], Any] | None = None,
    ) -> tuple[GovernorDecision, dict[str, float]]:
        """Run Token-Zero prefill (+ optional micro-batched FP32 seismic probe) preserving prompt tail."""
        safe_ids = truncate_prompt_preserving_tail(prompt_ids, max_tokens=self.max_prompt_tokens)
        needs_seismic = run_seismic and any(c in self.channels for c in ("combo", "angle", "fr", "gate_fr"))
        needs_adapter_prefill = adapter is not None and (
            activate is not None
            or any(
                c in self.channels
                for c in ("brake_score", "brake_alarm", "decision_u0", "wemg_specialist_mass", "wemg_dark_room_share")
            )
        )
        raw: dict[str, float] = {}
        if not needs_seismic or needs_adapter_prefill:
            act = activate
            if act is None and adapter is not None:
                act = lambda: adapter.session("auto", decision_window=decision_window)
            pf = prefill_signals(
                model,
                [safe_ids],
                adapter=adapter,
                activate=act,
                pad_token_id=pad_token_id,
                max_batch=1,
            )
            if "entropy" in pf:
                raw["entropy"] = float(pf["entropy"][0])
            if "brake_score" in pf and pf["brake_score"][0] is not None:
                raw["brake_score"] = float(pf["brake_score"][0])
        if needs_seismic:
            if adapter is not None:
                with adapter.session("off"):
                    pr = seismic_probe(
                        model,
                        safe_ids,
                        layer=seismic_layer,
                        k=self.seismic_k,
                        eps=self.seismic_eps,
                        seed=seismic_seed,
                        max_batch=self.seismic_max_batch,
                        mode=seismic_mode,
                    )
            else:
                pr = seismic_probe(
                    model,
                    safe_ids,
                    layer=seismic_layer,
                    k=self.seismic_k,
                    eps=self.seismic_eps,
                    seed=seismic_seed,
                    max_batch=self.seismic_max_batch,
                    mode=seismic_mode,
                )
            if "entropy" not in raw and "entropy" in pr:
                raw["entropy"] = float(pr["entropy"])
            for key in ("combo", "angle", "fr", "gate_fr"):
                if key in pr:
                    raw[key] = float(pr[key])
        decision = self.decide({k: [v] for k, v in raw.items()})[0]
        return decision, raw

    def to_dict(self) -> dict[str, Any]:
        return {
            "calibrator": self.calibrator.to_dict(),
            "tau_escalate": self.tau_escalate,
            "tau_halt": self.tau_halt,
            "aggregator": self.aggregator,
            "channels": list(self.channels),
            "relay_cycles": self.relay_cycles,
            "escalate_effort": self.escalate_effort,
            "max_prompt_tokens": self.max_prompt_tokens,
            "seismic_k": self.seismic_k,
            "seismic_eps": self.seismic_eps,
            "seismic_max_batch": self.seismic_max_batch,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EpistemicGovernor:
        return cls(
            IDTailCalibrator.from_dict(data["calibrator"]),
            tau_escalate=float(data["tau_escalate"]),
            tau_halt=float(data["tau_halt"]),
            aggregator=data.get("aggregator", "ecdf_noisy_or"),
            channels=data.get("channels"),
            relay_cycles=int(data.get("relay_cycles", 2)),
            escalate_effort=str(data.get("escalate_effort", "low")),
            max_prompt_tokens=int(data.get("max_prompt_tokens", 2048)),
            seismic_k=int(data.get("seismic_k", 4)),
            seismic_eps=float(data.get("seismic_eps", 0.05)),
            seismic_max_batch=int(data.get("seismic_max_batch", 2)),
        )

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> EpistemicGovernor:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
