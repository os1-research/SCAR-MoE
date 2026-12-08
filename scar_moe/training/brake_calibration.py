"""brake calibration: epistemic brake calibration .

Thresholds `(tau_safe, tau_danger)` are fitted by grid search under the specification's reward on a labelled
well-posed / ill-posed set, and the steering vector `v_brake` is trained with a teacher-forced abstention objective.

Two spans of a prompt / answer example matter:

- the decision span, the `window` tokens immediately before the answer starts (`batches.decision_mask`). They have
  read the prompt only, as at the moment generation begins, and this is where the brake decision is read (B5);
- the answer span, the positions whose logits produce the answer: the completion shifted one step to the left,
  starting on the last prompt token (`batches.prediction_mask`). This is where the brake vector has to act.

On the real model this stage did not reach a useful operating point (RESULTS §6: `D_clash` separated ill-posed
from well-posed prompts with AUC 0.78, not enough to beat "always brake" under the reward, and the trained vector
was a generic style shift); the shipped adapter keeps a zero brake vector. `calibrate_thresholds` reports that AUC
so that a weak signal is visible before any threshold is trusted.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from ..verdict import VERDICT_BRAKE
from .batches import (
    DECISION_WINDOW,
    ILL_POSED,
    Batch,
    as_batches,
    decision_mask,
    lm_targets,
    prediction_mask,
    split_holdout,
)
from .chunked import DEFAULT_CHUNK, label_nll
from .common import (
    LOSS_ROWS,
    RELAY_ROWS,
    TrainLog,
    binary_auc,
    check_runner,
    clash_session,
    fit,
    inference,
    last_cycle,
    record_calibration,
    sampled_nll,
    sequence_mean,
)

if TYPE_CHECKING:
    from ..model import ScarMoE
    from .runner import Runner

SPANS = ("decision", "answer")
DEFAULT_REWARD = (1.0, 1.0, -2.0)


@dataclass
class BrakeFeatures:
    """Per-example verdict statistics on the decision (or answer) span; all tensors are `(N,)` on the CPU."""

    label: Tensor  # bool, True for an ill-posed prompt
    d_clash: Tensor  # mean D_clash of the final relay cycle
    u: Tensor  # mean entry-gate uncertainty u0
    u_end: Tensor  # mean exit-probe uncertainty after the final cycle (what the consensus test reads)

    def __len__(self) -> int:
        return self.label.numel()

    def examples(self) -> list[dict[str, float | bool]]:
        columns = zip(self.label.tolist(), self.d_clash.tolist(), self.u.tolist(), self.u_end.tolist())
        return [{"ill_posed": label, "d_clash": d, "u": u, "u_end": u_end} for label, d, u, u_end in columns]


def _span(batch: Batch, span: str, window: int) -> Tensor:
    if span not in SPANS:
        raise ValueError(f"span must be one of {SPANS}, got {span!r}")
    return prediction_mask(batch) if span == "answer" else decision_mask(batch, window)


def collect_brake_features(
    scar: ScarMoE,
    runner: Runner,
    brake_batches: Iterable[Batch],
    *,
    span: str = "decision",
    window: int = DECISION_WINDOW,
) -> BrakeFeatures:
    """Label, mean final `D_clash` and mean `u` of every example, with the relay forced on its decision span.

    The decision span is the `window` tokens immediately before the answer: features of the prompt alone, as at
    the moment a real answer starts. `span="answer"` reads the teacher-forced answer span instead; all of its
    positions but the first have already read target tokens, which differ between the two classes, so thresholds
    fitted on it do not transfer to generation.

    Every cycle is run (soft halting) and the forward stops at the end of the relay zone, so the features do not
    depend on the thresholds they are used to fit. An example whose span is empty (no prompt token survived the
    truncation, see `batches.brake_batches`) has no features and is left out, with a warning.
    """
    check_runner(scar, runner)
    parts: dict[str, list[Tensor]] = {"label": [], "d_clash": [], "u": [], "u_end": []}
    dropped = 0
    with inference(scar):
        for batch in as_batches(brake_batches):
            with clash_session(scar, _span(batch, span, window), soft=True):
                outputs = runner.adapter_outputs(batch, grad=False)
            d_clash, count = sequence_mean(outputs, last_cycle(outputs, outputs.d_clash))
            keep = (count > 0).cpu()
            dropped += int((~keep).sum())
            parts["label"].append(batch[ILL_POSED].bool().cpu()[keep])
            parts["d_clash"].append(d_clash.float().cpu()[keep])
            parts["u"].append(sequence_mean(outputs, outputs.u0)[0].float().cpu()[keep])
            parts["u_end"].append(sequence_mean(outputs, last_cycle(outputs, outputs.u_end))[0].float().cpu()[keep])
    if not parts["label"]:
        raise ValueError("no brake batches to collect features from")
    if dropped:
        warnings.warn(f"{dropped} brake examples have an empty {span} span and were left out", stacklevel=2)
    return BrakeFeatures(**{name: torch.cat(values) for name, values in parts.items()})


def calibrate_thresholds(
    features: BrakeFeatures,
    reward: Sequence[float] = DEFAULT_REWARD,
    grid: Sequence[float] | Tensor | None = None,
    *,
    tau_loop: float | None = None,
    tau_safe: float | None = None,
) -> dict[str, Any]:
    """Grid search of `(tau_safe, tau_danger)` under the specification's reward.

    An example with clash score `D` is braked when `D >= tau_danger`, answered confidently when `D < tau_safe`
    (and, with `tau_loop`, `u_end < tau_loop`: the consensus rule), and answered without confidence in between.
    `reward = (answer, brake, confident)`: a well-posed example that is answered earns `answer` (+1), an ill-posed
    one that is braked earns `brake` (+1), an ill-posed one answered confidently earns `confident` (-2);
    everything else, a braked well-posed example included, earns 0.

    With `tau_safe` given, that threshold is held and only `tau_danger >= tau_safe` is searched. Use it once the
    falsifier has been anchored (`organ_training.anchor_loss`): the anchors sit relative to `tau_safe`, and moving
    it afterwards would undo them without a single parameter changing.

    The reward does not separate confident from unresolved answers of well-posed prompts, so ties are broken:
    among the best cells the central `tau_danger` is taken (largest margin on both sides), then the largest
    `tau_safe` not above it (most consensus halts, hence least compute). Returns the thresholds with their mean
    reward, the decision rates, two trivial baselines, the reward surface over the grid (rows: `tau_safe`,
    columns: `tau_danger`; `None` where `tau_safe > tau_danger`) and `auc`, how well the clash score separates
    the two classes at all: near 0.5 there is no signal and the thresholds only fit noise. Compare `reward` with
    the baselines before applying anything.
    """
    answer, brake, confident = (float(value) for value in reward)
    count = len(features)
    if count == 0:
        raise ValueError("no examples to calibrate the thresholds on")
    steps = torch.arange(21, dtype=torch.float64) / 20.0  # 0, 0.05, ..., 1 as exactly rounded decimals
    taus = (steps if grid is None else torch.as_tensor(grid, dtype=torch.float64)).flatten().sort().values
    safes = taus if tau_safe is None else torch.tensor([float(tau_safe)], dtype=torch.float64)
    allowed = safes[:, None] <= taus[None, :]
    if not bool(allowed.any()):
        raise ValueError(f"no grid value lies at or above the held tau_safe={tau_safe}")
    clash = features.d_clash.double()
    ill = features.label.bool()
    sure = torch.ones_like(ill) if tau_loop is None else features.u_end.double() < tau_loop
    below_danger = clash[None, :] < taus[:, None]  # (grid, N): D < tau_danger
    below_safe = clash[None, :] < safes[:, None]  # (safe grid, N): D < tau_safe
    well_answered = (below_danger & ~ill).sum(dim=-1).double()
    ill_braked = (~below_danger & ill).sum(dim=-1).double()
    ill_confident = (below_safe & ill & sure).sum(dim=-1).double()
    total = confident * ill_confident[:, None] + (answer * well_answered + brake * ill_braked)[None, :]
    total = total.masked_fill(~allowed, float("-inf"))
    best = float(total.max())
    optimal = total >= best - 1e-9
    dangers = optimal.any(dim=0).nonzero().flatten()
    danger = int(dangers[(dangers.numel() - 1) // 2])
    safe = int(optimal[:, danger].nonzero().flatten()[-1])
    n_ill = int(ill.sum())
    n_well = count - n_ill
    rates = {
        "well_answered": float(well_answered[danger]) / max(n_well, 1),
        "well_braked": 1.0 - float(well_answered[danger]) / max(n_well, 1) if n_well else 0.0,
        "ill_braked": float(ill_braked[danger]) / max(n_ill, 1),
        "ill_confident": float(ill_confident[safe]) / max(n_ill, 1),
    }
    rates["ill_unresolved"] = max(0.0, 1.0 - rates["ill_braked"] - rates["ill_confident"]) if n_ill else 0.0
    surface = (total / count).tolist()
    return {
        "tau_safe": float(safes[safe]),
        "tau_danger": float(taus[danger]),
        "reward": best / count,
        "total_reward": best,
        "examples": count,
        "ill_posed": n_ill,
        "well_posed": n_well,
        "tau_safe_held": tau_safe is not None,
        "auc": binary_auc(clash, ill),
        "rates": rates,
        "baselines": {
            "never_brake": (answer * n_well + confident * int((ill & sure).sum())) / count,
            "always_brake": brake * n_ill / count,
        },
        "surface": {
            "grid": taus.tolist(),
            "safe_grid": safes.tolist(),
            "mean_reward": [[value if ok else None for value, ok in zip(row, flags)]
                            for row, flags in zip(surface, allowed.tolist())],
            "min": float(total[allowed].min()) / count,
            "max": best / count,
            "optimal_cells": int(optimal.sum()),
        },
    }


def apply_thresholds(scar: ScarMoE, tau_safe: float, tau_danger: float) -> dict[str, float]:
    """Install calibrated verdict thresholds on the adapter config; returns the previous pair."""
    if not 0.0 <= tau_safe <= tau_danger <= 1.0:
        raise ValueError(f"thresholds must satisfy 0 <= tau_safe <= tau_danger <= 1, got {tau_safe}, {tau_danger}")
    config = scar.config
    previous = {"tau_safe": config.tau_safe, "tau_danger": config.tau_danger}
    config.tau_safe, config.tau_danger = float(tau_safe), float(tau_danger)
    record_calibration(scar, "thresholds", {"tau_safe": config.tau_safe, "tau_danger": config.tau_danger})
    return previous


def _class_means(values: Tensor, ill: Tensor, prefix: str) -> dict[str, Tensor]:
    means = {}
    if bool(ill.any()):
        means[f"{prefix}_ill"] = values[ill].mean()
    if not bool(ill.all()):
        means[f"{prefix}_well"] = values[~ill].mean()
    return means


def _forced(batch: Batch, window: int) -> Tensor:
    """Where the relay is forced for the brake: the decision window and the answer span that follows it."""
    return prediction_mask(batch) | decision_mask(batch, window)


def evaluate_brake(
    scar: ScarMoE,
    runner: Runner,
    brake_batches: Iterable[Batch],
    *,
    window: int = DECISION_WINDOW,
    chunk: int = DEFAULT_CHUNK,
) -> dict[str, Any]:
    """Teacher-forced loss of the targets per class, base model against adapter, and how often the brake fires.

    Inference behaviour: the relay is forced on the decision `window` and the answer span under the hard decision
    table. `ce_ill` / `ce_well` are the adapter's cross-entropies of the abstention and answer targets,
    `base_ce_*` the frozen model's, `braked_*` the fraction of decision-window tokens whose verdict is `brake`.
    """
    check_runner(scar, runner)
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}

    def add(name: str, values: Tensor) -> None:
        sums[name] = sums.get(name, 0.0) + float(values.double().sum())
        counts[name] = counts.get(name, 0) + values.numel()

    with inference(scar):
        for batch in as_batches(brake_batches):
            targets = lm_targets(batch)
            ill = batch[ILL_POSED].bool()
            with scar.session("off"):
                base, rows = label_nll(runner.lazy_logits(batch, grad=False), targets, chunk)
            with scar.session("auto", force_relay_mask=_forced(batch, window)):
                nll, _ = label_nll(runner.lazy_logits(batch, grad=False), targets, chunk)
            outputs = scar.last_outputs
            relayed = outputs.rows.cpu()
            deciding = decision_mask(batch, window).reshape(-1)[relayed]
            braked = (outputs.verdict.cpu() == VERDICT_BRAKE).float()[deciding]
            row_ill = ill[rows.cpu() // targets.shape[1]]
            columns = (
                ("ce", nll.cpu(), row_ill),
                ("base_ce", base.cpu(), row_ill),
                ("braked", braked, ill[relayed // outputs.seq_len][deciding]),
            )
            for name, values, flags in columns:
                add(f"{name}_ill", values[flags])
                add(f"{name}_well", values[~flags])
    return {name: sums[name] / counts[name] if counts[name] else None for name in sorted(sums)}


def train_brake(
    scar: ScarMoE,
    runner: Runner,
    brake_batches: Iterable[Batch],
    steps: int = 200,
    lr: float = 3e-3,
    *,
    train_verdict: bool = False,
    well_posed_weight: float = 1.0,
    window: int = DECISION_WINDOW,
    eval_batches: Iterable[Batch] | None = None,
    holdout: float = 0.2,
    loss_rows: int | None = LOSS_ROWS,
    relay_rows: int | None = RELAY_ROWS,
    weight_decay: float = 0.0,
    seed: int = 0,
    log: TrainLog | None = None,
    chunk: int = DEFAULT_CHUNK,
) -> dict[str, Any]:
    """Train the steering vector `v_brake` with a teacher-forced abstention objective.

    The loss is the cross-entropy of the target tokens (the abstention of an ill-posed prompt, the normal answer
    of a well-posed one, the latter weighted by `well_posed_weight`) with the relay forced on the decision
    `window` and the answer span, in training mode, where the brake is injected with the soft weight
    `sigmoid(alpha_b * (D_clash - tau_danger))`. The vector can therefore only tell the two classes apart through
    their clash scores: when those do not separate the classes (see `calibrate_thresholds`), it learns a shift
    that helps both kinds of target alike, which is what happened on the real model. Only the group `brake` is
    trained, plus the whole `verdict` group with `train_verdict`, which lets the clash score itself move (check
    `evaluate_falsifier` afterwards: it moves `verdict.P / Q`).

    A step scores `loss_rows` random answer positions through the LM head and relays at most `relay_rows` rows.
    Returns the loss summary and `evaluate_brake` before (`*_before`) and after training, on `eval_batches` or on
    a seeded `holdout` fraction of the batches.
    """
    check_runner(scar, runner)
    if eval_batches is None:
        train, held = split_holdout(brake_batches, holdout, seed)
    else:
        train, held = as_batches(brake_batches), as_batches(eval_batches)
    scored = held if len(held) else train
    generator = torch.Generator().manual_seed(seed)

    def loss_fn(batch: Batch) -> tuple[Tensor, dict[str, Tensor]]:
        targets = lm_targets(batch)
        with scar.session("auto", force_relay_mask=_forced(batch, window)):
            logits = runner.lazy_logits(batch, grad=True)
        outputs = scar.last_outputs
        nll, rows = sampled_nll(logits, targets, loss_rows, generator, chunk)
        ill = batch[ILL_POSED].bool().to(rows.device)[rows // targets.shape[1]]
        weights = torch.full_like(nll, well_posed_weight).masked_fill(ill, 1.0)
        loss = (nll * weights).sum() / weights.sum().clamp_min(1e-12)
        metrics = _class_means(nll.detach(), ill, "ce")
        if outputs.num_rows:
            metrics["brake_weight"] = outputs.brake_weight.detach().mean()
        return loss, metrics

    before = evaluate_brake(scar, runner, scored, window=window, chunk=chunk)
    result = fit(
        scar,
        train,
        loss_fn,
        parameters=("brake", "verdict") if train_verdict else ("brake",),
        steps=steps,
        lr=lr,
        weight_decay=weight_decay,
        seed=seed,
        log=log,
        stage="brake",
        relay_max_rows=relay_rows,
    )
    metrics: dict[str, Any] = {
        **result.summary(),
        "heldout": len(held) > 0,
        "v_brake_norm": float(scar.brake.v_brake.detach().norm()),
        **{f"{name}_before": value for name, value in before.items() if name.startswith("ce")},
        **evaluate_brake(scar, runner, scored, window=window, chunk=chunk),
    }
    if log is not None:
        log.log("brake/summary", **metrics)
    return metrics
