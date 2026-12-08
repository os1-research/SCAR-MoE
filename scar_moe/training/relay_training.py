"""relay alignment: relay alignment , the joint relay / falsifier phase and the training-free relay preset.

Two objectives share one loss: `CE + mu_kl * KL(teacher(x, trace) || student(x)) + mu_budget * max(0, mean(u) -
budget)`. `train_relay_lm` is the practical variant without the distillation term, on plain text;
`train_relay_distill` is the specification's CoT-to-latent distillation on (question, trace, answer) data, with a
teacher distribution compact enough to cache. `zero_shot_preset` sets the operating point measured on the real
model without any training .

What training on the real model showed, and what follows from it here:

- relay alignment trains the paths that write into the state: the commit gain, the bridge and the verdict's refine /
  feedback maps, but not `verdict.P` / `verdict.Q`, through which `D_clash` is read (organ training owns those).
- Sequential stages do not compose. Training the feedback hint moved the states of the second cycle and pushed
  `D_clash` of ordinary text above `tau_danger` again, undoing organ training. `train_joint` therefore alternates, step
  by step, a language-model update of the write paths with a margin / anchor update of the falsifier.
- A step never builds `(B*T, V)` logits: the loss is computed on a random subsample of positions (`loss_rows`)
  through the LM head, and at most `relay_rows` rows are relayed (`config.relay_max_rows`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from ..config import ABLATIONS
from ..losses import ponder_budget_loss
from .batches import Batch, Zipped, as_batches, labelled_rows, lm_targets, sample_rows, split_holdout, valid_mask
from .chunked import DEFAULT_CHUNK, Logits, label_nll, label_nll_and_kl, mean_or_zero, topk_targets
from .common import (
    LOSS_ROWS,
    RELAY_ROWS,
    FitResult,
    LossFn,
    Phase,
    Selectors,
    TrainLog,
    check_runner,
    evaluate_lm,
    fit,
    run_phases,
)
from .organ_training import ANCHOR_SLACK, FALSIFIER_PARAMETERS, TEXT_ROWS, evaluate_falsifier, falsifier_objective

if TYPE_CHECKING:
    from ..model import ScarMoE
    from .runner import Runner

#: relay alignment: everything that writes the relay result into the state, plus the gates the compute budget acts on.
RELAY_PARAMETERS = ("commit", "bridge", "gate", "verdict.refine.*", "verdict.feedback.*")
#: The language-model sub-step of the joint phase: the write paths alone (the gates keep their pre-training).
JOINT_LM_PARAMETERS = ("commit", "bridge", "verdict.refine.*", "verdict.feedback.*")
#: The commit gain is one scalar in front of everything else; on the real model it was trained 20 times faster.
COMMIT_LR_SCALE = 20.0
#: Session / config settings that reduce a relay cycle to the zero-training probe of RESULTS §3: one re-run of the
#: zone that differs from pass 0 only by the anti-repeat bias (use as `zero_shot_preset(scar, **SECOND_OPINION)`).
SECOND_OPINION: dict[str, Any] = {"t_max": 1, "ablate": ("hint", "bridge", "falsifier")}

TeacherFn = Callable[[Batch], Logits]


# ---------------------------------------------------------------------------------------------- training-free preset
def zero_shot_preset(
    scar: ScarMoE,
    rho: float = 0.25,
    penalty: float = 1.0,
    *,
    t_max: int | None = None,
    ablate: Sequence[str] | None = None,
    anti_repeat_mode: str | None = None,
) -> dict[str, Any]:
    """Set the relay to the training-free operating point measured on the real model; no gradient step.

    `rho` is the commit gain (every relayed row commits `rho` of the relay result under the default
    `straight_through` commit weighting) and `penalty` the anti-repeat strength `gamma`. Blending 25% of a second
    opinion obtained with penalty 1.0 lowered next-token loss in five of five domains. `t_max` and `ablate`
    optionally change the cycle budget and the configured ablations as well; `**SECOND_OPINION` reproduces the
    measured probe exactly.

    The second opinion is the anti-repeat term. An adapter built with the defaults of legacy has none
    (`anti_repeat_mode="off"`: its relay is the identity, and a strength would act on nothing), so the preset
    switches the term to `"penalty"` there; `anti_repeat_mode` names another mode, or the one to go back to.

    Returns the previous values of everything that was changed, in the form of this function's own arguments, so
    `zero_shot_preset(scar, **previous)` undoes the call exactly.
    """
    if penalty <= 0.0:
        raise ValueError(f"the anti-repeat penalty must be positive, got {penalty}")
    config = scar.config
    raw = scar.anti_repeat.g_rep
    built = int(scar.bridge.cycles)
    if t_max is not None and not 1 <= t_max <= built:
        raise ValueError(f"t_max must lie in [1, {built}], the cycles this adapter was built for; got {t_max}")
    # gamma = softplus(g_rep); evaluated in float64 so that the inverse below restores the float32 value exactly.
    previous: dict[str, Any] = {"rho": float(scar.rho.detach()), "penalty": math.log1p(math.exp(float(raw.detach())))}
    changes: dict[str, Any] = {}
    if t_max is not None:
        changes["t_max"] = int(t_max)
    if ablate is not None:
        unknown = sorted(set(ablate) - ABLATIONS)
        if unknown:
            raise ValueError(f"unknown ablations {unknown}; choose from {sorted(ABLATIONS)}")
        changes["ablate"] = sorted(set(ablate))
    current = getattr(config, "anti_repeat_mode", "penalty")
    wanted = "penalty" if anti_repeat_mode is None and current == "off" else anti_repeat_mode
    if wanted is not None and wanted != current:
        changes["anti_repeat_mode"] = wanted
    for name, value in changes.items():
        previous[name] = list(getattr(config, name)) if name == "ablate" else getattr(config, name)
        setattr(config, name, value)
    try:
        config.validate()
    except ValueError:
        for name in changes:
            setattr(config, name, previous[name])
        raise
    with torch.no_grad():
        scar.rho.fill_(rho)
        raw.fill_(math.log(math.expm1(penalty)))
    return previous


# ---------------------------------------------------------------------------------------------- teacher targets
def teacher_targets(
    scar: ScarMoE | None,
    runner: Runner,
    teacher_batch: Batch,
    *,
    k: int = 64,
    temperature: float = 1.0,
    logits_fn: TeacherFn | None = None,
    chunk: int = DEFAULT_CHUNK,
    with_nll: bool = False,
) -> dict[str, Any]:
    """Compact, cacheable teacher distribution for every answer token of `teacher_batch`.

    The teacher is the frozen base model (control mode `off`; `scar=None` takes whatever adapter is attached to
    the runner's model, or none) reading question and trace, or `logits_fn(batch)` when given (a logits tensor or
    `LazyLogits`). For each answer token, in row-major order, the record holds the top-`k` token ids, their
    log-probabilities at `temperature` and the remaining probability mass (see `chunked.topk_targets`), on the
    CPU; with `with_nll` also the teacher's own negative log-likelihood of the answer token. Only the answer rows
    pass through the LM head.
    """
    scar = runner.adapter if scar is None else scar
    with torch.no_grad():
        if logits_fn is not None:
            logits = logits_fn(teacher_batch)
        else:
            with scar.session("off") if scar is not None else nullcontext():
                logits = runner.lazy_logits(teacher_batch, grad=False)
        targets = lm_targets(teacher_batch)
        rows = labelled_rows(targets)
        labels = targets.reshape(-1)[rows] if with_nll else None
        record = topk_targets(logits, rows=rows, k=k, temperature=temperature, chunk=chunk, targets=labels)
    return {name: value.cpu() if isinstance(value, Tensor) else value for name, value in record.items()}


# ---------------------------------------------------------------------------------------------- objective
def relay_objective(
    scar: ScarMoE,
    runner: Runner,
    *,
    budget: float = 0.3,
    mu_budget: float = 1.0,
    mu_kl: float = 0.0,
    force_relay: bool | None = None,
    loss_rows: int | None = LOSS_ROWS,
    relayed_first: bool = False,
    chunk: int = DEFAULT_CHUNK,
    seed: int = 0,
) -> LossFn:
    """The relay alignment loss on one batch, or on one `(batch, teacher targets)` pair, as a closure for the loop.

    `CE + mu_kl * KL + mu_budget * max(0, mean(u) - budget)` with the adapter in mode `auto`. Cross-entropy and
    divergence are taken on at most `loss_rows` labelled positions drawn at random for every step (the relayed
    ones first with `relayed_first`), and only those rows pass through the LM head.
    """
    generator = torch.Generator().manual_seed(seed)

    def loss_fn(item: Any) -> tuple[Tensor, dict[str, Tensor]]:
        batch, teacher = item if isinstance(item, tuple) else (item, None)
        with scar.session("auto", force_relay_mask=force_relay):
            logits = runner.lazy_logits(batch, grad=True)
        outputs = scar.last_outputs
        targets = lm_targets(batch)
        rows = sample_rows(labelled_rows(targets), loss_rows, generator, outputs.rows if relayed_first else None)
        if teacher is None:
            nll, divergence = label_nll(logits, targets, chunk, rows)[0], None
        else:
            nll, divergence, _ = label_nll_and_kl(logits, targets, teacher, chunk, rows)
        ce = mean_or_zero(nll)
        valid = valid_mask(batch) if outputs.valid is None else outputs.valid
        valid = valid.to(outputs.u0_all.device)
        loss = ce
        metrics = {
            "ce": ce.detach(),
            "mean_u": outputs.u0_all.detach()[valid].mean(),
            "relay_fraction": outputs.num_rows / max(int(valid.sum()), 1),
            "rho": scar.rho.detach(),
        }
        if mu_budget:
            spent = ponder_budget_loss(outputs.u0_all, budget, valid)
            loss = loss + mu_budget * spent.to(ce.device)
            metrics["budget"] = spent.detach()
        if divergence is not None:
            kl = mean_or_zero(divergence)
            loss = loss + mu_kl * kl
            metrics["kl"] = kl.detach()
        return loss, metrics

    return loss_fn


def _relay_lrs(parameters: Selectors, lr: float, lrs: Mapping[str, float] | None) -> Mapping[str, float] | None:
    """Per-selector learning rates with the commit gain at `COMMIT_LR_SCALE * lr` unless `lrs` says otherwise."""
    names = [parameters] if isinstance(parameters, str) else list(parameters)
    if "commit" not in names:
        return lrs
    return {"commit": COMMIT_LR_SCALE * lr, **(lrs or {})}


def _set_rho(scar: ScarMoE, rho_init: float | None) -> None:
    if rho_init is not None:
        with torch.no_grad():
            scar.rho.fill_(rho_init)


def _relay_summary(scar: ScarMoE, result: FitResult) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        **result.summary(),
        "ce_first": result.first("ce"),
        "ce_tail": result.tail("ce"),
        "mean_u": result.tail("mean_u"),
        "relay_fraction": result.tail("relay_fraction"),
        "rho": float(scar.rho.detach()),
    }
    if result.first("kl") is not None:
        metrics.update(kl_first=result.first("kl"), kl_tail=result.tail("kl"))
    return metrics


def _train_relay(
    scar: ScarMoE,
    runner: Runner,
    items: Sequence[Any],
    loss_fn: LossFn,
    *,
    stage: str,
    steps: int,
    groups: Selectors,
    lr: float,
    lrs: Mapping[str, float] | None,
    rho_init: float | None,
    explore_prob: float | None,
    relay_rows: int | None,
    weight_decay: float,
    seed: int,
    log: TrainLog | None,
) -> dict[str, Any]:
    """The single-phase relay alignment run shared by the LM and the distillation variant."""
    check_runner(scar, runner)
    _set_rho(scar, rho_init)
    config = {} if explore_prob is None else {"explore_prob": explore_prob}
    result = fit(
        scar,
        items,
        loss_fn,
        parameters=groups,
        steps=steps,
        lr=lr,
        lrs=_relay_lrs(groups, lr, lrs),
        weight_decay=weight_decay,
        seed=seed,
        log=log,
        stage=stage,
        relay_max_rows=relay_rows,
        **config,
    )
    metrics = _relay_summary(scar, result)
    if log is not None:
        log.log(f"{stage}/summary", **metrics)
    return metrics


# ---------------------------------------------------------------------------------------------- training
def train_relay_lm(
    scar: ScarMoE,
    runner: Runner,
    lm_batches: Iterable[Batch],
    steps: int = 200,
    groups: Selectors = RELAY_PARAMETERS,
    budget: float = 0.3,
    mu_budget: float = 1.0,
    lr: float = 1e-3,
    explore_prob: float | None = None,
    *,
    lrs: Mapping[str, float] | None = None,
    rho_init: float | None = None,
    force_relay: bool | None = None,
    loss_rows: int | None = LOSS_ROWS,
    relay_rows: int | None = RELAY_ROWS,
    relayed_first: bool = False,
    weight_decay: float = 0.0,
    seed: int = 0,
    log: TrainLog | None = None,
    chunk: int = DEFAULT_CHUNK,
) -> dict[str, Any]:
    """The practical relay alignment: next-token cross-entropy on text plus the compute budget.

    The adapter runs in mode `auto` in training mode (soft halting; the gate plus `explore_prob` exploration
    choose the relayed tokens, `force_relay=True` relays all of them) and
    `CE + mu_budget * max(0, mean(u) - budget)` is minimised over `groups`, which are selectors (parameter groups
    or name patterns, see `common.resolve_parameters`): by default the commit gain, the bridge, the verdict's
    refine / feedback maps and the gates, but not `verdict.P` / `verdict.Q`. `lrs` sets learning rates per
    selector; the commit gain defaults to `COMMIT_LR_SCALE * lr`. `explore_prob` overrides `config.explore_prob`
    for the duration of the stage.

    `rho_init` sets the commit gain before training. At the initial `rho = 0` nothing behind the gain receives a
    gradient, so the real-model runs start from the training-free operating point `rho_init=0.25` (see
    `zero_shot_preset`). Those runs also kept the pre-trained gates as they were, which is
    `groups=JOINT_LM_PARAMETERS, mu_budget=0`; with the default selection the budget term moves the gates towards
    relaying a `budget` fraction of the tokens.

    Memory: one batch is one step, so keep batches small (2 x 256 tokens on a 40 GB card holding the real model);
    at most `relay_rows` rows are relayed and `loss_rows` positions scored per step.
    """
    loss_fn = relay_objective(
        scar,
        runner,
        budget=budget,
        mu_budget=mu_budget,
        force_relay=force_relay,
        loss_rows=loss_rows,
        relayed_first=relayed_first,
        chunk=chunk,
        seed=seed,
    )
    return _train_relay(
        scar,
        runner,
        as_batches(lm_batches),
        loss_fn,
        stage="relay",
        steps=steps,
        groups=groups,
        lr=lr,
        lrs=lrs,
        rho_init=rho_init,
        explore_prob=explore_prob,
        relay_rows=relay_rows,
        weight_decay=weight_decay,
        seed=seed,
        log=log,
    )


def train_relay_distill(
    scar: ScarMoE,
    runner: Runner,
    trace_batches: Iterable[Batch],
    teacher_logits_fn: TeacherFn | None = None,
    mu_kl: float = 1.0,
    temperature: float = 2.0,
    *,
    steps: int = 200,
    groups: Selectors = RELAY_PARAMETERS,
    budget: float = 0.3,
    mu_budget: float = 1.0,
    lr: float = 1e-3,
    explore_prob: float | None = None,
    top_k: int = 64,
    lrs: Mapping[str, float] | None = None,
    rho_init: float | None = None,
    force_relay: bool | None = None,
    loss_rows: int | None = LOSS_ROWS,
    relay_rows: int | None = RELAY_ROWS,
    weight_decay: float = 0.0,
    seed: int = 0,
    log: TrainLog | None = None,
    chunk: int = DEFAULT_CHUNK,
) -> dict[str, Any]:
    """The specification's relay alignment: `CE + mu_kl * KL(teacher(x, trace) || student(x)) + mu_budget * budget`.

    Both the cross-entropy and the divergence are taken on the answer span. The student is the adapter reading the
    question only (the batch itself, see `batches.trace_batches`). The teacher distribution of a batch is its cached
    `"teacher_targets"` record when present; otherwise it is built once, before training, from the nested
    `"teacher"` batch (question + trace + answer) with `teacher_targets`: the frozen base model in mode `off`, or
    `teacher_logits_fn`. The divergence compares the two distributions on the teacher's `top_k` tokens plus one
    bucket for the rest, at `temperature`. Everything else works as in `train_relay_lm`.
    """
    check_runner(scar, runner)
    batches = as_batches(trace_batches)
    targets = []
    for batch in batches:
        record = batch.get("teacher_targets")
        if record is None:
            if batch.get("teacher") is None:
                raise ValueError('a distillation batch needs cached "teacher_targets" or a "teacher" batch')
            record = teacher_targets(
                scar, runner, batch["teacher"], k=top_k, temperature=temperature, logits_fn=teacher_logits_fn,
                chunk=chunk,
            )
        elif float(record["temperature"]) != float(temperature):
            raise ValueError(
                f"cached teacher targets were built at temperature {record['temperature']}, not {temperature}"
            )
        answer_tokens = labelled_rows(lm_targets(batch)).numel()
        if record["ids"].shape[0] != answer_tokens:
            raise ValueError(
                f"the teacher scores {record['ids'].shape[0]} answer tokens but the student batch has "
                f"{answer_tokens}; both must end with the same, untruncated answer"
            )
        targets.append(record)
    loss_fn = relay_objective(
        scar,
        runner,
        budget=budget,
        mu_budget=mu_budget,
        mu_kl=mu_kl,
        force_relay=force_relay,
        loss_rows=loss_rows,
        chunk=chunk,
        seed=seed,
    )
    return _train_relay(
        scar,
        runner,
        Zipped(batches, targets),
        loss_fn,
        stage="relay_distill",
        steps=steps,
        groups=groups,
        lr=lr,
        lrs=lrs,
        rho_init=rho_init,
        explore_prob=explore_prob,
        relay_rows=relay_rows,
        weight_decay=weight_decay,
        seed=seed,
        log=log,
    )


def train_joint(
    scar: ScarMoE,
    runner: Runner,
    lm_batches: Iterable[Batch],
    triplet_batches: Iterable[Sequence[Batch]],
    steps: int = 200,
    *,
    lr: float = 5e-4,
    lrs: Mapping[str, float] | None = None,
    falsifier_lr: float = 5e-4,
    lm_parameters: Selectors = JOINT_LM_PARAMETERS,
    falsifier_parameters: Selectors = FALSIFIER_PARAMETERS,
    budget: float = 0.3,
    mu_budget: float = 0.0,
    margin: float = 0.2,
    lambda_cf: float = 1.0,
    lambda_ortho: float = 0.0,
    lambda_anchor: float = 1.0,
    anchor_slack: float = ANCHOR_SLACK,
    text_rows: int = TEXT_ROWS,
    rho_init: float | None = None,
    explore_prob: float | None = None,
    force_relay: bool | None = None,
    loss_rows: int | None = LOSS_ROWS,
    relay_rows: int | None = RELAY_ROWS,
    eval_lm_batches: Iterable[Batch] | None = None,
    eval_triplet_batches: Iterable[Sequence[Batch]] | None = None,
    holdout: float = 0.2,
    weight_decay: float = 0.0,
    seed: int = 0,
    log: TrainLog | None = None,
    chunk: int = DEFAULT_CHUNK,
) -> dict[str, Any]:
    """Joint relay / falsifier training: the phase that makes organ training and relay alignment hold at the same time.

    Every step has two sub-steps, each with its own optimiser and its own trainable parameters (`requires_grad`
    is switched between them, so each backward pass builds only the graph it needs):

    1. `lm`: next-token cross-entropy on a text batch in mode `auto` (`relay_objective`), updating
       `lm_parameters`: the commit gain, `bridge.*`, `verdict.refine.*` and `verdict.feedback.*`;
    2. `falsifier`: margin loss and absolute anchors on a triplet pair, plus the low anchor on `text_rows` random
       tokens of a text batch (`falsifier_objective`, zone-only forwards), updating `falsifier_parameters`: the
       falsifier group, `verdict.P` and `verdict.Q`.

    The second sub-step sees the states the first one just moved, which keeps `D_clash` calibrated while the
    write paths learn. Learning rates: `lr` for the language-model sub-step (the commit gain at
    `COMMIT_LR_SCALE * lr` unless `lrs` says otherwise), `falsifier_lr` for the other. `rho_init`, `explore_prob`,
    `force_relay`, `loss_rows` and `relay_rows` work as in `train_relay_lm`.

    Returns `{"lm": ..., "falsifier": ..., "rho": ...}`: for each sub-step its loss summary and the evaluation
    before (`eval_before`) and after (`eval`) the phase, `evaluate_lm` on held-out text and `evaluate_falsifier`
    on held-out triplets and text (`eval_*_batches`, or a seeded `holdout` fraction of the training batches).
    """
    check_runner(scar, runner)
    _set_rho(scar, rho_init)
    if eval_lm_batches is None:
        text, held_text = split_holdout(lm_batches, holdout, seed)
    else:
        text, held_text = as_batches(lm_batches), as_batches(eval_lm_batches)
    if eval_triplet_batches is None:
        triplets, held_triplets = split_holdout(triplet_batches, holdout, seed)
    else:
        triplets, held_triplets = as_batches(triplet_batches), as_batches(eval_triplet_batches)
    scored_text = held_text if len(held_text) else text
    scored_triplets = held_triplets if len(held_triplets) else triplets

    def evaluate() -> tuple[dict[str, Any], dict[str, Any]]:
        lm = evaluate_lm(runner, scar, scored_text, chunk=chunk)
        clash = evaluate_falsifier(
            scar, runner, scored_triplets, margin, text_batches=scored_text, text_rows=text_rows, seed=seed
        )
        return lm, clash

    lm_stage, falsifier_stage = "joint/lm", "joint/falsifier"
    phases = [
        Phase(
            lm_stage,
            text,
            relay_objective(
                scar,
                runner,
                budget=budget,
                mu_budget=mu_budget,
                force_relay=force_relay,
                loss_rows=loss_rows,
                chunk=chunk,
                seed=seed,
            ),
            lm_parameters,
            lr,
            _relay_lrs(lm_parameters, lr, lrs),
            weight_decay,
        ),
        Phase(
            falsifier_stage,
            triplets,
            falsifier_objective(
                scar,
                runner,
                margin=margin,
                lambda_cf=lambda_cf,
                lambda_ortho=lambda_ortho,
                lambda_anchor=lambda_anchor,
                anchor_slack=anchor_slack,
                text_batches=text,
                text_rows=text_rows,
                seed=seed + 1,
            ),
            falsifier_parameters,
            falsifier_lr,
            None,
            weight_decay,
        ),
    ]
    config = {} if explore_prob is None else {"explore_prob": explore_prob}
    lm_before, clash_before = evaluate()
    results = run_phases(scar, phases, steps, seed=seed, log=log, relay_max_rows=relay_rows, **config)
    lm_after, clash_after = evaluate()
    clash_result = results[falsifier_stage]
    metrics: dict[str, Any] = {
        "rho": float(scar.rho.detach()),
        "heldout": {"lm": len(held_text) > 0, "triplets": len(held_triplets) > 0},
        "lm": {**_relay_summary(scar, results[lm_stage]), "eval_before": lm_before, "eval": lm_after},
        "falsifier": {
            **clash_result.summary(),
            "margin_loss_first": clash_result.first("margin_loss"),
            "margin_loss_tail": clash_result.tail("margin_loss"),
            "anchor_first": clash_result.first("anchor"),
            "anchor_tail": clash_result.tail("anchor") if lambda_anchor else None,
            "eval_before": clash_before,
            "eval": clash_after,
        },
    }
    if log is not None:
        log.log("joint/summary", **metrics)
    return metrics
