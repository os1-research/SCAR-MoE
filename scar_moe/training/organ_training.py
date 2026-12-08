"""organ training: the falsification organ and plug-in domain organs .

`L = CE_organ + lambda_cf * L_CF + lambda_ortho * L_ortho`: the falsifier learns from counterfactual triplets that
a flawed completion must clash more than the valid one; a domain organ learns language-model cross-entropy on text
of its domain while staying exactly invisible everywhere else.

Two findings from training on the real model are built in:

- The margin loss is purely relative. Trained on it alone, the falsifier ranked the pairs correctly but ordinary
  text sat above `tau_danger` and was braked. `falsifier_objective` therefore also anchors the scores to the
  thresholds the verdict compares them with: valid completions and ordinary text below `tau_safe - slack`, flawed
  completions above `tau_danger + slack` (unpaired AUC 0.72 -> 0.92, 90% of ordinary-text rows below `tau_safe`).
- `D_clash` exists as soon as the relay zone ends, so every forward of that objective stops there
  (`runner.adapter_outputs`): no upper layers, no LM head, and room for about 450 relayed rows per step.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, TypeVar

import torch
import torch.nn.functional as F
from torch import Tensor

from ..losses import counterfactual_margin_loss, ortho_loss
from .batches import Batch, BatchCycle, as_batches, lm_targets, random_token_mask, split_holdout, valid_mask
from .chunked import DEFAULT_CHUNK, mean_or_zero
from .common import (
    LOSS_ROWS,
    RELAY_ROWS,
    ZONE_ROWS,
    LossFn,
    Selectors,
    TrainLog,
    binary_auc,
    check_runner,
    clash_session,
    evaluate_lm,
    fit,
    inference,
    last_cycle,
    sampled_nll,
    sequence_mean,
)

if TYPE_CHECKING:
    from ..model import ScarMoE, ScarOutputs
    from .runner import Runner

T = TypeVar("T")

#: The organ and the two projections `D_clash` is read through. The other half of the `verdict` group (the refine
#: and feedback maps) writes into the state and belongs to relay alignment.
FALSIFIER_PARAMETERS = ("falsifier", "verdict.P", "verdict.Q")
CLASH_CYCLES = ("final", "last")
ANCHOR_SLACK = 0.05  # distance the anchors keep from `tau_safe` / `tau_danger`
TEXT_ROWS = 192  # ordinary-text tokens the relay is forced on per step for the text anchor


# ---------------------------------------------------------------------------------------------- clash scores
def clash_scores(outputs: ScarOutputs, cycle: str = "final") -> Tensor:
    """`D_clash` of every relayed row, `(G,)`.

    `"final"` is the score the verdict acts on: at the halting cycle under hard decisions, in expectation over the
    halting distribution in training mode. `"last"` is the score of the last cycle the row ran.
    """
    if cycle not in CLASH_CYCLES:
        raise ValueError(f"cycle must be one of {CLASH_CYCLES}, got {cycle!r}")
    return outputs.final_d_clash() if cycle == "final" else last_cycle(outputs, outputs.d_clash)


def sequence_clash(
    scar: ScarMoE,
    runner: Runner,
    batch: Batch,
    *,
    grad: bool = False,
    cycle: str = "final",
    mask: Tensor | None = None,
    **session: Any,
) -> tuple[Tensor, Tensor]:
    """Clash score of every sequence: mean `D_clash` over its completion tokens, `(score (B,), tokens (B,))`.

    The relay is forced on exactly the completion tokens (or on `mask (B, T)`) and the forward stops at the end of
    the relay zone. `session` adds control-session options, e.g. `soft=True` to run every cycle.
    """
    if mask is None:
        mask = batch["completion_mask"].bool() & valid_mask(batch).to(batch["completion_mask"].device)
    with clash_session(scar, mask, **session):
        outputs = runner.adapter_outputs(batch, grad=grad)
    return sequence_mean(outputs, clash_scores(outputs, cycle))


def text_clash(
    scar: ScarMoE,
    runner: Runner,
    batch: Batch,
    rows: int = TEXT_ROWS,
    *,
    grad: bool = False,
    cycle: str = "final",
    generator: torch.Generator | None = None,
) -> Tensor:
    """`D_clash` of `rows` random tokens of an ordinary-text batch with the relay forced on them, `(G,)`."""
    with clash_session(scar, random_token_mask(batch, rows, generator)):
        outputs = runner.adapter_outputs(batch, grad=grad)
    return clash_scores(outputs, cycle)


def _pair_scores(
    scar: ScarMoE, runner: Runner, pair: Sequence[Batch], grad: bool, cycle: str
) -> tuple[Tensor, Tensor, Tensor]:
    """Clash scores of the valid and of the flawed completion of every pair, and which pairs had both relayed."""
    positive, negative = pair
    d_pos, n_pos = sequence_clash(scar, runner, positive, grad=grad, cycle=cycle)
    d_neg, n_neg = sequence_clash(scar, runner, negative, grad=grad, cycle=cycle)
    return d_pos, d_neg, (n_pos > 0) & (n_neg > 0)


def _pair_clash(
    scar: ScarMoE, runner: Runner, pair: Sequence[Batch], grad: bool, cycle: str
) -> tuple[Tensor, Tensor]:
    """Clash scores of the valid and of the flawed completion, for the pairs in which both were relayed."""
    d_pos, d_neg, keep = _pair_scores(scar, runner, pair, grad, cycle)
    return d_pos[keep], d_neg[keep]


def anchor_loss(
    scar: ScarMoE, d_pos: Tensor, d_neg: Tensor, d_text: Tensor | None = None, slack: float = ANCHOR_SLACK
) -> Tensor:
    """Absolute anchoring of the clash scores to the verdict thresholds of the adapter config.

    `mean relu(d_pos - (tau_safe - slack)) + mean relu((tau_danger + slack) - d_neg)` per sequence, plus the low
    anchor on the rows of ordinary text when given. Zero once every score is on its side with `slack` to spare.
    """
    low, high = scar.config.tau_safe - slack, scar.config.tau_danger + slack
    loss = mean_or_zero(F.relu(d_pos - low)) + mean_or_zero(F.relu(high - d_neg))
    if d_text is not None:
        loss = loss + mean_or_zero(F.relu(d_text - low)).to(loss.device)
    return loss


def falsifier_objective(
    scar: ScarMoE,
    runner: Runner,
    *,
    margin: float = 0.2,
    lambda_cf: float = 1.0,
    lambda_ortho: float = 1e-3,
    lambda_anchor: float = 1.0,
    anchor_slack: float = ANCHOR_SLACK,
    text_batches: Iterable[Batch] | None = None,
    text_rows: int = TEXT_ROWS,
    cycle: str = "final",
    seed: int = 0,
) -> LossFn:
    """The loss of the falsifier on one `(positive, negative)` pair of batches, as a closure for the training loop.

    `lambda_cf * L_CF + lambda_anchor * L_anchor + lambda_ortho * L_ortho`: the margin loss on the per-sequence
    clash scores (`sequence_clash`), the absolute anchors (`anchor_loss`) and the orthogonality regulariser.
    With `text_batches`, every call also draws the next ordinary-text batch, forces the relay on `text_rows` random
    tokens of it and applies the low anchor to their scores. All forwards stop at the end of the relay zone.
    """
    text = None if text_batches is None else BatchCycle(text_batches, seed)
    generator = torch.Generator().manual_seed(seed)

    def loss_fn(pair: Sequence[Batch]) -> tuple[Tensor, dict[str, Tensor]]:
        d_pos, d_neg = _pair_clash(scar, runner, pair, True, cycle)
        clash = counterfactual_margin_loss(d_pos, d_neg, margin)
        loss = lambda_cf * clash
        metrics = {"margin_loss": clash.detach()}
        if d_pos.numel():
            metrics.update(d_pos=d_pos.detach().mean(), d_neg=d_neg.detach().mean())
        if lambda_anchor:
            d_text = None
            if text is not None:
                d_text = text_clash(scar, runner, text.next(), text_rows, grad=True, cycle=cycle, generator=generator)
                if d_text.numel():
                    metrics["d_text"] = d_text.detach().mean()
            anchor = anchor_loss(scar, d_pos, d_neg, d_text, anchor_slack)
            loss = loss + lambda_anchor * anchor
            metrics["anchor"] = anchor.detach()
        if lambda_ortho:
            ortho = ortho_loss(scar)
            loss = loss + lambda_ortho * ortho.to(loss.device)
            metrics["ortho"] = ortho.detach()
        return loss, metrics

    return loss_fn


def evaluate_falsifier(
    scar: ScarMoE,
    runner: Runner,
    triplet_batches: Iterable[Sequence[Batch]],
    margin: float = 0.2,
    *,
    text_batches: Iterable[Batch] | None = None,
    text_rows: int = TEXT_ROWS,
    cycle: str = "final",
    seed: int = 0,
) -> dict[str, Any]:
    """`D_clash` as a detector of the flawed completion on `(positive, negative)` batch pairs, hard decisions.

    Mean clash of the valid and of the flawed completions, the margin loss, the AUC of the clash score for
    telling flawed from valid completions (unpaired), the fraction of pairs ranked correctly, and where the scores
    sit against the verdict thresholds: `pos_below_safe` (valid completions with `D < tau_safe`) and
    `neg_above_danger` (flawed ones with `D >= tau_danger`). With `text_batches`, the same for `text_rows` random
    tokens of each ordinary-text batch: `text_below_safe` should be high and `text_above_danger`, the rate at which
    ordinary text would be braked, close to zero. Pairs whose batches carry a `family` (one name per row, as the
    legacy triplet shards do) are also reported per family (`pair_accuracy_by_family`).
    """
    check_runner(scar, runner)
    config = scar.config
    positives, negatives, texts = [], [], []
    families: list[str] = []
    generator = torch.Generator().manual_seed(seed)
    with inference(scar):
        for pair in as_batches(triplet_batches):
            d_pos, d_neg, keep = _pair_scores(scar, runner, pair, False, cycle)
            positives.append(d_pos[keep].float().cpu())
            negatives.append(d_neg[keep].float().cpu())
            names = pair[0].get("family")
            if isinstance(names, (list, tuple)) and len(names) == keep.numel():
                families.extend(str(name) for name, kept in zip(names, keep.tolist()) if kept)
        for batch in as_batches(text_batches or ()):
            texts.append(text_clash(scar, runner, batch, text_rows, cycle=cycle, generator=generator).float().cpu())
    d_pos = torch.cat(positives) if positives else torch.zeros(0)
    d_neg = torch.cat(negatives) if negatives else torch.zeros(0)
    pairs = d_pos.numel()
    flawed = torch.cat([torch.zeros(pairs, dtype=torch.bool), torch.ones(pairs, dtype=torch.bool)])

    def rate(hits: Tensor) -> float:
        return float(hits.float().mean()) if hits.numel() else float("nan")

    metrics: dict[str, Any] = {
        "pairs": pairs,
        "d_pos": rate(d_pos),
        "d_neg": rate(d_neg),
        "margin_loss": float(counterfactual_margin_loss(d_pos, d_neg, margin)),
        "auc": binary_auc(torch.cat([d_pos, d_neg]), flawed),
        "pair_accuracy": rate(d_neg > d_pos),
        "pos_below_safe": rate(d_pos < config.tau_safe),
        "neg_above_danger": rate(d_neg >= config.tau_danger),
    }
    if pairs and len(families) == pairs:
        ranked = (d_neg > d_pos).tolist()
        metrics["pair_accuracy_by_family"] = {
            family: sum(hit for hit, name in zip(ranked, families) if name == family) / families.count(family)
            for family in sorted(set(families))
        }
    if texts:
        d_text = torch.cat(texts)
        metrics.update(
            text_rows=d_text.numel(),
            text_d=rate(d_text),
            text_below_safe=rate(d_text < config.tau_safe),
            text_above_danger=rate(d_text >= config.tau_danger),
        )
    return metrics


def _split(
    batches: Iterable[T] | None, eval_batches: Iterable[T] | None, holdout: float, seed: int
) -> tuple[Sequence[T] | None, Sequence[T] | None, bool]:
    """`(train, scored, held out?)`: the batches to train on and the ones to report metrics on."""
    if batches is None:
        return None, None if eval_batches is None else as_batches(eval_batches), eval_batches is not None
    if eval_batches is None:
        train, held = split_holdout(batches, holdout, seed)
    else:
        train, held = as_batches(batches), as_batches(eval_batches)
    return train, (held if len(held) else train), len(held) > 0


def train_falsifier(
    scar: ScarMoE,
    runner: Runner,
    triplet_batches: Iterable[Sequence[Batch]],
    steps: int = 200,
    margin: float = 0.2,
    lambda_cf: float = 1.0,
    lambda_ortho: float = 1e-3,
    lr: float = 1e-3,
    *,
    text_batches: Iterable[Batch] | None = None,
    lambda_anchor: float = 1.0,
    anchor_slack: float = ANCHOR_SLACK,
    text_rows: int = TEXT_ROWS,
    parameters: Selectors = FALSIFIER_PARAMETERS,
    eval_batches: Iterable[Sequence[Batch]] | None = None,
    eval_text_batches: Iterable[Batch] | None = None,
    holdout: float = 0.2,
    relay_rows: int | None = ZONE_ROWS,
    cycle: str = "final",
    weight_decay: float = 0.0,
    seed: int = 0,
    log: TrainLog | None = None,
) -> dict[str, Any]:
    """Train the falsification organ on counterfactual triplets.

    Every item of `triplet_batches` is a `(positive, negative)` pair of row-aligned batches (the same prompt
    followed by the valid or the flawed completion, with a `completion_mask`). Both are run with the relay forced
    on their completion tokens and `falsifier_objective` is minimised: the margin loss, the absolute anchors
    (on by default; `lambda_anchor=0` leaves the specification's purely relative loss) and the orthogonality
    regulariser. Pass ordinary text as `text_batches` (the relay alignment LM batches) to anchor its scores below
    `tau_safe` as well; without it nothing keeps ordinary text from being braked.

    Only `parameters` are trained: the falsifier and the clash projections `verdict.P` / `verdict.Q`, never the
    commit gain, so the logits of the model do not move. `relay_rows` caps the relayed rows of each forward
    (`config.relay_max_rows`; a uniform subsample of the forced tokens is kept, `None` lifts the cap).

    Returns the loss summary and the detector metrics of `evaluate_falsifier` before (`*_before`) and after
    training, on `eval_batches` / `eval_text_batches` or on a seeded `holdout` fraction of the training ones.
    """
    check_runner(scar, runner)
    train, scored, heldout = _split(triplet_batches, eval_batches, holdout, seed)
    text, scored_text, text_heldout = _split(text_batches, eval_text_batches, holdout, seed)
    loss_fn = falsifier_objective(
        scar,
        runner,
        margin=margin,
        lambda_cf=lambda_cf,
        lambda_ortho=lambda_ortho,
        lambda_anchor=lambda_anchor,
        anchor_slack=anchor_slack,
        text_batches=text,
        text_rows=text_rows,
        cycle=cycle,
        seed=seed,
    )

    def evaluate() -> dict[str, Any]:
        return evaluate_falsifier(
            scar, runner, scored, margin, text_batches=scored_text, text_rows=text_rows, cycle=cycle, seed=seed
        )

    before = evaluate()
    result = fit(
        scar,
        train,
        loss_fn,
        parameters=parameters,
        steps=steps,
        lr=lr,
        weight_decay=weight_decay,
        seed=seed,
        log=log,
        stage="falsifier",
        relay_max_rows=relay_rows,
    )
    metrics: dict[str, Any] = {
        **result.summary(),
        "margin": margin,
        "margin_loss_first": result.first("margin_loss"),
        "margin_loss_tail": result.tail("margin_loss"),
        "anchor_first": result.first("anchor"),
        "anchor_tail": result.tail("anchor") if lambda_anchor else None,
        "heldout": heldout,
        "text_heldout": text_heldout if scored_text is not None else None,
        **{f"{name}_before": value for name, value in before.items() if name not in ("pairs", "text_rows")},
        **evaluate(),
    }
    if log is not None:
        log.log("falsifier/summary", **metrics)
    return metrics


# ---------------------------------------------------------------------------------------------- domain organs
def _without_organ(scar: ScarMoE, name: str, compute: Callable[[], T]) -> T:
    """`compute()` with organ `name` unmounted; a mounted organ is restored from a temporary file afterwards."""
    if name not in scar.organs:
        return compute()
    with tempfile.TemporaryDirectory() as folder:
        path = scar.save_organ(name, folder)
        scar.remove_organ(name)
        try:
            return compute()
        finally:
            scar.mount_organ(path)


def train_domain_organ(
    scar: ScarMoE,
    runner: Runner,
    name: str,
    domain: str,
    lm_batches: Iterable[Batch],
    steps: int = 200,
    lr: float = 1e-3,
    *,
    lambda_ortho: float = 1e-3,
    eval_batches: Iterable[Batch] | None = None,
    holdout: float = 0.2,
    relay: bool | None = False,
    isolation_domain: str | None = None,
    loss_rows: int | None = LOSS_ROWS,
    relay_rows: int | None = RELAY_ROWS,
    weight_decay: float = 0.0,
    seed: int = 0,
    log: TrainLog | None = None,
    chunk: int = DEFAULT_CHUNK,
    **organ: Any,
) -> dict[str, Any]:
    """Train the domain organ `name` on text of `domain` (it is mounted first if needed, with `**organ` options).

    The objective is next-token cross-entropy with the organ active in explicit mode `core=<domain>` plus
    `lambda_ortho * L_ortho`; only the group `organ:<name>` is trained. `relay` chooses what the relay does
    meanwhile: `False` (default) keeps it off, so the organ is fitted in pass 0 where it acts on every token of
    its domain; `None` lets the gate decide; `True` forces it everywhere (at most `relay_rows` rows per step).
    The loss of a step is computed on `loss_rows` random positions; full logits are never built.

    Returns the cross-entropy on held-out text of the domain before and after training (`ce_before`, `ce_after`,
    next to the base model's `base_ce`) and `isolated`: whether the final hidden state, and with it the logits,
    under another explicit domain (`isolation_domain`, default the first other one) is bit-identical with the
    trained organ mounted and without it, relay forced on every token. An organ that was already mounted is
    unmounted and restored from a temporary file for that reference, which replaces its module object.
    """
    check_runner(scar, runner)
    config = scar.config
    config.domain_index(domain)
    train, scored, heldout = _split(lm_batches, eval_batches, holdout, seed)
    mode = f"core={domain}"
    force = None if relay is None else bool(relay)
    others = [other for other in config.domains if other != domain]
    other = isolation_domain if isolation_domain is not None else (others[0] if others else None)
    probe = scored[0]
    generator = torch.Generator().manual_seed(seed)

    def foreign_state() -> Tensor:
        with inference(scar), scar.session(f"core={other}", force_relay_mask=True):
            return runner.lazy_logits(probe, grad=False).hidden

    reference = _without_organ(scar, name, foreign_state) if other is not None else None
    if name not in scar.organs:
        scar.add_organ(name, domain, **organ)
    elif scar.organs[name].spec.domain != domain:
        raise ValueError(f"organ {name!r} is mounted for domain {scar.organs[name].spec.domain!r}, not {domain!r}")

    def loss_fn(batch: Batch) -> tuple[Tensor, dict[str, Tensor]]:
        with scar.session(mode, force_relay_mask=force):
            logits = runner.lazy_logits(batch, grad=True)
        ce = mean_or_zero(sampled_nll(logits, lm_targets(batch), loss_rows, generator, chunk)[0])
        ortho = ortho_loss(scar)
        return ce + lambda_ortho * ortho.to(ce.device), {"ce": ce.detach(), "ortho": ortho.detach()}

    before = evaluate_lm(runner, scar, scored, mode=mode, chunk=chunk, force_relay_mask=force)
    result = fit(
        scar,
        train,
        loss_fn,
        parameters=(f"organ:{name}",),
        steps=steps,
        lr=lr,
        weight_decay=weight_decay,
        seed=seed,
        log=log,
        stage=f"organ:{name}",
        relay_max_rows=relay_rows,
    )
    after = evaluate_lm(runner, scar, scored, mode=mode, chunk=chunk, force_relay_mask=force)
    metrics: dict[str, Any] = {
        **result.summary(),
        "organ": name,
        "domain": domain,
        "heldout": heldout,
        "eval_tokens": after["tokens"],
        "base_ce": after["base_ce"],
        "ce_before": before["adapter_ce"],
        "ce_after": after["adapter_ce"],
        "isolation_domain": other,
        "isolated": None if reference is None else bool(torch.equal(foreign_state(), reference)),
    }
    if log is not None:
        log.log(f"organ:{name}/summary", **metrics)
    return metrics


SessionSpec = str | Mapping[str, Any]  # a control mode, or the keyword arguments of `scar.session(...)`


def _session_arguments(spec: SessionSpec, relay: bool | None) -> dict[str, Any]:
    """Keyword arguments of `scar.session` for a mode string or a mapping of session options."""
    arguments = {"mode": spec} if isinstance(spec, str) else dict(spec)
    arguments.setdefault("force_relay_mask", relay)
    return arguments


def _without(arguments: Mapping[str, Any], name: str) -> dict[str, Any]:
    """The same session for an adapter on which organ `name` is not mounted: it cannot be named as locked."""
    arguments = dict(arguments)
    locked = arguments.get("organs_off")
    if locked is not None:
        others = [other for other in ([locked] if isinstance(locked, str) else locked) if other != name]
        if others:
            arguments["organs_off"] = others
        else:
            del arguments["organs_off"]
    return arguments


def _final_states(
    scar: ScarMoE, runner: Runner, batches: Sequence[Batch], arguments: Mapping[str, Any]
) -> list[Tensor]:
    """Final hidden state `(B, T, d)` of every batch under a control session, on the CPU in the backbone dtype."""
    states = []
    with inference(scar):
        for batch in batches:
            with scar.session(**arguments):
                states.append(runner.lazy_logits(batch, grad=False).hidden.cpu())
    return states


def isolation_report(
    scar: ScarMoE,
    runner: Runner,
    shards: Iterable[Batch],
    locked_mode: SessionSpec,
    *,
    name: str | None = None,
    active_mode: SessionSpec | None = None,
    relay: bool | None = True,
) -> dict[str, Any]:
    """The isolation invariant (I5) of a mounted domain organ, measured on the final hidden states of `shards`.

    `locked_mode` is a control session in which the organ is locked out: a mode string (an explicit other domain,
    `"core=logic"`), or the keyword arguments of `scar.session` as a mapping, e.g. the benchmark session with the
    organ switched off, `{"mode": "auto", "decision_window": 8, "organs_off": ["causal"]}`. Every batch is run
    under it with the organ mounted and, the organ unmounted, under the same session (which then no longer names
    the organ); and under `active_mode` (default: `core=<the organ's domain>`), again with and without. Reported:

    - `locked_max_abs_diff`, the largest difference of the two locked runs, which must be exactly 0 (`isolated`:
      the states are bit-identical, so every logit is), and `locked_differing_positions`, the tokens it is not;
    - `active_max_abs_diff` / `active_changed_positions` for the organ's own mode, which show that the check is
      live: the organ under test does act where it is meant to (`acts`);
    - `repeat_max_abs_diff`, the difference between two runs of the very same locked forward with the organ
      mounted: 0 on a deterministic backend (`deterministic`). Where it is not 0, the backend itself does not
      repeat its arithmetic and a locked difference of that size says nothing about the organ.

    `relay` chooses the relayed rows of all runs unless a session names its own `force_relay_mask`: `True`
    (default) forces the relay on every token, which also covers the organ's path inside the relay cycles;
    `None` leaves it to the gate, as at inference; `False` switches it off. `name` may be omitted when exactly
    one organ is mounted. The organ is unmounted for the reference runs and restored from a temporary file, which
    replaces its module object.
    """
    check_runner(scar, runner)
    if name is None:
        if len(scar.organs) != 1:
            raise ValueError(f"name the organ to check: {len(scar.organs)} are mounted ({sorted(scar.organs)})")
        name = next(iter(scar.organs))
    if name not in scar.organs:
        raise KeyError(f"no organ named {name!r} is mounted")
    domain = scar.organs[name].spec.domain
    batches = as_batches(shards)
    sessions = {
        "locked": _session_arguments(locked_mode, relay),
        "active": _session_arguments(f"core={domain}" if active_mode is None else active_mode, relay),
    }
    mounted = {key: _final_states(scar, runner, batches, arguments) for key, arguments in sessions.items()}
    repeated = _final_states(scar, runner, batches, sessions["locked"])
    noise = max(
        (float((a.float() - b.float()).abs().max()) for a, b in zip(mounted["locked"], repeated) if a.numel()),
        default=0.0,
    )
    del repeated

    def compare() -> dict[str, tuple[float, int, int]]:
        found = {}
        for key, arguments in sessions.items():
            worst, differing, tokens = 0.0, 0, 0
            bare = _final_states(scar, runner, batches, _without(arguments, name))
            for batch, with_organ, without in zip(batches, mounted[key], bare):
                valid = valid_mask(batch)
                delta = (with_organ.float() - without.float()).abs().amax(dim=-1)[valid]
                changed = (with_organ != without).any(dim=-1)[valid]
                worst = max(worst, float(delta.max()) if delta.numel() else 0.0)
                differing += int(changed.sum())
                tokens += int(valid.sum())
            found[key] = (worst, differing, tokens)
        return found

    found = _without_organ(scar, name, compare)
    locked, active = found["locked"], found["active"]

    def described(arguments: Mapping[str, Any]) -> dict[str, Any]:
        return {key: value for key, value in arguments.items() if not isinstance(value, Tensor)}

    return {
        "organ": name,
        "domain": domain,
        "locked_session": described(sessions["locked"]),
        "active_session": described(sessions["active"]),
        "batches": len(batches),
        "tokens": locked[2],
        "locked_max_abs_diff": locked[0],
        "locked_differing_positions": locked[1],
        "isolated": locked[0] == 0.0 and locked[1] == 0,
        "active_max_abs_diff": active[0],
        "active_changed_positions": active[1],
        "acts": active[1] > 0,
        "repeat_max_abs_diff": noise,
        "deterministic": noise == 0.0,
    }
