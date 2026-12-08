"""legacy, critic: the falsifier trained as a pure critic, after the answer path is frozen .

In `falsifier_role="critic"` the falsifier never writes into the hypothesis stream: `D_clash` is computed, reported
and drives the brake, and that is all. Training it therefore cannot move a single logit (invariant I8), which is
what makes this stage compose with the one before it; `train_critic` can measure that on the spot.

One loss, three terms, all read at the end of the relay zone (no upper layers, no LM head):

- the margin on counterfactual triplets: a flawed completion must clash more than its valid twin;
- absolute anchors : valid
  completions and ordinary text below `tau_safe - 0.05`, flawed completions above `tau_danger + 0.05`;
- decision-window anchors on brake pairs, **from step 0**: on the last prompt tokens, where a brake decision is
  read, an ill-posed prompt sits above `tau_danger + 0.05` and a well-posed one below `tau_safe - 0.05`. In legacy
  this signal was trained last, on top of a falsifier that had never seen a prompt end, and reached AUC 0.78.

The terms are summed in one step (default) or alternate as two phases of the generic loop.

legacy  - what the audit changed:

- the brake decides once per prompt, on the mean of `D_clash` over its decision rows, so that mean is what is
  trained: `pooled_objective` puts the anchors on the pooled score the runtime publishes (`brake_score`), and
  `train_decision_critic` trains on nothing else. No per-row anchor and no triplet margin: one quantity is trained,
  calibrated, reported and acted on;
- a step is balanced over where a prompt comes from and what it is (`stratified_objective`): it visits the same
  number of well-posed and of ill-posed strata `source|label`, among them the background prompts of ordinary
  tasks, so that no dataset's length or wording can stand in for the label;
- where the critic runs on decision rows only, every row whose `D_clash` is read is named as one
  (`common.clash_session`); `collect_prompt_scores` reads the per-prompt score, alarm and entry-gate signal as
  the runtime computes them, and the checkpoint of a run is chosen by the AUC on the calibration split.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .batches import DECISION_WINDOW, ILL_POSED, Batch, BatchCycle, as_batches, decision_rows
from .chunked import mean_or_zero
from .common import (
    ZONE_ROWS,
    LossFn,
    Phase,
    Selectors,
    TrainLog,
    binary_auc,
    check_runner,
    clash_session,
    fit,
    inference,
    run_phases,
    sequence_mean,
    session_options,
    warmup_cosine,
)
from .distill import Activation, ChatFn, scar_activation, answer_batch
from .shards import pair_shard, trunk_shard
from .organ_training import (
    ANCHOR_SLACK,
    FALSIFIER_PARAMETERS,
    TEXT_ROWS,
    clash_scores,
    evaluate_falsifier,
    falsifier_objective,
)

if TYPE_CHECKING:
    from ..model import ScarMoE
    from .runner import Runner

CRITIC_MODES = ("summed", "alternating")
AnswerFn = Callable[[str], Sequence[int]]  # answer text -> its ids as they follow the generation prompt
ILL, WELL = "ill", "well"  # the label part of a stratum `source|label`


# ---------------------------------------------------------------------------------------------- shards
def build_triplet_shard(
    model: nn.Module,
    triplets: Sequence[Any],
    chat: ChatFn,
    answer: AnswerFn,
    pad_id: int,
    *,
    l_start: int | None = None,
) -> dict[str, Any]:
    """One shard of chat-formatted counterfactual triplets (objects with `prompt`, `positive`, `negative`).

    Each triplet becomes two sequences that share their prompt: the question as a user turn with the reasoning
    off (`chat(messages, "off")`), followed by the valid or by the flawed completion as the assistant's answer
    (`answer(text)`, e.g. `eval.chat.answer_ids`, which closes the turn). The completion is marked by
    `completion_mask`; both batches have the same width and carry their trunk state at `l_start`. The triplets'
    `domain` and `flaw_type` are kept as `family` and `flaw_type`, one name per row. Returns a pair shard for
    `shards.save_shard`; read back, it is a `(positive, negative)` pair of batches.
    """
    if not triplets:
        raise ValueError("a shard needs at least one triplet")
    positives, negatives = [], []
    for triplet in triplets:
        prompt = [int(token) for token in chat([{"role": "user", "content": triplet.prompt}], "off")]
        for rows, text in ((positives, triplet.positive), (negatives, triplet.negative)):
            completion = [int(token) for token in answer(text)]
            if not completion:
                raise ValueError(f"a completion of the triplet {triplet.prompt[:40]!r} encodes to no token")
            rows.append((prompt + completion, len(prompt)))
    width = max(len(ids) for ids, _ in positives + negatives)
    return pair_shard(
        trunk_shard(model, answer_batch(positives, pad_id, width), l_start),
        trunk_shard(model, answer_batch(negatives, pad_id, width), l_start),
        family=[str(getattr(triplet, "domain", "")) for triplet in triplets],
        flaw_type=[str(getattr(triplet, "flaw_type", "")) for triplet in triplets],
    )


# ---------------------------------------------------------------------------------------------- decision rows
def decision_clash(
    scar: ScarMoE,
    runner: Runner,
    batch: Batch,
    *,
    window: int = DECISION_WINDOW,
    grad: bool = False,
    cycle: str = "final",
) -> tuple[Tensor, Tensor, Tensor]:
    """`D_clash` on the decision rows of a prompt / target batch: `(d (G,), sequence (G,), last (G,) bool)`.

    The decision rows are the batch's `decision_mask`, or the `window` prompt tokens before the target. The relay
    runs on exactly these rows and the forward stops at the end of the relay zone. `sequence` is the row of the
    batch each score belongs to and `last` marks the final prompt token, the one that decides how the answer
    starts. A runtime with decision rows  is told about them, so that the scores are those its brake
    reads.
    """
    mask = decision_rows(batch, window)
    with clash_session(scar, mask, **session_options(scar, decision_mask=mask)):
        outputs = runner.adapter_outputs(batch, grad=grad)
    scores = clash_scores(outputs, cycle)
    rows = outputs.rows.to(scores.device)
    sequence = rows // outputs.seq_len
    position = rows % outputs.seq_len
    width = mask.shape[1]
    final = (mask.long() * torch.arange(1, width + 1)).amax(dim=-1) - 1  # last decision position of each sequence
    return scores, sequence, position == final.to(scores.device)[sequence]


def decision_objective(
    scar: ScarMoE,
    runner: Runner,
    *,
    window: int = DECISION_WINDOW,
    slack: float = ANCHOR_SLACK,
    cycle: str = "final",
) -> LossFn:
    """Decision-window anchors on one batch of brake examples, as a closure for the training loop.

    Every decision row of an ill-posed prompt is pushed above `tau_danger + slack` and every decision row of a
    well-posed one below `tau_safe - slack` (hinges, averaged over the rows). The anchors act per row because the
    brake gate does: each decision row opens it for itself.
    """

    def loss_fn(batch: Batch) -> tuple[Tensor, dict[str, Tensor]]:
        scores, sequence, _ = decision_clash(scar, runner, batch, window=window, grad=True, cycle=cycle)
        ill = batch[ILL_POSED].bool().to(scores.device)[sequence]
        low, high = scar.config.tau_safe - slack, scar.config.tau_danger + slack
        hinge = torch.where(ill, F.relu(high - scores), F.relu(scores - low))
        loss = mean_or_zero(hinge)
        metrics = {"decision": loss.detach()}
        if bool(ill.any()):
            metrics["d_ill"] = scores.detach()[ill].mean()
        if not bool(ill.all()):
            metrics["d_well"] = scores.detach()[~ill].mean()
        return loss, metrics

    return loss_fn


# ---------------------------------------------------------------------------------------------- pooled score (legacy)
def pooled_scores(
    scar: ScarMoE, runner: Runner, batch: Batch, *, window: int = DECISION_WINDOW, grad: bool = False
) -> tuple[Tensor, Tensor, Tensor]:
    """What the runtime publishes per prompt : `(brake_score (B,), brake_alarm (B,), decision_u0 (B,))`.

    The relay runs on exactly the decision rows (the batch's `decision_mask`, or the `window` prompt tokens before
    the target), which are named as such, and the forward stops at the end of the relay zone. `brake_score` is the
    mean of `D_clash` over the decision rows of a prompt - the quantity its one brake decision is taken on - and
    carries a graph with `grad`; a prompt without decision rows has `NaN`. With a per-row brake
    (`brake_pool="row"`, the packages of legacy) the runtime pools nothing: the mean is taken here.
    """
    mask = decision_rows(batch, window)
    with clash_session(scar, mask, **session_options(scar, decision_mask=mask)):
        outputs = runner.adapter_outputs(batch, grad=grad)
    score = getattr(outputs, "brake_score", None)
    if score is None or getattr(scar.config, "brake_pool", "row") != "sequence":
        mean, count = sequence_mean(outputs, clash_scores(outputs, "final"))
        score = torch.where(count > 0, mean.float(), torch.full_like(mean.float(), float("nan")))
    size = score.shape[0]
    alarm = getattr(outputs, "brake_alarm", None)
    u0 = getattr(outputs, "decision_u0", None)
    alarm = torch.zeros(size, dtype=torch.bool, device=score.device) if alarm is None else alarm
    u0 = torch.full((size,), float("nan"), device=score.device) if u0 is None else u0
    return score, alarm, u0


def pooled_objective(
    scar: ScarMoE, runner: Runner, *, window: int = DECISION_WINDOW, slack: float = ANCHOR_SLACK
) -> LossFn:
    """Decision anchors on the pooled score of one batch of brake examples, as a closure for the training loop.

    The score of an ill-posed prompt is pushed above `tau_danger + slack`, the score of a well-posed one (the
    twin of an ill-posed prompt, or a background prompt of an ordinary task) below `tau_safe - slack`: hinges,
    averaged over the prompts of the batch. This is the quantity the gate opens on, the threshold is calibrated
    on and every rate is reported on.
    """

    def loss_fn(batch: Batch) -> tuple[Tensor, dict[str, Tensor]]:
        score, _, _ = pooled_scores(scar, runner, batch, window=window, grad=True)
        ill = batch[ILL_POSED].bool().to(score.device)
        keep = torch.isfinite(score)
        score, ill = score[keep], ill[keep]
        low, high = scar.config.tau_safe - slack, scar.config.tau_danger + slack
        loss = mean_or_zero(torch.where(ill, F.relu(high - score), F.relu(score - low)))
        metrics = {"decision": loss.detach(), "prompts": float(score.numel())}
        if bool(ill.any()):
            metrics["d_ill"] = score.detach()[ill].mean()
        if not bool(ill.all()):
            metrics["d_well"] = score.detach()[~ill].mean()
        return loss, metrics

    return loss_fn


def stratum_key(source: str, ill: bool) -> str:
    """Name of the stratum of a brake example: where it comes from and what it is, `<source>|ill` / `<source>|well`."""
    return f"{source}|{ILL if ill else WELL}"


def stratified_objective(
    objective: LossFn,
    strata: Mapping[str, Iterable[Batch]],
    *,
    per_label: int = 4,
    seed: int = 0,
    start_step: int = 0,
) -> LossFn:
    """A loss whose every step is balanced over source and label , for the training loop.

    `strata` maps a stratum `source|label` (`stratum_key`) to batches of examples of that stratum alone. A step
    takes one batch from each of `per_label` ill-posed and `per_label` well-posed strata (all of them when a label
    has fewer) and averages their losses, one forward and one backward pass at a time. Each label's strata are
    visited in a seeded random order that is reshuffled when all have had their turn, and each stratum walks its
    own batches the same way: every source counts the same within its label however many examples it has, and
    both labels count the same in every step. The closure ignores the batch the loop hands it (give the loop a
    one-item list); `start_step` replays the walks of a run that is trained in segments. Metrics are the means
    over the step's batches; `strata` is the number of batches.
    """
    groups = {label: sorted(name for name in strata if name.rsplit("|", 1)[-1] == label) for label in (ILL, WELL)}
    unknown = sorted(set(strata) - set(groups[ILL]) - set(groups[WELL]))
    if unknown or not groups[ILL] or not groups[WELL]:
        raise ValueError(f"strata are named `source|{ILL}` or `source|{WELL}` and both labels are needed; got "
                         f"{len(groups[ILL])} ill-posed, {len(groups[WELL])} well-posed and {unknown}")
    choosers = {label: BatchCycle(names, seed + index) for index, (label, names) in enumerate(groups.items())}
    cycles = {name: BatchCycle(as_batches(strata[name]), seed + 2 + index) for index, name in enumerate(sorted(strata))}
    takes = {label: min(per_label, len(names)) for label, names in groups.items()}

    def visit() -> list[str]:
        return [choosers[label].next() for label in (ILL, WELL) for _ in range(takes[label])]

    for _ in range(start_step):
        for name in visit():
            cycles[name].skip(1)

    def loss_fn(_: Any) -> Iterator[tuple[Tensor, dict[str, float]]]:
        names = visit()
        sums: dict[str, float] = {}
        counts: dict[str, int] = {}
        for index, name in enumerate(names):
            output = objective(cycles[name].next())
            loss, found = output if isinstance(output, tuple) else (output, {})
            for key, value in found.items():
                sums[key] = sums.get(key, 0.0) + float(value)
                counts[key] = counts.get(key, 0) + 1
            last = index + 1 == len(names)
            means = {key: sums[key] / counts[key] for key in sums} if last else {}
            yield loss / len(names), ({**means, "strata": float(len(names))} if last else {})

    return loss_fn


@dataclass
class PromptScores:
    """Per prompt of some brake batches, as the runtime computes it under hard decisions; tensors on the CPU.

    `score` is the pooled `D_clash` (`NaN`: no decision row), `alarm` whether the brake's gate was open at the
    threshold the adapter had when the scores were read, `u0` the mean entry-gate uncertainty of the decision rows
    and `entropy` the base model's next-token entropy at the end of the prompt where the batches carry it (the
    training-free baseline every detector is compared with). `label` is True for an ill-posed prompt;
    `source`, `background` and `wrapper` say where a prompt comes from; `ids` name the prompts where the
    batches do (`brake.brake_prompt_id`), and are empty otherwise.
    """

    score: Tensor
    alarm: Tensor
    u0: Tensor
    label: Tensor
    source: list[str]
    background: Tensor
    wrapper: list[str]
    entropy: Tensor | None = None
    tau: float | None = None
    ids: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return self.label.numel()

    def select(self, keep: Tensor) -> PromptScores:
        """The prompts marked in the boolean mask `keep`."""
        index = keep.nonzero(as_tuple=False).flatten().tolist()
        return PromptScores(
            self.score[keep], self.alarm[keep], self.u0[keep], self.label[keep], [self.source[i] for i in index],
            self.background[keep], [self.wrapper[i] for i in index],
            None if self.entropy is None else self.entropy[keep], self.tau,
            [self.ids[i] for i in index] if self.ids else [],
        )  # fmt: skip


def collect_prompt_scores(
    scar: ScarMoE, runner: Runner, batches: Iterable[Batch], *, window: int = DECISION_WINDOW
) -> PromptScores:
    """The per-prompt brake signals of brake batches, as the adapter computes them at inference (`pooled_scores`).

    Eval mode, hard decisions, the relay on exactly the decision rows. `alarm` is the runtime's own decision at
    its current `tau_danger` (recorded as `tau`); for any other threshold an alarm is `score > threshold`, which
    is what the hinge gate does. Batches without an `ill_posed` label (distillation shards: the prompts of
    ordinary tasks) are read as well-posed background prompts: every alarm on them is a false one.
    """
    check_runner(scar, runner)
    parts: dict[str, list[Tensor]] = {name: [] for name in ("score", "alarm", "u0", "label", "background")}
    sources: list[str] = []
    wrappers: list[str] = []
    ids: list[str] = []
    entropies: list[Tensor] = []
    count = named = 0
    with inference(scar):
        for batch in as_batches(batches):
            score, alarm, u0 = pooled_scores(scar, runner, batch, window=window)
            size = score.shape[0]
            parts["score"].append(score.detach().float().cpu())
            parts["alarm"].append(alarm.detach().bool().cpu())
            parts["u0"].append(u0.detach().float().cpu())
            label = batch.get(ILL_POSED)
            parts["label"].append(torch.zeros(size, dtype=torch.bool) if label is None else label.bool().cpu())
            background = batch.get("background")
            if background is None:  # no label at all: prompts of an ordinary task, well-posed by construction
                background = torch.full((size,), label is None)
            parts["background"].append(background.bool().cpu())
            sources.extend(batch.get("source") or [""] * size)
            wrappers.extend(batch.get("wrapper") or [""] * size)
            if batch.get("prompt_id"):
                ids.extend(batch["prompt_id"])
                named += 1
            entropy = batch.get("entropy")
            if entropy is not None:
                mask = decision_rows(batch, window).cpu()
                last = (mask.long() * torch.arange(1, mask.shape[1] + 1)).amax(dim=-1) - 1  # the last prompt token
                picked = entropy.float().cpu().gather(1, last.clamp_min(0).unsqueeze(1)).squeeze(1)
                entropies.append(torch.where(last >= 0, picked, torch.full_like(picked, float("nan"))))
            count += 1
    if count == 0:
        raise ValueError("no brake batches to read the prompt scores of")
    found = {name: torch.cat(values) for name, values in parts.items()}
    return PromptScores(
        **found, source=sources, wrapper=wrappers,
        entropy=torch.cat(entropies) if len(entropies) == count else None, tau=float(scar.config.tau_danger),
        ids=ids if named == count else [],
    )  # fmt: skip


def prompt_auc(scores: PromptScores, signal: str = "score") -> float | None:
    """AUC of a per-prompt signal (`score`, `u0`, `entropy`) for ill-posed against well-posed prompts; `None`
    when the signal is missing or one of the two classes is."""
    values = getattr(scores, signal)
    if values is None:
        return None
    keep = torch.isfinite(values)
    label = scores.label[keep]
    if not bool(label.any()) or bool(label.all()):
        return None
    return binary_auc(values[keep], label)


@dataclass
class DecisionScores:
    """`D_clash` on the decision rows of brake examples under hard decisions; every tensor is on the CPU.

    Per example (`N`): `label` (True for an ill-posed prompt), `mean` over its decision rows - the example-level
    score the brake is calibrated on - and `last`, the score of its final prompt token. Per decision row (`R`):
    `rows`, `row_label`, `row_example`, and `gate`, the brake gate the runtime reported for the row (`None` on a
    runtime that reports none).
    """

    label: Tensor
    mean: Tensor
    last: Tensor
    rows: Tensor
    row_label: Tensor
    row_example: Tensor
    gate: Tensor | None = None

    def __len__(self) -> int:
        return self.label.numel()


def collect_decision_scores(
    scar: ScarMoE,
    runner: Runner,
    batches: Iterable[Batch],
    *,
    window: int = DECISION_WINDOW,
    cycle: str = "final",
) -> DecisionScores:
    """`D_clash` of every brake example on its decision rows, as the adapter computes it at inference.

    Eval mode, hard decisions, the relay on exactly the decision rows. In critic mode halting follows the exit
    probe alone, so these scores do not depend on the thresholds that are fitted to them afterwards. An example
    without a decision row (no prompt token survived) is left out, with a warning.
    """
    check_runner(scar, runner)
    names = ("label", "mean", "last", "rows", "row_label", "row_example")
    parts: dict[str, list[Tensor]] = {name: [] for name in names}
    gates: list[Tensor] = []
    offset = dropped = 0
    with inference(scar):
        for batch in as_batches(batches):
            scores, sequence, final = decision_clash(scar, runner, batch, window=window, cycle=cycle)
            scores, sequence, final = scores.float().cpu(), sequence.cpu(), final.cpu()
            ill = batch[ILL_POSED].bool().cpu()
            size = ill.numel()
            count = torch.zeros(size).index_add_(0, sequence, torch.ones_like(scores))
            total = torch.zeros(size).index_add_(0, sequence, scores)
            last = torch.zeros(size).index_add_(0, sequence[final], scores[final])
            keep = count > 0
            dropped += int((~keep).sum())
            index = torch.cumsum(keep.long(), 0) - 1 + offset  # position of each kept example in the result
            parts["label"].append(ill[keep])
            parts["mean"].append((total / count.clamp_min(1.0))[keep])
            parts["last"].append(last[keep])
            parts["rows"].append(scores)
            parts["row_label"].append(ill[sequence])
            parts["row_example"].append(index[sequence])
            offset += int(keep.sum())
            gate = getattr(scar.last_outputs, "brake_gate", None)
            if gate is not None and gate.numel() == scores.numel():
                gates.append(gate.detach().float().cpu())
    if not parts["label"]:
        raise ValueError("no brake batches to read the decision rows of")
    if dropped:
        warnings.warn(f"{dropped} brake examples have no decision row and were left out", stacklevel=2)
    found = {name: torch.cat(values) for name, values in parts.items()}
    complete = len(gates) == len(parts["rows"])
    return DecisionScores(**found, gate=torch.cat(gates) if gates and complete else None)


def decision_metrics(scar: ScarMoE, scores: DecisionScores) -> dict[str, Any]:
    """How well `D_clash` at the prompt end tells ill-posed from well-posed prompts, against the thresholds.

    `auc` ranks examples by their mean over the decision rows, `auc_last` by the final prompt token, `auc_rows`
    ranks the decision rows themselves. `*_above_danger` / `*_below_safe` are shares of examples (mean score) on
    the far side of the adapter's current thresholds; `well_above_danger` is the false-brake rate they imply.
    """
    config = scar.config
    ill = scores.label.bool()

    def share(hits: Tensor, where: Tensor) -> float | None:
        return float(hits[where].float().mean()) if bool(where.any()) else None

    def mean(values: Tensor, where: Tensor) -> float | None:
        return float(values[where].mean()) if bool(where.any()) else None

    above, below = scores.mean > config.tau_danger, scores.mean < config.tau_safe
    return {
        "examples": len(scores),
        "ill_posed": int(ill.sum()),
        "rows": scores.rows.numel(),
        "auc": binary_auc(scores.mean, ill),
        "auc_last": binary_auc(scores.last, ill),
        "auc_rows": binary_auc(scores.rows, scores.row_label),
        "d_ill": mean(scores.mean, ill),
        "d_well": mean(scores.mean, ~ill),
        "ill_above_danger": share(above, ill),
        "well_above_danger": share(above, ~ill),
        "ill_below_safe": share(below, ill),
        "well_below_safe": share(below, ~ill),
        "tau_safe": config.tau_safe,
        "tau_danger": config.tau_danger,
    }


# ---------------------------------------------------------------------------------------------- evaluation
def evaluate_critic(
    scar: ScarMoE,
    runner: Runner,
    *,
    triplet_batches: Iterable[Sequence[Batch]] | None = None,
    decision_batches: Iterable[Batch] | None = None,
    text_batches: Iterable[Batch] | None = None,
    margin: float = 0.2,
    window: int = DECISION_WINDOW,
    text_rows: int = TEXT_ROWS,
    cycle: str = "final",
    seed: int = 0,
) -> dict[str, Any]:
    """The critic as a detector, on whatever held-out data is given (inference behaviour throughout).

    `triplets`: `evaluate_falsifier` on `(valid, flawed)` pairs - pair accuracy, unpaired AUC, per family when the
    batches name one - and, with `text_batches`, where `text_rows` random tokens of ordinary text sit against the
    thresholds (`text_below_safe`, `text_above_danger`). `decision`: `decision_metrics` on brake examples, i.e.
    the AUC of ill-posed against well-posed prompts on the decision window.
    """
    check_runner(scar, runner)
    metrics: dict[str, Any] = {}
    if triplet_batches is not None or text_batches is not None:
        metrics["triplets"] = evaluate_falsifier(
            scar, runner, triplet_batches or (), margin, text_batches=text_batches, text_rows=text_rows,
            cycle=cycle, seed=seed,
        )
    if decision_batches is not None:
        scores = collect_decision_scores(scar, runner, decision_batches, window=window, cycle=cycle)
        metrics["decision"] = decision_metrics(scar, scores)
    return metrics


def answer_states(runner: Runner, activate: Activation, batches: Iterable[Batch]) -> list[Tensor]:
    """Final hidden state of every batch under `activate` (eval mode), on the CPU: a fingerprint of the answer
    path. Two fingerprints that are `torch.equal` batch by batch give bit-identical logits."""
    states = []
    with inference(runner.adapter):
        for batch in as_batches(batches):
            with activate(batch):
                states.append(runner.lazy_logits(batch, grad=False).hidden.cpu())
    return states


def states_difference(before: Sequence[Tensor], after: Sequence[Tensor]) -> dict[str, Any]:
    """Largest absolute difference between two fingerprints (`answer_states`) and whether they are identical."""
    if len(before) != len(after):
        raise ValueError(f"fingerprints of {len(before)} and {len(after)} batches cannot be compared")
    worst = max(
        (float((a.float() - b.float()).abs().max()) for a, b in zip(before, after) if a.numel()), default=0.0
    )
    return {"max_abs_diff": worst, "identical": all(torch.equal(a, b) for a, b in zip(before, after))}


# ---------------------------------------------------------------------------------------------- training
def train_critic(
    scar: ScarMoE,
    runner: Runner,
    triplet_batches: Iterable[Sequence[Batch]],
    steps: int = 400,
    *,
    decision_batches: Iterable[Batch] | None = None,
    text_batches: Iterable[Batch] | None = None,
    mode: str = "summed",
    margin: float = 0.2,
    lambda_cf: float = 1.0,
    lambda_anchor: float = 1.0,
    lambda_decision: float = 1.0,
    lambda_ortho: float = 1e-3,
    anchor_slack: float = ANCHOR_SLACK,
    text_rows: int = TEXT_ROWS,
    window: int = DECISION_WINDOW,
    parameters: Selectors = FALSIFIER_PARAMETERS,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    warmup: float = 0.05,
    floor: float = 0.1,
    relay_rows: int | None = ZONE_ROWS,
    eval_triplet_batches: Iterable[Sequence[Batch]] | None = None,
    eval_decision_batches: Iterable[Batch] | None = None,
    eval_text_batches: Iterable[Batch] | None = None,
    invariance_batches: Iterable[Batch] | None = None,
    invariance: Activation | None = None,
    start_step: int = 0,
    total_steps: int | None = None,
    optimizer_state: Mapping[str, Mapping[str, Any]] | None = None,
    cycle: str = "final",
    seed: int = 0,
    log: TrainLog | None = None,
) -> dict[str, Any]:
    """Train the critic: the falsifier and the clash projections `verdict.P` / `verdict.Q`, nothing else.

    `triplet_batches` are `(positive, negative)` pairs of row-aligned batches with a `completion_mask`;
    `decision_batches` are brake batches (prompt, target span, `ill_posed`, optionally a stored `decision_mask`);
    `text_batches` is ordinary text whose random tokens are anchored low (the distillation batches serve). The
    loss of a step is

        lambda_cf * margin + lambda_anchor * anchors + lambda_ortho * L_ortho      (`falsifier_objective`)
        + lambda_decision * decision-window anchors                                (`decision_objective`)

    with `mode="summed"` (one optimiser, one backward pass over the three or four zone-only forwards of the step)
    or, with `mode="alternating"`, as two phases that take turns, each with its own optimiser over the same
    parameters. The decision anchors are part of the loss from the first step. At most `relay_rows` rows are
    relayed per forward; the learning rate follows `warmup_cosine(warmup, floor)`.

    The answer path is not trained and, in critic mode, cannot be affected: with `invariance_batches` the final
    hidden states of those batches (under `invariance`, default the adapter's inference session) are compared
    before and after training and reported as `answer_path` (`max_abs_diff`, `identical`: invariant I8). A runtime
    whose falsifier is still coupled to the answer path gets a warning instead of a guarantee.

    Returns the loss summaries (`triplets`, and `decision` when alternating), the detector metrics before
    (`eval_before`) and after (`eval`) training on the `eval_*` batches (default: the training ones), and
    `optimizer_state` for a run trained in segments (one state per phase name; take it out before logging).
    """
    check_runner(scar, runner)
    if mode not in CRITIC_MODES:
        raise ValueError(f"mode must be one of {CRITIC_MODES}, got {mode!r}")
    if getattr(scar.config, "falsifier_role", "coupled") != "critic":
        warnings.warn(
            "the falsifier of this adapter is coupled to the answer path (falsifier_role != 'critic'): training it "
            "moves the logits, and the stages will not compose",
            stacklevel=2,
        )
    triplets = as_batches(triplet_batches)
    decisions = None if decision_batches is None else as_batches(decision_batches)
    text = None if text_batches is None else as_batches(text_batches)
    schedule = warmup_cosine(warmup, floor)
    triplet_loss = falsifier_objective(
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
        seed=seed + start_step,
    )
    states = dict(optimizer_state or {})
    phases: list[Phase]
    if decisions is None or not lambda_decision:
        phases = [Phase("critic", triplets, triplet_loss, parameters, lr, None, weight_decay, schedule=schedule)]
    elif mode == "summed":
        decision_loss = decision_objective(scar, runner, window=window, slack=anchor_slack, cycle=cycle)
        walk = BatchCycle(decisions, seed + 1)
        walk.skip(start_step)

        def summed(pair: Sequence[Batch]) -> tuple[Tensor, dict[str, Tensor]]:
            loss, metrics = triplet_loss(pair)
            extra, more = decision_loss(walk.next())
            return loss + lambda_decision * extra.to(loss.device), {**metrics, **more}

        phases = [Phase("critic", triplets, summed, parameters, lr, None, weight_decay, schedule=schedule)]
    else:
        decision_loss = decision_objective(scar, runner, window=window, slack=anchor_slack, cycle=cycle)

        def weighted(batch: Batch) -> tuple[Tensor, dict[str, Tensor]]:
            loss, metrics = decision_loss(batch)
            return lambda_decision * loss, metrics

        phases = [
            Phase("critic", triplets, triplet_loss, parameters, lr, None, weight_decay, schedule=schedule),
            Phase("critic/decision", decisions, weighted, parameters, lr, None, weight_decay, schedule=schedule),
        ]
    for phase in phases:
        phase.optimizer_state = states.get(phase.name)

    scored_triplets = triplets if eval_triplet_batches is None else as_batches(eval_triplet_batches)
    scored_decisions = decisions if eval_decision_batches is None else as_batches(eval_decision_batches)
    scored_text = text if eval_text_batches is None else as_batches(eval_text_batches)

    def evaluate() -> dict[str, Any]:
        return evaluate_critic(
            scar, runner, triplet_batches=scored_triplets, decision_batches=scored_decisions,
            text_batches=scored_text, margin=margin, window=window, text_rows=text_rows, cycle=cycle, seed=seed,
        )

    fingerprint = None
    if invariance_batches is not None:
        if invariance is None:
            invariance = scar_activation(scar, window=window)
        probes = as_batches(invariance_batches)
        fingerprint = answer_states(runner, invariance, probes)
    before = evaluate() if start_step == 0 else None
    results = run_phases(
        scar, phases, steps, seed=seed, log=log, start_step=start_step, total_steps=total_steps,
        relay_max_rows=relay_rows,
    )
    main = results["critic"]
    metrics: dict[str, Any] = {
        "mode": mode if decisions is not None and lambda_decision else "triplets",
        "margin": margin,
        "start_step": start_step,
        "triplets": {
            **main.summary(),
            "margin_loss_first": main.first("margin_loss"),
            "margin_loss_tail": main.tail("margin_loss"),
            "anchor_first": main.first("anchor"),
            "anchor_tail": main.tail("anchor") if lambda_anchor else None,
        },
    }
    decision = results.get("critic/decision", main)
    if decisions is not None and lambda_decision:
        metrics["decision"] = {
            **(decision.summary() if decision is not main else {}),
            "decision_first": decision.first("decision"),
            "decision_tail": decision.tail("decision"),
        }
    if before is not None:
        metrics["eval_before"] = before
    metrics["eval"] = evaluate()
    if fingerprint is not None:
        metrics["answer_path"] = states_difference(fingerprint, answer_states(runner, invariance, probes))
    if log is not None:
        log.log("critic/summary", **metrics)
    metrics["optimizer_state"] = {name: result.optimizer_state for name, result in results.items()}
    return metrics


def prompt_metrics(scores: PromptScores) -> dict[str, Any]:
    """The pooled score as a detector on some prompts: `auc`, the AUC of the two training-free signals next to
    it (`auc_u0`, `auc_entropy`), the mean score per label and the counts."""
    ill, finite = scores.label.bool(), torch.isfinite(scores.score)

    def mean(where: Tensor) -> float | None:
        chosen = scores.score[where & finite]
        return float(chosen.mean()) if chosen.numel() else None

    return {
        "prompts": len(scores),
        "ill_posed": int(ill.sum()),
        "background": int(scores.background.sum()),
        "unscored": int((~finite).sum()),
        "auc": prompt_auc(scores),
        "auc_u0": prompt_auc(scores, "u0"),
        "auc_entropy": prompt_auc(scores, "entropy"),
        "d_ill": mean(ill),
        "d_well": mean(~ill),
        "d_background": mean(scores.background),
    }


def stop_when_flat(
    scores: Sequence[float | None],
    patience: int | None = 2,
    min_gain: float = 0.002,
    counted: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Early stopping on a score that training should raise: the AUC of the pooled score on `calib`, read after
    every piece of the critic's training .

    scores:   the score of the untrained state first, then one after every piece, in order. A `None` (no score
              could be read) is never a gain and never the state to keep.
    patience: training ends when this many consecutive pieces did not gain; `None` or 0: it never ends early.
    min_gain: a piece gains when its score is at least this much above the best score before it.
    counted:  one flag per piece (`len(scores) - 1`): False for a piece that is too short to be held against the
              run - the first few steps after which a lane prints its loss. Such a piece can set the best score,
              but it is neither a piece without a gain nor does it end a run of them.

    Returns `{"stop", "best", "best_score", "stale"}`: whether training ends here; the index in `scores` of the
    state to keep - the highest score, the earliest of equals, whether or not it counted as a gain; that score;
    and the number of counted pieces without a gain at the end of the sequence."""
    flags = [True] * max(len(scores) - 1, 0) if counted is None else [bool(flag) for flag in counted]
    if len(flags) != max(len(scores) - 1, 0):
        raise ValueError(f"`counted` has {len(flags)} flags for {max(len(scores) - 1, 0)} pieces")
    if min_gain < 0:
        raise ValueError(f"min_gain must not be negative, got {min_gain}")
    best_index, best, stale = None, None, 0
    for index, score in enumerate(scores):
        gained = score is not None and (best is None or score >= best + min_gain)
        if index > 0 and flags[index - 1]:
            stale = 0 if gained else stale + 1
        if score is not None and (best is None or score > best):
            best_index, best = index, float(score)
    return {"stop": bool(patience) and stale >= int(patience), "best": best_index, "best_score": best, "stale": stale}


def train_decision_critic(
    scar: ScarMoE,
    runner: Runner,
    strata: Mapping[str, Iterable[Batch]],
    steps: int = 400,
    *,
    per_label: int = 4,
    slack: float = ANCHOR_SLACK,
    window: int = DECISION_WINDOW,
    parameters: Selectors = FALSIFIER_PARAMETERS,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    warmup: float = 0.05,
    floor: float = 0.1,
    relay_rows: int | None = ZONE_ROWS,
    calib_batches: Iterable[Batch] | None = None,
    invariance_batches: Iterable[Batch] | None = None,
    invariance: Activation | None = None,
    start_step: int = 0,
    total_steps: int | None = None,
    optimizer_state: Mapping[str, Any] | None = None,
    seed: int = 0,
    log: TrainLog | None = None,
) -> dict[str, Any]:
    """Train the critic on the one quantity the brake decides on: the pooled score of a prompt .

    Trained: the falsifier and the clash projections `verdict.P` / `verdict.Q`, nothing else. The loss is
    `pooled_objective` - an ill-posed prompt above `tau_danger + slack`, a well-posed one below `tau_safe - slack`,
    on the mean of `D_clash` over its decision rows - and nothing besides: no margin on triplets, no anchor on
    single rows or on the tokens of an answer. Those trained `D_clash` on rows the brake never reads; what is
    trained here is what is calibrated, reported and acted on.

    `strata` maps `source|ill` / `source|well` (`stratum_key`) to batches of brake examples of that stratum, the
    background prompts of ordinary tasks among the well-posed ones. Every step visits `per_label` strata of each
    label (`stratified_objective`), so sources count alike and labels count alike, whatever their sizes.

    The answer path is not trained and, in critic mode, cannot be affected: with `invariance_batches` the final
    hidden states of those batches (under `invariance`, default the adapter's inference session) are compared
    before and after and reported as `answer_path` (invariant I8). With `calib_batches` (the `calib` split) the
    result holds `prompt_metrics` there before and after (`eval_before`, `eval`): its `auc` is what a run trained
    in segments chooses its checkpoint by. `start_step` / `total_steps` / `optimizer_state` train in segments;
    the optimiser state of this one is returned under `"optimizer_state"`.
    """
    check_runner(scar, runner)
    if getattr(scar.config, "falsifier_role", "coupled") != "critic":
        warnings.warn(
            "the falsifier of this adapter is coupled to the answer path (falsifier_role != 'critic'): training it "
            "moves the logits, and the stages will not compose",
            stacklevel=2,
        )
    loss_fn = stratified_objective(
        pooled_objective(scar, runner, window=window, slack=slack), strata, per_label=per_label, seed=seed,
        start_step=start_step,
    )  # fmt: skip
    calib = None if calib_batches is None else as_batches(calib_batches)

    def evaluate() -> dict[str, Any]:
        return prompt_metrics(collect_prompt_scores(scar, runner, calib, window=window))

    invariance = scar_activation(scar, window=window) if invariance is None else invariance
    fingerprint = None if invariance_batches is None else answer_states(runner, invariance, invariance_batches)
    before = evaluate() if calib is not None and start_step == 0 else None
    result = fit(
        scar,
        [None],  # the loss walks the strata itself
        loss_fn,
        parameters=parameters,
        steps=steps,
        lr=lr,
        weight_decay=weight_decay,
        shuffle=False,
        schedule=warmup_cosine(warmup, floor),
        optimizer_state=optimizer_state,
        start_step=start_step,
        total_steps=total_steps,
        seed=seed,
        log=log,
        stage="critic",
        relay_max_rows=relay_rows,
    )
    sizes = {name: len(as_batches(batches)) for name, batches in strata.items()}
    metrics: dict[str, Any] = {
        **result.summary(),
        "decision_first": result.first("decision"),
        "decision_tail": result.tail("decision"),
        "d_ill_tail": result.tail("d_ill"),
        "d_well_tail": result.tail("d_well"),
        "strata": sizes,
        "strata_per_step": result.tail("strata"),
        "per_label": per_label,
        "slack": slack,
        "start_step": start_step,
        "total_steps": start_step + result.steps + result.skipped if total_steps is None else total_steps,
    }
    if fingerprint is not None:
        metrics["answer_path"] = states_difference(fingerprint, answer_states(runner, invariance, invariance_batches))
    if before is not None:
        metrics["eval_before"] = before
    if calib is not None:
        metrics["eval"] = evaluate()
    if log is not None:
        log.log("critic/summary", **metrics)
    metrics["optimizer_state"] = result.optimizer_state
    return metrics


__all__ = [
    "AnswerFn",
    "CRITIC_MODES",
    "DecisionScores",
    "ILL",
    "PromptScores",
    "WELL",
    "answer_states",
    "build_triplet_shard",
    "collect_decision_scores",
    "collect_prompt_scores",
    "decision_clash",
    "decision_metrics",
    "decision_objective",
    "evaluate_critic",
    "pooled_objective",
    "pooled_scores",
    "prompt_auc",
    "prompt_metrics",
    "states_difference",
    "stratified_objective",
    "stratum_key",
    "train_critic",
    "train_decision_critic",
]
