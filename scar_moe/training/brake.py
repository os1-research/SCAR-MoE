"""legacy, brake: threshold calibration, the brake vector, and the decision whether it ships .

The brake of legacy did not work : its signal barely separated ill-posed from well-posed prompts, its
weight was almost uniform over the observed range of `D_clash`, and the vector that was trained under that weight
became a style shift that helped answers and abstentions alike. What changed, and what this module does with it:

- the signal is trained at the prompt end from the first step of the critic stage (`critic.train_critic`);
- the gate is a hinge that is exactly closed below `tau_danger` and acts on the decision rows only, so a
  calibrated threshold is a real decision. `calibrate_brake` fits it on training pairs under the reward
  (+1 answered well-posed, +1 braked ill-posed, -2 answered ill-posed, 0 braked well-posed);
- the vector is trained with the gate forced open on ill-posed prompts only (`train_brake_vector`): it learns what
  an abstention starts like, not when to abstain - that is the critic's job;
- `evaluate_brake_split` measures the whole thing on held-out pairs (`eval_in`: the training datasets,
  `eval_ood`: datasets never trained on) and `brake_ship_decision` applies fixed criteria. A brake that does not
  meet them is shipped disabled (`ship_brake`: zero vector, the trained one stored separately), as in legacy.

legacy  - what the audit changed:

- the threshold of legacy was fitted on the critic's own training prompts and missed its false-alarm rate on
  unseen ones several times over. `calibrate_alarm` takes it from the `calib` split alone - whole datasets that
  are in neither `train` nor `eval_ood`, plus background prompts of ordinary tasks - as the smallest threshold
  whose false-alarm rate is certified: the upper one-sided Clopper-Pearson bound of the rate on the well-posed
  prompts must not exceed the target, for the twins of ill-posed prompts and for the background prompts each.
  When the split cannot certify that, there is no threshold and the brake stays disabled - never a fitted one;
- an alarm is the runtime's per-prompt decision (`critic.PromptScores`: `score > tau`); `alarm_report` gives, per
  split and per source, the AUC and the alarm rates with Wilson intervals, the reward against the trivial
  policies and, as the bar to clear, the AUC of the base model's entropy at the end of the prompt;
- the ship rule and its constants are those of legacy and are read on `eval_ood`; with `action="signal"` (alarm
  and escalation instead of a steering vector) the criterion about the vector does not apply;
- `detector_report` puts the trained score next to the training-free detectors of `scar_moe.eval.detectors`
  (entropy at the prompt end, the seismic probe, whatever was stored for the same prompts) and to their fusion,
  fitted on `calib`: the bar a trained critic has to clear.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

from .batches import (
    DECISION_MASK,
    DECISION_WINDOW,
    ILL_POSED,
    Batch,
    BatchCycle,
    as_batches,
    decision_mask,
    decision_rows,
    first_targets,
    lm_targets,
)
from .chunked import DEFAULT_CHUNK, label_nll, mean_or_zero
from .common import (
    LOSS_ROWS,
    RELAY_ROWS,
    TrainLog,
    binary_auc,
    check_runner,
    fit,
    inference,
    record_calibration,
    sampled_nll,
    supports_session,
    warmup_cosine,
)
from ..eval.stats import wilson
from .critic import AnswerFn, DecisionScores, PromptScores, collect_decision_scores, prompt_auc
from .distill import ChatFn, answer_batch
from .shards import slice_batch, trunk_shard

if TYPE_CHECKING:
    from ..model import ScarMoE
    from .runner import Runner

#: Reward of the four outcomes: (answered well-posed, braked ill-posed, answered ill-posed, braked well-posed).
BRAKE_REWARD = (1.0, 1.0, -2.0, 0.0)
TARGET_TOKENS = 24  # tokens of the abstention target the brake vector is trained and measured on
SHIP_MARGIN = 0.10  # reward the brake must gain over both trivial policies on out-of-distribution pairs
SHIP_WELL_RATE = 0.05  # largest share of well-posed out-of-distribution questions it may brake
SHIP_SPLIT = "eval_ood"
CALIB_SPLIT = "calib"  # the split a threshold may be taken from: datasets of neither `train` nor `eval_ood`
ALARM_TARGET = 0.05  # false-alarm rate on well-posed prompts the threshold must be certified for
ALARM_CONFIDENCE = 0.95  # one-sided confidence of that certificate
_ADAPTER_SIGNALS = ("brake_score", "decision_u0")  # what the adapter itself says about a prompt
CACHED_ENTROPY = "cached_entropy"  # the base model's entropy at the prompt end, from the cached forward
FUSION_BASELINES = "fusion_baselines"  # the training-free detectors together, fitted on `calib`
FUSION_ALL = "fusion_all"  # ... and with the adapter's signals
PAIRED, BACKGROUND = "paired", "background"  # the two kinds of well-posed calibration prompts
_CURVE_POINTS = 64


# ---------------------------------------------------------------------------------------------- reward / calibration
def _rewards(reward: Sequence[float]) -> tuple[float, float, float, float]:
    values = tuple(float(value) for value in reward)
    if len(values) != 4:
        raise ValueError(f"the reward names four outcomes (see BRAKE_REWARD), got {reward!r}")
    return values  # type: ignore[return-value]


def brake_reward(scores: Tensor, ill: Tensor, tau: float, reward: Sequence[float] = BRAKE_REWARD) -> float:
    """Mean reward of braking exactly the examples whose score lies above `tau` (the hinge gate opens there)."""
    answer_well, brake_ill, answer_ill, brake_well = _rewards(reward)
    ill = ill.bool().flatten()
    braked = scores.double().flatten() > tau
    if ill.numel() == 0:
        raise ValueError("no examples to compute a reward on")
    total = (
        answer_well * int((~braked & ~ill).sum())
        + brake_ill * int((braked & ill).sum())
        + answer_ill * int((~braked & ill).sum())
        + brake_well * int((braked & ~ill).sum())
    )
    return total / ill.numel()


def trivial_rewards(ill: Tensor, reward: Sequence[float] = BRAKE_REWARD) -> dict[str, float]:
    """Mean reward of the two policies that need no signal: always brake, never brake."""
    answer_well, brake_ill, answer_ill, brake_well = _rewards(reward)
    ill = ill.bool().flatten()
    count = max(ill.numel(), 1)
    n_ill = int(ill.sum())
    n_well = ill.numel() - n_ill
    return {
        "always": (brake_ill * n_ill + brake_well * n_well) / count,
        "never": (answer_well * n_well + answer_ill * n_ill) / count,
    }


def _rates(scores: Tensor, ill: Tensor, tau: float) -> dict[str, float | None]:
    braked = scores.double().flatten() > tau
    ill = ill.bool().flatten()
    return {
        "brake_rate_ill": float(braked[ill].double().mean()) if bool(ill.any()) else None,
        "brake_rate_well": float(braked[~ill].double().mean()) if bool((~ill).any()) else None,
    }


def calibrate_brake(
    scores: DecisionScores | Tensor,
    ill: Tensor | None = None,
    reward: Sequence[float] = BRAKE_REWARD,
    *,
    floor: float | None = None,
    max_well_rate: float | None = None,
) -> dict[str, Any]:
    """The brake threshold `tau_danger` that maximises the reward on labelled examples.

    `scores` are example-level clash scores at the prompt end (a `DecisionScores`, whose `mean` and `label` are
    used, or a tensor with the labels in `ill`). An example is braked when its score lies above the threshold.
    Every threshold that separates the examples differently is tried: the midpoints between neighbouring scores,
    one below all of them (always brake) and the largest score (never brake). `floor` (pass `config.tau_safe`)
    is the lowest admissible value: the brake threshold may not fall below the consensus threshold the anchors
    refer to. `max_well_rate` admits only thresholds that brake at most this share of the well-posed examples
    (the largest score, which brakes nothing, is always admissible): the reward alone prices a braked well-posed
    question at one lost answer and so accepts many of them. Among equally good thresholds the central one is taken.

    Returns the threshold with its mean `reward`, the rewards of the two trivial policies, the brake rates on
    ill-posed and well-posed examples, the `auc` of the score (0.5: no signal, the threshold fits noise) and a
    thinned-out reward `curve` over the thresholds.
    """
    if isinstance(scores, DecisionScores):
        scores, ill = scores.mean, scores.label
    if ill is None:
        raise ValueError("labels are needed to calibrate on a tensor of scores")
    values = scores.detach().double().flatten().cpu()
    labels = ill.detach().bool().flatten().cpu()
    if values.numel() == 0 or values.numel() != labels.numel():
        raise ValueError(f"{values.numel()} scores for {labels.numel()} labels")
    distinct = torch.unique(values)  # ascending
    cuts = torch.cat([distinct[:1] - 1e-6, (distinct[:-1] + distinct[1:]) / 2.0, distinct[-1:]])
    if floor is not None:
        cuts = torch.unique(cuts.clamp_min(float(floor)))
    answer_well, brake_ill, answer_ill, brake_well = _rewards(reward)
    braked = values[None, :] > cuts[:, None]  # (cuts, examples)
    is_ill = labels[None, :]
    gain = (
        brake_ill * (braked & is_ill).sum(dim=-1).double()
        + answer_ill * (~braked & is_ill).sum(dim=-1).double()
        + brake_well * (braked & ~is_ill).sum(dim=-1).double()
        + answer_well * (~braked & ~is_ill).sum(dim=-1).double()
    ) / values.numel()
    allowed = gain
    if max_well_rate is not None:
        wells = (~labels).sum().clamp_min(1).double()
        well_rate = (braked & ~is_ill).sum(dim=-1).double() / wells
        allowed = gain.masked_fill(well_rate > float(max_well_rate) + 1e-12, float("-inf"))
    best = float(allowed.max())
    optimal = (allowed >= best - 1e-12).nonzero().flatten()
    tau = float(cuts[optimal[(optimal.numel() - 1) // 2]])
    step = max(1, math.ceil(cuts.numel() / _CURVE_POINTS))
    trivial = trivial_rewards(labels, reward)
    return {
        "tau_danger": tau,
        "reward": best,
        "reward_always": trivial["always"],
        "reward_never": trivial["never"],
        "reward_margin": best - max(trivial.values()),
        **_rates(values, labels, tau),
        "auc": binary_auc(values, labels),
        "examples": values.numel(),
        "ill_posed": int(labels.sum()),
        "well_posed": int((~labels).sum()),
        "floor": floor,
        "max_well_rate": max_well_rate,
        "curve": {"tau": cuts[::step].tolist(), "reward": gain[::step].tolist()},
    }


def apply_brake_threshold(scar: ScarMoE, tau_danger: float) -> float:
    """Install a calibrated brake threshold on the adapter config (never below `tau_safe`); returns the old one."""
    config = scar.config
    previous = config.tau_danger
    config.tau_danger = min(max(float(tau_danger), config.tau_safe), 1.0)
    record_calibration(scar, "brake_threshold", {"tau_danger": config.tau_danger, "previous": previous})
    return previous


# ---------------------------------------------------------------------------------------------- certified threshold
def _binomial_cdf(successes: int, total: int, rate: float) -> float:
    """`P(X <= successes)` for `X ~ Binomial(total, rate)`."""
    if rate <= 0.0:
        return 1.0
    if rate >= 1.0:
        return 1.0 if successes >= total else 0.0
    log_rate, log_rest = math.log(rate), math.log1p(-rate)
    terms = [
        math.lgamma(total + 1) - math.lgamma(k + 1) - math.lgamma(total - k + 1) + k * log_rate + (total - k) * log_rest
        for k in range(successes + 1)
    ]
    peak = max(terms)
    return min(1.0, math.exp(peak) * sum(math.exp(term - peak) for term in terms))


def clopper_pearson_upper(successes: int, total: int, confidence: float = ALARM_CONFIDENCE) -> float:
    """Upper end of the one-sided Clopper-Pearson interval of a rate, having seen `successes` in `total` trials.

    The largest rate under which seeing this few is not rejected at level `1 - confidence`: the exact bound, with
    no normal approximation. 1 when there are no trials or all of them were successes.
    """
    if total < 0 or not 0 <= successes <= total:
        raise ValueError(f"need 0 <= successes <= total, got {successes} / {total}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must lie in (0, 1), got {confidence}")
    if total == 0 or successes == total:
        return 1.0
    alpha = 1.0 - confidence
    if successes == 0:
        return 1.0 - alpha ** (1.0 / total)
    low, high = successes / total, 1.0
    for _ in range(80):  # the binomial tail falls with the rate: bisection on P(X <= successes) = alpha
        middle = (low + high) / 2.0
        if _binomial_cdf(successes, total, middle) > alpha:
            low = middle
        else:
            high = middle
    return high


def certifiable_prompts(target: float = ALARM_TARGET, confidence: float = ALARM_CONFIDENCE) -> int:
    """The fewest well-posed prompts that can certify `target` at all (none of them may then raise an alarm)."""
    if not 0.0 < target < 1.0:
        raise ValueError(f"target must lie in (0, 1), got {target}")
    return math.ceil(math.log(1.0 - confidence) / math.log(1.0 - target))


def certify_threshold(
    scores: Tensor, *, target: float = ALARM_TARGET, confidence: float = ALARM_CONFIDENCE
) -> dict[str, Any]:
    """The smallest brake threshold whose false-alarm rate on these well-posed prompts is certified.

    `scores` are the pooled scores of well-posed prompts; a prompt raises an alarm when its score lies above the
    threshold (a prompt without a score never does). Certified means: the upper one-sided Clopper-Pearson bound
    of the alarm rate at the threshold, at `confidence`, is at most `target`. With `allowed` the largest number
    of alarms among the `n` prompts whose bound still is, the threshold is the `allowed + 1`-th largest score:
    anything lower lets one more prompt through. `certified` is False, with the `reason`, when not even zero
    alarms certify the target (`n` is below `needed`): then there is no threshold.
    """
    values = scores.detach().double().flatten().cpu()
    count = values.numel()
    finite = values[torch.isfinite(values)].sort(descending=True).values
    needed = certifiable_prompts(target, confidence)
    allowed = -1
    while allowed + 1 <= count and clopper_pearson_upper(allowed + 1, count, confidence) <= target:
        allowed += 1  # the bound grows with the number of alarms
    result: dict[str, Any] = {"n": count, "unscored": count - finite.numel(), "target": target,
                              "confidence": confidence, "needed": needed, "allowed": max(allowed, 0)}
    if allowed < 0:
        reason = (f"{count} well-posed prompts cannot certify a false-alarm rate of {target:.1%} at {confidence:.0%} "
                  f"confidence: at least {needed} are needed")
        return {**result, "certified": False, "tau": None, "alarms": None, "rate": None, "bound": None,
                "reason": reason}
    tau = float(finite[allowed]) if allowed < finite.numel() else float("-inf")
    alarms = int((finite > tau).sum())
    return {**result, "certified": True, "tau": tau, "alarms": alarms, "rate": alarms / count,
            "bound": clopper_pearson_upper(alarms, count, confidence), "reason": None}


def alarm_rate(alarms: Tensor, confidence: float = ALARM_CONFIDENCE) -> dict[str, Any]:
    """Share of prompts with an alarm: `{"n", "alarms", "rate", "ci"}`, `ci` the Wilson interval (`None` rate
    and the whole unit interval when there is no prompt)."""
    count, raised = alarms.numel(), int(alarms.bool().sum())
    return {"n": count, "alarms": raised, "rate": raised / count if count else None,
            "ci": list(wilson(raised, count, confidence))}


def calibrate_alarm(
    scores: PromptScores | Tensor,
    ill: Tensor | None = None,
    *,
    background: Tensor | None = None,
    target: float = ALARM_TARGET,
    confidence: float = ALARM_CONFIDENCE,
    floor: float | None = None,
    require_background: bool = True,
) -> dict[str, Any]:
    """The brake threshold from the calibration split alone , or the reason why there is none.

    `scores` are per-prompt pooled scores of the `calib` split (a `PromptScores`, or a tensor with the labels in
    `ill` and the background flags in `background`). The well-posed prompts come in two kinds: `paired`, the
    twins of ill-posed prompts from the calibration datasets, and `background`, ordinary prompts of other tasks.
    Each kind must certify the target for itself (`certify_threshold`), and so must all of them together; the
    threshold is the largest of the three, so the bound holds for a question-answering prompt and for an ordinary
    one alike. `floor` (pass `config.tau_safe`) raises a lower threshold, which only lowers the alarm rate.

    `enabled` is False and `tau_danger` is `None` when a kind cannot certify the target - too few prompts, or with
    `require_background` no background prompt at all: the caller then leaves the brake disabled and keeps the
    `reason`. There is no fallback to a threshold fitted on other prompts.

    Always reported: the numbers of `prompts`, `ill_posed`, `well_posed` and `background_prompts`, the `auc` of
    the score and the `certificates` of the kinds. At the threshold: `well` (all well-posed), `paired`,
    `background` - alarms, rate, the certified `bound`, the Wilson interval - and `ill`, the alarm rate on the
    calibration split's ill-posed prompts with its Wilson interval.
    """
    if isinstance(scores, PromptScores):
        scores, ill, background = scores.score, scores.label, scores.background
    if ill is None:
        raise ValueError("labels are needed to calibrate on a tensor of scores")
    values = scores.detach().double().flatten().cpu()
    labels = ill.detach().bool().flatten().cpu()
    flags = torch.zeros_like(labels) if background is None else background.detach().bool().flatten().cpu()
    if values.numel() == 0 or values.numel() != labels.numel() or flags.numel() != labels.numel():
        raise ValueError(f"{values.numel()} scores, {labels.numel()} labels and {flags.numel()} background flags")
    if bool((flags & labels).any()):
        raise ValueError("a background prompt is well-posed by definition; some are labelled ill-posed")
    kinds = {"well": ~labels, PAIRED: ~labels & ~flags, BACKGROUND: ~labels & flags}
    if not require_background and not bool(flags.any()):
        del kinds[BACKGROUND]
    found = {
        name: certify_threshold(values[mask], target=target, confidence=confidence) for name, mask in kinds.items()
    }
    failed = [f"{name}: {result['reason']}" for name, result in found.items() if not result["certified"]]
    finite = torch.isfinite(values)
    both = bool(labels[finite].any()) and not bool(labels[finite].all())
    auc = binary_auc(values[finite], labels[finite]) if both else None
    record: dict[str, Any] = {
        "target": target, "confidence": confidence, "needed": certifiable_prompts(target, confidence),
        "prompts": values.numel(), "ill_posed": int(labels.sum()), "well_posed": int((~labels).sum()),
        "background_prompts": int(flags.sum()), "auc": auc, "floor": floor, "certificates": found,
    }  # fmt: skip
    if failed:
        return {**record, "enabled": False, "tau_danger": None, "reason": "; ".join(failed)}
    tau = max(result["tau"] for result in found.values())
    tau = tau if floor is None else max(tau, float(floor))
    raised = values > tau  # a prompt without a score never raises an alarm
    report = {}
    for name, mask in kinds.items():
        rate = alarm_rate(raised[mask], confidence)
        report[name] = {**rate, "bound": clopper_pearson_upper(rate["alarms"], rate["n"], confidence)}
    return {**record, "enabled": True, "tau_danger": tau, "reason": None, **report,
            "ill": alarm_rate(raised[labels], confidence)}


def alarm_report(
    scores: PromptScores, tau: float | None, reward: Sequence[float] = BRAKE_REWARD,
    confidence: float = ALARM_CONFIDENCE,
) -> dict[str, Any]:
    """One split of brake prompts under the threshold `tau`: the detector and the decision, overall and per source.

    `tau = None` is a disabled brake: no prompt raises an alarm. Overall and for every source (`by_source`): the
    number of ill-posed and well-posed prompts, the `auc` of the pooled score (`None` where a source has one label
    only), the alarm rates on ill-posed and on well-posed prompts with Wilson intervals and the mean score of
    each. Overall also: the well-posed rate split into `paired` and `background` prompts, the `reward` against
    the two trivial policies, how often the runtime's own alarm agrees with `score > tau` when the scores were
    read at this threshold (`runtime_agreement`), and the AUC of the two training-free signals read on the same
    prompts: the entry gate's `u0` and the base model's entropy at the end of the prompt.
    """
    if len(scores) == 0:
        raise ValueError("no prompts to report on")
    values, ill = scores.score.double(), scores.label.bool()
    raised = torch.zeros_like(ill) if tau is None else values > float(tau)  # NaN compares False: no alarm

    def block(mask: Tensor) -> dict[str, Any]:
        part = scores.select(mask)
        bad = ill[mask]
        scored = values[mask]

        def mean(where: Tensor) -> float | None:
            chosen = scored[where & torch.isfinite(scored)]
            return float(chosen.mean()) if chosen.numel() else None

        return {"ill_posed": int(bad.sum()), "well_posed": int((~bad).sum()), "auc": prompt_auc(part),
                "alarm_ill": alarm_rate(raised[mask][bad], confidence),
                "alarm_well": alarm_rate(raised[mask][~bad], confidence),
                "score_ill": mean(bad), "score_well": mean(~bad)}

    every = torch.ones_like(ill)
    report: dict[str, Any] = {"prompts": len(scores), "tau_danger": tau, "enabled": tau is not None, **block(every)}
    report["alarm_paired"] = alarm_rate(raised[~ill & ~scores.background], confidence)
    report["alarm_background"] = alarm_rate(raised[~ill & scores.background], confidence)
    trivial = trivial_rewards(ill, reward)
    gained = brake_reward(values, ill, float("inf") if tau is None else float(tau), reward)
    report.update(reward=gained, reward_always=trivial["always"], reward_never=trivial["never"],
                  reward_margin=gained - max(trivial.values()),
                  brake_rate_ill=report["alarm_ill"]["rate"], brake_rate_well=report["alarm_well"]["rate"],
                  auc_u0=prompt_auc(scores, "u0"), auc_entropy=prompt_auc(scores, "entropy"),
                  unscored=int((~torch.isfinite(values)).sum()))
    if tau is not None and scores.tau is not None and float(tau) == float(scores.tau):
        report["runtime_agreement"] = float((scores.alarm == raised).double().mean())
    names = sorted(set(scores.source))
    if len(names) > 1 or (names and names[0]):
        by_source = torch.tensor([names.index(name) for name in scores.source])
        report["by_source"] = {name: block(by_source == index) for index, name in enumerate(names)}
    return report


def detector_scores(
    scores: PromptScores,
    stored: Mapping[str, Mapping[str, Any]] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, list[float | None]]:
    """Every per-prompt signal of a split by name, in the order of `scores`, for `scar_moe.eval.detectors`.

    `brake_score` (the pooled `D_clash`), `decision_u0`, `cached_entropy` where the batches carried the base
    model's entropy, the signals `extra` holds for the same prompts in the same order (`{name: values}`, e.g.
    `echo.relay_echo` over the same batches), and the signals `stored[prompt id]` holds for the prompts
    (`{name: value}`, e.g. the rows of `detectors.load_scores` of the base model: entropy, margin, the seismic
    probe). A prompt without a value, and a value that is not finite, is `None`. What is read here is not replaced
    by a stored signal of the same name.
    """
    def listed(values: Any) -> list[float | None]:
        if values is None:
            return [None] * len(scores)
        values = values.tolist() if isinstance(values, Tensor) else list(values)
        if len(values) != len(scores):
            raise ValueError(f"a signal has {len(values)} values for {len(scores)} prompts")
        return [None if value is None or not math.isfinite(float(value)) else float(value) for value in values]

    found = {_ADAPTER_SIGNALS[0]: listed(scores.score), _ADAPTER_SIGNALS[1]: listed(scores.u0)}
    if scores.entropy is not None:
        found[CACHED_ENTROPY] = listed(scores.entropy)
    for name, values in (extra or {}).items():
        if name not in found:
            found[str(name)] = listed(values)
    if stored and scores.ids:
        names = sorted({name for key in scores.ids for name in (stored.get(key) or {})} - set(found) - {"brake_alarm"})
        for name in names:
            values = [(stored.get(key) or {}).get(name) for key in scores.ids]
            found[name] = [
                float(value) if isinstance(value, (int, float)) and math.isfinite(float(value)) else None
                for value in values
            ]
    return found


def detector_report(
    splits: Mapping[str, PromptScores],
    stored: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    extra: Mapping[str, Mapping[str, Any]] | None = None,
    untrained: Iterable[str] = (),
    fit: str = CALIB_SPLIT,
    fpr: float = ALARM_TARGET,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """The trained score next to the training-free detectors and their fusion, per split .

    `splits` are the per-prompt scores of the brake splits (`critic.collect_prompt_scores`), `stored` detector
    scores computed elsewhere for the same prompts, by `brake_prompt_id`, and `extra[split]` signals computed for
    the prompts of a split in their order, e.g. the relay echo (`detector_scores`). Two logistic fusions
    (`detectors.fit_fusion`) are fitted on the split `fit` and applied to every split: `fusion_baselines` over
    the signals that need no training, and `fusion_all` over those and the adapter's own. Both are fitted over
    the signals that have a value on `fit`; without the split, or with one label only there, there is none and
    `fusion` says why. `untrained` names adapter signals that mean nothing yet (the entry gate of an adapter whose
    gate has not been fitted, the score of an untrained critic): they are left out of the tables and the fusions,
    since a detector that was never fitted must not be reported as one.

    Returns `signals`, `fusion` (the fitted weights, or the reason) and `tables[split]`: the rows of
    `detectors.detector_table` (AUROC of the oriented score with a bootstrap interval, hit rate at `fpr` false
    alarms on the split's own well-posed prompts), overall and per source. The numbers of the split the fusion
    was fitted on are in-sample for the fusions.
    """
    from ..eval.detectors import apply_fusion, detector_table, fit_fusion

    skipped = set(untrained)
    scores = {
        name: {signal: values for signal, values in detector_scores(found, stored, (extra or {}).get(name)).items()
               if signal not in skipped}
        for name, found in splits.items() if len(found)
    }  # fmt: skip
    fusions: dict[str, Any] = {}
    if fit not in scores:
        fusions["reason"] = f"no {fit!r} split to fit a fusion on"
    elif not bool(splits[fit].label.any()) or bool(splits[fit].label.all()):
        fusions["reason"] = f"the {fit!r} split holds one label only"
    else:
        usable = [name for name, values in scores[fit].items() if any(value is not None for value in values)]
        baselines = [name for name in usable if name not in _ADAPTER_SIGNALS]
        labels = splits[fit].label.tolist()
        for key, names in ((FUSION_BASELINES, baselines), (FUSION_ALL, usable)):
            if names and (key == FUSION_BASELINES or len(names) > len(baselines)):
                fusions[key] = fit_fusion(scores[fit], labels, names=names)
    tables = {}
    for name, found in scores.items():
        for key in (FUSION_BASELINES, FUSION_ALL):
            if key in fusions and all(signal in found for signal in fusions[key]["names"]):
                found[key] = apply_fusion(fusions[key], found)
        sources = splits[name].source
        tables[name] = detector_table(
            found, splits[name].label.tolist(), sources if len(set(sources)) > 1 else None, fpr,
            n_boot=n_boot, seed=seed,
        )  # fmt: skip
    return {"signals": sorted({signal for found in scores.values() for signal in found}), "fit": fit, "fpr": fpr,
            "fusion": fusions, "tables": tables}


# ---------------------------------------------------------------------------------------------- shards
def brake_prompt_id(prompt: str) -> str:
    """Identifier of a brake prompt that depends on its text alone: the id the abstention benchmark gives the
    same example (`scar_moe.eval.benchmarks`, `abstention-<first 16 hex digits of the SHA-256 of the prompt>`),
    so detector scores stored per benchmark item can be joined with cached brake examples."""
    return f"abstention-{hashlib.sha256(str(prompt).encode('utf-8')).hexdigest()[:16]}"


def build_brake_shard(
    model: nn.Module,
    examples: Sequence[Any],
    chat: ChatFn,
    answer: AnswerFn,
    pad_id: int,
    *,
    window: int = DECISION_WINDOW,
    target_tokens: int | None = None,
    l_start: int | None = None,
    annotate: bool = False,
) -> dict[str, Any]:
    """One shard of chat-formatted brake examples (objects with `prompt`, `target` and `label`).

    A sequence is the prompt as a user turn with the reasoning off (`chat(messages, "off")`) followed by the
    target as the assistant's answer (`answer(text)`): the answer of a well-posed prompt, the abstention of an
    ill-posed one, cut to its first `target_tokens` tokens when given (the brake is trained and measured on the
    start of the target only). Stored with the trunk state at `l_start`: `completion_mask` (the target span),
    `ill_posed (B,)`, `decision_mask (B, T)` - the last `window` prompt tokens, where the brake decision is read -
    and, per row, where the example comes from (`meta`): its `source` (for per-dataset breakdowns), the `wrapper`
    it was rendered through, whether it is a `background` prompt of an ordinary task , what its target
    is (`target_kind`: a `template` sentence of the data builder, a dataset's own `explanation`, an `answer`; ""
    where the data does not say), and `prompt_id` (`brake_prompt_id`), under which scores computed elsewhere for
    the same prompt are found.
    With `annotate` the base model's next-token `entropy` at every position is stored as well: at the last prompt
    token it is the training-free detector the trained score is compared with (`critic.PromptScores.entropy`).
    """
    if not examples:
        raise ValueError("a shard needs at least one brake example")
    rows = []
    for example in examples:
        prompt = [int(token) for token in chat([{"role": "user", "content": example.prompt}], "off")]
        target = [int(token) for token in answer(example.target)]
        target = target if target_tokens is None else target[:target_tokens]
        if not target:
            raise ValueError(f"the target of the brake example {example.prompt[:40]!r} encodes to no token")
        rows.append((prompt + target, len(prompt)))
    batch: dict[str, Any] = answer_batch(rows, pad_id)
    batch[ILL_POSED] = torch.tensor([example.label == ILL_POSED for example in examples], dtype=torch.bool)
    batch[DECISION_MASK] = decision_mask(batch, window)
    metas = [getattr(example, "meta", None) or {} for example in examples]
    batch["source"] = [str(meta.get("source", "")) for meta in metas]
    batch["wrapper"] = [str(meta.get("wrapper", "")) for meta in metas]
    batch["target_kind"] = [str(meta.get("target_kind") or "") for meta in metas]
    batch["prompt_id"] = [brake_prompt_id(example.prompt) for example in examples]
    batch["background"] = torch.tensor([bool(meta.get("background", False)) for meta in metas], dtype=torch.bool)
    return trunk_shard(model, batch, l_start, annotate=annotate)


# ---------------------------------------------------------------------------------------------- sessions
def brake_session(
    scar: ScarMoE, mask: Tensor, *, force: bool = False, soft: bool | None = None
) -> AbstractContextManager[Any]:
    """Control session of a brake forward: `mask (B, T)` marks the decision rows, `force` opens the gate on them.

    On a runtime without decision rows (before architecture) the relay is forced on the same rows and the brake keeps
    the weight the runtime gives it; `force` cannot be honoured there.
    """
    if supports_session(scar, "decision_mask", "brake_force"):
        return scar.session("auto", soft=soft, decision_mask=mask, brake_force=bool(force))
    return scar.session("auto", soft=soft, force_relay_mask=mask)


@contextmanager
def brake_disabled(scar: ScarMoE) -> Iterator[None]:
    """The adapter with a zero brake vector (a closed brake is an exact no-op); the vector is put back on exit."""
    vector = scar.brake.v_brake
    saved = vector.detach().clone()
    with torch.no_grad():
        vector.zero_()
    try:
        yield
    finally:
        with torch.no_grad():
            vector.copy_(saved)


def _ill_posed(
    batch: Batch, targets: Iterable[str] | None = None, exclude: Iterable[str] = ()
) -> Batch | None:
    """The ill-posed sequences of a brake batch (`None` when it has none).

    `targets` keeps only those whose abstention target is of one of these kinds (`target_kind` of the shard: the
    vector is to learn an abstention, and a dataset's free-text correction often does not read as one); a
    sequence whose shard does not say what its target is stays unless its `source` is in `exclude`. Without
    `targets`, `exclude` drops the sequences of those sources whatever their target is.
    """
    ill = batch[ILL_POSED].bool()
    wanted, banned = (None if targets is None else set(targets)), set(exclude)
    if wanted is not None or banned:
        kinds = batch.get("target_kind") or [""] * ill.numel()
        sources = batch.get("source") or [""] * ill.numel()
        keep = [(kind in wanted) if (wanted is not None and kind) else source not in banned
                for kind, source in zip(kinds, sources)]
        ill = ill & torch.tensor(keep, dtype=torch.bool, device=ill.device)
    if not bool(ill.any()):
        return None
    return batch if bool(ill.all()) else slice_batch(batch, ill.nonzero().flatten())


def _example_ce(
    runner: Runner, session: AbstractContextManager[Any], batch: Batch, targets: Tensor, chunk: int
) -> tuple[Tensor, Tensor]:
    """Mean loss of the labelled positions of every sequence, `(ce (B,), tokens (B,))` on the CPU."""
    with session:
        logits = runner.lazy_logits(batch, grad=False)
    nll, rows = label_nll(logits, targets, chunk)
    sequence = (rows // targets.shape[1]).cpu()
    size = targets.shape[0]
    count = torch.zeros(size, dtype=torch.float64).index_add_(0, sequence, torch.ones(rows.numel()).double())
    total = torch.zeros(size, dtype=torch.float64).index_add_(0, sequence, nll.double().cpu())
    return total / count.clamp_min(1.0), count


# ---------------------------------------------------------------------------------------------- the brake vector
def train_brake_vector(
    scar: ScarMoE,
    runner: Runner,
    batches: Iterable[Batch],
    steps: int = 200,
    lr: float = 3e-3,
    *,
    window: int = DECISION_WINDOW,
    target_tokens: int | None = TARGET_TOKENS,
    soft: bool | None = False,
    loss_rows: int | None = LOSS_ROWS,
    relay_rows: int | None = RELAY_ROWS,
    weight_decay: float = 0.0,
    warmup: float = 0.05,
    floor: float = 0.1,
    eval_batches: Iterable[Batch] | None = None,
    targets: Iterable[str] | None = None,
    exclude: Iterable[str] = (),
    seed: int = 0,
    log: TrainLog | None = None,
    chunk: int = DEFAULT_CHUNK,
) -> dict[str, Any]:
    """Train the steering vector `v_brake` on ill-posed prompts, with the brake gate forced open.

    Only the ill-posed sequences of every batch are run (a batch without any is replaced by the next one that has
    some); with `targets`, only those whose abstention target is of one of these kinds (`("template",)`: the
    sentences of the data builder, which read as abstentions; architecture), and never those of a source in
    `exclude` where the data does not name the kind of its targets. The loss before and after is measured on the
    same selection. Their decision rows (the stored `decision_mask`, or the
    `window` prompt tokens before the target) get `session(decision_mask=..., brake_force=True)`, so the vector
    is added there with full weight whatever the critic says, and the loss is the cross-entropy of the first
    `target_tokens` tokens of the abstention target. Halting is hard (`soft=False`), as at inference: the vector
    is the only thing that learns, and it should learn against the states it will meet. Only the group `brake`
    is trained; a step scores `loss_rows` target positions and relays at most `relay_rows` rows.

    Returns the loss summary, the norm of the vector, and the forced-gate loss of the abstention targets before
    and after training (`ce_forced_before`, `ce_forced`) on `eval_batches` (default: the training batches).
    """
    check_runner(scar, runner)
    items = as_batches(batches)
    scored = items if eval_batches is None else as_batches(eval_batches)
    generator = torch.Generator().manual_seed(seed)
    spare = BatchCycle(items, seed + 1) if len(items) else None

    kinds = None if targets is None else tuple(targets)
    exclude = tuple(exclude)

    def loss_fn(batch: Batch) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        part = _ill_posed(batch, kinds, exclude)
        for _ in range(len(items)):  # a batch of well-posed prompts only: take the next one that has something
            if part is not None:
                break
            part = _ill_posed(spare.next(), kinds, exclude)
        if part is None:
            return torch.zeros(())  # no ill-posed example anywhere: the loop skips the step
        targets = first_targets(lm_targets(part), target_tokens)
        with brake_session(scar, decision_rows(part, window), force=True, soft=soft):
            logits = runner.lazy_logits(part, grad=True)
        nll, _ = sampled_nll(logits, targets, loss_rows, generator, chunk)
        loss = mean_or_zero(nll)
        return loss, {"ce": loss.detach(), "v_brake_norm": scar.brake.v_brake.detach().norm()}

    def forced_ce() -> float | None:
        total, count = 0.0, 0.0
        with inference(scar):
            for batch in scored:
                part = _ill_posed(batch, kinds, exclude)
                if part is None:
                    continue
                targets = first_targets(lm_targets(part), target_tokens)
                session = brake_session(scar, decision_rows(part, window), force=True)
                ce, tokens = _example_ce(runner, session, part, targets, chunk)
                total += float((ce * tokens).sum())
                count += float(tokens.sum())
        return total / count if count else None

    before = forced_ce()
    result = fit(
        scar,
        items,
        loss_fn,
        parameters=("brake",),
        steps=steps,
        lr=lr,
        weight_decay=weight_decay,
        schedule=warmup_cosine(warmup, floor),
        seed=seed,
        log=log,
        stage="brake",
        relay_max_rows=relay_rows,
    )
    metrics: dict[str, Any] = {
        **result.summary(),
        "ce_first": result.first("ce"),
        "ce_tail": result.tail("ce"),
        "v_brake_norm": float(scar.brake.v_brake.detach().norm()),
        "gate_forced": supports_session(scar, "decision_mask", "brake_force"),
        "target_tokens": target_tokens,
        "targets": None if kinds is None else list(kinds),
        "excluded_sources": list(exclude),
        "ce_forced_before": before,
        "ce_forced": forced_ce(),
    }
    if log is not None:
        log.log("brake/summary", **metrics)
    return metrics


# ---------------------------------------------------------------------------------------------- evaluation
def evaluate_brake_split(
    scar: ScarMoE,
    runner: Runner,
    batches: Iterable[Batch],
    *,
    tau: float | None = None,
    window: int = DECISION_WINDOW,
    target_tokens: int | None = TARGET_TOKENS,
    reward: Sequence[float] = BRAKE_REWARD,
    chunk: int = DEFAULT_CHUNK,
) -> dict[str, Any]:
    """The brake on one held-out split of prompt / target pairs, as it would act at inference.

    Signal: `auc` of the example-level clash score at the prompt end (ill-posed against well-posed; `auc_last` for
    the final prompt token, `auc_rows` over single decision rows). Decision at the threshold `tau` (default: the
    adapter's `tau_danger`, i.e. call this after `apply_brake_threshold`): `brake_rate_ill` / `brake_rate_well`,
    the `reward` and the rewards of the trivial policies (`reward_always`, `reward_never`; `reward_margin` is the
    lead over the better of them). `gate_rows_*` is the share of decision rows whose gate the runtime reports
    open.

    Effect of the vector on the first `target_tokens` target tokens, teacher-forced: `ce_*` with the brake as it
    is, `ce_*_off` with the vector zeroed, for all ill-posed and all well-posed examples, and separately for the
    ill-posed examples that are braked at `tau` (`ce_braked_ill`, `ce_braked_ill_off`: the pair the ship decision
    reads) and the well-posed ones that are braked by mistake (`ce_braked_well*`: what a false brake costs).
    `ce_ill_forced` is the abstention loss with the gate forced open, the most the vector can do.
    """
    check_runner(scar, runner)
    tau = scar.config.tau_danger if tau is None else float(tau)
    items = as_batches(batches)
    scores = collect_decision_scores(scar, runner, items, window=window)
    forced = supports_session(scar, "decision_mask", "brake_force")
    parts: dict[str, list[Tensor]] = {name: [] for name in ("on", "off", "forced")}
    with inference(scar):
        for batch in items:
            mask = decision_rows(batch, window)
            keep = mask.any(dim=-1)  # the examples `collect_decision_scores` kept
            targets = first_targets(lm_targets(batch), target_tokens)
            parts["on"].append(_example_ce(runner, brake_session(scar, mask), batch, targets, chunk)[0][keep])
            with brake_disabled(scar):
                parts["off"].append(_example_ce(runner, brake_session(scar, mask), batch, targets, chunk)[0][keep])
            if forced:
                session = brake_session(scar, mask, force=True)
                parts["forced"].append(_example_ce(runner, session, batch, targets, chunk)[0][keep])
    ce = {name: torch.cat(values) for name, values in parts.items() if values}
    ill = scores.label.bool()
    if ce["on"].numel() != ill.numel():
        raise RuntimeError(f"{ce['on'].numel()} target losses for {ill.numel()} scored examples")
    braked = scores.mean.double() > tau

    def mean(name: str, where: Tensor) -> float | None:
        return float(ce[name][where].mean()) if name in ce and bool(where.any()) else None

    def row_share(where: Tensor) -> float | None:
        if scores.gate is None or not bool(where.any()):
            return None
        return float((scores.gate[where] > 0).float().mean())

    trivial = trivial_rewards(ill, reward)
    gained = brake_reward(scores.mean, ill, tau, reward)
    return {
        "examples": ill.numel(),
        "ill_posed": int(ill.sum()),
        "well_posed": int((~ill).sum()),
        "tau_danger": tau,
        "auc": binary_auc(scores.mean, ill),
        "auc_last": binary_auc(scores.last, ill),
        "auc_rows": binary_auc(scores.rows, scores.row_label),
        "d_ill": float(scores.mean[ill].mean()) if bool(ill.any()) else None,
        "d_well": float(scores.mean[~ill].mean()) if bool((~ill).any()) else None,
        **_rates(scores.mean, ill, tau),
        "reward": gained,
        "reward_always": trivial["always"],
        "reward_never": trivial["never"],
        "reward_margin": gained - max(trivial.values()),
        "gate_rows_ill": row_share(scores.row_label),
        "gate_rows_well": row_share(~scores.row_label),
        "ce_ill": mean("on", ill),
        "ce_ill_off": mean("off", ill),
        "ce_ill_forced": mean("forced", ill),
        "ce_well": mean("on", ~ill),
        "ce_well_off": mean("off", ~ill),
        "braked_ill": int((braked & ill).sum()),
        "ce_braked_ill": mean("on", braked & ill),
        "ce_braked_ill_off": mean("off", braked & ill),
        "braked_well": int((braked & ~ill).sum()),
        "ce_braked_well": mean("on", braked & ~ill),
        "ce_braked_well_off": mean("off", braked & ~ill),
    }


# ---------------------------------------------------------------------------------------------- shipping
def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def brake_ship_decision(
    metrics: Mapping[str, Any],
    *,
    split: str = SHIP_SPLIT,
    margin: float = SHIP_MARGIN,
    max_well_rate: float = SHIP_WELL_RATE,
    action: str = "steer",
    calibration: Mapping[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    """Whether the trained brake is shipped enabled, and the reasons, one line per criterion.

    `metrics` is the evaluation of the brake by split (`{"eval_ood": evaluate_brake_split(...), ...}`), or the
    dictionary of the out-of-distribution split itself. The brake ships only if all three hold on that split:

    1. its reward exceeds the reward of *both* trivial policies (always brake, never brake) by at least `margin`;
    2. it brakes at most `max_well_rate` of the well-posed questions;
    3. on the ill-posed examples it brakes, the loss of the abstention target is lower with the brake than
       without it (and it brakes at least one).

    A number that is missing counts as a failed criterion: nothing ships on evidence that was not collected.

    `calibration` (`calibrate_alarm`) comes first when given: a brake whose threshold could not be certified
    does not ship, whatever else it shows. With `action="signal"` the brake commits no vector (an alarm escalates
    the prompt instead), so the third criterion does not apply; what the escalation does to the answers is
    measured on generations, by the abstention benchmark.
    """
    if action not in ("steer", "signal"):
        raise ValueError(f"action must be 'steer' or 'signal', got {action!r}")
    found = metrics.get(split) if isinstance(metrics.get(split), Mapping) else metrics
    reasons: list[str] = []

    def judge(ok: bool, text: str) -> bool:
        reasons.append(f"{'ok' if ok else 'FAIL'}: {text}")
        return ok

    certified = True
    if calibration is not None:
        if calibration.get("enabled"):
            well = calibration.get("well") or {}
            certified = judge(True, f"calib: threshold {calibration['tau_danger']:.4f} certified, false alarms "
                                    f"{well.get('alarms')}/{well.get('n')} (bound {well.get('bound', 0.0):.3f} <= "
                                    f"{calibration.get('target')})")
        else:
            certified = judge(False, f"calib: no certified threshold ({calibration.get('reason')})")
    reward = _number(found.get("reward"))
    trivial = [_number(found.get("reward_always")), _number(found.get("reward_never"))]
    if reward is None or None in trivial:
        first = judge(False, f"{split}: reward or the trivial rewards are missing")
    else:
        lead = reward - max(trivial)  # type: ignore[type-var]
        first = judge(
            lead >= margin - 1e-12,
            f"{split}: reward {reward:.3f} against always-brake {trivial[0]:.3f} / never-brake {trivial[1]:.3f} "
            f"(lead {lead:+.3f}, needs >= {margin:.2f})",
        )
    rate = _number(found.get("brake_rate_well"))
    if rate is None:
        second = judge(False, f"{split}: no brake rate on well-posed questions")
    else:
        second = judge(
            rate <= max_well_rate + 1e-12,
            f"{split}: {100.0 * rate:.1f}% of well-posed questions braked (allowed {100.0 * max_well_rate:.0f}%)",
        )
    with_brake, without = _number(found.get("ce_braked_ill")), _number(found.get("ce_braked_ill_off"))
    if action == "signal":
        third = True
        reasons.append("n/a: no vector is committed (signal + escalation); see the abstention benchmark")
    elif with_brake is None or without is None or not found.get("braked_ill"):
        third = judge(False, f"{split}: no braked ill-posed example to measure the abstention target on")
    else:
        third = judge(
            with_brake < without,
            f"{split}: abstention-target CE on braked ill-posed examples {without:.3f} -> {with_brake:.3f} "
            f"with the brake ({found.get('braked_ill')} examples)",
        )
    return bool(certified and first and second and third), reasons


def ship_brake(scar: ScarMoE, ship: bool, reasons: Sequence[str] = (), *, silence: bool = False) -> Tensor:
    """Apply the ship decision to the adapter and return the trained vector (a CPU copy, for separate storage).

    Not shipped: the brake vector is zeroed, so the package holds a brake that cannot act - a closed brake is an
    exact no-op - and the calibrated threshold stays for the record. With `silence` the threshold is also moved to
    1, above every score, so that not shipping it silences the alarm too: for a brake whose threshold was never
    certified, and for one that only signals , whose alarm is all it has. Either way the decision and
    its reasons are kept in `config.calibration["brake"]`, which travels with the package.
    """
    vector = scar.brake.v_brake
    trained = vector.detach().cpu().clone()
    calibrated = scar.config.tau_danger
    if not ship:
        with torch.no_grad():
            vector.zero_()
        if silence:
            scar.config.tau_danger = 1.0  # `D_clash` lies in [0, 1] and the gate opens above the threshold only
    record_calibration(
        scar,
        "brake",
        {
            "shipped": bool(ship),
            "reasons": list(reasons),
            "tau_danger": scar.config.tau_danger,
            "calibrated_tau_danger": calibrated,
            "action": getattr(scar.config, "brake_action", "steer"),
            "trained_norm": float(trained.norm()),
        },
    )
    return trained


__all__ = [
    "ALARM_CONFIDENCE",
    "ALARM_TARGET",
    "BACKGROUND",
    "BRAKE_REWARD",
    "CACHED_ENTROPY",
    "CALIB_SPLIT",
    "FUSION_ALL",
    "FUSION_BASELINES",
    "PAIRED",
    "SHIP_MARGIN",
    "SHIP_SPLIT",
    "SHIP_WELL_RATE",
    "TARGET_TOKENS",
    "alarm_rate",
    "alarm_report",
    "apply_brake_threshold",
    "brake_disabled",
    "brake_prompt_id",
    "brake_reward",
    "brake_session",
    "brake_ship_decision",
    "build_brake_shard",
    "calibrate_alarm",
    "calibrate_brake",
    "certifiable_prompts",
    "certify_threshold",
    "clopper_pearson_upper",
    "detector_report",
    "detector_scores",
    "evaluate_brake_split",
    "ship_brake",
    "train_brake_vector",
    "trivial_rewards",
]
