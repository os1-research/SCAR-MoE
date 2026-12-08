"""Escalation: answer directly unless a detector raises an alarm, and what such routing can buy.

- `EscalatingSystem(system, alarm, escalate, high_tokens)` is a `System`. `generate` asks `alarm(prompts)` once,
  answers the quiet prompts as `system` does, and re-renders the alarmed ones at a higher reasoning effort
  (`escalate`), lets the model reason (`high_tokens` on top of the answer budget) and returns only the answer
  that follows the reasoning. What happened to every prompt is in `last_generation` (`escalated`, `think_tokens`,
  `new_tokens`, `truncated`, `alarm`), which `benchmarks.run` copies into the results.
- `effort_swap(tok)` builds `escalate`: it turns the token ids of a prompt rendered at one effort into the ids of
  the same conversation at another effort, without the messages.
- `adapter_alarm(system, adapter)` and `threshold_alarm(signals, name, threshold)` build `alarm`.
- `routing_curve(direct, high, signal)`: from stored results of the direct track and of the same items at effort
  high, the accuracy and the cost of answering the items with the highest signal at effort high, with the area
  under that curve against random and oracle routing.

Why the effort swap is more than a suffix swap, and how it is kept honest
    The chat template writes the effort in two places: as a system turn at the very start
    (`Reasoning effort is set to off.`) and in the generation prompt at the end (`<think></think>` for off,
    `<think>` otherwise). Replacing the end alone would give a prompt that no template produces. `effort_swap`
    therefore learns both ends from the tokenizer itself: it renders probe conversations at both efforts with
    `chat_ids`, takes the head and the tail that all renderings of an effort share, and checks that swapping them
    turns every probe's source rendering into exactly its target rendering; if not, it raises when it is built.
    Conversations with earlier assistant turns are checked separately (`HISTORY_PROBES`): if the template renders
    them alike at both efforts they may be swapped, otherwise a prompt that contains an assistant turn is refused.
    When it is called it never guesses: a prompt that does not start with the source head or end with the source
    tail raises `ValueError`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from .chat import IM_START, THINK_OPEN, chat_ids, control_id, split_ids

__all__ = ["EscalatingSystem", "adapter_alarm", "effort_swap", "routing_curve", "threshold_alarm"]

# Conversations the effort swap is derived from and verified on. They differ in their first and last tokens (so
# that nothing of a user turn is mistaken for template), in length, and one has a system message.
PROBES: tuple[tuple[dict[str, str], ...], ...] = (
    ({"role": "user", "content": "What is 17 + 4?"},),
    ({"role": "user", "content": "Name a river.\n\nAnswer with one word: Yes or No."},),
    ({"role": "system", "content": "Be brief."}, {"role": "user", "content": "Is water wet"}),
)
# Conversations with earlier assistant turns (with and without stored reasoning): swapped only if these verify.
HISTORY_PROBES: tuple[tuple[dict[str, str], ...], ...] = (
    (
        {"role": "user", "content": "Is 7 prime?"},
        {"role": "assistant", "content": "Yes."},
        {"role": "user", "content": "And 9"},
    ),
    (
        {"role": "user", "content": "Add 2 and 3."},
        {"role": "assistant", "content": "5", "reasoning_content": "2 + 3 = 5"},
        {"role": "user", "content": "Double it!"},
    ),
)


def _common_prefix(sequences: Sequence[Sequence[int]]) -> list[int]:
    head: list[int] = []
    for column in zip(*sequences):
        if len(set(column)) != 1:
            break
        head.append(column[0])
    return head


def _contains(sequence: Sequence[int], part: Sequence[int]) -> bool:
    size = len(part)
    return size > 0 and any(
        list(sequence[start : start + size]) == list(part) for start in range(len(sequence) - size + 1)
    )


class EffortSwap:
    """Callable `prompt ids -> prompt ids` between two reasoning efforts; see `effort_swap`.

    `head_source` / `head_target` and `tail_source` / `tail_target` are the token runs that are exchanged;
    `handles_history` says whether prompts with earlier assistant turns were verified and are accepted.
    """

    def __init__(
        self,
        tok: Any,
        source: str = "off",
        target: str = "high",
        probes: Sequence[Any] = PROBES,
        history_probes: Sequence[Any] = HISTORY_PROBES,
    ) -> None:
        if source == target:
            raise ValueError("source and target effort are the same")
        if len(probes) < 2:
            raise ValueError("the effort swap needs at least two probe conversations")
        self.source, self.target = source, target

        def render(probe: Any, effort: str) -> list[int]:
            return chat_ids(tok, [dict(message) for message in probe], effort)

        before = [render(probe, source) for probe in probes]
        after = [render(probe, target) for probe in probes]
        self.head_source, self.head_target = _common_prefix(before), _common_prefix(after)
        self.tail_source = _common_prefix([ids[::-1] for ids in before])[::-1]
        self.tail_target = _common_prefix([ids[::-1] for ids in after])[::-1]
        if not (self.head_source and self.head_target and self.tail_source and self.tail_target):
            raise RuntimeError(
                f"the chat template has no fixed head and tail for efforts {source!r} and {target!r}: "
                "an id-level effort swap is not possible with this tokenizer"
            )
        # the header of an assistant turn as the generation prompt writes it: from the last <|im_start|> to <think>
        start, think = control_id(tok, IM_START), control_id(tok, THINK_OPEN)
        tail = self.tail_target
        opening = len(tail) - 1 - tail[::-1].index(start) if start in tail else -1
        if opening < 0 or think not in tail[opening:]:
            raise RuntimeError("the generation prompt is not of the form `<|im_start|>assistant ... <think>`")
        self.assistant_header = tail[opening : tail.index(think, opening)]
        self.handles_history = True  # while the probes are checked, nothing is refused for its content
        for probe, rendered, wanted in zip(probes, before, after):
            if self._swap(rendered, f"probe {list(probe)!r}") != wanted:
                raise RuntimeError(
                    f"swapping head and tail does not turn the {source!r} rendering of {list(probe)!r} into its "
                    f"{target!r} rendering: the template differs between the efforts in more than its two ends"
                )
        try:
            self.handles_history = all(
                self._swap(render(probe, source), "history probe") == render(probe, target) for probe in history_probes
            )
        except Exception:  # noqa: BLE001 - a tokenizer that cannot render such a conversation cannot have it swapped
            self.handles_history = False

    def _swap(self, prompt: Sequence[int], what: str) -> list[int]:
        ids = [int(token) for token in prompt]
        head, tail = self.head_source, self.tail_source
        if len(ids) < len(head) + len(tail) or ids[: len(head)] != head:
            raise ValueError(
                f"the {what} does not start like a conversation rendered at effort {self.source!r}; it is not "
                "escalated by guessing"
            )
        if ids[len(ids) - len(tail) :] != tail:
            raise ValueError(
                f"the {what} does not end with the generation prompt of effort {self.source!r}; it is not "
                "escalated by guessing"
            )
        middle = ids[len(head) : len(ids) - len(tail)]
        if not self.handles_history and _contains(middle, self.assistant_header):
            raise ValueError(
                f"the {what} contains an assistant turn, and this template does not render earlier assistant "
                "turns alike at both efforts: the conversation has to be rendered again from its messages"
            )
        return [*self.head_target, *middle, *self.tail_target]

    def __call__(self, prompt: Sequence[int]) -> list[int]:
        return self._swap(prompt, "prompt")


def effort_swap(tok: Any, source: str = "off", target: str = "high", *, probes: Sequence[Any] = PROBES) -> EffortSwap:
    """`escalate(prompt_ids) -> prompt_ids`: the same conversation rendered at effort `target` instead of
    `source`, for prompts made by `chat_ids(tok, messages, source)` (see the module docstring).

    Raises `RuntimeError` here if the swap cannot be verified against `chat_ids` on the probe conversations, and
    `ValueError` at call time for a prompt whose ends are not the expected ones (or that holds an assistant turn
    when such conversations could not be verified).
    """
    return EffortSwap(tok, source, target, probes)


# ---------------------------------------------------------------------------------------------- alarms
def _listed(values: Any) -> list[Any]:
    return values.detach().to("cpu").tolist() if hasattr(values, "detach") else list(values)


def adapter_alarm(
    system: Any, adapter: Any, *, field: str = "brake_alarm"
) -> Callable[[Sequence[Sequence[int]]], list[bool]]:
    """`alarm(prompts) -> list[bool]` from an adapter: one forward over the prompts (`system.prefill`, the first
    forward of a generation, under the system's `activate` session), then `adapter.last_outputs.<field>` per
    sequence.

    An alarm is never assumed. This raises if the adapter published no such value for that forward, if the value
    is NaN, and if the adapter says that a prompt had no decision row in the forward (`last_outputs.decision_u0`
    is NaN for it, read duck-typed): the brake only speaks on decision rows, so its silence there would be a
    default, not a decision. The session the system opens must mark them for `prefill` calls
    (`session(..., decision_window=K)`)."""

    def alarm(prompts: Sequence[Sequence[int]]) -> list[bool]:
        def read(context: Any, logits: Any) -> list[bool]:
            outputs = getattr(adapter, "last_outputs", None)
            values = getattr(outputs, field, None)
            if values is None:
                raise RuntimeError(
                    f"the adapter published no `{field}` for this forward: is its session active (with a decision "
                    "window), and does its configuration compute the brake?"
                )
            listed = _listed(values)
            if len(listed) != logits.shape[0]:
                raise RuntimeError(f"`{field}` has {len(listed)} entries for a batch of {logits.shape[0]} prompts")
            if any(isinstance(value, float) and math.isnan(value) for value in listed):
                raise RuntimeError(f"`{field}` is NaN for prompts of this forward: an alarm is not assumed")
            marked = getattr(outputs, "decision_u0", None)
            blind = [] if marked is None else [v for v in _listed(marked) if isinstance(v, float) and math.isnan(v)]
            if blind:
                raise RuntimeError(
                    f"{len(blind)} of {len(listed)} prompts had no decision row in this forward, so the brake "
                    "could not have raised an alarm on them: open the adapter session with a decision window "
                    "for `prefill` calls too (`session(..., decision_window=K)`)"
                )
            return [bool(value) for value in listed]

        return system.prefill(prompts, read)

    return alarm


def threshold_alarm(
    signals: Callable[[Sequence[Sequence[int]]], Mapping[str, Sequence[Any]]],
    name: str,
    threshold: float,
    *,
    above: bool = True,
) -> Callable[[Sequence[Sequence[int]]], list[bool]]:
    """`alarm(prompts)` from any per-prompt signal: `signals(prompts)[name] > threshold` (`<` with `above=False`).
    A missing or non-finite value never alarms (a detector that could not decide is closed)."""

    def alarm(prompts: Sequence[Sequence[int]]) -> list[bool]:
        values = signals(prompts)[name]
        if len(values) != len(prompts):
            raise RuntimeError(f"signal {name!r} has {len(values)} values for {len(prompts)} prompts")
        found = []
        for value in values:
            ok = value is not None and math.isfinite(float(value))
            found.append(ok and (float(value) > threshold if above else float(value) < threshold))
        return found

    return alarm


# ---------------------------------------------------------------------------------------------- the system
class EscalatingSystem:
    """A `System` that answers alarmed prompts at a higher reasoning effort.

    system:      the system that does the work (`generate`, `choice_logprobs`, `tok`).
    alarm:       `alarm(prompts) -> list[bool]`, one forward over the prompts (`adapter_alarm`, `threshold_alarm`).
    escalate:    `escalate(prompt_ids) -> prompt_ids` at the higher effort (`effort_swap(tok)`); it must raise
                 rather than return a prompt it is not sure of.
    high_tokens: reasoning budget of an escalated prompt, added to the answer budget of the call.
    name:        defaults to `<system name>+escalation`.

    `generate` returns, for an escalated prompt, the tokens after the reasoning only (nothing if the reasoning did
    not end within the budget). `last_generation` holds one dict per prompt of the last call: `alarm`,
    `escalated`, `think_tokens`, `new_tokens` (everything generated for it) and `truncated` (its budget ran out).
    `stats` counts prompts and escalations over the life of the object.
    """

    def __init__(
        self,
        system: Any,
        alarm: Callable[[Sequence[Sequence[int]]], Sequence[Any]],
        escalate: Callable[[Sequence[int]], Sequence[int]],
        high_tokens: int,
        *,
        name: str | None = None,
        tok: Any = None,
    ) -> None:
        if high_tokens < 1:
            raise ValueError("high_tokens must be positive")
        self.system, self.alarm, self.escalate, self.high_tokens = system, alarm, escalate, int(high_tokens)
        self.name = name if name is not None else f"{getattr(system, 'name', 'system')}+escalation"
        self.tok = tok if tok is not None else getattr(system, "tok", None)
        if self.tok is None:
            raise ValueError("no tokenizer: pass `tok=` or give the system a `tok` attribute")
        self.last_generation: list[dict[str, Any]] = []
        self.stats = {"prompts": 0, "escalated": 0}

    def _alarms(self, prompts: Sequence[Sequence[int]]) -> list[bool]:
        alarms = [bool(value) for value in self.alarm(prompts)] if prompts else []
        if len(alarms) != len(prompts):
            raise RuntimeError(f"the alarm returned {len(alarms)} values for {len(prompts)} prompts")
        self.stats["prompts"] += len(prompts)
        self.stats["escalated"] += sum(alarms)
        return alarms

    def _generate(
        self, prompts: list[list[int]], budgets: list[int], stop_ids: Sequence[int] | None
    ) -> list[list[int]]:
        if not prompts:
            return []
        budget: Any = budgets[0] if len(set(budgets)) == 1 else budgets
        if stop_ids is None:
            return [list(tokens) for tokens in self.system.generate(prompts, budget)]
        return [list(tokens) for tokens in self.system.generate(prompts, budget, stop_ids=stop_ids)]

    def generate(
        self,
        prompts: Sequence[Sequence[int]],
        max_new_tokens: int | Sequence[int],
        *,
        stop_ids: Sequence[int] | None = None,
    ) -> list[list[int]]:
        prompts = [[int(token) for token in prompt] for prompt in prompts]
        if isinstance(max_new_tokens, int):
            budgets = [max_new_tokens] * len(prompts)
        else:
            budgets = [int(budget) for budget in max_new_tokens]
            if len(budgets) != len(prompts):
                raise ValueError(f"got {len(budgets)} token budgets for {len(prompts)} prompts")
        alarms = self._alarms(prompts)
        outputs: list[list[int]] = [[] for _ in prompts]
        facts: list[dict[str, Any]] = [{"alarm": alarm, "escalated": False} for alarm in alarms]
        quiet = [index for index, alarm in enumerate(alarms) if not alarm]
        loud = [index for index, alarm in enumerate(alarms) if alarm]
        generated = self._generate([prompts[index] for index in quiet], [budgets[index] for index in quiet], stop_ids)
        for index, tokens in zip(quiet, generated):
            outputs[index] = tokens
            facts[index].update(think_tokens=0, new_tokens=len(tokens), truncated=len(tokens) >= budgets[index])
        raised = [[int(token) for token in self.escalate(prompts[index])] for index in loud]
        totals = [self.high_tokens + budgets[index] for index in loud]
        for index, total, tokens in zip(loud, totals, self._generate(raised, totals, stop_ids)):
            thought, answer = split_ids(self.tok, tokens, open_think=True)
            outputs[index] = answer
            facts[index].update(
                escalated=True, think_tokens=len(thought), new_tokens=len(tokens), truncated=len(tokens) >= total
            )
        self.last_generation = facts
        return outputs

    def choice_logprobs(
        self, prompts: Sequence[Sequence[int]], choices: Sequence[Sequence[Sequence[int]]]
    ) -> list[list[float]]:
        """Continuation scores; for an alarmed prompt the model first reasons at the higher effort (up to
        `high_tokens`, stopped at `</think>`) and the continuations are scored after the closed reasoning."""
        from .chat import THINK_CLOSE

        prompts = [[int(token) for token in prompt] for prompt in prompts]
        alarms = self._alarms(prompts)
        loud = [index for index, alarm in enumerate(alarms) if alarm]
        facts: list[dict[str, Any]] = [{"alarm": alarm, "escalated": alarm, "think_tokens": 0} for alarm in alarms]
        if loud:
            close = control_id(self.tok, THINK_CLOSE)
            raised = [[int(token) for token in self.escalate(prompts[index])] for index in loud]
            for index, start, tokens in zip(
                loud, raised, self._generate(raised, [self.high_tokens] * len(loud), [close])
            ):
                thought = tokens[: tokens.index(close)] if close in tokens else tokens
                prompts[index] = [*start, *thought, close]
                facts[index]["think_tokens"] = len(thought)
        self.last_generation = facts
        return self.system.choice_logprobs(prompts, choices)


# ---------------------------------------------------------------------------------------------- routing
def _field(result: Any, name: str, default: Any = None) -> Any:
    if isinstance(result, Mapping):
        return result.get(name, default)
    return getattr(result, name, default)


def _area(xs: Sequence[float], ys: Sequence[float]) -> float:
    return sum((xs[i + 1] - xs[i]) * (ys[i] + ys[i + 1]) / 2.0 for i in range(len(xs) - 1))


def routing_curve(
    direct: Sequence[Any],
    high: Sequence[Any],
    signal: Mapping[str, Any] | Sequence[Any] | str,
    *,
    cost: str = "new_tokens",
    metric: str | None = None,
) -> dict[str, Any]:
    """Accuracy against cost when the items with the highest `signal` are answered by the high-effort results.

    direct: results of the cheap track (direct answers), `high`: results of the same items at the higher effort;
            matched by item id, items missing on either side are left out (`n` says how many are used).
    signal: `{item id: value}`, a list in the order of `direct`, or the name of an entry of
            `details["signals"]` of the direct results. Larger means "escalate first". An item without a finite
            value is escalated last.
    cost:   the `details` field that is the cost of an item (new tokens, reasoning included).
    metric: the outcome of an item that is routed: `None` is `correct` (on a direct track: the right answer was
            read in the first tokens, whether or not the answer went on); a name is that entry of its `metrics`,
            e.g. `"strict"`, the diagnostic that also asks the answer to end within its budget.

    Point `k` of the curve escalates the `k` items with the highest signal: `fraction[k] = k / n`,
    `accuracy[k]` and `cost[k]` (mean per item) of the mixed system. Areas (trapezoid):
    `auc`           under accuracy against the escalated fraction, in [0, 1];
    `auc_random`    the same for routing at random, which is the straight line between the two end points;
    `auc_oracle`    the same when the items that the higher effort gets right and the direct answer gets wrong go
                    first and those it only makes worse go last (the best any signal can do);
    `gain`          `(auc - auc_random) / (auc_oracle - auc_random)`: 0 is random, 1 is the oracle;
    `auc_cost`, `auc_cost_random`, `auc_cost_oracle`, `gain_cost`: the same areas with the mean cost on the
                    x-axis, rescaled so that all-direct is 0 and all-high is 1 (the oracle here also prefers the
                    cheaper of two equally useful escalations). `None` when both ends cost the same.
    """
    first = {_field(result, "id"): result for result in direct}
    second = {_field(result, "id"): result for result in high}
    ids = [key for key in first if key in second]
    n = len(ids)
    if not n:
        raise ValueError("the two result lists share no item")
    if isinstance(signal, str):
        values = {key: ((_field(first[key], "details") or {}).get("signals") or {}).get(signal) for key in ids}
        if all(value is None for value in values.values()):
            raise KeyError(f"no direct result carries the signal {signal!r} in details['signals']")
    elif isinstance(signal, Mapping):
        values = {key: signal.get(key) for key in ids}
    else:
        if len(signal) != len(direct):
            raise ValueError(f"got {len(signal)} signal values for {len(direct)} direct results")
        values = {_field(result, "id"): value for result, value in zip(direct, signal)}

    def number(value: Any) -> float:
        return float(value) if value is not None and math.isfinite(float(value)) else -math.inf

    def spent(result: Any) -> float:
        return float((_field(result, "details") or {}).get(cost) or 0.0)

    def right(result: Any) -> float:
        if metric is None:
            return float(bool(_field(result, "correct")))
        metrics = _field(result, "metrics") or {}
        if metric not in metrics:
            raise KeyError(f"result {_field(result, 'id')!r} has no metric {metric!r} (it has {sorted(metrics)})")
        return float(metrics[metric])

    cheap_ok = {key: right(first[key]) for key in ids}
    dear_ok = {key: right(second[key]) for key in ids}
    cheap_cost = {key: spent(first[key]) for key in ids}
    dear_cost = {key: spent(second[key]) for key in ids}

    def walk(order: Sequence[Any]) -> tuple[list[float], list[float]]:
        right, paid = sum(cheap_ok.values()), sum(cheap_cost.values())
        accuracy, costs = [right / n], [paid / n]
        for key in order:
            right += dear_ok[key] - cheap_ok[key]
            paid += dear_cost[key] - cheap_cost[key]
            accuracy.append(right / n)
            costs.append(paid / n)
        return accuracy, costs

    fraction = [k / n for k in range(n + 1)]
    by_signal = sorted(ids, key=lambda key: (-number(values.get(key)), str(key)))
    accuracy, costs = walk(by_signal)
    gains = {key: dear_ok[key] - cheap_ok[key] for key in ids}
    extra = {key: dear_cost[key] - cheap_cost[key] for key in ids}
    oracle, _ = walk(sorted(ids, key=lambda key: (-gains[key], str(key))))
    random_area = (accuracy[0] + accuracy[-1]) / 2.0
    found: dict[str, Any] = {
        "n": n,
        "fraction": fraction,
        "accuracy": accuracy,
        "cost": costs,
        "accuracy_direct": accuracy[0],
        "accuracy_high": accuracy[-1],
        "cost_direct": costs[0],
        "cost_high": costs[-1],
        "auc": _area(fraction, accuracy),
        "auc_random": random_area,
        "auc_oracle": _area(fraction, oracle),
    }
    spread = found["auc_oracle"] - random_area
    found["gain"] = (found["auc"] - random_area) / spread if spread > 1e-12 else None
    span = costs[-1] - costs[0]
    if abs(span) < 1e-12:
        found.update(auc_cost=None, auc_cost_random=None, auc_cost_oracle=None, gain_cost=None)
        return found

    def scaled(points: Sequence[float]) -> list[float]:
        return [(point - costs[0]) / span for point in points]

    # the oracle on the cost axis: useful escalations first, the cheapest of them first; harmful ones last, the
    # most expensive of those first (their damage then covers the smallest stretch of the axis)
    def rank(key: Any) -> tuple[float, float, str]:
        return (-gains[key], extra[key] if gains[key] >= 0 else -extra[key], str(key))

    oracle_accuracy, oracle_costs = walk(sorted(ids, key=rank))
    found["auc_cost"] = _area(scaled(costs), accuracy)
    found["auc_cost_random"] = random_area
    found["auc_cost_oracle"] = _area(scaled(oracle_costs), oracle_accuracy)
    spread = found["auc_cost_oracle"] - random_area
    found["gain_cost"] = (found["auc_cost"] - random_area) / spread if spread > 1e-12 else None
    return found
