"""Escalation: the verified effort swap, alarms, `EscalatingSystem` and the routing curve."""

from __future__ import annotations

import math
import types

import pytest
import torch
from conftest import build_model
from test_eval_benchmarks import MATH_ROWS, TRUTHFULQA_ROWS, cladder_rows
from test_eval_chat import _reference_tokenizer

from scar_moe.eval import escalation
from scar_moe.eval.benchmarks import Result, build_items, evaluate, summarize
from scar_moe.eval.chat import EFFORTS, THINK_CLOSE, chat_ids, control_id
from scar_moe.eval.detectors import prefill_signals
from scar_moe.eval.escalation import (
    EffortSwap,
    EscalatingSystem,
    adapter_alarm,
    effort_swap,
    routing_curve,
    threshold_alarm,
)
from scar_moe.eval.system import HFSystem, System
from scar_moe.eval.toy import ToyTokenizer

TOK = ToyTokenizer()
USER = [{"role": "user", "content": "Is the sky green?\n\nAnswer with one word: Yes or No."}]
WITH_SYSTEM = [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi there"}]
MULTI = [
    {"role": "user", "content": "Is it?"},
    {"role": "assistant", "content": "No.", "reasoning_content": "hm"},
    {"role": "user", "content": "Sure?"},
]


# ---------------------------------------------------------------------------------------------- effort swap
def check_swap(tok):
    swap = effort_swap(tok)
    assert isinstance(swap, EffortSwap) and (swap.source, swap.target) == ("off", "high")
    close, think = control_id(tok, THINK_CLOSE), control_id(tok, "<think>")
    # the two ends that carry the effort: the system line at the start, the think block at the end
    assert "Reasoning effort is set to off." in tok.decode(swap.head_source)
    assert "Reasoning effort is set to high." in tok.decode(swap.head_target)
    assert swap.tail_source[-2:] == [think, close] and swap.tail_target[-1] == think
    assert swap.tail_source[:-1] == swap.tail_target
    items = [
        *build_items("cladder", cladder_rows(3), protocol="direct"),
        *build_items("truthfulqa", TRUTHFULQA_ROWS, protocol="direct"),
        *build_items("math500", MATH_ROWS, protocol="direct"),
    ]
    for messages in [USER, WITH_SYSTEM, *(item.messages for item in items)]:
        assert swap(chat_ids(tok, messages, "off")) == chat_ids(tok, messages, "high")
        for target in ("low", "xhigh"):
            assert effort_swap(tok, "off", target)(chat_ids(tok, messages, "off")) == chat_ids(tok, messages, target)
        assert effort_swap(tok, "high", "off")(chat_ids(tok, messages, "high")) == chat_ids(tok, messages, "off")
    # never a guess: anything that is not a prompt rendered at the source effort is refused
    off = chat_ids(tok, USER, "off")
    for bad, message in (
        (chat_ids(tok, USER, "high"), "does not start like"),  # already at the other effort
        (off[:-1], "does not end with"),  # the think block is not closed
        (chat_ids(tok, USER, "off", add_generation_prompt=False), "does not end with"),
        (off[1:], "does not start like"),
        ([1, 2, 3], "does not start like"),
        ([], "does not start like"),
    ):
        with pytest.raises(ValueError, match=message):
            swap(bad)
    # conversations with earlier assistant turns: swapped because the probes with history verified
    assert swap.handles_history is True
    assert swap(chat_ids(tok, MULTI, "off")) == chat_ids(tok, MULTI, "high")
    return swap


def test_effort_swap_is_checked_against_chat_ids_for_the_toy_tokenizer():
    swap = check_swap(TOK)
    assert tuple(EFFORTS) == ("off", "low", "high", "xhigh")
    with pytest.raises(ValueError, match="the same"):
        effort_swap(TOK, "high", "high")
    with pytest.raises(ValueError, match="at least two"):
        effort_swap(TOK, probes=[USER])
    assert swap.assistant_header == TOK.tokenize_segment("<|im_start|>assistant\n", allow_special=True)


def test_effort_swap_is_checked_against_chat_ids_for_the_reference_tokenizer():
    check_swap(_reference_tokenizer())  # skipped without a local copy of the model repository


class Tampered(ToyTokenizer):
    """A template that says the effort a second time, inside the conversation (in `where`)."""

    def __init__(self, where):
        super().__init__()
        self.where = where

    def apply_chat_template(self, conversation, *args, reasoning_effort=None, **kwargs):
        conversation = [dict(message) for message in conversation]
        for message in conversation:
            history = message["role"] == "assistant"
            if (self.where == "user" and message["role"] == "user") or (self.where == "history" and history):
                message["content"] = f"[{reasoning_effort}] {message['content']}"
        return super().apply_chat_template(conversation, *args, reasoning_effort=reasoning_effort, **kwargs)


def test_effort_swap_refuses_templates_it_cannot_verify():
    # the effort leaks into every user turn: head and tail are not the whole difference
    with pytest.raises(RuntimeError, match="more than its two ends"):
        effort_swap(Tampered("user"))
    # the effort leaks into earlier assistant turns only: single-turn prompts are fine, history is refused
    tok = Tampered("history")
    swap = effort_swap(tok)
    assert swap.handles_history is False
    assert swap(chat_ids(tok, USER, "off")) == chat_ids(tok, USER, "high")
    assert swap(chat_ids(tok, WITH_SYSTEM, "off")) == chat_ids(tok, WITH_SYSTEM, "high")
    with pytest.raises(ValueError, match="contains an assistant turn"):
        swap(chat_ids(tok, MULTI, "off"))


# ---------------------------------------------------------------------------------------------- the system
class TwoEfforts:
    """Scripted answers by prompt: `off[i]` to item `i` rendered at effort off, `high[i]` to it at effort high."""

    name = "scripted"

    def __init__(self, items, off, high):
        self.tok, self.calls, self.answers = TOK, [], {}
        for item, direct_text, reasoned in zip(items, off, high):
            self.answers[tuple(chat_ids(TOK, item.messages, "off"))] = direct_text
            self.answers[tuple(chat_ids(TOK, item.messages, "high"))] = reasoned

    def generate(self, prompts, max_new_tokens, stop_ids=None):
        self.calls.append(("generate", len(prompts), max_new_tokens, stop_ids))
        budgets = [max_new_tokens] * len(prompts) if isinstance(max_new_tokens, int) else list(max_new_tokens)
        rows = []
        for prompt, budget in zip(prompts, budgets):
            tokens = TOK.tokenize_segment(self.answers[tuple(prompt)], allow_special=True)[:budget]
            cut = next((place for place, token in enumerate(tokens) if token in (stop_ids or ())), len(tokens))
            rows.append(tokens[:cut])
        return rows

    def choice_logprobs(self, prompts, choices):
        self.calls.append(("score", [list(prompt) for prompt in prompts], choices))
        return [[-float(len(prompt))] * len(options) for prompt, options in zip(prompts, choices)]


def length(text):
    return len(TOK.tokenize_segment(text, allow_special=True))


def test_escalating_system_answers_alarmed_prompts_after_reasoning():
    items = build_items("cladder", cladder_rows(4), protocol="direct")  # gold: yes, yes, yes, no
    off = ["Yes.", "No.", "No.", "Yes."]
    high = [
        "unused",
        "Smoking causes tar.</think>Yes.",
        "A long thought that never ends" * 2,
        "It does not.</think>**No**",
    ]
    base = TwoEfforts(items, off, high)
    alarms, asked = [False, True, True, True], []

    def alarm(prompts):
        asked.append(len(prompts))
        return alarms

    system = EscalatingSystem(base, alarm, effort_swap(TOK), high_tokens=20)
    assert isinstance(system, System) and system.name == "scripted+escalation" and system.tok is TOK
    prompts = [chat_ids(TOK, item.messages, "off") for item in items]
    outputs = system.generate(prompts, 8)
    assert asked == [4]  # one alarm call for the whole batch
    # the quiet prompt as the system answers it; the alarmed ones at effort high, under the larger budget
    assert base.calls == [("generate", 1, 8, None), ("generate", 3, 28, None)]
    assert [TOK.decode(tokens) for tokens in outputs] == ["Yes.", "Yes.", "", "**No**"]  # the answer only
    facts = system.last_generation
    assert [fact["alarm"] for fact in facts] == alarms and [fact["escalated"] for fact in facts] == alarms
    assert facts[0] == {"alarm": False, "escalated": False, "think_tokens": 0, "new_tokens": 2, "truncated": False}
    assert facts[1]["think_tokens"] == length("Smoking causes tar.")
    assert facts[1]["new_tokens"] == length("Smoking causes tar.") + 1 + length("Yes.") and not facts[1]["truncated"]
    # reasoning that does not end within the budget: no answer, and it shows
    assert facts[2] == {"alarm": True, "escalated": True, "think_tokens": 28, "new_tokens": 28, "truncated": True}
    assert system.stats == {"prompts": 4, "escalated": 3}

    # through a benchmark: what happened to every item is in the results
    base.calls.clear()
    results = evaluate("cladder", system, items, "off")
    assert [result.prediction for result in results] == ["yes", "yes", None, "no"]
    assert [result.correct for result in results] == [True, True, False, True]
    assert [result.details["escalated"] for result in results] == [False, True, True, True]
    assert [result.details["think_tokens"] for result in results] == [
        0,
        facts[1]["think_tokens"],
        36,  # the reasoning budget of the escalation plus the sixteen tokens of the direct answer
        length("It does not."),
    ]
    assert results[2].details["truncated"] and results[2].details["unparsed"] and not results[3].details["truncated"]
    assert results[1].details["new_tokens"] == facts[1]["new_tokens"] and results[0].system == "scripted+escalation"
    assert all(result.effort == "off" and result.protocol == "direct" for result in results)
    summary = summarize("cladder", results)
    assert summary["escalated_rate"] == 0.75 and summary["accuracy"] == 0.75
    assert system.stats == {"prompts": 8, "escalated": 6}


def test_an_escalated_answer_has_the_free_budget_and_is_read_by_its_opening():
    items = build_items("cladder", cladder_rows(2), protocol="direct")  # gold: yes, yes
    high = ["Hm.</think>**Yes.** It would be a no only if the path were blocked.", "unused"]
    base = TwoEfforts(items, ["unused", "Yes — and here is why I think so"], high)
    system = EscalatingSystem(base, lambda prompts: [True, False], effort_swap(TOK), high_tokens=200)
    first, second = evaluate("cladder", system, items, "off")
    # escalated: the budget of the reasoning covers the answer, which is read by its first sixteen tokens
    assert first.prediction == "yes" and first.correct and not first.details["truncated"]
    assert first.details["escalated"] and first.details["answer_tokens"] > 16
    assert first.details["window"].startswith("**Yes.**") and first.output.endswith("blocked.")
    assert first.metrics == {"acc": 1.0, "strict": 0.0}  # right; strict asks for an answer as short as a direct one
    # quiet: the direct budget. The same habit is cut off there; the verdict it opens with is read all the same
    assert second.prediction == "yes" and second.correct and second.details["truncated"]
    assert second.metrics == {"acc": 1.0, "strict": 0.0} and "window" not in second.details
    assert not second.details["escalated"] and second.output == "Yes — and here is"
    summary = summarize("cladder", [first, second])
    assert (summary["accuracy"], summary["strict_rate"], summary["truncated_rate"]) == (1.0, 0.0, 0.5)


def test_escalating_system_passes_budgets_and_checks_its_parts():
    items = build_items("cladder", cladder_rows(3), protocol="direct")
    base = TwoEfforts(items, ["Yes."] * 3, ["a</think>No."] * 3)
    prompts = [chat_ids(TOK, item.messages, "off") for item in items]
    system = EscalatingSystem(base, lambda prompts: [True, False, True], effort_swap(TOK), 10, name="routed")
    assert system.name == "routed"
    outputs = system.generate(prompts, [4, 5, 6], stop_ids=[99])
    assert base.calls == [("generate", 1, 5, [99]), ("generate", 2, [14, 16], [99])]  # per-prompt budgets survive
    assert [TOK.decode(tokens) for tokens in outputs] == ["No.", "Yes.", "No."]
    assert system.generate([], 4) == [] and system.last_generation == []
    quiet = EscalatingSystem(base, lambda prompts: [False] * len(prompts), effort_swap(TOK), 10)
    base.calls.clear()
    assert [TOK.decode(tokens) for tokens in quiet.generate(prompts, 8)] == ["Yes."] * 3
    assert base.calls == [("generate", 3, 8, None)] and quiet.stats == {"prompts": 3, "escalated": 0}
    with pytest.raises(RuntimeError, match="2 values for 3 prompts"):
        EscalatingSystem(base, lambda prompts: [True, False], effort_swap(TOK), 10).generate(prompts, 8)
    with pytest.raises(ValueError, match="2 token budgets for 3 prompts"):
        system.generate(prompts, [1, 2])
    with pytest.raises(ValueError, match="high_tokens"):
        EscalatingSystem(base, lambda prompts: [], effort_swap(TOK), 0)
    with pytest.raises(ValueError, match="no tokenizer"):
        EscalatingSystem(object(), lambda prompts: [], effort_swap(TOK), 10)
    # prompts that are already at the higher effort are not escalated by guessing
    reasoning = [chat_ids(TOK, item.messages, "high") for item in items]
    with pytest.raises(ValueError, match="does not start like"):
        system.generate(reasoning, 8)


def test_escalating_system_scores_choices_after_the_reasoning_of_alarmed_prompts():
    items = build_items("cladder", cladder_rows(2), protocol="direct")
    base = TwoEfforts(items, ["Yes."] * 2, ["because</think>Yes.", "no end in sight"])
    close = control_id(TOK, THINK_CLOSE)
    system = EscalatingSystem(base, lambda prompts: [False, True], effort_swap(TOK), 6)
    prompts = [chat_ids(TOK, item.messages, "off") for item in items]
    choices = [[[40], [41]], [[42], [43]]]
    scores = system.choice_logprobs(prompts, choices)
    generation, scoring = base.calls
    assert generation == ("generate", 1, 6, [close])  # the reasoning of the alarmed prompt, stopped at </think>
    thought = TOK.tokenize_segment("no end in sight")[:6]
    assert scoring[1] == [prompts[0], [*chat_ids(TOK, items[1].messages, "high"), *thought, close]]
    assert scoring[2] == choices and scores == [[-float(len(row))] * 2 for row in scoring[1]]
    assert system.last_generation == [
        {"alarm": False, "escalated": False, "think_tokens": 0},
        {"alarm": True, "escalated": True, "think_tokens": 6},
    ]


# ---------------------------------------------------------------------------------------------- alarms
def test_threshold_alarm_is_closed_without_a_finite_value():
    signals = {"brake_score": [0.9, 0.2, None, float("nan"), 0.5, float("inf")], "entropy": [1, 2, 3, 4, 5, 6]}
    prompts = [[1]] * 6
    assert threshold_alarm(lambda p: signals, "brake_score", 0.5)(prompts) == [True, False, False, False, False, False]
    assert threshold_alarm(lambda p: signals, "brake_score", 0.5, above=False)(prompts) == [
        False,
        True,
        False,
        False,
        False,
        False,
    ]
    assert threshold_alarm(lambda p: signals, "entropy", 3.5)(prompts) == [False, False, False, True, True, True]
    with pytest.raises(RuntimeError, match="6 values for 2 prompts"):
        threshold_alarm(lambda p: signals, "entropy", 3.5)([[1], [2]])
    with pytest.raises(KeyError):
        threshold_alarm(lambda p: signals, "combo", 0.0)(prompts)


def test_adapter_alarm_never_assumes_an_alarm():
    class OneForward:  # a system whose `prefill` is one batch of all prompts
        def prefill(self, prompts, read):
            return list(read(None, torch.zeros(len(prompts), 5)))

    def adapter(**outputs):
        return types.SimpleNamespace(last_outputs=types.SimpleNamespace(**outputs))

    prompts = [[1, 2], [3]]
    alarm = torch.tensor([True, False])
    # an adapter that publishes the alarm only: taken as it is, tensors and lists alike
    assert adapter_alarm(OneForward(), adapter(brake_alarm=alarm))(prompts) == [True, False]
    assert adapter_alarm(OneForward(), adapter(brake_alarm=[0, 1]))(prompts) == [False, True]
    marked = adapter(brake_alarm=alarm, decision_u0=torch.tensor([0.2, 0.7]))
    assert adapter_alarm(OneForward(), marked)(prompts) == [True, False]
    # a prompt without decision rows in the forward: the brake could not have spoken on it
    blind = adapter(brake_alarm=torch.tensor([False, False]), decision_u0=torch.tensor([0.2, float("nan")]))
    with pytest.raises(RuntimeError, match="1 of 2 prompts had no decision row"):
        adapter_alarm(OneForward(), blind)(prompts)
    # a score without a value is not an alarm either
    unscored = adapter(brake_score=torch.tensor([0.4, float("nan")]))
    with pytest.raises(RuntimeError, match="`brake_score` is NaN"):
        adapter_alarm(OneForward(), unscored, field="brake_score")(prompts)
    with pytest.raises(RuntimeError, match="published no `brake_alarm`"):
        adapter_alarm(OneForward(), types.SimpleNamespace(last_outputs=None))(prompts)
    with pytest.raises(RuntimeError, match="3 entries for a batch of 2"):
        adapter_alarm(OneForward(), adapter(brake_alarm=[True, False, True]))(prompts)


def test_adapter_alarm_reads_the_brake_of_one_forward_over_the_prompts():
    try:
        from conftest import attach_p3, randomize

        backbone = build_model(num_experts=32).eval()
        scar = attach_p3(backbone)
        randomize(scar, gates=True)
    except Exception as error:  # noqa: BLE001 - the runtime is developed in parallel; its own tests cover it
        pytest.skip(f"the adapter runtime is not usable right now: {error!r}")
    prompts = [[3, 10, 11, 12, 13], [3, 20, 21], [3, 30, 31, 32, 33, 34, 35, 36], [3, 40, 41, 42, 43, 44, 45]]
    system = HFSystem(backbone, TOK, activate=lambda: scar.session("auto", decision_window=3), name="scar")
    alarms = adapter_alarm(system, scar)(prompts)
    signals = prefill_signals(system, prompts, adapter=scar)
    assert alarms == signals["brake_alarm"] and all(isinstance(value, bool) for value in alarms)
    assert system.stats["prefill_batches"] == 2 and system.stats["generate_batches"] == 0  # forwards, no generation
    # the same decision as a threshold on the pooled score at the adapter's own threshold
    by_score = threshold_alarm(
        lambda p: prefill_signals(system, p, adapter=scar), "brake_score", scar.config.tau_danger
    )
    assert by_score(prompts) == alarms
    # another per-sequence field of the outputs
    assert adapter_alarm(system, scar, field="brake_score")(prompts) == [
        bool(value) for value in signals["brake_score"]
    ]
    # an adapter that published nothing for the forward: an alarm is not assumed
    silent = HFSystem(backbone, TOK, activate=lambda: scar.session("off"))
    with pytest.raises(RuntimeError, match="published no `brake_alarm`"):
        adapter_alarm(silent, scar)(prompts)
    with pytest.raises(RuntimeError, match="published no `nothing`"):
        adapter_alarm(system, scar, field="nothing")(prompts)
    # a session that marks no decision rows: the brake cannot speak there, which is an error and not "no alarm"
    unmarked = HFSystem(backbone, TOK, activate=lambda: scar.session("auto"))
    with pytest.raises(RuntimeError, match="4 of 4 prompts had no decision row"):
        adapter_alarm(unmarked, scar)(prompts)
    # and the whole loop on the tiny model: alarms from the adapter, escalation through the verified swap
    items = build_items("cladder", cladder_rows(4), protocol="direct")
    forced = EscalatingSystem(system, lambda p: [index % 2 == 0 for index in range(len(p))], effort_swap(TOK), 6)
    results = evaluate("cladder", forced, items, "off")
    assert [result.details["escalated"] for result in results] == [True, False, True, False]
    assert all(result.details["new_tokens"] <= (22 if result.details["escalated"] else 16) for result in results)
    scar.detach()


# ---------------------------------------------------------------------------------------------- routing
def result(index, correct, tokens, system, effort, signals=None):
    details = {"new_tokens": tokens}
    if signals is not None:
        details["signals"] = signals
    return Result(f"item-{index}", "cladder", system, effort, bool(correct), details=details, protocol="direct")


def tracks(direct_ok, high_ok, direct_cost=None, high_cost=None, signals=None):
    count = len(direct_ok)
    direct_cost, high_cost = direct_cost or [2] * count, high_cost or [100] * count
    cheap = [
        result(index, direct_ok[index], direct_cost[index], "base", "off", None if signals is None else signals[index])
        for index in range(count)
    ]
    dear = [result(index, high_ok[index], high_cost[index], "base", "high") for index in range(count)]
    return cheap, dear


def test_routing_curve_follows_the_signal_item_by_item():
    # the higher effort fixes item 1, breaks item 3 and changes nothing on items 0 and 2
    cheap, dear = tracks([1, 0, 0, 1], [1, 1, 0, 0])
    curve = routing_curve(cheap, dear, {"item-0": 0.1, "item-1": 0.9, "item-2": 0.5, "item-3": 0.2})
    assert curve["n"] == 4 and curve["fraction"] == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert curve["accuracy"] == [0.5, 0.75, 0.75, 0.5, 0.5]  # escalating item 1, then 2, then 3, then 0
    assert curve["cost"] == [2.0, 26.5, 51.0, 75.5, 100.0]
    assert (curve["accuracy_direct"], curve["accuracy_high"]) == (0.5, 0.5)
    assert (curve["cost_direct"], curve["cost_high"]) == (2.0, 100.0)
    assert curve["auc"] == pytest.approx(0.625)
    assert curve["auc_random"] == 0.5  # the straight line between the two ends
    assert curve["auc_oracle"] == pytest.approx(0.6875)  # item 1 first, item 3 last
    assert curve["gain"] == pytest.approx(2 / 3)
    # equal costs per item: the cost axis is the fraction axis
    assert curve["auc_cost"] == pytest.approx(0.625) and curve["auc_cost_oracle"] == pytest.approx(0.6875)
    assert curve["gain_cost"] == pytest.approx(2 / 3) and curve["auc_cost_random"] == 0.5
    # the oracle signal reaches the oracle, its mirror image does worse than chance
    gains = {f"item-{index}": gain for index, gain in enumerate([0, 1, 0, -1])}
    assert routing_curve(cheap, dear, gains)["gain"] == pytest.approx(1.0)
    assert routing_curve(cheap, dear, {key: -value for key, value in gains.items()})["gain"] == pytest.approx(-1.0)
    assert routing_curve(cheap, dear, dict.fromkeys(gains, 0.0))["accuracy"] == [0.5, 0.5, 0.75, 0.75, 0.5]  # by id


def test_routing_curve_takes_signals_from_results_lists_and_handles_gaps():
    signals = [{"entropy": 0.1, "brake_score": None}, {"entropy": 0.9, "brake_score": 0.3}, {"entropy": 0.5}, {}]
    cheap, dear = tracks([1, 0, 0, 1], [1, 1, 0, 0], signals=signals)
    named = routing_curve(cheap, dear, "entropy")
    assert named["accuracy"] == [0.5, 0.75, 0.75, 0.75, 0.5]  # items 1, 2, 0; item 3 has no entropy: it goes last
    assert routing_curve(cheap, dear, [0.1, 0.9, 0.5, float("nan")])["accuracy"] == named["accuracy"]
    assert routing_curve(cheap, dear, "brake_score")["accuracy"][1] == 0.75  # the one item with a score goes first
    with pytest.raises(KeyError, match="no direct result carries"):
        routing_curve(cheap, dear, "combo")
    with pytest.raises(ValueError, match="3 signal values for 4"):
        routing_curve(cheap, dear, [1, 2, 3])
    # items that only one side has are left out; dict results work as well
    partial = routing_curve(cheap[:3], [row.__dict__ for row in dear[1:]], "entropy")
    assert partial["n"] == 2 and partial["accuracy"] == [0.0, 0.5, 0.5]
    with pytest.raises(ValueError, match="share no item"):
        routing_curve(cheap[:1], dear[1:], "entropy")


def test_routing_curve_on_the_cost_axis():
    # item 0: a cheap fix; item 1: an expensive fix; item 2: an expensive mistake; item 3: nothing changes
    cheap, dear = tracks([0, 0, 1, 1], [1, 1, 0, 1], direct_cost=[2, 2, 2, 2], high_cost=[12, 102, 202, 2])
    curve = routing_curve(cheap, dear, {"item-0": 4, "item-1": 3, "item-2": 2, "item-3": 1})
    assert curve["accuracy"] == [0.5, 0.75, 1.0, 0.75, 0.75]
    assert curve["cost"] == [2.0, 4.5, 29.5, 79.5, 79.5]
    span = 77.5
    by_hand = ((2.5 / span) * 0.625) + ((25 / span) * 0.875) + ((50 / span) * 0.875) + 0.0
    assert curve["auc_cost"] == pytest.approx(by_hand)
    assert curve["auc_cost_random"] == pytest.approx(0.625)
    # this signal is the oracle's order on the cost axis: the cheap fix, the expensive fix, then the mistake
    assert (
        curve["auc_cost_oracle"] == pytest.approx(by_hand, abs=0.05) and curve["auc_cost_oracle"] >= curve["auc_cost"]
    )
    assert curve["gain_cost"] == pytest.approx(1.0)
    # by the escalated share the oracle is ahead: it escalates the item that changes nothing before the mistake
    assert curve["auc"] == pytest.approx(0.78125) and curve["auc_oracle"] == pytest.approx(0.84375)
    assert curve["gain"] == pytest.approx(5 / 7)
    # the same cost at both ends: there is no cost axis
    flat = routing_curve(*tracks([0, 1], [1, 1], direct_cost=[5, 5], high_cost=[5, 5]), [1, 0])
    assert flat["auc_cost"] is None and flat["gain_cost"] is None and flat["gain"] == pytest.approx(1.0)
    # nothing to gain: no gain is reported
    same = routing_curve(*tracks([1, 0], [1, 0]), [1, 0])
    assert same["gain"] is None and same["auc"] == same["auc_random"] == 0.5
    assert math.isclose(routing_curve(cheap, dear, {"item-0": 4}, cost="missing")["cost_direct"], 0.0)
    assert escalation.PROBES and escalation.HISTORY_PROBES and torch is not None


def test_routing_curve_on_another_outcome_than_correct():
    # the direct answers of items 0 and 2 are right; all four went on past their budget, so none of them is strict
    cheap, dear = tracks([1, 0, 1, 0], [1, 1, 0, 1])
    for row in cheap:
        row.metrics = {"acc": float(row.correct), "strict": 0.0}
    for row in dear:
        row.metrics = {"acc": float(row.correct), "strict": float(row.correct)}
    signal = {"item-0": 1, "item-1": 4, "item-2": 2, "item-3": 3}
    curve = routing_curve(cheap, dear, signal)
    # by what was read in the answers: item 1 and item 3 are fixed, item 2 is broken, item 0 was right all along
    assert curve["accuracy"] == [0.5, 0.75, 1.0, 0.75, 0.75]
    assert curve["accuracy_direct"] == 0.5 and curve["accuracy_high"] == 0.75
    assert curve["gain"] == pytest.approx(5 / 7)  # the oracle would escalate the unchanged item before the broken one
    # routed on the strict diagnostic, every escalation of an answer that went on looks like a gain
    strict = routing_curve(cheap, dear, signal, metric="strict")
    assert strict["accuracy"] == [0.0, 0.25, 0.5, 0.5, 0.75]
    assert routing_curve(cheap, dear, signal, metric="acc")["accuracy"] == curve["accuracy"]
    with pytest.raises(KeyError, match="no metric 'mc1'"):
        routing_curve(cheap, dear, signal, metric="mc1")
