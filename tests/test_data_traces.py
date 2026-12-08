"""(question, trace, answer) triples: synthetic generators, GSM8K parsing and offline fallback."""

from __future__ import annotations

import ast
import re
from collections import Counter

import pytest

from scar_moe.data import _hub, traces
from scar_moe.data import _sandbox as sandbox
from scar_moe.data.traces import TraceExample

CODE_QUESTION = re.compile(r"```python\n(.*?)\n```\nWhat does `(.*)` return\?", re.DOTALL)
GSM8K_ROW = {
    "question": "Natalia sold clips to 48 of her friends in April, and half as many in May. How many in total?",
    "answer": "In May she sold 48/2 = <<48/2=24>>24 clips.\nAltogether 48+24 = <<48+24=72>>72 clips.\n#### 72",
}


@pytest.fixture(scope="module")
def examples() -> list[TraceExample]:
    return traces.generate_traces(300, seed=0)


def of_domain(examples: list[TraceExample], domain: str) -> list[TraceExample]:
    return [example for example in examples if example.domain == domain]


@pytest.fixture
def offline(monkeypatch):
    def unreachable(*args, **kwargs):
        raise _hub.HubUnavailable("network is disabled in tests")

    monkeypatch.setattr(_hub, "stream_rows", unreachable)


@pytest.fixture
def fake_gsm8k(monkeypatch):
    def stream_rows(repo, config, split, limit, *, transform, timeout):
        assert (repo, config, split) == ("openai/gsm8k", "main", "train")
        rows = ({**GSM8K_ROW, "question": f"{GSM8K_ROW['question']} (variant {index})"} for index in range(limit))
        return [value for value in map(transform, rows) if value is not None]

    monkeypatch.setattr(_hub, "stream_rows", stream_rows)


# --------------------------------------------------------------------------- synthetic traces


def test_synthetic_traces_are_deterministic_balanced_and_distinct(examples):
    assert traces.generate_traces(300, seed=0) == examples
    assert traces.generate_traces(64, seed=0) == examples[:64]
    assert traces.generate_traces(64, seed=1) != examples[:64]
    assert Counter(example.domain for example in examples) == dict.fromkeys(traces.DOMAINS, 100)
    assert len({example.question for example in examples}) >= 0.9 * len(examples)
    for example in examples:
        assert all(text.strip() for text in (example.question, example.trace, example.answer))
        assert example.trace not in example.question


def test_math_traces_end_in_the_answer(examples):
    for example in of_domain(examples, "math"):
        steps = example.trace.split("\n")
        assert len(steps) >= 2
        figures = [token for token in example.answer.split() if any(character.isdigit() for character in token)]
        assert figures and all(figure in steps[-1] for figure in figures)
        assert "Answer:" not in example.trace


def test_logic_traces_reach_the_stated_verdict(examples):
    family = of_domain(examples, "logic")
    assert {example.answer for example in family} == {"Yes", "No"}
    for example in family:
        refuted = "does not follow" in example.trace
        assert refuted == (example.answer == "No")
        assert "Explain" not in example.question


def test_code_traces_narrate_a_real_execution(examples):
    for example in of_domain(examples, "code"):
        source, call = CODE_QUESTION.fullmatch(example.question).groups()
        arguments = [ast.literal_eval(argument) for argument in ast.parse(call, mode="eval").body.args]
        outcome, narration = sandbox.trace(sandbox.load(source, call.split("(")[0]), arguments)
        assert outcome.ok and repr(outcome.value) == example.answer
        assert example.trace == "\n".join(narration)
        assert example.trace.endswith(f"return {example.answer}")
        assert 3 <= len(narration) <= 14


def test_trace_narration_groups_updates_by_loop_iteration():
    program = sandbox.load(
        "def total(n):\n    result = 0\n    for i in range(1, n + 1):\n        result += i\n    return result\n",
        "total",
    )
    outcome, narration = sandbox.trace(program, [3])
    assert outcome.value == 6
    assert narration == ["result = 0", "i = 1; result = 1", "i = 2; result = 3", "i = 3; result = 6", "return 6"]


# --------------------------------------------------------------------------- GSM8K and fallback


def test_gsm8k_solutions_are_split_into_trace_and_answer():
    trace, answer = traces.split_gsm8k_solution(GSM8K_ROW["answer"])
    assert trace == "In May she sold 48/2 = 24 clips.\nAltogether 48+24 = 72 clips."
    assert answer == "72"
    assert traces.split_gsm8k_solution("no final answer marker") is None
    assert traces.split_gsm8k_solution("#### 5") is None
    example = traces._gsm8k_example(GSM8K_ROW)
    assert example == TraceExample(GSM8K_ROW["question"], trace, "72", "math")
    assert traces._gsm8k_example({"question": "", "answer": GSM8K_ROW["answer"]}) is None


def test_auto_falls_back_to_synthetic_without_network(offline):
    examples = traces.generate_traces(30, seed=7, source="auto")
    assert sorted(examples, key=repr) == sorted(traces.generate_traces(30, seed=7, source="synthetic"), key=repr)
    with pytest.raises(_hub.HubUnavailable):
        traces.generate_traces(30, seed=7, source="gsm8k")


def test_auto_survives_any_loader_failure(monkeypatch):
    def broken(*args, **kwargs):
        raise OSError("connection reset")

    monkeypatch.setattr(_hub, "stream_rows", broken)
    assert len(traces.generate_traces(9, source="auto")) == 9


def test_auto_mixes_gsm8k_with_synthetic_when_the_hub_answers(fake_gsm8k):
    examples = traces.generate_traces(40, seed=3, source="auto")
    assert len(examples) == 40
    from_hub = [example for example in examples if "Natalia" in example.question]
    assert len(from_hub) == 20 and len({example.question for example in from_hub}) == 20
    assert {example.domain for example in examples} == set(traces.DOMAINS)
    assert traces.generate_traces(40, seed=3, source="auto") == examples


def test_gsm8k_source_returns_exactly_n(fake_gsm8k):
    examples = traces.generate_traces(25, seed=1, source="gsm8k")
    assert len(examples) == 25 and all(example.domain == "math" for example in examples)
    assert all(example.answer == "72" and "<<" not in example.trace for example in examples)


def test_arguments_are_checked():
    assert traces.generate_traces(0) == []
    with pytest.raises(ValueError):
        traces.generate_traces(5, source="wikipedia")
    with pytest.raises(ValueError):
        traces.generate_traces(-1)
