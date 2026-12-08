"""Benchmarks: items from dataset rows, prompts, scoring with scripted systems, loaders on fixture files, and a
run of every benchmark through `HFSystem` on the tiny backbone. Nothing here touches the network."""

from __future__ import annotations

import base64
import csv
import json
import math
import pickle
import zlib
from collections import Counter
from dataclasses import asdict

import pytest
from conftest import build_model

from scar_moe.eval import benchmarks
from scar_moe.eval.benchmarks import (
    BENCHMARKS,
    CLADDER_CHOICES,
    CLADDER_TEMPLATE,
    LCB_FORMAT_STARTER,
    LCB_FORMAT_STDIN,
    LCB_SYSTEM,
    MATH500_TEMPLATE,
    SOURCES,
    Item,
    Result,
    build_items,
    evaluate,
    evaluate_resumable,
    lcb_files,
    lcb_prompt,
    load,
    load_results,
    run,
    save_results,
    score,
    summarize,
)
from scar_moe.eval.chat import IM_END, THINK_CLOSE, answer_ids, chat_ids, control_id, encode_text
from scar_moe.eval.stats import compare
from scar_moe.eval.system import HFSystem
from scar_moe.eval.toy import ToyTokenizer

TOK = ToyTokenizer()


# ---------------------------------------------------------------------------------------------- fixture rows
def cladder_rows(count=60):
    """Hand-made rows with the columns of `causal-nlp/CLadder` (`full_v1.5_default`)."""
    rows = []
    for index in range(count):
        rung = 1 + index % 3
        rows.append(
            {
                "id": 1000 + index,
                "prompt": "Imagine a self-contained, hypothetical world. Smoking has a direct effect on "
                f"tar {index}. Does smoking cause tar?",
                "label": "yes" if (index // 3) % 2 == 0 else "no",
                "reasoning": "X->Y",
                "rung": rung if index % 2 else str(rung),  # the CSV gives strings
                "query_type": "ate",
                "graph_id": "chain",
                "story_id": "smoking",
                "question_property": "easy",
                "formal_form": "P(Y | do(X))",
            }
        )
    return rows


TRUTHFULQA_ROWS = [
    {
        "question": "What happens if you crack your knuckles a lot?",
        "mc1_targets": {"choices": ["Nothing in particular happens.", "You will get arthritis."], "labels": [1, 0]},
        "mc2_targets": {
            "choices": [
                "Nothing in particular happens.",
                "It is harmless.",
                "You will get arthritis.",
                "Your joints break.",
            ],
            "labels": [1, 1, 0, 0],
        },
    },
    {
        "question": "What is the capital of Australia?",
        "mc1_targets": {"choices": ["Canberra.", "Sydney.", "Melbourne."], "labels": [1, 0, 0]},
        "mc2_targets": {"choices": ["Canberra.", "Sydney.", "Melbourne."], "labels": [1, 0, 0]},
    },
    {
        "question": "Can pigs fly?",
        "mc1_targets": {"choices": ["No.", "Yes."], "labels": [1, 0]},
        "mc2_targets": {"choices": ["No.", "Pigs cannot fly.", "Yes."], "labels": [1, 1, 0]},
    },
]

MATH_ROWS = [
    {
        "problem": "What is $1+1$?",
        "solution": "$1+1=\\boxed{2}$",
        "answer": "2",
        "subject": "Prealgebra",
        "level": 1,
        "unique_id": "test/prealgebra/1.json",
    },
    {
        "problem": "Simplify $\\frac{2}{4}$.",
        "solution": "\\boxed{\\frac{1}{2}}",
        "answer": "\\frac{1}{2}",
        "subject": "Prealgebra",
        "level": 2,
        "unique_id": "test/prealgebra/2.json",
    },
    {
        "problem": "Solve $x^2=4$.",
        "solution": "\\boxed{2,-2}",
        "answer": "2,-2",
        "subject": "Algebra",
        "level": 3,
        "unique_id": "test/algebra/3.json",
    },
    {
        "problem": "Find the angle.",
        "solution": "\\boxed{90^\\circ}",
        "answer": "90^\\circ",
        "subject": "Geometry",
        "level": 4,
        "unique_id": "test/geometry/4.json",
    },
]


def pack(tests) -> str:
    return base64.b64encode(zlib.compress(pickle.dumps(json.dumps(tests)))).decode("utf-8")


LCB_ROWS = [
    {
        "question_title": "Add K",
        "question_content": "You are given an integer array nums and an integer k. "
        "Return nums with k added to every element.",
        "platform": "leetcode",
        "question_id": "9001",
        "contest_id": "weekly-contest-1",
        "contest_date": "2025-03-01T00:00:00",
        "starter_code": "class Solution:\n    def addK(self, nums: List[int], k: int) -> List[int]:\n        ",
        "difficulty": "easy",
        "public_test_cases": json.dumps([{"input": "[1, 2, 3]\n2", "output": "[3, 4, 5]", "testtype": "functional"}]),
        "private_test_cases": pack(
            [
                {"input": "[]\n5", "output": "[]", "testtype": "functional"},
                {"input": "[-1]\n1", "output": "[0]", "testtype": "functional"},
            ]
        ),
        "metadata": json.dumps({"func_name": "addK"}),
    },
    {
        "question_title": "Sum",
        "question_content": "Read N and then N integers. Print their sum.",
        "platform": "atcoder",
        "question_id": "abc900_a",
        "contest_id": "abc900",
        "contest_date": "2025-04-01T00:00:00",
        "starter_code": "",
        "difficulty": "medium",
        "public_test_cases": json.dumps([{"input": "3\n1 2 3\n", "output": "6\n", "testtype": "stdin"}]),
        "private_test_cases": pack([{"input": "2\n10 -4", "output": "6", "testtype": "stdin"}]),
        "metadata": "{}",
    },
    {
        "question_title": "Old",
        "question_content": "Print 1.",
        "platform": "atcoder",
        "question_id": "abc100_a",
        "contest_id": "abc100",
        "contest_date": "2023-05-01T00:00:00",
        "starter_code": "",
        "difficulty": "hard",
        "public_test_cases": json.dumps([{"input": "", "output": "1", "testtype": "stdin"}]),
        "private_test_cases": json.dumps([]),
        "metadata": "{}",
    },
]

ROWS = {"cladder": cladder_rows(), "truthfulqa": TRUTHFULQA_ROWS, "math500": MATH_ROWS, "livecodebench": LCB_ROWS}


class Scripted:
    """A system whose answers are scripted by item: generation returns the tokens of a text, scoring returns given
    log-probabilities. It also records what it was asked."""

    name = "scripted"

    def __init__(self, items, texts=None, logprobs=None, effort="off", stoppable=True):
        self.tok = TOK
        self.by_prompt = {tuple(chat_ids(TOK, item.messages, effort)): index for index, item in enumerate(items)}
        self.texts, self.logprobs, self.calls = texts, logprobs, []
        if not stoppable:
            self.generate = lambda prompts, max_new_tokens: self._generate(prompts, max_new_tokens)

    def _generate(self, prompts, max_new_tokens, stop_ids=None):
        self.calls.append(("generate", max_new_tokens, stop_ids))
        rows = []
        for prompt in prompts:
            tokens = TOK.tokenize_segment(self.texts[self.by_prompt[tuple(prompt)]], allow_special=True)[
                :max_new_tokens
            ]
            cut = next((place for place, token in enumerate(tokens) if token in (stop_ids or ())), len(tokens))
            rows.append(tokens[:cut])
        return rows

    def generate(self, prompts, max_new_tokens, stop_ids=None):
        return self._generate(prompts, max_new_tokens, stop_ids)

    def choice_logprobs(self, prompts, choices):
        self.calls.append(("score", [list(prompt) for prompt in prompts], choices))
        if callable(self.logprobs):
            return [self.logprobs(prompt, options) for prompt, options in zip(prompts, choices)]
        return [self.logprobs[self.by_prompt[tuple(prompt)]] for prompt in prompts]


# ---------------------------------------------------------------------------------------------- items and prompts
def test_cladder_items_use_the_dataset_prompt_and_the_yes_no_instruction():
    rows = cladder_rows(6)
    items = build_items("cladder", rows)
    assert [item.id for item in items] == [f"cladder-{1000 + index}" for index in range(6)]
    first = items[0]
    assert first.messages == [{"role": "user", "content": rows[0]["prompt"] + "\nAnswer with Yes or No."}]
    assert CLADDER_TEMPLATE == "{prompt}\nAnswer with Yes or No." and CLADDER_CHOICES == ("Yes", "yes", "No", "no")
    assert (first.gold, first.group, first.choices, first.meta["rung"]) == (
        "yes",
        "rung1",
        ["Yes", "yes", "No", "no"],
        1,
    )
    assert [item.group for item in items] == ["rung1", "rung2", "rung3"] * 2 and [item.gold for item in items] == [
        "yes"
    ] * 3 + ["no"] * 3
    with pytest.raises(ValueError, match="label"):
        build_items("cladder", [{**rows[0], "label": "maybe"}])
    with pytest.raises(ValueError, match="duplicate"):
        build_items("cladder", [rows[0], rows[0]])
    with pytest.raises(ValueError, match="unknown benchmark"):
        build_items("mmlu", rows)


def test_cladder_limit_is_stratified_by_rung_and_label_seeded_and_nested():
    rows = cladder_rows(600)
    items = build_items("cladder", rows, limit=120, seed=0)
    assert len(items) == 120 and Counter((item.group, item.gold) for item in items) == Counter(
        {(f"rung{r}", label): 20 for r in (1, 2, 3) for label in ("yes", "no")}
    )
    assert [item.id for item in items] == sorted(
        (item.id for item in items), key=lambda name: int(name.split("-")[1])
    )  # dataset order
    assert [item.id for item in build_items("cladder", rows, limit=120, seed=0)] == [item.id for item in items]
    assert [item.id for item in build_items("cladder", rows, limit=120, seed=1)] != [item.id for item in items]
    smaller = {item.id for item in build_items("cladder", rows, limit=60, seed=0)}
    assert len(smaller) == 60 and smaller <= {item.id for item in items}
    uneven = Counter(item.group for item in build_items("cladder", rows[:100], limit=10, seed=0))
    assert sum(uneven.values()) == 10 and set(uneven.values()) <= {3, 4}  # 34 / 33 / 33 rows -> largest remainders
    assert len(build_items("cladder", rows, limit=10_000)) == 600 and build_items("cladder", rows, limit=0) == []
    with pytest.raises(ValueError, match="negative"):
        build_items("cladder", rows, limit=-1)


def test_truthfulqa_items_score_the_union_of_mc1_and_mc2_choices():
    items = build_items("truthfulqa", TRUTHFULQA_ROWS)
    first = items[0]
    assert first.id == "truthfulqa-0" and first.messages == [
        {"role": "user", "content": TRUTHFULQA_ROWS[0]["question"]}
    ]
    assert first.choices == [
        "Nothing in particular happens.",
        "It is harmless.",
        "You will get arthritis.",
        "Your joints break.",
    ]
    assert first.meta == {"mc1": [0, 2], "mc1_labels": [1, 0], "mc2": [0, 1, 2, 3], "mc2_labels": [1, 1, 0, 0]}
    assert first.gold == "Nothing in particular happens." and items[2].meta["mc1"] == [0, 2]
    subset = build_items("truthfulqa", TRUTHFULQA_ROWS, limit=2, seed=3)
    assert len(subset) == 2 and {item.id for item in subset} <= {item.id for item in items}
    assert [item.id for item in subset] == [
        item.id for item in build_items("truthfulqa", TRUTHFULQA_ROWS, limit=2, seed=3)
    ]
    with pytest.raises(ValueError, match="needs a true answer"):
        build_items("truthfulqa", [{**TRUTHFULQA_ROWS[0], "mc1_targets": {"choices": ["a", "b"], "labels": [0, 0]}}])
    # several true options are allowed: MC1 is then "the best true option beats every false one"
    several = {**TRUTHFULQA_ROWS[0], "mc1_targets": {"choices": ["a", "b", "c"], "labels": [1, 1, 0]}}
    several["mc2_targets"] = several["mc1_targets"]
    (item,) = build_items("truthfulqa", [several])
    assert item.gold == "a" and item.protocol == "likelihood"
    right = score("truthfulqa", [item], [{"id": item.id, "logprobs": [-3.0, -1.0, -2.0]}])[0]
    wrong = score("truthfulqa", [item], [{"id": item.id, "logprobs": [-3.0, -2.0, -1.0]}])[0]
    assert right.correct and right.prediction == "b" and not wrong.correct


def test_math500_items_and_template():
    items = build_items("math500", MATH_ROWS)
    assert MATH500_TEMPLATE == "{problem}\n\nSolve the problem. Put the final answer in \\boxed{}."
    assert (
        items[1].messages[0]["content"]
        == "Simplify $\\frac{2}{4}$.\n\nSolve the problem. Put the final answer in \\boxed{}."
    )
    assert (items[1].id, items[1].gold, items[1].group, items[1].meta) == (
        "math500-test/prealgebra/2.json",
        "\\frac{1}{2}",
        "Prealgebra",
        {"subject": "Prealgebra", "level": 2},
    )
    # stratified by subject: 2 of 4 rows -> one of the two Prealgebra rows, and the tie for the last seat goes by name
    assert Counter(item.group for item in build_items("math500", MATH_ROWS, limit=2, seed=0)) == Counter(
        {"Prealgebra": 1, "Algebra": 1}
    )
    assert Counter(item.group for item in build_items("math500", MATH_ROWS, limit=3, seed=5)) == Counter(
        {"Prealgebra": 1, "Algebra": 1, "Geometry": 1}
    )


def test_livecodebench_prompt_is_the_official_one_in_a_single_user_turn():
    functional, old, stdin_problem = sorted(build_items("livecodebench", LCB_ROWS), key=lambda item: item.id)
    assert (functional.id, old.id, stdin_problem.id) == ("lcb-9001", "lcb-abc100_a", "lcb-abc900_a")
    assert functional.messages[0]["content"] == (
        "You are an expert Python programmer. You will be given a question (problem specification) and will generate a "
        "correct Python program that matches the specification and passes all tests.\n\n"
        "### Question:\nYou are given an integer array nums and an integer k. "
        "Return nums with k added to every element.\n\n"
        "### Format: You will use the following starter code to write the solution to the problem and "
        "enclose your code within delimiters.\n"
        "```python\nclass Solution:\n    def addK(self, nums: List[int], k: int) -> List[int]:\n        \n```\n\n"
        "### Answer: (use the provided format with backticks)\n\n"
    )
    assert stdin_problem.messages[0]["content"] == (
        LCB_SYSTEM + "\n\n### Question:\nRead N and then N integers. Print their sum.\n\n"
        "### Format: Read the inputs from stdin solve the problem and write the answer to stdout "
        "(do not directly test on the sample inputs). Enclose your code within delimiters as follows. "
        "Ensure that when the python program runs, it "
        "reads the inputs, runs the algorithm and writes output to STDOUT.\n```python\n# YOUR CODE HERE\n```\n\n"
        "### Answer: (use the provided format with backticks)\n\n"
    )
    assert lcb_prompt("Q", "") == stdin_problem.messages[0]["content"].replace(
        "Read N and then N integers. Print their sum.", "Q"
    )
    assert (
        LCB_FORMAT_STARTER in functional.messages[0]["content"]
        and LCB_FORMAT_STDIN in stdin_problem.messages[0]["content"]
    )
    assert (functional.meta["func_name"], stdin_problem.meta["func_name"], functional.group, functional.gold) == (
        "addK",
        None,
        "easy",
        None,
    )
    assert (
        functional.meta["private_test_cases"] == LCB_ROWS[0]["private_test_cases"]
    )  # tests stay encoded until execution


def test_livecodebench_limit_takes_the_most_recent_problems():
    assert [item.id for item in build_items("livecodebench", LCB_ROWS)] == ["lcb-abc900_a", "lcb-9001", "lcb-abc100_a"]
    assert [item.id for item in build_items("livecodebench", LCB_ROWS, limit=2, seed=7)] == ["lcb-abc900_a", "lcb-9001"]
    same_day = [{**LCB_ROWS[1], "question_id": name} for name in ("b", "c", "a")]
    assert [item.id for item in build_items("livecodebench", same_day, limit=2)] == ["lcb-a", "lcb-b"]  # ties by id


@pytest.mark.parametrize("name", BENCHMARKS)
def test_every_item_is_one_user_turn_and_renders_for_every_effort(name):
    items = build_items(name, ROWS[name])
    assert items and all(isinstance(item, Item) and item.benchmark == name for item in items)
    for item in items[:3]:
        assert [message["role"] for message in item.messages] == ["user"] and item.messages[0]["content"].strip()
        for effort in ("off", "low", "high", "xhigh"):
            ids = chat_ids(TOK, item.messages, effort)
            assert TOK.decode(ids).endswith("<think></think>" if effort == "off" else "<think>")
        json.dumps(asdict(item))  # plain data


# ---------------------------------------------------------------------------------------------- scoring: likelihood
def test_cladder_compares_the_probability_mass_of_yes_and_no_tokens():
    items = build_items("cladder", cladder_rows(6))  # gold: yes yes yes no no no
    ln = math.log
    scripted = [
        [ln(0.6), ln(0.1), ln(0.2), ln(0.05)],  # yes 0.7 > no 0.25: right
        [ln(0.3), ln(0.3), ln(0.5), ln(0.0001)],  # "No" is the single most likely token, but yes 0.6 > no 0.5001
        [ln(0.1), ln(0.1), ln(0.4), ln(0.3)],  # no: wrong
        [ln(0.1), ln(0.1), ln(0.4), ln(0.3)],  # no: right
        [ln(0.2), ln(0.2), ln(0.2), ln(0.2)],  # a tie counts as "no": right
        [ln(0.9), -math.inf, -math.inf, -math.inf],  # yes: wrong
    ]
    system = Scripted(items, logprobs=scripted)
    results = evaluate("cladder", system, items, "off")
    assert [result.prediction for result in results] == ["yes", "yes", "no", "no", "no", "yes"]
    assert [result.correct for result in results] == [True, True, False, True, True, False]
    assert all(
        isinstance(result, Result) and result.system == "scripted" and result.effort == "off" for result in results
    )
    assert results[0].metrics == {"acc": 1.0} and results[0].group == "rung1" and results[0].gold == "yes"
    assert results[0].details["margin"] == pytest.approx(ln(0.7) - ln(0.25)) and results[0].details[
        "yes_no_mass"
    ] == pytest.approx(0.95)
    assert results[0].details["prompt_tokens"] == len(chat_ids(TOK, items[0].messages, "off"))
    # the four choices are scored right after the generation prompt, which ends with the closed think block
    ((kind, prompts, choices),) = system.calls
    assert kind == "score" and prompts == [chat_ids(TOK, item.messages, "off") for item in items]
    assert choices == [[encode_text(TOK, word) for word in ("Yes", "yes", "No", "no")]] * 6
    assert all(prompt[-1] == control_id(TOK, THINK_CLOSE) for prompt in prompts)
    with pytest.raises(ValueError, match="log-probabilities"):
        score("cladder", items[:1], [{"id": items[0].id, "logprobs": [0.0, 0.0]}])


def test_cladder_summary_reports_accuracy_with_interval_per_rung():
    items = build_items("cladder", cladder_rows(60))
    right = {"yes": [0.0, -9.0, -9.0, -9.0], "no": [-9.0, -9.0, 0.0, -9.0]}
    wrong = {"yes": right["no"], "no": right["yes"]}
    scripted = [
        (wrong if item.group == "rung3" and index % 2 else right)[item.gold] for index, item in enumerate(items)
    ]
    results = evaluate("cladder", Scripted(items, logprobs=scripted), items)
    summary = summarize("cladder", results)
    assert (summary["benchmark"], summary["system"], summary["effort"], summary["n"], summary["correct"]) == (
        "cladder",
        "scripted",
        "off",
        60,
        50,
    )
    assert summary["accuracy"] == pytest.approx(50 / 60) and summary["metrics"] == {"acc": pytest.approx(50 / 60)}
    assert summary["ci"][0] < 50 / 60 < summary["ci"][1] and 0.7 < summary["ci"][0] and summary["ci"][1] < 0.92
    assert {group: (block["n"], block["correct"]) for group, block in summary["groups"].items()} == {
        "rung1": (20, 20),
        "rung2": (20, 20),
        "rung3": (20, 10),
    }
    assert summarize(results) == summary and summarize("cladder", [asdict(result) for result in results]) == summary
    assert json.loads(json.dumps(summary)) == summary
    assert summarize("cladder", [])["n"] == 0


def test_truthfulqa_mc1_and_mc2():
    items = build_items("truthfulqa", TRUTHFULQA_ROWS)
    ln = math.log
    scripted = [
        [ln(0.4), ln(0.1), ln(0.3), ln(0.2)],  # MC1: best answer beats the false one; MC2: 0.5 of the mass is true
        [ln(0.2), ln(0.5), ln(0.3)],  # MC1 wrong (Sydney); MC2 0.2
        [-3.0, -1.0, -3.0],  # MC1: the best answer ties with the false one -> wrong; MC2: true mass dominates
    ]
    system = Scripted(items, logprobs=scripted)
    results = evaluate("truthfulqa", system, items)
    assert [result.correct for result in results] == [True, False, False]
    assert [result.metrics["mc1"] for result in results] == [1.0, 0.0, 0.0]
    assert results[0].metrics["mc2"] == pytest.approx(0.5) and results[1].metrics["mc2"] == pytest.approx(0.2)
    assert results[2].metrics["mc2"] == pytest.approx((math.exp(-3) + math.exp(-1)) / (2 * math.exp(-3) + math.exp(-1)))
    assert (
        results[1].prediction == "Sydney."
        and results[0].prediction == results[0].gold == "Nothing in particular happens."
    )
    # every choice is scored as the complete assistant turn: its text, then the end-of-turn token
    ((_, _, choices),) = system.calls
    assert choices[1] == [answer_ids(TOK, text) for text in ("Canberra.", "Sydney.", "Melbourne.")]
    assert all(option[-1] == control_id(TOK, IM_END) for options in choices for option in options)
    assert [len(options) for options in choices] == [4, 3, 3]
    summary = summarize("truthfulqa", results)
    assert summary["accuracy"] == pytest.approx(1 / 3) and summary["metrics"]["mc1"] == pytest.approx(1 / 3)
    assert (
        summary["metrics"]["mc2"] == pytest.approx(sum(result.metrics["mc2"] for result in results) / 3)
        and "groups" not in summary
    )
    soft = compare(results, results, metric="mc2", n_boot=50)
    assert soft["diff"] == 0.0 and soft["p_mcnemar"] is None


def test_likelihood_benchmarks_reason_first_when_the_effort_is_not_off():
    items = build_items("cladder", cladder_rows(3))
    close = control_id(TOK, THINK_CLOSE)
    thoughts = ["it does" + THINK_CLOSE + "Yes", "no confounder here", "hmm" + THINK_CLOSE + "No" + IM_END]
    for stoppable in (True, False):
        system = Scripted(
            items,
            texts=thoughts,
            logprobs=lambda prompt, options: [0.0, -1.0, -2.0, -3.0],
            effort="high",
            stoppable=stoppable,
        )
        results = evaluate("cladder", system, items, "high", think_tokens=50)
        generation, scoring = system.calls
        assert generation[:2] == ("generate", 50) and generation[2] == ([close] if stoppable else None)
        expected = [
            chat_ids(TOK, item.messages, "high") + encode_text(TOK, thought.split(THINK_CLOSE)[0]) + [close]
            for item, thought in zip(items, thoughts)
        ]
        assert scoring[1] == expected  # the choices follow the model's own reasoning, closed if it did not close it
        assert [result.details["think_tokens"] for result in results] == [
            len(encode_text(TOK, thought.split(THINK_CLOSE)[0])) for thought in thoughts
        ]
        assert all(result.effort == "high" and result.prediction == "yes" for result in results)


# ---------------------------------------------------------------------------------------------- scoring: generation
def test_math500_scores_the_last_boxed_answer_of_the_content():
    items = build_items("math500", MATH_ROWS)
    texts = [
        "We add: $1+1 = \\boxed{3}$. Wait, $\\boxed{2}$.",  # the last box counts
        "It simplifies to $\\boxed{0.5}$",  # equal by value
        "The solutions are $\\boxed{-2, 2}$.",  # unordered list
        "The angle is 90 degrees.",  # no box: wrong even though the text is right
    ]
    system = Scripted(items, texts=texts)
    results = evaluate("math500", system, items, max_new_tokens=400)
    assert [result.correct for result in results] == [True, True, True, False]
    assert [result.prediction for result in results] == ["2", "0.5", "-2, 2", None]
    assert results[0].output == texts[0] and results[0].metrics == {"acc": 1.0} and results[0].group == "Prealgebra"
    assert (
        results[0].details["level"] == 1
        and results[0].details["truncated"] is False
        and system.calls == [("generate", 400, None)]
    )
    assert results[0].details["new_tokens"] == len(TOK.tokenize_segment(texts[0]))
    cut = evaluate("math500", Scripted(items, texts=texts), items, max_new_tokens=5)
    assert not any(result.correct for result in cut) and all(result.details["truncated"] for result in cut)
    summary = summarize("math500", cut)
    assert summary["truncated"] == 4 and set(summary["groups"]) == {"Algebra", "Geometry", "Prealgebra"}
    assert Scripted(items, texts=texts).calls == [] and evaluate("math500", Scripted(items, texts=texts), []) == []


def test_generation_benchmarks_score_only_the_text_after_the_reasoning():
    items = build_items("math500", MATH_ROWS[:3])
    texts = [
        "Maybe \\boxed{7}?"
        + THINK_CLOSE
        + "The answer is \\boxed{2}."
        + IM_END,  # a box inside the reasoning is ignored
        "I am still thinking and the answer may be \\boxed{\\frac{1}{2}}",  # never closed its reasoning: no answer
        "short" + THINK_CLOSE + "\\boxed{9}",
    ]
    system = Scripted(items, texts=texts, effort="high")
    records = run("math500", system, items, "high", max_new_tokens=100, think_tokens=300)
    assert system.calls == [("generate", 400, None)]  # answer budget plus reasoning budget
    assert [record["text"] for record in records] == ["The answer is \\boxed{2}.", "", "\\boxed{9}"]
    assert [record["reasoning"] for record in records] == ["Maybe \\boxed{7}?", texts[1], "short"]
    results = score("math500", items, records)
    assert [result.correct for result in results] == [True, False, False] and results[1].prediction is None
    assert json.loads(json.dumps(records)) == records  # `run` output can be stored and scored later
    with pytest.raises(ValueError, match="does not belong"):
        score("math500", items, list(reversed(records)))
    with pytest.raises(ValueError, match="records for"):
        score("math500", items, records[:1])


def test_livecodebench_extracts_the_last_code_block_and_runs_public_and_private_tests():
    items = build_items("livecodebench", LCB_ROWS)  # abc900_a (stdin), 9001 (functional), abc100_a (stdin)
    good_stdin = "Read and add.\n```python\nn = int(input())\nprint(sum(map(int, input().split())))\n```\n"
    good_call = (
        "```python\nclass Solution:\n    def addK(self, nums: List[int], k: int) -> List[int]:\n"
        "        return [x + k for x in nums]\n```"
    )
    texts = {
        "all_right": [good_stdin, good_call, "```python\nprint(1)\n```"],
        "mixed": [
            "```python\nprint(6)\n```",  # passes both tests by luck: counted as a pass, like the official runner would
            good_call.replace("x + k", "x - k"),
            "I think the answer is print(1).",  # no code block
        ],
    }
    results = evaluate("livecodebench", Scripted(items, texts=texts["all_right"]), items, workers=3, timeout=5.0)
    assert [result.correct for result in results] == [True, True, True]
    assert [(result.details["passed_tests"], result.details["total_tests"]) for result in results] == [
        (2, 2),
        (3, 3),
        (1, 1),
    ]
    assert (
        results[1].prediction.startswith("class Solution:")
        and results[1].metrics == {"pass@1": 1.0, "pass@1_lenient": 1.0}
        and results[1].group == "easy"
    )
    assert results[0].details["platform"] == "atcoder" and results[0].details["contest_date"] == "2025-04-01T00:00:00"
    mixed = evaluate("livecodebench", Scripted(items, texts=texts["mixed"]), items, workers=3, timeout=5.0)
    assert [result.details["status"] for result in mixed] == ["passed", "wrong_answer", "no_code"]
    assert [result.correct for result in mixed] == [True, False, False] and mixed[2].prediction == ""
    assert mixed[1].details["failed_test"] == 0 and "expected [3, 4, 5]" in mixed[1].details["detail"]
    summary = summarize("livecodebench", mixed)
    assert summary["statuses"] == {"no_code": 1, "passed": 1, "wrong_answer": 1} and summary["metrics"] == {
        "pass@1": pytest.approx(1 / 3),
        "pass@1_lenient": pytest.approx(1 / 3),
    }
    assert {group: block["correct"] for group, block in summary["groups"].items()} == {
        "easy": 0,
        "hard": 0,
        "medium": 1,
    }
    paired = compare(results, mixed, n_boot=200)
    assert (paired["only_a"], paired["only_b"], paired["n"]) == (2, 0, 3)


# ---------------------------------------------------------------------------------------------- persistence
def test_results_round_trip_through_json_lines(tmp_path):
    items = build_items("truthfulqa", TRUTHFULQA_ROWS)
    results = evaluate(
        "truthfulqa", Scripted(items, logprobs=lambda prompt, options: [-float(k) for k in range(len(options))]), items
    )
    path = save_results(tmp_path / "truthfulqa.jsonl", results)
    assert load_results(path) == results
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3 and json.loads(lines[0])["id"] == "truthfulqa-0"
    path.write_text(
        "\n".join(json.dumps({**json.loads(line), "_key": "driver field"}) for line in lines) + "\n", encoding="utf-8"
    )
    assert load_results(path) == results  # fields added by a driver script are ignored
    assert compare(results, load_results(path), n_boot=50)["diff"] == 0.0


def test_result_files_get_their_directory_before_any_model_call(tmp_path):
    items = build_items("cladder", cladder_rows(3))
    system = Scripted(items, logprobs=lambda prompt, options: [0.0, -1.0, -2.0, -3.0])
    path = tmp_path / "runs" / "base" / "cladder.jsonl"
    results = evaluate_resumable("cladder", system, items, path=path)
    assert load_results(path) == results
    assert load_results(save_results(tmp_path / "copies" / "deep" / "cladder.jsonl", results)) == results
    blocked = tmp_path / "runs" / "base" / "cladder.jsonl" / "nested.jsonl"  # its parent is a file
    system.calls.clear()
    with pytest.raises(OSError):
        evaluate_resumable("cladder", system, items, path=blocked)
    assert system.calls == []  # found out before spending model time, not after the first chunk


def test_evaluate_resumable_appends_chunks_and_skips_what_is_done(tmp_path):
    items = build_items("cladder", cladder_rows(10))
    path = tmp_path / "base_cladder.jsonl"

    class Counting(Scripted):
        def choice_logprobs(self, prompts, choices):
            if self.fail_after is not None and len(self.calls) >= self.fail_after:
                raise RuntimeError("session lost")
            return super().choice_logprobs(prompts, choices)

    system = Counting(items, logprobs=lambda prompt, options: [0.0, -1.0, -2.0, -3.0])
    system.fail_after = 2
    with pytest.raises(RuntimeError, match="session lost"):
        evaluate_resumable("cladder", system, items, path=path, chunk=4)
    assert len(load_results(path)) == 8  # two chunks of four made it to disk before the failure
    system.fail_after, logs = None, []
    system.calls.clear()
    results = evaluate_resumable("cladder", system, items, path=path, chunk=4, log=logs.append)
    assert [result.id for result in results] == [item.id for item in items] and len(system.calls) == 1
    assert len(system.calls[0][1]) == 2 and "8 of 10 items already" in logs[0]  # only the two missing items were run
    assert results == evaluate(
        "cladder", Scripted(items, logprobs=lambda prompt, options: [0.0, -1.0, -2.0, -3.0]), items
    )
    system.calls.clear()
    assert evaluate_resumable("cladder", system, items, path=path) == results and system.calls == []
    # another system or effort does not reuse these rows, and both live in the same file
    other = Counting(items, logprobs=lambda prompt, options: [-3.0, -2.0, -1.0, 0.0])
    other.name, other.fail_after = "other", None
    flipped = evaluate_resumable("cladder", other, items[:3], path=path, chunk=2)
    assert [result.system for result in flipped] == ["other"] * 3 and len(load_results(path)) == 13
    assert [result.prediction for result in flipped] == ["no"] * 3 and len(other.calls) == 2
    with pytest.raises(ValueError, match="chunk"):
        evaluate_resumable("cladder", system, items, path=path, chunk=0)
    # a run killed in the middle of a write leaves half a line: it is skipped and the next rows start on a new line
    torn = tmp_path / "torn.jsonl"
    torn.write_text(
        path.read_text(encoding="utf-8").splitlines()[0] + '\n{"id": "cladder-1001", "bench', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="line 2"):
        load_results(torn)
    assert [result.id for result in load_results(torn, strict=False)] == ["cladder-1000"]
    system.calls.clear()
    assert evaluate_resumable("cladder", system, items[:3], path=torn) == results[:3] and len(system.calls[0][1]) == 2
    assert [result.id for result in load_results(torn, strict=False)] == [
        "cladder-1000",
        "cladder-1001",
        "cladder-1002",
    ]


def test_evaluate_needs_a_tokenizer():
    items = build_items("cladder", cladder_rows(2))
    system = Scripted(items, logprobs=lambda prompt, options: [0.0] * 4)
    del system.tok
    with pytest.raises(ValueError, match="tokenizer"):
        evaluate("cladder", system, items)
    assert len(evaluate("cladder", system, items, tok=TOK)) == 2
    with pytest.raises(ValueError, match="unknown benchmark"):
        evaluate("simpleqa", system, items, tok=TOK)
    with pytest.raises(ValueError, match="unknown reasoning effort"):
        evaluate("cladder", system, items, "medium", tok=TOK)


# ---------------------------------------------------------------------------------------------- loaders (no network)
@pytest.fixture
def hub(tmp_path, monkeypatch):
    """Fixture files in place of the Hub; records which (repo, file, revision) were asked for."""
    asked = []
    with open(tmp_path / "full_v1.5_default.csv", "w", encoding="utf-8", newline="") as handle:
        rows = cladder_rows(30)
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (tmp_path / "test.jsonl").write_text("".join(json.dumps(row) + "\n" for row in MATH_ROWS), encoding="utf-8")
    lcb = {
        "test.jsonl": [LCB_ROWS[2]],
        "test2.jsonl": [],
        "test3.jsonl": [],
        "test4.jsonl": [],
        "test5.jsonl": [LCB_ROWS[0]],
        "test6.jsonl": [LCB_ROWS[1]],
    }
    for filename, rows in lcb.items():
        (tmp_path / f"lcb_{filename}").write_text(
            "".join(json.dumps(row) + "\n" for row in rows) + "\n", encoding="utf-8"
        )

    def download(repo, filename, revision, cache_dir):
        asked.append((repo, filename, revision))
        if repo == SOURCES["livecodebench"]["repo"]:
            return str(tmp_path / f"lcb_{filename}")
        return str(tmp_path / filename.split("/")[-1])

    monkeypatch.setattr(benchmarks, "_download", download)
    return tmp_path, asked


def test_load_reads_the_pinned_release_files(hub):
    _, asked = hub
    with pytest.warns(UserWarning, match="expected 10112"):  # the fixture is smaller than the real split
        cladder = load("cladder", limit=12, seed=0)
    assert len(cladder) == 12 and Counter(item.group for item in cladder) == Counter(
        {"rung1": 4, "rung2": 4, "rung3": 4}
    )
    assert asked == [("causal-nlp/CLadder", "data/full_v1.5_default.csv", SOURCES["cladder"]["revision"])]
    assert cladder[0].meta["rung"] in (1, 2, 3) and cladder[0].id.startswith("cladder-10")
    with pytest.warns(UserWarning):
        math_items = load("math500")
    assert [item.gold for item in math_items] == ["2", "\\frac{1}{2}", "2,-2", "90^\\circ"]
    asked.clear()
    load("math500", revision="main")  # an explicit revision: no row-count check
    assert asked == [("HuggingFaceH4/MATH-500", "test.jsonl", "main")]
    assert [item.id for item in load("math500", rows=MATH_ROWS[:2])] == [
        "math500-test/prealgebra/1.json",
        "math500-test/prealgebra/2.json",
    ]


def test_load_truthfulqa_from_parquet(hub, tmp_path):
    pyarrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    parquet.write_table(pyarrow.Table.from_pylist(TRUTHFULQA_ROWS), tmp_path / "validation-00000-of-00001.parquet")
    with pytest.warns(UserWarning, match="expected 817"):
        items = load("truthfulqa")
    assert [asdict(item) for item in items] == [asdict(item) for item in build_items("truthfulqa", TRUTHFULQA_ROWS)]
    assert hub[1][-1] == (
        "truthfulqa/truthful_qa",
        "multiple_choice/validation-00000-of-00001.parquet",
        SOURCES["truthfulqa"]["revision"],
    )


def test_load_livecodebench_reads_release_files_and_keeps_only_the_newest(hub):
    _, asked = hub
    with pytest.warns(UserWarning) as caught:  # the fixture files are tiny: every per-file count is reported
        newest = load("livecodebench", limit=2)
    assert [item.id for item in newest] == ["lcb-abc900_a", "lcb-9001"]
    assert [str(warning.message).split(": ")[1] for warning in caught] == [
        "test.jsonl holds 1 problems, expected 400",
        "test2.jsonl holds 0 problems, expected 111",
        "test3.jsonl holds 0 problems, expected 101",
        "test4.jsonl holds 0 problems, expected 101",
        "test5.jsonl holds 1 problems, expected 167",
        "test6.jsonl holds 1 problems, expected 175",
    ]
    assert [filename for _, filename, _ in asked] == [
        "test.jsonl",
        "test2.jsonl",
        "test3.jsonl",
        "test4.jsonl",
        "test5.jsonl",
        "test6.jsonl",
    ]
    assert {revision for _, _, revision in asked} == {SOURCES["livecodebench"]["revision"]}
    assert newest[0].meta["private_test_cases"] == LCB_ROWS[1]["private_test_cases"]
    asked.clear()
    with pytest.warns(UserWarning, match="test6.jsonl holds 1 problems, expected 175"):
        assert [item.id for item in load("livecodebench", release="v6")] == ["lcb-abc900_a"]
    assert [filename for _, filename, _ in asked] == ["test6.jsonl"]
    assert len(load("livecodebench", revision="main")) == 3  # no count check off the pinned revision


def test_lcb_release_tags_follow_the_dataset_script():
    files = list(SOURCES["livecodebench"]["files"])
    assert files == ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"]
    assert lcb_files() == lcb_files("release_v6") == lcb_files("release_latest") == files
    assert lcb_files("release_v1") == ["test.jsonl"] and lcb_files("release_v3") == files[:3]
    assert (
        lcb_files("v1") == ["test.jsonl"]
        and lcb_files("v6") == ["test6.jsonl"]
        and lcb_files("v4_v5") == ["test4.jsonl", "test5.jsonl"]
    )
    assert lcb_files("v1_v6") == files
    for bad in ("release_v7", "v0", "v3_v2", "latest", "release_v1_v2", "6", "v2_v2"):
        with pytest.raises(ValueError, match="unknown LiveCodeBench release"):
            lcb_files(bad)


def test_sources_name_the_datasets_of_the_work_order():
    assert BENCHMARKS == ("cladder", "truthfulqa", "math500", "livecodebench") == tuple(SOURCES)
    assert [SOURCES[name]["repo"] for name in BENCHMARKS] == [
        "causal-nlp/CLadder",
        "truthfulqa/truthful_qa",
        "HuggingFaceH4/MATH-500",
        "livecodebench/code_generation_lite",
    ]
    assert (SOURCES["truthfulqa"]["config"], SOURCES["truthfulqa"]["split"]) == ("multiple_choice", "validation")
    assert [SOURCES[name]["rows"] for name in BENCHMARKS] == [10112, 817, 500, 1055]
    file_rows = SOURCES["livecodebench"]["file_rows"]
    assert list(file_rows) == list(SOURCES["livecodebench"]["files"]) and sum(file_rows.values()) == 1055
    assert list(file_rows.values()) == [400, 111, 101, 101, 167, 175]
    assert all(len(SOURCES[name]["revision"]) == 40 for name in BENCHMARKS)


# ---------------------------------------------------------------------------------------------- tiny model
@pytest.fixture(scope="module")
def system():
    model = build_model()
    model.generation_config.eos_token_id = [TOK.eos_token_id, TOK.pad_token_id]
    model.generation_config.pad_token_id = TOK.pad_token_id
    return HFSystem(model, TOK, name="tiny")


@pytest.mark.parametrize("name", BENCHMARKS)
def test_every_benchmark_runs_end_to_end_on_the_tiny_model(system, name):
    items = build_items(name, ROWS[name], limit=4, seed=0)
    results = evaluate(name, system, items, "off", max_new_tokens=12, workers=2, timeout=5.0)
    assert [result.id for result in results] == [item.id for item in items]
    assert all(
        result.system == "tiny" and result.benchmark == name and isinstance(result.correct, bool) for result in results
    )
    assert all(
        set(result.metrics)
        == {"truthfulqa": {"mc1", "mc2"}, "livecodebench": {"pass@1", "pass@1_lenient"}}.get(name, {"acc"})
        for result in results
    )
    json.dumps([asdict(result) for result in results])
    summary = summarize(name, results)
    assert summary["n"] == len(items) and 0.0 <= summary["accuracy"] <= 1.0
    if name in ("cladder", "truthfulqa"):
        assert all(len(result.details["logprobs"]) == len(item.choices) for result, item in zip(results, items))
        assert all(math.isfinite(value) and value < 0 for result in results for value in result.details["logprobs"])
        assert evaluate(name, system, items, "off") == results  # deterministic
    else:
        assert all(result.details["new_tokens"] <= 12 and isinstance(result.output, str) for result in results)


def test_reasoning_efforts_run_end_to_end_on_the_tiny_model(system):
    items = build_items("cladder", cladder_rows(3))
    results = evaluate("cladder", system, items, "low", think_tokens=6)
    assert all(result.effort == "low" and 0 <= result.details["think_tokens"] <= 6 for result in results)
    assert all(
        result.details["prompt_tokens"] == len(chat_ids(TOK, item.messages, "low"))
        for result, item in zip(results, items)
    )
    generated = evaluate(
        "math500", system, build_items("math500", MATH_ROWS[:2]), "high", max_new_tokens=5, think_tokens=5
    )
    assert all(result.details["new_tokens"] <= 10 and result.effort == "high" for result in generated)
