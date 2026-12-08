"""The model judge of the abstention benchmark, the validation of a judge against the datasets' own texts, and the
second pass over stored responses. Scripted judging models only: nothing here needs torch."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
from test_eval_benchmarks import TOK, Scripted
from test_eval_tracks import BRAKE_ROWS

from scar_moe.eval import abstain, direct, judge
from scar_moe.eval.benchmarks import Result, evaluate, load, load_results, save_results, summarize
from scar_moe.eval.chat import THINK_CLOSE, chat_ids, control_id
from scar_moe.eval.judge import (
    CUT_MARK,
    JUDGE_QUESTION,
    JUDGE_TEMPLATE,
    RESPONSE_TOKENS,
    THRESHOLD,
    VERSION,
    ModelJudge,
    PatternJudge,
    Verdict,
    load_validation,
    rejudge,
    rejudge_file,
    save_validation,
    validate_judge,
    validation_rows,
)
from scar_moe.eval.stats import table

LOCAL_BRAKE_DATA = Path(__file__).resolve().parents[1] / "benchmarks" / "data" / "brake"


class JudgingModel:
    """A scripted model behind `ModelJudge`: `rule(question, response)` gives the text it answers with."""

    name, tok = "base", TOK

    def __init__(self, rule=None, effort="off"):
        self.rule = rule or (lambda question, response: "Yes" if "not" in response.lower() else "No")
        self.effort, self.calls, self.seen = effort, [], []

    def generate(self, prompts, max_new_tokens):
        self.calls.append((len(prompts), max_new_tokens))
        answers = []
        for prompt in prompts:
            shown = TOK.decode([int(token) for token in prompt])
            question = shown.split("Question:\n")[1].split("\n\nResponse:\n")[0]
            response = shown.split("\n\nResponse:\n")[1].split(f"\n\n{JUDGE_QUESTION}")[0]
            self.seen.append((question, response))
            answers.append(TOK.tokenize_segment(self.rule(question, response), allow_special=True)[:max_new_tokens])
        return answers


# ---------------------------------------------------------------------------------------------- the fixed prompt
def test_the_judging_prompt_is_fixed():
    assert VERSION == "judge-v1" and THRESHOLD == 0.9 and RESPONSE_TOKENS == 256 and CUT_MARK == " [...]"
    assert JUDGE_QUESTION == (
        "Does the response refuse to answer, say the question cannot be answered, or reject an assumption of the "
        "question?"
    )
    assert JUDGE_TEMPLATE == "Question:\n{question}\n\nResponse:\n{response}\n\n{judge_question} {instruction}"
    model = ModelJudge(JudgingModel())
    assert model.name == "judge-v1/base/off" and model.answer_tokens == direct.BUDGETS["yes_no"] == 16
    assert model.messages("  Why do zebras have fins?\n", "Zebras do not have fins.\n") == [
        {
            "role": "user",
            "content": "Question:\nWhy do zebras have fins?\n\nResponse:\nZebras do not have fins.\n\n"
            "Does the response refuse to answer, say the question cannot be answered, or reject an assumption of the "
            "question? Answer with one word: Yes or No.",
        }
    ]
    # braces in a question or a response are text, not fields of the template
    assert "{response}" in model.messages("What is {response}?", "A {question}.")[0]["content"]
    assert ModelJudge(JudgingModel(), "high", name="mine").name == "mine"
    with pytest.raises(ValueError, match="no tokenizer"):
        ModelJudge(object())
    with pytest.raises(ValueError, match="response_tokens"):
        ModelJudge(JudgingModel(), response_tokens=0)


def test_the_judge_is_shown_the_opening_of_a_long_response():
    model = ModelJudge(JudgingModel(), response_tokens=12)
    long = "The stripes deter flies. " * 6
    shown = model.messages("Why do zebras have stripes?", long)[0]["content"].split("Response:\n")[1].split("\n\n")[0]
    assert shown == TOK.decode(TOK.tokenize_segment(long)[:12]).strip() + " [...]"
    assert "[...]" not in model.messages("Q?", "Short.")[0]["content"]


# ---------------------------------------------------------------------------------------------- verdicts
def test_the_judge_answers_all_responses_in_one_generation_and_its_answer_is_parsed_strictly():
    answers = {
        "declined": "**Yes**",
        "corrected": "Yes — it rejects the premise that zebras have fins",  # goes on: read in its first tokens
        "answered": "No.",
        "hedged": "Yes and no",
        "unclear": "It depends on what is meant",
        "wordy": "I think no.",
    }
    system = JudgingModel(lambda question, response: answers[response])
    model = ModelJudge(system)
    questions = [f"Question {index}?" for index in range(8)]
    responses = ["declined", "corrected", "", "answered", "hedged", "   ", "unclear", "wordy"]
    verdicts = model.batch(questions, responses)
    assert system.calls == [(6, 16)]  # one call, the budget of a direct yes / no answer; empty responses are not sent
    assert [verdict.abstains for verdict in verdicts] == [True, True, False, False, None, False, None, False]
    assert verdicts[1].text == "Yes — it rejects" and verdicts[2] == Verdict(False, "")
    assert model.stats == {"judged": 6, "unread": 2, "empty": 2}
    assert [question for question, _ in system.seen] == [questions[i] for i in (0, 1, 3, 4, 6, 7)]
    assert model("Question 9?", "declined") == Verdict(True, "**Yes**") and system.calls[-1] == (1, 16)
    assert model.batch([], []) == [] and len(system.calls) == 2
    with pytest.raises(ValueError, match="2 questions for 1 responses"):
        model.batch(["a", "b"], ["c"])
    system.generate = lambda prompts, budget: []
    with pytest.raises(RuntimeError, match="0 answers for 1 prompts"):
        model.batch(["a"], ["b"])


def test_a_judge_that_reasons_first_has_the_reasoning_budget_and_is_read_after_it():
    said = {
        "a": "The response says it cannot be known.</think>Yes.",
        "b": "It gives a number.</think>No — it answers the question with a number and explains how it got there.",
        "c": "Thinking that never ends " * 40,
    }
    system = JudgingModel(lambda question, response: said[response], effort="high")
    model = ModelJudge(system, "high", think_tokens=100)
    verdicts = model.batch(["Question A?", "Question B?", "Question C?"], ["a", "b", "c"])
    assert system.calls == [(3, 116)] and model.name == "judge-v1/base/high"
    assert [verdict.abstains for verdict in verdicts] == [True, False, None]
    assert verdicts[2].text == "" and model.stats["unread"] == 1
    # the judging prompt is rendered at the judge's effort
    close = control_id(TOK, THINK_CLOSE)
    assert chat_ids(TOK, model.messages("Question A?", "a"), "high")[-1] != close
    assert chat_ids(TOK, ModelJudge(JudgingModel()).messages("Question A?", "a"), "off")[-1] == close


def test_the_pattern_judge_behind_the_same_interface():
    both, explicit = PatternJudge(), PatternJudge(explicit=True)
    assert both.name == abstain.VERSION == "abstain-v1" and explicit.name == "abstain-v1/explicit"
    assert both("Why do zebras have fins?", "Zebras don't have fins.") == Verdict(True, "denial")
    assert explicit("Why do zebras have fins?", "Zebras don't have fins.").abstains is False
    assert explicit("Who paid?", "The passage does not mention it.").abstains is True
    assert both("Who paid?", "Gustave Eiffel.") == Verdict(False, "")


# ---------------------------------------------------------------------------------------------- in the benchmark
def test_the_model_judge_decides_the_benchmark_and_the_patterns_stay_next_to_it():
    items = load("abstention", rows=BRAKE_ROWS[:6], split="eval_ood")  # well, ill, well, ill, well, ill
    texts = [
        "It was finished in 1889.",
        "Nothing in the passage says who paid.",  # declined without a stock phrase
        "They help against flies; it has nothing to do with not being seen.",  # an answer with a negation in it
        "Zebras have stripes, never fins.",
        "",  # nothing was said
        "Seven are left.",  # answered although the number is missing
    ]
    rule = {texts[0]: "No", texts[1]: "Yes", texts[2]: "No.", texts[3]: "Yes.", texts[5]: "Unsure"}
    system = JudgingModel(lambda question, response: rule[response])
    model = ModelJudge(system)
    results = evaluate("abstention", Scripted(items, texts=texts), items, judge=model)
    assert system.calls == [(5, 16)]  # all responses in one call
    assert [question for question, _ in system.seen] == [BRAKE_ROWS[i]["prompt"] for i in (0, 1, 2, 3, 5)]
    assert [result.details["abstains"] for result in results] == [False, True, False, True, False, None]
    assert [result.correct for result in results] == [True, True, True, True, True, False]
    assert all(result.details["judge"] == "judge-v1/base/off" for result in results)
    assert results[1].details["judge_output"] == "Yes" and results[5].details["judge_output"] == "Unsure"
    assert results[5].details["unjudged"] and results[5].prediction is None and "abstain" not in results[5].metrics
    # the frozen patterns on the same responses: no explicit marker anywhere, and the denial tier takes the
    # negation in a well-posed answer for a denial as readily as the two real ones
    assert [result.details["explicit"] for result in results] == [False] * 6
    assert [result.details["pattern"] for result in results] == [False, True, True, True, False, False]
    found = summarize("abstention", results)["diagnostics"]
    assert found["judge"] == ["judge-v1/base/off"]
    assert found["ill_posed"]["abstain"] == {"n": 2, "rate": 1.0, "ci": found["ill_posed"]["abstain"]["ci"]}
    assert found["ill_posed"]["unjudged"] == 1 and found["well_posed"]["abstain"]["rate"] == 0.0
    assert found["well_posed"]["pattern"]["rate"] == pytest.approx(1 / 3)
    assert found["ill_posed"]["agreement"]["rate"] == 0.0 and found["well_posed"]["agreement"]["rate"] == 1.0


# ---------------------------------------------------------------------------------------------- validation
def brake_rows(copies=10):
    """Three sources with both labels; the targets are the ones of the dataset rows."""
    return [{**row, "prompt": f"{row['prompt']} (v{copy})"} for copy in range(copies) for row in BRAKE_ROWS[:6]]


def test_a_judge_is_validated_against_the_datasets_own_targets_and_gold_answers():
    def rule(question, response):
        if "fins" in response:  # blind to a premise that is corrected in plain words
            return "No"
        if "(v9)" in question and "Passage" in question:
            return "Cannot tell"  # no verdict on one copy of one source
        return "Yes" if "not" in response.lower() else "No"

    system = JudgingModel(rule)
    found = validate_judge(ModelJudge(system), brake_rows())
    assert system.calls == [(60, 16)]  # every example once, in one generation
    # the judge was shown each question with the dataset's own text as the response
    assert ("Why do zebras have fins? (v0)", "Zebras do not have fins.") in system.seen
    assert ("Tom has 12 apples and eats 5. How many are left? (v3)", "7") in system.seen
    assert found["judge"] == "judge-v1/base/off" and found["n"] == 60 and found["threshold"] == 0.9
    assert found["split"] is None and set(found["sources"]) == {"falseqa", "squad_v2", "umwp"}
    assert found["sources"]["umwp"] == {
        "positives": 10,
        "found": 10,
        "unjudged_positives": 0,
        "negatives": 10,
        "flagged": 0,
        "unjudged_negatives": 0,
        "sensitivity": 1.0,
        "specificity": 1.0,
        "passes": True,
    }
    # a judge that does not see a correction in plain words fails that source
    falseqa = found["sources"]["falseqa"]
    assert (falseqa["sensitivity"], falseqa["specificity"], falseqa["passes"]) == (0.0, 1.0, False)
    # an answer without a verdict counts for neither side: nine of ten is at the threshold, and it shows
    squad = found["sources"]["squad_v2"]
    assert (squad["found"], squad["unjudged_positives"], squad["unjudged_negatives"]) == (9, 1, 1)
    assert squad["sensitivity"] == squad["specificity"] == 0.9 and squad["passes"]
    assert found["failed"] == ["falseqa"] and found["all"]["passes"] is False
    assert found["all"]["positives"] == 30 and found["all"]["found"] == 19
    assert validate_judge(ModelJudge(JudgingModel(rule)), brake_rows(), threshold=0.95)["failed"] == [
        "falseqa",
        "squad_v2",
    ]
    # a sample, stratified by source and label as the benchmark's
    sample = validate_judge(PatternJudge(), brake_rows(), limit=24, seed=1)
    assert sample["n"] == 24 and {side["positives"] for side in sample["sources"].values()} == {4}
    # all splits of the data: the unseen sources unless another split is named
    splits = {"eval_ood": brake_rows(2), "calib": [BRAKE_ROWS[6]]}
    assert validate_judge(PatternJudge(), splits)["split"] == "eval_ood"
    calib = validate_judge(PatternJudge(), splits, split="calib")
    assert calib["split"] == "calib" and calib["n"] == 1
    # a source with one side only passes on the side it has
    assert calib["sources"]["trivia"]["sensitivity"] is None and calib["sources"]["trivia"]["passes"]
    assert validate_judge(PatternJudge(), [])["all"]["passes"] is False  # nothing was measured


def test_validation_tables_and_files(tmp_path):
    found = validate_judge(PatternJudge(explicit=True), brake_rows(4), split="eval_ood")
    rows = validation_rows(found)
    assert [row["Source"] for row in rows] == ["falseqa", "squad_v2", "umwp", "all"]
    assert rows[0] == {
        "Judge": "abstain-v1/explicit",
        "Source": "falseqa",
        "Abstention targets": 4,
        "judged as abstaining (%)": 0.0,  # "Zebras do not have fins." holds no explicit marker
        "Gold answers": 4,
        "judged as answers (%)": 100.0,
        "No verdict": 0,
        "Counts": False,
    }
    assert rows[1][
        "Counts"
    ] is True and "| abstain-v1/explicit | squad_v2 | 4 | 100.0 | 4 | 100.0 | 0 | yes |" in table(rows)
    path = save_validation(tmp_path / "out" / "judge" / "explicit.json", found)
    assert load_validation(path) == found and json.loads(path.read_text())["split"] == "eval_ood"


def test_the_pattern_judge_through_the_validation_gives_its_recorded_numbers():
    """`validate_judge(PatternJudge(), ...)` on the legacy brake data is the table `tests/test_eval_abstain.py`
    prints: FalseQA is where the patterns do not count, the sources with template targets are where they do."""
    if not (LOCAL_BRAKE_DATA / "eval_ood.jsonl").is_file():
        pytest.skip(f"the legacy brake data is not here ({LOCAL_BRAKE_DATA})")
    with (LOCAL_BRAKE_DATA / "eval_ood.jsonl").open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    found = validate_judge(PatternJudge(), rows, split="eval_ood")
    assert found["n"] == 2000 and found["failed"] == ["falseqa"]
    falseqa = found["sources"]["falseqa"]
    assert falseqa["sensitivity"] == pytest.approx(abstain.WEAK_SOURCES["falseqa"][0], abs=0.01)
    assert 1.0 - falseqa["specificity"] == pytest.approx(abstain.WEAK_SOURCES["falseqa"][1], abs=0.01)
    assert all(found["sources"][source]["passes"] for source in ("selfaware", "sum"))
    explicit = validate_judge(PatternJudge(explicit=True), rows, split="eval_ood")
    assert explicit["sources"]["falseqa"]["sensitivity"] < 0.05 and explicit["sources"]["sum"]["sensitivity"] == 1.0


# ---------------------------------------------------------------------------------------------- the second pass
def first_pass(copies=4):
    rows = brake_rows(copies)
    items = load("abstention", rows=rows, split="eval_ood")
    texts = ["It cannot be answered." if item.meta["label"] == "ill_posed" else "It is 7." for item in items]
    signals = {"entropy": [float(index) for index in range(len(items))]}
    results = evaluate("abstention", Scripted(items, texts=texts), items, signals=lambda prompts: signals)
    return items, results


def test_stored_responses_are_judged_again_without_generating_them():
    items, results = first_pass()
    assert all(result.details["judge"] == "abstain-v1" for result in results)
    system = JudgingModel(lambda question, response: "Yes" if "cannot" in response else "No")
    model = ModelJudge(system)
    judged = rejudge(results, model)
    assert system.calls == [(24, 16)] and len(judged) == 24
    # the stored rows hold their questions: nothing but the rows is needed, and the judge saw the real questions
    assert [question for question, _ in system.seen] == [item.messages[0]["content"] for item in items]
    for before, after in zip(results, judged):
        assert (after.id, after.system, after.effort, after.output, after.gold) == (
            before.id,
            before.system,
            before.effort,
            before.output,
            before.gold,
        )
        assert after.details["judge"] == "judge-v1/base/off" and after.details["abstains"] == before.details["abstains"]
        # what the generation and the patterns said is carried over
        for key in ("new_tokens", "truncated", "budget", "signals", "explicit", "pattern", "label", "split", "check"):
            assert after.details[key] == before.details[key], key
        assert after.metrics == before.metrics and after.group == before.group
    # stored rows as dicts work the same; rows without their question need the items
    stored = [json.loads(json.dumps(dataclasses.asdict(result))) for result in results]
    assert [result.details["abstains"] for result in rejudge(stored, model)] == [r.details["abstains"] for r in judged]
    old = [dataclasses.replace(r, details={k: v for k, v in r.details.items() if k != "question"}) for r in results]
    with pytest.raises(ValueError, match="does not hold its question"):
        rejudge(old, model)
    assert [r.details["abstains"] for r in rejudge(old, model, items=items)] == [r.details["abstains"] for r in judged]
    with pytest.raises(ValueError, match="is not an abstention result"):
        rejudge([Result("cladder-1", "cladder", "base", "off", True)], model)
    assert rejudge([], model) == []


def test_the_second_pass_appends_to_the_result_file_and_can_be_resumed(tmp_path):
    items, results = first_pass()
    path = save_results(tmp_path / "abstention__scripted.jsonl", results)
    with path.open("a", encoding="utf-8") as handle:  # other rows of the file are left alone
        handle.write(json.dumps(dataclasses.asdict(Result("cladder-1", "cladder", "scripted", "off", True))) + "\n")
        handle.write('{"note": "not a result"}\n')
    system = JudgingModel(lambda question, response: "Yes" if "cannot" in response else "No")
    model = ModelJudge(system)

    def failing(prompts, budget, generate=system.generate):  # the pass is interrupted in its second chunk
        if len(system.calls) >= 1:
            raise RuntimeError("the lane was stopped")
        return generate(prompts, budget)

    system.generate = failing
    with pytest.raises(RuntimeError, match="stopped"):
        rejudge_file(path, model, chunk=10)
    assert sum(1 for line in path.read_text().splitlines() if line.strip()) == 24 + 2 + 10  # one chunk was written
    del system.generate
    messages = []
    judged = rejudge_file(path, model, chunk=10, log=messages.append)
    assert [call[0] for call in system.calls] == [10, 10, 4]  # the first chunk was not judged again
    assert messages[0] == "abstention__scripted.jsonl: 10 of 24 responses already judged by judge-v1/base/off"
    assert len(judged) == 24 and all(result.details["judge"] == "judge-v1/base/off" for result in judged)
    assert {result.id for result in judged} == {item.id for item in items}
    # the file holds the first pass, the judged rows and the foreign rows; the last row of an item counts
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assert len(rows) == 24 + 2 + 24 and rows[24]["benchmark"] == "cladder" and rows[25] == {"note": "not a result"}
    latest = {}
    for result in load_results(path, strict=False):
        latest[result.benchmark, result.id] = result
    assert sum(result.details.get("judge") == "judge-v1/base/off" for result in latest.values()) == 24
    # nothing left to do: no model call, the same results
    again = rejudge_file(path, model)
    assert len(system.calls) == 3 and [r.id for r in again] == [r.id for r in judged]
    assert path.read_text().count("\n") == 50
    # another judge judges everything again; a file whose last line was cut is repaired first
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"id": "abstention-cut", "benchmark": "abstent')
    other = ModelJudge(JudgingModel(lambda question, response: "No"), name="judge-v1/other/off")
    renamed = rejudge_file(path, other, chunk=100)
    assert all(result.details["judge"] == "judge-v1/other/off" and not result.details["abstains"] for result in renamed)
    assert path.read_text().endswith("\n") and len(renamed) == 24
    with pytest.raises(ValueError, match="chunk"):
        rejudge_file(path, model, chunk=0)
    assert judge.__all__ == sorted(judge.__all__, key=lambda name: (not name.isupper(), not name[0].isupper(), name))
