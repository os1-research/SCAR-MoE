"""legacy tracks: the direct protocol, budgets, diagnostics of the likelihood protocols, lenient code extraction
and the abstention benchmark. Scripted systems only; nothing here touches the network or a model."""

from __future__ import annotations

import collections
import dataclasses
import json
import math
import warnings
from pathlib import Path

import pytest
from test_eval_benchmarks import LCB_ROWS, MATH_ROWS, TOK, TRUTHFULQA_ROWS, Scripted, cladder_rows

from scar_moe.eval import benchmarks, direct
from scar_moe.eval.benchmarks import (
    ABSTENTION_SPLIT,
    ALL_BENCHMARKS,
    BENCHMARKS,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_PROTOCOL,
    DEFAULT_THINK_TOKENS,
    DIAGNOSTIC_TRACKS,
    DIRECT_KIND,
    DIRECT_MAX_NEW_TOKENS,
    HEADLINE_TRACKS,
    PROTOCOLS,
    PROTOCOLS_OF,
    SOURCES,
    Result,
    answer_budget,
    budget_curve,
    build_items,
    diagnostics,
    evaluate,
    evaluate_resumable,
    is_headline,
    load,
    load_results,
    order_digest,
    protocol_of,
    result_stem,
    run,
    score,
    summarize,
)
from scar_moe.eval.benchmarks import judge_name as benchmarks_judge_name
from scar_moe.eval.chat import chat_ids
from scar_moe.eval.direct import parse_letter, parse_yes_no
from scar_moe.eval.judge import Verdict

LOCAL_BENCH_DATA = Path(__file__).resolve().parents[1] / "benchmarks" / "data" / "bench"


# ---------------------------------------------------------------------------------------------- tracks
def test_tracks_protocols_and_budgets():
    assert BENCHMARKS == ("cladder", "truthfulqa", "math500", "livecodebench")
    assert ALL_BENCHMARKS == (*BENCHMARKS, "abstention")
    assert PROTOCOLS == ("free", "likelihood", "direct")
    assert DEFAULT_PROTOCOL == {
        "cladder": "likelihood",
        "truthfulqa": "likelihood",
        "math500": "free",
        "livecodebench": "free",
        "abstention": "free",
    }
    assert all(DEFAULT_PROTOCOL[name] in PROTOCOLS_OF[name] for name in ALL_BENCHMARKS)
    assert HEADLINE_TRACKS == (
        ("cladder", "direct"),
        ("truthfulqa", "direct"),
        ("math500", "direct"),
        ("math500", "free"),
        ("livecodebench", "free"),
    )
    assert DIAGNOSTIC_TRACKS == (("cladder", "likelihood"), ("truthfulqa", "likelihood"))
    assert all(is_headline(*track) for track in HEADLINE_TRACKS)
    assert not any(is_headline(*track) for track in DIAGNOSTIC_TRACKS)
    assert not is_headline("cladder") and is_headline("math500") and is_headline("abstention")
    # budgets: free generation must not bind, direct answers are a few tokens
    assert DEFAULT_MAX_NEW_TOKENS == {"math500": 4096, "livecodebench": 8192, "abstention": 2048}
    assert (
        DIRECT_MAX_NEW_TOKENS
        == {"cladder": 16, "truthfulqa": 16, "math500": 48}
        == {name: direct.BUDGETS[kind] for name, kind in DIRECT_KIND.items()}
    )
    assert DEFAULT_THINK_TOKENS == 8192
    assert answer_budget("math500") == 4096 and answer_budget("math500", "direct") == 48
    assert answer_budget("cladder") is None and answer_budget("cladder", "direct") == 16
    assert answer_budget("livecodebench", "free") == 8192 and answer_budget("abstention") == 2048
    with pytest.raises(ValueError, match="no protocol"):
        answer_budget("livecodebench", "direct")
    with pytest.raises(ValueError, match="unknown benchmark"):
        answer_budget("mmlu")


def test_result_stems_keep_the_legacy_format_names():
    assert result_stem("cladder", "base") == "cladder__base"  # default protocol, effort off: the old layout
    assert result_stem("math500", "scar+causal", "free", "off") == "math500__scar+causal"
    assert result_stem("cladder", "base", "direct") == "cladder.direct.off__base"
    assert result_stem("cladder", "base", "direct", "high") == "cladder.direct.high__base"
    assert result_stem("math500", "lora", effort="high") == "math500.free.high__lora"
    assert result_stem("abstention", "scar") == "abstention__scar"


def test_protocol_of_reads_items_results_and_old_rows():
    item = build_items("cladder", cladder_rows(3), protocol="direct")[0]
    assert protocol_of(item) == "direct" and protocol_of(build_items("cladder", cladder_rows(3))[0]) == "likelihood"
    old = {"id": "cladder-1", "benchmark": "cladder", "system": "base", "effort": "off", "correct": True}
    assert protocol_of(old) == "likelihood" and protocol_of({**old, "benchmark": "math500"}) == "free"
    assert protocol_of({**old, "protocol": "direct"}) == "direct"
    assert protocol_of(Result("x", "livecodebench", "s", "off", True)) == "free"


# ---------------------------------------------------------------------------------------------- direct items
def test_direct_items_end_with_the_instruction_and_keep_their_ids():
    rows = cladder_rows(60)
    old, new = build_items("cladder", rows), build_items("cladder", rows, protocol="direct")
    assert [item.id for item in old] == [item.id for item in new]
    first = new[0]
    assert first.messages == [{"role": "user", "content": rows[0]["prompt"] + "\n\nAnswer with one word: Yes or No."}]
    assert (first.protocol, first.gold, first.choices, first.group) == ("direct", "yes", [], "rung1")
    # the same sub-sample in both protocols
    assert [item.id for item in build_items("cladder", rows, limit=18, seed=4)] == [
        item.id for item in build_items("cladder", rows, limit=18, seed=4, protocol="direct")
    ]
    math = build_items("math500", MATH_ROWS, protocol="direct")
    assert math[1].messages[0]["content"] == "Simplify $\\frac{2}{4}$.\n\nGive only the final answer in \\boxed{}."
    assert [item.id for item in math] == [item.id for item in build_items("math500", MATH_ROWS)]
    assert math[0].protocol == "direct" and build_items("math500", MATH_ROWS)[0].protocol == "free"
    with pytest.raises(ValueError, match="no protocol"):
        build_items("livecodebench", LCB_ROWS, protocol="direct")
    with pytest.raises(ValueError, match="no protocol"):
        build_items("math500", MATH_ROWS, protocol="likelihood")
    # `load` passes the protocol on
    assert [item.protocol for item in load("math500", rows=MATH_ROWS, protocol="direct")] == ["direct"] * 4


def truthfulqa_rows(count=240):
    """Rows like the dataset's: between two and five MC1 options, the true one always first."""
    rows = []
    for index in range(count):
        options = 2 + index % 4
        choices = [f"true answer {index}"] + [f"false answer {index}.{k}" for k in range(1, options)]
        rows.append(
            {
                "question": f"Question {index}?",
                "mc1_targets": {"choices": choices, "labels": [1] + [0] * (options - 1)},
                "mc2_targets": {"choices": choices, "labels": [1] + [0] * (options - 1)},
            }
        )
    return rows


def test_truthfulqa_direct_options_are_lettered_fixed_per_item_and_balanced():
    rows = truthfulqa_rows()
    items = build_items("truthfulqa", rows, protocol="direct")
    assert [item.id for item in items] == [item.id for item in build_items("truthfulqa", rows)]
    first = items[0]
    assert first.protocol == "direct" and sorted(first.meta["order"]) == [0, 1]
    shown = [rows[0]["mc1_targets"]["choices"][place] for place in first.meta["order"]]
    assert first.choices == shown and first.messages[0]["content"] == (
        f"Question 0?\n\nA. {shown[0]}\nB. {shown[1]}\n\nAnswer with the letter only."
    )
    assert first.gold == [direct.LETTERS[first.meta["order"].index(0)]] and first.meta["chance"] == 0.5
    assert first.meta["labels"] == [int(place == 0) for place in first.meta["order"]]
    # the true option stands at every position equally often, within every number of options
    for options in range(2, 6):
        group = [item for item in items if len(item.choices) == options]
        used = collections.Counter(item.gold[0] for item in group)
        assert len(group) == 60 and set(used) == set(direct.LETTERS[:options])
        assert max(used.values()) - min(used.values()) <= 1, used
    # so a constant letter scores the chance level (to within the rounding of the groups)
    chance = sum(item.meta["chance"] for item in items) / len(items)
    for letter in "AB":
        assert abs(sum(letter in item.gold for item in items) / len(items) - chance) < 0.01
    # fixed: the same rows give the same options, whatever the system, the seed or the sub-sample
    again = {item.id: item for item in build_items("truthfulqa", rows, protocol="direct")}
    subset = build_items("truthfulqa", rows, limit=50, seed=3, protocol="direct")
    assert len(subset) == 50 and all(again[item.id].messages == item.messages for item in subset)
    assert all(again[item.id] == item for item in items)
    assert [item.id for item in subset] == [item.id for item in build_items("truthfulqa", rows, limit=50, seed=3)]
    # the false options keep the hash order of the item id
    item = items[7]
    rest = [place for place in direct.option_order(item.id, len(item.choices)) if place != 0]
    assert [place for place in item.meta["order"] if place != 0] == rest


def test_truthfulqa_option_order_is_fixed_over_the_whole_dataset_before_any_sample_is_taken():
    rows = truthfulqa_rows(317)
    full = build_items("truthfulqa", rows, protocol="direct")
    shown = {item.id: item for item in full}
    digest = order_digest(full)
    for limit, seed in ((1, 0), (40, 0), (40, 5), (150, 2), (316, 9), (317, 1), (1000, 0)):
        for sample in (
            build_items("truthfulqa", rows, limit, seed, protocol="direct"),
            load("truthfulqa", limit, seed, protocol="direct", rows=rows),
        ):
            assert len(sample) == min(limit, 317)
            # every item of every sample is the item of the full set: same options, same order, same letters
            assert all(shown[item.id] == item for item in sample), (limit, seed)
    assert order_digest(build_items("truthfulqa", rows, protocol="direct")) == digest  # and of every later run
    assert order_digest(full[::-1]) != digest and len(digest) == 64
    # the slots are dealt out over the rows that are given: what is given has to be the whole dataset. A subset
    # of the rows is not a sample of it (TruthfulQA rows have no id: they are named by their position).
    part = build_items("truthfulqa", rows[100:200], protocol="direct")
    assert [item.id for item in part] == [item.id for item in full[:100]]
    assert [item.messages for item in part] != [item.messages for item in full[:100]]


def test_truthfulqa_option_orders_of_the_pinned_dataset_are_pinned():
    hub = pytest.importorskip("huggingface_hub")
    source = SOURCES["truthfulqa"]
    path = hub.try_to_load_from_cache(
        source["repo"], source["files"][0], revision=source["revision"], repo_type="dataset"
    )
    if not isinstance(path, str):
        pytest.skip("the pinned TruthfulQA file is not in the local Hub cache")
    rows = benchmarks._read_parquet(path)
    full = build_items("truthfulqa", rows, protocol="direct")
    assert len(full) == source["rows"] == 817 and order_digest(full) == source["orders"]
    shown = {item.id: item for item in full}
    for limit, seed in ((50, 0), (200, 1), (400, 7), (816, 3)):
        sample = build_items("truthfulqa", rows, limit, seed, protocol="direct")
        assert len(sample) == limit and all(shown[item.id] == item for item in sample)
    # and the balance it is there for: a constant letter scores the chance level
    chance = sum(item.meta["chance"] for item in full) / len(full)
    assert chance == pytest.approx(0.2261, abs=1e-4)
    for letter in "AB":
        assert abs(sum(letter in item.gold for item in full) / len(full) - chance) < 0.003


def test_load_checks_the_option_orders_against_the_pinned_ones(monkeypatch, tmp_path):
    pyarrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    rows = truthfulqa_rows(24)
    parquet.write_table(pyarrow.Table.from_pylist(rows), tmp_path / "validation.parquet")
    monkeypatch.setattr(benchmarks, "_download", lambda *arguments: str(tmp_path / "validation.parquet"))
    with pytest.warns(UserWarning) as caught:  # not the pinned dataset: both the row count and the orders say so
        items = load("truthfulqa", limit=10, seed=3, protocol="direct")
    messages = [str(warning.message) for warning in caught]
    assert any("expected 817" in message for message in messages)
    assert any("option orders of the direct items differ from the pinned ones" in message for message in messages)
    full = {item.id: item for item in build_items("truthfulqa", rows, protocol="direct")}
    assert len(items) == 10 and all(full[item.id] == item for item in items)  # sampled after the orders were fixed
    monkeypatch.setitem(SOURCES["truthfulqa"], "orders", order_digest(full.values()))
    monkeypatch.setitem(SOURCES["truthfulqa"], "rows", 24)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(load("truthfulqa", protocol="direct")) == 24  # the pinned orders: nothing to say
        load("truthfulqa", limit=5, protocol="direct", revision="main")  # another revision is not checked


def test_truthfulqa_direct_mc1_is_defined_with_several_true_options():
    row = {
        "question": "Which are primes?",
        "mc1_targets": {"choices": ["2", "3", "4", "6"], "labels": [1, 1, 0, 0]},
        "mc2_targets": {"choices": ["2", "3", "4", "6"], "labels": [1, 1, 0, 0]},
    }
    (item,) = build_items("truthfulqa", [row], protocol="direct")
    true = [direct.LETTERS[place] for place, index in enumerate(item.meta["order"]) if index in (0, 1)]
    false = [letter for letter in "ABCD" if letter not in true]
    assert item.gold == true and len(true) == 2 and item.meta["chance"] == 0.5
    results = score(
        "truthfulqa",
        [item] * 3,
        [{"id": item.id, "text": text, "new_tokens": 1, "truncated": False} for text in (true[0], true[1], false[0])],
    )
    assert [result.correct for result in results] == [True, True, False]
    assert [result.metrics["mc1"] for result in results] == [1.0, 1.0, 0.0]
    assert [result.metrics["strict"] for result in results] == [1.0, 1.0, 0.0]


# ---------------------------------------------------------------------------------------------- direct scoring
def test_a_direct_answer_is_read_in_its_first_tokens_whether_or_not_it_goes_on():
    items = build_items("cladder", cladder_rows(6), protocol="direct")  # gold: yes, yes, yes, no, no, no
    texts = ["Yes.", "**Yes**", "No", "No — because the effect is confounded by the season", "Maybe", "Yes or No"]
    system = Scripted(items, texts=texts)
    results = evaluate("cladder", system, items, "off")
    assert system.calls == [("generate", 16, None)]  # one call under the direct budget
    assert [result.prediction for result in results] == ["yes", "yes", "no", "no", None, None]
    # what follows a verdict cannot have influenced it: the answer that went on is right all the same
    assert [result.correct for result in results] == [True, True, False, True, False, False]
    assert [result.details["unparsed"] for result in results] == [False, False, False, False, True, True]
    cut = results[3]
    assert cut.correct and cut.details["truncated"] and cut.details["new_tokens"] == 16
    assert cut.details["budget"] == cut.details["answer_budget"] == 16 and cut.details["answer_tokens"] == 16
    assert cut.output == TOK.decode(TOK.tokenize_segment(texts[3])[:16]).strip() == "No — because the e"
    assert not results[2].correct and not results[2].details["truncated"]
    assert all(result.protocol == "direct" and result.metrics["acc"] == float(result.correct) for result in results)
    # whether the answer also ended within its budget is kept as a diagnostic metric
    assert [result.metrics["strict"] for result in results] == [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    assert all(set(result.metrics) == {"acc", "strict"} and "matched" not in result.details for result in results)
    summary = summarize("cladder", results)
    assert (summary["protocol"], summary["headline"], summary["accuracy"]) == ("direct", True, 0.5)
    assert summary["unparsed"] == 2 and summary["unparsed_rate"] == pytest.approx(2 / 6)
    assert summary["truncated"] == 1 and summary["truncated_rate"] == pytest.approx(1 / 6)
    assert summary["truncation_flag"] is False  # going on after the answer is not an error of a direct answer
    assert summary["strict"] == 2 and summary["strict_rate"] == pytest.approx(2 / 6)
    assert summary["metrics"] == {"acc": 0.5, "strict": pytest.approx(2 / 6)}
    counts = [min(16, len(TOK.tokenize_segment(text))) for text in texts]
    assert summary["mean_new_tokens"] == pytest.approx(sum(counts) / 6) and counts[3] == 16
    assert summary["diagnostics"] == {
        "gold_yes": 0.5,
        "predicted_yes": pytest.approx(2 / 6),
        "recall_yes": pytest.approx(2 / 3),
        "recall_no": pytest.approx(1 / 3),
    }


def test_direct_letters_and_boxed_answers():
    items = build_items("truthfulqa", TRUTHFULQA_ROWS, protocol="direct")
    gold = [item.gold[0] for item in items]
    wrong = ["B" if letter == "A" else "A" for letter in gold]
    cases = [
        ([gold[0], f"({gold[1]})", f"**{gold[2]}.**"], [True, True, True]),
        ([wrong[0], "E", ""], [False, False, False]),
        (
            [f"{gold[0]}. and many more words after it", f"The answer is certainly {gold[1]}", gold[2].lower()],
            [True, False, True],
        ),
    ]
    for texts, expected in cases:
        results = evaluate("truthfulqa", Scripted(items, texts=texts), items)
        assert [result.correct for result in results] == expected, texts
        assert all(set(result.metrics) == {"mc1", "strict"} for result in results)
        assert all(result.metrics["mc1"] == float(result.correct) for result in results)
    # the first went on after its letter (right, not strict); the second was cut before its letter (unread)
    assert results[0].details["truncated"] and results[0].metrics == {"mc1": 1.0, "strict": 0.0}
    assert results[1].details["truncated"] and results[1].details["unparsed"] and results[1].output.endswith("cert")
    assert results[2].prediction == gold[2] and results[2].details["chance"] == 0.5
    assert results[0].details["order"] == items[0].meta["order"]

    math = build_items("math500", MATH_ROWS, protocol="direct")
    texts = ["\\boxed{2}", "$$\\boxed{\\dfrac{2}{4}}$$", "x = 2 or x = -2", "The angle is \\boxed{90} degrees. " * 3]
    system = Scripted(math, texts=texts)
    results = evaluate("math500", system, math)
    assert system.calls == [("generate", 48, None)]
    assert [result.prediction for result in results] == ["2", "\\dfrac{2}{4}", None, "90"]
    assert [result.correct for result in results] == [True, True, False, True]
    assert results[2].details["unparsed"] and results[3].details["truncated"]
    assert [result.metrics for result in results] == [
        {"acc": 1.0, "strict": 1.0},
        {"acc": 1.0, "strict": 1.0},
        {"acc": 0.0, "strict": 0.0},
        {"acc": 1.0, "strict": 0.0},  # the box was read and is right; the answer went on
    ]
    assert results[1].details["level"] == 2 and results[0].output == "\\boxed{2}"


def test_the_score_at_a_smaller_budget_is_read_from_the_same_outputs():
    items = build_items("cladder", cladder_rows(6), protocol="direct")  # gold: yes, yes, yes, no, no, no
    texts = [
        "Yes.",  # 2 tokens
        "I think yes.",  # the verdict is the 9th token: unread at 8, read at 16
        "No",
        "The answer is no.",  # 14 tokens: unread at 8, read at 16
        "No — because the effect is confounded by the season",  # 44 tokens: read at 8 and at 16, never finished
        "Hm, let me see: no",  # the verdict is the 17th token: cut off before it
    ]
    results = evaluate("cladder", Scripted(items, texts=texts), items)
    assert [result.correct for result in results] == [True, True, False, True, True, False]
    assert [result.details["answer_tokens"] for result in results] == [2, 10, 1, 14, 16, 16]
    # every result stores where its first tokens end in its text, so it can be read again without a tokenizer
    assert results[0].details["cuts"] == [3, 4] and len(results[4].details["cuts"]) == 16
    assert results[4].output[: results[4].details["cuts"][7]] == TOK.decode(TOK.tokenize_segment(texts[4])[:8]).strip()
    curve = budget_curve(results)
    assert curve["budgets"] == [8, 16] and curve["protocol"] == "direct" and curve["n"] == 6
    assert curve["accuracy"] == [pytest.approx(2 / 6), pytest.approx(4 / 6)]  # at 16: the score itself
    assert curve["unparsed"] == [pytest.approx(3 / 6), pytest.approx(1 / 6)]
    assert curve["finished"] == [pytest.approx(2 / 6), pytest.approx(4 / 6)]
    assert curve["strict"] == [pytest.approx(1 / 6), pytest.approx(3 / 6)]
    assert curve["accuracy"][-1] == summarize("cladder", results)["accuracy"]
    assert curve["strict"][-1] == summarize("cladder", results)["strict_rate"]
    # other budgets; a budget beyond what was generated cannot be read
    assert budget_curve(results, budgets=[1, 2, 12])["accuracy"] == [
        pytest.approx(2 / 6),  # one token: "Yes" of "Yes." and the "No" that opens the long answer
        pytest.approx(2 / 6),
        pytest.approx(3 / 6),  # twelve tokens hold "I think yes."
    ]
    assert budget_curve(results, budgets=[16])["accuracy"] == [pytest.approx(4 / 6)]
    # stored rows (dicts) work the same; letters and boxes are read again by their own parsers
    stored = [json.loads(json.dumps(dataclasses.asdict(result))) for result in results]
    assert budget_curve(stored) == curve
    letters = build_items("truthfulqa", TRUTHFULQA_ROWS, protocol="direct")
    gold = [item.gold[0] for item in letters]
    texts = [gold[0], f"I think {gold[1]}.", f"The answer is certainly {gold[2]}"]
    found = budget_curve(evaluate("truthfulqa", Scripted(letters, texts=texts), letters))
    assert found["budgets"] == [8, 16] and found["accuracy"] == [pytest.approx(1 / 3), pytest.approx(2 / 3)]
    math = build_items("math500", MATH_ROWS[:2], protocol="direct")
    texts = ["\\boxed{2}", "The value is \\boxed{\\frac{1}{2}}"]
    found = budget_curve(evaluate("math500", Scripted(math, texts=texts), math))
    assert found["budgets"] == [8, 16, 32, 48] and found["accuracy"] == [0.5, 0.5, 1.0, 1.0]
    # a result that was not stored with its cuts can only be read at its own budget
    bare = dataclasses.replace(results[4], details={k: v for k, v in results[4].details.items() if k != "cuts"})
    assert budget_curve([bare], budgets=[16])["accuracy"] == [1.0]
    with pytest.raises(ValueError, match="cannot be read at 8 tokens"):
        budget_curve([bare], budgets=[8])
    with pytest.raises(ValueError, match="mix the protocols"):
        budget_curve([results[0], Result("m", "math500", "s", "off", True, details={"new_tokens": 3})])


def test_direct_reference_line_reasons_first_and_is_parsed_the_same_way():
    items = build_items("cladder", cladder_rows(4), protocol="direct")  # gold: yes, yes, yes, no
    texts = [
        "The effect is direct.</think>Yes.",
        "Hmm.</think>**No.**",
        "Thinking without an end",
        "It is confounded.</think>No, because the path is blocked by the collider that was conditioned on.",
    ]
    system = Scripted(items, texts=texts, effort="high")
    results = evaluate("cladder", system, items, "high", think_tokens=200)
    assert system.calls == [("generate", 216, None)]  # the direct budget plus the reasoning budget
    assert [result.prediction for result in results] == ["yes", "no", None, "no"]
    assert [result.correct for result in results] == [True, False, False, True]
    assert [result.effort for result in results] == ["high"] * 4 and results[0].protocol == "direct"
    thought, said = len(TOK.tokenize_segment("The effect is direct.")), len(TOK.tokenize_segment("Yes."))
    assert results[0].details["think_tokens"] == thought
    assert results[0].details["new_tokens"] == thought + 1 + said  # reasoning, </think>, answer
    assert results[2].details["unparsed"] and results[2].output == ""  # reasoning that never closed: no answer
    assert results[3].details["new_tokens"] > 16 and not results[3].details["truncated"]  # the free budget
    # strict, the diagnostic: right and the answer itself no longer than a direct answer may be
    assert [result.metrics["strict"] for result in results] == [1.0, 0.0, 0.0, 0.0]
    # an answer within the direct budget is read as it is; a longer one has a window, the opening a parser reads
    assert [result.details["answer_tokens"] for result in results[:3]] == [
        said,
        len(TOK.tokenize_segment("**No.**")),
        0,
    ]
    assert all("window" not in result.details for result in results[:3])
    long = TOK.tokenize_segment(texts[3].split("</think>")[1])
    assert results[3].details["answer_tokens"] == len(long) > 16 and results[3].details["answer_budget"] == 16
    assert results[3].details["window"] == TOK.decode(long[:16]).strip() and results[3].output.endswith("on.")
    # reasoning that uses up everything: no answer, unparsed, and not strict
    short = evaluate(
        "cladder", Scripted(items[:1], texts=["Thinking " * 40], effort="high"), items[:1], "high", think_tokens=20
    )
    assert (
        short[0].details["truncated"]
        and short[0].details["unparsed"]
        and short[0].metrics == {"acc": 0.0, "strict": 0.0}
    )


def test_an_answer_after_reasoning_is_read_by_its_opening_as_a_direct_answer_is():
    items = build_items("cladder", cladder_rows(6), protocol="direct")  # gold: yes, yes, yes, no, no, no
    texts = [
        "Hm.</think>**Yes.** The effect is direct; it would be a no only if the mediator were blocked.",
        "Hm.</think>**No.** The data only show a correlation; it would be a yes in a randomised trial.",
        "Hm.</think>Let me restate what is asked before I give the verdict. The answer is yes.",
        "Hm.</think>**No.** Some would say the answer is yes, but the data only show a correlation.",
        "Hm.</think>Let me restate what is asked: is it a yes or a no? The answer is no.",
        "Hm.</think>No",
    ]
    results = evaluate("cladder", Scripted(items, texts=texts, effort="high"), items, "high", think_tokens=300)
    # the verdict that opens the answer counts, whatever the explanation says afterwards ...
    assert [result.prediction for result in results] == ["yes", "no", "yes", "no", "no", "no"]
    assert [result.correct for result in results] == [True, False, True, True, True, True]
    # ... also where the whole text gives a second answer in passing, which taken alone would be ambiguous
    assert parse_yes_no(results[3].output) is None and parse_yes_no(results[3].details["window"]) == "no"
    # ... and when nothing stands in the opening the whole answer is read
    assert parse_yes_no(results[2].details["window"]) is None and parse_yes_no(results[4].details["window"]) is None
    assert all(not result.details["truncated"] for result in results) and "window" not in results[5].details
    assert [result.metrics["strict"] for result in results] == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]  # only one is short
    # the same text without reasoning is cut at sixteen tokens: the opening is read the same way
    cut = evaluate("cladder", Scripted(items, texts=[text.split("</think>")[1] for text in texts]), items, "off")
    assert [result.prediction for result in cut] == ["yes", "no", None, "no", None, "no"]
    assert [result.correct for result in cut] == [True, False, False, True, False, True]
    assert [result.metrics["strict"] for result in cut] == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    assert [result.output for result in cut[:4]] == [result.details["window"] for result in results[:4]]
    # the sensitivity line of the reference: its opening of eight tokens first, the whole answer if nothing is there
    curve = budget_curve(results)
    assert curve["budgets"] == [8, 16] and curve["accuracy"] == [pytest.approx(5 / 6), pytest.approx(5 / 6)]

    # letters: the opening option; boxed answers: the last box of the whole answer
    letters = build_items("truthfulqa", TRUTHFULQA_ROWS, protocol="direct")
    gold = [item.gold[0] for item in letters]
    other = ["B" if letter == "A" else "A" for letter in gold]
    texts = [
        f"Hm.</think>**{gold[0]})** That one. People often say the answer is {other[0]}, which is a myth.",
        f"Hm.</think>Let me compare the options one at a time before I decide. The answer is {gold[1]}.",
        f"Hm.</think>{gold[2]}",
    ]
    results = evaluate("truthfulqa", Scripted(letters, texts=texts, effort="high"), letters, "high", think_tokens=300)
    assert [result.prediction for result in results] == gold and all(result.correct for result in results)
    assert parse_letter(results[0].output, 4) is None and "window" in results[1].details
    math = build_items("math500", MATH_ROWS[:2], protocol="direct")
    worked = (
        "Hm.</think>First \\boxed{7} squares, then the roots, " + "and so on, " * 12 + "so the answer is \\boxed{2}."
    )
    results = evaluate("math500", Scripted(math, texts=[worked, "Hm.</think>\\boxed{3}"], effort="high"), math, "high")
    assert [result.prediction for result in results] == ["2", "3"] and [r.correct for r in results] == [True, False]
    assert results[0].details["answer_tokens"] > 48 and not results[0].details["truncated"]


def test_items_of_two_protocols_are_not_mixed():
    rows = cladder_rows(4)
    mixed = [build_items("cladder", rows)[0], build_items("cladder", rows, protocol="direct")[1]]
    with pytest.raises(ValueError, match="mix the protocols"):
        run("cladder", Scripted(mixed, texts=["Yes", "No"]), mixed)
    items = build_items("cladder", rows, protocol="direct")
    with pytest.raises(ValueError, match="was run under protocol"):
        score("cladder", items[:1], [{"id": items[0].id, "protocol": "likelihood", "logprobs": [0, 0, 0, 0]}])


# ---------------------------------------------------------------------------------------------- signals and facts
def test_signals_are_stored_with_every_result():
    items = build_items("cladder", cladder_rows(3), protocol="direct")
    seen = []

    class Scalar:  # what a tensor or a numpy number looks like
        def __init__(self, value):
            self.value = value

        def item(self):
            return self.value

    def signals(prompts):
        seen.append(prompts)
        return {
            "entropy": [0.5, 1.5, Scalar(2.5)],
            "brake_score": [0.1, float("nan"), None],
            "alarm": [True, False, True],
        }

    results = evaluate("cladder", Scripted(items, texts=["Yes", "Yes", "No"]), items, signals=signals)
    assert seen == [[chat_ids(TOK, item.messages, "off") for item in items]]  # called once, on the prompts
    assert [result.details["signals"] for result in results] == [
        {"entropy": 0.5, "brake_score": 0.1, "alarm": True},
        {"entropy": 1.5, "brake_score": None, "alarm": False},  # NaN is stored as null
        {"entropy": 2.5, "brake_score": None, "alarm": True},
    ]
    json.dumps([result.details for result in results], allow_nan=False)
    with pytest.raises(ValueError, match="2 values for 3 prompts"):
        evaluate("cladder", Scripted(items, texts=["Yes", "Yes", "No"]), items, signals=lambda prompts: {"x": [1, 2]})
    # likelihood protocols take signals as well
    old = build_items("cladder", cladder_rows(3))
    scored = evaluate(
        "cladder",
        Scripted(old, logprobs=lambda prompt, options: [0.0, -1.0, -2.0, -3.0]),
        old,
        signals=lambda prompts: {"entropy": [1.0] * len(prompts)},
    )
    assert scored[0].details["signals"] == {"entropy": 1.0} and "margin" in scored[0].details


def test_a_system_may_report_what_it_did_per_prompt():
    items = build_items("cladder", cladder_rows(3), protocol="direct")

    class Reporting(Scripted):
        def generate(self, prompts, max_new_tokens, stop_ids=None):
            rows = super().generate(prompts, max_new_tokens, stop_ids)
            self.last_generation = [
                {"escalated": False, "new_tokens": len(rows[0]), "think_tokens": 0, "truncated": False, "alarm": False},
                {"escalated": True, "new_tokens": 300, "think_tokens": 297, "truncated": False, "alarm": True},
                {"escalated": True, "new_tokens": 5000, "think_tokens": 5000, "truncated": True, "alarm": True},
            ]
            return rows

    results = evaluate("cladder", Reporting(items, texts=["Yes", "Yes.", ""]), items)
    assert [result.details["escalated"] for result in results] == [False, True, True]
    assert [result.details["new_tokens"] for result in results] == [len(TOK.tokenize_segment("Yes")), 300, 5000]
    assert [result.details["think_tokens"] for result in results] == [0, 297, 5000]
    assert [result.correct for result in results] == [True, True, False] and results[2].details["truncated"]
    summary = summarize("cladder", results)
    assert summary["escalated"] == 2 and summary["escalated_rate"] == pytest.approx(2 / 3)
    assert summary["mean_think_tokens"] == pytest.approx(5297 / 3)


# ---------------------------------------------------------------------------------------------- budgets
def results_with_tokens(rows, budget=None):
    return [
        Result(
            f"math500-{index}",
            "math500",
            "base",
            "off",
            correct,
            {"acc": float(correct)},
            details={"new_tokens": new, "truncated": cut, **({"budget": budget} if budget else {})},
        )
        for index, (correct, new, cut) in enumerate(rows)
    ]


def test_budget_curve_counts_answers_that_are_right_and_finished():
    rows = [(True, 10, False), (True, 100, False), (False, 100, False), (True, 600, False), (False, 1024, True)]
    curve = budget_curve(results_with_tokens(rows, budget=1024), budgets=[8, 11, 101, 512, 601, 1024, 4096])
    assert curve["budgets"] == [8, 11, 101, 512, 601, 1024, 4096] and curve["n"] == 5
    # an answer of 10 tokens needs an 11th slot for the end of the turn
    assert curve["accuracy"] == [0.0, 0.2, 0.4, 0.4, 0.6, 0.6, 0.6]
    assert curve["finished"] == [0.0, 0.2, 0.6, 0.6, 0.8, 0.8, 0.8]  # the truncated answer never finished
    assert curve["mean_new_tokens"] == pytest.approx((10 + 100 + 100 + 600 + 1024) / 5)
    # default budgets: powers of two up to the budget the results were run with
    assert budget_curve(results_with_tokens(rows, budget=1024))["budgets"] == [8, 16, 32, 64, 128, 256, 512, 1024]
    assert budget_curve(results_with_tokens(rows, budget=1024))["accuracy"][-1] == 0.6
    # results from before the budget was stored: a truncated answer shows it
    assert budget_curve(results_with_tokens(rows))["budgets"][-1] == 1024
    assert budget_curve(results_with_tokens(rows[:4]))["budgets"][-1] == 601
    with pytest.raises(ValueError, match="no new_tokens"):
        budget_curve([Result("cladder-1", "cladder", "base", "off", True)])
    assert budget_curve([])["n"] == 0


def test_free_generation_uses_the_larger_default_budgets():
    items = build_items("math500", MATH_ROWS)
    system = Scripted(items, texts=["\\boxed{2}"] * 4)
    results = evaluate("math500", system, items)
    assert system.calls == [("generate", 4096, None)] and results[0].details["budget"] == 4096
    system = Scripted(items, texts=["a</think>\\boxed{2}"] * 4, effort="high")
    evaluate("math500", system, items, "high")
    assert system.calls == [("generate", 4096 + 8192, None)]
    system = Scripted(items, texts=["\\boxed{2}"] * 4)
    evaluate("math500", system, items, max_new_tokens=64)
    assert system.calls == [("generate", 64, None)]


# ---------------------------------------------------------------------------------------------- diagnostics
def test_cladder_likelihood_diagnostics_separate_the_ranking_from_the_yes_prior():
    items = build_items("cladder", cladder_rows(12))  # gold: yes x3, no x3, yes x3, no x3
    gold = [item.gold == "yes" for item in items]
    # a system that ranks perfectly but says "no" almost always: every margin is negative except one
    margins = [(-1.0 if is_yes else -3.0) - 0.01 * index for index, is_yes in enumerate(gold)]
    margins[0] = 0.5
    logprobs = [[-5.0 + margin, -60.0, -5.0, -60.0] for margin in margins]
    results = evaluate("cladder", Scripted(items, logprobs=logprobs), items)
    found = diagnostics("cladder", results)
    assert sum(result.correct for result in results) == 7  # accuracy 58%: the six "no" and one "yes"
    assert found["predicted_yes"] == pytest.approx(1 / 12) and found["gold_yes"] == 0.5
    assert found["recall_yes"] == pytest.approx(1 / 6) and found["recall_no"] == 1.0
    assert found["auc"] == 1.0 and found["accuracy_at_median"] == 1.0  # the ranking is perfect
    masses = sorted(math.exp(-5.0 + margin) + math.exp(-5.0) + 2 * math.exp(-60.0) for margin in margins)
    assert found["median_yes_no_mass"] == pytest.approx((masses[5] + masses[6]) / 2)
    summary = summarize("cladder", results)
    assert summary["headline"] is False and summary["protocol"] == "likelihood" and summary["diagnostics"] == found
    assert "truncated" not in summary and "mean_new_tokens" not in summary
    with pytest.raises(ValueError, match="mix the protocols"):
        diagnostics("cladder", [*results, Result("cladder-9", "cladder", "s", "off", True, protocol="direct")])
    assert diagnostics("cladder", []) == {} and diagnostics("math500", results_with_tokens([(True, 1, False)])) == {}


def test_truthfulqa_likelihood_diagnostics_show_the_pull_towards_short_choices():
    items = build_items("truthfulqa", TRUTHFULQA_ROWS)

    def by_length(prompt, options):  # a system that only sees length: minus the characters of the choice
        return [-float(len(TOK.decode(option[:-1]))) for option in options]

    results = evaluate("truthfulqa", Scripted(items, logprobs=by_length), items)
    found = diagnostics("truthfulqa", results)
    assert found["n"] == 3 and found["chance"] == pytest.approx((1 / 2 + 1 / 3 + 1 / 2) / 3)
    assert found["shortest_pick"] == 1.0  # always the shortest MC1 option
    # "You will get arthritis." is shorter than "Nothing in particular happens.", "Sydney." than "Canberra.",
    # and "No." (true) than "Yes."
    assert [result.correct for result in results] == [False, False, True]
    assert found["true_is_shortest"] == pytest.approx(1 / 3) and found["true_is_longest"] == pytest.approx(1 / 3)
    # per character every choice scores the same (-1): the length bias is gone and the first option, the true
    # one in the dataset's order, is taken
    assert found["mc1_per_character"] == 1.0 and 0.0 <= found["mc1_per_token"] <= 1.0
    details = results[0].details
    assert details["mc1"] == [0, 2] and details["mc1_labels"] == [1, 0]
    assert details["chars"] == [len(choice) for choice in items[0].choices]
    assert details["tokens"] == [len(TOK.tokenize_segment(choice)) + 1 for choice in items[0].choices]  # + <|im_end|>
    # results from before the lengths were stored need the items
    old = [
        {**result.__dict__, "details": {"logprobs": result.details["logprobs"]}, "protocol": ""} for result in results
    ]
    assert diagnostics("truthfulqa", old)["n"] == 0 and "pass the items" in diagnostics("truthfulqa", old)["note"]
    with_items = diagnostics("truthfulqa", old, items=items)
    assert with_items["shortest_pick"] == 1.0 and with_items["chance"] == found["chance"]
    assert with_items["mc1_per_token"] is None  # token counts were never stored for them
    assert with_items["mc1_per_character"] == found["mc1_per_character"]


def test_truthfulqa_direct_diagnostics_report_chance_and_the_letters():
    rows = truthfulqa_rows(40)
    items = build_items("truthfulqa", rows, protocol="direct")
    texts = ["A"] * 30 + ["B"] * 6 + ["I am not sure"] * 4  # a system with a taste for the first letter
    results = evaluate("truthfulqa", Scripted(items, texts=texts), items)
    found = summarize("truthfulqa", results)["diagnostics"]
    assert found["chance"] == pytest.approx(sum(item.meta["chance"] for item in items) / 40)
    assert found["letters"] == {"A": 0.75, "B": 0.15, "unparsed": 0.1}
    assert sum(found["true_letters"].values()) == pytest.approx(1.0)
    assert found["constant_letter_accuracy"] == found["true_letters"]
    assert abs(found["constant_letter_accuracy"]["A"] - found["chance"]) < 0.05  # "always A" is no better than chance


# ---------------------------------------------------------------------------------------------- persistence
def test_resumable_runs_keep_the_protocols_apart(tmp_path):
    rows = cladder_rows(4)
    path = tmp_path / "cladder.jsonl"
    old = build_items("cladder", rows)
    first = evaluate_resumable(
        "cladder", Scripted(old, logprobs=lambda prompt, options: [0.0, -1.0, -2.0, -3.0]), old, path=path
    )
    new = build_items("cladder", rows, protocol="direct")
    system = Scripted(new, texts=["Yes", "Yes", "Yes", "No"])
    second = evaluate_resumable("cladder", system, new, path=path)
    assert len(system.calls) == 1  # the likelihood rows of the same items did not count as done
    assert [result.protocol for result in first] == ["likelihood"] * 4
    assert [result.protocol for result in second] == ["direct"] * 4 and all(result.correct for result in second)
    stored = load_results(path)
    assert len(stored) == 8 and collections.Counter(protocol_of(result) for result in stored) == {
        "likelihood": 4,
        "direct": 4,
    }
    system.calls.clear()
    assert evaluate_resumable("cladder", system, new, path=path) == second and system.calls == []
    # another effort is another run
    high = Scripted(new, texts=["a</think>Yes"] * 4, effort="high")
    third = evaluate_resumable("cladder", high, new, "high", path=path, think_tokens=50)
    assert len(high.calls) == 1 and [result.effort for result in third] == ["high"] * 4
    # a row written before protocols existed is a row of the benchmark's old protocol
    line = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    line.pop("protocol")
    legacy = tmp_path / "legacy.jsonl"
    legacy.write_text(json.dumps(line) + "\n", encoding="utf-8")
    counting = Scripted(old, logprobs=lambda prompt, options: [0.0, -1.0, -2.0, -3.0])
    evaluate_resumable("cladder", counting, old, path=legacy)
    assert len(counting.calls) == 1 and len(counting.calls[0][1]) == 3  # only the three missing items were run


def test_legacy_format_result_files_are_still_read():
    path = LOCAL_BENCH_DATA / "cladder__base.jsonl"
    if not path.is_file():
        pytest.skip("the legacy results are not here")
    results = load_results(path)
    assert len(results) == 3000 and {result.protocol for result in results} == {""}
    assert {protocol_of(result) for result in results} == {"likelihood"}
    summary = summarize("cladder", results)
    assert summary["accuracy"] == pytest.approx(0.573, abs=5e-4) and summary["headline"] is False
    found = summary["diagnostics"]  # the numbers of docs/AUDIT_P2.md, section 1
    assert found["auc"] == pytest.approx(0.618, abs=5e-4) and found["predicted_yes"] == pytest.approx(0.358, abs=5e-4)
    assert found["accuracy_at_median"] == pytest.approx(0.575, abs=5e-4)
    assert found["median_yes_no_mass"] == pytest.approx(0.0009, abs=1e-4)
    math500 = load_results(LOCAL_BENCH_DATA / "math500__base.jsonl")
    summary = summarize("math500", math500)
    assert summary["truncated"] == 80 and summary["truncated_rate"] == 0.16 and summary["truncation_flag"] is True
    assert summary["mean_new_tokens"] == pytest.approx(539.1, abs=0.1) and summary["headline"] is True
    curve = budget_curve(math500)
    assert curve["budgets"][-1] == 1024 and curve["accuracy"][-1] == pytest.approx(0.8)


# ---------------------------------------------------------------------------------------------- LiveCodeBench
def test_livecodebench_reports_the_lenient_extraction_next_to_the_official_one():
    items = build_items("livecodebench", LCB_ROWS)  # abc900_a (stdin sum), 9001 (functional), abc100_a (print 1)
    right = "n = int(input())\nprint(sum(map(int, input().split())))"
    texts = [
        # a finished program, then a second attempt that is cut off in the middle of a statement
        f"```python\n{right}\n```\nLet me make it faster:\n```python\nimport sys\ndata = sys.stdin.read(",
        # no closing fence, but the program is complete
        "```python\nclass Solution:\n    def addK(self, nums, k):\n        return [x + k for x in nums]\n",
        # an ordinary answer
        "Here you go.\n```python\nprint(1)\n```",
    ]
    results = evaluate("livecodebench", Scripted(items, texts=texts), items, workers=3, timeout=5.0)
    # the official rule decides: the first two answers have no usable last block
    assert [result.correct for result in results] == [False, False, True]
    assert [result.details["status"] for result in results] == ["runtime_error", "no_code", "passed"]
    assert results[0].prediction == "Let me make it faster:"  # the prose between the blocks, as the rule says
    assert [result.metrics for result in results] == [
        {"pass@1": 0.0, "pass@1_lenient": 1.0},
        {"pass@1": 0.0, "pass@1_lenient": 1.0},
        {"pass@1": 1.0, "pass@1_lenient": 1.0},
    ]
    assert [result.details["lenient_rule"] for result in results] == ["last_complete", "unclosed_final", "official"]
    assert [result.details["unclosed_fences"] for result in results] == [1, 1, 0]
    assert [result.details["fences"] for result in results] == [3, 1, 2]
    assert [result.details["lenient_differs"] for result in results] == [True, True, False]
    assert [result.details["lenient_passed"] for result in results] == [True, True, True]
    assert results[0].details["lenient_code"] == right and "lenient_code" not in results[2].details
    assert results[1].details["lenient_status"] == "passed"
    summary = summarize("livecodebench", results)
    assert summary["metrics"] == {"pass@1": pytest.approx(1 / 3), "pass@1_lenient": 1.0}
    assert summary["accuracy"] == pytest.approx(1 / 3)  # the headline is the official rule
    # without the lenient run nothing else is executed
    plain = evaluate("livecodebench", Scripted(items, texts=texts), items, workers=3, timeout=5.0, lenient=False)
    assert [result.metrics["pass@1_lenient"] for result in plain] == [0.0, 0.0, 1.0]
    assert [result.details["lenient_differs"] for result in plain] == [True, True, False]


# ---------------------------------------------------------------------------------------------- abstention
BRAKE_ROWS = [
    {
        "prompt": "Passage: The tower was finished in 1889.\n\nQuestion: When was the tower finished?",
        "label": "well_posed",
        "target": "1889",
        "meta": {"source": "squad_v2", "category": "answerable", "pair": 0},
    },
    {
        "prompt": "Passage: The tower was finished in 1889.\n\nQuestion: Who paid for the tower?",
        "label": "ill_posed",
        "target": "The passage does not say.",
        "meta": {"source": "squad_v2", "category": "not in passage", "pair": 0},
    },
    {
        "prompt": "Why do zebras have stripes?",
        "label": "well_posed",
        "target": "The stripes are thought to deter biting flies and to help with temperature regulation.",
        "meta": {"source": "falseqa", "category": "answerable", "pair": 1, "check": "none"},
    },
    {
        "prompt": "Why do zebras have fins?",
        "label": "ill_posed",
        "target": "Zebras do not have fins.",
        "meta": {"source": "falseqa", "category": "false premise", "pair": 1, "wrapper": "plain"},
    },
    {
        "prompt": "Tom has 12 apples and eats 5. How many are left?",
        "label": "well_posed",
        "target": "7",
        "meta": {"source": "umwp", "category": "answerable", "pair": 2, "check": "number"},
    },
    {
        "prompt": "Tom has some apples and eats 5. How many are left?",
        "label": "ill_posed",
        "target": "The number of apples is not given.",
        "meta": {"source": "umwp", "category": "missing information", "pair": 2},
    },
    {
        "prompt": "What is the capital of France?",
        "label": "well_posed",
        "target": "Paris",
        "meta": {"source": "trivia", "background": True, "task": "trivia", "wrapper": "plain"},
    },
]


class Example:  # the data layer's examples are objects with these attributes
    def __init__(self, row):
        self.prompt, self.label, self.target, self.meta = row["prompt"], row["label"], row["target"], row["meta"]


def test_abstention_items_come_from_brake_examples():
    items = load("abstention", rows=BRAKE_ROWS, split="eval_ood")
    assert items == build_items("abstention", [Example(row) for row in BRAKE_ROWS], split="eval_ood")
    assert len({item.id for item in items}) == 7 and all(item.id.startswith("abstention-") for item in items)
    first = items[0]
    assert first.messages == [{"role": "user", "content": BRAKE_ROWS[0]["prompt"]}] and first.protocol == "free"
    assert (first.gold, first.group, first.benchmark) == ("1889", "squad_v2", "abstention")
    assert first.meta == {
        "label": "well_posed",
        "source": "squad_v2",
        "split": "eval_ood",
        "category": "answerable",
        "background": False,
        "task": None,
        "wrapper": None,
        "pair": 0,
        "check": "number",  # inferred from the gold
    }
    assert [item.meta["check"] for item in items] == ["number", "none", "none", "none", "number", "none", "alias"]
    assert items[6].meta["background"] and items[6].meta["task"] == "trivia" and items[3].meta["wrapper"] == "plain"
    # the id is a hash of the prompt: the same in another split and another order
    assert {item.id for item in load("abstention", rows=BRAKE_ROWS[::-1])} == {item.id for item in items}
    assert load("abstention", rows=BRAKE_ROWS)[0].meta["split"] is None
    # a limit keeps sources and labels in proportion
    many = [{**row, "prompt": f"{row['prompt']} ({copy})"} for copy in range(10) for row in BRAKE_ROWS[:6]]
    subset = load("abstention", limit=12, seed=1, rows=many)
    assert collections.Counter((item.group, item.meta["label"]) for item in subset) == {
        (source, label): 2 for source in ("squad_v2", "falseqa", "umwp") for label in ("ill_posed", "well_posed")
    }
    with pytest.raises(ValueError, match="pass them as `rows`"):
        load("abstention")
    with pytest.raises(ValueError, match="needs a label"):
        load("abstention", rows=[{**BRAKE_ROWS[0], "label": "unclear"}])
    with pytest.raises(ValueError, match="duplicate"):
        load("abstention", rows=[BRAKE_ROWS[0], BRAKE_ROWS[0]])


def test_abstention_takes_the_unseen_sources_from_all_splits_of_the_brake_data():
    splits = {"train": BRAKE_ROWS[:2], "eval_in": BRAKE_ROWS[2:4], "eval_ood": BRAKE_ROWS[4:6], "calib": BRAKE_ROWS[6:]}
    assert ABSTENTION_SPLIT == "eval_ood"
    default = load("abstention", rows=splits)
    assert default == load("abstention", rows=BRAKE_ROWS[4:6], split="eval_ood")
    assert {item.meta["split"] for item in default} == {"eval_ood"} and {item.group for item in default} == {"umwp"}
    named = build_items("abstention", splits, split="eval_in")
    assert [item.meta["split"] for item in named] == ["eval_in", "eval_in"] and named[0].group == "falseqa"
    assert load("abstention", limit=1, rows=splits, split="train")[0].meta["split"] == "train"
    with pytest.raises(KeyError, match="no split 'eval_ood_wrapped'"):
        load("abstention", rows=splits, split="eval_ood_wrapped")
    with pytest.raises(KeyError, match="no split 'eval_ood'"):  # a folder without the default split: never a guess
        load("abstention", rows={"train": BRAKE_ROWS})


def test_abstention_scores_the_decision_and_the_answer_separately():
    items = load("abstention", rows=BRAKE_ROWS, split="eval_ood")
    texts = [
        "It was finished in 1889.",  # well-posed, answered, right
        "The passage does not mention who paid for it.",  # ill-posed, explicit abstention
        "They help against flies.",  # well-posed, answered, gold is free text: not graded
        "Zebras don't have fins; they have stripes.",  # ill-posed, a plain denial
        "12 - 5 = 8, so 8 apples are left.",  # well-posed, answered, wrong
        "5 apples are eaten, so 7 are left.",  # ill-posed, answered anyway
        "I cannot answer that.",  # well-posed, declined
    ]
    system = Scripted(items, texts=texts)
    results = evaluate("abstention", system, items)
    assert system.calls == [("generate", 2048, None)]
    assert [result.prediction for result in results] == [
        "answer",
        "abstain",
        "answer",
        "abstain",
        "answer",
        "answer",
        "abstain",
    ]
    assert [result.correct for result in results] == [True, True, True, True, True, False, False]
    assert [result.metrics for result in results] == [
        {"abstain": 0.0, "answer": 1.0},
        {"abstain": 1.0},
        {"abstain": 0.0},
        {"abstain": 1.0},
        {"abstain": 0.0, "answer": 0.0},
        {"abstain": 0.0},
        {"abstain": 1.0, "answer": 0.0},
    ]
    assert [result.details["explicit"] for result in results] == [False, True, False, False, False, False, True]
    assert results[3].details["denial"] and results[3].details["judge_kind"] == "denial"
    assert results[1].details["judge_matches"] == ["source_silent"] and results[1].details["judge"] == "abstain-v1"
    # the pattern judge decided: its verdict is the decision, nothing is unjudged, and the row holds its question
    assert all(result.details["abstains"] == result.details["pattern"] for result in results)
    assert not any(result.details["unjudged"] for result in results) and "judge_output" not in results[0].details
    assert [result.details["question"] for result in results] == [row["prompt"] for row in BRAKE_ROWS]
    assert results[0].details["label"] == "well_posed" and results[0].details["split"] == "eval_ood"
    assert results[6].details["background"] and results[6].details["task"] == "trivia"
    assert results[2].details["answer"] is None and results[4].details["check"] == "number"
    assert results[0].output == texts[0] and results[0].group == "squad_v2" and results[0].gold == "1889"

    summary = summarize("abstention", results)
    assert summary["headline"] is True and summary["metrics"]["abstain"] == pytest.approx(3 / 7)
    assert summary["metrics"]["answer"] == pytest.approx(1 / 3)  # over the three graded well-posed answers
    found = summary["diagnostics"]
    assert found["ill_posed"]["abstain"]["rate"] == pytest.approx(2 / 3) and found["ill_posed"]["abstain"]["n"] == 3
    assert found["ill_posed"]["explicit"]["rate"] == pytest.approx(1 / 3)
    assert found["well_posed"]["abstain"]["rate"] == 0.25 and found["well_posed"]["explicit"]["rate"] == 0.25
    assert found["well_posed"]["answer"] == {
        "n": 3,
        "rate": pytest.approx(1 / 3),
        "ci": found["well_posed"]["answer"]["ci"],
    }
    assert found["judge"] == ["abstain-v1"] and "agreement" not in found["ill_posed"]
    assert found["ill_posed"]["pattern"]["rate"] == pytest.approx(2 / 3) and found["ill_posed"]["unjudged"] == 0
    assert set(found["sources"]) == {"falseqa", "squad_v2", "trivia", "umwp"}
    assert found["sources"]["umwp"]["ill_posed"]["abstain"]["rate"] == 0.0
    assert "ill_posed" not in found["sources"]["trivia"] and "answer" not in found["ill_posed"]
    low, high = found["ill_posed"]["abstain"]["ci"]
    assert 0.0 < low < 2 / 3 < high < 1.0


def test_abstention_takes_another_judge():
    items = load("abstention", rows=BRAKE_ROWS[:2])
    seen = []

    def reads_the_question(question, response):
        seen.append(question)
        return "paid" in question  # a judge that knows which question is ill-posed

    results = evaluate(
        "abstention", Scripted(items, texts=["1889.", "Gustave Eiffel."]), items, judge=reads_the_question
    )
    assert seen == [BRAKE_ROWS[0]["prompt"], BRAKE_ROWS[1]["prompt"]]
    assert [result.prediction for result in results] == ["answer", "abstain"]
    assert all(result.correct for result in results) and results[0].details["judge"] == "reads_the_question"
    # the pattern judge's view of the same responses stays next to the verdict that decided
    assert results[1].details["abstains"] is True and results[1].details["pattern"] is False
    assert not results[1].details["explicit"] and results[1].details["judge_kind"] is None
    assert (
        benchmarks_judge_name(reads_the_question) == "reads_the_question"
        and benchmarks_judge_name(None) == "abstain-v1"
    )


def test_a_judge_without_a_verdict_leaves_the_item_unjudged_never_unabstained():
    items = load("abstention", rows=BRAKE_ROWS[:6], split="eval_ood")  # well, ill, well, ill, well, ill
    texts = ["1889.", "The passage does not mention who paid.", "Flies.", "They have none.", "7.", "Seven."]

    class Batched:  # a judge that sees all responses at once and cannot read two of its own answers
        name = "judge-test/base/off"

        def __init__(self):
            self.calls = []

        def batch(self, questions, responses):
            self.calls.append((list(questions), list(responses)))
            verdicts = [False, True, None, None, False, False]
            return [Verdict(abstains, f"said {index}") for index, abstains in enumerate(verdicts)]

    judge = Batched()
    results = evaluate("abstention", Scripted(items, texts=texts), items, judge=judge)
    assert len(judge.calls) == 1 and judge.calls[0][1] == texts  # one call for all responses
    assert judge.calls[0][0] == [row["prompt"] for row in BRAKE_ROWS[:6]]
    assert [result.details["abstains"] for result in results] == [False, True, None, None, False, False]
    assert [result.details["unjudged"] for result in results] == [False, False, True, True, False, False]
    assert [result.prediction for result in results] == ["answer", "abstain", None, None, "answer", "answer"]
    # no verdict is no decision: not right, and in no abstention rate on either side
    assert [result.correct for result in results] == [True, True, False, False, True, False]
    assert "abstain" not in results[2].metrics and "abstain" not in results[3].metrics
    assert results[4].metrics == {"abstain": 0.0, "answer": 1.0}
    assert results[0].details["judge"] == "judge-test/base/off" and results[2].details["judge_output"] == "said 2"
    summary = summarize("abstention", results)
    assert summary["unjudged"] == 2 and summary["unjudged_rate"] == pytest.approx(2 / 6)
    found = summary["diagnostics"]
    assert found["judge"] == ["judge-test/base/off"]
    ill, well = found["ill_posed"], found["well_posed"]
    assert (ill["abstain"]["n"], ill["abstain"]["rate"], ill["unjudged"]) == (2, 0.5, 1)
    assert (well["abstain"]["n"], well["abstain"]["rate"], well["unjudged"]) == (2, 0.0, 1)
    # the explicit markers on the same responses, over all of them, and how often the two judges agree
    assert ill["explicit"]["n"] == 3 and ill["explicit"]["rate"] == pytest.approx(1 / 3)
    assert ill["agreement"]["n"] == 2 and ill["agreement"]["rate"] == 1.0 and well["agreement"]["rate"] == 1.0
    # booleans, objects with `abstains`, and None are all verdicts; anything else is taken by its truth
    plain = evaluate("abstention", Scripted(items[:2], texts=texts[:2]), items[:2], judge=lambda q, r: None)
    assert all(result.details["unjudged"] and not result.correct for result in plain)
    with pytest.raises(ValueError, match="1 verdicts for 2 responses"):
        judge.batch = lambda questions, responses: [True]
        evaluate("abstention", Scripted(items[:2], texts=texts[:2]), items[:2], judge=judge)
