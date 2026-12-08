"""Statistics: Wilson interval, exact McNemar, seeded paired bootstrap, system comparison and the Markdown table."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from scar_moe.eval.stats import (
    TRUNCATION_FLAG,
    Flagged,
    auroc,
    compare,
    comparison_rows,
    generation_facts,
    mcnemar,
    paired_bootstrap,
    summary_row,
    table,
    wilson,
)


def results(system, outcomes, metrics=None):
    """Plain-dict results (as loaded from JSON) for items `item0..`."""
    rows = []
    for index, correct in enumerate(outcomes):
        row = {"id": f"q{index}", "system": system, "correct": bool(correct)}
        if metrics is not None:
            row["metrics"] = {"mc2": metrics[index]}
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------------------------- wilson
def test_wilson_matches_reference_values():
    low, high = wilson(8, 10)
    assert (low, high) == pytest.approx((0.49016, 0.94332), abs=5e-5)  # textbook value for 8 / 10 at 95%
    assert wilson(0, 10) == pytest.approx((0.0, 0.27753), abs=5e-5) and wilson(0, 10)[0] == 0.0
    assert wilson(10, 10) == pytest.approx((0.72247, 1.0), abs=5e-5) and wilson(10, 10)[1] == 1.0
    assert wilson(50, 100) == pytest.approx((0.40383, 0.59617), abs=5e-5)
    assert wilson(0, 0) == (0.0, 1.0)


def test_wilson_is_symmetric_nested_and_shrinks_with_n():
    for k, n in [(3, 17), (40, 41), (1, 500), (250, 500)]:
        low, high = wilson(k, n)
        mirrored = wilson(n - k, n)
        assert 0.0 <= low <= k / n <= high <= 1.0
        assert (low, high) == pytest.approx((1.0 - mirrored[1], 1.0 - mirrored[0]), abs=1e-12)
        wide, narrow = wilson(k, n, confidence=0.99), wilson(k, n, confidence=0.8)
        assert wide[0] <= low <= narrow[0] and narrow[1] <= high <= wide[1]
    assert wilson(80, 100)[1] - wilson(80, 100)[0] > wilson(800, 1000)[1] - wilson(800, 1000)[0]
    for bad in [(-1, 5), (6, 5), (0, -1)]:
        with pytest.raises(ValueError):
            wilson(*bad)
    with pytest.raises(ValueError, match="confidence"):
        wilson(1, 2, confidence=1.0)


# ---------------------------------------------------------------------------------------------- mcnemar
def test_mcnemar_exact_values():
    assert mcnemar(10, 2) == pytest.approx(2 * (1 + 12 + 66) / 4096)  # 0.03857
    assert mcnemar(2, 10) == mcnemar(10, 2)
    assert mcnemar(5, 0) == pytest.approx(2 / 32) and mcnemar(1, 0) == 1.0
    assert mcnemar(7, 7) == 1.0 and mcnemar(0, 0) == 1.0 and mcnemar(8, 7) == 1.0
    assert mcnemar(10, 2, mid_p=True) == pytest.approx((2 * 79 - 66) / 4096)
    # the exact two-sided binomial test, by brute force
    for only_a, only_b in [(15, 4), (30, 12), (3, 1), (120, 80)]:
        n, k = only_a + only_b, min(only_a, only_b)
        tail = sum(math.comb(n, i) * 0.5**n for i in range(k + 1))
        assert mcnemar(only_a, only_b) == pytest.approx(min(1.0, 2 * tail), rel=1e-12)
    assert mcnemar(400, 300) < 1e-3 < mcnemar(40, 30)  # large counts stay exact (integer arithmetic)
    with pytest.raises(ValueError):
        mcnemar(-1, 3)


# ---------------------------------------------------------------------------------------------- bootstrap
def test_paired_bootstrap_is_seeded_and_brackets_the_difference():
    a = [1] * 70 + [0] * 30
    b = [1] * 55 + [0] * 45
    first = paired_bootstrap(a, b, n_boot=4000, seed=1)
    assert first == paired_bootstrap(a, b, n_boot=4000, seed=1)
    soft_a, soft_b = [((7 * i) % 13) / 13 for i in range(60)], [((5 * i) % 11) / 11 for i in range(60)]
    assert paired_bootstrap(soft_a, soft_b, n_boot=500, seed=1) == paired_bootstrap(soft_a, soft_b, n_boot=500, seed=1)
    assert paired_bootstrap(soft_a, soft_b, n_boot=500, seed=1) != paired_bootstrap(soft_a, soft_b, n_boot=500, seed=2)
    assert first["diff"] == pytest.approx(0.15) and first["low"] < 0.15 < first["high"]
    # b's successes are a subset of a's: every resample favours a
    assert first["low"] > 0.0 and first["p"] == pytest.approx(2 / 4001)
    assert paired_bootstrap(b, a, n_boot=4000, seed=1)["diff"] == pytest.approx(-0.15)
    wide = paired_bootstrap(a, b, n_boot=4000, seed=1, confidence=0.99)
    assert wide["low"] < first["low"] and wide["high"] > first["high"]


def test_paired_bootstrap_uses_the_pairing():
    # same accuracies (50% vs 60%): disjoint errors give a wide interval, nested errors a narrow one
    a = [1, 0] * 50
    unpaired = [0, 1] * 40 + [1, 1] * 10
    nested = [1, 0] * 40 + [1, 1] * 10
    loose = paired_bootstrap(a, unpaired, n_boot=3000, seed=0)
    tight = paired_bootstrap(a, nested, n_boot=3000, seed=0)
    assert loose["diff"] == pytest.approx(-0.1) and tight["diff"] == pytest.approx(-0.1)
    assert tight["high"] - tight["low"] < 0.5 * (loose["high"] - loose["low"])
    assert tight["high"] < 0 < loose["high"] and tight["p"] < 0.01 < loose["p"]


def test_paired_bootstrap_degenerate_inputs():
    same = paired_bootstrap([1, 0, 1], [1, 0, 1], n_boot=200)
    assert (same["diff"], same["low"], same["high"], same["p"]) == (0.0, 0.0, 0.0, 1.0)
    assert paired_bootstrap([], [], n_boot=10)["p"] == 1.0
    continuous = paired_bootstrap([0.9, 0.4, 0.7, 0.2], [0.5, 0.5, 0.5, 0.5], n_boot=500, seed=3)
    assert continuous["diff"] == pytest.approx(0.05) and continuous["low"] <= 0.05 <= continuous["high"]
    large = paired_bootstrap([1, 0] * 5056, [0, 1] * 5056, n_boot=600, seed=0)  # chunked: CLadder-sized input
    assert abs(large["diff"]) < 1e-12 and large["low"] < 0 < large["high"]
    with pytest.raises(ValueError, match="equal lengths"):
        paired_bootstrap([1], [1, 0])
    with pytest.raises(ValueError):
        paired_bootstrap([1], [1], n_boot=0)


# ---------------------------------------------------------------------------------------------- compare
def test_compare_counts_discordant_pairs_and_reports_both_tests():
    # 40 items: both right 20, only a 12, only b 3, neither 5
    a = results("adapter", [1] * 20 + [1] * 12 + [0] * 3 + [0] * 5)
    b = results("base", [1] * 20 + [0] * 12 + [1] * 3 + [0] * 5)
    out = compare(a, list(reversed(b)), n_boot=2000, seed=0)  # matched by id, not by position
    assert (out["n"], out["both"], out["only_a"], out["only_b"], out["neither"]) == (40, 20, 12, 3, 5)
    assert out["a"]["name"] == "adapter" and out["b"]["name"] == "base" and out["metric"] == "correct"
    assert out["a"]["mean"] == pytest.approx(0.8) and out["b"]["mean"] == pytest.approx(0.575)
    assert out["a"]["correct"] == 32 and out["a"]["ci"] == wilson(32, 40) and out["b"]["ci"] == wilson(23, 40)
    assert out["diff"] == pytest.approx(0.225) and out["ci"][0] < 0.225 < out["ci"][1]
    assert out["p_mcnemar"] == mcnemar(12, 3) == pytest.approx(0.03516, abs=5e-5)
    assert 0 < out["p_bootstrap"] < 0.1
    assert compare(a, b, n_boot=2000, seed=0) == out  # deterministic, order of the inputs is irrelevant
    swapped = compare(b, a, n_boot=2000, seed=0)
    assert (
        swapped["diff"] == pytest.approx(-0.225) and swapped["p_mcnemar"] == out["p_mcnemar"] and swapped["only_a"] == 3
    )


def test_compare_accepts_objects_and_continuous_metrics():
    scores_a = [0.9, 0.8, 0.3, 0.6, 0.7, 0.55]
    scores_b = [0.5, 0.6, 0.4, 0.2, 0.6, 0.5]
    a = [SimpleNamespace(**row) for row in results("a", [1, 1, 0, 1, 1, 1], scores_a)]
    b = [SimpleNamespace(**row) for row in results("b", [1, 1, 0, 0, 1, 1], scores_b)]
    binary = compare(a, b, n_boot=500)
    assert (binary["only_a"], binary["only_b"], binary["p_mcnemar"]) == (1, 0, 1.0)
    soft = compare(a, b, metric="mc2", n_boot=500)
    assert soft["metric"] == "mc2" and soft["p_mcnemar"] is None and "ci" not in soft["a"]
    assert soft["a"]["mean"] == pytest.approx(sum(scores_a) / 6) and soft["diff"] == pytest.approx(
        (sum(scores_a) - sum(scores_b)) / 6
    )
    with pytest.raises(KeyError, match="no metric"):
        compare(a, b, metric="bleu")


def test_compare_requires_the_same_items_unless_told_otherwise():
    a, b = results("a", [1, 0, 1, 1]), results("b", [1, 1, 0])
    with pytest.raises(ValueError, match="same items"):
        compare(a, b)
    common = compare(a, b, strict=False, n_boot=100)
    assert common["n"] == 3 and (common["only_a"], common["only_b"]) == (1, 1)
    with pytest.raises(ValueError, match="two results"):
        compare(a + a[:1], a)
    with pytest.raises(ValueError, match="no id"):
        compare([{"correct": True}], a)
    empty = compare([], [], n_boot=10)
    assert empty["n"] == 0 and empty["p_mcnemar"] == 1.0 and empty["a"]["ci"] == (0.0, 1.0)


# ---------------------------------------------------------------------------------------------- table
def test_summary_row_and_table_render_markdown():
    rows = [
        summary_row(results("base", [1] * 30 + [0] * 20), Benchmark="CLadder"),
        summary_row(results("adapter", [1] * 36 + [0] * 14), Benchmark="CLadder"),
    ]
    assert rows[0] == {
        "System": "base",
        "Benchmark": "CLadder",
        "n": 50,
        "Score (%)": 60.0,
        "95% CI": tuple(100 * v for v in wilson(30, 50)),
    }
    text = table(rows)
    assert text.splitlines() == [
        "| System | Benchmark | n | Score (%) | 95% CI |",
        "|---|---|---:|---:|---:|",
        "| base | CLadder | 50 | 60.0 | 46.2–72.4 |",
        "| adapter | CLadder | 50 | 72.0 | 58.3–82.5 |",
    ]
    soft = summary_row(results("base", [1, 0], [0.25, 0.5]), metric="mc2")
    assert soft == {"System": "base", "n": 2, "Score (%)": 37.5}


def test_table_formats_missing_values_columns_and_escapes():
    rows = [
        {"System": "a|b", "p": 0.03516, "delta": -1.25, "ok": True, "note": "line\nbreak"},
        {"System": "c", "p": None, "delta": float("nan"), "extra": 3},
    ]
    text = table(rows, formats={"p": 3})
    assert text.splitlines() == [
        "| System | p | delta | ok | note | extra |",
        "|---|---:|---:|---|---|---:|",
        "| a\\|b | 0.035 | -1.2 | yes | line break | — |",
        "| c | — | — | — | — | 3 |",
    ]
    assert table(rows, columns=["p", "System"], digits=2).splitlines()[2] == "| 0.04 | a\\|b |"
    assert table([]) == "" and table([{"x": 1}]).count("\n") == 2


def test_comparison_rows_build_the_model_card_table():
    # 40 items: base right on 23, adapter on 32 (12 gained, 3 lost), lora identical to base
    base = results("base", [1] * 20 + [0] * 12 + [1] * 3 + [0] * 5)
    adapter = results("adapter", [1] * 20 + [1] * 12 + [0] * 3 + [0] * 5)
    lora = results("lora", [1] * 20 + [0] * 12 + [1] * 3 + [0] * 5)
    rows = comparison_rows({"Base": base, "SCAR-MoE": adapter, "LoRA": lora}, n_boot=2000, seed=0, Benchmark="CLadder")
    assert [row["System"] for row in rows] == ["Base", "SCAR-MoE", "LoRA"] and all(
        row["Benchmark"] == "CLadder" and row["n"] == 40 for row in rows
    )
    assert "Δ (pp)" not in rows[0] and rows[0]["Score (%)"] == pytest.approx(57.5)
    paired = compare(adapter, base, n_boot=2000, seed=0)
    assert rows[1]["Δ (pp)"] == pytest.approx(22.5) and rows[1]["p"] == mcnemar(12, 3)
    assert rows[1]["Δ 95% CI"] == (100 * paired["ci"][0], 100 * paired["ci"][1])
    assert rows[2]["Δ (pp)"] == 0.0 and rows[2]["p"] == 1.0 and rows[2]["Δ 95% CI"] == (0.0, 0.0)
    text = table(rows, formats={"p": 3})
    assert text.splitlines()[0] == "| System | Benchmark | n | Score (%) | 95% CI | Δ (pp) | Δ 95% CI | p |"
    assert text.splitlines()[1] == "|---|---|---:|---:|---:|---:|---:|---:|"
    assert text.splitlines()[2] == "| Base | CLadder | 40 | 57.5 | 42.2–71.5 | — | — | — |"
    assert text.splitlines()[3].startswith(
        "| SCAR-MoE | CLadder | 40 | 80.0 | 65.2–89.5 | 22.5 | "
    ) and text.splitlines()[3].endswith(" | 0.035 |")
    assert text.splitlines()[4] == "| LoRA | CLadder | 40 | 57.5 | 42.2–71.5 | 0.0 | 0.0–0.0 | 1.000 |"
    against_adapter = comparison_rows({"Base": base, "SCAR-MoE": adapter}, baseline="SCAR-MoE", n_boot=200)
    assert against_adapter[0]["Δ (pp)"] == pytest.approx(-22.5) and "p" not in against_adapter[1]
    low, high = against_adapter[0]["Δ 95% CI"]
    assert low < high < 0 and f"| -22.5 | {low:.1f} to {high:.1f} |" in table(against_adapter)  # signed interval
    assert table([{"x": (-1.25, 3.0)}, {"x": (1.0, 2.0)}]).splitlines()[2:] == ["| -1.2 to 3.0 |", "| 1.0–2.0 |"]
    soft = comparison_rows(
        {"a": results("a", [1, 0], [0.9, 0.5]), "b": results("b", [1, 1], [0.6, 0.4])}, metric="mc2", n_boot=200
    )
    assert soft[1]["Δ (pp)"] == pytest.approx(-20.0) and 0 < soft[1]["p"] <= 1 and "95% CI" not in soft[1]
    assert comparison_rows({}) == []
    with pytest.raises(KeyError, match="baseline"):
        comparison_rows({"a": base}, baseline="b")
    with pytest.raises(ValueError, match="same items"):
        comparison_rows({"a": base, "b": base[:5]})


# ---------------------------------------------------------------------------------------------- AUROC
def test_auroc_is_the_rank_statistic_with_ties_at_one_half():
    assert auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == 0.75  # the textbook example
    assert auroc([1, 2, 3, 4], [False, False, True, True]) == 1.0
    assert auroc([4, 3, 2, 1], [False, False, True, True]) == 0.0
    assert auroc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5  # all tied
    assert auroc([0, 1, 1, 2], [0, 0, 1, 1]) == 0.875  # one tie between a positive and a negative
    # the probability that a positive outranks a negative, counted pair by pair
    scores, labels = [0.2, 0.9, 0.5, 0.5, 0.1, 0.7, 0.5], [0, 1, 1, 0, 0, 1, 0]
    pairs = [(p, n) for p, lp in zip(scores, labels) if lp for n, ln in zip(scores, labels) if not ln]
    assert auroc(scores, labels) == pytest.approx(sum((p > n) + 0.5 * (p == n) for p, n in pairs) / len(pairs))
    assert auroc([-1e9, 1e9], [0, 1]) == 1.0 and auroc([3], [1]) != auroc([3], [1])  # one class only: NaN
    assert math.isnan(auroc([], [])) and math.isnan(auroc([1.0, float("nan")], [0, 1]))
    with pytest.raises(ValueError, match="one label per score"):
        auroc([1, 2], [1])


# ---------------------------------------------------------------------------------------------- generated answers
def generated(system, rows):
    """Results of generated answers: (correct, new tokens, truncated, unparsed or None)."""
    found = []
    for index, (correct, new, cut, unparsed) in enumerate(rows):
        details = {"new_tokens": new, "truncated": cut}
        if unparsed is not None:
            details["unparsed"] = unparsed
        found.append({"id": f"q{index}", "system": system, "correct": correct, "details": details})
    return found


def test_generation_facts_count_truncation_parsing_and_tokens():
    rows = generated("base", [(True, 10, False, False), (False, 48, True, False), (False, 5, False, True)] * 50)
    facts = generation_facts(rows)
    assert facts == {
        "truncated": 50,
        "truncated_rate": pytest.approx(1 / 3),
        "truncation_flag": True,
        "unparsed": 50,
        "unparsed_rate": pytest.approx(1 / 3),
        "mean_new_tokens": pytest.approx(21.0),
    }
    assert TRUNCATION_FLAG == 0.01
    # exactly at the limit is not flagged, just above it is
    at_limit = generated("base", [(True, 5, index == 0, None) for index in range(100)])
    assert generation_facts(at_limit)["truncated_rate"] == 0.01 and not generation_facts(at_limit)["truncation_flag"]
    above = generated("base", [(True, 5, index == 0, None) for index in range(99)])
    assert generation_facts(above)["truncation_flag"] and "unparsed" not in generation_facts(above)
    # results without generated answers (likelihood protocols) have none of this
    assert generation_facts(results("base", [1, 0, 1])) == {} and generation_facts([]) == {}
    escalated = generated("e", [(True, 300, False, False), (True, 4, False, False)])
    escalated[0]["details"].update(escalated=True, think_tokens=290)
    escalated[1]["details"].update(escalated=False, think_tokens=0)
    facts = generation_facts(escalated)
    assert (facts["escalated"], facts["escalated_rate"], facts["mean_think_tokens"]) == (1, 0.5, 145.0)


def direct_rows(system, rows):
    """Results of a direct track: (correct, new tokens, cut off, unparsed)."""
    found = generated(system, rows)
    for row in found:
        row["protocol"] = "direct"
        row["metrics"] = {
            "acc": float(row["correct"]),
            "strict": float(row["correct"] and not row["details"]["truncated"]),
        }
    return found


def test_direct_answers_are_not_flagged_for_being_cut_off_and_keep_a_strict_score():
    # right and finished, right but went on past the budget, wrong, unread
    rows = direct_rows("base", [(True, 2, False, False), (True, 16, True, False), (False, 3, False, False)] * 20)
    rows += direct_rows("base", [(False, 16, True, True)] * 20)
    for index, row in enumerate(rows):
        row["id"] = f"q{index}"
    facts = generation_facts(rows)
    assert (facts["truncated"], facts["truncated_rate"]) == (40, 0.5)
    assert facts["truncation_flag"] is False  # a direct answer is read in its first tokens: a cut costs nothing
    assert (facts["strict"], facts["strict_rate"]) == (20, 0.25) and facts["unparsed_rate"] == 0.25
    row = summary_row(rows, Track="cladder, direct")
    assert row["Score (%)"] == 50.0 and row["Unparsed (%)"] == 25.0
    assert list(row) == ["System", "Track", "n", "Score (%)", "95% CI", "Unparsed (%)", "New tokens"]
    # the same counts on a free track are a warning: there the score needs the answer to end
    for entry in rows:
        entry["protocol"] = "free"
    assert generation_facts(rows)["truncation_flag"] is True
    assert isinstance(summary_row(rows)["Cut off (%)"], Flagged)
    # the strict score exists only where every result carries it
    del rows[0]["metrics"]["strict"]
    assert "strict" not in generation_facts(rows)


def test_responses_without_a_verdict_of_the_judge_are_counted():
    rows = generated("base", [(True, 20, False, None), (False, 30, False, None), (False, 25, False, None)])
    for row, unjudged in zip(rows, (False, False, True)):
        row["details"]["unjudged"] = unjudged
    facts = generation_facts(rows)
    assert (facts["unjudged"], facts["unjudged_rate"]) == (1, pytest.approx(1 / 3))
    row = summary_row(rows)
    assert row["Unjudged (%)"] == pytest.approx(100 / 3) and row["Cut off (%)"] == 0.0


def test_tables_show_the_truncation_rate_and_flag_it_above_one_percent():
    clean = generated("base", [(index % 2 == 0, 100, False, None) for index in range(200)])
    cut = generated(
        "scar", [(index % 2 == 0, 100 if index % 10 else 1024, index % 10 == 0, None) for index in range(200)]
    )
    row = summary_row(cut, Benchmark="math500")
    assert isinstance(row["Cut off (%)"], Flagged) and row["Cut off (%)"] == pytest.approx(10.0)
    assert row["New tokens"] == pytest.approx(192.4) and "Unparsed (%)" not in row
    assert not isinstance(summary_row(clean)["Cut off (%)"], Flagged) and summary_row(clean)["Cut off (%)"] == 0.0
    text = table(comparison_rows({"base": clean, "scar": cut}, n_boot=200, Benchmark="math500"), formats={"p": 3})
    lines = text.splitlines()
    assert lines[0] == (
        "| System | Benchmark | n | Score (%) | 95% CI | Cut off (%) | New tokens | Δ (pp) | Δ 95% CI | p |"
    )
    assert lines[1] == "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"  # a flagged number is still a number
    assert lines[2].startswith("| base | math500 | 200 | 50.0 | 43.1–56.9 | 0.0 | 100.0 |")
    assert lines[3].startswith("| scar | math500 | 200 | 50.0 | 43.1–56.9 | 10.0 ⚠ | 192.4 |")
    assert table([{"x": Flagged(3.26)}, {"x": 1.0}]).splitlines()[2:] == ["| 3.3 ⚠ |", "| 1.0 |"]
    assert "Cut off (%)" not in summary_row(results("base", [1, 0]))  # nothing was generated: no such column
