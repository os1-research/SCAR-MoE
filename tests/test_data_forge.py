"""Counterfactual triplet forge: determinism, per-family verification, balance and diversity."""

from __future__ import annotations

import dataclasses
import itertools
import json
import re
from collections import Counter
from fractions import Fraction
from statistics import median

import pytest

from scar_moe.data import _sandbox as sandbox
from scar_moe.data import forge, forge_causal, forge_code, forge_logic, forge_math
from scar_moe.data._common import derive_rng, draw, draw_from

CODE_BLOCK = re.compile(r"```python\n(.*?)\n```", re.DOTALL)


@pytest.fixture(scope="module")
def triplets() -> list[forge.Triplet]:
    return forge.generate_triplets(800, seed=0)


def by_domain(triplets: list[forge.Triplet], domain: str) -> list[forge.Triplet]:
    return [triplet for triplet in triplets if triplet.domain == domain]


def by_template(triplets: list[forge.Triplet], template: str) -> list[forge.Triplet]:
    return [triplet for triplet in triplets if triplet.meta["template"] == template]


# --------------------------------------------------------------------------- generation


def test_generation_is_deterministic_and_prefix_stable(triplets):
    assert forge.generate_triplets(800, seed=0) == triplets
    assert forge.generate_triplets(123, seed=0) == triplets[:123]
    assert forge.generate_triplets(40, seed=1) != triplets[:40]


def test_iter_triplets_is_lazy_and_checks_arguments_immediately():
    endless = forge.iter_triplets(seed=3)
    assert list(itertools.islice(endless, 7)) == forge.generate_triplets(7, seed=3)
    for bad in ({"n": -1}, {"domains": ("poetry",)}, {"domains": ()}):
        with pytest.raises(ValueError):
            forge.iter_triplets(**bad)


def test_domains_are_balanced():
    counts = Counter(triplet.domain for triplet in forge.generate_triplets(103, seed=5))
    assert set(counts) == set(forge.DOMAINS)
    assert max(counts.values()) - min(counts.values()) <= 1
    subset = Counter(triplet.domain for triplet in forge.generate_triplets(31, seed=5, domains=("logic", "code")))
    assert subset == {"logic": 16, "code": 15}
    assert {triplet.domain for triplet in forge.generate_triplets(8, domains="math")} == {"math"}


def test_unbalanced_generation_still_covers_every_domain():
    counts = Counter(triplet.domain for triplet in forge.generate_triplets(400, seed=2, balanced=False))
    assert set(counts) == set(forge.DOMAINS)
    assert len(set(counts.values())) > 1


@pytest.mark.parametrize("domain", forge.DOMAINS)
def test_every_template_and_flaw_type_is_used(triplets, domain):
    family = by_domain(triplets, domain)
    assert {triplet.meta["template"] for triplet in family} == {template.name for template in forge.FAMILIES[domain]}
    assert {triplet.flaw_type for triplet in family} == set(forge.FLAW_TYPES[domain])


@pytest.mark.parametrize("domain", forge.DOMAINS)
def test_prompts_are_diverse(domain):
    # Raw draws, without the duplicate filter that generate_triplets applies on top.
    rng = derive_rng(11, "diversity", domain)
    prompts = [draw(forge.FAMILIES[domain], rng)[2].prompt for _ in range(500)]
    assert len(set(prompts)) >= 450
    generated = forge.generate_triplets(500, seed=11, domains=(domain,))
    assert len({triplet.prompt for triplet in generated}) >= 495


def test_texts_are_concise(triplets):
    words = [len(f"{triplet.prompt} {triplet.positive}".split()) for triplet in triplets]
    assert 40 <= median(words) <= 200
    assert min(words) >= 15 and max(words) <= 230


def test_template_inventory():
    assert {domain: len(family) for domain, family in forge.FAMILIES.items()} == {
        "math": 13,
        "code": 30,
        "causal": 5,
        "logic": 18,
    }


# --------------------------------------------------------------------------- validation


def test_every_item_validates_and_is_json_serialisable(triplets):
    for triplet in triplets:
        assert forge.validate(triplet) is True
        assert forge.Triplet.from_dict(json.loads(json.dumps(triplet.to_dict()))) == triplet
        assert triplet.positive != triplet.negative
        assert all(getattr(triplet, name).strip() for name in ("prompt", "positive", "negative", "flaw_type"))


def test_validate_rejects_damaged_items(triplets):
    triplet = by_domain(triplets, "math")[0]
    damaged_spec = json.loads(json.dumps(triplet.meta))
    damaged_spec["spec"]["site"] = "sign_error@nowhere"
    cases = {
        "identical completions": dataclasses.replace(triplet, negative=triplet.positive),
        "swapped completions": dataclasses.replace(triplet, positive=triplet.negative, negative=triplet.positive),
        "edited text": dataclasses.replace(triplet, negative=triplet.negative + " "),
        "empty prompt": dataclasses.replace(triplet, prompt="  "),
        "unknown domain": dataclasses.replace(triplet, domain="poetry"),
        "foreign flaw type": dataclasses.replace(triplet, flaw_type="off_by_one"),
        "missing meta": dataclasses.replace(triplet, meta={}),
        "unknown template": dataclasses.replace(triplet, meta={**triplet.meta, "template": "nope"}),
        "damaged spec": dataclasses.replace(triplet, meta=damaged_spec),
        "edited meta": dataclasses.replace(triplet, meta={**triplet.meta, "answer": "42"}),
    }
    for label, damaged in cases.items():
        assert not forge.is_valid(damaged), label
        with pytest.raises(forge.InvalidTriplet):
            forge.validate(damaged)


def test_validate_never_executes_stored_text(triplets, monkeypatch):
    triplet = by_domain(triplets, "code")[0]
    injected = triplet.negative.replace("```python\n", "```python\nRAN_INJECTED_CODE = True\n")
    loaded: list[str] = []
    original = sandbox.load

    def recording_load(source: str, entry: str) -> sandbox.Program:
        loaded.append(source)
        return original(source, entry)

    monkeypatch.setattr(sandbox, "load", recording_load)
    with pytest.raises(forge.InvalidTriplet):
        forge.validate(dataclasses.replace(triplet, negative=injected))
    assert loaded and not any("RAN_INJECTED_CODE" in source for source in loaded)


def test_jsonl_round_trip(triplets, tmp_path):
    path = tmp_path / "nested" / "triplets.jsonl"
    assert forge.write_jsonl(path, triplets[:60]) == 60
    restored = forge.read_jsonl(path)
    assert restored == triplets[:60]
    assert all(forge.validate(triplet) for triplet in restored)
    assert len(path.read_text(encoding="utf-8").splitlines()) == 60


# --------------------------------------------------------------------------- math


def test_math_answers_are_exact_and_flaws_change_them(triplets):
    problems = forge_math._BY_NAME
    for triplet in by_domain(triplets, "math"):
        name, spec = triplet.meta["template"], triplet.meta["spec"]
        good = forge_math.derive(name, spec["params"])
        bad = forge_math.derive(name, spec["params"], spec["site"])
        assert problems[name].check(spec["params"], good.answer)
        assert not problems[name].check(spec["params"], bad.answer)
        assert triplet.positive.endswith(f"Answer: {good.answer_text}")
        assert triplet.negative.endswith(f"Answer: {bad.answer_text}")
        assert triplet.flaw_type == spec["site"].split("@")[0]


def test_math_final_answers_solve_the_stated_equation(triplets):
    # Independent of the generator: read the equation's numbers and the printed answers back.
    checked = 0
    for triplet in by_template(triplets, "linear_two_sided"):
        p = triplet.meta["spec"]["params"]

        def residual(completion: str) -> Fraction:
            x = Fraction(completion.rsplit("= ", 1)[1])
            return (p["a"] * x + p["b"]) - (p["c"] * x + p["d"])

        assert residual(triplet.positive) == 0
        assert residual(triplet.negative) != 0
        checked += 1
    assert checked >= 5


def test_math_negative_has_one_corrupted_step_that_propagates(triplets):
    for triplet in by_domain(triplets, "math"):
        good, bad = triplet.positive.split("\n"), triplet.negative.split("\n")
        first_difference = triplet.meta["flaw_step"] - 1
        assert good[:first_difference] == bad[:first_difference]
        assert good[first_difference] != bad[first_difference]
        assert good[-1] != bad[-1]


def test_math_fractions_are_exact(triplets):
    for triplet in by_template(triplets, "fraction_sum"):
        p = triplet.meta["spec"]["params"]
        expected = Fraction(p["a"], p["b"]) + p["sign"] * Fraction(p["c"], p["d"])
        assert Fraction(triplet.meta["answer"]) == expected
        assert Fraction(triplet.meta["wrong_answer"]) != expected


def test_slip_only_corrupts_its_active_site():
    recorder = forge_math.Slip()
    assert recorder("step", 10, sign_error=-10, arithmetic_slip=11, same=10, unavailable=None) == 10
    assert recorder.sites == ["sign_error@step", "arithmetic_slip@step"] and recorder.hits == 0
    active = forge_math.Slip("arithmetic_slip@step")
    assert active("step", 10, sign_error=-10, arithmetic_slip=11) == 11
    assert active("other", 5, arithmetic_slip=6) == 5
    assert active.hits == 1


def test_every_math_problem_offers_several_flaws():
    for template in forge_math.TEMPLATES:
        kinds: set[str] = set()
        for index in range(40):
            spec, _ = draw_from(template, derive_rng(4, template.name, index))
            kinds.update(site.split("@")[0] for site in forge_math.flaw_sites(template.name, spec["params"]))
        assert len(kinds) >= 2, template.name
        assert kinds <= set(forge_math.FLAW_TYPES)


# --------------------------------------------------------------------------- code


def run_stored(completion: str, entry: str, tests: list[list]) -> list[sandbox.Outcome]:
    source = CODE_BLOCK.fullmatch(completion).group(1)
    program = sandbox.load(source, entry)
    return [sandbox.run(program, args) for args in tests]


def test_code_family_really_executes_and_discriminates(triplets):
    family = by_domain(triplets, "code")
    assert len(family) == 200
    for triplet in family:
        entry, tests, expected = triplet.meta["entry_point"], triplet.meta["spec"]["tests"], triplet.meta["expected"]
        passing = run_stored(triplet.positive, entry, tests)
        assert [outcome.value for outcome in passing] == expected
        assert all(outcome.ok for outcome in passing)
        failing = run_stored(triplet.negative, entry, tests)
        failed = [i for i, (outcome, want) in enumerate(zip(failing, expected)) if not forge_code._same(outcome, want)]
        assert failed and failed == triplet.meta["failing_tests"]
        assert all(outcome.error != "StepLimit" for outcome in failing)


def test_code_negative_differs_from_positive_by_one_local_edit(triplets):
    for triplet in by_domain(triplets, "code"):
        good, bad = triplet.positive.split("\n"), triplet.negative.split("\n")
        assert len(good) == len(bad)
        assert 1 <= sum(a != b for a, b in zip(good, bad)) <= 2


def test_every_registered_bug_is_exposed_by_the_fixed_edge_cases():
    for task in forge_code.TASKS:
        names = {"fn": task.fn_names[0], "xs": "xs", "s": "s"}
        edge = [list(case) for case in task.edge_cases]
        expected = forge_code.expected_outputs(task, edge)
        reference = sandbox.load(forge_code.render(task, names), names["fn"])
        assert all(forge_code._same(sandbox.run(reference, args), want) for args, want in zip(edge, expected))
        for bug in task.bugs:
            assert task.source.count(bug.old) == 1, (task.name, bug)
            assert bug.kind in forge_code.FLAW_TYPES
            buggy = sandbox.load(forge_code.render(task, names, bug), names["fn"])
            outcomes = [sandbox.run(buggy, args) for args in edge]
            assert all(outcome.error != "StepLimit" for outcome in outcomes), (task.name, bug)
            assert any(not forge_code._same(o, want) for o, want in zip(outcomes, expected)), (task.name, bug)


def test_example_in_code_prompt_is_true(triplets):
    for triplet in by_domain(triplets, "code")[:60]:
        spec = triplet.meta["spec"]
        call = forge_code.call_text(spec["fn"], spec["tests"][spec["example"]])
        assert f"`{call}` returns `{triplet.meta['expected'][spec['example']]!r}`" in triplet.prompt


def test_sandbox_stops_runaway_code_and_restricts_the_namespace():
    spin = sandbox.load("def spin(n):\n    while n != 0:\n        n = n\n    return n\n", "spin")
    assert sandbox.run(spin, [1]).error == "StepLimit"
    assert sandbox.run(spin, [0]) == sandbox.Outcome(value=0)
    assert sandbox.run(sandbox.load("def f():\n    return open('x')\n", "f"), []).error == "NameError"
    for source in ("import os\n", "def f():\n    return ().__class__\n", "def f():\n    return __import__('os')\n"):
        with pytest.raises(sandbox.UnsafeTemplate):
            sandbox.load(source, "f")
    with pytest.raises(sandbox.UnsafeTemplate):
        sandbox.load("x = 1\n", "f")


def test_sandbox_runs_on_a_copy_of_the_arguments_and_restores_tracing():
    import sys

    program = sandbox.load("def push(xs):\n    xs.append(1)\n    return xs\n", "push")
    argument = [0]
    before = sys.gettrace()
    assert sandbox.run(program, [argument]).value == [0, 1]
    assert argument == [0]
    assert sys.gettrace() is before


# --------------------------------------------------------------------------- causal


def rates(cells: list[list[int]]) -> list[Fraction]:
    return [Fraction(hits, size) for hits, size in cells]


def test_simpson_tables_really_reverse(triplets):
    family = by_template(triplets, "simpsons_paradox")
    assert len(family) == 40
    for triplet in family:
        better, worse = triplet.meta["strata"]
        for ahead, behind in zip(rates(better), rates(worse)):
            assert ahead > behind
        pooled_better, pooled_worse = triplet.meta["pooled"]
        assert pooled_better == [sum(cell[0] for cell in better), sum(cell[1] for cell in better)]
        assert pooled_worse == [sum(cell[0] for cell in worse), sum(cell[1] for cell in worse)]
        assert Fraction(*pooled_better) < Fraction(*pooled_worse)
        for hits, size in (*better, *worse, pooled_better, pooled_worse):
            assert f"{hits}/{size} (" in triplet.prompt
        # The sound answer names the arm that took the harder cases, whichever name it carries.
        winner, loser = (text.split(".")[0].lower() for text in (triplet.positive, triplet.negative))
        background = next(line for line in triplet.prompt.split("\n") if line.startswith("Background:")).lower()
        assert winner in background and loser not in background


@pytest.mark.parametrize("template", ["confounding", "mediation"])
def test_stratified_tables_have_no_gap_inside_strata_but_a_pooled_gap(triplets, template):
    for triplet in by_template(triplets, template):
        first, second = triplet.meta["strata"]
        assert rates(first) == rates(second)
        pooled_first, pooled_second = (Fraction(*cell) for cell in triplet.meta["pooled"])
        assert pooled_first - pooled_second >= Fraction(3, 100)


def test_collider_tables_are_independent_before_selection_only(triplets):
    for triplet in by_template(triplets, "collider_bias"):
        with_trait, without_trait = rates(triplet.meta["population"])
        assert with_trait == without_trait
        selected_with, selected_without = rates(triplet.meta["selected"])
        assert selected_with == with_trait and selected_without == 1


def test_d_separation():
    chain, fork, collider = (("X", "M"), ("M", "Y")), (("Z", "X"), ("Z", "Y")), (("X", "S"), ("Y", "S"))
    assert forge_causal.d_connected(chain, "X", "Y") and not forge_causal.d_connected(chain, "X", "Y", ("M",))
    assert forge_causal.d_connected(fork, "X", "Y") and not forge_causal.d_connected(fork, "X", "Y", ("Z",))
    assert not forge_causal.d_connected(collider, "X", "Y") and forge_causal.d_connected(collider, "X", "Y", ("S",))
    with_child = (*collider, ("S", "D"))
    assert forge_causal.d_connected(with_child, "X", "Y", ("D",))
    assert forge_causal.causes(chain, "X", "Y") and not forge_causal.causes(chain, "Y", "X")
    assert not forge_causal.causes(fork, "X", "Y")
    assert all(forge_causal._graph_supports(kind) for kind in forge_causal.FLAW_TYPES)


@pytest.mark.parametrize("domain", ["causal", "logic"])
def test_the_verdict_word_does_not_reveal_the_sound_completion(triplets, domain):
    family = [t for t in by_domain(triplets, domain) if t.positive.split(".")[0] in ("Yes", "No")]
    assert len(family) >= 150
    sound_yes = sum(triplet.positive.startswith("Yes.") for triplet in family)
    assert 0.35 <= sound_yes / len(family) <= 0.65
    assert all(triplet.positive.split(".")[0] != triplet.negative.split(".")[0] for triplet in family)


@pytest.mark.parametrize("domain", ["causal", "logic"])
def test_completion_length_does_not_reveal_the_sound_completion(domain):
    overall = []
    for template in forge.FAMILIES[domain]:
        drafts = [draw_from(template, derive_rng(9, "length", template.name, index))[1] for index in range(60)]
        longer = [len(candidate.positive.split()) > len(candidate.negative.split()) for candidate in drafts]
        shorter = [len(candidate.positive.split()) < len(candidate.negative.split()) for candidate in drafts]
        assert any(longer) and any(shorter), template.name
        overall += longer
    assert 0.3 <= sum(overall) / len(overall) <= 0.7


@pytest.mark.parametrize("domain", ["math", "code"])
def test_derivations_and_programs_keep_their_length_when_corrupted(triplets, domain):
    for triplet in by_domain(triplets, domain):
        assert abs(len(triplet.positive.split()) - len(triplet.negative.split())) <= 12


# --------------------------------------------------------------------------- logic


def test_model_checker_on_textbook_forms():
    p, q, r = ("atom", "P"), ("atom", "Q"), ("atom", "R")
    assert forge_logic.entails([("if", p, q), p], q)
    assert forge_logic.entails([("if", p, q), ("not", q)], ("not", p))
    assert forge_logic.entails([("if", p, q), ("if", q, r)], ("if", p, r))
    assert forge_logic.entails([("or", p, q), ("not", p)], q)
    assert not forge_logic.entails([("if", p, q), q], p)
    assert not forge_logic.entails([("if", p, q), ("not", p)], ("not", q))
    assert forge_logic.countermodel([("if", p, q), q], p) == ({"P": False, "Q": True},)
    assert forge_logic.entails([("all", "A", "B"), ("all", "B", "C")], ("all", "A", "C"))
    assert not forge_logic.entails([("all", "A", "B"), ("all", "C", "B")], ("all", "A", "C"))
    assert not forge_logic.entails([("all", "A", "B")], ("all", "B", "A"))
    assert forge_logic.entails([("no", "A", "B")], ("no", "B", "A"))
    assert not forge_logic.entails([("all", "A", "B")], ("some", "A", "B"))  # no existential import


def test_declared_validity_matches_model_checking():
    forms = {form.name: form for form in forge_logic.FORMS}
    assert {"modus_ponens", "modus_tollens", "hypothetical_syllogism", "disjunctive_syllogism"} <= set(forms)
    for form in forge_logic.FORMS:
        assert forge_logic.entails(form.premises, form.conclusion) == form.valid, form.name
        twin = forms[form.twin]
        assert twin.twin == form.name and twin.valid != form.valid
        assert bool(form.fallacy) != form.valid
    named = {"affirming_the_consequent", "denying_the_antecedent", "undistributed_middle", "illicit_conversion"}
    assert named <= {form.fallacy for form in forge_logic.FORMS}


def test_logic_verdicts_follow_validity(triplets):
    for triplet in by_domain(triplets, "logic"):
        valid = triplet.meta["valid"]
        assert triplet.positive.startswith("Yes." if valid else "No.")
        assert triplet.negative.startswith("No." if valid else "Yes.")
        assert (triplet.flaw_type == forge_logic.REJECTED_VALID) == valid
