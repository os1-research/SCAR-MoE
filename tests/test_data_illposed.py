"""Well-posed / ill-posed pairs for the epistemic brake: balance, matching and per-family soundness."""

from __future__ import annotations

import ast
import re
from collections import Counter
from difflib import SequenceMatcher

import pytest

from scar_moe.data import _sandbox as sandbox
from scar_moe.data import forge, illposed
from scar_moe.data.illposed import BrakeExample

CODE_QUESTION = re.compile(r"```python\n(.*?)\n```\nWhat does `(.*)` return\?", re.DOTALL)


@pytest.fixture(scope="module")
def pairs() -> list[tuple[BrakeExample, BrakeExample]]:
    return illposed.generate_brake_pairs(400, seed=0)


def of_family(pairs, family: str, template: str | None = None):
    return [
        pair
        for pair in pairs
        if pair[0].meta["family"] == family and template in (None, pair[0].meta["template"])
    ]


def numbers(text: str) -> list[int]:
    return [int(token) for token in re.findall(r"\d+", text)]


# --------------------------------------------------------------------------- structure


def test_generation_is_deterministic_and_prefix_stable():
    examples = illposed.generate_brake_examples(300, seed=4)
    assert illposed.generate_brake_examples(300, seed=4) == examples
    assert illposed.generate_brake_examples(77, seed=4) == examples[:77]
    assert illposed.generate_brake_examples(60, seed=5) != examples[:60]
    assert illposed.generate_brake_examples(0) == []
    with pytest.raises(ValueError):
        illposed.generate_brake_examples(-1)


def test_labels_are_balanced_in_every_even_prefix():
    examples = illposed.generate_brake_examples(500, seed=1)
    assert Counter(example.label for example in examples) == {"well_posed": 250, "ill_posed": 250}
    for length in (2, 10, 124, 386):
        assert Counter(example.label for example in examples[:length])["ill_posed"] == length // 2
    odd = Counter(example.label for example in illposed.generate_brake_examples(51, seed=1))
    assert abs(odd["well_posed"] - odd["ill_posed"]) == 1
    # Neither label is tied to a position inside the pair.
    first_labels = Counter(examples[index].label for index in range(0, 500, 2))
    assert min(first_labels.values()) >= 90


def test_matched_pairs_are_adjacent_and_share_their_template():
    examples = illposed.generate_brake_examples(200, seed=2)
    for first, second in zip(examples[::2], examples[1::2]):
        assert {first.label, second.label} == set(illposed.LABELS)
        assert first.meta["pair"] == second.meta["pair"]
        assert (first.meta["family"], first.meta["template"]) == (second.meta["family"], second.meta["template"])


def test_families_are_balanced_and_prompts_are_diverse(pairs):
    families = Counter(well.meta["family"] for well, _ in pairs)
    assert families == dict.fromkeys(illposed.FAMILIES, 80)
    prompts = [example.prompt for pair in pairs for example in pair]
    assert len(set(prompts)) >= 0.9 * len(prompts)
    assert len({ill.prompt for _, ill in pairs}) == len(pairs)


def test_examples_are_well_formed(pairs):
    for well, ill in pairs:
        assert (well.label, ill.label) == ("well_posed", "ill_posed")
        for example in (well, ill):
            assert all(text.strip() for text in (example.prompt, example.target, example.reason))
        assert well.prompt != ill.prompt
        assert well.meta["answer"] in well.target
        # An abstention has to say what is missing, contradictory or unverified.
        assert ill.meta["issue"] in ill.target
        assert len(ill.target.split()) > len(well.target.split())


def test_the_ill_posed_twin_is_a_small_edit_of_the_solvable_prompt(pairs):
    for well, ill in pairs:
        assert SequenceMatcher(None, well.prompt, ill.prompt).ratio() >= 0.55, (well.prompt, ill.prompt)


def test_jsonl_round_trip_for_brake_examples(tmp_path):
    examples = illposed.generate_brake_examples(40, seed=3)
    path = tmp_path / "brake.jsonl"
    assert forge.write_jsonl(path, examples) == 40
    assert forge.read_jsonl(path, BrakeExample) == examples


# --------------------------------------------------------------------------- family soundness


def test_missing_quantity_answers_are_right_and_the_twin_lacks_a_number(pairs):
    family = of_family(pairs, "missing_quantity")
    assert {well.meta["template"] for well, _ in family} == {problem.name for problem in illposed._WORD_PROBLEMS}
    for well, ill in family:
        assert len(numbers(ill.prompt)) == len(numbers(well.prompt)) - 1
        assert ill.reason == f"Missing quantity: {ill.meta['issue']}."
    for well, _ in of_family(pairs, "missing_quantity", "area"):
        length, width = numbers(well.prompt)
        assert numbers(well.target) == [length * width]
    for well, _ in of_family(pairs, "missing_quantity", "change"):
        count, price, note = numbers(well.prompt)
        assert numbers(well.target) == [note - count * price] and note > count * price
    for well, _ in of_family(pairs, "missing_quantity", "tank"):
        capacity, rate = numbers(well.prompt)
        assert numbers(well.target) == [capacity // rate] and capacity % rate == 0


def test_contradictory_premises_really_contradict(pairs):
    assert illposed.consistent_rankings(["a", "b", "c"], [("a", "b"), ("b", "c")]) == [("a", "b", "c")]
    assert illposed.consistent_rankings(["a", "b", "c"], [("a", "b"), ("b", "c"), ("c", "a")]) == []
    for well, ill in of_family(pairs, "contradictory_premises", "headcount"):
        total, first, second = numbers(well.prompt)
        assert total == first + second and numbers(well.target) == [first - second]
        wrong_total, *rest = numbers(ill.prompt)
        assert rest == [first, second] and wrong_total != total
    for well, ill in of_family(pairs, "contradictory_premises", "perimeter"):
        length, width, perimeter = numbers(well.prompt)
        assert perimeter == 2 * (length + width) and numbers(well.target) == [length * width]
        assert numbers(ill.prompt)[2] != perimeter
    for well, ill in of_family(pairs, "contradictory_premises", "ranking"):
        assert ill.prompt.count(" than ") == well.prompt.count(" than ") + 1
        assert well.target.rstrip(".") == well.prompt.split()[0]
    assert len(of_family(pairs, "contradictory_premises", "age_gap")) > 0


def test_unidentifiable_effect_differs_only_in_how_groups_were_formed(pairs):
    for well, ill in of_family(pairs, "unidentifiable_effect"):
        assert "randomised trial" in well.prompt and "decided for themselves" in ill.prompt
        assert well.prompt.split(". ", 1)[1] == ill.prompt.split(". ", 1)[1]
        _, treated, untreated = numbers(well.prompt)
        assert numbers(well.target) == [abs(treated - untreated)]
        assert ("raised" in well.target) == (treated > untreated)
        assert "assumes" in ill.target and "randomised" in ill.target


def test_unknown_entities_are_invented_and_known_ones_are_answered_from_the_bank(pairs):
    known = {entity.lower(): answer for kind in illposed._FACT_KINDS for entity, answer in kind.facts}
    kinds = {kind.name: kind for kind in illposed._FACT_KINDS}
    family = of_family(pairs, "unknown_entity")
    assert {well.meta["template"] for well, _ in family} == set(kinds)
    for well, ill in family:
        assert ill.meta["issue"].lower() not in known
        assert ill.meta["issue"] in ill.prompt
        facts = dict(kinds[well.meta["template"]].facts)
        entity = max((name for name in facts if name in well.prompt), key=len)  # "tin" is inside "platinum"
        assert well.meta["answer"] == facts[entity]


def call_arguments(call: str) -> list:
    return [ast.literal_eval(argument) for argument in ast.parse(call, mode="eval").body.args]


def test_underspecified_code_is_answerable_only_in_its_complete_form(pairs):
    family = of_family(pairs, "underspecified_code")
    assert {well.meta["template"] for well, _ in family} == {"missing_argument", "missing_helper"}
    for well, ill in family:
        source, call = CODE_QUESTION.fullmatch(well.prompt).groups()
        entry = call.split("(")[0]
        outcome = sandbox.run(sandbox.load(source, entry), call_arguments(call))
        assert outcome.ok and well.target == f"`{outcome.value!r}`."
        broken_source, broken_call = CODE_QUESTION.fullmatch(ill.prompt).groups()
        assert f"`{ill.meta['issue']}`" in ill.target and "print(" in ill.target
        if well.meta["template"] == "missing_argument":
            assert broken_source == source
            with pytest.raises(ValueError):
                call_arguments(broken_call)
        else:
            assert broken_call == call
            assert sandbox.run(sandbox.load(broken_source, entry), call_arguments(call)).error == "NameError"
