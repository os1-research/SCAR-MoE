"""The task of the causal organ: Corr2Cause as direct records with gold labels, balanced by hypothesis form.

No test touches the network: the Hub gateway is replaced by fabricated rows with the schema of the dataset.
"""

from __future__ import annotations

import logging
import re
from collections import Counter, defaultdict

import pytest
from test_data_support import serve, unreachable

from scar_moe.data import _benchmarks, causal, distill_pool
from scar_moe.data.causal import CORR2CAUSE, FORGE, QUESTION, gold_answer, grade
from scar_moe.eval import direct

REPO = "causal-nlp/corr2cause"
FORMS = {"parent", "non-parent ancestor", "non-child descendant", "has_collider", "has_confounder"}
#: Hypotheses per template: `(text, whether a later letter is named as the cause of an earlier one)`.
HYPOTHESES = {
    "parent": ("A directly causes B.", False),
    "child": ("B directly causes A.", True),
    "non-parent ancestor": ("A causes something else which causes C.", False),
    "non-child descendant": ("B is a cause for D, but not a direct one.", False),
    "has_collider": ("There exists at least one collider (i.e., common effect) of A and B.", False),
    "has_confounder": ("There exists at least one confounder (i.e., common cause) of C and D.", False),
}
BACKWARD = {
    "non-parent ancestor": "C causes something else which causes A.",
    "non-child descendant": "D is a cause for B, but not a direct one.",
}
SUFFIX = f"\n{QUESTION}\n\n{direct.YES_NO_INSTRUCTION}"
PARAPHRASED_FILE, RENAMED_FILE = (causal._PERTURBED_FILES[split][0] for split in causal.PERTURBED)
#: How the perturbed test sets word the hypotheses, and the name of each template in their ids.
REWORDED = {
    "parent": ("{0} directly affects {1}.", "parent"),
    "child": ("{0} directly affects {1}.", "child"),
    "non-parent ancestor": ("{0} influences {1} through some mediator(s).", "non-parent_ancestor"),
    "non-child descendant": ("{0} influences {1} through some mediator(s).", "non-child_descendant"),
    "has_collider": ("{0} and {1} together cause some other variable(s).", "has_collider"),
    "has_confounder": ("Some variable(s) cause(s) both {0} and {1}.", "has_confounder"),
}
#: How legacy asked the same rows (the wording of the first distillation pool).
LEGACY_QUESTION = "Is the hypothesis necessarily true given the premise? Answer Yes or No."


def premise(number: int) -> str:
    relations = " ".join(f"A correlates with {letter}." for letter in "BCD")
    return (
        f"Premise: Suppose there is a closed system of {4 + number % 3} variables, A, B, C and D. All the statistical "
        f"relations among these variables are as follows: {relations} However, B and D are independent given A "
        f"in setting {number}."
    )


def rows(numbers: range) -> list[dict]:
    """Every premise with all six templates; the forward and paired hypotheses are true for every other premise."""
    listed = []
    for number in numbers:
        for position, (template, (hypothesis, backward)) in enumerate(HYPOTHESES.items()):
            label = 0 if backward else (number + position) % 2
            text = f"{premise(number)}\nHypothesis: {hypothesis}"
            listed.append({"input": text, "label": label, "num_variables": 4 + number % 3, "template": template})
        for template, hypothesis in BACKWARD.items():  # never true in the dataset
            text = f"{premise(number)}\nHypothesis: {hypothesis}"
            listed.append({"input": text, "label": 0, "num_variables": 4 + number % 3, "template": template})
    return listed


def datasets() -> dict:
    """Train: premises 0-99; validation: 100-119 and one premise of train, one of test; test: 120-139."""
    return {
        (REPO, None, "train"): rows(range(100)) + [{"input": "No hypothesis here.", "label": 1, "template": "parent"}],
        (REPO, None, "validation"): rows(range(100, 120)) + rows(range(7, 8)) + rows(range(125, 126)),
        (REPO, None, "test"): rows(range(120, 140)),
    }


def renamed(text: str) -> str:
    """Z, Y, X ... for A, B, C ..., as the dataset renames its variables."""
    return re.sub(r"\b([A-Z])\b", lambda match: chr(ord("A") + ord("Z") - ord(match.group(1))), text)


def perturbed_files(test_rows: list[dict]) -> dict:
    """The two perturbed test sets of the dataset for `test_rows`, with the columns and the quirks of the files."""
    paraphrased, renamed_rows = [], []
    for number, row in enumerate(test_rows):
        text, hypothesis = row["input"].split("\nHypothesis: ")
        names = re.findall(r"\b([A-Z])\b", hypothesis)
        wording, relation = REWORDED[row["template"]]
        reworded = wording.format(*names)
        tag = f"num_nodes=4__mec_id={number}__node_i=1__node_j=2__causal_relation={relation}__prob=0.50"
        paraphrased.append({
            "": str(number), "premise": text.removeprefix("Premise: "), "hypothesis": reworded,
            "relation": "entailment" if row["label"] else "neutral", "id": tag,
            "input": f"{text}\nHypothesis: {reworded}", "label": str(row["label"]),
        })  # fmt: skip
        renamed_rows.append({"": str(number), "label": str(row["label"]), "input": renamed(row["input"])})
    mirror = dict(paraphrased[0], id=paraphrased[0]["id"].replace("=parent__", "=child__"))  # the same text, twice
    unknown = {"": "x", "label": "1", "input": "Premise: Another system, Q and R.\nHypothesis: Q directly causes R."}
    return {
        PARAPHRASED_FILE: [mirror, *paraphrased, paraphrased[3], {"input": "no hypothesis", "id": tag}],
        RENAMED_FILE: [unknown, *renamed_rows, renamed_rows[5]],
    }


@pytest.fixture
def hub(monkeypatch):
    served = datasets()
    return served, serve(monkeypatch, served)


@pytest.fixture
def records(hub) -> list[dict]:
    return causal.load_causal_prompts(400, seed=0, val=60, test=80)


def turn(record: dict) -> str:
    return record["messages"][0]["content"]


def setting(record: dict) -> int:
    return int(re.search(r"in setting (\d+)\.", turn(record)).group(1))


def by_split(records: list[dict]) -> dict[str, list[dict]]:
    grouped = defaultdict(list)
    for record in records:
        grouped[record["split"]].append(record)
    return grouped


# --------------------------------------------------------------------------- format


def test_records_are_direct_records_of_the_distillation_pool(records):
    assert len(records) == 400 and len({record["id"] for record in records}) == 400
    for record in records:
        assert set(record) == {"id", "source", "split", "messages", "gold", "check", "kind", "budget", "domain",
                               "labels", "form", "variables"}  # fmt: skip
        assert re.fullmatch(r"causal-corr2cause-\d{5}", record["id"]) and record["source"] == CORR2CAUSE
        assert record["kind"] == distill_pool.DIRECT and record["check"] == "label" and record["domain"] == "causal"
        assert record["labels"] == ["Yes", "No"] and record["gold"] in {"Yes", "No"}
        assert record["budget"] == direct.BUDGETS["yes_no"]  # the number is the eval side's
        assert record["messages"] == [{"role": "user", "content": turn(record)}]
        text = turn(record)
        assert text.startswith("Premise: Suppose there is a closed system of ") and text.endswith(SUFFIX)
        assert text == direct.with_instruction(text.removesuffix(f"\n\n{direct.YES_NO_INSTRUCTION}"), "yes_no")
        assert text.count("\nHypothesis: ") == 1 and record["form"] in FORMS
        assert record["variables"] == 4 + setting(record) % 3
    assert sorted(record["id"] for record in records) == [f"causal-corr2cause-{index:05d}" for index in range(400)]


def test_the_gold_is_the_label_of_the_dataset_and_is_graded_as_a_direct_answer(hub, records):
    served, _ = hub
    labels = {row["input"]: row["label"] for split_rows in served.values() for row in split_rows}
    for record in records:
        gold = "Yes" if labels[turn(record).removesuffix(SUFFIX)] == 1 else "No"
        other = "No" if gold == "Yes" else "Yes"
        assert record["gold"] == gold and gold_answer(record) == gold
        assert grade(record, gold) is True and grade(record, f"**{gold}.**") is True
        assert grade(record, other) is False and grade(record, "It cannot be decided.") is False
        assert grade(record, "Yes and No") is False and grade(record, "") is False
    assert gold_answer is distill_pool.gold_answer and grade is distill_pool.grade  # one place writes a gold as text


# --------------------------------------------------------------------------- splits


def test_test_is_the_test_split_of_the_dataset_and_no_premise_crosses_a_split(records):
    parts = by_split(records)
    settings = {split: {setting(record) for record in members} for split, members in parts.items()}
    assert settings["test"] <= set(range(120, 140)) and len(settings["test"]) > 10
    assert settings["val"] <= set(range(100, 120)) | {7}  # 125 is a premise of the test split, so it is not used
    assert settings["train"] <= set(range(100)) - {7}  # 7 is a premise of the validation split
    assert not settings["train"] & settings["val"] and not settings["val"] & settings["test"]
    assert Counter(record["split"] for record in records) == {"train": 260, "val": 60, "test": 80}
    summary = causal.summarize(records)
    assert summary["shared_premises"] == 0
    assert summary["premises"] == {split: len(found) for split, found in settings.items()}


def test_labels_are_balanced_inside_every_form_and_size_and_the_one_sided_forms_are_left_out(records):
    for split, members in by_split(records).items():
        forms, cells = defaultdict(Counter), defaultdict(Counter)
        for record in members:
            forms[record["form"]][record["gold"]] += 1
            cells[record["form"], record["variables"]][record["gold"]] += 1
        assert set(forms) == FORMS and {variables for _, variables in cells} == {4, 5, 6}, split
        assert all(golds["Yes"] == golds["No"] for golds in cells.values()), split  # so it holds per form too
        sizes = [sum(golds.values()) for golds in forms.values()]
        assert max(sizes) - min(sizes) <= 2, split  # the forms in equal parts
        for form in FORMS:  # and inside a form the numbers of variables
            parts = [sum(golds.values()) for (name, _), golds in cells.items() if name == form]
            assert max(parts) - min(parts) <= 2, (split, form)
    hypotheses = Counter(turn(record).split("\nHypothesis: ")[1].split("\n")[0] for record in records)
    assert set(hypotheses) == {text for text, backward in HYPOTHESES.values() if not backward}
    assert "B directly causes A." not in hypotheses and not set(BACKWARD.values()) & set(hypotheses)


def test_the_size_of_a_problem_says_nothing_about_its_label(monkeypatch):
    def skewed(numbers: range) -> list[dict]:
        """A quarter of the four-variable problems are true, half of the five- and three quarters of the six-."""
        listed = rows(numbers)
        for row in listed:
            number = int(re.search(r"in setting (\d+)\.", row["input"]).group(1))
            forward = [text for text, backward in HYPOTHESES.values() if not backward]
            hypothesis = row["input"].split("\nHypothesis: ")[1]
            if hypothesis in forward:
                row["label"] = int((number // 3 + forward.index(hypothesis)) % 4 < row["num_variables"] - 3)
        return listed

    served = {
        (REPO, None, "train"): skewed(range(240)),
        (REPO, None, "validation"): skewed(range(240, 300)),
        (REPO, None, "test"): skewed(range(300, 360)),
    }
    serve(monkeypatch, served)
    for split, members in served.items():  # in what is read, the size gives the label away
        positive = {size: [row["label"] for row in members if row["num_variables"] == size] for size in (4, 6)}
        assert sum(positive[6]) / len(positive[6]) > 2 * sum(positive[4]) / len(positive[4]), split
    records = causal.load_causal_prompts(700, seed=0, val=100, test=100)
    assert Counter(record["split"] for record in records) == {"train": 500, "val": 100, "test": 100}
    for split, members in by_split(records).items():
        sizes = Counter((record["variables"], record["gold"]) for record in members)
        assert {size for size, _ in sizes} == {4, 5, 6}, split
        assert all(sizes[size, "Yes"] == sizes[size, "No"] for size in (4, 5, 6)), split
        forms = Counter((record["form"], record["variables"], record["gold"]) for record in members)
        assert all(forms[form, size, "Yes"] == forms[form, size, "No"] for form, size, _ in forms), split
    everything = causal.load_causal_prompts(100_000, seed=0, val=0, test=0)  # all that can be balanced
    cells = Counter((record["form"], record["variables"]) for record in everything)
    assert set(cells.values()) == {40, 80} and len(cells) == 15  # twice the rarer label of every cell
    assert all((cells[form, 4], cells[form, 5], cells[form, 6]) == (40, 80, 40) for form in FORMS)


def test_sizes_follow_the_request(hub):
    for n, val, test, expected in (
        (400, 60, 80, (260, 60, 80)),
        (100, 60, 80, (52, 20, 28)),  # at most half is held out, the two splits scaled alike and kept even
        (300, 0, 0, (300, 0, 0)),
        (300, 0, 50, (250, 0, 50)),
        (2000, 5000, 5000, (490, 100, 90)),  # all that can be balanced inside the forms and sizes
    ):
        records = causal.load_causal_prompts(n, seed=0, val=val, test=test)
        found = Counter(record["split"] for record in records)
        assert (found["train"], found["val"], found["test"]) == expected, (n, val, test)
    assert causal.load_causal_prompts(0) == []
    for bad in ({"n": -1}, {"n": 5, "val": -1}, {"n": 5, "test": -2}, {"n": 5, "max_chars": 3}):
        with pytest.raises(ValueError, match="need n, val, test"):
            causal.load_causal_prompts(**bad)


def test_the_result_is_determined_by_the_seed(hub):
    first = causal.load_causal_prompts(300, seed=1, val=40, test=60)
    assert causal.load_causal_prompts(300, seed=1, val=40, test=60) == first
    other = causal.load_causal_prompts(300, seed=2, val=40, test=60)
    assert other != first and {turn(record) for record in other} != {turn(record) for record in first}
    assert [record["id"] for record in first] != sorted(record["id"] for record in first)  # the records are mixed


def test_long_problems_and_benchmark_items_are_left_out(hub):
    served, _ = hub
    extra = "Imagine a self-contained, hypothetical world with only the following conditions: "
    cladder = [dict(row, input=row["input"].replace("Premise: ", f"Premise: {extra}")) for row in rows(range(300, 340))]
    padding = "x" * 400 + " in setting"
    long = [dict(row, input=row["input"].replace("in setting", padding)) for row in rows(range(400, 440))]
    served[REPO, None, "train"] = [*cladder, *long, *served[REPO, None, "train"]]
    records = causal.load_causal_prompts(300, seed=0, val=40, test=60, max_chars=560)
    assert len(records) == 300 and max(len(turn(record)) for record in records) <= 560
    assert {setting(record) for record in records if record["split"] == "train"} <= set(range(100))
    assert not [record for record in records if _benchmarks.is_benchmark_item(turn(record))]
    assert not causal.load_causal_prompts(300, seed=0, max_chars=300)  # nothing is that short


# --------------------------------------------------------------------------- perturbed test sets


def test_the_test_records_follow_again_in_the_wordings_of_the_perturbed_test_sets(hub, caplog):
    served, _ = hub
    plain = causal.load_causal_prompts(400, seed=0, val=60, test=80)
    assert {record["split"] for record in plain} == set(causal.SPLITS)  # the files are out of reach: no such split
    served.update(perturbed_files(served[REPO, None, "test"]))
    records = causal.load_causal_prompts(400, seed=0, val=60, test=80)
    assert records[:400] == plain and causal.PERTURBED == ("test_paraphrased", "test_renamed")
    assert causal.load_causal_prompts(400, seed=0, val=60, test=80, perturbed=False) == plain
    assert len({record["id"] for record in records}) == len(records) == 400 + 2 * 80
    known = {record["id"]: record for record in plain}
    for position, split in enumerate(causal.PERTURBED):
        members = records[400 + 80 * position : 480 + 80 * position]
        assert {record["split"] for record in members} == {split}
        tested = sorted(record["id"] for record in plain if record["split"] == "test")
        assert sorted(record["original"] for record in members) == tested
        for record in members:
            original = known[record["original"]]
            assert set(record) == set(original) | {"original"} and original["split"] == "test"
            same = ("source", "gold", "check", "kind", "budget", "domain", "labels", "form", "variables")
            assert all(record[key] == original[key] for key in same)
            assert turn(record).endswith(SUFFIX) and turn(record) != turn(original)
            assert grade(record, gold_answer(record)) is True
            premise_of = turn(original).split("\nHypothesis: ")[0]
            if split == "test_paraphrased":  # the premise as it was, the hypothesis in other words
                assert turn(record).startswith(premise_of + "\nHypothesis: ")
                wording = REWORDED[record["form"]][0].split("{0}")[-1].split("{1}")[-1]
                assert turn(record).removesuffix(SUFFIX).endswith(wording)
            else:  # the same sentences about Z, Y, X ...
                assert turn(record).removesuffix(SUFFIX) == renamed(turn(original).removesuffix(SUFFIX))
        golds = Counter((record["form"], record["variables"], record["gold"]) for record in members)
        assert all(golds[form, size, "Yes"] == golds[form, size, "No"] for form, size, _ in golds)
    summary = causal.summarize(records)
    assert summary["splits"] == {"train": 260, "val": 60, "test": 80, "test_paraphrased": 80, "test_renamed": 80}
    assert summary["shared_premises"] == 0 and summary["records"] == 560
    assert summary["premises"]["test_paraphrased"] == summary["premises"]["test"] == summary["premises"]["test_renamed"]
    assert summary["golds"]["test_renamed"] == summary["golds"]["test"] == {"No": 40, "Yes": 40}

    del served[RENAMED_FILE]  # one of the two cannot be read
    with caplog.at_level(logging.WARNING, logger="scar_moe.data.causal"):
        partly = causal.load_causal_prompts(400, seed=0, val=60, test=80)
    assert "test_renamed cannot be read and is left out" in caplog.text
    assert partly == records[:480]
    excluded = [turn(records[400])]  # a reworded problem can be excluded like any other
    without = causal.load_causal_prompts(400, seed=0, val=60, test=80, exclude_prompts=excluded)
    assert turn(records[400]) not in {turn(record) for record in without}


def test_no_perturbed_split_without_the_test_split_of_the_dataset(hub, monkeypatch):
    served, _ = hub
    served.update(perturbed_files(served[REPO, None, "test"]))
    del served[REPO, None, "test"]
    records = causal.load_causal_prompts(400, seed=0, val=60, test=80)
    assert {record["split"] for record in records} == set(causal.SPLITS)  # `test` was cut from train
    unreachable(monkeypatch)
    assert {record["split"] for record in causal.load_causal_prompts(100, val=10, test=10)} == set(causal.SPLITS)


# --------------------------------------------------------------------------- the surface baseline


def counted_records(count: int, split: str, told: bool = True) -> list[dict]:
    """Problems in which the premise says outright whether the two variables correlate; the gold follows it or not."""
    listed = []
    for number in range(count):
        linked = number % 2 == 0
        said = "A correlates with B." if linked else "A is independent of B."
        text = (
            f"Premise: Suppose there is a closed system of 3 variables, A, B and C. All the statistical relations "
            f"among these 3 variables are as follows: {said} B correlates with C in case {number}.\n"
            "Hypothesis: A directly causes B."
        )
        gold = "Yes" if (linked if told else number % 4 < 2) else "No"
        listed.append({
            "id": f"{split}-{number}", "split": split, "gold": gold, "form": "parent", "variables": 3,
            "messages": [{"role": "user", "content": direct.with_instruction(f"{text}\n{QUESTION}", "yes_no")}],
        })  # fmt: skip
    return listed


def test_the_surface_baseline_answers_from_counted_statements():
    train, test = counted_records(200, "train"), counted_records(60, "test")
    answers = causal.surface_baseline(train, test)
    assert answers == [record["gold"] for record in test] and set(answers) == {"Yes", "No"}
    model = causal.surface_model(train)
    assert model.predict(test) == answers and model.accuracy(test) == 1.0 and model.accuracy(train) == 1.0
    assert causal.surface_model(train) == model  # the fit is determined by the records
    assert model.forms == ("parent",) and len(model.weights) == len(model.mean) == len(model.scale) == 30
    assert model.predict([]) == [] and model.accuracy([]) == 0.0
    with pytest.raises(ValueError, match="needs training records"):
        causal.surface_model([])
    # a gold that the counted statements do not give away is not learned
    noise = causal.surface_model(counted_records(200, "train", told=False))
    assert 0.4 <= noise.accuracy(counted_records(60, "test", told=False)) <= 0.6


def test_the_surface_features_ignore_names_and_wording():
    record = counted_records(1, "test")[0]
    forms = ("has_collider", "parent")
    features = causal.surface_features(record, forms)
    assert len(features) == 1 + len(forms) + 5 + 3 + 10 + 10 * len(forms)
    assert features[:3] == [1.0, 0.0, 1.0] and features[3:8] == [0.0, 1.0, 0.0, 0.0, 0.0]  # form, 3 variables
    counted = features[11:21]
    assert counted[:3] == [1.0, 0.0, 0.0] and counted[7:] == [0.2, 0.0, 0.2]  # A and B correlate; places 0 and 1
    assert features[21:31] == [0.0] * 10 and features[31:] == counted  # the weights of each form are its own
    text = turn(record)
    other_names = dict(record, messages=[{"role": "user", "content": renamed(text)}])
    other_words = dict(record, messages=[{"role": "user", "content": text.replace("directly causes", "affects")}])
    assert causal.surface_features(other_names, forms) == features
    assert causal.surface_features(other_words, forms) == features
    story = dict(record, form="story", variables=0, messages=[{"role": "user", "content": "Rain makes roads wet."}])
    assert causal.surface_features(story, forms)[11:] == [0.0] * 30  # nothing to count: form and length only


def test_the_summary_can_report_the_surface_baseline(hub):
    served, _ = hub
    served.update(perturbed_files(served[REPO, None, "test"]))
    records = causal.load_causal_prompts(400, seed=0, val=60, test=80)
    assert "surface_baseline" not in causal.summarize(records)
    report = causal.summarize(records, baseline=True)["surface_baseline"]
    assert report["features"] == 1 + 5 + 5 + 3 + 10 + 50
    assert set(report["accuracy"]) == {*causal.SPLITS, *causal.PERTURBED}
    assert all(0.0 <= share <= 1.0 for share in report["accuracy"].values())
    # a reworded problem gets the answer of its original
    assert report["accuracy"]["test_paraphrased"] == report["accuracy"]["test"] == report["accuracy"]["test_renamed"]
    train = [record for record in records if record["split"] == "train"]
    test = [record for record in records if record["split"] == "test"]
    answers = dict(zip((record["id"] for record in test), causal.surface_baseline(train, test)))
    for split in causal.PERTURBED:
        members = [record for record in records if record["split"] == split]
        assert causal.surface_baseline(train, members) == [answers[record["original"]] for record in members]
    assert "surface_baseline" not in causal.summarize([r for r in records if r["split"] != "train"], baseline=True)


# --------------------------------------------------------------------------- exclusion


def test_excluded_prompts_and_their_premises_are_not_used(hub):
    before = causal.load_causal_prompts(400, seed=0, val=60, test=80)
    train = [record for record in before if record["split"] == "train"]
    as_built, without_instruction, legacy_format, premise_only = train[0], train[1], train[2], train[3]
    excluded = [
        turn(as_built),
        turn(without_instruction).removesuffix(f"\n\n{direct.YES_NO_INSTRUCTION}"),
        turn(legacy_format).removesuffix(SUFFIX) + f"\n{LEGACY_QUESTION}",
        turn(premise_only).split("\nHypothesis: ")[0] + "\nHypothesis: Something else entirely.",
    ]
    after = causal.load_causal_prompts(400, seed=0, val=60, test=80, exclude_prompts=excluded)
    gone = {setting(record) for record in (as_built, without_instruction, legacy_format, premise_only)}
    assert len(after) == 400 and not gone & {setting(record) for record in after}  # the whole premise goes
    assert causal.load_causal_prompts(400, seed=0, val=60, test=80, exclude_prompts=[]) == before
    unrelated = ["What is the capital of France?", "Premise: another system.\nHypothesis: A causes B."]
    assert causal.load_causal_prompts(400, seed=0, val=60, test=80, exclude_prompts=unrelated) == before
    assert causal.load_causal_prompts(400, seed=0, val=60, test=80, exclude_prompts=turn(as_built)) != before


# --------------------------------------------------------------------------- fallbacks


def test_a_missing_held_out_split_is_cut_from_train_by_premise(hub, caplog):
    served, _ = hub
    del served[REPO, None, "test"], served[REPO, None, "validation"]
    with caplog.at_level(logging.WARNING, logger="scar_moe.data.causal"):
        records = causal.load_causal_prompts(400, seed=0, val=60, test=80)
    assert "no test split could be read" in caplog.text and "no val split could be read" in caplog.text
    parts = by_split(records)
    assert Counter(record["split"] for record in records) == {"train": 260, "val": 60, "test": 80}
    settings = {split: {setting(record) for record in members} for split, members in parts.items()}
    assert all(found <= set(range(100)) for found in settings.values())
    assert not settings["train"] & settings["val"] and not settings["train"] & settings["test"]
    assert not settings["val"] & settings["test"] and causal.summarize(records)["shared_premises"] == 0
    for members in parts.values():
        assert Counter(record["gold"] for record in members)["Yes"] == len(members) // 2


def test_generated_stories_stand_in_when_the_dataset_is_out_of_reach(monkeypatch, caplog):
    unreachable(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="scar_moe.data.causal"):
        records = causal.load_causal_prompts(200, seed=0, val=30, test=40)
    assert "cannot be read" in caplog.text and "the result is generated data" in caplog.text
    assert len(records) == 200 and {record["source"] for record in records} == {FORGE}
    assert all(re.fullmatch(r"causal-forge-\d{5}", record["id"]) for record in records)
    assert Counter(record["split"] for record in records) == {"train": 130, "val": 30, "test": 40}
    for record in records:
        assert record["kind"] == distill_pool.DIRECT and record["check"] == "label"
        assert record["budget"] == direct.BUDGETS["yes_no"]
        assert turn(record).endswith(f"?\n\n{direct.YES_NO_INSTRUCTION}") and QUESTION not in turn(record)
        assert grade(record, gold_answer(record)) is True and record["domain"] == "causal"
    for members in by_split(records).values():
        assert Counter(record["gold"] for record in members)["Yes"] == len(members) // 2
    assert len({turn(record) for record in records}) == 200
    assert causal.load_causal_prompts(200, seed=0, val=30, test=40) == records
    assert causal.load_causal_prompts(200, seed=1, val=30, test=40) != records
    excluded = [turn(record) for record in records[:50]]
    others = causal.load_causal_prompts(200, seed=0, val=30, test=40, exclude_prompts=excluded)
    assert len(others) == 200 and not {turn(record) for record in others} & set(excluded)
    summary = causal.summarize(records)
    assert set(summary["sources"]) == {FORGE} and "generated" in summary["sources"][FORGE]["licence"]


def test_a_read_that_was_cut_short_is_reported(hub, caplog):
    with caplog.at_level(logging.WARNING, logger="scar_moe.data.causal"):
        causal.load_causal_prompts(100, seed=0, val=20, test=20)
    assert "the read may have been cut short" in caplog.text and "205734" in caplog.text
    _, calls = hub
    assert calls[:3] == [(REPO, None, "train"), (REPO, None, "validation"), (REPO, None, "test")]
    assert [address for address, _, _ in calls[3:]] == [PARAPHRASED_FILE, RENAMED_FILE]  # the perturbed test sets


# --------------------------------------------------------------------------- reporting and rules


def test_summary_counts_splits_golds_forms_and_premises(records):
    summary = causal.summarize(records)
    assert summary["records"] == 400 and summary["splits"] == {"train": 260, "val": 60, "test": 80}
    assert summary["checks"] == {"label": 400} and set(summary["sources"]) == {CORR2CAUSE}
    entry = summary["sources"][CORR2CAUSE]
    assert entry["dataset"] == REPO and entry["licence"].startswith("MIT") and entry["train_share"] == 1.0
    assert entry["records"] == 400 and entry["splits"] == summary["splits"]
    for split, members in by_split(records).items():
        assert summary["golds"][split] == {"No": len(members) // 2, "Yes": len(members) // 2}
        assert summary["forms"][split] == dict(sorted(Counter(record["form"] for record in members).items()))
        assert sum(summary["variables"][split].values()) == len(members)
    lengths = sorted(len(turn(record)) for record in records)
    assert summary["characters"]["min"] == lengths[0] and summary["characters"]["max"] == lengths[-1]
    assert causal.summarize([])["records"] == 0 and causal.summarize([])["shared_premises"] == 0


def test_no_evaluation_benchmark_is_read():
    assert not _benchmarks.forbidden_dataset(causal._REPO)
    for name in ("causal-nlp/CLadder", "tasksource/cladder", "truthfulqa/truthful_qa", "HuggingFaceH4/MATH-500",
                 "livecodebench/code_generation_lite"):  # fmt: skip
        assert _benchmarks.forbidden_dataset(name)
    sources = causal.causal_sources()
    assert set(sources) == {CORR2CAUSE, FORGE} and sources[CORR2CAUSE] == {"dataset": REPO, "licence": causal._LICENCE}
    assert not hasattr(causal, "SHARES") and not hasattr(causal, "_SOURCES")  # the sources of legacy are gone
    module = causal.__doc__ or ""
    assert "CLadder" in module and "MIT" in module
