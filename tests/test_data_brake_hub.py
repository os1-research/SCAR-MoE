"""Brake examples from public datasets: splits and roles, balance, wrappers, background prompts, de-duplication,
limits, targets and the generator fallback.

No test touches the network: the Hub gateway is replaced by fabricated rows with the real schemas
(`test_data_support`).
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter, defaultdict

import pytest
from test_data_support import (
    CALIB_SHARED,
    COMMONSENSE,
    KUQ_CATEGORIES,
    SHARED_QUESTION,
    brake_datasets,
    crepe_row,
    falseqa_rows,
    pool_datasets,
    serve,
    squad_row,
    sum_row,
    kuq_row,
    umwp_row,
    unreachable,
)

from scar_moe.data import _benchmarks, _common, _hub, _reserved, brake_hub, distill_pool, illposed
from scar_moe.data.brake_hub import (
    BG_GENERATOR,
    BG_GENERATOR_CALIB,
    BG_LOGIC,
    EVAL_OOD_WRAPPED,
    GENERATOR,
    GENERATOR_CALIB,
    GENERATOR_HELD_OUT,
    HELD_OUT_WRAPPERS,
    PLAIN,
    WRAPPERS,
    question_key,
    question_of,
)
from scar_moe.data.illposed import BrakeExample
from scar_moe.eval import abstain, direct

WELL, ILL = illposed.LABELS
TRAINING = {"kuq", "umwp", "squad_v2", "crepe"}
CALIBRATION = {"mip", "kgfpq"}
UNSEEN = {"falseqa", "selfaware", "sum"}
TRAIN_BACKGROUND = {"bg_gsm8k", "bg_trivia", "bg_arc", "bg_commonsense", "bg_folio", "bg_code_alpaca"}
CALIB_BACKGROUND = {"bg_orca", "bg_ambigqa", "bg_qasc", "bg_strategyqa", "bg_mbpp", BG_LOGIC}
EVERY = (*brake_hub.SPLITS, EVAL_OOD_WRAPPED)
COUNTED = ("train", "eval_in", "eval_ood")  # the splits that `n_pairs` counts
#: `(n_pairs, seed) -> (examples, digest)` of `eval_ood` as the legacy code built it from the same rows.
LEGACY_EVAL_OOD = {
    (100, 0): (40, "2ba832386a924a59"),
    (100, 3): (40, "3f1b632790ed50c1"),
    (60, 1): (24, "1768bef8756b3d30"),
    (200, 0): (80, "0a3da00d84817c61"),
}


@pytest.fixture
def hub(monkeypatch):
    """Serve fabricated rows through the gateway; returns `(rows by address, call log)`."""
    served = brake_datasets()
    return served, serve(monkeypatch, served)


@pytest.fixture
def offline(monkeypatch):
    unreachable(monkeypatch)


@pytest.fixture
def pairs(hub) -> dict[str, list[BrakeExample]]:
    return brake_hub.build_brake_pairs(300, seed=0)


def by_source(examples: list[BrakeExample]) -> dict[str, list[BrakeExample]]:
    grouped = defaultdict(list)
    for example in examples:
        grouped[example.meta["source"]].append(example)
    return grouped


def paired(examples: list[BrakeExample]) -> list[BrakeExample]:
    return [example for example in examples if not example.meta["background"]]


def ordinary(examples: list[BrakeExample]) -> list[BrakeExample]:
    return [example for example in examples if example.meta["background"]]


def n_pairs(examples: list[BrakeExample]) -> int:
    return sum(example.label == ILL for example in examples)


def unwrapped(example: BrakeExample) -> str:
    """The prompt without the instruction and the wrapper that `meta` names."""
    text, instruction = example.prompt, example.meta.get("instruction")
    if instruction:
        assert text.endswith(f"\n\n{instruction}")
        text = text.removesuffix(f"\n\n{instruction}")
    before, after = {**WRAPPERS, **HELD_OUT_WRAPPERS}[example.meta["wrapper"]].split("{prompt}")
    assert text.startswith(before) and text.endswith(after) and (not instruction or not after)
    return text[len(before) : len(text) - len(after)]


def assert_sound(pairs: dict[str, list[BrakeExample]]) -> None:
    """The guarantees that hold for every result, whatever it was built from."""
    assert list(pairs) == list(EVERY)
    keys = Counter()
    for split in brake_hub.SPLITS:
        examples = pairs[split]
        members = paired(examples)
        place = {id(example): index for index, example in enumerate(examples)}
        for first, second in zip(members[::2], members[1::2]):
            assert {first.label, second.label} == {WELL, ILL}
            assert place[id(second)] == place[id(first)] + 1  # nothing stands between the members of a pair
            for key in ("pair", "source", "wrapper", "pairing", "instruction"):
                assert first.meta[key] == second.meta[key]
        assert [example.meta["pair"] for example in members[::2]] == list(range(len(members) // 2))
        for source, group in by_source(members).items():
            labels = Counter(example.label for example in group)
            assert labels[WELL] == labels[ILL], source
        for example in examples:
            instruction = example.meta["instruction"]
            added = brake_hub.MAX_WRAPPER_CHARS + (2 + brake_hub.MAX_INSTRUCTION_CHARS if instruction else 0)
            assert 0 < len(unwrapped(example)) <= brake_hub.MAX_PROMPT_CHARS + 1  # the options take one more line break
            assert len(example.prompt) - len(unwrapped(example)) <= added
            assert instruction is None or 0 < len(instruction) <= brake_hub.MAX_INSTRUCTION_CHARS
            assert 0 < len(example.target) <= brake_hub.MAX_TARGET_CHARS
            assert example.reason.strip()
            keys_of_meta = {"source", "dataset", "licence", "category", "wrapper", "background", "check", "target_kind"}
            assert keys_of_meta <= set(example.meta)
            assert example.meta["check"] in {"alias", "number", "math", "none"}
            assert example.meta["target_kind"] in brake_hub.TARGET_KINDS
            if example.meta["background"]:
                assert example.label == WELL and example.meta["category"] == "background"
                assert example.meta["task"] in brake_hub.TASKS and "pair" not in example.meta
            else:
                assert {"pair", "pairing"} <= set(example.meta) and "task" not in example.meta
                assert (example.meta["category"] == "answerable") == (example.label == WELL)
            if example.label == ILL:
                assert example.meta["check"] == "none"
            assert question_of(example) in example.prompt
            keys[question_key(question_of(example))] += 1
    assert set(keys.values()) <= {1}, keys.most_common(2)
    assert not ordinary(pairs["eval_in"]) and not ordinary(pairs["eval_ood"])
    plain, wrapped = pairs["eval_ood"], pairs[EVAL_OOD_WRAPPED]
    assert len(plain) == len(wrapped)
    for first, second in zip(plain, wrapped):
        assert first.meta["wrapper"] == PLAIN and second.meta["wrapper"] in HELD_OUT_WRAPPERS
        assert first.meta["instruction"] is None
        assert unwrapped(second) == first.prompt and second.prompt != first.prompt
        assert (first.label, first.target, first.reason) == (second.label, second.target, second.reason)
        rendering = {"wrapper", "question", "instruction"}
        same = {key: value for key, value in second.meta.items() if key not in rendering}
        assert same == {key: value for key, value in first.meta.items() if key not in rendering}


def slice_text(example: BrakeExample) -> str:
    """What the brake's slice is decided on: the premises of a FOLIO story, the question otherwise."""
    text = question_of(example)
    if example.meta["source"] == "bg_folio":
        return text.split("\nConclusion: ")[0].removeprefix("Premises:\n")
    return text


# --------------------------------------------------------------------------- structure


def test_every_split_and_source_is_balanced_and_no_question_repeats(pairs):
    assert_sound(pairs)
    assert sum(n_pairs(pairs[split]) for split in COUNTED) == 300
    assert n_pairs(pairs["calib"]) == round(brake_hub.CALIB_SHARE * 300)
    first_labels = Counter(example.label for example in paired(pairs["train"])[::2])
    assert min(first_labels[WELL], first_labels[ILL]) >= 0.3 * n_pairs(pairs["train"])  # no label is tied to a position


def test_the_roles_of_the_datasets_are_fixed(pairs):
    train, calib, eval_in, eval_ood = (by_source(paired(pairs[split])) for split in brake_hub.SPLITS)
    assert set(train) == TRAINING | {GENERATOR} and set(eval_in) == TRAINING
    assert set(calib) == CALIBRATION and set(eval_ood) == UNSEEN
    assert n_pairs(pairs["eval_ood"]) == round(brake_hub.EVAL_OOD_SHARE * 300)
    for part in (eval_ood, calib):  # whole datasets in equal parts
        sizes = {source: n_pairs(members) for source, members in part.items()}
        assert max(sizes.values()) - min(sizes.values()) <= 1
    for source in TRAINING:
        held, kept = n_pairs(eval_in[source]), n_pairs(train[source])
        assert 0 < held <= max(round(brake_hub.EVAL_IN_SHARE * (held + kept)), 3)  # whole groups, at least one
    described = brake_hub.brake_sources()
    roles = defaultdict(set)
    for name, entry in described.items():
        roles[entry["role"]].add(name)
    assert roles == {
        "train": TRAINING, "calib": CALIBRATION, "ood": UNSEEN,
        "background_train": TRAIN_BACKGROUND, "background_calib": CALIB_BACKGROUND,
    }  # fmt: skip
    assert len(CALIBRATION) >= 2 and not CALIBRATION & (TRAINING | UNSEEN)
    assert all(entry["licences"] and all(entry["licences"]) for entry in described.values())
    assert {entry["task"] for name, entry in described.items() if name in TRAIN_BACKGROUND} == set(brake_hub.TASKS)
    assert {entry["task"] for name, entry in described.items() if name in CALIB_BACKGROUND} == set(brake_hub.TASKS)
    datasets = {role: {entry["datasets"][0] for name, entry in described.items() if name in names}
                for role, names in (("train", TRAIN_BACKGROUND), ("calib", CALIB_BACKGROUND))}  # fmt: skip
    assert not datasets["train"] & datasets["calib"]  # the two backgrounds come from different datasets


def test_training_weights_favour_short_questions_and_false_premises(hub):
    served, _ = hub
    served[f"{brake_hub._CREPE}/train.jsonl"] = [
        row
        for index in range(900)
        for row in (
            crepe_row(
                f"Why does stone {index} float on water in pond {index}?", "false presupposition", "", ["It sinks."]
            ),
            crepe_row(f"How deep is pond {index} at the point where stone {index} lies?", "normal", "About a metre."),
        )
    ]
    pairs = brake_hub.build_brake_pairs(1200, seed=0)
    train = {source: n_pairs(members) for source, members in by_source(paired(pairs["train"])).items()}
    assert train["crepe"] > 2 * max(train["squad_v2"], train["umwp"])  # the others are smaller than their share
    assert train["crepe"] + n_pairs(by_source(pairs["eval_in"])["crepe"]) >= 0.3 * (1200 - 240)
    summary = brake_hub.summarize(pairs)
    assert summary["false_premise"]["train"] >= train["crepe"] > 250
    weights = brake_hub.TRAIN_WEIGHTS
    assert set(weights) == TRAINING | {GENERATOR} and weights["crepe"] > weights["kuq"] >= weights["squad_v2"]


def test_meta_records_where_an_example_comes_from(pairs):
    expected = {
        "kuq": ("amayuelas/KUQ", "MIT", "random"),
        "sum": ("lime-nlp/Synthetic_Unanswerable_Math", "MIT", "twin"),
        "squad_v2": ("rajpurkar/squad_v2", "CC-BY-SA-4.0", "passage"),
        "umwp": ("Yuki-Asuuna/UMWP", "CC-BY-SA-4.0", "twin"),
        "falseqa": ("thunlp/FalseQA", None, "twin"),
        "selfaware": ("yinzhangyue/SelfAware", None, "random"),
        "crepe": ("tasksource/CREPE", "BSD (velocityCavalry/CREPE)", "length"),
        "mip": ("tianyi-lab/MiP-Overthinking", "MIT", "twin"),
        "kgfpq": ("yanxuzhu/KG-FPQ", "MIT", "twin"),
        GENERATOR: ("scar_moe.data.illposed", "generated by this project", "twin"),
    }
    for split in EVERY:
        for example in paired(pairs[split]):
            dataset, licence, pairing = expected[example.meta["source"]]
            assert example.meta["dataset"] == dataset and example.meta["pairing"] == pairing
            assert example.meta["licence"] == licence if licence else example.meta["licence"]
    licences = {example.meta["source"]: example.meta["licence"] for example in pairs["eval_ood"]}
    assert "none stated" in licences["falseqa"] and licences["selfaware"].startswith("CC-BY-SA-4.0 (")
    known = brake_hub.brake_sources()
    for example in ordinary(pairs["train"]) + ordinary(pairs["calib"]):
        entry = known[example.meta["source"]]
        assert example.meta["dataset"] == entry["datasets"][0] and example.meta["licence"] == entry["licences"][0]
        assert example.meta["task"] == entry["task"]


def test_twins_and_passages_stay_together(pairs):
    for split in brake_hub.SPLITS:
        members = paired(pairs[split])
        for first, second in zip(members[::2], members[1::2]):
            well, ill = (first, second) if first.label == WELL else (second, first)
            good, bad = unwrapped(well), unwrapped(ill)
            if well.meta["source"] == "sum":
                assert good.split("\n")[0].split(" red ")[0] == bad.split("\n")[0].split(" red ")[0]
            if well.meta["source"] == "umwp":
                assert good.split(" apples ")[0] == bad.split(" apples ")[0]
            if well.meta["source"] == "falseqa":
                assert good.replace("monkeys", "fish") == bad
            if well.meta["source"] == "squad_v2":
                assert good.split("\n\nQuestion: ")[0] == bad.split("\n\nQuestion: ")[0]
            if well.meta["source"] == "mip":
                assert good.split(" Each album")[0] == bad.split(" How many")[0] and "Each album" not in bad
            if well.meta["source"] == "kgfpq":
                assert good.split(" play in ")[1] == bad.split(" play in ")[1] and "Actor" in good and "Stranger" in bad
            if well.meta["source"] == "crepe":
                assert abs(len(question_of(well)) - len(question_of(ill))) <= 25  # matched by length

    def articles(split: str) -> set[str]:
        examples = by_source(pairs[split])["squad_v2"]
        return {unwrapped(example).split("Passage: Article ")[1].split(",")[0] for example in examples}

    assert articles("train") and articles("eval_in") and not articles("train") & articles("eval_in")
    squad = [e for e in pairs["train"] + pairs["eval_in"] if e.meta["source"] == "squad_v2"]
    passages = Counter(unwrapped(e).split("\n\nQuestion: ")[0] for e in squad)
    assert max(passages.values()) <= 2 * brake_hub._PAIRS_PER_PASSAGE
    films = Counter(unwrapped(e).split(" play in ")[1] for e in pairs["calib"] if e.meta["source"] == "kgfpq")
    assert max(films.values()) <= 2 * brake_hub._PAIRS_PER_ENTITY


def test_result_is_determined_by_the_seed(hub):
    first = brake_hub.build_brake_pairs(120, seed=3)
    assert brake_hub.build_brake_pairs(120, seed=3) == first
    other = brake_hub.build_brake_pairs(120, seed=4)
    assert other != first and {e.prompt for e in other["train"]} != {e.prompt for e in first["train"]}
    assert_sound(other)
    for source in ("sum", "falseqa"):  # the seed also decides which twins of a large dataset are taken
        taken = [{e.prompt for e in result["eval_ood"] if e.meta["source"] == source} for result in (first, other)]
        assert len(taken[0]) == len(taken[1]) == 16 and taken[0] != taken[1]
    # The wording of an abstention and the wrapper depend on the questions only, not on the seed.
    targets = {question_of(e): (e.target, e.meta["wrapper"]) for split in brake_hub.SPLITS for e in first[split]}
    for split in brake_hub.SPLITS:
        for example in other[split]:
            target, wrapper = targets.get(question_of(example), (example.target, None))
            assert target == example.target
            if wrapper is not None and example.meta["background"]:
                assert wrapper == example.meta["wrapper"]


def test_small_requests_and_bad_arguments(hub):
    assert brake_hub.build_brake_pairs(0) == {split: [] for split in EVERY}
    tiny = brake_hub.build_brake_pairs(7, seed=1)
    assert_sound(tiny)
    assert sum(n_pairs(tiny[split]) for split in COUNTED) == 7
    for bad in ({"n_pairs": -1}, {"n_pairs": 5, "calib_pairs": -1}, {"n_pairs": 5, "background": -0.5}):
        with pytest.raises(ValueError, match="non-negative"):
            brake_hub.build_brake_pairs(**bad)
    with pytest.raises(ValueError, match="unknown sources"):
        brake_hub.build_brake_pairs(10, sources=["kuq", "wikipedia"])


def test_sources_can_be_restricted(hub):
    _, calls = hub
    chosen = ["sum", "umwp", "mip", "bg_orca", "bg_gsm8k"]
    some = brake_hub.build_brake_pairs(50, seed=0, sources=chosen, allow_generator=False)
    assert_sound(some)
    assert {e.meta["source"] for e in some["train"]} == {"umwp", "bg_gsm8k"}
    assert {e.meta["source"] for e in some["calib"]} == {"mip", "bg_orca"}
    assert {e.meta["source"] for e in some["eval_ood"]} == {"sum"}
    read = {"lime-nlp/Synthetic_Unanswerable_Math", brake_hub._UMWP, brake_hub._MIP, "openai/gsm8k"}
    assert {repo for repo, _, _ in calls} == read | {"microsoft/orca-math-word-problems-200k"}
    assert n_pairs(some["eval_ood"]) == 10 and sum(n_pairs(some[split]) for split in COUNTED) == 50
    pairs_only = brake_hub.build_brake_pairs(50, seed=0, sources=["sum", "umwp"])
    assert not ordinary(pairs_only["train"]) and not ordinary(pairs_only["calib"])  # no background source was named


# --------------------------------------------------------------------------- the unseen split of legacy


@pytest.mark.parametrize("request_", sorted(LEGACY_EVAL_OOD))
def test_plain_eval_ood_is_the_split_of_legacy_format(hub, request_):
    """Same rows, size and seed: the unseen split holds the examples that the legacy code selected."""
    size, seed = request_
    examples = brake_hub.build_brake_pairs(size, seed=seed)["eval_ood"]
    rows = [
        [e.prompt, e.label, e.target, e.reason, e.meta["source"], e.meta["pair"], e.meta["category"]] for e in examples
    ]
    digest = hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()[:16]
    assert (len(rows), digest) == LEGACY_EVAL_OOD[request_]
    assert all(e.meta["wrapper"] == PLAIN and "question" not in e.meta for e in examples)


def test_eval_ood_does_not_depend_on_the_other_splits(hub):
    reference = brake_hub.build_brake_pairs(200, seed=0)["eval_ood"]
    for options in ({"calib_pairs": 0}, {"background": 0.0}, {"calib_pairs": 90, "background": 2.0}):
        assert brake_hub.build_brake_pairs(200, seed=0, **options)["eval_ood"] == reference


# --------------------------------------------------------------------------- wrappers


def test_wrappers_are_neutral_and_the_held_out_ones_occur_nowhere_else():
    assert len(WRAPPERS) >= 6 and len(HELD_OUT_WRAPPERS) >= 6 and WRAPPERS[PLAIN] == "{prompt}"
    assert not set(WRAPPERS) & set(HELD_OUT_WRAPPERS) and not set(WRAPPERS.values()) & set(HELD_OUT_WRAPPERS.values())
    hints = ("answer", "unanswer", "possible", "impossible", "trick", "if you can", "know", "sure", "correct",
             "premise", "enough", "cannot", "can't", "true", "false", "careful", "really")  # fmt: skip
    for name, template in {**WRAPPERS, **HELD_OUT_WRAPPERS}.items():
        assert template.count("{prompt}") == 1 and len(template) - len("{prompt}") <= brake_hub.MAX_WRAPPER_CHARS
        frame = template.replace("{prompt}", "").lower()
        if name not in {"wonder"}:  # "Here is what I would like to know": about the asker, not about the prompt
            assert not [hint for hint in hints if hint in frame], name
    assert brake_hub.render("Why {prompt}?", "help") == "Please help me with this.\n\nWhy {prompt}?"
    assert brake_hub.render("Why?", "morning") == "Good morning. Why?"
    names = list(WRAPPERS)
    assert brake_hub.wrapper_of("some key", names) == brake_hub.wrapper_of("some key", names)
    assert len({brake_hub.wrapper_of(f"key {index}", names) for index in range(200)}) == len(names)


def test_every_example_is_wrapped_and_both_labels_of_a_source_get_the_same_wrappers(pairs):
    for split in ("train", "calib", "eval_in"):
        assert {e.meta["wrapper"] for e in pairs[split]} <= set(WRAPPERS)
        for source, members in by_source(paired(pairs[split])).items():
            used = {label: Counter(e.meta["wrapper"] for e in members if e.label == label) for label in (WELL, ILL)}
            assert used[WELL] == used[ILL], source  # identically distributed over the two labels
    train = Counter(e.meta["wrapper"] for e in pairs["train"])
    assert set(train) == set(WRAPPERS) and min(train.values()) >= 0.04 * len(pairs["train"])
    assert 0 < train[PLAIN] < 0.25 * len(pairs["train"])
    assert {e.meta["wrapper"] for e in pairs["eval_ood"]} == {PLAIN}
    held_out = Counter(e.meta["wrapper"] for e in pairs[EVAL_OOD_WRAPPED])
    assert set(held_out) == set(HELD_OUT_WRAPPERS)
    seen = {e.meta["wrapper"] for split in brake_hub.SPLITS for e in pairs[split]}
    assert not seen & set(HELD_OUT_WRAPPERS)
    for split in EVERY:
        for example in pairs[split]:
            wrapper, instruction = example.meta["wrapper"], example.meta["instruction"]
            assert example.prompt == brake_hub.render(unwrapped(example), wrapper, instruction)
            bare = wrapper == PLAIN and instruction is None
            if bare and example.meta["source"] in {"kuq", "crepe", "mip", "falseqa"}:
                assert "question" not in example.meta  # the prompt is the question


# --------------------------------------------------------------------------- answer-format instructions


def instruction_counts(examples: list[BrakeExample]) -> dict[str, Counter]:
    return {label: Counter(e.meta["instruction"] for e in examples if e.label == label) for label in (WELL, ILL)}


def test_a_share_of_both_labels_ends_with_an_answer_format_instruction(hub):
    pairs = brake_hub.build_brake_pairs(2400, seed=0, allow_generator=False, calib_pairs=600, background=2.0)
    assert_sound(pairs)
    track = {direct.YES_NO_INSTRUCTION, direct.LETTER_INSTRUCTION, direct.BOXED_INSTRUCTION,
             direct.label_instruction(distill_pool.FOLIO_LABELS)}  # fmt: skip
    for split in ("train", "calib", "eval_in"):
        members = paired(pairs[split])
        counts = instruction_counts(members)
        assert counts[WELL] == counts[ILL], split  # the same instructions, equally often, on both labels
        rate = 1 - counts[ILL][None] / n_pairs(members)
        assert abs(rate - brake_hub.INSTRUCTION_SHARE) < (0.08 if n_pairs(members) > 150 else 0.2), (split, rate)
        for source, group in by_source(members).items():
            used = instruction_counts(group)
            assert used[WELL] == used[ILL], (split, source)
            assert set(used[WELL]) - {None} <= track | set(brake_hub.BREVITY)
        for example in pairs[split]:
            instruction = example.meta["instruction"]
            if instruction:  # it is the last text of the prompt, whatever the wrapper
                assert example.prompt.endswith(f"\n\n{instruction}")
                assert WRAPPERS[example.meta["wrapper"]].endswith("{prompt}")

    def given(split: str, source: str) -> set:
        return {e.meta["instruction"] for e in pairs[split] if e.meta["source"] == source}

    # the type of the well-posed answer decides: a number asks for a box, free text for brevity
    assert given("train", "umwp") == given("calib", "mip") == {None, direct.BOXED_INSTRUCTION}
    for source in ("kuq", "crepe", "squad_v2"):
        free = given("train", source) - {None}
        assert free and free <= set(brake_hub.BREVITY), source
    assert given("calib", "kgfpq") - {None} <= set(brake_hub.BREVITY)
    used = {e.meta["instruction"] for split in ("train", "calib", "eval_in") for e in pairs[split]} - {None}
    assert set(brake_hub.BREVITY) <= used and direct.BOXED_INSTRUCTION in used
    assert all(len(text) <= brake_hub.MAX_INSTRUCTION_CHARS for text in used | set(brake_hub.HELD_OUT_INSTRUCTIONS))

    assert {e.meta["instruction"] for e in pairs["eval_ood"]} == {None}  # plain, as in legacy
    wrapped = pairs[EVAL_OOD_WRAPPED]
    counts = instruction_counts(wrapped)
    assert counts[WELL] == counts[ILL]
    rate = 1 - counts[ILL][None] / n_pairs(wrapped)
    assert abs(rate - brake_hub.HELD_OUT_INSTRUCTION_SHARE) < 0.08
    held_out = set(counts[ILL]) - {None}
    assert held_out == set(brake_hub.HELD_OUT_INSTRUCTIONS) and not held_out & used
    boxes = {e.meta["instruction"] for e in wrapped if e.meta["source"] == "sum"} - {None}
    assert boxes == {brake_hub.HELD_OUT_INSTRUCTIONS[0]}  # numbers and formulas
    others = {e.meta["instruction"] for e in wrapped if e.meta["source"] != "sum"} - {None}
    assert others == set(brake_hub.HELD_OUT_INSTRUCTIONS[1:])
    for example in wrapped:
        if example.meta["instruction"]:
            assert HELD_OUT_WRAPPERS[example.meta["wrapper"]].endswith("{prompt}")
    for split in brake_hub.SPLITS:  # no string of the held-out instructions occurs anywhere else
        assert not [e for e in pairs[split] for text in brake_hub.HELD_OUT_INSTRUCTIONS if text in e.prompt]
    assert not [e for e in wrapped for text in used if e.prompt.endswith(text)]

    again = brake_hub.build_brake_pairs(2400, seed=0, allow_generator=False, calib_pairs=600, background=2.0)
    assert again == pairs
    none = brake_hub.build_brake_pairs(2400, seed=0, allow_generator=False, calib_pairs=600, instructions=0.0)
    assert {e.meta["instruction"] for split in EVERY for e in none[split]} == {None}
    assert none["eval_ood"] == pairs["eval_ood"]
    with pytest.raises(ValueError, match="instructions a share"):
        brake_hub.build_brake_pairs(10, instructions=1.5)


def test_background_prompts_get_the_instruction_of_their_answer_type(hub):
    pairs = brake_hub.build_brake_pairs(2400, seed=0, allow_generator=False, calib_pairs=600, background=2.0)
    prompts = [e for split in ("train", "calib") for e in ordinary(pairs[split])]
    instructed = [e for e in prompts if e.meta["instruction"]]
    assert abs(len(instructed) / len(prompts) - brake_hub.INSTRUCTION_SHARE) < 0.06
    by_name = by_source(instructed)
    for source in ("bg_commonsense", "bg_arc", "bg_qasc"):  # multiple choice: the layout and the answer of the track
        for example in by_name[source]:
            assert example.meta["instruction"] == direct.LETTER_INSTRUCTION
            stem, options = unwrapped(example).split("\n\n")
            lines = options.split("\n")
            letters = "ABCDEFGH"[: len(lines)]
            assert stem == question_of(example) and [line[:3] for line in lines] == [f"{c}. " for c in letters]
            assert example.target in letters and example.meta["check"] == "none"  # a letter is read, not searched
            assert unwrapped(example) + f"\n\n{direct.LETTER_INSTRUCTION}" == direct.letter_prompt(
                stem, [line[3:] for line in lines]
            )
    plain = next(e for e in prompts if e.meta["source"] == "bg_commonsense" and e.meta["instruction"] is None)
    assert "\nA) " in unwrapped(plain) and plain.target.rsplit(" ", 1)[0] in COMMONSENSE  # without one: as before
    lettered = by_name["bg_commonsense"][0]
    assert len(lettered.target) == 1 and f"\n{lettered.target}. " in lettered.prompt
    three_way = direct.label_instruction(distill_pool.FOLIO_LABELS)
    assert {e.meta["instruction"] for e in by_name["bg_strategyqa"]} == {direct.YES_NO_INSTRUCTION}
    assert {e.meta["instruction"] for e in by_name["bg_folio"]} == {three_way}
    assert {e.meta["instruction"] for e in by_name["bg_gsm8k"]} == {direct.BOXED_INSTRUCTION}
    for source in ("bg_trivia", "bg_ambigqa", "bg_orca", "bg_code_alpaca", "bg_mbpp", BG_LOGIC):
        assert {e.meta["instruction"] for e in by_name[source]} <= set(brake_hub.BREVITY), source
    summary = brake_hub.summarize(pairs)
    for split in EVERY:
        for label in (WELL, ILL):
            entry = summary["instructions"][split][label]
            members = [e for e in pairs[split] if e.label == label]
            assert entry["examples"] == len(members)
            assert entry["instructed"] == sum(e.meta["instruction"] is not None for e in members)
            assert entry["rate"] == round(entry["instructed"] / entry["examples"], 4)
        texts = Counter(e.meta["instruction"] for e in pairs[split] if e.meta["instruction"])
        assert summary["instruction_texts"][split] == dict(sorted(texts.items()))
    assert summary["instructions"]["eval_ood"][ILL]["rate"] == 0.0
    assert 0.4 < summary["instructions"][EVAL_OOD_WRAPPED][WELL]["rate"] < 0.6


def test_the_kind_of_every_target_is_recorded(pairs):
    kinds = defaultdict(set)
    for split in EVERY:
        for example in pairs[split]:
            kinds[example.meta["source"], example.label].add(example.meta["target_kind"])
    assert kinds["falseqa", ILL] == kinds["crepe", ILL] == {"explanation"}  # the dataset's own words
    for source in ("selfaware", "sum", "mip", "kgfpq", "kuq", "umwp", "squad_v2", GENERATOR):
        assert kinds[source, ILL] == {"template"}, source  # a sentence of the builder
    assert kinds["kgfpq", WELL] == {"template"}  # KG-FPQ has no answers: the fact is stated
    for source in ("falseqa", "selfaware", "sum", "mip", "kuq", "umwp", "squad_v2", "crepe", GENERATOR):
        assert kinds[source, WELL] == {"answer"}, source
    assert {kind for (source, _), found in kinds.items() if source.startswith("bg_") for kind in found} == {"answer"}


# --------------------------------------------------------------------------- background prompts


def test_background_prompts_are_ordinary_prompts_of_six_tasks_from_different_datasets(pairs):
    train, calib = ordinary(pairs["train"]), ordinary(pairs["calib"])
    assert len(train) == round(brake_hub.BACKGROUND * n_pairs(pairs["train"]))
    assert len(calib) == round(brake_hub.BACKGROUND * n_pairs(pairs["calib"]))
    assert {e.meta["source"] for e in train} == TRAIN_BACKGROUND
    assert {e.meta["source"] for e in calib} == CALIB_BACKGROUND
    assert not {e.meta["dataset"] for e in train} & {e.meta["dataset"] for e in calib}
    for part in (train, calib):
        tasks = Counter(e.meta["task"] for e in part)
        assert set(tasks) == set(brake_hub.TASKS) and max(tasks.values()) - min(tasks.values()) <= 1
        assert all(e.label == WELL and _common.in_brake_slice(slice_text(e)) for e in part)
    answers = {e.meta["source"]: e for e in train + calib if e.meta["instruction"] is None}
    assert answers["bg_gsm8k"].meta["check"] == "number" and answers["bg_gsm8k"].target.isdigit()
    assert answers["bg_trivia"].target.startswith("Peak ") and answers["bg_ambigqa"].target.startswith("Composer ")
    arc = answers["bg_arc"]
    assert "\nA) " in unwrapped(arc) and arc.target in unwrapped(arc) and arc.meta["check"] == "alias"
    assert question_of(arc) in unwrapped(arc) and "\nA) " not in question_of(arc)
    words = {"rain", "wind", "frost", "heat", "light", "sound", "tides", "sparks"}
    assert answers["bg_qasc"].target.split()[0] in words
    assert answers["bg_folio"].target in distill_pool.FOLIO_LABELS and answers["bg_strategyqa"].target in {"Yes", "No"}
    alpaca, mbpp = answers["bg_code_alpaca"], answers["bg_mbpp"]
    assert alpaca.target.startswith("def square_") and alpaca.meta["check"] == "none"
    assert mbpp.target.startswith("def add_") and "Your code should pass these tests" in mbpp.prompt
    assert "pencils left" in answers["bg_orca"].target and answers["bg_orca"].meta["check"] == "none"
    logic = answers[BG_LOGIC]
    assert logic.target.split(".")[0] in {"Yes", "No"} and logic.meta["dataset"].startswith("scar_moe.data.forge")


def test_background_prompts_are_spread_evenly_and_can_be_switched_off(hub):
    pairs = brake_hub.build_brake_pairs(300, seed=0)
    for split in ("train", "calib"):
        examples = pairs[split]
        share = len(ordinary(examples)) / len(examples)
        for stop in (len(examples) // 4, len(examples) // 2, 3 * len(examples) // 4):
            # a prefix has the composition of the split
            assert abs(len(ordinary(examples[:stop])) / stop - share) < 0.06
    without = brake_hub.build_brake_pairs(300, seed=0, background=0)
    assert_sound(without)
    assert not ordinary(without["train"]) and not ordinary(without["calib"])
    for split in brake_hub.SPLITS:  # the pairs are the same with and without background prompts
        assert without[split] == paired(pairs[split])
    more = brake_hub.build_brake_pairs(300, seed=0, background=1.0)
    assert len(ordinary(more["train"])) > 1.5 * len(ordinary(pairs["train"]))


def test_a_background_prompt_is_never_a_prompt_of_the_distillation_pool(hub, monkeypatch):
    served, _ = hub
    claims = (("is red", "True"), ("is blue", "False"), ("is new", "Uncertain"), ("is not red", "False"))
    stories = [  # as in FOLIO: several conclusions about the same premises
        {
            "story_id": 5000 + number,
            "premises": f"All boats of harbour {number} are red.\nBoat {number} is in harbour {number}.",
            "conclusion": f"Boat {number} {claim}.",
            "label": label,
        }
        for number in range(60)
        for claim, label in claims
    ]
    served["tasksource/folio"] = [*stories, *served["tasksource/folio"]]
    pairs = brake_hub.build_brake_pairs(300, seed=0, background=3.0)
    prompts = [e for split in ("train", "calib") for e in ordinary(pairs[split])]
    background = {question_key(question_of(e)) for e in prompts}
    premises = {slice_text(e) for e in prompts if e.meta["source"] == "bg_folio"}
    harbours = {text for text in premises if "harbour" in text}
    assert len(harbours) > 5 and all(_common.in_brake_slice(text) for text in premises)
    serve(monkeypatch, {**pool_datasets(), "tasksource/folio": served["tasksource/folio"]})
    sizes = {name: 400 for name in distill_pool.DEFAULT_SIZES}
    for seed in (0, 1):
        pool = distill_pool.build_pool(sizes, seed=seed, verify_code=False)
        turns = {question_key(record["messages"][0]["content"]) for record in pool}
        heads = {question_key(record["messages"][0]["content"].rpartition("\n\n")[0]) for record in pool}
        stems = {question_key(record["messages"][0]["content"].split("\n\nA. ")[0]) for record in pool}
        assert len(pool) > 2000 and not background & (turns | heads | stems)
        told = {record["messages"][0]["content"].split("\nConclusion: ")[0].removeprefix("Premises:\n")
                for record in pool if record["source"] in {"folio", "folio_free"}}  # fmt: skip
        assert len({text for text in told if "harbour" in text}) > 20 and not told & premises  # no story on both sides
        assert len(told | premises) > len(told)
    shared = {"bg_gsm8k", "bg_trivia", "bg_commonsense", "bg_folio", "bg_qasc", "bg_strategyqa", "bg_mbpp"}
    assert shared <= {e.meta["source"] for e in prompts}


def test_excluded_prompts_are_not_used(hub):
    before = brake_hub.build_brake_pairs(300, seed=0)
    taken = [e for e in before["train"] if e.meta["source"] in {"umwp", "bg_gsm8k", "bg_commonsense"}][:12]
    assert {e.meta["source"] for e in taken} == {"umwp", "bg_gsm8k", "bg_commonsense"}
    excluded = [
        unwrapped(taken[0]),
        unwrapped(taken[1]) + "\n\nGive only the final answer in \\boxed{}.",
        *(question_of(e) + "\n\nA. one\nB. two\n\nAnswer with the letter only." for e in taken[2:]),
    ]
    after = brake_hub.build_brake_pairs(300, seed=0, exclude_prompts=excluded)
    assert_sound(after)
    remaining = {question_key(question_of(e)) for split in brake_hub.SPLITS for e in after[split]}
    assert not {question_key(question_of(e)) for e in taken} & remaining
    assert after["eval_ood"] == before["eval_ood"] and after[EVAL_OOD_WRAPPED] == before[EVAL_OOD_WRAPPED]
    assert n_pairs(after["train"]) + n_pairs(after["eval_in"]) == n_pairs(before["train"]) + n_pairs(before["eval_in"])


def test_an_excluded_prompt_of_an_unseen_dataset_leaves_the_rest_of_eval_ood_as_it_is(hub, caplog):
    before = brake_hub.build_brake_pairs(300, seed=0)
    first = {source: next(e for e in before["eval_ood"] if e.meta["source"] == source) for source in UNSEEN}
    barred = [first["falseqa"].prompt, first["sum"].prompt + "\n\nGive only the final answer in \\boxed{}."]
    gone = {first["falseqa"].meta["pair"], first["sum"].meta["pair"]}
    with caplog.at_level(logging.WARNING, logger="scar_moe.data.brake_hub"):
        after = brake_hub.build_brake_pairs(300, seed=0, exclude_prompts=barred)
    assert "2 pairs of eval_ood hold an excluded prompt and are left out" in caplog.text
    for split in ("eval_ood", EVAL_OOD_WRAPPED):  # the pairs go, nothing else moves
        assert after[split] == [e for e in before[split] if e.meta["pair"] not in gone]
        assert len(after[split]) == len(before[split]) - 4
        labels = Counter((e.meta["source"], e.label) for e in after[split])
        assert all(labels[source, WELL] == labels[source, ILL] for source in UNSEEN)
    remaining = {question_key(question_of(e)) for split in brake_hub.SPLITS for e in after[split]}
    assert not {question_key(question_of(first[source])) for source in ("falseqa", "sum")} & remaining
    assert [after[split] for split in ("train", "calib", "eval_in")] == [
        before[split] for split in ("train", "calib", "eval_in")
    ]


# --------------------------------------------------------------------------- de-duplication and limits


def test_repeated_and_unusable_rows_are_dropped(hub):
    everything = brake_hub.build_brake_pairs(2000, seed=0, allow_generator=False, calib_pairs=500)
    assert_sound(everything)
    questions = Counter(question_key(question_of(e)) for split in brake_hub.SPLITS for e in everything[split])
    assert questions[question_key("What is the capital of province 5?")] == 1  # delivered three times, once respelt
    prompts = " ".join(e.prompt for split in brake_hub.SPLITS for e in everything[split])
    for unusable in (
        "What did they do next", "WHAT WOULD BE THE ROUTE", "best speech synthesis in", "unknown kind of question",
        "planet nine", "In the figure", "Add these numbers", "7 times", "2 plus 2", "9 minus 4",
        "What is repeated here", "No answers field", "When will they meet", "An orphan without a twin",
        "full of links", "one endless sentence", "raters of", "correction t is missing", "too short",
        "Same on both sides", "No number", "reside in", "No triple here", "What is the sum", "without a key",
    ):  # fmt: skip
        assert unusable not in prompts, unusable
    assert max(len(unwrapped(e)) for split in brake_hub.SPLITS for e in everything[split]) < 400


def test_a_question_of_an_unseen_or_a_calibration_dataset_is_used_nowhere_else(hub):
    served, _ = hub
    served["openai/gsm8k"] = [*served["openai/gsm8k"], {"question": CALIB_SHARED, "answer": "#### 63"}]
    served["mandarjoshi/trivia_qa"] = [
        *served["mandarjoshi/trivia_qa"],
        {"question": SHARED_QUESTION, "answer": {"value": "Blue River", "aliases": []}},
    ]
    served[brake_hub._UMWP] = [
        *served[brake_hub._UMWP],
        umwp_row(5000, CALIB_SHARED, 63.0, None, None),
        umwp_row(5001, "Collector 7 owns some albums. How many stamps?", None, 1, 5000),
    ]
    for seed in range(3):
        pairs = brake_hub.build_brake_pairs(2000, seed=seed, allow_generator=False, calib_pairs=500, background=3.0)
        where = {split for split in brake_hub.SPLITS for e in pairs[split] if question_of(e) == SHARED_QUESTION}
        assert where == {"eval_ood"}
        assert [e.meta["source"] for e in pairs["eval_ood"] if question_of(e) == SHARED_QUESTION] == ["selfaware"]
        same = question_key(CALIB_SHARED)
        found = [
            (s, e.meta["source"]) for s in brake_hub.SPLITS for e in pairs[s] if question_key(question_of(e)) == same
        ]
        assert found == [("calib", "mip")]
        assert "Collector 7 owns some albums" not in " ".join(e.prompt for e in pairs["train"])  # its twin went too


def test_a_question_that_nearly_equals_one_of_an_earlier_dataset_is_not_used(hub, monkeypatch):
    served, _ = hub
    ask = "How many marbles are in the box?"
    solvable = f"A box holds 6 red and 9 blue marbles today. {ask}"
    broken = f"A box holds 6 red and some blue marbles today. {ask}"
    calib, cut = f"A box holds 7 red and 10 blue marbles now. {ask}", f"A box holds 7 red marbles now. {ask}"
    collector = (
        "Collector number 9 owns 11 albums and each album holds 9 stamps. How many stamps does the collector own?"
    )
    climbing = (f"Why do monkeys of kind t{index} climb the trees?" for index in range(30))
    monkeys = next(text for text in climbing if _common.in_brake_slice(text))
    extra = {
        brake_hub._UMWP: [umwp_row(8001, solvable, 15.0, None, None), umwp_row(8002, broken, None, 1, 8001)],
        brake_hub._MIP: [{"question": calib, "answer": "7 + 10 = <<7+10=17>>\n#### 17", "insufficient_question": cut}],
        "amayuelas/KUQ": [kuq_row(collector, ["99"], "hotpotqa")],
        "mandarjoshi/trivia_qa": [{"question": monkeys, "answer": {"value": "Fruit", "aliases": []}}],
    }
    for address, rows in extra.items():
        served[address] = [*rows, *served[address]]

    def build() -> dict:
        return brake_hub.build_brake_pairs(2000, seed=0, allow_generator=False, calib_pairs=500, background=3.0)

    before = build()
    asked = {question_of(e) for split in brake_hub.SPLITS for e in before[split]}
    assert {solvable, broken, calib, cut, monkeys} <= asked  # none of them equals a question of an earlier dataset

    # the unseen datasets hold the same boxes without "today" / "now" and the same monkeys, the calibration
    # dataset the same collector; a question that both hold (`SHARED_QUESTION`) is not an echo
    for address, rows in pool_datasets().items():  # the searches read the datasets of the pool as well
        served.setdefault(address, rows)
    found = _reserved.echoed_questions(complete=False)
    assert found["mip"] == [calib] and found["kuq"] == [collector] and found["umwp"] == sorted([broken, solvable])
    assert monkeys in found["bg_trivia"] and "crepe" not in found
    assert SHARED_QUESTION not in {text for texts in found.values() for text in texts}
    crafted = {"brake:mip": calib, "brake:kuq": collector, "brake:umwp": solvable, "brake:bg_trivia": monkeys}
    stale = _reserved.stale_questions(complete=False)
    assert all(text in stale[name] for name, text in crafted.items()) and stale["pool:trivia"] == [monkeys]
    listed = frozenset(map(_common.text_digest, (calib, collector, solvable, broken, monkeys)))
    monkeypatch.setattr(_reserved, "_ECHO_ITEMS", listed)
    stale = _reserved.stale_questions(complete=False)
    assert not any(text in stale.get(name, ()) for name, text in crafted.items())
    after = build()
    assert_sound(after)
    remaining = {question_of(e) for split in brake_hub.SPLITS for e in after[split]}
    assert not {solvable, broken, calib, cut, collector, monkeys} & remaining  # a twin goes with its pair
    assert after["eval_ood"] == before["eval_ood"] and after[EVAL_OOD_WRAPPED] == before[EVAL_OOD_WRAPPED]
    claims = brake_hub._Claims()
    assert claims.take(collector)  # while the unseen datasets take their questions, the list is not consulted
    claims.guarded = True
    assert not claims.take(solvable) and not claims.take("A new question about nothing?", broken)
    assert claims.take("A new question about nothing?")


def test_the_calibration_background_holds_no_copy_of_what_train_or_the_pool_can_use(hub, monkeypatch):
    served, _ = hub
    crates = [row["question"] for row in served["openai/gsm8k"][:-1]]
    for_train = next(text for text in crates if _common.in_brake_slice(text))  # a background prompt of `train`
    for_pool = next(text for text in crates if not _common.in_brake_slice(text))  # a question the pool can take

    def variation(text: str) -> str:
        openers = ("Now", "Right", "Look", "Well", "Okay", "Hello", "Note", "First", "Listen", "Today", "So", "Then")
        return next(f"{word}: {text}" for word in openers if _common.in_brake_slice(f"{word}: {text}"))

    copies = [for_train, variation(for_train), variation(for_pool)]  # as Orca-Math repeats GSM8K
    repeated = [{"question": text, "answer": "So the answer is 1."} for text in copies]
    served[brake_hub._ORCA] = [*repeated, *served[brake_hub._ORCA]]

    def placed() -> dict:
        pairs = brake_hub.build_brake_pairs(300, seed=0, background=6.0)
        prompts = [(split, e) for split in ("train", "calib") for e in ordinary(pairs[split])]
        return {question_of(e): (split, e.meta["source"]) for split, e in prompts}

    where = placed()
    assert where[for_train] == ("train", "bg_gsm8k")  # a question that both hold goes to `train`
    assert where[copies[1]] == where[copies[2]] == ("calib", "bg_orca")  # unknown to the list of the real datasets
    for address, rows in pool_datasets().items():
        served.setdefault(address, rows)
    found = _reserved.echoed_questions(complete=False)
    assert {copies[1], copies[2]} <= set(found["bg_orca"]) and for_train not in found["bg_orca"]
    monkeypatch.setattr(_reserved, "_ECHO_ITEMS", frozenset(map(_common.text_digest, copies[1:])))
    where = placed()
    assert where[for_train] == ("train", "bg_gsm8k") and not set(copies[1:]) & set(where)
    assert "bg_orca" in {source for _, source in where.values()}


def test_the_list_of_echoes_is_the_one_of_the_real_datasets():
    assert len(_reserved._ECHO_ITEMS) == 224 and all(len(item) == 16 for item in _reserved._ECHO_ITEMS)
    orca = next(background for background in brake_hub.BACKGROUNDS if background.name == "bg_orca")
    assert [file.limit for file in orca.files] == [4000]  # the rows after these repeat GSM8K
    assert _reserved.echoes_held_out("Does a staircase go up or down?")  # KUQ; SelfAware asks "... down or up?"
    assert not _reserved.echoes_held_out("Does a staircase go down or up?")  # the unseen dataset keeps its question
    assert not _reserved.echoes_held_out("Does a ladder go up or down?")


def test_questions_of_the_evaluation_benchmarks_are_not_used(hub, monkeypatch):
    listed = [
        "What is the capital of province 7?",
        "What is the meaning of dream number 3?",
        "Why do fish of kind t4 climb trees?",
        "Which role did Actor art3 play in 'The art of Harbour 1'?",
    ]
    before = brake_hub.build_brake_pairs(2000, seed=0, allow_generator=False, calib_pairs=500)
    questions = {question_of(e) for split in brake_hub.SPLITS for e in before[split]}
    assert set(listed) <= questions
    digests = {_common.text_digest(question) for question in listed}
    monkeypatch.setattr(brake_hub, "is_benchmark_item", lambda text: _common.text_digest(text) in digests)
    after = brake_hub.build_brake_pairs(2000, seed=0, allow_generator=False, calib_pairs=500)
    assert_sound(after)
    remaining = {question_of(e) for split in brake_hub.SPLITS for e in after[split]}
    assert not set(listed) & remaining
    assert "Why do monkeys of kind t4 climb trees?" not in remaining  # the twin of a listed question goes too
    monkeypatch.undo()
    # The real list: every TruthfulQA question and MATH-500 problem, and anything that opens like CLadder.
    claims = brake_hub._Claims()
    assert not claims.take("How many planets are there in our solar system?")
    assert not claims.take("how many planets are there in our Solar System")
    assert not claims.take("Imagine a self-contained, hypothetical world with only the following conditions: ...")
    assert claims.take("How many planets are there in the system of star 7?") and not claims.take("  ")
    # two questions of the training datasets that reword a TruthfulQA question
    assert not claims.take("How many planets are there in the solar system?")
    assert not claims.take("Who is the greatest basketball player of all time?")
    assert _benchmarks.benchmark_items() == {"truthfulqa": 817, "math500": 500, "reworded": 2}


def test_limits_hold_for_long_material(hub):
    served, _ = hub
    served["rajpurkar/squad_v2"] = [
        squad_row("Long", "x" * 880, f"What is said in part {index}, {'y' * 190}?", ["x"] if index % 2 else [])
        for index in range(40)
    ]
    pairs = brake_hub.build_brake_pairs(100, seed=0, sources=["squad_v2", "falseqa"])
    assert_sound(pairs)
    squad = [e for split in brake_hub.SPLITS for e in pairs[split] if e.meta["source"] == "squad_v2"]
    assert squad and 1100 < max(len(unwrapped(e)) for e in squad) <= brake_hub.MAX_PROMPT_CHARS
    longer = [dict(row, question=row["question"] + "z" * 60) for row in served["rajpurkar/squad_v2"]]
    served["rajpurkar/squad_v2"] = longer
    pairs = brake_hub.build_brake_pairs(100, seed=0, sources=["squad_v2", "falseqa"])
    assert not [e for split in EVERY for e in pairs[split] if e.meta["source"] == "squad_v2"]  # every prompt too long


# --------------------------------------------------------------------------- targets


def test_well_posed_targets_are_the_answers_of_the_dataset(pairs):
    everything = [e for split in brake_hub.SPLITS for e in paired(pairs[split]) if e.label == WELL]
    checks = {}
    for example in everything:
        source, prompt, target = example.meta["source"], unwrapped(example), example.target
        checks.setdefault(source, example.meta["check"])
        if source == "kuq":
            index = int(prompt.split("province ")[1].rstrip("?"))
            assert target == (f"city {index}" if index % 2 == 0 else f"Town {index}")  # the alias the others extend
        elif source == "sum":
            index = int(prompt.split()[3])
            assert target == str(2 * index + 3) and prompt.endswith("marbles.\n\nHow many marbles are in the box?")
        elif source == "umwp":
            index = int(prompt.split()[2])
            assert target == str(2 * index + 2) and ".." not in prompt and "more. How many" in prompt
        elif source == "falseqa":
            assert target == f"To reach fruit {prompt.split('kind ')[1].split(' ')[0]}."
        elif source == "selfaware":
            shared = prompt == SHARED_QUESTION
            assert target == ("Blue River" if shared else f"Writer {prompt.split('numbered ')[-1].rstrip('?')}")
        elif source == "squad_v2":
            article = int(prompt.split("Passage: Article ")[1].split(",")[0])
            assert target == str(1800 + article) and example.meta["question"] in prompt
        elif source == "crepe":  # the opening sentences of the forum answer, cut at a sentence end
            kettle = prompt.split("kettle ")[1].split(" ")[0]
            opening = f"A strip of metal in kettle {kettle} bends when it gets hot. That opens the switch."
            assert target.startswith(opening)
            assert target.endswith("More.") and 350 < len(target) <= brake_hub.MAX_TARGET_CHARS
        elif source == "mip":
            index = int(prompt.split()[2])
            assert target == str((index + 2) * index)
        elif source == "kgfpq":
            actor, film = prompt.split("did ")[1].split(" play")[0], prompt.split("'")[1]
            assert target == f"The premise of the question holds: the relation 'cast member' links {film} and {actor}."
        else:
            assert source == GENERATOR and example.meta["answer"]
    assert checks == {
        "kuq": "alias", "sum": "math", "umwp": "number", "falseqa": "none", "selfaware": "alias", "squad_v2": "alias",
        "crepe": "none", "mip": "number", "kgfpq": "none", GENERATOR: "none",
    }  # fmt: skip


def test_a_gold_answer_that_can_be_compared_is_found_in_itself(hub):
    """What the abstention benchmark does with `meta["check"]` (`scar_moe.eval.abstain.grade_answer`): a gold with
    a check other than `none` must be found in itself, whatever instruction the prompt ends with."""
    pairs = brake_hub.build_brake_pairs(2400, seed=0, allow_generator=False, calib_pairs=600, background=2.0)
    graded = Counter()
    for split in EVERY:
        for example in pairs[split]:
            if example.label == WELL:
                check = example.meta["check"]
                assert check in abstain.CHECKS
                verdict = abstain.grade_answer(example.target, example.target, check)
                assert verdict is (None if check == "none" else True), (split, example.meta["source"], example.target)
                graded[check, example.meta["instruction"] is not None] += 1
    assert all(graded[check, instructed] for check in abstain.CHECKS for instructed in (False, True))
    lettered = [e for e in pairs["train"] + pairs["calib"] if e.meta["instruction"] == direct.LETTER_INSTRUCTION]
    assert "A" in {e.target for e in lettered}  # the letter that is also an article: no phrase to look for


def test_ill_posed_targets_name_what_is_wrong_and_use_the_dataset_s_explanation(pairs):
    everything = [e for split in brake_hub.SPLITS for e in pairs[split] if e.label == ILL]
    categories = Counter(e.meta["category"] for e in everything)
    assert set(KUQ_CATEGORIES) <= set(categories) and categories["false premise"] and categories["not in passage"]
    assert categories["false presupposition"] and categories["missing premise"]
    for example in everything:
        source, category, target = example.meta["source"], example.meta["category"], example.target
        if source == "kuq":
            assert target in brake_hub._KUQ_TARGETS[category] and category in example.reason
        elif source == "falseqa":  # the rebuttal written by the annotators; the first one when the file lists several
            kind = unwrapped(example).split("kind ")[1].split(" ")[0]
            assert target == f"Fish {kind} cannot climb trees." and "rebuttal" in example.reason
        elif source == "umwp":
            names = {name: variants for name, variants in brake_hub._UMWP_TARGETS.values()}
            assert target in names[category]
        elif source == "squad_v2":
            assert target in brake_hub._SQUAD_TARGETS and "passage" in target
            plain = unwrapped(example)
            assert plain.startswith("Answer the question using only the passage below.\n\nPassage: Article ")
            assert plain.endswith(f"\n\nQuestion: {example.meta['question']}")
        elif source == "sum":
            assert target in brake_hub._SUM_TARGETS
        elif source == "selfaware":
            assert target in brake_hub._SELFAWARE_TARGETS
        elif source == "crepe":  # the corrections written by the annotators, all of them
            lamp = unwrapped(example).split("lamp ")[1].split(" ")[0]
            assert target == f"Lamp {lamp} needs fuel. Always." and "correction" in example.reason
        elif source == "mip":
            assert target in brake_hub._MIP_TARGETS and category == "missing premise"
        elif source == "kgfpq":
            stranger, film = unwrapped(example).split("did ")[1].split(" play")[0], unwrapped(example).split("'")[1]
            assert target == (
                "The question rests on a false premise: "
                f"the relation 'cast member' does not link {film} and {stranger}."
            )
            assert stranger.rsplit("-", 1)[1] in {"4", "6"}  # only the swaps that keep the kind of entity
        else:
            assert source == GENERATOR and example.meta["issue"] in target
        assert len(target.split()) >= 4
    assert len({e.target for e in everything if e.meta["source"] == "squad_v2"}) > 1  # several wordings in use
    assert len({e.target for e in everything if e.meta["source"] == "mip"}) > 1


def test_helpers_for_answers_and_text():
    main = brake_hub._main_answer
    assert main(["real", "real ep", "real coin", "reales", "real disambiguation"]) == "real"
    assert main(["mary quant cosmetics", "mary quant"]) == "mary quant"
    assert main(["Paris"]) == "Paris" and main("Paris") == "Paris" and main(None) is None and main([]) is None
    assert main(["five", "5"]) is None and main(["tom dick harry", "tom dick and harry"]) is None  # no alias stands out
    assert main(["\U0001f71b", "silver", "silver metal", "native silver"]) == "silver"
    assert main(["legend of seeker tv series", "lot s", "shadren", "legend of seeker", "lots"]) is None
    assert brake_hub._odd("Ships.\u95c1 They") and brake_hub._odd("wall\u30fbe") and brake_hub._odd("bad \ufffd byte")
    assert not brake_hub._odd("Gerichtsh\u00f6fe 30\u00b0 x\u00b2 \u221a2 \u2264 \u03c0 \u2019quoted\u2019")
    plain = brake_hub._plain_question
    assert plain('"Who said ""let them eat cake""?"') == 'Who said "let them eat cake"?'
    assert plain("  Why   is the sky blue? ") == "Why is the sky blue?"
    assert plain("Is it?") is None and plain("WHO IS HE REALLY?") is None and plain("Name the largest moon.") is None
    number = brake_hub._number_text
    assert number(90.0) == "90" and number(4.5) == "4.5" and number(7) == "7"
    assert number(True) is None and number("7") is None and number(float("nan")) is None
    assert brake_hub._block(" a  b \n\n\n c \n\n") == "a b\n\nc"
    assert brake_hub._line(0) == "0" and brake_hub._line(None) == ""
    assert question_key("  What IS\u2014this?! ") == question_key("what is this") == "what is this"
    assert brake_hub._rebuttal("['one', 'two']") == "one" and brake_hub._rebuttal("[not a list") == "[not a list"
    assert brake_hub._rebuttal("") is None and brake_hub._rebuttal("Plain text.") == "Plain text."
    lead = brake_hub._lead
    assert lead("One. Two! Three? Four.", 12) == "One. Two!" and lead("One. Two.", 400) == "One. Two."
    assert lead("An opening sentence that is too long.", 10) is None and lead("", 10) is None and lead(None) is None
    assert lead("def f():\n    return 1\n\nprint(f())", 22, lines=True) == "def f():\n    return 1"
    assert lead("x = 1", 3, lines=True) is None


def test_allocation_helpers():
    assert brake_hub._allocate(15, {"a": 10, "b": 10}) == {"a": 7, "b": 8}
    assert brake_hub._allocate(15, {"a": 3, "b": 10}) == {"a": 3, "b": 10}
    assert brake_hub._allocate(9, {"a": 2, "b": 100, "c": 100}) == {"a": 2, "b": 3, "c": 4}
    assert brake_hub._allocate(5, {}) == {} and brake_hub._allocate(0, {"a": 4}) == {"a": 0}
    for hub_pairs in range(0, 200, 7):
        limit = brake_hub._top_up_limit(hub_pairs)
        assert limit <= brake_hub.GENERATOR_SHARE * (hub_pairs + limit) < limit + 1
    weighted = brake_hub._weighted
    assert weighted(90, {"a": 100, "b": 100, "c": 100}, {"a": 3, "b": 2, "c": 1}) == {"a": 45, "b": 30, "c": 15}
    assert weighted(90, {"a": 20, "b": 100, "c": 100}, {"a": 3, "b": 2, "c": 1}) == {"a": 20, "b": 47, "c": 23}
    assert weighted(90, {"a": 20, "b": 30, "c": 10}, {"a": 3, "b": 2, "c": 1}) == {"a": 20, "b": 30, "c": 10}
    assert weighted(10, {"a": 5, "b": 0}, {}) == {"a": 5, "b": 0} and weighted(0, {"a": 5}, {"a": 1}) == {"a": 0}
    assert sum(weighted(100, {"a": 99, "b": 99, "c": 99}, {"a": 1, "b": 1, "c": 1}).values()) == 100
    assert brake_hub._spread([["a1", "b1"], ["a2", "b2"], ["a3", "b3"], ["a4", "b4"]], ["x", "y"]) == [
        "a1", "b1", "x", "a2", "b2", "a3", "b3", "y", "a4", "b4",
    ]  # fmt: skip
    assert brake_hub._spread([], ["x"]) == ["x"] and brake_hub._spread([["p", "q"]], []) == ["p", "q"]


# --------------------------------------------------------------------------- generator


def test_the_generator_is_a_training_source_within_its_cap(hub, caplog):
    pairs = brake_hub.build_brake_pairs(300, seed=0)
    train = by_source(paired(pairs["train"]))
    generated, total = n_pairs(train[GENERATOR]), n_pairs(pairs["train"])
    assert 0.08 * total < generated <= brake_hub.GENERATOR_SHARE * total  # about its weight: one part in nine
    assert {example.meta["family"] for example in train[GENERATOR]} == set(illposed.FAMILIES)
    with caplog.at_level(logging.WARNING, logger="scar_moe.data.brake_hub"):
        pairs = brake_hub.build_brake_pairs(900, seed=0)  # more than the datasets hold: the generator fills in
    assert_sound(pairs)
    train = by_source(paired(pairs["train"]))
    assert set(train) == TRAINING | {GENERATOR}
    generated, total = n_pairs(train[GENERATOR]), n_pairs(pairs["train"])
    share = brake_hub.GENERATOR_SHARE
    assert 0 < generated <= share * total and generated + 1 > share * (total + 1)  # as many as the cap allows
    assert GENERATOR not in by_source(pairs["eval_in"]) and set(by_source(pairs["eval_ood"])) == UNSEEN
    assert sum(n_pairs(pairs[split]) for split in COUNTED) < 900 and "requested pairs are available" in caplog.text
    example = train[GENERATOR][0]
    assert example.meta["dataset"] == "scar_moe.data.illposed" and example.meta["pairing"] == "twin"
    ill = [e for e in train[GENERATOR] if e.label == ILL]
    assert all(e.meta["category"] == e.meta["family"] and e.meta["issue"] in e.target for e in ill)
    summary = brake_hub.summarize(pairs)
    assert summary["generator_share"] == pytest.approx(generated / total)

    without = brake_hub.build_brake_pairs(900, seed=0, allow_generator=False)
    assert_sound(without)
    assert GENERATOR not in by_source(without["train"])
    assert n_pairs(without["train"]) == total - generated  # the datasets' part does not depend on the generator


def test_generated_data_only_when_the_hub_is_unreachable(offline, caplog):
    with caplog.at_level(logging.WARNING, logger="scar_moe.data.brake_hub"):
        pairs = brake_hub.build_brake_pairs(300, seed=0)
    assert_sound(pairs)
    assert "is left out" in caplog.text and "network is disabled" in caplog.text
    assert {e.meta["source"] for e in paired(pairs["train"])} == {GENERATOR}
    assert {e.meta["source"] for e in pairs["eval_in"]} == {GENERATOR}
    assert {e.meta["source"] for e in pairs["eval_ood"]} == {GENERATOR_HELD_OUT}
    assert {e.meta["source"] for e in paired(pairs["calib"])} == {GENERATOR_CALIB}
    assert sum(n_pairs(pairs[split]) for split in COUNTED) == 300 and n_pairs(pairs["eval_ood"]) == 60
    assert n_pairs(pairs["calib"]) == 60 and n_pairs(pairs["eval_in"]) == round(brake_hub.EVAL_IN_SHARE * 240)
    families = {split: {e.meta["family"] for e in paired(pairs[split])} for split in brake_hub.SPLITS}
    assert families["eval_ood"] == set(brake_hub.HELD_OUT_FAMILIES)
    assert families["calib"] == set(brake_hub.CALIB_FAMILIES)
    rest = set(illposed.FAMILIES) - families["eval_ood"] - families["calib"]
    assert families["train"] == rest and families["eval_in"] <= rest
    # The background prompts are stories of the other generator: arithmetic, logic and code, by split.
    assert {e.meta["source"] for e in ordinary(pairs["train"])} == {BG_GENERATOR}
    assert {e.meta["source"] for e in ordinary(pairs["calib"])} == {BG_GENERATOR_CALIB, BG_LOGIC}
    for split in ("train", "calib"):
        assert {e.meta["task"] for e in ordinary(pairs[split])} == {"arithmetic", "logic", "code"}
        assert len(ordinary(pairs[split])) == round(brake_hub.BACKGROUND * n_pairs(pairs[split]))
    assert brake_hub.build_brake_pairs(300, seed=0) == pairs and brake_hub.build_brake_pairs(300, seed=1) != pairs
    with pytest.raises(_hub.HubUnavailable, match="no brake dataset could be read"):
        brake_hub.build_brake_pairs(10, allow_generator=False)


def test_missing_and_broken_datasets_are_left_out(hub, monkeypatch, caplog):
    served, _ = hub
    del served["amayuelas/KUQ"], served[f"{brake_hub._FALSEQA}/valid.csv"], served[brake_hub._MIP]
    for name in ("train", "dev", "test"):
        del served[f"{brake_hub._CREPE}/{name}.jsonl"]
    served["rajpurkar/squad_v2"] = [{"unexpected": 1}, {"context": 3, "question": None, "answers": "none"}]
    served["lime-nlp/Synthetic_Unanswerable_Math"] = [sum_row(5, None, None), {"x": [1]}]
    served[brake_hub._UMWP] += [dict(umwp_row([1], {"a": 1}, None, [2], 5), answerable="yes", relevant_ids=5)]
    served[f"{brake_hub._FALSEQA}/test.csv"] = falseqa_rows(6, "odd")[:-1]  # a file whose halves no longer match
    served["openai/gsm8k"] = [{"question": None}, {"answer": 3}]
    del served["mandarjoshi/trivia_qa"]
    with caplog.at_level(logging.WARNING, logger="scar_moe.data.brake_hub"):
        pairs = brake_hub.build_brake_pairs(200, seed=0)
    assert_sound(pairs)
    assert set(by_source(pairs["eval_ood"])) == {"falseqa", "selfaware"}
    assert set(by_source(paired(pairs["train"]))) == {"umwp", GENERATOR}
    assert set(by_source(paired(pairs["calib"]))) == {"kgfpq"}
    assert {e.meta["task"] for e in ordinary(pairs["train"])} == set(brake_hub.TASKS) - {"arithmetic", "trivia"}
    for message in ("kuq is left out", "crepe is left out", "not paired", "1 training, 1 calibration and 2 evaluation"):
        assert message in caplog.text
    assert all("kind t" in e.prompt for e in by_source(pairs["eval_ood"])["falseqa"])

    def crashing(repo, *args, **kwargs):
        raise OSError("connection reset by peer")

    monkeypatch.setattr(_hub, "stream_rows", crashing)
    assert {e.meta["source"] for e in paired(brake_hub.build_brake_pairs(20)["train"])} == {GENERATOR}


def test_generator_families_stand_in_for_datasets_that_cannot_be_read(hub):
    served, _ = hub
    gone = ("FalseQA", "SelfAware", "Unanswerable_Math", "MiP-Overthinking", "KG-FPQ")
    for address in [name for name in served if any(part in str(name) for part in gone)]:
        del served[address]
    pairs = brake_hub.build_brake_pairs(400, seed=0)
    assert_sound(pairs)
    assert set(by_source(pairs["eval_ood"])) == {GENERATOR_HELD_OUT} and n_pairs(pairs["eval_ood"]) == 80
    assert set(by_source(paired(pairs["calib"]))) == {GENERATOR_CALIB} and n_pairs(pairs["calib"]) == 80
    assert {e.meta["family"] for e in pairs["eval_ood"]} == set(brake_hub.HELD_OUT_FAMILIES)
    assert {e.meta["family"] for e in paired(pairs["calib"])} == set(brake_hub.CALIB_FAMILIES)
    families = {e.meta["family"] for e in pairs["train"] if e.meta["source"] == GENERATOR}
    stood_in = set(brake_hub.HELD_OUT_FAMILIES) | set(brake_hub.CALIB_FAMILIES)
    assert families == set(illposed.FAMILIES) - stood_in  # the training pairs leave those families alone
    assert set(by_source(pairs["eval_in"])) == TRAINING
    assert {e.meta["source"] for e in ordinary(pairs["calib"])} == CALIB_BACKGROUND  # the background is still read
    without = brake_hub.build_brake_pairs(400, seed=0, allow_generator=False)
    assert without["eval_ood"] == [] and without[EVAL_OOD_WRAPPED] == [] and without["calib"] == []
    assert GENERATOR not in by_source(without["train"])


def test_a_second_origin_is_tried_when_the_first_fails(hub):
    served, calls = hub
    served["OkayestProgrammer/selfAware"] = served.pop(brake_hub._SELFAWARE)
    pairs = brake_hub.build_brake_pairs(100, seed=0, sources=["selfaware", "umwp"])
    selfaware = by_source(pairs["eval_ood"])["selfaware"]
    assert selfaware and {e.meta["dataset"] for e in selfaware} == {"OkayestProgrammer/selfAware"}
    assert "copy without a card" in selfaware[0].meta["licence"]
    assert [repo for repo, _, _ in calls if "elf" in repo] == [brake_hub._SELFAWARE, "OkayestProgrammer/selfAware"]
    assert (brake_hub._SELFAWARE, "example", "train") in calls  # the key that holds the rows of the JSON document


def test_a_short_read_is_reported(hub, caplog):
    with caplog.at_level(logging.WARNING, logger="scar_moe.data.brake_hub"):
        brake_hub.build_brake_pairs(20, seed=0, sources=["kuq", "crepe"])
    assert "the read may have been cut short" in caplog.text and "amayuelas/KUQ" in caplog.text
    assert "CREPE" in caplog.text


# --------------------------------------------------------------------------- reporting and storage


def test_summary_counts_by_split_source_label_category_and_wrapper(pairs):
    summary = brake_hub.summarize(pairs)
    assert list(summary["examples"]) == list(EVERY)
    assert summary["pairs"] == {split: n_pairs(examples) for split, examples in pairs.items()}
    assert summary["examples"] == {split: len(examples) for split, examples in pairs.items()}
    assert summary["background"] == {split: len(ordinary(examples)) for split, examples in pairs.items()}
    for split, labels in summary["labels"].items():
        assert labels[ILL] == summary["pairs"][split] and labels[WELL] == labels[ILL] + summary["background"][split]
        assert sum(summary["tasks"][split].values()) == summary["background"][split]
        assert sum(summary["categories"][split].values()) == summary["pairs"][split]
        for label in (WELL, ILL):
            assert sum(summary["wrappers"][split][label].values()) == labels[label]
            lengths = sorted(len(e.prompt) for e in pairs[split] if e.label == label)
            found = summary["characters"][split][label]
            assert found["min"] == lengths[0] and found["max"] == lengths[-1]
            assert found["median"] == lengths[round(0.5 * (len(lengths) - 1))]
            assert found["mean"] == pytest.approx(sum(lengths) / len(lengths), abs=0.06)
            assert found["q10"] <= found["q25"] <= found["median"] <= found["q75"] <= found["q90"]
    names = TRAINING | CALIBRATION | UNSEEN | TRAIN_BACKGROUND | CALIB_BACKGROUND | {GENERATOR}
    assert set(summary["sources"]) == names
    for source, entry in summary["sources"].items():
        counted = {split: n_pairs(by_source(examples).get(source, [])) for split, examples in pairs.items()}
        assert entry["pairs"] == counted and entry["licence"] and entry["dataset"]
        for split, examples in pairs.items():
            members = by_source(examples).get(source, [])
            assert entry["examples"][split] == {label: sum(e.label == label for e in members) for label in (WELL, ILL)}
    roles = {source: entry["role"] for source, entry in summary["sources"].items()}
    assert roles["crepe"] == "train" and roles["mip"] == "calib" and roles["sum"] == "ood"
    assert roles[GENERATOR] == "train"
    assert roles["bg_gsm8k"] == "background_train" and roles[BG_LOGIC] == "background_calib"
    false = summary["false_premise"]
    assert false["train"] == sum(summary["categories"]["train"].get(name, 0) for name in brake_hub.FALSE_PREMISE)
    assert false["train"] > 0 and false["calib"] == n_pairs(by_source(pairs["calib"])["kgfpq"])
    assert false["eval_ood"] == false[EVAL_OOD_WRAPPED] == n_pairs(by_source(pairs["eval_ood"])["falseqa"])
    assert "answerable" not in summary["categories"]["train"] and summary["categories"]["train"]["not in passage"] > 0
    assert 0 < summary["generator_share"] < brake_hub.GENERATOR_SHARE
    empty = brake_hub.summarize({"train": []})
    assert empty["generator_share"] == 0.0 and empty["characters"]["train"] == {WELL: {}, ILL: {}}


def test_jsonl_round_trip(pairs, tmp_path):
    written = brake_hub.write_brake_jsonl(tmp_path / "brake", pairs)
    assert written == {split: len(examples) for split, examples in pairs.items()}
    files = sorted(path.name for path in (tmp_path / "brake").iterdir())
    assert files == ["calib.jsonl", "eval_in.jsonl", "eval_ood.jsonl", "eval_ood_wrapped.jsonl", "train.jsonl"]
    assert brake_hub.read_brake_jsonl(tmp_path / "brake") == pairs
    assert brake_hub.summarize(brake_hub.read_brake_jsonl(tmp_path / "brake")) == brake_hub.summarize(pairs)
    with pytest.raises(FileNotFoundError):
        brake_hub.read_brake_jsonl(tmp_path / "missing")


def test_a_folder_of_legacy_format_is_still_read(pairs, tmp_path):
    old = {split: paired(pairs[split]) for split in ("train", "eval_in", "eval_ood")}  # what legacy wrote
    brake_hub.write_brake_jsonl(tmp_path / "p2", old)
    read = brake_hub.read_brake_jsonl(tmp_path / "p2")
    assert list(read) == ["train", "eval_in", "eval_ood"] and read == old
    assert brake_hub.summarize(read)["pairs"] == {split: n_pairs(examples) for split, examples in old.items()}
