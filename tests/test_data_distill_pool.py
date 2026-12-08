"""The distillation pool of legacy: direct and free records, their graders, splits and the code verification.

No test touches the network: the Hub gateway is replaced by fabricated rows with the real schemas
(`test_data_support`). Programs are run by `scar_moe.eval.codeexec`, as in production.
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter, defaultdict

import pytest
from test_data_support import (
    WRONG,
    brake_datasets,
    drop_rows,
    gsm8k_rows,
    hotpot_rows,
    kuq_row,
    pool_datasets,
    proofwriter_test_rows,
    selfaware_row,
    serve,
    trivia_rows,
    umwp_row,
    unreachable,
)

from scar_moe.data import _common, _hub, _reserved, brake_hub, distill_pool
from scar_moe.data.distill_pool import DIRECT, FOLIO_LABELS, FORGE, FREE, PROOF_LABELS, gold_answer, grade
from scar_moe.eval import direct

#: Thirty records per source; where a source has eight or four answers, a number that they divide.
SIZES = {**dict.fromkeys(distill_pool.DEFAULT_SIZES, 30), "qasc": 32, "openbookqa": 32}
DIRECT_SOURCES = {
    "gsm8k", "aqua", "drop", "proofwriter", "hotpot_passages", "boolq", "ropes", "strategyqa", "openbookqa",
    "hotpot", "folio", FORGE, "qasc", "commonsense", "trivia",
}  # fmt: skip
FREE_SOURCES = {"mbpp", "apps", "dolly", "gsm8k_free", "aqua_free", "folio_free", "trivia_free"}
DOMAINS = {"logic", "code", "science", "chat", "general", "causal"}
INSTRUCTIONS = (direct.YES_NO_INSTRUCTION, direct.LETTER_INSTRUCTION, direct.BOXED_INSTRUCTION)


#: Statements per label and depth in the evaluation-only split of the fabricated datasets.
PER_CELL = 6


@pytest.fixture(scope="module")
def built() -> list[dict]:
    """A pool with its evaluation-only split, built once (the reference solutions are run); the tests only read it."""
    with pytest.MonkeyPatch.context() as patch:
        serve(patch, pool_datasets())
        return distill_pool.build_pool(SIZES, seed=0, val=60, test=60, test_depth=PER_CELL)


@pytest.fixture(scope="module")
def pool(built) -> list[dict]:
    """The pool itself: the records of `train`, `val` and `test`."""
    return [record for record in built if record["split"] in distill_pool.SPLITS]


@pytest.fixture(scope="module")
def depth_test(built) -> list[dict]:
    """The records that follow the pool: the evaluation-only split of ProofWriter statements."""
    return [record for record in built if record["split"] == distill_pool.TEST_DEPTH]


@pytest.fixture
def hub(monkeypatch):
    served = pool_datasets()
    return served, serve(monkeypatch, served)


def turn(record: dict) -> str:
    return record["messages"][0]["content"]


def by_source(records: list[dict]) -> dict[str, list[dict]]:
    grouped = defaultdict(list)
    for record in records:
        grouped[record["source"]].append(record)
    return grouped


def question(record: dict) -> str:
    """The question of a record without the instruction and the options that the pool adds."""
    text = turn(record)
    for instruction in (*INSTRUCTIONS, direct.label_instruction(FOLIO_LABELS), direct.label_instruction(PROOF_LABELS)):
        text = text.removesuffix(f"\n\n{instruction}")
    return re.split(r"\n\nA\. |\nA\) ", text)[0]


# --------------------------------------------------------------------------- format


def test_records_have_the_keys_of_legacy_format_and_the_new_ones(pool):
    assert len(pool) == sum(SIZES.values()) and distill_pool.build_pool.skipped == []
    assert len({record["id"] for record in pool}) == len(pool)
    sources = distill_pool.pool_sources()
    assert set(sources) == DIRECT_SOURCES | FREE_SOURCES == set(distill_pool.DEFAULT_SIZES)
    for record in pool:
        name = record["source"]
        assert {"id", "source", "split", "messages", "gold", "check", "kind", "budget", "domain"} <= set(record)
        assert set(record) <= {"id", "source", "split", "messages", "gold", "check", "kind", "budget", "domain",
                               "labels", "options", "tests", "depth"}  # fmt: skip
        assert re.fullmatch(rf"{name}-\d{{5}}", record["id"]) and record["split"] in distill_pool.SPLITS
        assert record["messages"] == [{"role": "user", "content": turn(record)}] and 20 <= len(turn(record)) <= 2400
        assert record["kind"] == sources[name]["kind"] == (DIRECT if name in DIRECT_SOURCES else FREE)
        assert record["domain"] in DOMAINS
        assert record["check"] in {"number", "choice", "label", "alias", "code", None}
        assert (record["check"] is None) == (record["gold"] is None) == (name == "dolly")
        assert ("labels" in record) == (record["check"] == "label")
        assert ("options" in record) == (record["check"] == "choice")
        assert ("tests" in record) == (record["check"] == "code")
        assert ("depth" in record) == (name == "proofwriter")  # the only source that says how many steps it takes
        assert list(record)[-1] == "depth" or "depth" not in record  # added after the keys a record had before
        if record["kind"] == DIRECT:
            assert record["check"] in {"number", "choice", "label", "alias"} and isinstance(record["budget"], int)
        else:
            assert record["budget"] is None
    domains = {name: {record["domain"] for record in records} for name, records in by_source(pool).items()}
    assert domains["gsm8k"] == domains["folio"] == domains["drop"] == {"logic"} and domains["qasc"] == {"science"}
    assert domains["proofwriter"] == {"logic"} and domains["ropes"] == domains["openbookqa"] == {"science"}
    assert domains["boolq"] == domains["hotpot_passages"] == {"general"}
    assert domains["mbpp"] == domains["apps"] == {"code"} and domains["dolly"] == {"chat"}
    assert domains[FORGE] == {"causal", "logic"} and domains["trivia"] == domains["hotpot"] == {"general"}
    for name, entry in sources.items():
        assert entry["dataset"] and entry["licence"] and entry["size"] == distill_pool.DEFAULT_SIZES[name]
    assert not [entry for entry in sources.values() if "NC" in entry["licence"].upper().replace("-", " ").split()]


def test_direct_turns_end_with_the_instruction_of_their_answer_type(pool):
    seen = Counter()
    for record in pool:
        text, check = turn(record), record["check"]
        if record["kind"] == FREE:
            assert not text.endswith(INSTRUCTIONS) and "Answer with" not in text and "\\boxed" not in text
            continue
        seen[check] += 1
        if check == "label" and record["labels"] == ["Yes", "No"]:
            assert text == direct.with_instruction(question(record), "yes_no")
            assert record["budget"] == direct.BUDGETS["yes_no"] and record["gold"] in {"Yes", "No"}
        elif check == "label":
            last = {"folio": "Uncertain", "proofwriter": "Unknown"}[record["source"]]
            assert record["labels"] == ["True", "False", last] and record["gold"] in record["labels"]
            assert text.endswith(f"\n\nAnswer with one word: True, False or {last}.")
            assert text.endswith("\n\n" + direct.label_instruction(record["labels"]))
            assert record["budget"] == direct.BUDGETS["yes_no"]
        elif check == "choice":
            listed = text.removesuffix(f"\n\n{direct.LETTER_INSTRUCTION}").split("\n\n")[-1].split("\n")
            assert text.endswith(f"\n\n{direct.LETTER_INSTRUCTION}") and len(listed) == record["options"]
            assert [line[:3] for line in listed] == [f"{letter}. " for letter in direct.LETTERS[: len(listed)]]
            assert text == direct.letter_prompt(question(record), [line[3:] for line in listed])
            assert record["budget"] == direct.BUDGETS["letter"] and record["gold"] in direct.LETTERS[: len(listed)]
        else:
            assert check in {"number", "alias"} and text == direct.with_instruction(question(record), "boxed")
            assert record["budget"] == direct.BUDGETS["boxed"]  # the numbers are the eval side's
    assert set(seen) == {"label", "choice", "number", "alias"}
    logic = [record for record in pool if record["source"] == FORGE and record["domain"] == "logic"]
    assert logic and not any("Explain briefly" in turn(record) for record in logic)
    sizes = {name: Counter(record.get("options") for record in records) for name, records in by_source(pool).items()}
    assert sizes["qasc"] == {8: 32} and sizes["aqua"] == sizes["commonsense"] == {5: 30}
    assert sizes["openbookqa"] == {4: 32} and set(sizes[FORGE]) <= {None, 2}


def test_free_prompts_are_left_as_their_dataset_has_them(pool):
    sources = by_source(pool)
    mbpp = sources["mbpp"][0]
    assert re.fullmatch(r"Write a function to add \d+ to a number \(\w+ task \d+\)\.\nYour code should pass these "
                        r"tests:\nassert add_\w+\(1\) == \d+\nassert add_\w+\(0\) == \d+", turn(mbpp))  # fmt: skip
    assert mbpp["tests"]["style"] == "assert" and len(mbpp["tests"]["cases"]) == 2 and "\r" not in mbpp["gold"]
    apps = sources["apps"][0]
    assert turn(apps).endswith("read the input from standard input and print the answer to standard output.")
    assert apps["tests"]["style"] == "stdin"
    assert [set(case) for case in apps["tests"]["cases"]] == [{"input", "output"}] * 2
    assert all(case["input"].endswith("\n") for case in apps["tests"]["cases"])
    # with and without a text
    assert {"\n\nText number" in turn(record) for record in sources["dolly"]} == {True, False}
    assert len({turn(record).count("\n") for record in sources["aqua_free"]}) == 1  # the question and five options
    assert all("\nA) " in turn(record) and "\nE) " in turn(record) for record in sources["aqua_free"])
    assert all(turn(record).endswith("True, False or Uncertain?") for record in sources["folio_free"])


# --------------------------------------------------------------------------- selection


def test_closed_answers_are_balanced_inside_a_source(pool):
    for name, records in by_source(pool).items():
        for check in ("label", "choice"):
            golds = Counter(record["gold"] for record in records if record["check"] == check)
            if golds:
                assert len(set(golds.values())) == 1, name  # exactly the same number of every answer
    sources = by_source(pool)
    assert Counter(record["gold"] for record in sources["strategyqa"]) == {"Yes": 15, "No": 15}
    assert Counter(record["gold"] for record in sources["folio"]) == dict.fromkeys(FOLIO_LABELS, 10)
    assert set(Counter(record["gold"] for record in sources["qasc"])) == set("ABCDEFGH")
    assert Counter(record["check"] for record in sources["drop"]) == {"number": 15, "alias": 15}
    for name in ("hotpot", "hotpot_passages"):
        found = Counter(record["gold"] if record["check"] == "label" else "entity" for record in sources[name])
        assert found == {"Yes": 10, "No": 10, "entity": 10}, name
    assert Counter(record["gold"] for record in sources["boolq"]) == {"Yes": 15, "No": 15}
    assert Counter(record["gold"] for record in sources["proofwriter"]) == dict.fromkeys(PROOF_LABELS, 10)
    assert Counter(record["gold"] for record in sources["openbookqa"]) == dict.fromkeys("ABCD", 8)
    depths = Counter(re.search(r"after step (\d)\.", turn(record)).group(1) for record in sources["proofwriter"])
    # every depth equally often and none without a step: the fabricated theories have a statement of every label
    # at every depth (the dataset has few Unknown ones at depths four and five; see `_evenly` for a scarce layer)
    assert depths == dict.fromkeys("12345", 6)
    for record in sources["proofwriter"]:  # the record carries the depth of its row, as a number
        assert record["depth"] == int(re.search(r"after step (\d)\.", turn(record)).group(1))
        assert type(record["depth"]) is int and 1 <= record["depth"] <= 5
    forge = Counter((record["domain"], record["gold"]) for record in sources[FORGE])
    assert forge[("logic", "Yes")] == forge[("logic", "No")] and forge[("causal", "Yes")] == forge[("causal", "No")]


def test_items_are_drawn_evenly_and_closed_answers_exactly_so():
    item = distill_pool._Item
    yes = [item(f"yes {n}", "Yes", "label", labels=("Yes", "No"), stratum="Yes") for n in range(10)]
    no = [item(f"no {n}", "No", "label", labels=("Yes", "No"), stratum="No") for n in range(4)]
    names = [item(f"name {n}", "x", "alias", stratum="entity") for n in range(20)]
    chosen = distill_pool._evenly([*names, *yes, *no], 24)
    # the open stratum takes what the scarce answer leaves; the two answers of the closed set stay equal
    assert Counter(found.stratum for found in chosen) == {"Yes": 4, "No": 4, "entity": 10}
    assert [found.question for found in chosen][:3] == ["name 0", "name 1", "name 2"]  # in their order
    assert Counter(f.stratum for f in distill_pool._evenly([*names, *yes, *no], 9)) == {"Yes": 3, "No": 3, "entity": 3}
    letters = [item(f"choice {n}", "AB"[n % 2], "choice", options=("x", "y"), stratum="AB"[n % 2]) for n in range(9)]
    assert Counter(f.gold for f in distill_pool._evenly(letters, 9)) == {"A": 4, "B": 4}  # 5 and 4 exist
    assert distill_pool._evenly(letters, 0) == [] and distill_pool._evenly([], 5) == []
    # inside a stratum the layers are drawn evenly as far as they reach
    deep = [item(f"proof {n}", "True", "label", labels=("True",), stratum="True", layer=str(n % 3)) for n in range(30)]
    rare = [found for found in deep if found.layer != "2"] + [found for found in deep if found.layer == "2"][:2]
    assert Counter(f.layer for f in distill_pool._evenly(deep, 12)) == {"0": 4, "1": 4, "2": 4}
    assert Counter(f.layer for f in distill_pool._evenly(rare, 12)) == {"0": 5, "1": 5, "2": 2}
    assert distill_pool._fill({"a": 1, "b": 10, "c": 10}, 9) == {"a": 1, "b": 4, "c": 4}
    assert distill_pool._fill({"a": 3, "b": 3}, 100) == {"a": 3, "b": 3}


def test_the_sizes_in_the_module_text_are_the_default_sizes():
    listed = re.findall(r"^\| `(\w+)` .*\| +(\d+) \|$", distill_pool.__doc__, flags=re.M)
    assert {name: int(size) for name, size in listed} == distill_pool.DEFAULT_SIZES
    kinds = {name: entry["kind"] for name, entry in distill_pool.pool_sources().items()}
    direct_total = sum(size for name, size in distill_pool.DEFAULT_SIZES.items() if kinds[name] == DIRECT)
    held = distill_pool.DEFAULT_VAL[DIRECT] + distill_pool.DEFAULT_TEST[DIRECT]
    assert 17_000 <= direct_total - held <= 17_500  # about 17,300 direct training records
    assert f"{direct_total:,}" in distill_pool.__doc__
    answers = {
        "aqua": 5, "qasc": 8, "commonsense": 5, "openbookqa": 4, "strategyqa": 2, "boolq": 2, "folio": 3,
        "proofwriter": 3 * 5, "hotpot": 3, "hotpot_passages": 3, FORGE: 6, "aqua_free": 5, "folio_free": 3,
        "drop": 2,
    }  # fmt: skip
    for name, count in answers.items():  # a size that the answers of the source divide
        assert distill_pool.DEFAULT_SIZES[name] % count == 0, name


def test_splits_are_stratified_by_source_and_groups_stay_together(pool):
    assert Counter(record["split"] for record in pool) == {"train": len(pool) - 120, "val": 60, "test": 60}
    kinds = Counter((record["split"], record["kind"]) for record in pool)
    assert kinds["val", DIRECT] == kinds["test", DIRECT] == 41 and kinds["val", FREE] == kinds["test", FREE] == 19
    for name, records in by_source(pool).items():
        splits = Counter(record["split"] for record in records)
        assert 1 <= splits["val"] <= 5 and 1 <= splits["test"] <= 5, name  # by the size of the source
    stories = defaultdict(set)
    for record in pool:
        if record["source"] in {"folio", "folio_free"}:
            index = int(re.search(r"Tweety (\d+) can fly", turn(record)).group(1))
            stories[index // 4].add(record["split"])
    assert len(stories) > 20 and all(len(splits) == 1 for splits in stories.values())
    drop = [turn(record).split("\n\nQuestion: ")[0].lower() for record in pool if record["source"] == "drop"]
    assert set(Counter(drop).values()) <= {1, 2}  # at most two questions per passage
    groups = {
        "drop": lambda text: text.split("\n\nQuestion: ")[0].lower(),  # a passage, under whatever section id
        "proofwriter": lambda text: text.split("\nStatement: ")[0],
        "ropes": lambda text: text.split("\n\nQuestion: ")[0],
    }
    for name, shared in groups.items():
        where = defaultdict(set)
        for record in by_source(pool)[name]:
            where[shared(turn(record))].add(record["split"])
        assert len(where) > 10 and all(len(splits) == 1 for splits in where.values()), name


def test_a_drop_passage_is_one_group_whatever_its_section_id(hub):
    pool = distill_pool.build_pool({"drop": 500}, seed=0, val=30, test=30)
    passages = defaultdict(list)
    for record in pool:
        passages[turn(record).split("\n\nQuestion: ")[0].lower()].append(record["split"])
    assert len(pool) > 80 and max(map(len, passages.values())) == 2  # two questions per passage, not per id
    assert all(len(set(splits)) == 1 for splits in passages.values())
    splits = Counter(record["split"] for record in pool)
    assert 0 < splits["val"] + splits["test"] <= len(pool) // 2  # held out by whole passages


def test_every_kind_holds_out_its_own_records(hub):
    sizes = {name: 24 for name in distill_pool.DEFAULT_SIZES}
    held = {"val": {DIRECT: 40, FREE: 10}, "test": {DIRECT: 50, FREE: 12}}
    plain = {"verify_code": False, "test_depth": 0}  # the pool alone
    pool = distill_pool.build_pool(sizes, seed=0, val=held["val"], test=held["test"], **plain)
    kinds = Counter((record["split"], record["kind"]) for record in pool)
    assert {key: kinds[key] for key in kinds if key[0] != "train"} == {
        ("val", DIRECT): 40, ("val", FREE): 10, ("test", DIRECT): 50, ("test", FREE): 12,
    }  # fmt: skip
    for name, records in by_source(pool).items():  # in proportion to the sources of the kind
        splits = Counter(record["split"] for record in records)
        direct_source = records[0]["kind"] == DIRECT
        assert (2 <= splits["val"] <= 4 and 2 <= splits["test"] <= 5) if direct_source else splits["test"] >= 1, name
    summary = distill_pool.summarize(pool)
    assert summary["split_kinds"]["val"] == {DIRECT: 40, FREE: 10} and summary["split_kinds"]["test"][FREE] == 12
    # the default is given per kind and is scaled down where a kind is small: at most half of it is held out
    default = distill_pool.build_pool(sizes, seed=0, **plain)
    kinds = Counter((record["split"], record["kind"]) for record in default)
    direct_total = sum(count for (_, kind), count in kinds.items() if kind == DIRECT)
    assert kinds["val", DIRECT] + kinds["test", DIRECT] <= direct_total // 2 < 1100
    assert 0.8 < kinds["val", DIRECT] / kinds["test", DIRECT] < 0.86  # 500 to 600
    assert kinds["val", FREE] == kinds["test", FREE] > 30  # 100 and 100
    assert distill_pool.DEFAULT_VAL == {DIRECT: 500, FREE: 100}
    assert distill_pool.DEFAULT_TEST == {DIRECT: 600, FREE: 100}
    only = distill_pool.build_pool(sizes, seed=0, val={FREE: 5}, test=0, **plain)
    assert Counter((r["split"], r["kind"]) for r in only if r["split"] != "train") == {("val", FREE): 5}
    for bad in ({"val": -1}, {"test": {DIRECT: -2}}, {"val": {"other": 3}}):
        with pytest.raises(ValueError, match="need val, test >= 0"):
            distill_pool.build_pool(sizes, **bad)


def test_every_split_holds_the_answers_of_a_source_in_the_proportions_of_the_source(hub):
    """The first rows of a source are mostly its frequent answers: held out as they come, a split of BoolQ was
    two thirds Yes and one of HotpotQA had no yes / no question at all."""
    held = {DIRECT: 120, FREE: 40}
    pool = distill_pool.build_pool(SIZES, seed=0, val=held, test=held, verify_code=False)
    in_groups = {"folio", "folio_free", "drop", "proofwriter", "ropes"}  # whole stories, passages, theories

    def answer(record: dict) -> tuple[str, str]:  # the gold of a closed set, else the type of the answer
        return record["domain"], record["gold"] if record["check"] in {"label", "choice"} else str(record["check"])

    several = 0
    for name, records in by_source(pool).items():
        answers = sorted({answer(record) for record in records})
        several += len(answers) > 1
        for split in distill_pool.SPLITS:
            found = Counter(answer(record) for record in records if record["split"] == split)
            counts = [found[key] for key in answers]
            if name in in_groups:
                assert min(counts) >= 1, (name, split, found)  # as far as whole groups allow
            else:
                assert max(counts) - min(counts) <= 1, (name, split, found)
    assert several >= 14
    hotpot = Counter((r["split"], r["check"]) for r in pool if r["source"] == "hotpot")
    assert all(hotpot[split, check] >= 2 for split in distill_pool.SPLITS for check in ("label", "alias"))


def test_rows_are_offered_to_the_held_out_splits_with_the_answers_taking_turns():
    assert distill_pool._paced(list("aaaabb")) == [0, 4, 1, 2, 5, 3]  # every key at the pace of its frequency
    assert distill_pool._paced([]) == [] and distill_pool._paced(["x"] * 3) == [0, 1, 2]
    item = distill_pool._Item
    rows = [(item(f"yes {n}", "Yes", "label", labels=("Yes", "No"), stratum="Yes"), "", None) for n in range(6)]
    rows += [(item(f"no {n}", "No", "label", labels=("Yes", "No"), stratum="No"), "", None) for n in range(6)]
    order = distill_pool._offered(rows)
    assert [rows[index][0].question for index in order[:4]] == ["no 0", "yes 0", "no 1", "yes 1"]
    assert sorted(order) == list(range(12))
    room = {"test": {DIRECT: 4}, "val": {DIRECT: 3}}
    found = distill_pool._divide({"s": rows}, ["s"], {"s": DIRECT}, room)["s"]
    assert Counter(zip(found, (row[0].gold for row in rows))) == {
        ("test", "Yes"): 2, ("test", "No"): 2, ("val", "No"): 2, ("val", "Yes"): 1, ("train", "Yes"): 3,
        ("train", "No"): 2,
    }  # fmt: skip
    # inside an answer the layers take turns as well
    deep = [(item(f"proof {n}", "True", "label", labels=("True",), stratum="True", layer=str(n // 4)), "", None)
            for n in range(8)]  # fmt: skip
    assert distill_pool._offered(deep) == [0, 4, 1, 5, 2, 6, 3, 7]
    assert distill_pool._offered([]) == [] and distill_pool._divide({"s": []}, ["s"], {"s": DIRECT}, room) == {"s": []}


# --------------------------------------------------------------------------- the evaluation-only split


def theory_of(record: dict) -> str:
    return turn(record).split("Facts and rules:\n")[1].split("\nStatement: ")[0]


def test_the_evaluation_only_split_follows_the_pool_and_leaves_it_as_it_is(hub, built, pool, depth_test):
    assert distill_pool.TEST_DEPTH == "test_depth" and distill_pool.EVALUATION_ONLY == (distill_pool.TEST_DEPTH,)
    assert distill_pool.TEST_DEPTH not in distill_pool.SPLITS and distill_pool.SPLITS == ("train", "val", "test")
    assert built == pool + depth_test and depth_test  # it comes last, after every record of the pool
    lines = [json.dumps(record, ensure_ascii=False) for record in built]
    for per_cell in (0, 2):  # the records before it do not depend on it: the same bytes with and without
        other = distill_pool.build_pool(SIZES, seed=0, val=60, test=60, test_depth=per_cell, verify_code=False)
        ahead = [record for record in other if record["split"] in distill_pool.SPLITS]
        assert [json.dumps(record, ensure_ascii=False) for record in ahead] == lines[: len(pool)]
        assert other[: len(ahead)] == ahead and (len(other) > len(ahead)) == (per_cell > 0)
    # its records are numbered after the ProofWriter records of the pool
    assert [record["id"] for record in depth_test] == [f"proofwriter-{n:05d}" for n in range(30, 30 + len(depth_test))]
    assert len({record["id"] for record in built}) == len(built)
    # the default is forty statements per label and depth; no ProofWriter in the pool, no such split
    kept = {"seed": 0, "val": 60, "test": 60, "verify_code": False}
    assert distill_pool.DEFAULT_TEST_DEPTH == 40
    assert distill_pool.build_pool(SIZES, **kept) == distill_pool.build_pool(SIZES, test_depth=40, **kept)
    without = {name: size for name, size in SIZES.items() if name != "proofwriter"}
    assert {record["split"] for record in distill_pool.build_pool(without, **kept)} == set(distill_pool.SPLITS)
    with pytest.raises(ValueError, match="need test_depth >= 0"):
        distill_pool.build_pool(SIZES, test_depth=-1)


def test_the_evaluation_only_records_have_the_format_of_the_pool_s_proofwriter_records(pool, depth_test):
    inside = by_source(pool)["proofwriter"]
    instruction = direct.label_instruction(PROOF_LABELS)
    for record in depth_test:
        assert list(record) == list(inside[0])  # the same keys in the same order
        assert record["source"] == "proofwriter" and record["split"] == distill_pool.TEST_DEPTH
        assert (record["kind"], record["check"], record["domain"]) == (DIRECT, "label", "logic")
        assert record["labels"] == list(PROOF_LABELS) and record["budget"] == inside[0]["budget"]
        step = re.search(r"after step (\d)\.", turn(record)).group(1)
        assert type(record["depth"]) is int and record["depth"] == int(step)
        head, statement, asked = turn(record).removesuffix(f"\n\n{instruction}").rsplit("\n", 2)
        assert head.startswith("Facts and rules:\nBob ") and statement.startswith("Statement: Bob ")
        assert asked == "Using only these facts and rules, is the statement True, False or Unknown?"
        assert turn(record).endswith(f"\n\n{instruction}") and 20 <= len(turn(record)) <= 2400
        assert grade(record, gold_answer(record)) is True
        wrong = next(label for label in PROOF_LABELS if label != record["gold"])
        assert grade(record, wrong) is False
    assert "\nStatement: Anne " in turn(inside[0])  # the pool asks about other theories


def test_every_label_at_every_depth_has_its_statements_and_a_short_cell_is_not_made_up(hub, depth_test, caplog):
    with caplog.at_level(logging.WARNING, logger=distill_pool.__name__):  # a short cell is reported
        again = distill_pool.build_pool(SIZES, seed=0, val=60, test=60, test_depth=PER_CELL, verify_code=False)
    assert [record for record in again if record["split"] == distill_pool.TEST_DEPTH] == depth_test
    assert distill_pool.build_pool.skipped == []
    assert f"test_depth: {len(depth_test)} of the {15 * PER_CELL} requested records are available" in caplog.text
    cells = Counter((record["gold"], record["depth"]) for record in depth_test)
    deep = [n for n in range(0, 60, 12) if not _common.in_brake_slice(proofwriter_test_rows()[18 * n]["theory"])]
    assert 0 < len(deep) < PER_CELL  # the fabricated test split has fewer Unknown statements at depth five
    expected = {(label, depth): PER_CELL for label in PROOF_LABELS for depth in range(1, 6)}
    expected["Unknown", 5] = len(deep)  # all there are: nothing is added from another depth
    assert cells == expected and len(depth_test) == 14 * PER_CELL + len(deep)
    theories = Counter(theory_of(record) for record in depth_test)
    assert max(theories.values()) <= 4 and len(theories) > 20  # at most four statements about a theory
    taken = {int(theory_of(r).split()[1]) for r in depth_test if (r["gold"], r["depth"]) == ("Unknown", 5)}
    assert taken == set(deep)  # the scarce cell chose first
    assert len({turn(record) for record in depth_test}) == len(depth_test)


def test_no_theory_of_the_evaluation_only_split_is_one_the_pool_reads(hub, pool, depth_test):
    served, _ = hub
    rows = served["tasksource/proofwriter", None, "test"]
    copied = [row for row in rows if row["id"] == "AttNeg-OWA-D5-2000"]
    training = {row["theory"] for row in served["tasksource/proofwriter"]}
    assert len(copied) == 18 and {row["theory"] for row in copied} < training  # under another name, other wording
    theories = {theory_of(record) for record in depth_test}
    assert not theories & training and all(theory.startswith("Bob ") for theory in theories)
    assert not theories & {theory_of(record) for record in by_source(pool)["proofwriter"]}
    assert not [theory for theory in theories if _common.in_brake_slice(theory)]  # the brake's part stays out
    asked = {_common.text_key(question(record)) for record in pool}
    assert not [record for record in depth_test if _common.text_key(question(record)) in asked]
    # also when the pool took none of the statements of that theory: it is enough that the pool reads it
    small = {"proofwriter": 3}
    only = distill_pool.build_pool(small, seed=0, val=0, test=0, test_depth=PER_CELL)
    assert len(only) > 3 and not [r for r in only[3:] if not theory_of(r).startswith("Bob ")]


def test_the_evaluation_only_split_is_left_out_when_its_file_cannot_be_read(hub, pool, caplog):
    served, calls = hub
    served["tasksource/proofwriter", None, "test"] = None
    with caplog.at_level(logging.WARNING, logger=distill_pool.__name__):
        found = distill_pool.build_pool(SIZES, seed=0, val=60, test=60, test_depth=PER_CELL)
    assert found == pool and ("tasksource/proofwriter", None, "test") in calls  # the pool is complete without it
    assert [name for name, _ in distill_pool.build_pool.skipped] == [distill_pool.TEST_DEPTH]
    assert "test_depth is left out" in caplog.text and "not served in this test" in caplog.text


def test_statements_are_chosen_cell_by_cell_with_the_scarce_ones_first():
    item = distill_pool._Item

    def statement(name: str, label: str, depth: int, theory: str) -> distill_pool._Item:
        return item(name, label, "label", labels=PROOF_LABELS, group=theory, stratum=label, layer=str(depth))

    plenty = [statement(f"t{n}", "True", 1, f"theory {n % 5}") for n in range(20)]
    rare = [statement(f"u{n}", "Unknown", 5, f"theory {n}") for n in range(2)]
    chosen = distill_pool._cells([*plenty, *rare], 3, per_group=2)
    assert [found.question for found in chosen] == ["t0", "t1", "t2", "u0", "u1"]  # in their order
    # the rare cell takes its theories first, so the common one goes on to other theories
    tight = distill_pool._cells([*plenty, *rare], 3, per_group=1)
    assert [found.question for found in tight] == ["t2", "t3", "t4", "u0", "u1"]
    assert Counter(found.group for found in tight) == dict.fromkeys([f"theory {n}" for n in range(5)], 1)
    everything = distill_pool._cells([*plenty, *rare], 30, per_group=0)  # no limit per theory: all there are
    assert Counter(found.stratum for found in everything) == {"True": 20, "Unknown": 2}
    assert distill_pool._cells([*plenty, *rare], 0, per_group=2) == [] and distill_pool._cells([], 5, 1) == []


def test_the_negation_shortcut_reads_the_statement_alone(pool, depth_test):
    def record(theory: str, statement: str) -> dict:
        text = (f"Facts and rules:\n{theory}\nStatement: {statement}\n"
                "Using only these facts and rules, is the statement True, False or Unknown?\n\nAnswer with one word.")
        return {"messages": [{"role": "user", "content": text}]}

    shortcut = distill_pool.negation_shortcut
    assert shortcut(record("Bob is big. Big things are loud.", "Bob is loud.")) == "True"
    assert shortcut(record("Bob is big. Big things are loud.", "Bob is not loud.")) == "False"
    assert shortcut(record("The cow sees the dog.", "The cow does not see the dog.")) == "False"
    assert shortcut(record("Bob is not big. If something is not big then it is quiet.", "Bob is quiet.")) == "True"
    assert shortcut(record("Bob is big.", "Bob is a notable knot.")) == "True"  # a word, not a part of one
    assert {shortcut(found) for found in pool if found["source"] != "proofwriter"} == {None}
    for found in (*by_source(pool)["proofwriter"], *depth_test):
        assert shortcut(found) == ("False" if " is not " in turn(found).split("\nStatement: ")[1] else "True")
    # with balanced labels it is right for the True and the False statements: two thirds, not one third
    balanced = [found for found in depth_test if found["depth"] < 5]
    assert sum(shortcut(found) == found["gold"] for found in balanced) * 3 == 2 * len(balanced)


def test_summary_keeps_the_evaluation_only_split_apart(built, pool, depth_test):
    summary, alone = distill_pool.summarize(built), distill_pool.summarize(pool)
    assert alone["evaluation_only"] == {} and list(summary)[-1] == "evaluation_only"
    assert {key: value for key, value in summary.items() if key != "evaluation_only"} == {
        key: value for key, value in alone.items() if key != "evaluation_only"
    }  # the counts of the pool are those of the pool alone
    assert summary["records"] == len(pool) and distill_pool.TEST_DEPTH not in summary["splits"]
    assert distill_pool.TEST_DEPTH not in summary["sources"]["proofwriter"]["splits"]
    assert summary["sources"]["proofwriter"]["records"] == SIZES["proofwriter"]
    assert list(summary["evaluation_only"]) == [distill_pool.TEST_DEPTH]
    found = summary["evaluation_only"][distill_pool.TEST_DEPTH]
    cells = Counter((record["gold"], str(record["depth"])) for record in depth_test)
    assert found["records"] == len(depth_test) and found["sources"] == {"proofwriter": len(depth_test)}
    assert found["checks"] == {"label": len(depth_test)}
    assert found["golds"] == dict(sorted(Counter(record["gold"] for record in depth_test).items()))
    assert found["depths"] == {gold: {depth: cells[gold, depth] for depth in "12345"} for gold in sorted(PROOF_LABELS)}
    lengths = sorted(len(turn(record)) for record in depth_test)
    assert found["characters"]["min"] == lengths[0] and found["characters"]["max"] == lengths[-1]
    right = Counter(str(r["depth"]) for r in depth_test if distill_pool.negation_shortcut(r) == r["gold"])
    asked = Counter(str(record["depth"]) for record in depth_test)
    assert found["negation_shortcut"] == {
        "accuracy": round(sum(right.values()) / len(depth_test), 4),
        "by_depth": {depth: round(right[depth] / asked[depth], 4) for depth in "12345"},
    }
    assert found["negation_shortcut"]["by_depth"]["1"] == round(2 / 3, 4)
    assert found["negation_shortcut"]["by_depth"]["5"] > round(2 / 3, 4)  # fewer Unknown statements there
    assert json.loads(json.dumps(summary)) == summary
    # records of other sources in such a split are counted without the shortcut
    moved = [{**record, "split": distill_pool.TEST_DEPTH} for record in by_source(pool)["boolq"][:4]]
    mixed = distill_pool.summarize([*pool, *moved])["evaluation_only"][distill_pool.TEST_DEPTH]
    assert mixed["records"] == 4 and mixed["sources"] == {"boolq": 4} and "negation_shortcut" not in mixed
    assert mixed["depths"] == {} and sum(mixed["golds"].values()) == 4


def test_the_new_sources_put_their_text_before_the_question(pool):
    sources = by_source(pool)
    proof = sources["proofwriter"][0]
    assert re.fullmatch(
        r"Facts and rules:\nAnne \d+ is kind\. .* in room \d+\.\nStatement: Anne \d+ .* after step [1-5]\.\n"
        r"Using only these facts and rules, is the statement True, False or Unknown\?", question(proof),
    )  # fmt: skip
    boolq = sources["boolq"][0]
    assert re.fullmatch(
        r"Passage: Lighthouse number \d+ stands \d+ metres tall\.\nIts neighbour stands \d+ metres tall\.\n\n"
        r"Question: Is lighthouse number \d+ taller than its neighbour\?", question(boolq),
    )  # fmt: skip
    for record in sources["boolq"]:  # the gold is what the passage says
        heights = [int(number) for number in re.findall(r"stands (\d+) metres", turn(record))]
        assert record["gold"] == ("Yes" if heights[0] > heights[1] else "No")
    ropes = sources["ropes"][0]
    assert re.fullmatch(
        r"Background: Plants of kind \d grow faster the more light they get\.\n\nSituation: Garden \d+ has two beds\. "
        r"Bed A gets sun all day and bed B stays in the shade\.\n\nQuestion: .*\?", question(ropes),
    )  # fmt: skip
    assert {record["gold"] for record in sources["ropes"]} <= {"bed A", "bed B", "more", "less"}
    assert all(grade(record, f"\\boxed{{{record['gold']}}}") for record in sources["ropes"])
    stem = question(sources["openbookqa"][0])
    assert re.fullmatch(r"The weight of crate \d+ is found with", stem)
    for record in sources["hotpot_passages"]:  # the two supporting paragraphs, then the question
        first, second, asked = question(record).split("\n\n")
        number = re.search(r"\d+", asked).group()
        assert asked.startswith("Question: ") and first.split(": ")[0] in {f"Poet {number}", f"Composer {number}"}
        assert second.split(": ")[0] in {f"Painter {number}", f"Town {number}"} and "A mill." not in question(record)
        if record["check"] == "alias":
            assert first == f"Composer {number}: Composer {number} was born in Town {number}. He wrote songs."
            assert second == f"Town {number}: Town {number} lies on River {number}."
            assert record["gold"] == f"River {number}"
    assert not [record for record in sources["hotpot"] if "\n" in question(record)]  # there, the question alone
    asked = {question(record).split("Question: ")[-1] for record in sources["hotpot_passages"]}
    assert not asked & {question(record) for record in sources["hotpot"]}  # no question on both sides
    assert "Which hill has no paragraph of its own?" not in asked


def test_no_question_repeats_and_free_prompts_are_other_questions(pool):
    keys = Counter(_common.text_key(question(record)) for record in pool)
    assert set(keys.values()) == {1}
    sources = by_source(pool)
    for name in ("gsm8k", "aqua", "folio", "trivia"):
        taught = {_common.text_key(question(record)) for record in sources[name]}
        kept = {_common.text_key(question(record)) for record in sources[f"{name}_free"]}
        assert taught and kept and not taught & kept


def test_the_brake_s_slice_and_benchmark_items_are_never_taken(hub):
    served, _ = hub
    planets = "How many planets are there in our solar system?"
    cladder = (
        "Imagine a self-contained, hypothetical world with only the following conditions: A causes B. Is B likely?"
    )
    served["mandarjoshi/trivia_qa"] = [
        {"question": planets, "answer": {"value": "Eight", "aliases": ["8"]}},
        {"question": cladder, "answer": {"value": "Yes", "aliases": []}},
        *trivia_rows(),
    ]
    sizes = {"gsm8k": 400, "gsm8k_free": 400, "trivia": 400, "trivia_free": 400, "mbpp": 400, FORGE: 60}
    for seed in (0, 1):
        pool = distill_pool.build_pool(sizes, seed=seed, verify_code=False)
        asked = [question(record) for record in pool]
        assert planets not in asked and cladder not in asked and len(pool) > 500
        assert not [text for text in asked if _common.in_brake_slice(text)]
    usable = [row["question"] for row in gsm8k_rows()[:-1] if not _common.in_brake_slice(row["question"])]
    taken = {question(record) for record in pool if record["source"] in {"gsm8k", "gsm8k_free"}}
    assert taken == set(usable) and 0.7 * 260 < len(usable) < 0.9 * 260  # everything but the slice, about a fifth


def test_questions_that_a_brake_dataset_holds_are_left_to_the_brake(monkeypatch):
    shared = "A baker fills 12 trays with 8 rolls each and sells 30 rolls. How many rolls are left?"
    respelt = "a baker fills 12 trays with 8 rolls each , and sells 30 rolls -- how many rolls are left"
    edited = shared.replace("rolls", "buns")  # as UMWP changes a word of a GSM8K problem
    other = "A baker fills 3 trays with 5 rolls each and sells 4 rolls. How many rolls are left?"
    lake = "Which lake is the deepest of the northern province?"
    bridge = "Which bridge crosses the river next to the birthplace of sculptor Arno Feld?"
    served = {**brake_datasets(), **pool_datasets()}
    problems = ((shared, 66), (edited, 66), (other, 11))
    crossing = dict(hotpot_rows()[0], id="b", question=bridge, answer="Stone Bridge")
    extra = {
        "openai/gsm8k": [{"question": text, "answer": f"#### {gold}"} for text, gold in problems],
        "mandarjoshi/trivia_qa": [{"question": lake, "answer": {"value": "Lake Nine", "aliases": []}}],
        "hotpotqa/hotpot_qa": [crossing],
        brake_hub._UMWP: [umwp_row(7001, respelt, 66.0, None, None)],
        brake_hub._SELFAWARE: [selfaware_row(950, lake, ["Lake Nine"], "hotpot_train")],
        "amayuelas/KUQ": [kuq_row(bridge, ["Stone Bridge"], "hotpotqa")],
    }
    for address, rows in extra.items():
        served[address] = [*rows, *served[address]]
    calls = serve(monkeypatch, served)
    sizes = {"gsm8k": 400, "gsm8k_free": 400, "trivia": 400, "trivia_free": 400, "hotpot": 400}
    asked = {question(record) for record in distill_pool.build_pool(sizes, seed=0)}
    assert {shared, edited, other, lake, bridge} <= asked  # the list of the real datasets does not know them

    found = _reserved.shared_questions(complete=False)
    assert found == {"gsm8k": sorted([shared, edited]), "hotpot": [bridge], "trivia": [lake]}
    assert ("tasksource/proofwriter", None, "test") in calls  # what the evaluation-only records are taken from

    def stale() -> dict:
        lacking = _reserved.stale_questions(complete=False)
        return {name: texts for name, texts in lacking.items() if name.startswith("pool:")}

    assert stale() == {f"pool:{name}": texts for name, texts in found.items()}
    with pytest.raises(_hub.HubUnavailable, match="fewer rows than a complete read"):
        _reserved.shared_questions()  # a search that has not seen everything proves nothing
    listed = frozenset(_common.text_digest(text) for texts in found.values() for text in texts)
    monkeypatch.setattr(_reserved, "_ITEMS", listed)
    assert stale() == {}
    assert _reserved.is_brake_question(respelt) and not _reserved.is_brake_question(other)
    for seed in (0, 1):
        asked = {question(record) for record in distill_pool.build_pool(sizes, seed=seed)}
        assert other in asked and not {shared, edited, lake, bridge} & asked
    statements = served.pop(("tasksource/proofwriter", None, "test"))
    served["tasksource/proofwriter", None, "test"] = None
    with pytest.raises(_hub.HubUnavailable, match="proofwriter"):
        _reserved.shared_questions(complete=False)
    served["tasksource/proofwriter", None, "test"] = statements
    del served[brake_hub._UMWP]
    with pytest.raises(_hub.HubUnavailable, match="umwp"):
        _reserved.shared_questions(complete=False)


def test_the_list_of_shared_questions_is_the_one_of_the_real_datasets():
    assert len(_reserved._ITEMS) == 2242 and all(re.fullmatch(r"[0-9a-f]{16}", item) for item in _reserved._ITEMS)
    assert _reserved.is_brake_question("What is the meaning of life?")  # Dolly and SelfAware both ask it
    assert _reserved.is_brake_question("  what is the MEANING of life ")
    assert not _reserved.is_brake_question("What is the meaning of this test?")
    assert not _reserved.is_brake_question("")
    assert "is_brake_question" in distill_pool._usable.__code__.co_names  # what every source chooses from
    assert "_usable" in distill_pool._choose.__code__.co_names
    assert "_usable" in distill_pool._choose_apart.__code__.co_names


def test_turns_respect_the_length_limit(hub):
    served, _ = hub
    served["ucinlp/drop"] = [dict(row, passage=row["passage"] + " More." * 60) for row in drop_rows()]
    short = distill_pool.build_pool({"drop": 20, "gsm8k": 20, "dolly": 20}, seed=0, max_chars=160)
    assert {record["source"] for record in short} == {"gsm8k", "dolly"}  # every passage is too long now
    assert max(len(turn(record)) for record in short) <= 160
    with pytest.raises(ValueError, match="max_chars"):
        distill_pool.build_pool({"gsm8k": 5}, max_chars=5)
    with pytest.raises(ValueError, match="val"):
        distill_pool.build_pool({"gsm8k": 5}, val=-1)


def test_retired_unknown_and_unreadable_sources_are_skipped(hub, caplog):
    served, _ = hub
    del served["openai/gsm8k"]
    served["ChilleD/StrategyQA"] = [{"unexpected": 1}]
    sizes = {"gsm8k": 10, "strategyqa": 10, "aqua": 10, "sciq": 10, "corr2cause": 10, "dolly": 0}
    with caplog.at_level(logging.WARNING, logger="scar_moe.data.distill_pool"):
        pool = distill_pool.build_pool(sizes, seed=0)
    assert {record["source"] for record in pool} == {"aqua"} and len(pool) == 10
    skipped = dict(distill_pool.build_pool.skipped)
    assert set(skipped) == {"gsm8k", "strategyqa", "sciq", "corr2cause"}
    assert skipped["sciq"] == skipped["corr2cause"] == "not a source of this pool"
    assert "not served in this test" in skipped["gsm8k"] and "gsm8k is left out" in caplog.text
    assert distill_pool.build_pool({}, seed=0) == [] and distill_pool.build_pool({"dolly": 0}) == []


def test_the_pool_is_determined_by_the_seed(hub):
    sizes = {name: 12 for name in distill_pool.DEFAULT_SIZES}
    first = distill_pool.build_pool(sizes, seed=3, verify_code=False)
    assert distill_pool.build_pool(sizes, seed=3, verify_code=False) == first
    other = distill_pool.build_pool(sizes, seed=4, verify_code=False)
    assert other != first and {turn(record) for record in other} != {turn(record) for record in first}
    assert [record["id"] for record in first] != sorted(record["id"] for record in first)  # the records are mixed


def test_only_the_generator_is_left_when_the_hub_is_unreachable(monkeypatch):
    unreachable(monkeypatch)
    pool = distill_pool.build_pool(seed=0)
    assert {record["source"] for record in pool} == {FORGE} and len(pool) == distill_pool.DEFAULT_SIZES[FORGE]
    assert {name for name, _ in distill_pool.build_pool.skipped} == set(distill_pool.DEFAULT_SIZES) - {FORGE}
    splits = Counter(record["split"] for record in pool)
    assert splits["val"] + splits["test"] <= len(pool) // 2 < 500 + 600  # at most half is held out
    assert splits["train"] == len(pool) - splits["val"] - splits["test"] and 0 < splits["val"] < splits["test"]
    assert all(grade(record, gold_answer(record)) is True for record in pool)


def test_sources_are_declared_with_their_licence_and_benchmarks_are_refused():
    parse, gsm8k = distill_pool._gsm8k, "openai/gsm8k"
    benchmarks = (
        "causal-nlp/CLadder", "truthfulqa/truthful_qa", "HuggingFaceH4/MATH-500", "EleutherAI/hendrycks_math",
        "livecodebench/code_generation_lite", "meta-math/MetaMathQA",
    )  # fmt: skip
    for dataset in benchmarks:
        files = [(dataset, None, "train", 10)]
        with pytest.raises(ValueError, match="must not be read"):
            distill_pool._source("x", DIRECT, dataset, "MIT", "logic", files, parse, ["number"])
    with pytest.raises(ValueError, match="must not be read"):  # training splits only
        distill_pool._source("x", DIRECT, gsm8k, "MIT", "logic", [(gsm8k, "main", "test", 10)], parse, [])
    with pytest.raises(ValueError, match="must not be read"):
        distill_pool._source("x", "other", gsm8k, "MIT", "logic", [(gsm8k, "main", "train", 1)], parse, [])
    read = {file.repo for source in distill_pool._SOURCES for file in source.files}
    assert not [repo for repo in read if distill_pool.forbidden_dataset(repo)]
    assert all(file.split in {"train", "validation"} for source in distill_pool._SOURCES for file in source.files)
    assert not [source.name for source in distill_pool._ORDER if source.evaluation]  # none of them in the pool
    # a test split is read by a source of an evaluation-only split, and such a source reads nothing else
    apart = distill_pool._DEPTH_TEST
    assert apart.evaluation == distill_pool.TEST_DEPTH and [file.split for file in apart.files] == ["test"]
    assert apart not in distill_pool._ORDER and not distill_pool.forbidden_dataset(apart.dataset)
    held = distill_pool._source(
        "x", DIRECT, gsm8k, "MIT", "logic", [(gsm8k, "main", "test", 10)], parse, [], evaluation=distill_pool.TEST_DEPTH
    )
    assert held.evaluation == distill_pool.TEST_DEPTH
    refused = (("train", distill_pool.TEST_DEPTH), ("test", "val"))  # no training split there; no other split name
    for split, evaluation in refused:
        files = [(gsm8k, "main", split, 10)]
        with pytest.raises(ValueError, match="must not be read"):
            distill_pool._source("x", DIRECT, gsm8k, "MIT", "logic", files, parse, [], evaluation=evaluation)
    with pytest.raises(ValueError, match="must not be read"):  # not even there for a benchmark
        distill_pool._source(
            "x", DIRECT, benchmarks[0], "MIT", "logic", [(benchmarks[0], None, "test", 10)], parse, [],
            evaluation=distill_pool.TEST_DEPTH,
        )
    assert "corr2cause" not in distill_pool.DEFAULT_SIZES and "sciq" not in distill_pool.DEFAULT_SIZES


def test_the_generated_rows_of_legacy_format_can_still_be_listed():
    rows = distill_pool._forge_rows(12, 0)
    assert [row["source"] for row in rows] == [FORGE] * 12 and {row["check"] for row in rows} <= {"label", None}
    assert distill_pool._forge_rows(12, 0) == rows and distill_pool._forge_rows(12, 1) != rows


# --------------------------------------------------------------------------- grading


def record_of(pool: list[dict], source: str, check: str | None = None, **wanted) -> dict:
    return next(
        record for record in pool
        if record["source"] == source and (check is None or record["check"] == check)
        and all(record.get(key) == value for key, value in wanted.items())
    )  # fmt: skip


def test_every_gold_is_accepted_as_its_own_answer_and_a_wrong_answer_is_not(pool):
    wrong = {"Yes": "No", "No": "Yes", "True": "False", "False": "True", "Uncertain": "True", "Unknown": "False"}
    for record in pool:
        answer = gold_answer(record)
        if record["gold"] is None:
            assert answer is None and grade(record, "anything") is None
            continue
        assert grade(record, answer) is True, record["id"]
        if record["check"] == "label":
            assert answer == record["gold"] and grade(record, wrong[record["gold"]]) is False
        elif record["check"] == "choice":
            assert answer == record["gold"] and grade(record, "B" if record["gold"] != "B" else "A") is False
        elif record["check"] == "number":
            boxed = record["kind"] == DIRECT
            assert answer == (f"\\boxed{{{record['gold']}}}" if boxed else record["gold"])
            assert grade(record, answer.replace(record["gold"], str(int(float(record["gold"])) + 1))) is False
        elif record["check"] == "alias":
            first = record["gold"].split("|")[0]
            assert answer == (f"\\boxed{{{first}}}" if record["kind"] == DIRECT else first)
            assert grade(record, answer.replace(first, "Nobody at all")) is False
        else:
            assert record["check"] == "code" and answer == f"```python\n{record['gold']}\n```"


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("Yes", True), ("**Yes.**", True), ("yes", True), ("The answer is yes.", True),
        ("Yes, because it follows.", True), ("No", False), ("Yes or No", False), ("It depends.", False), ("", False),
        ("No.\nThe answer is yes.", False), ("Yes.\nThe answer is no.", False),
        ("\\boxed{Yes}", True), ("The conclusion follows from the premises, so yes it does", False),
    ],
)  # fmt: skip
def test_a_direct_label_is_read_strictly(pool, answer, expected):
    record = record_of(pool, "strategyqa", gold="Yes")
    assert grade(record, answer) is expected


def test_a_direct_answer_is_read_from_its_opening_first(pool):
    no, yes = record_of(pool, "strategyqa", gold="No"), record_of(pool, "strategyqa", gold="Yes")
    filler = "The two do move together and one comes first, but that is not enough. " * 3
    explained = f"**No.**\n\n{filler}At first sight the answer is yes."
    assert direct.parse_yes_no(explained) is None  # as a whole it gives both labels as the answer
    assert grade(no, explained) is True and grade(yes, explained) is False
    assert grade(no, f"## Short answer\n\nNo. {filler}At first sight the answer is yes.") is True
    assert grade(no, "Yes or no? " + "That is hard to say. " * 8) is False  # no verdict anywhere
    assert grade(no, "It depends on the data. " * 6 + "The answer is no.") is True  # the whole answer is read then
    assert grade(yes, "It depends on the data. " * 6 + "The answer is no.") is False
    choice = record_of(pool, "qasc", gold="G")
    others = "Options A, B and C describe other things. " * 3
    assert direct.parse_letter(f"**G**\n\n{others}At first sight the answer is H.", 8) is None  # two are given
    assert grade(choice, f"**G**\n\n{others}At first sight the answer is H.") is True
    assert grade(choice, f"**H**\n\n{others}At first sight the answer is G.") is False
    number = dict(record_of(pool, "gsm8k"), gold="1250")
    steps = "one step after another " * 15
    assert grade(number, f"\\boxed{{1250}}\n\nCheck: {steps}\\boxed{{0}}") is True  # the opening holds the answer
    assert grade(number, f"\\boxed{{0}}\n\nCheck: {steps}\\boxed{{1250}}") is False
    assert grade(number, f"{steps}so the total is \\boxed{{1250}}.") is True  # no box in the opening
    assert grade(dict(number, budget=None), f"\\boxed{{0}} {steps}\\boxed{{1250}}") is True  # no budget: as a whole
    assert distill_pool._opening("  one two\nthree   four five", 3) == "  one two\nthree"
    assert distill_pool._opening("**No.** The rest of it", 3) == "**No.**"  # marks count like words
    assert distill_pool._opening("one two", 8) == "one two" and distill_pool._opening("", 8) == ""


def test_direct_answers_of_every_type_are_read_by_the_parsers_of_the_direct_track(pool):
    folio = record_of(pool, "folio", gold="Uncertain")
    assert grade(folio, "Uncertain") and grade(folio, "**Uncertain**") and grade(folio, "Answer: Uncertain.")
    assert grade(folio, "True") is False and grade(folio, "True or Uncertain") is False
    assert grade(folio, "Unknown") is False
    choice = record_of(pool, "qasc", gold="G")
    assert grade(choice, "G") and grade(choice, "(G)") and grade(choice, "G. tides 7")
    assert grade(choice, "The answer is G.")
    assert grade(choice, "A") is False and grade(choice, "G or H") is False and grade(choice, "tides") is False
    five = record_of(pool, "aqua", gold="E")
    assert grade(five, "E") is True and grade(dict(five, gold="G"), "G") is False  # no seventh option to choose
    number = dict(record_of(pool, "gsm8k"), gold="1250")
    for answer in ("\\boxed{1250}", "$\\boxed{1250}$", "\\boxed{1,250}", "\\boxed{1{,}250}", "\\boxed{\\$1250.00}",
                   "\\boxed{1250 \\text{ jars}}", "\\boxed{1250 jars}", "The total is \\boxed{1250}."):  # fmt: skip
        assert grade(number, answer) is True, answer
    for answer in ("1250", "**1250**", "\\boxed{1251}", "\\boxed{}", "\\boxed{12 and 1250}", "The answer is 1250."):
        assert grade(number, answer) is False, answer
    alias = dict(record_of(pool, "trivia"), gold="Peak 7|Mount Peak 7")
    for answer in ("\\boxed{Peak 7}", "\\boxed{\\text{Mount Peak 7}}", "\\boxed{peak 7}", "\\boxed{the Peak 7 massif}"):
        assert grade(alias, answer) is True, answer
    for answer in ("Peak 7", "\\boxed{Peak 17}", "\\boxed{Peak 7 or Peak 8}", "\\boxed{Peak}",
                   "\\boxed{It is one of the many summits near Peak 7 in that region}"):  # fmt: skip
        assert grade(alias, answer) is False, answer


def test_plain_questions_and_records_of_legacy_format_are_read_leniently(pool):
    free = dict(record_of(pool, "gsm8k_free"), gold="16")
    assert grade(free, "8 bars make 1 kg, so the box holds **16 bars**.") is True
    assert grade(free, "The answer is 16.") is True and grade(free, "It is 18.") is False
    old = {"gold": "16", "check": "number"}  # a record of legacy has no kind
    assert grade(old, "The answer is 16.") is True and grade(old, "\\boxed{17}") is False
    assert grade({"gold": "Yes", "check": "label"}, "Yes. The mechanism explains it.") is True
    assert grade({"gold": "B", "check": "choice"}, "A walk-in wardrobe is large. **Answer: B**") is True
    assert grade({"gold": "Paris|City of Light", "check": "alias"}, "That would be the City of Light.") is True
    assert grade({"gold": None, "check": None}, "anything") is None and grade({"gold": "x"}, "x") is None
    assert gold_answer({"gold": "16", "check": "number"}) == "16" and gold_answer({"gold": None, "check": None}) is None
    assert gold_answer({"gold": "Paris|Lutetia", "check": "alias"}) == "Paris"


def test_a_function_is_graded_by_the_asserts_of_its_dataset(pool):
    record = record_of(pool, "mbpp")
    name = re.search(r"assert (add_\w+)\(", turn(record)).group(1)
    step = int(re.search(r"to add (\d+) to", turn(record)).group(1))
    right = f"def {name}(x):\n    return x + {step}"
    worked = (
        f"## Solution\n\n```python\n{right}\n```\n\nIt adds the step. For example:\n\n"
        f"```python\nprint({name}(1))\n```\n\nwhich prints\n\n```\n{step + 1}\n```\n"
    )
    assert grade(record, worked) is True  # the block that defines the function, not the last one
    assert grade(record, f"```python\n{right}\n\nif __name__ == '__main__':\n    assert {name}(1) == -1\n```") is True
    assert grade(record, f"```py\nprint('noise')\n{right}\n```") is True  # what the program prints does not count
    assert grade(record, right) is True  # a program without fences
    assert grade(record, f"```python\ndef {name}(x):\n    return x + {step + 1}\n```") is False
    assert grade(record, f"```python\ndef other(x):\n    return x + {step}\n```") is False
    assert grade(record, f"```python\ndef {name}(x):\n    return x +\n```") is False  # does not compile
    assert grade(record, f"```python\ndef {name}(x):\n    while True:\n        pass\n```") is False  # never returns
    assert grade(record, "I would add the step to the number.") is False and grade(record, "") is False
    assert grade(record, f"```javascript\nfunction {name}(x) {{ return x + {step}; }}\n```") is False
    for broken in ({}, {"tests": None}, {"tests": {"style": "assert", "cases": []}}):
        assert grade({"check": "code", "gold": right, **broken}, f"```python\n{right}\n```") is False  # never None


def test_a_name_from_the_standard_library_does_not_pass_for_a_definition():
    tests = {"style": "assert", "setup": "", "cases": ["assert lcm(4, 6) == 12", "assert lcm(2, 6) == 6"]}
    record = {"id": "lcm", "check": "code", "gold": "def lcm(x, y):\n    return 0", "tests": tests}
    assert grade(record, "```python\ndef nothing():\n    return None\n```") is False  # `math.lcm` is in scope there
    assert grade(record, "```python\nimport math\n\ndef lcm(x, y):\n    return x * y // math.gcd(x, y)\n```") is True
    assert grade(record, "```python\nfrom math import lcm\n```") is True
    assert distill_pool._called(["assert math.isclose(area(2), 12.56, rel_tol=0.01)", "assert len(f([1])) == 1"]) == {
        "area", "f",
    }  # fmt: skip


def test_a_program_is_graded_by_the_examples_of_its_dataset(pool):
    record = record_of(pool, "apps")
    right = "n = int(input())\nprint(2 * n)"
    assert grade(record, f"Read the number and double it.\n\n```python\n{right}\n```") is True
    guarded = "def main():\n    print(2 * int(input()))\n\nif __name__ == '__main__':\n    main()"
    assert grade(record, f"```python\n{guarded}\n```") is True
    both = f"First a helper:\n\n```python\nprint('demo')\n```\n\nThe program:\n\n```python\n{right}\n```"
    assert grade(record, both) is True  # the block that reads the input
    assert grade(record, "```python\nn = int(input())\nprint(3 * n)\n```") is False
    assert grade(record, "```python\nprint(2 * int(input()) / 0)\n```") is False
    assert grade(record, "Double the number.") is False


def test_tasks_whose_reference_solution_fails_are_left_out(hub, caplog):
    sizes = {"mbpp": 400, "apps": 400}
    unverified = distill_pool.build_pool(sizes, seed=0, verify_code=False)
    verified = distill_pool.build_pool(sizes, seed=0)
    kept = {turn(record) for record in verified}
    dropped = [record for record in unverified if turn(record) not in kept]
    assert len(verified) == len(unverified) - len(dropped) and kept < {turn(record) for record in unverified}
    assert {record["source"] for record in dropped} == {"apps", "mbpp"} and 2 <= len(dropped) <= 2 * len(WRONG)
    numbers = {int(re.search(r"(?:problem|train task) (\d+)\)", turn(record)).group(1)) for record in dropped}
    assert numbers <= set(WRONG)  # exactly the tasks whose reference solution is wrong
    assert all(grade(record, gold_answer(record)) is False for record in dropped)
    assert all(grade(record, gold_answer(record)) is True for record in verified[:20])
    apps = [record for record in verified if record["source"] == "apps"]
    hosts = Counter(re.search(r"problem (\d+)\)", turn(record)).group(1) for record in apps)
    # CodeChef and HackerRank, stdin only
    assert all(int(number) % 4 in {0, 1} and int(number) % 10 for number in hosts)


# --------------------------------------------------------------------------- reporting


def test_summary_counts_kinds_graders_golds_and_lengths(pool):
    summary = distill_pool.summarize(pool)
    assert summary["records"] == len(pool) and summary["kinds"] == {DIRECT: 454, FREE: 210}
    inside = Counter((record["split"], record["kind"]) for record in pool)
    assert summary["split_kinds"] == {
        split: {kind: inside[split, kind] for kind in (DIRECT, FREE)} for split in distill_pool.SPLITS
    }
    assert summary["splits"] == dict(Counter(record["split"] for record in pool))
    checks = Counter(str(record["check"] or "none") for record in pool)
    assert summary["checks"] == dict(checks)
    assert summary["budgets"] == {str(budget): count for budget, count in Counter(r["budget"] for r in pool).items()}
    assert set(summary["sources"]) == DIRECT_SOURCES | FREE_SOURCES
    for name, entry in summary["sources"].items():
        records = by_source(pool)[name]
        assert entry["records"] == SIZES[name] and entry["kind"] == records[0]["kind"]
        assert entry["dataset"] and entry["licence"]
        assert entry["splits"] == {split: sum(r["split"] == split for r in records) for split in distill_pool.SPLITS}
        golds = Counter(r["gold"] for r in records if r["check"] in {"label", "choice"})
        assert entry["golds"] == dict(golds) and sum(entry["domains"].values()) == SIZES[name]
        for split in distill_pool.SPLITS:  # what a split holds: the golds of closed answers, else the checks
            closed = {"label", "choice"}
            inside = [r for r in records if r["split"] == split]
            answers = Counter(r["gold"] if r["check"] in closed else str(r["check"] or "none") for r in inside)
            assert entry["split_answers"][split] == dict(answers) and list(answers) != []
        assert list(entry["split_answers"]) == list(distill_pool.SPLITS)
        assert ("depths" in entry) == (name == "proofwriter")
    assert list(summary["split_kinds"]) == list(distill_pool.SPLITS)
    # the table of labels by depth, for the source whose records carry one: labels and depths in order
    table = summary["sources"]["proofwriter"]["depths"]
    cells = Counter((record["gold"], str(record["depth"])) for record in by_source(pool)["proofwriter"])
    assert table == {gold: {depth: cells[gold, depth] for depth in "12345"} for gold in sorted(PROOF_LABELS)}
    assert list(table) == sorted(PROOF_LABELS) and all(list(row) == list("12345") for row in table.values())
    assert sum(sum(row.values()) for row in table.values()) == SIZES["proofwriter"]
    assert json.loads(json.dumps(summary)) == summary  # the summary is what its file holds
    for kind in (DIRECT, FREE):
        lengths = sorted(len(turn(record)) for record in pool if record["kind"] == kind)
        found = summary["characters"][kind]
        assert found["min"] == lengths[0] and found["max"] == lengths[-1]
        assert found["q25"] <= found["median"] <= found["q75"]
    assert distill_pool.summarize([]) == {
        "records": 0, "splits": {"train": 0, "val": 0, "test": 0}, "kinds": {}, "split_kinds": {}, "checks": {},
        "budgets": {}, "sources": {}, "characters": {}, "direct_train": {"records": 0, "characters": 0, "sources": {}},
        "evaluation_only": {},
    }  # fmt: skip


def test_summary_shows_what_a_pass_over_the_direct_training_records_is_made_of(pool):
    """The cost of a pass follows the characters of the user turns, what it teaches the records: both shares."""
    found = distill_pool.summarize(pool)["direct_train"]
    passed = [record for record in pool if record["kind"] == DIRECT and record["split"] == "train"]
    assert found["records"] == len(passed) and found["characters"] == sum(len(turn(record)) for record in passed)
    assert set(found["sources"]) == DIRECT_SOURCES
    for name, entry in found["sources"].items():
        records = [record for record in passed if record["source"] == name]
        characters = sum(len(turn(record)) for record in records)
        assert entry == {
            "records": len(records), "record_share": round(len(records) / found["records"], 4),
            "characters": characters, "character_share": round(characters / found["characters"], 4),
        }  # fmt: skip
    sizes = [entry["characters"] for entry in found["sources"].values()]
    assert sizes == sorted(sizes, reverse=True)  # the source that costs most comes first
    assert abs(sum(entry["character_share"] for entry in found["sources"].values()) - 1.0) < 0.001
    assert abs(sum(entry["record_share"] for entry in found["sources"].values()) - 1.0) < 0.001
    # a passage costs several times what a bare question costs, for the same one label
    per_label = {name: entry["character_share"] / entry["record_share"] for name, entry in found["sources"].items()}
    assert per_label["hotpot_passages"] > 2 * per_label["hotpot"]
    # held-out and free records are not part of the pass
    held = [record for record in pool if record["split"] != "train" or record["kind"] == FREE]
    assert distill_pool.summarize(held)["direct_train"] == {"records": 0, "characters": 0, "sources": {}}
