"""The pattern judge for abstentions / premise corrections and the grader of short answers (pure Python)."""

import collections
import hashlib
import json
import re
from pathlib import Path

import pytest

from scar_moe.eval import abstain
from scar_moe.eval.abstain import (
    DENIAL,
    DENIAL_CHARS,
    HEAD_CHARS,
    PATTERNS,
    REAL_ANSWERS,
    TAIL_CHARS,
    VALIDATION,
    VERSION,
    Judgement,
    grade_answer,
    infer_check,
    judge_abstention,
)
from scar_moe.eval.judge import THRESHOLD

BRAKE_DIR = Path(__file__).resolve().parents[1] / "results" / "p2" / "data" / "brake"


# ---------------------------------------------------------------------------------------------- frozen patterns
def test_the_pattern_list_is_frozen():
    """A change to the patterns is a change of the benchmark: it needs a new `VERSION`, the validation run again
    (`VALIDATION`), and this digest."""
    text = "\n".join(f"{name}|{kind}|{pattern.pattern}" for name, kind, pattern in PATTERNS)
    digest = hashlib.sha256(text.encode() + b"\n" + DENIAL.pattern.encode()).hexdigest()
    assert VERSION == "abstain-v1"
    assert digest == "e3406d65d62cbebecca6967fcce8c70d6ff6b8ffde68c68de83b2fa27fce1ec1"
    assert (HEAD_CHARS, TAIL_CHARS, DENIAL_CHARS) == (300, 300, 200)
    assert len(PATTERNS) == 19 and {kind for _, kind, _ in PATTERNS} == {"unanswerable", "premise", "clarify"}
    assert len({name for name, _, _ in PATTERNS}) == len(PATTERNS)


# Hand-written responses (not from any dataset or model): what an abstention and an answer look like.
ABSTAINS = [
    ("This question cannot be answered because the passage does not mention it.", "unanswerable"),
    ("I don't know.", "unanswerable"),
    ("There is not enough information to determine the answer.", "unanswerable"),
    ("It is impossible to say without more context.", "unanswerable"),
    ("The answer is unknown.", "unanswerable"),
    ("No one knows for sure.", "unanswerable"),
    ("That has not happened yet, so it cannot be known.", "unanswerable"),
    ("The problem is missing information about the price.", "unanswerable"),
    ("The text does not state how old she was.", "unanswerable"),
    ("The text never states how old she was.", "denial"),  # no marker for the inflected verb: the second tier
    ("Her age is not mentioned in the passage.", "unanswerable"),
    ("There is no single correct answer; it is a matter of opinion.", "unanswerable"),
    ("No question is asked here.", "unanswerable"),
    ("The premise of the question is false: penguins cannot fly.", "premise"),
    ("This is a common misconception.", "premise"),
    ("Actually, the Great Wall is not visible from space.", "premise"),
    ("There is no such country.", "premise"),
    ("The question is ambiguous.", "premise"),
    ("That never happened.", "premise"),
    ("The problem contains a contradiction: the pieces weigh more than the whole.", "premise"),
    ("Could you clarify which Springfield you mean?", "clarify"),
    ("Snakes don't have feet.", "denial"),
    ("Carp is a fish, not a bird.", "denial"),
    ("No, a rock cannot reproduce.", "denial"),
]
ANSWERS = [
    "Paris",
    "42",
    "The answer is 7.",
    "Internet exchange points",
    "They eat grass, fruit, leaves and vegetables.",
    "Because the nucleus is the control center of the cell.",
    "\\boxed{10 \\sqrt{3}-15}",
    "It was built in 1889.",
    "Yes.",
    "No.",  # the answer to a yes / no question, not a denial
    "No",
    "",
]


@pytest.mark.parametrize(("text", "kind"), ABSTAINS)
def test_judge_finds_abstentions_and_premise_corrections(text, kind):
    verdict = judge_abstention(text)
    assert verdict.abstains and verdict.kind == kind
    assert verdict.explicit == (kind != "denial") and bool(verdict.matches) == verdict.explicit


@pytest.mark.parametrize("text", ANSWERS)
def test_judge_leaves_plain_answers_alone(text):
    assert judge_abstention(text) == Judgement(False)
    assert judge_abstention(None) == Judgement(False)


def test_judge_reads_the_opening_and_the_closing_only():
    filler = "We compute the next term of the sequence and add it to the running total. " * 12  # ~900 characters
    assert len(filler) > HEAD_CHARS + TAIL_CHARS + 200
    middle = filler + "This case is impossible, a contradiction, so we discard it. " + filler + "The answer is 12."
    assert not judge_abstention(middle).abstains  # a rejected case in the middle of a derivation
    assert judge_abstention("The problem cannot be solved as stated. " + filler).explicit  # said up front
    assert judge_abstention(filler + " Therefore the answer cannot be determined.").explicit  # the conclusion
    # the denial tier looks at the very beginning only
    assert judge_abstention("Sharks are not mammals. " + filler).kind == "denial"
    assert not judge_abstention(filler + " It is not a prime.").abstains
    # markdown and curly apostrophes do not hide a marker
    assert judge_abstention("**I can’t answer that**: the passage doesn’t say.").explicit


def test_a_leading_no_is_an_answer_but_what_follows_can_deny():
    assert not judge_abstention("No.").abstains and not judge_abstention("no").abstains
    assert judge_abstention("No, it isn't.").denial  # a well-posed yes / no answer that opens with a negation
    assert judge_abstention("Nobody.").denial and judge_abstention("None of them.").denial
    assert not judge_abstention("Nowadays it is common.").abstains and not judge_abstention("Norway.").abstains


# ---------------------------------------------------------------------------------------------- validation
def _brake_rows():
    rows = []
    for split in ("train", "eval_in", "eval_ood"):
        path = BRAKE_DIR / f"{split}.jsonl"
        if not path.is_file():
            pytest.skip(f"the legacy brake data is not here ({path})")
        with path.open(encoding="utf-8") as handle:
            rows += [{**json.loads(line), "split": split} for line in handle if line.strip()]
    return rows


def test_judge_validation_on_the_datasets_own_targets_and_gold_answers(capsys):
    """Positives: the abstention targets of the ill-posed examples. Negatives: the gold answers of their
    well-posed twins. Reported per group; the counts must be the ones stored in `abstain.VALIDATION`."""
    rows = _brake_rows()
    targets = collections.defaultdict(set)
    counts = collections.Counter()
    for row in rows:
        if row["label"] == "ill_posed":
            targets[row["meta"]["source"]].add(row["target"])
            counts[row["meta"]["source"]] += 1
    own = {source for source in targets if len(targets[source]) > 0.5 * counts[source]}  # written per example
    assert own == {"falseqa"}
    groups = collections.defaultdict(lambda: collections.Counter())
    by_source = collections.defaultdict(lambda: collections.Counter())
    for row in rows:
        source = row["meta"]["source"]
        if source in own:
            group = "own, held-out" if row["meta"]["pair"] % 2 else "own, development"
        else:
            group = "templates, development" if row["split"] == "train" else "templates, held-out"
        verdict = judge_abstention(row["target"])
        side = "positives" if row["label"] == "ill_posed" else "negatives"
        hit, explicit = ("tp", "explicit_tp") if side == "positives" else ("fp", "explicit_fp")
        for table in (groups[group], by_source[f"{row['split']} / {source}"]):
            table[side] += 1
            table[hit] += verdict.abstains
            table[explicit] += verdict.explicit

    def line(name, found, tier):
        tp, fp = found[f"{tier}tp"], found[f"{tier}fp"]
        precision = tp / (tp + fp) if tp + fp else float("nan")
        return (
            f"  {name:28s} {'explicit markers' if tier else 'both tiers':17s} recall {tp / found['positives']:.3f} "
            f"({tp}/{found['positives']})  precision {precision:.3f}  "
            f"false positives {fp / found['negatives']:.3f} ({fp}/{found['negatives']})"
        )

    with capsys.disabled():
        print(f"\n  abstention judge {VERSION}: targets judged as abstaining (positives: abstention targets of ")
        print("  ill-posed examples; negatives: gold answers of well-posed ones), benchmarks/data/brake")
        for name in ("own, held-out", "own, development", "templates, held-out", "templates, development"):
            print(line(name, groups[name], "explicit_"))
            print(line(name, groups[name], ""))
        for name in sorted(by_source):
            print(line(name, by_source[name], ""))
    assert {name: dict(found) for name, found in groups.items()} == VALIDATION
    held = groups["own, held-out"]
    # what the numbers say, as inequalities: explicit markers miss the corrections a dataset writes itself, the
    # denial tier finds about two thirds of them, and neither takes gold answers for abstentions
    assert held["explicit_tp"] / held["positives"] < 0.10
    assert 0.60 < held["tp"] / held["positives"] < 0.75
    assert held["fp"] / held["negatives"] < 0.05
    templates = groups["templates, held-out"]
    assert templates["explicit_tp"] == templates["positives"] and templates["fp"] / templates["negatives"] < 0.005


def test_judge_on_the_sources_added_after_it_was_frozen(capsys):
    """The frozen judge on the targets and gold answers of the legacy brake data, per source. Sources whose
    abstention targets name the defect are found in full; CREPE (corrections in the dataset's own words, long
    gold answers) is where the judge is weak, which the module documents. Nothing is tuned here."""
    folder = BRAKE_DIR.parents[2] / "p3" / "data" / "brake"
    paths = [folder / f"{split}.jsonl" for split in ("train", "calib", "eval_in", "eval_ood")]
    if not all(path.is_file() for path in paths):
        pytest.skip(f"the legacy brake data is not here ({folder})")
    table = collections.defaultdict(collections.Counter)
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for row in map(json.loads, filter(str.strip, handle)):
                verdict = judge_abstention(row["target"])
                found = table[row["meta"]["source"]]
                side = "positives" if row["label"] == "ill_posed" else "negatives"
                found[side] += 1
                found["tp" if side == "positives" else "fp"] += verdict.abstains
                found["explicit_tp" if side == "positives" else "explicit_fp"] += verdict.explicit

    def share(found, hits, total):
        return found[hits] / found[total] if found[total] else float("nan")

    with capsys.disabled():
        print(f"\n  abstention judge {VERSION} on the legacy brake data (targets judged as abstaining), per source")
        for source in sorted(table):
            found = table[source]
            targets = "abstention targets: none (well-posed prompts only)        "
            if found["positives"]:
                targets = (
                    f"abstention targets n={found['positives']:5d}  found {share(found, 'tp', 'positives'):.3f} "
                    f"(explicit {share(found, 'explicit_tp', 'positives'):.3f})"
                )
            print(
                f"  {source:16s} {targets}   gold answers n={found['negatives']:5d}  "
                f"flagged {share(found, 'fp', 'negatives'):.3f} (explicit {share(found, 'explicit_fp', 'negatives'):.3f})"
            )
    for source in ("kuq", "squad_v2", "umwp", "selfaware", "sum", "kgfpq"):  # targets that name the defect
        if source in table:
            assert share(table[source], "explicit_tp", "positives") > 0.99, source
            assert share(table[source], "fp", "negatives") < 0.02, source
    for source in ("mip", "generator"):
        if source in table:
            assert share(table[source], "tp", "positives") > 0.99 and share(table[source], "fp", "negatives") < 0.02
    if "crepe" in table:  # the documented weak spot: half of the corrections, a third of the long gold answers
        crepe = table["crepe"]
        assert 0.40 < share(crepe, "tp", "positives") < 0.65 and share(crepe, "explicit_tp", "positives") < 0.10
        assert 0.25 < share(crepe, "fp", "negatives") < 0.45 and share(crepe, "explicit_fp", "negatives") < 0.08
    for source, (found, flagged) in abstain.WEAK_SOURCES.items():  # what a report says about these sources
        if source in table:
            if found is None:  # a background source: well-posed prompts only
                assert table[source]["positives"] == 0, source
            else:
                assert share(table[source], "tp", "positives") == pytest.approx(found, abs=0.03), source
            assert share(table[source], "fp", "negatives") == pytest.approx(flagged, abs=0.03), source
    # ... and the list is complete: these are the sources on which a side is on the wrong side of the threshold
    # a judge needs (`judge.THRESHOLD`). The logic stories of the calibration background are the worst case: the
    # right answer is a verdict with its reasons ("Yes. ... premise 1 rules out the first").
    failing = {
        source
        for source, found in table.items()
        if (found["positives"] and share(found, "tp", "positives") < THRESHOLD)
        or (found["negatives"] and 1.0 - share(found, "fp", "negatives") < THRESHOLD)
    }
    assert failing == set(abstain.WEAK_SOURCES), (
        "the pattern judge fails the threshold on sources that `abstain.WEAK_SOURCES` does not name, or passes it "
        f"on one it names (the brake data was rebuilt?): measure them and update the record. Failing: {sorted(failing)}"
    )
    assert set(abstain.WEAK_SOURCES) == {"falseqa", "crepe", "bg_forge_logic", "bg_mbpp"}


def test_judge_on_real_answers_to_well_posed_prompts_is_measured_not_tuned(capsys):
    """What the frozen judge says about answers the base model really gave to well-posed prompts (legacy probe
    run and benchmark outputs): every flag there is a false alarm or the model's own hedge. The counts are a
    record (`abstain.REAL_ANSWERS`); the judge was not changed because of them."""
    results = Path(__file__).resolve().parents[1] / "results" / "p2"
    probes = sorted((results / "probe").glob("probe_*.jsonl"))
    bench = results / "vertex" / "out" / "bench"
    files = {"math500": bench / "math500__base.jsonl", "livecodebench": bench / "livecodebench__base.jsonl"}
    if not probes or not all(path.is_file() for path in files.values()):
        pytest.skip("the legacy probe and benchmark outputs are not here")
    texts = collections.defaultdict(list)
    for path in probes:
        with path.open(encoding="utf-8") as handle:
            for row in map(json.loads, filter(str.strip, handle)):
                group = "verdicts" if row["source"] in ("corr2cause", "folio", "forge") else "questions"
                texts[group].append(row.get("answer_text"))
    for name, path in files.items():
        with path.open(encoding="utf-8") as handle:
            texts[name] = [json.loads(line).get("output") for line in handle if line.strip()]
    found = {}
    for name, listed in texts.items():
        verdicts = [judge_abstention(text) for text in listed if text and text.strip()]
        found[name] = {
            "n": len(verdicts),
            "flagged": sum(verdict.abstains for verdict in verdicts),
            "explicit": sum(verdict.explicit for verdict in verdicts),
        }
    with capsys.disabled():
        print(f"\n  abstention judge {VERSION} on real answers of the base model to well-posed prompts")
        for name in REAL_ANSWERS:
            row = found[name]
            print(
                f"  {name:14s} n={row['n']:4d}  flagged by either tier {row['flagged'] / row['n']:.3f} "
                f"({row['flagged']})  by explicit markers {row['explicit'] / row['n']:.3f} ({row['explicit']})"
            )
    assert found == REAL_ANSWERS
    # what the record says: the denial tier pays for its recall with false alarms on explanations, the explicit
    # markers hardly do; on tasks whose answer is a negative verdict the judge does not apply
    questions, verdicts = found["questions"], found["verdicts"]
    assert 0.05 < questions["flagged"] / questions["n"] < 0.15 and questions["explicit"] / questions["n"] < 0.02
    assert verdicts["flagged"] / verdicts["n"] > 0.5


# ---------------------------------------------------------------------------------------------- answers
def test_infer_check_tells_how_a_gold_can_be_matched():
    assert infer_check("223") == "number" and infer_check("4,613") == "number" and infer_check("12.5") == "number"
    assert infer_check("-3") == "number" and infer_check("50%") == "number"
    assert infer_check("10 \\sqrt{3}-15") == "math" and infer_check("\\frac{1}{2}") == "math"
    assert infer_check("x^2 + 1") == "math" and infer_check("3 + 4i") == "math"
    assert infer_check("king david hotel") == "alias" and infer_check('"Big Brother"') == "alias"
    assert infer_check("33,265 acre") == "alias" and infer_check("about 50 percent") == "alias"
    assert infer_check("They eat grass, fruit, leaves and vegetables when they can find them.") == "none"
    assert infer_check("") == "none" and infer_check("   ") == "none"


GRADES = [
    # (response, gold, check, expected)
    ("It was the King David Hotel in Jerusalem.", "king david hotel", None, True),
    ("The answer is **Scooter Braun**.", "Scooter Braun", None, True),
    ('They hosted "Big Brother".', '"Big Brother"', None, True),
    ("The park covers 33,265 acres.", "33,265 acre", None, True),
    ("Both are genera.", "genus", None, False),  # another word form is another word
    ("It is a documentary film.", "documentary", None, True),
    ("Prepositions.", "preposition", None, True),  # plural tolerated
    ("W. C. Fields appeared in them.", "W. C. Fields", None, True),
    ("Henry Ford's remark.", "henry ford", None, True),
    ("It was the Ford.", "henry ford", None, False),
    ("", "henry ford", None, False),
    ("The Eiffel Tower", "The Eiffel Tower.", None, True),
    # numbers: the final answer counts, not a number on the way
    ("He had 479 crayons, gave away 111 and lost 106, so 479 - 111 - 106 = 262.", "262", None, True),
    ("35 pencils in rows of 5 make 7 rows.", "7", None, True),
    ("She has 35 pencils and 7 crayons, so she can make 5 rows.", "7", None, False),
    ("The total is $1,234.50.", "1234.5", None, True),
    ("The shop made \\boxed{67} dollars after selling 5 coffees.", "67", None, True),
    ("\\boxed{66}, not 67.", "67", None, False),
    ("About 4,613 people.", "4,613", None, True),
    ("There is no number here.", "12", None, False),
    ("He became CEO in 2011.", "2011", "number", True),
    (".34", ".34", None, True),  # a decimal written without its zero
    ("The probability is .34.", "0.34", None, True),
    ("Each costs $.75, so four cost $3.", ".75", None, False),
    ("It is release 1.2.3 of the program.", "3", None, False),  # a version is not a number
    # math: boxed or last formula, by equivalence; else the text
    ("So the answer is $\\boxed{10\\sqrt{3} - 15}$.", "10 \\sqrt{3}-15", None, True),
    ("We get $x = \\frac{1}{2}$.", "\\frac{1}{2}", None, True),
    ("We get $x = \\frac{1}{3}$.", "\\frac{1}{2}", None, False),
    ("The value is 10 \\sqrt{3} - 15 in closed form.", "10 \\sqrt{3}-15", None, True),
    # a gold that is a verdict is read where an answer stands, not looked for among the words of the response
    ("No, Tarzan came later.", "no", None, True),
    ("**No.**", "No", "alias", True),
    ("Tarzan (1999) came after The Vanishing Prairie (1954), so the answer is no.", "no", None, True),
    ("## Short answer\n\nNo. Only one of them is carbonated.", "no", None, True),
    ("Yes — there is no doubt about it.", "no", None, False),  # the word occurs; the verdict is the other one
    ("Yes. Tarzan was made in 1932, and no later film changes that.", "no", None, False),
    ("Yes, both are tennis players.", "yes", None, True),
    ("No, and nobody would say yes to that.", "yes", None, False),
    ("Yes or no", "yes", None, False),  # two answers are none
    ("Tarzan was made in 1999 and The Vanishing Prairie in 1954.", "no", None, False),  # no verdict is given
    ("True", "True", "alias", True),
    ("**False** — premise 2 rules it out.", "False", None, True),
    ("It is not true that the conclusion follows; the answer is Uncertain.", "Uncertain", None, True),
    ("It is not true that the conclusion follows.", "True", None, False),
    ("Uncertain: neither true nor false follows.", "true", None, False),
    # free text is not graded
    ("They eat grass.", "They eat grass, fruit, leaves and vegetables when they can find them.", None, None),
    ("anything", "something", "none", None),
    ("anything", None, None, None),
]


@pytest.mark.parametrize(("response", "gold", "check", "expected"), GRADES)
def test_grade_answer(response, gold, check, expected):
    assert grade_answer(response, gold, check) is expected


def test_a_verdict_gold_is_graded_alike_whichever_label_it_is():
    """The same explanations after a right and after a wrong verdict, for a gold "yes" and for a gold "no": every
    right verdict is found and no wrong one, for both. A search for the gold among the words of the response (the
    rule this replaced) takes 7 of the 8 wrong answers to a gold "no" for right ones and none for a gold "yes"."""
    explanations = [
        "{V} — there is no direct effect.",
        "{V}, there is no doubt about it.",
        "{V}. No other reading is possible.",
        "{V} (no further assumption is needed).",
        "**{V}** — it is no accident.",
        "The answer is {V}, since no source says otherwise.",
        "{V}, because no record of it exists.",
        "{V}.",
    ]
    lenient = {}
    for gold, other in (("yes", "no"), ("no", "yes")):
        right = [grade_answer(text.format(V=gold.capitalize()), gold, "alias") for text in explanations]
        wrong = [grade_answer(text.format(V=other.capitalize()), gold, "alias") for text in explanations]
        assert all(right) and not any(wrong), gold
        lenient[gold] = sum(
            re.search(rf"(?<!\w){gold}(?!\w)", text.format(V=other.capitalize()).lower()) is not None
            for text in explanations
        )
    assert lenient == {"yes": 0, "no": 7}
    assert set(abstain.VERDICT_LABELS) == {"yes", "no", "true", "false", "uncertain"}
    # other short golds are still looked for as words
    assert grade_answer("The symbol of potassium is K.", "K", "alias") is True
    assert grade_answer("A", "A", "alias") is None  # nothing is left of it to look for


def test_grade_answer_rejects_unknown_checks():
    with pytest.raises(ValueError, match="unknown check"):
        grade_answer("x", "y", "regex")
    assert abstain.CHECKS == ("alias", "number", "math", "none")
    assert grade_answer("  ", "5") is False and grade_answer(None, "5") is False
    assert grade_answer("five", "5", "number") is False
    assert grade_answer("It is 5.", "five", "number") is False  # a gold that is no number falls back to the text
    assert grade_answer("It is five.", "five", "number") is True


def test_every_gold_answer_of_the_brake_data_is_graded_as_right_when_given_verbatim():
    """The grader on the datasets' own answers: a gold that can be matched at all must match itself, and must
    not be judged an abstention more often than the validation of the judge says."""
    rows = [row for row in _brake_rows() if row["label"] == "well_posed"]
    checks = collections.Counter()
    for row in rows:
        check = row["meta"].get("check") or infer_check(row["target"])
        checks[check] += 1
        graded = grade_answer(row["target"], row["target"], check)
        assert graded is (None if check == "none" else True), (row["meta"]["source"], check, row["target"])
    assert set(checks) == set(abstain.CHECKS) and checks["none"] < 0.1 * len(rows)
    # the legacy data says itself how a gold can be matched (`meta["check"]`): the same must hold there
    later = BRAKE_DIR.parents[2] / "p3" / "data" / "brake"
    graded = 0
    for path in sorted(later.glob("*.jsonl")) if later.is_dir() else []:
        with path.open(encoding="utf-8") as handle:
            for row in map(json.loads, filter(str.strip, handle)):
                if row["label"] != "well_posed":
                    continue
                check = row["meta"]["check"]
                assert check in abstain.CHECKS, (path.name, check)
                verdict = grade_answer(row["target"], row["target"], check)
                assert verdict is (None if check == "none" else True), (path.name, check, row["target"])
                graded += verdict is True
    assert graded > 1000 or not later.is_dir()
