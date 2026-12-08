"""The task of the causal organ (legacy): Corr2Cause, with gold labels and an untouched test split.

`load_causal_prompts` returns `direct` records in the format of `distill_pool.build_pool` (`id`, `source`,
`split`, `messages`, `gold`, `check`, `kind`, `budget`, `domain`, `labels`), with ids that start with
`causal-`, plus `form` and `variables` for breakdowns, in the splits `train`, `val`, `test` and the two
evaluation-only splits of `PERTURBED`. The user turn is the premise and the hypothesis of the
dataset, the question "Is the hypothesis necessarily true given the premise?" and the Yes / No instruction of
the direct-answer track; `gold_answer(record)` is the answer text of the gold label and `grade` checks one.

Why Corr2Cause (`causal-nlp/corr2cause`, also reachable as `causalnlp/corr2cause`; MIT, stated in
`causalNLP/corr2cause`, the Hub card is empty). A premise lists the correlations and conditional
independences among two to six variables and a hypothesis makes a causal claim; the label says whether the
claim holds in every causal graph that fits the premise. The organ of legacy was trained on tasks that the
base model already solves; this one was left out of the teacher runs of legacy because the base model did
not finish reasoning about it (5 of 31 prompts within 1,536 tokens, all five with the gold "No"). Whether
the base model solves it when answering directly is measured by the pilot, on the `test` split below.

What the data looks like (revision 42ba12c7, read on 2026-12-07):

| split      | rows    | positive | variables | distinct premises |
|------------|---------|----------|-----------|-------------------|
| train      | 205,734 | 18.5%    | 4 to 6    | 2,338             |
| validation | 1,076   | 12.9%    | 2 to 6    | 22                |
| test       | 1,162   | 15.5%    | 2 to 6    | 21                |

- No premise of the test split occurs in train. Three premises of the validation split also occur in test:
  their validation rows are not used. Two occur in train: their training rows are not used.
- The variables are named in causal order, so a hypothesis in which a later letter causes an earlier one is
  never true: the `child` template and the backward half of the two indirect-cause templates, a quarter of
  all rows, are all labelled 0. Balancing the labels over the whole set would therefore let "No" be read off
  the letters. Here the labels are balanced inside every hypothesis form (the template and the order of its
  two letters); forms without a positive example drop out, which leaves `parent`, `non-parent ancestor`,
  `non-child descendant`, `has_collider` and `has_confounder`.
- Large systems hold more positive rows (23% of the six-variable rows of the test split, 11% of the
  five-variable ones, 2% of the smaller ones), so the labels are also balanced inside every number of
  variables of a form: neither the form nor the size of a problem says anything about its label.
- The training split has no problem with fewer than four variables and 96% of its rows have six. Inside a
  form the numbers of variables are taken in equal parts as far as they reach, which gives a training
  split with 24% five-variable problems where the test split has 32%.
- The training file is ordered: the collider and confounder hypotheses are in its second half. The whole
  split is read (about 400 MB, one to four minutes); a read that is cut short is reported, because it would
  change the mix of forms.

Splits: `test` is the dataset's own test split and is never used for anything else (358 records can be
balanced as described: 179 of its 180 positive rows and as many negative ones of the same form and size);
`val` comes from its validation split (252 records can be balanced, 240 are taken by default); `train` from
its train split, in equal numbers per form as far as the forms reach, without the premises of the other two
splits. With the defaults that is 8,002 training records out of the 67,796 that can be balanced this way;
`n` sets the size.

What chance is. Always answering "No" is right for 982 of the 1,162 rows of the dataset's test split and
for half of the `test` records here, like any other rule that looks at the form or the size. But the task
has a shortcut that needs no causal reasoning: `surface_baseline` fits a linear model on counted features of
the premise (whether the two variables of the hypothesis correlate, how many independence statements name
them, where they stand in the list of variables, per form) and reaches 85.2% on `test` after fitting on
`train`. Reading off which variables are adjacent goes that far; only what a system scores above it shows
that the directions were worked out, so every report of the organ prints that number next to its own.

Perturbed test sets (`PERTURBED`). The dataset publishes its test split twice more: with the hypotheses
reworded ("A directly affects B", "Some variable(s) cause(s) both A and B") and with the variables renamed
(Z, Y, X ... for A, B, C ...). Both hold the 21 premises of the test split and nothing of train. The records
of `test` are returned again in these two wordings as `test_paraphrased` and `test_renamed`: the same
problems with the same golds, so label-balanced in the same way, each naming the `test` record it rewords
(`original`). They are for evaluation only and are not counted in `n`. The counted features do not depend
on the wording of a hypothesis or on the names of the variables, so the surface baseline answers a reworded
problem as it answers the original: what a system loses on these splits is reading, not the shortcut.

Offline, and whenever the training split cannot be read, the causal stories of this project's generator
stand in (source `forge`), so that the code paths can be tested; that data is not the task described above.

Never used, by rule (`_benchmarks.FORBIDDEN`): CLadder, which is the out-of-distribution benchmark of this
organ, any copy or derivative of it, TruthfulQA, MATH / MATH-500 and LiveCodeBench. Corr2Cause is by the
authors of CLadder but shares no item and no format with it. The sources of legacy (COPA, e-CARE,
HeadlineCause, IfQA) are no longer read: the base model answers them correctly 82 to 99% of the time.
"""

from __future__ import annotations

import logging
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from . import _hub
from ._benchmarks import forbidden_dataset, is_benchmark_item
from ._common import derive_rng, text_key
from .distill_pool import DIRECT, YES_NO, _direct, _forge_item, _quantiles, gold_answer, grade
from .forge import generate_triplets

logger = logging.getLogger(__name__)

Record = dict[str, Any]
Row = Mapping[str, Any]

__all__ = [
    "PERTURBED", "SPLITS", "SurfaceModel", "causal_sources", "gold_answer", "grade", "load_causal_prompts",
    "summarize", "surface_baseline", "surface_features", "surface_model",
]  # fmt: skip

SPLITS: tuple[str, str, str] = ("train", "val", "test")
CORR2CAUSE = "corr2cause"
FORGE = "forge"
#: Seconds allowed for reading one split; the training split is a 400 MB file.
DEFAULT_TIMEOUT = 600.0
#: The generator runs with seed `FORGE_SEED + seed` when it stands in for the dataset.
FORGE_SEED = 20_000
QUESTION = "Is the hypothesis necessarily true given the premise?"

_REPO = "causal-nlp/corr2cause"
_LICENCE = "MIT (causalNLP/corr2cause)"
_FORGE_DATASET = "scar_moe.data.forge (causal family)"
_FORGE_LICENCE = "generated by this project"
#: The dataset's split behind each split returned here, with the number of rows of a complete read.
_PARTS: dict[str, tuple[str, int]] = {"train": ("train", 205_734), "val": ("validation", 1076), "test": ("test", 1162)}
_MIN_CHARS = 20
_MARKER = "\nHypothesis:"
_LETTER = re.compile(r"\b([A-Z])\b")
_PAIRED = ("has_collider", "has_confounder")
#: The perturbed test sets of the dataset: evaluation-only splits, read from files of the revision above.
_FILES = f"https://huggingface.co/datasets/{_REPO}/resolve/42ba12c769e11ff6427c9f52d7db58e3f9bf3e53"
_PARAPHRASED, _RENAMED = "test_paraphrased", "test_renamed"
PERTURBED: tuple[str, str] = (_PARAPHRASED, _RENAMED)
_PERTURBED_FILES: dict[str, tuple[str, int]] = {
    _PARAPHRASED: (f"{_FILES}/perturbation_by_paraphrasing_test.csv", 2246),
    _RENAMED: (f"{_FILES}/perturbation_by_refactorization_test.csv", 2246),
}
_RELATION = re.compile(r"causal_relation=([A-Za-z_-]+?)__")
#: What the surface baseline counts in a premise.
_CORRELATES = re.compile(r"\b([A-Z]) correlates with ([A-Z])\b")
_INDEPENDENT = re.compile(r"\b([A-Z]) is independent of ([A-Z])\b")
_GIVEN = re.compile(r"\b([A-Z]) and ([A-Z]) are independent given\b")
_SIZES = (2, 3, 4, 5, 6)

if forbidden_dataset(_REPO):  # pragma: no cover - a guard against editing the name above into a benchmark
    raise ValueError(f"{_REPO} must not be read for the causal organ")


@dataclass(frozen=True)
class _Problem:
    """A row of the dataset: its text, the premise that groups it, its label, form and number of variables."""

    text: str
    premise: str
    gold: str
    form: str
    variables: int


class _Excluded:
    """Prompts that must not be returned: the caller's, by text or by premise."""

    def __init__(self, prompts: Iterable[str] | None) -> None:
        self.keys: set[str] = set()
        self.premises: set[str] = set()
        for prompt in [prompts] if isinstance(prompts, str) else prompts or ():
            text = str(prompt)
            for separator in ("\n\n", "\n"):  # without the closing instruction, however it was appended
                head, _, _ = text.rpartition(separator)
                self.keys.add(text_key(head))
            self.keys.add(text_key(text))
            premise, marker, _ = text.partition(_MARKER)
            if marker:
                self.premises.add(text_key(premise))
        self.keys.discard("")

    def holds(self, problem: _Problem) -> bool:
        return text_key(problem.text) in self.keys or text_key(problem.premise) in self.premises


def _parse(row: Row) -> _Problem | None:
    """A problem, or None for a row without a hypothesis, a label or a known direction."""
    text = str(row.get("input") or "").strip()
    premise, marker, hypothesis = text.partition(_MARKER)
    label, template = str(row.get("label")).strip(), " ".join(str(row.get("template") or "").split())
    letters = _LETTER.findall(hypothesis)
    if not marker or label not in {"0", "1"} or not template or len(letters) < 2:
        return None
    if template in _PAIRED:
        form = template
    else:  # the same wording covers both directions; only one of them can be true (see the module text)
        form = f"{template}, {'forward' if letters[0] < letters[-1] else 'backward'}"
    try:
        variables = int(row.get("num_variables") or 0)
    except (TypeError, ValueError):
        variables = 0
    return _Problem(text, premise.strip(), YES_NO[0] if label == "1" else YES_NO[1], form, variables)


def _shares(capacity: Mapping[Any, int], count: int) -> dict[Any, int]:
    """`count` divided over the keys as evenly as their capacities reach (the smallest capacities first)."""
    shares: dict[Any, int] = {}
    left = min(max(count, 0), sum(capacity.values()))
    for rank, key in enumerate(sorted(capacity, key=lambda key: (capacity[key], str(key)))):
        shares[key] = min(capacity[key], left // (len(capacity) - rank))
        left -= shares[key]
    return shares


def _balanced(problems: Sequence[_Problem], count: int, rng: random.Random) -> list[_Problem]:
    """Up to `count` problems with as many Yes as No inside every cell (a form and a number of variables).

    The forms get equal parts as far as they reach, and inside a form so do the numbers of variables.
    """
    cells: dict[str, dict[int, dict[str, list[_Problem]]]] = {}
    for problem in problems:
        sizes = cells.setdefault(problem.form, {})
        sizes.setdefault(problem.variables, {label: [] for label in YES_NO})[problem.gold].append(problem)
    pairs = {
        form: {size: min(len(found[label]) for label in YES_NO) for size, found in sizes.items()}
        for form, sizes in cells.items()
    }
    forms = {form: sum(sizes.values()) for form, sizes in pairs.items() if sum(sizes.values())}
    chosen: list[_Problem] = []
    for form, share in _shares(forms, max(count, 0) // 2).items():
        for size, take in _shares(pairs[form], share).items():
            for label in YES_NO:
                chosen += rng.sample(cells[form][size][label], take)
    rng.shuffle(chosen)
    return chosen


def _cut(train: Sequence[_Problem], count: int, rng: random.Random) -> tuple[list[_Problem], list[_Problem]]:
    """`(held, rest)`: whole premises of `train`, in random order, until `count` of their problems balance."""
    by_premise: dict[str, list[_Problem]] = {}
    for problem in train:
        by_premise.setdefault(problem.premise, []).append(problem)
    premises = sorted(by_premise)
    rng.shuffle(premises)
    tally: dict[tuple[str, int], Counter[str]] = {}  # per cell of `_balanced`
    held: list[_Problem] = []
    picked: set[str] = set()
    for premise in premises[: max(len(premises) - 1, 0)]:  # the training split keeps at least one premise
        if 2 * sum(min(counts[label] for label in YES_NO) for counts in tally.values()) >= count:
            break
        picked.add(premise)
        held += by_premise[premise]
        for problem in by_premise[premise]:
            tally.setdefault((problem.form, problem.variables), Counter())[problem.gold] += 1
    return held, [problem for problem in train if problem.premise not in picked]


def _generated(count: int, seed: int, turn_limit: int, excluded: _Excluded) -> list[_Problem]:
    """Causal stories of the generator with a Yes / No verdict: the stand-in when the dataset is out of reach."""
    problems, seen = [], set()
    for triplet in generate_triplets(4 * count + 64, FORGE_SEED + seed, ("causal",)):
        item = _forge_item(triplet)
        if item is None or item.check != "label" or text_key(item.question) in seen:
            continue
        problem = _Problem(item.question, item.question, str(item.gold), str(triplet.meta.get("template")), 0)
        if len(problem.text) <= turn_limit and not excluded.holds(problem):
            seen.add(text_key(item.question))
            problems.append(problem)
    return problems


def _canonical(text: str) -> str:
    """`text` with its variables renamed A, B, C ... in the order in which the premise first names them."""
    names: dict[str, str] = {}
    for name in _LETTER.findall(text):
        names.setdefault(name, chr(ord("A") + len(names)))
    return _LETTER.sub(lambda match: names[match.group(1)], text)


def _wording(premise: str, template: str, hypothesis: str) -> tuple[str, str, tuple[str, ...]]:
    """What identifies a problem whatever the wording of its hypothesis: premise, template and variables."""
    return text_key(premise), template, tuple(_LETTER.findall(hypothesis))


def _perturbed(
    split: str, originals: Sequence[_Problem], timeout: float, room: int, excluded: _Excluded
) -> dict[int, str]:
    """`position in originals -> text` of the problems that the perturbed test set `split` holds in its wording."""
    address, expected = _PERTURBED_FILES[split]
    by_text = {text_key(problem.text): position for position, problem in enumerate(originals)}
    by_wording = {}
    for position, problem in enumerate(originals):
        premise, _, hypothesis = problem.text.partition(_MARKER)
        by_wording[_wording(premise, problem.form.split(",")[0], hypothesis)] = position

    def match(row: Row) -> tuple[int, str] | None:
        text = str(row.get("input") or "").strip()
        premise, marker, hypothesis = text.partition(_MARKER)
        if not marker or not _MIN_CHARS <= len(text) <= room:
            return None
        relation = _RELATION.search(str(row.get("id") or ""))
        if relation:  # the paraphrased set names the template of every row in its id
            name = relation.group(1)
            template = name if name.startswith("has_") else name.replace("_", " ")
            position = by_wording.get(_wording(premise, template, hypothesis))
        else:  # the renamed set keeps the wording: with the first names back it is the original text
            position = by_text.get(text_key(_canonical(text)))
        if position is None or excluded.holds(_Problem(text, premise.strip(), "", "", 0)):
            return None
        return position, text

    try:
        found = _hub.stream_rows(address, None, "train", expected + 100, transform=match, timeout=timeout)
    except Exception as error:  # noqa: BLE001 - an evaluation split that cannot be read is left out
        reason = str(error) if isinstance(error, _hub.HubUnavailable) else repr(error)
        logger.warning("corr2cause %s cannot be read and is left out: %s", split, reason)
        return {}
    texts: dict[int, str] = {}
    for position, text in found:
        texts.setdefault(position, text)  # the files hold some problems twice
    if len(texts) < len(originals):
        logger.warning("corr2cause %s holds %d of the %d problems of test", split, len(texts), len(originals))
    return texts


def causal_sources() -> dict[str, dict[str, Any]]:
    """Dataset and licence behind every `source` a record can have."""
    return {
        CORR2CAUSE: {"dataset": _REPO, "licence": _LICENCE},
        FORGE: {"dataset": _FORGE_DATASET, "licence": _FORGE_LICENCE},
    }


def _turn(problem: _Problem, source: str) -> str:
    """The user turn: the problem, the question (the generator's stories ask their own) and the instruction."""
    asked = f"{problem.text}\n{QUESTION}" if source == CORR2CAUSE else problem.text
    return _direct().with_instruction(asked, "yes_no")


def load_causal_prompts(
    n: int = 8600,
    seed: int = 0,
    exclude_prompts: Iterable[str] | None = None,
    val: int = 240,
    test: int = 360,
    max_chars: int = 2400,
    timeout: float = DEFAULT_TIMEOUT,
    *,
    perturbed: bool = True,
) -> list[Record]:
    """`n` problems of the causal task as direct records with `train` / `val` / `test` splits.

    Every record is `{"id": "causal-<source>-<number>", "source", "split", "messages": [one user turn],
    "gold": "Yes" | "No", "check": "label", "labels": ["Yes", "No"], "kind": "direct", "budget", "domain":
    "causal", "form", "variables"}`. `test` records come from the test split of the dataset and `val` records
    from its validation split, as many as can be balanced (358 and 252 at the default length limit); the
    rest of the `n` are training records. In every split, half of the golds are Yes inside every hypothesis
    form and number of variables. No premise occurs in two splits. User turns hold at most `max_chars`
    characters.

    With `perturbed`, the records of `test` follow once more in each wording of the dataset's perturbed test
    sets, as the splits `test_paraphrased` and `test_renamed` (`PERTURBED`): the same golds, forms and
    numbers of variables, and `original`, the id of the `test` record they reword. They come after the `n`
    records and are not counted in `n`; a set that cannot be read is left out.

    `exclude_prompts` removes every problem whose text, or whose premise, occurs in one of the given prompts
    (with or without a closing instruction). Each split of the dataset is given `timeout` seconds. If the
    validation or the test split cannot be read, that split is cut from the training split by premise (and
    there are no perturbed splits); if the training split cannot be read, the result is generated data
    (source `forge`). Both are logged.

    The result is determined by the arguments and by the rows that the dataset delivers.
    """
    if n < 0 or val < 0 or test < 0 or max_chars < _MIN_CHARS:
        given = f"{n=}, {val=}, {test=}, {max_chars=}"
        raise ValueError(f"need n, val, test >= 0 and max_chars >= {_MIN_CHARS}, got {given}")
    if n == 0:
        return []
    excluded = _Excluded(exclude_prompts)
    protocol = _direct()
    room = max_chars - len(protocol.with_instruction(f"\n{QUESTION}", "yes_no")) - 1
    delivered: Counter[str] = Counter()

    def reader(split: str) -> Callable[[Row], _Problem | None]:
        def usable(row: Row) -> _Problem | None:
            delivered[split] += 1
            problem = _parse(row)
            fits = problem is not None and _MIN_CHARS <= len(problem.text) <= room
            return problem if fits and not is_benchmark_item(problem.text) and not excluded.holds(problem) else None

        return usable

    read: dict[str, list[_Problem]] = {}
    for split, (part, expected) in _PARTS.items():
        try:
            read[split] = _hub.stream_rows(_REPO, None, part, expected + 1000, transform=reader(split), timeout=timeout)
        except Exception as error:  # noqa: BLE001 - a split that cannot be read is replaced, see below
            reason = str(error) if isinstance(error, _hub.HubUnavailable) else repr(error)
            logger.warning("corr2cause %s cannot be read: %s", part, reason)
            read[split] = []
        if 0 < delivered[split] < expected:
            logger.warning(
                "corr2cause %s: %d rows were delivered where a complete read gives %d; the read may have been cut "
                "short, and the selection then differs from a complete one", part, delivered[split], expected,
            )  # fmt: skip
        logger.info("corr2cause %s: %d usable problems", part, len(read[split]))

    source = CORR2CAUSE if read["train"] else FORGE
    if source == FORGE:
        logger.warning("the training split of corr2cause is out of reach: the result is generated data")
        read = {"train": _generated(n, seed, room, excluded), "val": [], "test": []}
    scale = min(1.0, (n // 2) / (val + test)) if val + test else 0.0  # at most half of the records are held out
    wanted = {"test": int(test * scale), "val": int(val * scale)}
    in_test = {problem.premise for problem in read["test"]}
    pools = {"test": read["test"], "val": [problem for problem in read["val"] if problem.premise not in in_test]}
    held = in_test | {problem.premise for problem in pools["val"]}
    train = [problem for problem in read["train"] if problem.premise not in held]
    chosen: dict[str, list[_Problem]] = {}
    official = source == CORR2CAUSE and bool(pools["test"])  # the perturbed sets reword the dataset's test split
    for split in ("test", "val"):
        if wanted[split] and not pools[split] and train:  # no such split to read: whole premises of train stand in
            if source == CORR2CAUSE:
                logger.warning("no %s split could be read: it is cut from the training split by premise", split)
            pools[split], train = _cut(train, wanted[split], derive_rng(seed, "causal", split, "premises"))
        chosen[split] = _balanced(pools[split], wanted[split], derive_rng(seed, "causal", split))
    taken = sum(len(problems) for problems in chosen.values())
    chosen["train"] = _balanced(train, n - taken, derive_rng(seed, "causal", "train"))
    total = sum(len(problems) for problems in chosen.values())
    if total < n:
        logger.warning("only %d of the %d requested problems are available", total, n)
    budget = int(protocol.BUDGETS["yes_no"])

    def record(number: int, split: str, problem: _Problem, text: str) -> Record:
        turn = _turn(_Problem(text, problem.premise, problem.gold, problem.form, problem.variables), source)
        return {
            "id": f"causal-{source}-{number:05d}", "source": source, "split": split,
            "messages": [{"role": "user", "content": turn}], "gold": problem.gold,
            "check": "label", "kind": DIRECT, "budget": budget, "domain": "causal", "labels": list(YES_NO),
            "form": problem.form.split(",")[0], "variables": problem.variables,
        }  # fmt: skip

    records: list[Record] = []
    for split in SPLITS:
        records += [record(len(records) + offset, split, problem, problem.text)
                    for offset, problem in enumerate(chosen[split])]  # fmt: skip
    originals = [entry for entry in records if entry["split"] == "test"]
    derive_rng(seed, "causal", "order").shuffle(records)
    if perturbed and official and originals:
        for split in PERTURBED:
            texts = _perturbed(split, chosen["test"], timeout, room, excluded)
            for position, text in sorted(texts.items()):
                reworded = record(len(records), split, chosen["test"][position], text)
                records.append({**reworded, "original": originals[position]["id"]})
    return records


def _premise(record: Mapping[str, Any]) -> str:
    """What groups a record: the premise of a Corr2Cause problem, the whole turn otherwise."""
    return text_key(str(record["messages"][0]["content"]).partition(_MARKER)[0])


def summarize(records: Iterable[Record], baseline: bool = False) -> dict[str, Any]:
    """Counts of a result of `load_causal_prompts`: per split, grader and source, golds, forms and premises.

    `sources[name]` holds `records`, `splits`, `checks`, the share of the training split, and the dataset and
    licence the source stands for. `golds`, `forms` and `variables` count per split; `premises` gives the
    number of distinct premises per split and `shared_premises` how many occur in more than one of `train`,
    `val` and `test` (0 by construction; the perturbed splits reword the premises of `test`); `characters`
    gives quantiles of the length of the user turns. With `baseline`, `surface_baseline` holds the accuracy
    per split of the linear model on counted features, fitted on the `train` records (this imports numpy).
    """
    records = list(records)
    known = causal_sources()
    summary: dict[str, Any] = {"records": 0, "splits": dict.fromkeys(SPLITS, 0), "checks": {}, "sources": {}}
    detail: dict[str, dict[str, Counter[str]]] = {name: {} for name in ("golds", "forms", "variables")}
    premises: dict[str, set[str]] = {}
    lengths: list[int] = []
    for record in records:
        name, split, check = record["source"], record["split"], record.get("check") or "none"
        entry = summary["sources"].setdefault(name, {
            "records": 0, "splits": dict.fromkeys(SPLITS, 0), "checks": {},
            "dataset": known.get(name, {}).get("dataset"), "licence": known.get(name, {}).get("licence"),
        })  # fmt: skip
        for counts in (summary, entry):
            counts["records"] += 1
            counts["splits"][split] = counts["splits"].get(split, 0) + 1
            counts["checks"][check] = counts["checks"].get(check, 0) + 1
        for key, field in (("golds", "gold"), ("forms", "form"), ("variables", "variables")):
            detail[key].setdefault(split, Counter())[str(record.get(field))] += 1
        premises.setdefault(split, set()).add(_premise(record))
        lengths.append(len(record["messages"][0]["content"]))
    train = summary["splits"].get("train", 0)
    for entry in summary["sources"].values():
        entry["train_share"] = entry["splits"].get("train", 0) / train if train else 0.0
    for key, per_split in detail.items():
        summary[key] = {split: dict(sorted(counts.items())) for split, counts in per_split.items()}
    summary["premises"] = {split: len(found) for split, found in premises.items()}
    seen = Counter(premise for split, found in premises.items() if split in SPLITS for premise in found)
    summary["shared_premises"] = sum(count > 1 for count in seen.values())
    summary["characters"] = _quantiles(lengths)
    train_records = [record for record in records if record["split"] == "train"]
    if baseline and train_records:
        model = surface_model(train_records)
        by_split: dict[str, list[Record]] = {}
        for record in records:
            by_split.setdefault(record["split"], []).append(record)
        summary["surface_baseline"] = {
            "features": len(model.weights),
            "accuracy": {split: round(model.accuracy(members), 4) for split, members in by_split.items()},
        }
    return summary


# --------------------------------------------------------------------------- the surface baseline


def surface_features(record: Mapping[str, Any], forms: Sequence[str]) -> list[float]:
    """What can be counted in a problem without reasoning about causes, as numbers for a linear model.

    A constant, the hypothesis form (one of `forms`), the number of variables, the length of the premise and
    its numbers of correlation and independence statements; then, for the two variables that the hypothesis
    names: whether the premise says they correlate, whether it says they are independent, how many
    conditional independences it lists for them, how many statements of each kind name either of them, and
    where they stand in the premise's list of variables. The last ten are repeated for every form, so that
    each form gets weights of its own. Nothing depends on how the hypothesis is worded or on what the
    variables are called.
    """
    premise, _, rest = str(record["messages"][0]["content"]).partition(_MARKER)
    form = str(record.get("form"))
    features = [1.0, *(float(form == name) for name in forms)]
    features += [float(record.get("variables") == size) for size in _SIZES]
    correlated = [frozenset(pair) for pair in _CORRELATES.findall(premise)]
    apart = [frozenset(pair) for pair in _INDEPENDENT.findall(premise)]
    given = [frozenset(pair) for pair in _GIVEN.findall(premise)]
    features += [len(premise) / 1000.0, len(correlated) / 10.0, (len(apart) + len(given)) / 10.0]
    named = _LETTER.findall(rest.split("\n")[0])
    counted = [0.0] * 10
    if len(named) >= 2:
        first, second = named[0], named[-1]
        both = frozenset((first, second))
        rank = {name: position for position, name in enumerate(dict.fromkeys(_LETTER.findall(premise)))}
        place = [rank.get(name, len(rank)) for name in (first, second)]
        counted = [
            float(both in correlated), float(both in apart), given.count(both) / 5.0,
            sum(first in pair for pair in correlated) / 5.0, sum(second in pair for pair in correlated) / 5.0,
            sum(first in pair for pair in apart + given) / 10.0, sum(second in pair for pair in apart + given) / 10.0,
            (place[1] - place[0]) / 5.0, place[0] / 5.0, place[1] / 5.0,
        ]  # fmt: skip
    features += counted
    for name in forms:
        features += [value * float(form == name) for value in counted]
    return features


@dataclass(frozen=True)
class SurfaceModel:
    """A linear model on `surface_features`: the forms it knows, the scaling of the features and their weights."""

    forms: tuple[str, ...]
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    weights: tuple[float, ...]

    def _scores(self, records: Sequence[Mapping[str, Any]]) -> Any:
        import numpy

        features = numpy.array([surface_features(record, self.forms) for record in records], dtype=float)
        features = features.reshape(len(records), len(self.weights))
        return ((features - numpy.array(self.mean)) / numpy.array(self.scale)) @ numpy.array(self.weights)

    def predict(self, records: Iterable[Mapping[str, Any]]) -> list[str]:
        """The label ("Yes" or "No") the model gives every record, in their order."""
        records = list(records)
        return [YES_NO[0] if score > 0 else YES_NO[1] for score in self._scores(records)] if records else []

    def accuracy(self, records: Iterable[Mapping[str, Any]]) -> float:
        """Share of the records whose gold the model gives (0.0 for no record)."""
        records = list(records)
        hits = sum(label == record["gold"] for label, record in zip(self.predict(records), records))
        return hits / len(records) if records else 0.0


def surface_model(
    train_records: Iterable[Mapping[str, Any]], steps: int = 4000, rate: float = 0.5, decay: float = 1e-4
) -> SurfaceModel:
    """Fit the surface baseline: logistic regression on `surface_features` of the training records.

    Full-batch gradient descent from zero weights on standardised features, `steps` steps of size `rate`
    with weight decay `decay`: the result is determined by the records and their order.
    """
    import numpy

    records = list(train_records)
    if not records:
        raise ValueError("the surface baseline needs training records")
    forms = tuple(sorted({str(record.get("form")) for record in records}))
    features = numpy.array([surface_features(record, forms) for record in records], dtype=float)
    golds = numpy.array([float(record["gold"] == YES_NO[0]) for record in records])
    mean, scale = features.mean(axis=0), features.std(axis=0) + 1e-9
    mean[0], scale[0] = 0.0, 1.0  # the constant stays a constant
    scaled = (features - mean) / scale
    weights = numpy.zeros(scaled.shape[1])
    for _ in range(steps):
        predicted = 1.0 / (1.0 + numpy.exp(-numpy.clip(scaled @ weights, -30.0, 30.0)))
        weights -= rate * (scaled.T @ (predicted - golds) / len(golds) + decay * weights)
    return SurfaceModel(forms, tuple(map(float, mean)), tuple(map(float, scale)), tuple(map(float, weights)))


def surface_baseline(train_records: Iterable[Mapping[str, Any]], records: Iterable[Mapping[str, Any]]) -> list[str]:
    """The answers ("Yes" / "No") of the surface baseline to `records`, after fitting it on `train_records`.

    One answer per record, in their order, for a paired comparison with a system that was trained on the
    same records. `surface_model(train_records).predict(...)` gives the same without fitting again.
    """
    return surface_model(train_records).predict(records)
