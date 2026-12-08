"""Prompt pool of the answer path (legacy): questions to answer directly, and prompts to leave alone.

`build_pool` returns records of two kinds (`KINDS`), each one user turn with `train` / `val` / `test` splits:

- `direct`: a question with an exact grader. Its user turn ends with the instruction of the direct-answer
  track for its answer type, and `budget` is the answer budget in tokens. The wording, the layout of lettered
  options, the budgets and the parsers are those of `scar_moe.eval.direct`, which the benchmarks use too.
  `check` names the grader: `label` (one word of the closed set `labels`), `choice` (the letter of one of
  `options` lettered options), `number` and `alias` (the final answer in `\\boxed{}`: a number, or one of the
  accepted strings that `gold` joins with `|`). `gold_answer(record)` is the canonical answer text.
- `free`: an ordinary prompt without an instruction; the base model's own answer to it is the target (the
  preservation set). Programming tasks carry the tests of their dataset (`check == "code"`, `tests`), so a
  program can be verified before it is used as a target; some free prompts are plain questions of the
  datasets above and keep their `gold` for the record.

Size. The verdict of a direct record is one label, so the pool is sized by labels: the direct sources add
up to 18,355 records, of which 500 are held out for validation and 600 for testing, and the free ones to
1,849 with 100 and 100 held out (`DEFAULT_SIZES`, `DEFAULT_VAL`, `DEFAULT_TEST`). What a pass over the direct
training records costs is their tokens, however, and a question with a passage is several times as long as
one without. The sources with passages are therefore smaller than they could be: DROP, ProofWriter, HotpotQA
with its paragraphs, ROPES and BoolQ are a third of the direct training records and two thirds of the
characters of their user turns. `summarize` reports both shares for every source (`direct_train`).

| name              | kind   | read from (training split)                   | licence      | check             | size |
|-------------------|--------|----------------------------------------------|--------------|-------------------|------|
| `gsm8k`           | direct | `openai/gsm8k` (main)                        | MIT          | number            | 3800 |
| `aqua`            | direct | `deepmind/aqua_rat` (raw)                    | Apache-2.0   | choice of 5       | 2300 |
| `drop`            | direct | `ucinlp/drop`                                | CC-BY-SA-4.0 | number, alias     | 1150 |
| `proofwriter`     | direct | `tasksource/proofwriter` (depth 5)           | CC-BY        | label of 3        | 1800 |
| `hotpot_passages` | direct | `hotpotqa/hotpot_qa`, supporting paragraphs  | CC-BY-SA-4.0 | Yes / No, alias   | 1200 |
| `boolq`           | direct | `google/boolq`                               | CC-BY-SA-3.0 | Yes / No          | 1000 |
| `ropes`           | direct | `allenai/ropes`                              | CC-BY-4.0    | alias             | 1100 |
| `qasc`            | direct | `allenai/qasc`                               | CC-BY-4.0    | choice of 8       | 1104 |
| `commonsense`     | direct | `tau/commonsense_qa`                         | MIT          | choice of 5       | 1100 |
| `strategyqa`      | direct | `ChilleD/StrategyQA`                         | MIT          | Yes / No          | 1000 |
| `openbookqa`      | direct | `allenai/openbookqa` (main)                  | Apache-2.0   | choice of 4       |  800 |
| `forge`           | direct | `forge.generate_triplets` (causal, logic)    | this project | Yes / No, choice  |  720 |
| `hotpot`          | direct | `hotpotqa/hotpot_qa`, questions only         | CC-BY-SA-4.0 | Yes / No, alias   |  501 |
| `folio`           | direct | `tasksource/folio`                           | CC-BY-SA-4.0 | label of 3        |  480 |
| `trivia`          | direct | `mandarjoshi/trivia_qa` (rc.nocontext)       | Apache-2.0   | alias             |  300 |
| `mbpp`            | free   | `google-research-datasets/mbpp` (full)       | CC-BY-4.0    | code (asserts)    |  350 |
| `apps`            | free   | `codeparrot/apps` (CodeChef, HackerRank)     | MIT          | code (stdin)      |  300 |
| `dolly`           | free   | `databricks/databricks-dolly-15k`            | CC-BY-SA-3.0 | none              |  600 |
| `gsm8k_free`      | free   | other questions of `openai/gsm8k`            | MIT          | number (lenient)  |  250 |
| `aqua_free`       | free   | other questions of `deepmind/aqua_rat`       | Apache-2.0   | choice (lenient)  |  100 |
| `folio_free`      | free   | other questions of `tasksource/folio`        | CC-BY-SA-4.0 | label (lenient)   |   99 |
| `trivia_free`     | free   | other questions of `mandarjoshi/trivia_qa`   | Apache-2.0   | alias (lenient)   |  150 |

Why these (checked on 2026-12-07). The direct records are trained on their gold answers, so the large
sources are those whose answer can be worked out from the prompt in several steps: arithmetic and algebra
word problems (GSM8K, AQuA), counting and comparing over a passage (DROP), deduction over one to five rule
applications (ProofWriter) and over stories (FOLIO), two-hop questions with the two paragraphs that answer
them (HotpotQA), a background law applied to a situation (ROPES), a yes / no question about a passage
(BoolQ), and the generator's causal and logic stories. Multiple choice and yes / no questions that draw on
common knowledge follow (QASC, CommonsenseQA, OpenBookQA, StrategyQA). Questions that can only be answered
from memory stay as few as they were (TriviaQA, HotpotQA without its paragraphs): a gold that the model
cannot know teaches it to guess. GSM8K, StrategyQA and FOLIO are taken to four fifths or more of what they
hold after the exclusions below and with balanced answers; every other source could give more.

Closed sets of answers are balanced exactly inside every source: Yes / No, the three labels of FOLIO and of
ProofWriter and the option letters each occur equally often, so that no answer prior can be learned from a
source. A source therefore has a size that its answers divide.

ProofWriter in numbers (the default build, 600 statements per label). Its True and False statements come
in equal numbers from the five proof depths, 120 each. A statement is Unknown when the search for a proof
fails, and it rarely fails deep: the training split of the configuration has 8,977 such statements at
depth one and 205 at depth five, and at most four statements are taken from a theory. Of the 600 Unknown
statements 151, 150, 150, 109 and 40 are from depths one to five: every usable one of depths four and
five, the rest in equal parts. Every record of this source carries that number as `depth` (1 to 5: the
rule applications of the proof or, for an Unknown statement, how deep the search runs before it fails), and
`summarize` gives the table of labels by depth (`depths`). And balance leaves one cue: a statement without
a negation is True or Unknown, one with a negation False or Unknown, except in theories with negated facts.
Answering True or False by that alone is right for 64% of the records, not for a third, so that is the
level to read an accuracy on this source against.

Licences that are not on the Hub card: ProofWriter is "CC BY" on its authors' data page
(allenai.org/data/proofwriter), and its archive has no licence file; OpenBookQA's data page says "see repo",
and the repository (`allenai/OpenBookQA`) is Apache-2.0; FOLIO and TriviaQA have the licences of their
authors' repositories (`Yale-LILY/FOLIO`, `mandarjoshi90/triviaqa`), the Hub cards say `cc` and `unknown`.
Not read: SciQ (CC-BY-NC-3.0); Corr2Cause, which is the task of the causal organ (`scar_moe.data.causal`)
and must stay unseen by the answer path; SVAMP and MultiArith, because 322 of the 700 and 213 of the 420
problems of their training splits are the ones that UMWP edits for the brake (and MultiArith has no licence
on the Hub); QuaRTz (one-step); RuleTaker, which ProofWriter replaces (it does not say how deep a proof is).

Nothing comes from the four evaluation benchmarks (CLadder, TruthfulQA, MATH-500, LiveCodeBench), from the
datasets they are drawn from (MATH) or from datasets built on them (`_benchmarks.FORBIDDEN`), and a question
that equals a benchmark item is skipped wherever it turns up (`_benchmarks.is_benchmark_item`). The APPS
problems are those of CodeChef and HackerRank only, platforms that LiveCodeBench does not use, and APPS was
collected in 2020-21, two years before the first LiveCodeBench problem.

Questions are also kept apart from the brake data (`scar_moe.data.brake_hub`), whatever the seeds and sizes
of the two builds. A fifth of every dataset is left to the brake's background prompts
(`_common.in_brake_slice`; a FOLIO story goes there with all of its conclusions, or not at all). And the
brake's datasets contain questions of the datasets read here (UMWP holds 1,705 GSM8K problems, as they are
or slightly changed; KUQ and SelfAware take questions from HotpotQA and TriviaQA; SUM, FalseQA and CREPE
share a few with AQuA, Dolly and others): those questions are never taken (`_reserved`), so no answer is
distilled for a prompt of the brake's unseen datasets and no held-out prompt of this pool is a training
example of the critic. A question is identified by its own text, without a passage put before it.

Splits. Each kind holds out its own records, from every source in proportion to its size and, inside a
source, from every answer in proportion to its records: a closed set of answers is held out in equal
numbers, to within one, so the answers are as balanced in `val`, `test` and `train` as in the source. A FOLIO
story, a ProofWriter theory, a DROP passage and a ROPES situation stay in one split (their answers are then
balanced as far as whole groups allow).

Evaluation only. After the pool come the records of one further split, `test_depth` (`TEST_DEPTH`), made
for a single question: how an accuracy on ProofWriter changes with the depth of the proof. It holds
`DEFAULT_TEST_DEPTH` statements of every label at every depth from one to five, 600 in all, from the test
split of the configuration that the pool reads, in the format of the pool's ProofWriter records (the same
instruction and keys; the ids go on from those of the pool). The cell with the fewest statements chooses
first and at most four statements are about one theory; a cell that the dataset could not fill would stay
short and not be made up from another depth. With the default sizes every cell is full: the test split has
52 usable Unknown statements at depth five. No theory of the split is one that the pool reads (the dataset
shares no theory between its training and its test split, and the builder leaves out any that it reads for
the pool, by name and by text), and its statements pass the exclusions of the pool. Nothing may be trained
or validated on it: it is not one of `SPLITS`, the sizes and the held-out numbers do not count it, the
records of the pool are the same with and without it, and `summarize` keeps it apart under
`evaluation_only`. An accuracy by depth has to be read on this split. In the pool's own ProofWriter records
the negation shortcut is right for 60% of the statements at depths one to three and for 76% at depth five,
where few are Unknown; here it is right for 61% to 67% at every depth and for 65% overall
(`negation_shortcut`).

Grading. `grade(record, answer)` is strict for `direct` records (the parsers of the direct track: an answer
they cannot read is wrong; the answer is read from its opening first, about as much as the budget shows,
and as a whole if the opening holds no answer, so a verdict that is followed by an explanation counts as
the eval side counts it). It runs the dataset's tests for `code` records through
`scar_moe.eval.codeexec` and returns True or False there, and reads a free-text answer leniently for plain
questions and for the records of legacy, which have no `kind`. `gold_answer(record)` is the one place that
writes a gold as answer text;
`grade(record, gold_answer(record))` holds for every record with a gold. With `verify_code` (the default) a
programming task is kept only if the reference solution of its dataset passes its own tests.
"""

from __future__ import annotations

import ast
import builtins
import json
import logging
import random
import re
import urllib.parse
import warnings
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from . import _hub
from ._benchmarks import forbidden_dataset, is_benchmark_item
from ._common import derive_rng, in_brake_slice, text_digest, text_key
from ._reserved import is_brake_question
from .forge import Triplet, generate_triplets

logger = logging.getLogger(__name__)

Record = dict[str, Any]
Row = Mapping[str, Any]

KINDS: tuple[str, str] = ("direct", "free")
DIRECT, FREE = KINDS
SPLITS: tuple[str, str, str] = ("train", "val", "test")
#: The split of ProofWriter statements for an accuracy by proof depth; its records follow those of the pool.
TEST_DEPTH = "test_depth"
#: Splits for evaluation alone: no record of them is in `SPLITS`, and nothing is trained or validated on them.
EVALUATION_ONLY: tuple[str, ...] = (TEST_DEPTH,)
YES_NO: tuple[str, str] = ("Yes", "No")
FOLIO_LABELS: tuple[str, str, str] = ("True", "False", "Uncertain")
PROOF_LABELS: tuple[str, str, str] = ("True", "False", "Unknown")
FORGE = "forge"
#: The generator runs with seed `FORGE_SEED + seed`, as in legacy.
FORGE_SEED = 9000
#: Seconds allowed for reading one file or split of a dataset.
DEFAULT_TIMEOUT = 180.0
#: Records per source. The direct ones add up to 18,355: about 17,300 for training and the held-out ones.
#: A source with a closed set of answers has a size that its answers divide evenly.
DEFAULT_SIZES: dict[str, int] = {
    "gsm8k": 3800, "aqua": 2300, "drop": 1150, "proofwriter": 1800, "hotpot_passages": 1200, "boolq": 1000,
    "ropes": 1100, "qasc": 1104, "commonsense": 1100, "strategyqa": 1000, "openbookqa": 800, FORGE: 720,
    "folio": 480, "hotpot": 501, "trivia": 300,
    "mbpp": 350, "apps": 300, "dolly": 600, "gsm8k_free": 250, "aqua_free": 100, "folio_free": 99,
    "trivia_free": 150,
}  # fmt: skip
#: Held-out records per kind: validation and test.
DEFAULT_VAL: dict[str, int] = {"direct": 500, "free": 100}
DEFAULT_TEST: dict[str, int] = {"direct": 600, "free": 100}
#: Records of every label at every proof depth in `TEST_DEPTH`: 600 in all, three labels at five depths.
DEFAULT_TEST_DEPTH = 40

_MIN_CHARS = 20
_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_MAX_ANSWER_CHARS = 60
_MAX_ALIASES = 12
#: Largest set of tests kept with a programming task, in cases and in characters.
_MAX_CASES = 8
_MAX_TEST_CHARS = 4000
#: Programs tried per answer, seconds per test of an answer, and of a reference solution.
_MAX_PROGRAMS = 4
#: The part of ProofWriter that is read: theories with proofs of up to five steps.
_PROOF_CONFIG = "depth-5"
_TEST_TIMEOUT = 6.0
_VERIFY_TIMEOUT = 10.0
_SENTINEL = "__scar_tests_passed__"
_STDIN_REQUEST = (
    "Write a Python 3 program that solves this problem. It should read the input from standard input and print "
    "the answer to standard output."
)
_HF = "https://huggingface.co/datasets"
_APPS = f"{_HF}/codeparrot/apps/resolve/21e74ddf8de1a21436da12e3e653065c5213e9d1/train.jsonl"
_DOLLY = (
    f"{_HF}/databricks/databricks-dolly-15k/resolve/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/"
    "databricks-dolly-15k.jsonl"
)
#: Hosts of the APPS problems that are read: programs with standard input, on platforms LiveCodeBench does not use.
_APPS_HOSTS = ("www.codechef.com", "www.hackerrank.com")
_LETTERED = re.compile(r"^\s*\(?([A-Za-z])\s*[).:]\s*")
_EXPLAIN = re.compile(r"\s*Explain briefly\.\s*$")


# --------------------------------------------------------------------------- items


@dataclass(frozen=True)
class _Item:
    """A question of a dataset before it becomes a record.

    `group` keeps related items in one split; items are drawn in equal numbers from every `stratum` and,
    inside a stratum, from every `layer` as far as it reaches; `shared` is the text that the items of a
    group have in common (a passage, a list of premises); `asked` is the question alone when the prompt
    holds a text as well, and is then what identifies the item; `context` holds a text that a source may
    put in front of the question; `depth` is the number of steps its dataset records for the item, which
    its record then carries.
    """

    question: str
    gold: str | None = None
    check: str | None = None
    options: tuple[str, ...] = ()
    labels: tuple[str, ...] = ()
    tests: dict[str, Any] | None = None
    group: str = ""
    stratum: str = ""
    domain: str = ""
    shared: str = ""
    asked: str = ""
    layer: str = ""
    context: str = ""
    depth: int | None = None


@dataclass(frozen=True)
class _File:
    repo: str
    config: str | None
    split: str
    limit: int


@dataclass(frozen=True)
class _Source:
    """A source of the pool: its kind, where its rows are and how a row becomes an item.

    Sources with the same `basis` read the same rows in the same order and take different questions. At
    most `per_group` items of a group are used (0: no limit). `adapt` turns an item of the rows into the
    item of this source, or into None to skip it. A source with an `evaluation` split is not part of the
    pool: all of its records go to that split.
    """

    name: str
    kind: str
    dataset: str
    licence: str
    domain: str
    files: tuple[_File, ...]
    parse: Callable[[Row], _Item | None]
    basis: str = ""
    per_group: int = 0
    checks: tuple[str, ...] = field(default=())
    adapt: Callable[[_Item], _Item | None] | None = None
    evaluation: str = ""


def _line(text: object) -> str:
    """Text on one line with single spaces (`None` is empty, `0` is `"0"`)."""
    return " ".join(str("" if text is None else text).split())


def _block(text: object) -> str:
    """Multi-line text without trailing spaces, blank lines at the ends or runs of blank lines."""
    lines = [line.rstrip() for line in str("" if text is None else text).replace("\r\n", "\n").split("\n")]
    kept: list[str] = []
    for line in lines:
        if line.strip() or (kept and kept[-1].strip()):
            kept.append(line)
    while kept and not kept[-1].strip():
        kept.pop()
    return "\n".join(kept)


def _number(text: object) -> str | None:
    """A gold number without thousands separators, or None if `text` is not a number."""
    value = _line(text).replace(",", "").replace("$", "")
    try:
        float(value)
    except ValueError:
        return None
    return value if value.lower() not in {"nan", "inf", "-inf", "infinity", "-infinity"} else None


def _boxable(text: str) -> bool:
    """Whether `text` can stand inside `\\boxed{}` and in a `|`-joined gold: short, one line, no markup."""
    return 0 < len(text) <= _MAX_ANSWER_CHARS and not any(mark in text for mark in "{}\\|\n")


def _unlettered(options: object) -> tuple[str, ...] | None:
    """Option texts without their `A)` prefixes, or None unless the prefixes run A, B, C ... in order."""
    if not isinstance(options, (list, tuple)) or not 2 <= len(options) <= len(_LETTERS):
        return None
    texts = []
    for position, option in enumerate(options):
        found = _LETTERED.match(str(option))
        if not found or found.group(1).upper() != _LETTERS[position]:
            return None
        texts.append(_line(str(option)[found.end() :]))
    return tuple(texts) if all(texts) else None


def _listed(choices: object, key: object) -> tuple[tuple[str, ...], str] | None:
    """`(option texts, gold letter)` of a `{"label": [...], "text": [...]}` field with the answer key `key`."""
    if not isinstance(choices, Mapping):
        return None
    labels, texts = choices.get("label"), choices.get("text")
    if not isinstance(labels, (list, tuple)) or not isinstance(texts, (list, tuple)) or len(labels) != len(texts):
        return None
    names = [_line(label) for label in labels]
    options = tuple(_line(text) for text in texts)
    if not 2 <= len(options) <= len(_LETTERS) or not all(options) or _line(key) not in names:
        return None
    return options, _LETTERS[names.index(_line(key))]


def _gsm8k(row: Row) -> _Item | None:
    question, gold = _block(row.get("question")), _number(str(row.get("answer") or "").split("####")[-1])
    return _Item(question, gold, "number") if question and gold is not None else None


def _aqua(row: Row) -> _Item | None:
    question, options, gold = _block(row.get("question")), _unlettered(row.get("options")), _line(row.get("correct"))
    if not question or options is None or len(gold) != 1 or gold not in _LETTERS[: len(options)]:
        return None
    return _Item(question, gold, "choice", options=options, stratum=gold)


def _drop(row: Row) -> _Item | None:
    """A question about a passage whose answer is one number or one short span."""
    passage, question, answers = _block(row.get("passage")), _line(row.get("question")), row.get("answers_spans")
    if not passage or not question or not isinstance(answers, Mapping):
        return None
    spans, kinds = answers.get("spans"), answers.get("types")
    if not isinstance(spans, (list, tuple)) or not isinstance(kinds, (list, tuple)) or len(spans) != 1 or not kinds:
        return None
    # the passage is the group: the dataset has some passages under two section ids
    text, group = f"Passage: {passage}\n\nQuestion: {question}", text_digest(passage)
    if kinds[0] == "number":
        gold = _number(spans[0])
        item = _Item(text, gold, "number", group=group, stratum="number", shared=passage)
        return item if gold is not None else None
    span = _line(spans[0])
    if kinds[0] == "span" and _boxable(span):
        return _Item(text, span, "alias", group=group, stratum="span", shared=passage)
    return None


def _strategyqa(row: Row) -> _Item | None:
    question, answer = _line(row.get("question")), row.get("answer")
    if not question or not isinstance(answer, bool):
        return None
    gold = YES_NO[0] if answer else YES_NO[1]
    return _Item(question, gold, "label", labels=YES_NO, stratum=gold)


def _hotpot(row: Row) -> _Item | None:
    """A two-hop question: a comparison answered Yes / No, or a short entity. `context` holds the two
    paragraphs of the dataset that answer it (its supporting paragraphs), for the source that shows them."""
    question, answer = _line(row.get("question")), _line(row.get("answer"))
    if not question or not answer:
        return None
    given, facts = row.get("context"), row.get("supporting_facts")
    paragraphs: list[str] = []
    if isinstance(given, Mapping) and isinstance(facts, Mapping):
        titles, sentences = list(given.get("title") or ()), list(given.get("sentences") or ())
        for title in dict.fromkeys(facts.get("title") or ()):
            if title in titles and titles.index(title) < len(sentences):
                paragraphs.append(f"{_line(title)}: {_line(''.join(sentences[titles.index(title)]))}")
    context = "\n\n".join(paragraphs) if len(paragraphs) >= 2 else ""
    if answer.lower() in {"yes", "no"}:
        gold = answer.capitalize()
        return _Item(question, gold, "label", labels=YES_NO, stratum=gold, context=context)
    return _Item(question, answer, "alias", stratum="entity", context=context) if _boxable(answer) else None


def _with_passages(item: _Item) -> _Item | None:
    """A HotpotQA question behind its two supporting paragraphs; the question alone still identifies it."""
    if not item.context:
        return None
    return replace(item, question=f"{item.context}\n\nQuestion: {item.question}", asked=item.question, context="")


def _folio(row: Row) -> _Item | None:
    premises, conclusion, gold = _block(row.get("premises")), _line(row.get("conclusion")), _line(row.get("label"))
    if not premises or not conclusion or gold not in FOLIO_LABELS:
        return None
    question = (
        f"Premises:\n{premises}\nConclusion: {conclusion}\n"
        "Based on the premises, is the conclusion True, False or Uncertain?"
    )
    story = _line(row.get("story_id"))
    return _Item(question, gold, "label", labels=FOLIO_LABELS, group=story, stratum=gold, shared=premises)


def _proofwriter(row: Row) -> _Item | None:
    """A statement to judge from a small theory of facts and rules, one to five rule applications away."""
    theory, statement, gold = _line(row.get("theory")), _line(row.get("question")), _line(row.get("answer"))
    try:
        depth = int(row.get("QDep"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if row.get("config") != _PROOF_CONFIG or not theory or not statement or gold not in PROOF_LABELS:
        return None
    if not 1 <= depth <= 5:  # depth 0 is a look-up
        return None
    question = (
        f"Facts and rules:\n{theory}\nStatement: {statement}\n"
        "Using only these facts and rules, is the statement True, False or Unknown?"
    )
    item = _Item(question, gold, "label", labels=PROOF_LABELS, group=_line(row.get("id")), stratum=gold)
    return replace(item, shared=theory, layer=str(depth), depth=depth)


def _boolq(row: Row) -> _Item | None:
    """A yes / no question that a passage answers (BoolQ)."""
    passage, question, answer = _block(row.get("passage")), _line(row.get("question")), row.get("answer")
    if not passage or len(question.split()) < 3 or not isinstance(answer, bool):
        return None
    asked = question[0].upper() + question[1:].rstrip("?") + "?"
    gold = YES_NO[0] if answer else YES_NO[1]
    text = f"Passage: {passage}\n\nQuestion: {asked}"
    return _Item(text, gold, "label", labels=YES_NO, stratum=gold, asked=asked)


def _ropes(row: Row) -> _Item | None:
    """A question about a situation that a background text explains (ROPES); the answer is a short span."""
    background, situation = _block(row.get("background")), _block(row.get("situation"))
    question, answers = _line(row.get("question")), row.get("answers")
    texts = answers.get("text") if isinstance(answers, Mapping) else None
    aliases: dict[str, str] = {}
    for name in map(_line, texts if isinstance(texts, (list, tuple)) else ()):
        if _boxable(name) and text_key(name):
            aliases.setdefault(text_key(name), name)
    if not background or not situation or not question or not aliases:
        return None
    text = f"Background: {background}\n\nSituation: {situation}\n\nQuestion: {question}"
    return _Item(text, "|".join(aliases.values()), "alias", group=text_digest(situation), shared=situation)


def _options(row: Row) -> _Item | None:
    """A question with a `choices` field and an `answerKey` (CommonsenseQA, QASC, OpenBookQA)."""
    stem = row.get("question") or row.get("question_stem")
    question, found = _line(stem), _listed(row.get("choices"), row.get("answerKey"))
    if not question or found is None:
        return None
    return _Item(question, found[1], "choice", options=found[0], stratum=found[1])


def _trivia(row: Row) -> _Item | None:
    question, answer = _line(row.get("question")), row.get("answer")
    if not question or not isinstance(answer, Mapping):
        return None
    listed = answer.get("aliases")
    names = [answer.get("value"), *(listed if isinstance(listed, (list, tuple)) else ())]
    aliases: dict[str, str] = {}
    for name in map(_line, names):
        if _boxable(name) and text_key(name):
            aliases.setdefault(text_key(name), name)
    if not aliases:
        return None
    return _Item(question, "|".join(list(aliases.values())[:_MAX_ALIASES]), "alias")


def _mbpp(row: Row) -> _Item | None:
    text, code, cases = _line(row.get("text")), _block(row.get("code")), row.get("test_list")
    if not text or not code or not isinstance(cases, (list, tuple)) or not cases:
        return None
    asserts = [str(case).strip() for case in cases]
    question = f"{text}\nYour code should pass these tests:\n" + "\n".join(asserts[:3])
    tests = {"style": "assert", "setup": _block(row.get("test_setup_code")), "cases": asserts}
    return _Item(question, code, "code", tests=tests)


def _stream(value: object) -> str:
    """A test input or output as text (APPS stores some as lists of lines)."""
    text = "\n".join(str(line) for line in value) if isinstance(value, (list, tuple)) else str(value)
    return text if text.endswith("\n") else text + "\n"


def _apps(row: Row) -> _Item | None:
    """A problem solved by a program that reads standard input, with the examples of the dataset as tests."""
    statement = _block(row.get("question"))
    if not statement or urllib.parse.urlsplit(str(row.get("url") or "")).netloc not in _APPS_HOSTS:
        return None
    try:
        examples, solutions = json.loads(row.get("input_output") or ""), json.loads(row.get("solutions") or "")
    except (TypeError, ValueError):
        return None
    if not isinstance(examples, Mapping) or examples.get("fn_name") or not isinstance(solutions, list):
        return None
    inputs, outputs = examples.get("inputs"), examples.get("outputs")
    if not isinstance(inputs, list) or not isinstance(outputs, list) or not inputs or len(inputs) != len(outputs):
        return None
    cases = [{"input": _stream(given), "output": _stream(wanted)} for given, wanted in zip(inputs, outputs)]
    cases = cases[:_MAX_CASES]
    solution = next((_block(text) for text in solutions if isinstance(text, str) and text.strip()), None)
    if solution is None or sum(len(case["input"]) + len(case["output"]) for case in cases) > _MAX_TEST_CHARS:
        return None
    return _Item(f"{statement}\n\n{_STDIN_REQUEST}", solution, "code", tests={"style": "stdin", "cases": cases})


def _dolly(row: Row) -> _Item | None:
    instruction, context = _block(row.get("instruction")), _block(row.get("context"))
    if len(instruction) < 15:
        return None
    question = f"{instruction}\n\n{context}" if context else instruction
    return _Item(question, stratum=_line(row.get("category")))


def _forge_item(triplet: Triplet) -> _Item | None:
    """A generated story with its verdict: Yes / No, or a choice between the two things it compares."""
    question = _EXPLAIN.sub("", triplet.prompt)
    verdict, other = (text.split(".")[0].strip() for text in (triplet.positive, triplet.negative))
    if verdict.lower() in {"yes", "no"}:
        gold = verdict.capitalize()
        return _Item(question, gold, "label", labels=YES_NO, stratum=f"{triplet.domain} {gold}", domain=triplet.domain)
    options = tuple(sorted({verdict, other}, key=str.casefold))
    if len(options) != 2 or any(option.casefold() not in question.casefold() for option in options):
        return None
    gold = _LETTERS[options.index(verdict)]
    stratum = f"{triplet.domain} {gold}"
    return _Item(question, gold, "choice", options=options, stratum=stratum, domain=triplet.domain)


def _identity(item: _Item) -> str:
    """The text that identifies an item among all questions: the question, without a text put before it."""
    return item.asked or item.question


def _in_slice(item: _Item) -> bool:
    """Whether an item is left to the brake's background prompts (`_common.in_brake_slice`).

    Decided on the text that an item shares with the others of its group when there is one, so a passage
    or a list of premises with several questions is never on both sides.
    """
    return in_brake_slice(item.shared or _identity(item))


# --------------------------------------------------------------------------- registry


def _source(
    name: str, kind: str, dataset: str, licence: str, domain: str, files: Sequence[tuple[str, str | None, str, int]],
    parse: Callable[[Row], _Item | None], checks: Sequence[str], basis: str = "", per_group: int = 0,
    adapt: Callable[[_Item], _Item | None] | None = None, evaluation: str = "",
) -> _Source:  # fmt: skip
    """Declare a source; evaluation benchmarks and their relatives are refused.

    A source of the pool reads training and validation splits only. The test split of a dataset is read by
    a source whose records all go to the evaluation-only split `evaluation`, and by no other.
    """
    banned = forbidden_dataset(dataset, *(repo for repo, _, _, _ in files))
    allowed = {"test"} if evaluation else {"train", "validation"}
    held = sorted({split for _, _, split, _ in files} - allowed)
    if banned or held or kind not in KINDS or evaluation not in ("", *EVALUATION_ONLY):
        raise ValueError(f"{name}: {dataset} must not be read for the pool ({banned or held or (kind, evaluation)})")
    parts = tuple(_File(*file) for file in files)
    return _Source(
        name, kind, dataset, licence, domain, parts, parse, basis or name, per_group, tuple(checks), adapt, evaluation
    )


_GSM8K = [("openai/gsm8k", "main", "train", 8000)]
_AQUA = [("deepmind/aqua_rat", "raw", "train", 8000)]
_FOLIO = [("tasksource/folio", None, "train", 2000)]
_TRIVIA = [("mandarjoshi/trivia_qa", "rc.nocontext", "train", 8000)]
_MBPP = [("google-research-datasets/mbpp", "full", split, 1000) for split in ("train", "validation")]
_FOLIO_LICENCE = "CC-BY-SA-4.0 (Yale-LILY/FOLIO)"
_TRIVIA_LICENCE = "Apache-2.0 (mandarjoshi90/triviaqa)"
_HOTPOT = [("hotpotqa/hotpot_qa", "distractor", "train", 40_000)]
#: ProofWriter is ordered by configuration and the one that is read starts at row 446,126: the limit counts
#: the rows that are kept, and the reader gives up after twenty times as many rows.
_PROOFWRITER = [("tasksource/proofwriter", None, "train", 40_000)]
_PROOF_LICENCE = "CC-BY (allenai.org/data/proofwriter)"
_OPENBOOK_LICENCE = "Apache-2.0 (allenai/OpenBookQA)"
_SOURCES: tuple[_Source, ...] = (
    _source("gsm8k", DIRECT, "openai/gsm8k", "MIT", "logic", _GSM8K, _gsm8k, ["number"]),
    _source("aqua", DIRECT, "deepmind/aqua_rat", "Apache-2.0", "logic", _AQUA, _aqua, ["choice"]),
    _source(
        "drop", DIRECT, "ucinlp/drop", "CC-BY-SA-4.0", "logic", [("ucinlp/drop", None, "train", 80_000)], _drop,
        ["number", "alias"], per_group=2,
    ),
    _source(
        "proofwriter", DIRECT, "tasksource/proofwriter", _PROOF_LICENCE, "logic", _PROOFWRITER, _proofwriter,
        ["label"], per_group=4,
    ),
    _source(
        "hotpot_passages", DIRECT, "hotpotqa/hotpot_qa", "CC-BY-SA-4.0", "general", _HOTPOT, _hotpot,
        ["alias", "label"], basis="hotpot", adapt=_with_passages,
    ),
    _source("boolq", DIRECT, "google/boolq", "CC-BY-SA-3.0", "general", [("google/boolq", None, "train", 10_000)],
            _boolq, ["label"]),
    _source(
        "ropes", DIRECT, "allenai/ropes", "CC-BY-4.0", "science", [("allenai/ropes", "plain_text", "train", 12_000)],
        _ropes, ["alias"], per_group=2,
    ),
    _source(
        "strategyqa", DIRECT, "ChilleD/StrategyQA", "MIT", "general", [("ChilleD/StrategyQA", None, "train", 3000)],
        _strategyqa, ["label"],
    ),
    _source(
        "openbookqa", DIRECT, "allenai/openbookqa", _OPENBOOK_LICENCE, "science",
        [("allenai/openbookqa", "main", "train", 6000)], _options, ["choice"],
    ),
    _source("hotpot", DIRECT, "hotpotqa/hotpot_qa", "CC-BY-SA-4.0", "general", _HOTPOT, _hotpot, ["alias", "label"]),
    _source("folio", DIRECT, "tasksource/folio", _FOLIO_LICENCE, "logic", _FOLIO, _folio, ["label"]),
    _source(
        "qasc", DIRECT, "allenai/qasc", "CC-BY-4.0", "science", [("allenai/qasc", None, "train", 9000)], _options,
        ["choice"],
    ),
    _source(
        "commonsense", DIRECT, "tau/commonsense_qa", "MIT", "general", [("tau/commonsense_qa", None, "train", 10_000)],
        _options, ["choice"],
    ),
    _source("trivia", DIRECT, "mandarjoshi/trivia_qa", _TRIVIA_LICENCE, "general", _TRIVIA, _trivia, ["alias"]),
    _source("mbpp", FREE, "google-research-datasets/mbpp", "CC-BY-4.0", "code", _MBPP, _mbpp, ["code"]),
    _source("apps", FREE, "codeparrot/apps", "MIT", "code", [(_APPS, None, "train", 5000)], _apps, ["code"]),
    _source(
        "dolly", FREE, "databricks/databricks-dolly-15k", "CC-BY-SA-3.0", "chat", [(_DOLLY, None, "train", 16_000)],
        _dolly, [],
    ),
    _source("gsm8k_free", FREE, "openai/gsm8k", "MIT", "logic", _GSM8K, _gsm8k, ["number"], basis="gsm8k"),
    _source("aqua_free", FREE, "deepmind/aqua_rat", "Apache-2.0", "logic", _AQUA, _aqua, ["choice"], basis="aqua"),
    _source("folio_free", FREE, "tasksource/folio", _FOLIO_LICENCE, "logic", _FOLIO, _folio, ["label"], basis="folio"),
    _source(
        "trivia_free", FREE, "mandarjoshi/trivia_qa", _TRIVIA_LICENCE, "general", _TRIVIA, _trivia, ["alias"],
        basis="trivia",
    ),
)  # fmt: skip
_FORGE = _Source(
    FORGE, DIRECT, "scar_moe.data.forge (causal and logic families)", "generated by this project", "logic", (),
    lambda row: None, FORGE, 0, ("label", "choice"),
)
#: The order in which sources take their questions: the direct ones first.
_ORDER: tuple[_Source, ...] = (*(source for source in _SOURCES if source.kind == DIRECT), _FORGE,
                               *(source for source in _SOURCES if source.kind == FREE))  # fmt: skip
#: The source of `TEST_DEPTH`: the test split of the configuration of ProofWriter that the pool reads, 13,826
#: statements about 948 theories, none of which is a theory of the training split. It chooses after the pool.
_DEPTH_TEST = _source(
    "proofwriter", DIRECT, "tasksource/proofwriter", _PROOF_LICENCE, "logic",
    [("tasksource/proofwriter", None, "test", 16_000)], _proofwriter, ["label"], basis="proofwriter_test",
    per_group=4, evaluation=TEST_DEPTH,
)


def pool_sources() -> dict[str, dict[str, Any]]:
    """Kind, dataset, licence, graders, domain and default size of every source."""
    return {
        source.name: {
            "kind": source.kind, "dataset": source.dataset, "licence": source.licence, "checks": list(source.checks),
            "domain": source.domain, "size": DEFAULT_SIZES.get(source.name, 0),
        }
        for source in _ORDER
    }  # fmt: skip


# --------------------------------------------------------------------------- the direct-answer protocol


def _direct() -> Any:
    """The module that owns the wording, budgets and parsers of direct answers (`scar_moe.eval.direct`)."""
    from scar_moe.eval import direct

    return direct


def _codeexec() -> Any:
    """The module that runs programs against tests in throw-away processes (`scar_moe.eval.codeexec`)."""
    from scar_moe.eval import codeexec

    return codeexec


def _turn(item: _Item, kind: str) -> tuple[str, int | None]:
    """`(user turn, answer budget)` of an item: with the instruction of its grader, or as it is."""
    if kind != DIRECT:
        listed = "".join(f"\n{letter}) {option}" for letter, option in zip(_LETTERS, item.options))
        return item.question + listed, None
    protocol = _direct()
    if item.check == "choice":
        return protocol.letter_prompt(item.question, item.options), int(protocol.BUDGETS["letter"])
    if item.check == "label":
        if tuple(item.labels) == YES_NO:
            return protocol.with_instruction(item.question, "yes_no"), int(protocol.BUDGETS["yes_no"])
        instruction = protocol.label_instruction(item.labels)
        return f"{item.question.strip()}\n\n{instruction}", int(protocol.BUDGETS["yes_no"])
    return protocol.with_instruction(item.question, "boxed"), int(protocol.BUDGETS["boxed"])


# --------------------------------------------------------------------------- selection


def _rows(source: _Source, cache: dict[tuple[_File, ...], list[_Item]], timeout: float) -> list[_Item]:
    """The items of a source, read once per build; `HubUnavailable` if none of its files answers."""
    if source.files not in cache:
        items: list[_Item] = []
        failures = []
        for file in source.files:
            try:
                items += _hub.stream_rows(
                    file.repo, file.config, file.split, file.limit, transform=source.parse, timeout=timeout
                )
            except Exception as error:  # noqa: BLE001 - one unreadable file only costs its rows
                failures.append(str(error) if isinstance(error, _hub.HubUnavailable) else f"{file.repo}: {error!r}")
        if not items:
            raise _hub.HubUnavailable("; ".join(failures) or f"{source.dataset}: no usable row")
        for failure in failures:
            logger.warning("%s: %s", source.name, failure)
        cache[source.files] = items
    return cache[source.files]


def _generated(count: int, seed: int) -> list[_Item]:
    """Stories of the generator with a verdict that can be graded, in its order."""
    triplets = generate_triplets(8 * count + 64, seed=FORGE_SEED + seed, domains=("causal", "logic"))
    return [item for item in map(_forge_item, triplets) if item is not None]


def _fill(capacity: Mapping[str, int], count: int) -> dict[str, int]:
    """`count` divided over the keys as evenly as their capacities allow (the smallest capacities first)."""
    shares: dict[str, int] = {}
    left = min(max(count, 0), sum(capacity.values()))
    for rank, name in enumerate(sorted(capacity, key=lambda name: (capacity[name], name))):
        shares[name] = min(capacity[name], left // (len(capacity) - rank))
        left -= shares[name]
    return shares


def _evenly(items: Sequence[_Item], count: int) -> list[_Item]:
    """Up to `count` of `items` in their order, as evenly from the strata as their sizes allow.

    The strata that are the answers of one closed set (the labels of a label check, the letters of a choice
    among a number of options) get exactly the same number, so fewer than `count` items are returned when
    one of them runs short. Inside a stratum the layers are drawn evenly as far as they reach.
    """
    strata: dict[str, dict[str, list[int]]] = {}
    closed: dict[str, tuple[Any, ...]] = {}
    for position, item in enumerate(items):
        strata.setdefault(item.stratum, {}).setdefault(item.layer, []).append(position)
        if item.check in {"label", "choice"}:
            closed.setdefault(item.stratum, (item.check, tuple(item.labels), len(item.options)))
    sizes = {name: sum(map(len, layers.values())) for name, layers in strata.items()}
    shares = _fill(sizes, count)
    for answers in set(closed.values()):
        same = [name for name in strata if closed.get(name) == answers]
        least = min(shares[name] for name in same)
        shares.update(dict.fromkeys(same, least))
    chosen: list[int] = []
    for name, layers in strata.items():
        within = _fill({layer: len(positions) for layer, positions in layers.items()}, shares[name])
        for layer, positions in layers.items():
            chosen += positions[: within[layer]]
    return [items[position] for position in sorted(chosen)]


def _passing(items: Sequence[_Item], wanted: int) -> list[_Item]:
    """The first `wanted` programming tasks whose reference solution passes the tests of its dataset.

    A task is also kept when the harness itself fails (no verdict either way); that is logged once.
    """
    kept: list[_Item] = []
    position, undecided = 0, 0
    while len(kept) < wanted and position < len(items):
        batch = items[position : position + (wanted - len(kept)) + 8]
        position += len(batch)
        problems = [_problem(item.tests or {}, item.gold or "") for item in batch]
        outcomes = _codeexec().run_problems(problems, timeout=_VERIFY_TIMEOUT)
        for item, outcome in zip(batch, outcomes):
            undecided += outcome.status == "sandbox_error"
            if outcome.passed or outcome.status == "sandbox_error":
                kept.append(item)
    if undecided:
        logger.warning("%d reference solutions could not be run; their tasks are kept unverified", undecided)
    return kept[:wanted]


def _usable(
    source: _Source, items: Sequence[_Item], seed: int, taken: set[str], max_chars: int
) -> tuple[list[_Item], dict[int, tuple[str, int | None]]]:
    """The items a source can use, in the order of its shuffle, and their user turns by `id(item)`.

    New questions, none of the brake's, within length. A source of the pool keeps at most `per_group` items
    of a group, the first that come; an evaluation source leaves that limit to the choice of its cells.
    """
    order = list(items)
    derive_rng(seed, "pool", source.basis).shuffle(order)
    usable: list[_Item] = []
    turns: dict[int, tuple[str, int | None]] = {}
    seen: set[str] = set()
    groups: Counter[str] = Counter()
    for found in order:
        item = source.adapt(found) if source.adapt is not None else found
        if item is None:
            continue
        key = text_key(_identity(item))
        if not key or key in taken or key in seen or is_benchmark_item(_identity(item)):
            continue
        if _in_slice(item) or is_brake_question(_identity(item)):  # they belong to the brake data
            continue
        if not source.evaluation and item.group and 0 < source.per_group <= groups[item.group]:
            continue
        turn, budget = _turn(item, source.kind)
        if not _MIN_CHARS <= len(turn) <= max_chars:
            continue
        seen.add(key)
        groups[item.group] += 1
        turns[id(item)] = (turn, budget)
        usable.append(item)
    return usable, turns


def _choose(
    source: _Source, items: Sequence[_Item], count: int, seed: int, taken: set[str], max_chars: int, verify_code: bool
) -> list[tuple[_Item, str, int | None]]:
    """`count` items of a source with their user turns: new questions, none of the brake's, within length.

    `taken` holds the questions of the pool so far and is extended by what is chosen here.
    """
    usable, turns = _usable(source, items, seed, taken, max_chars)
    if verify_code and any(item.check == "code" for item in usable):
        chosen = _passing(usable, count)
    else:
        chosen = _evenly(usable, count)
    taken.update(text_key(_identity(item)) for item in chosen)
    return [(item, *turns[id(item)]) for item in chosen]


def _cells(items: Sequence[_Item], per_cell: int, per_group: int) -> list[_Item]:
    """Up to `per_cell` of `items` for every cell, a stratum at a layer, in their order.

    The cell with the fewest items chooses first and at most `per_group` items of a group are taken (0: no
    limit). A cell that is short is filled as far as its items reach, and no other cell makes up for it.
    """
    cells: dict[tuple[str, str], list[int]] = {}
    for position, item in enumerate(items):
        cells.setdefault((item.stratum, item.layer), []).append(position)
    groups: Counter[str] = Counter()
    chosen: list[int] = []
    for cell in sorted(cells, key=lambda cell: (len(cells[cell]), cell)):
        left = per_cell
        for position in cells[cell]:
            group = items[position].group
            if left <= 0:
                break
            if group and 0 < per_group <= groups[group]:
                continue
            groups[group] += 1
            chosen.append(position)
            left -= 1
    return [items[position] for position in sorted(chosen)]


def _choose_apart(
    source: _Source, items: Sequence[_Item], per_cell: int, seed: int, taken: set[str], max_chars: int,
    held: Iterable[_Item],
) -> list[tuple[_Item, str, int | None]]:  # fmt: skip
    """The items of an evaluation source with their user turns: `per_cell` for every answer at every layer.

    `held` are the items that the sources of the pool read from the same dataset. No item is chosen from a
    group of theirs or shares its text with one of them, whichever of them the pool took: a ProofWriter
    theory is on one side only. `taken` is used and extended as in `_choose`.
    """
    groups: set[str] = set()
    texts: set[str] = set()
    for item in held:
        groups.add(item.group)
        texts.add(item.shared)
    shared = {text_key(text) for text in texts if text}
    apart = [
        item for item in items
        if not (item.group and item.group in groups) and not (item.shared and text_key(item.shared) in shared)
    ]  # fmt: skip
    usable, turns = _usable(source, apart, seed, taken, max_chars)
    chosen = _cells(usable, per_cell, source.per_group)
    wanted = per_cell * len({(item.stratum, item.layer) for item in items})
    if len(chosen) < wanted:  # a cell is short: it stays short
        logger.warning("%s: %d of the %d requested records are available", source.evaluation, len(chosen), wanted)
    taken.update(text_key(_identity(item)) for item in chosen)
    return [(item, *turns[id(item)]) for item in chosen]


def _apportion(count: int, sizes: Mapping[str, int]) -> dict[str, int]:
    """Whole numbers in proportion to `sizes` that add up to `count` (largest remainders first)."""
    total = sum(sizes.values())
    exact = {name: count * size / total if total else 0.0 for name, size in sizes.items()}
    parts = {name: int(value) for name, value in exact.items()}
    by_remainder = sorted(sizes, key=lambda name: (parts[name] - exact[name], name))
    for name in by_remainder[: count - sum(parts.values())] if total else ():
        parts[name] += 1
    return parts


def _split(
    rows: Sequence[tuple[_Item, str, int | None]], kinds: Sequence[str], held: Mapping[str, Mapping[str, int]]
) -> list[str]:
    """The split of every row: a group goes to `test`, then `val`, while it fits, and to `train` otherwise.

    `kinds` names the kind of every row and `held[split][kind]` the room a split has for a kind: a group
    fits when the split has room for its rows of every kind.
    """
    members: dict[str, Counter[str]] = {}
    for index, (item, _, _) in enumerate(rows):
        members.setdefault(item.group or f"row {index}", Counter())[kinds[index]] += 1
    sizes: dict[str, Counter[str]] = {split: Counter() for split in SPLITS}
    assigned: dict[str, str] = {}
    splits = []
    for index, (item, _, _) in enumerate(rows):
        group = item.group or f"row {index}"
        if group not in assigned:
            fitting = [
                split for split in ("test", "val")
                if all(sizes[split][kind] + count <= held[split].get(kind, 0) for kind, count in members[group].items())
            ]  # fmt: skip
            assigned[group] = fitting[0] if fitting else "train"
            sizes[assigned[group]].update(members[group])
        splits.append(assigned[group])
    return splits


def _paced(keys: Sequence[str]) -> list[int]:
    """The positions of `keys` in an order in which every key takes its turn at the pace of its frequency.

    Any opening stretch of the result holds the keys in about the proportions of the whole: equally frequent
    keys in equal numbers, to within one. The positions of one key keep their order.
    """
    sizes: Counter[str] = Counter(keys)
    seen: Counter[str] = Counter()
    ranked = []
    for position, key in enumerate(keys):
        ranked.append(((seen[key] + 0.5) / sizes[key], key, position))
        seen[key] += 1
    return [position for _, _, position in sorted(ranked)]


def _offered(rows: Sequence[tuple[_Item, str, int | None]]) -> list[int]:
    """The positions of the rows of a source in the order in which the held-out splits take them.

    The strata take turns and, inside a stratum, its layers. The rows as they were chosen would not do: the
    items of a frequent answer stand early in the order of a source, so its first rows are mostly that answer.
    """
    strata: dict[str, list[int]] = {}
    for position, (item, _, _) in enumerate(rows):
        strata.setdefault(item.stratum, []).append(position)
    ordered = [
        (name, positions[index])
        for name, positions in strata.items()
        for index in _paced([rows[position][0].layer for position in positions])
    ]
    return [ordered[index][1] for index in _paced([name for name, _ in ordered])]


def _divide(
    per_source: Mapping[str, Sequence[tuple[_Item, str, int | None]]], names: Sequence[str], kind: Mapping[str, str],
    room: Mapping[str, Mapping[str, int]],
) -> dict[str, list[str]]:  # fmt: skip
    """The split of every row of the sources `names`, which share `room` (see `_split`).

    Every source offers its rows in the order of `_offered`, the sources side by side at the pace of their
    sizes.
    """
    order = {name: _offered(per_source[name]) for name in names}
    members = sorted((rank / len(order[name]), name, index) for name in names for rank, index in enumerate(order[name]))
    rows = [per_source[name][index] for _, name, index in members]
    found = _split(rows, [kind[name] for _, name, _ in members], room)
    assigned = {name: [""] * len(order[name]) for name in names}
    for (_, name, index), split in zip(members, found):
        assigned[name][index] = split
    return assigned


def _held_out(wanted: int | Mapping[str, int], totals: Mapping[str, int]) -> dict[str, int]:
    """Held-out records per kind: as given per kind, or one number divided over the kinds by their sizes."""
    if isinstance(wanted, Mapping):
        return {kind: int(wanted.get(kind, 0)) for kind in totals}
    return _apportion(int(wanted), totals)


def _splits(
    per_source: Mapping[str, Sequence[tuple[_Item, str, int | None]]], sources: Mapping[str, _Source],
    val: int | Mapping[str, int], test: int | Mapping[str, int],
) -> dict[str, list[str]]:  # fmt: skip
    """The split of every row of every source: each kind holds out its own records, in proportion to the sources.

    At most half of the records of a kind are held out. Sources whose items come in groups are split first,
    those of one dataset together, so that a group is in one split whichever of them holds its items; they
    may then hold out a few records more or fewer than their part, and the sources without groups hold out
    the rest, so the totals per kind are exact. A source gives its rows in the order of `_offered`, so what
    it holds out has its answers in the proportions of the source.
    """
    kind = {name: sources[name].kind for name in per_source}
    sizes = {name: len(rows) for name, rows in per_source.items()}
    totals = {name: sum(size for other, size in sizes.items() if kind[other] == name) for name in KINDS}
    wanted = {"val": _held_out(val, totals), "test": _held_out(test, totals)}
    for name, total in totals.items():
        asked = wanted["val"][name] + wanted["test"][name]
        scale = min(1.0, (total // 2) / asked) if asked else 0.0
        for split in wanted:
            wanted[split][name] = int(wanted[split][name] * scale)
    parts = {
        split: {
            name: part
            for of_kind in KINDS
            for name, part in _apportion(
                wanted[split][of_kind], {other: size for other, size in sizes.items() if kind[other] == of_kind}
            ).items()
        }
        for split in wanted
    }
    assigned: dict[str, list[str]] = {}
    grouped = {sources[name].basis for name, rows in per_source.items() if any(item.group for item, _, _ in rows)}
    for basis in sorted(grouped):
        names = [name for name in per_source if sources[name].basis == basis]
        room = {
            split: {of_kind: sum(parts[split][name] for name in names if kind[name] == of_kind) for of_kind in KINDS}
            for split in parts
        }
        assigned.update(_divide(per_source, names, kind, room))
    for of_kind in KINDS:
        loose = {name: size for name, size in sizes.items() if kind[name] == of_kind and name not in assigned}
        left = {
            split: max(0, wanted[split][of_kind] - sum(
                found.count(split) for name, found in assigned.items() if kind[name] == of_kind
            ))
            for split in parts
        }  # fmt: skip
        shares = {split: _apportion(left[split], loose) for split in parts}
        for name in loose:
            room = {split: {of_kind: shares[split][name]} for split in parts}
            assigned.update(_divide(per_source, [name], kind, room))
    return assigned


def build_pool(
    sizes: dict[str, int] | None = None,
    seed: int = 0,
    val: int | Mapping[str, int] | None = None,
    test: int | Mapping[str, int] | None = None,
    max_chars: int = 2400,
    *,
    timeout: float = DEFAULT_TIMEOUT,
    verify_code: bool = True,
    test_depth: int | None = None,
) -> list[Record]:
    """Deterministic pool of prompt records with `train` / `val` / `test` splits stratified by source.

    Every record is `{"id": "<source>-<number>", "source", "split", "messages": [one user turn], "gold",
    "check", "kind", "budget", "domain"}`, with `labels` (label checks), `options` (the number of lettered
    options), `tests` (programming tasks) and `depth` (ProofWriter) where they apply; see the module text for
    the two kinds.
    `sizes` maps source names (`pool_sources()`) to the number of records wanted; a source that cannot be
    read, or a name that is not a source of this pool, is skipped and reported in `build_pool.skipped`.
    User turns hold 20 to `max_chars` characters; no question occurs twice in the pool. `val` and `test`
    say how many records are held out: per kind (`{"direct": 500, "free": 100}`, the default being
    `DEFAULT_VAL` and `DEFAULT_TEST`) or as one number that the kinds share by their sizes. Inside a kind
    they are taken from every source in proportion to its records (and scaled down if together they exceed
    half of the kind), inside a source from every answer in proportion to its records; a FOLIO story, a
    ProofWriter theory, a DROP passage and a ROPES situation stay in one split.

    After the pool come the records of the evaluation-only split `TEST_DEPTH`, when the pool has ProofWriter
    records: `test_depth` statements (default `DEFAULT_TEST_DEPTH`, 0 for none) of every label at every
    proof depth, from the test split of the dataset, in the format of the pool's ProofWriter records and
    numbered after them. They are not counted in `sizes`, `val` or `test`, and the records before them are
    the same with and without them. A cell that the dataset cannot fill stays short; if the test split
    cannot be read the split is left out and reported in `build_pool.skipped` under its name.

    The pool is a function of the arguments and of the rows the datasets deliver (`timeout` seconds per
    file). With `verify_code` the reference solutions of the programming tasks are run once
    (`scar_moe.eval.codeexec`) and tasks whose solution fails its own tests are left out; build the pool
    once per experiment and keep the file.
    """
    val = DEFAULT_VAL if val is None else val
    test = DEFAULT_TEST if test is None else test
    per_cell = DEFAULT_TEST_DEPTH if test_depth is None else int(test_depth)
    if per_cell < 0:
        raise ValueError(f"need test_depth >= 0, got {test_depth=}")
    for held in (val, test):
        counts = list(held.values()) if isinstance(held, Mapping) else [held]
        if any(count < 0 for count in counts) or (isinstance(held, Mapping) and not set(held) <= set(KINDS)):
            raise ValueError(f"need val, test >= 0, per kind of {KINDS} or as one number, got {val=}, {test=}")
    if max_chars < _MIN_CHARS:
        raise ValueError(f"need max_chars >= {_MIN_CHARS}, got {max_chars=}")
    wanted = dict(DEFAULT_SIZES if sizes is None else sizes)
    known = {source.name for source in _ORDER}
    skipped: list[tuple[str, str]] = [(name, "not a source of this pool") for name in wanted if name not in known]
    build_pool.skipped = skipped  # type: ignore[attr-defined]
    cache: dict[tuple[_File, ...], list[_Item]] = {}
    taken: set[str] = set()
    per_source: dict[str, list[tuple[_Item, str, int | None]]] = {}
    for source in _ORDER:
        count = int(wanted.get(source.name, 0))
        if count <= 0:
            continue
        try:
            items = _generated(count, seed) if source.name == FORGE else _rows(source, cache, timeout)
            rows = _choose(source, items, count, seed, taken, max_chars, verify_code)
        except Exception as error:  # noqa: BLE001 - a missing source must not stop the others
            reason = str(error) if isinstance(error, _hub.HubUnavailable) else repr(error)
            skipped.append((source.name, reason[:200]))
            logger.warning("%s is left out: %s", source.name, reason)
            continue
        if len(rows) < count:
            logger.warning("%s: %d of the %d requested records are available", source.name, len(rows), count)
        if rows:
            per_source[source.name] = rows
    sources = {source.name: source for source in _ORDER}
    split_of = _splits(per_source, sources, val, test)
    pool: list[Record] = []
    for name, rows in per_source.items():
        for index, (item, turn, budget) in enumerate(rows):
            pool.append(_record(sources[name], index, split_of[name][index], item, turn, budget))
    random.Random(seed).shuffle(pool)
    apart = _DEPTH_TEST
    if per_cell > 0 and apart.name in per_source:  # after the pool, which is the same with and without it
        try:
            read = [cache.get(source.files, ()) for source in _ORDER if source.dataset == apart.dataset]
            held = (item for items in read for item in items)
            rows = _choose_apart(apart, _rows(apart, cache, timeout), per_cell, seed, taken, max_chars, held)
        except Exception as error:  # noqa: BLE001 - the pool is complete without its further test set
            reason = str(error) if isinstance(error, _hub.HubUnavailable) else repr(error)
            skipped.append((apart.evaluation, reason[:200]))
            logger.warning("%s is left out: %s", apart.evaluation, reason)
            rows = []
        first = len(per_source[apart.name])
        pool += [_record(apart, first + index, apart.evaluation, *row) for index, row in enumerate(rows)]
    return pool


def _record(source: _Source, index: int, split: str, item: _Item, turn: str, budget: int | None) -> Record:
    """The record of an item: the keys that every record has, then those of its kind of answer."""
    record: Record = {
        "id": f"{source.name}-{index:05d}", "source": source.name, "split": split,
        "messages": [{"role": "user", "content": turn}], "gold": item.gold, "check": item.check,
        "kind": source.kind, "budget": budget, "domain": item.domain or source.domain,
    }  # fmt: skip
    if item.labels:
        record["labels"] = list(item.labels)
    if item.options:
        record["options"] = len(item.options)
    if item.tests:
        record["tests"] = item.tests
    if item.depth is not None:
        record["depth"] = item.depth
    return record


def _forge_rows(n: int, seed: int) -> list[Record]:
    """The generated rows of the legacy pool, in the generator's order.

    Kept because the ids of that pool are read by position (`forge-00000` is a causal story, `forge-00001`
    a logic one, ...); this pool names the domain in the record instead.
    """
    rows = []
    for triplet in generate_triplets(n, seed=FORGE_SEED + seed, domains=("causal", "logic")):
        verdict = triplet.positive.split(".")[0].strip()
        gradable = verdict.lower() in ("yes", "no")
        rows.append({"source": FORGE, "prompt": triplet.prompt, "gold": verdict if gradable else None,
                     "check": "label" if gradable else None})  # fmt: skip
    return rows


# --------------------------------------------------------------------------- grading

_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_BOLD = re.compile(r"\*\*(.+?)\*\*", re.S)
_BOXED = re.compile(r"\\boxed\s*\{((?:[^{}]|\{[^{}]*\})*)\}")
_CHECK_LINE = re.compile(r"(?im)^[\s>*_#-]*(?:quick\s+|sanity\s+)?(?:check|verification|verify|double[- ]check)\b")
_OPTION = re.compile(
    r"(?<![A-Za-z])([A-E])(?=\s*(?:\)|\.|:|,|$|[-–—]))|(?:option|answer|choice)\s*(?:is)?\s*:?\s*\(?([A-E])\b", re.I
)
_LETTER = re.compile(r"\b([A-E])\b")
_FENCE = re.compile(r"```([^\n`]*)\n(.*?)```", re.S)
_TEXT_WRAPPER = re.compile(r"\\(?:text|textbf|textit|mathrm|mathbf|mathit|boxed)\s*\{([^{}]*)\}")
_PYTHON_TAGS = {"", "python", "py", "python3", "python2", "python3.12"}
#: What an answer budget is counted in when there is no tokenizer: words and runs of punctuation.
_PIECE = re.compile(r"\w+|[^\w\s]+")


def _numbers(text: str) -> list[float]:
    values = []
    text = text.replace("{,}", ",").replace("\\,", "")  # LaTeX thousands separators: 7{,}500 and 7\,500
    for found in _NUMBER.findall(text.replace("$", "")):
        try:
            values.append(float(found.replace(",", "").rstrip(".")))
        except ValueError:
            pass
    return values


def _final_spans(text: str) -> list[str]:
    """Where a worked answer states its result: the last `\\boxed{}`, else the bold spans that are not headings."""
    boxed = _BOXED.findall(text)
    if boxed:
        return [boxed[-1]]
    return [span for span in _BOLD.findall(text) if not span.strip().endswith(":")]


def _before_check(text: str) -> str:
    """The text without trailing verification lines ("Check: 8 x 125 = 1000 ..."), unless nothing else is left."""
    found = _CHECK_LINE.search(text)
    body = text[: found.start()] if found else text
    return body if body.strip() else text


def _lenient(gold: str, check: str, answer: str) -> bool | None:
    """Grade of a free-text answer by the result it states (the rule of legacy)."""
    text = answer.strip()
    if check == "number":
        try:
            target = float(gold)
        except ValueError:
            return False
        for span in reversed(_final_spans(text)):  # the stated result may hold other numbers ("$90 after 5 days")
            values = _numbers(span)
            if values:
                return any(abs(value - target) < 1e-6 for value in values)
        values = _numbers(_before_check(text))
        return bool(values) and abs(values[-1] - target) < 1e-6
    if check == "choice":
        for span in reversed(_final_spans(text)):
            found = _OPTION.search(span.strip())
            if found:
                return (found.group(1) or found.group(2)).upper() == gold
        letters = _LETTER.findall(_before_check(text))
        return bool(letters) and letters[-1] == gold
    if check == "label":
        words = re.findall(r"[A-Za-z]+", text)
        options = {word.lower() for word in (*FOLIO_LABELS, *YES_NO)}
        verdicts = [word.lower() for word in words if word.lower() in options]
        return bool(verdicts) and verdicts[0] == gold.lower()
    if check == "alias":
        lowered = text.lower()
        return any(alias.lower() in lowered for alias in gold.split("|") if alias)
    return None


def _same_number(content: str, gold: str) -> bool:
    """Whether the boxed `content` is the number `gold` (units, currency signs and separators aside)."""
    try:
        from scar_moe.eval.mathnorm import is_equiv

        if is_equiv(content, gold, use_sympy=False):
            return True
    except Exception:  # noqa: BLE001 - an expression the comparison cannot read is settled by its digits
        pass
    values = _numbers(content)
    try:
        return len(values) == 1 and abs(values[0] - float(gold)) < 1e-6
    except ValueError:
        return False


def _names(content: str, gold: str) -> bool:
    """Whether the boxed `content` is one of the accepted answers, or names one with at most three more words."""
    for _ in range(4):
        content, changed = _TEXT_WRAPPER.subn(r"\1", content)
        if not changed:
            break
    given = text_key(content).split()
    for alias in gold.split("|"):
        wanted = text_key(alias).split()
        if not wanted or len(given) > len(wanted) + 3:
            continue
        spans = (given[at : at + len(wanted)] for at in range(len(given) - len(wanted) + 1))
        if any(span == wanted for span in spans) and ("or" not in given or "or" in wanted):
            return True
    return False


def _opening(answer: str, budget: int) -> str:
    """The answer up to its `budget`-th word or run of punctuation: no less than as many tokens show."""
    end = 0
    for count, match in enumerate(_PIECE.finditer(answer), start=1):
        end = match.end()
        if count >= budget:
            break
    return answer[:end]


def _read(record: Mapping[str, Any], text: str) -> bool | None:
    """Whether the answer that the parser of the record's answer type reads in `text` is the gold; None if none."""
    protocol, gold, check = _direct(), str(record["gold"]), record["check"]
    if check == "label":
        found = protocol.parse_label(text, [str(label) for label in record.get("labels") or YES_NO])
        return None if found is None else found.casefold() == gold.casefold()
    if check == "choice":
        found = protocol.parse_letter(text, int(record.get("options") or 5))
        return None if found is None else found == gold
    content = protocol.parse_boxed(text)
    if content is None:
        return None
    return _same_number(content, gold) if check == "number" else _names(content, gold)


def _strict(record: Mapping[str, Any], answer: str) -> bool:
    """Grade of a direct answer: what the parser of its answer type reads must be the gold.

    The opening of the answer is read first (as many words and punctuation marks as the record's budget has
    tokens), then the whole answer: a model that gives its verdict and goes on to explain it has answered,
    and the eval side reads its answers in the same order. An answer in which nothing can be read is wrong.
    """
    budget = int(record.get("budget") or 0)
    for text in dict.fromkeys([_opening(answer, budget), answer] if budget > 0 else [answer]):
        verdict = _read(record, text)
        if verdict is not None:
            return verdict
    return False


def _parsed(source: str) -> ast.Module | None:
    """The syntax tree of Python source, or None if it is not Python (warnings about its literals are dropped)."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


def _blocks(answer: str) -> list[str]:
    """The Python code blocks of an answer, or the whole answer if it is a program without fences."""
    blocks = [code for tag, code in _FENCE.findall(answer) if (tag.strip().split() or [""])[0].lower() in _PYTHON_TAGS]
    if blocks or "```" in answer:
        return [block for block in blocks if block.strip()]
    tree = _parsed(answer)
    if tree is None:
        return []
    defines = any(isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)) for node in tree.body)
    return [answer] if defines or "print(" in answer else []


def _programs(answer: str, style: str) -> list[str]:
    """The programs an answer may stand for, likeliest first, at most `_MAX_PROGRAMS`.

    A worked answer shows its solution in one block and often adds examples in others. For a function with
    assert tests the blocks that define something are tried one by one, then all blocks together; for a
    program with standard input the blocks that read input come first.
    """
    blocks = _blocks(answer)
    if style == "assert":
        ranked = [block for block in blocks if re.search(r"(?m)^\s*(?:def|class)\s", block) or "lambda" in block]
        ranked.append("\n\n".join(blocks))
    else:
        reads = [block for block in blocks if "input(" in block or "stdin" in block]
        ranked = reads + [block for block in blocks if block not in reads]
    unique = list(dict.fromkeys(block for block in ranked if block.strip()))
    return unique[:_MAX_PROGRAMS]


def _problem(tests: Mapping[str, Any], program: str) -> Any:
    """The job that runs `program` against `tests` (`codeexec.Problem`).

    Assert tests are appended to the program, which then prints a sentinel; what the program prints itself
    is swallowed and its `__main__` block is not run, so that only the assertions decide.
    """
    cases = list(tests.get("cases") or [])
    if tests.get("style") == "assert":
        text = (
            "import io as _scar_io, sys as _scar_sys\n"
            "_scar_stdout, _scar_sys.stdout = _scar_sys.stdout, _scar_io.StringIO()\n"
            "__name__ = '__scar_candidate__'\n"
            f"{program}\n\n{tests.get('setup') or ''}\n" + "\n".join(str(case) for case in cases) + "\n"
            f"_scar_sys.stdout = _scar_stdout\nprint({_SENTINEL!r})\n"
        )
        return _codeexec().Problem(text, public_tests=[{"input": "", "output": _SENTINEL, "testtype": "stdin"}])
    listed = [{"input": str(case["input"]), "output": str(case["output"]), "testtype": "stdin"} for case in cases]
    return _codeexec().Problem(program, public_tests=listed)


def _called(cases: Iterable[object]) -> set[str]:
    """Names that assert tests call and that are not built in: what the program under test has to provide."""
    names: set[str] = set()
    for tree in filter(None, (_parsed(str(case)) for case in cases)):
        names.update(
            node.func.id for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        )
    return {name for name in names if not hasattr(builtins, name)}


def _provides(program: str, wanted: set[str]) -> bool:
    """Whether `program` defines, assigns or imports one of the names in `wanted` (True if it cannot be parsed).

    The runner puts the usual modules in scope (`from math import *` and others), so a test such as
    `assert lcm(4, 6) == 12` would pass against a program that never defines `lcm`.
    """
    tree = _parsed(program) if wanted else None
    if tree is None:
        return True  # nothing to provide, or not Python: the run reports the syntax error
    bound: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            bound.update((alias.asname or alias.name).split(".")[0] for alias in node.names)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
    return not bound.isdisjoint(wanted)


def _runs(record: Mapping[str, Any], answer: str) -> bool:
    """Whether a program of the answer passes the tests of the record's dataset."""
    tests = record.get("tests")
    if not isinstance(tests, Mapping) or not tests.get("cases"):
        return False
    style = str(tests.get("style"))
    wanted = _called(tests["cases"]) - _called([tests.get("setup") or ""]) if style == "assert" else set()
    for program in _programs(answer, style):
        if not _provides(program, wanted):
            continue
        outcome = _codeexec().run_problem(_problem(tests, program), timeout=_TEST_TIMEOUT)
        if outcome.status == "sandbox_error":
            logger.warning("%s: the tests could not be run (%s)", record.get("id"), outcome.detail)
        if outcome.passed:
            return True
    return False


def grade(record: Record, answer: str) -> bool | None:
    """Automatic grade of an answer; `None` only when the record has nothing to check it against.

    `direct` records are graded strictly (the parsers of `scar_moe.eval.direct`; an unreadable answer is
    wrong), programming tasks by running the tests of their dataset (True or False, never `None`), and the
    free-text answers to plain questions, and to the records of legacy, leniently by the result they state.
    """
    check = record.get("check")
    if check == "code":
        return _runs(record, str(answer))
    gold = record.get("gold")
    if not gold or not check:
        return None
    if record.get("kind") == DIRECT:
        return _strict(record, str(answer))
    return _lenient(str(gold), str(check), str(answer))


def gold_answer(record: Mapping[str, Any]) -> str | None:
    """The gold of a record written as an answer, or `None` if it has none.

    A direct record gets the answer its instruction asks for: the label, the option letter, or the first
    accepted answer in `\\boxed{}`. A plain question gets the bare gold and a programming task its
    reference solution in a code block. `grade` accepts every text returned here.
    """
    gold, check = record.get("gold"), record.get("check")
    if not gold or not check:
        return None
    if check == "code":
        return f"```python\n{gold}\n```"
    first = str(gold).split("|")[0] if check == "alias" else str(gold)
    if record.get("kind") == DIRECT and check in {"number", "alias"}:
        return f"\\boxed{{{first}}}"
    return first


# --------------------------------------------------------------------------- reporting


def _quantiles(values: Iterable[int]) -> dict[str, int]:
    ordered = sorted(values)
    if not ordered:
        return {}
    at = {"min": 0.0, "q25": 0.25, "median": 0.5, "q75": 0.75, "q90": 0.9, "max": 1.0}
    return {name: ordered[round(share * (len(ordered) - 1))] for name, share in at.items()}


_PROOF_STATEMENT = re.compile(r"\AFacts and rules:\n.*\nStatement: ([^\n]*)\nUsing only these facts and rules", re.S)
_NEGATION = re.compile(r"\bnot\b")  # the one form of negation in the statements of the dataset


def negation_shortcut(record: Mapping[str, Any]) -> str | None:
    """The answer that the wording of a ProofWriter statement suggests by itself; None for any other record.

    Under the open-world rule a statement without a negation is True or Unknown and one with a negation
    ("is not", "does not") is False or Unknown, unless its theory holds negated facts: the shortcut says
    `True` to the first and `False` to the second, without reading the theory. The share of a set of
    records on which that is the gold is the level that an accuracy on the set has to be read against
    (about two thirds where the three labels are balanced, not one third).
    """
    found = _PROOF_STATEMENT.match(str(record["messages"][0]["content"]))
    if found is None:
        return None
    return PROOF_LABELS[1] if _NEGATION.search(found.group(1)) else PROOF_LABELS[0]


def _by_depth(cells: Mapping[tuple[str, int], int]) -> dict[str, dict[str, int]]:
    """`{answer: {depth: count}}` of `{(answer, depth): count}`, answers and depths in rising order."""
    table: dict[str, dict[str, int]] = {}
    for (answer, depth), count in sorted(cells.items()):
        table.setdefault(answer, {})[str(depth)] = count
    return table


def _apart(records: Sequence[Record]) -> dict[str, Any]:
    """Counts of the records of an evaluation-only split.

    Its `records`, their `sources` and `checks`, the `golds` of closed answers and their table by depth
    (`depths`), quantiles of the length of the user turns (`characters`) and, when all of them are
    ProofWriter statements, `negation_shortcut`: the share on which that shortcut gives the gold, overall
    (`accuracy`) and at every depth (`by_depth`).
    """
    closed = [record for record in records if record.get("check") in {"label", "choice"}]
    cells = Counter((str(record["gold"]), int(record["depth"])) for record in closed if record.get("depth") is not None)
    found: dict[str, Any] = {
        "records": len(records),
        "sources": dict(sorted(Counter(str(record["source"]) for record in records).items())),
        "checks": dict(sorted(Counter(str(record.get("check") or "none") for record in records).items())),
        "golds": dict(sorted(Counter(str(record["gold"]) for record in closed).items())),
        "depths": _by_depth(cells),
        "characters": _quantiles(len(record["messages"][0]["content"]) for record in records),
    }
    said = [negation_shortcut(record) for record in records]
    if records and None not in said:
        right: Counter[int] = Counter()
        asked: Counter[int] = Counter()
        for record, answer in zip(records, said):
            asked[int(record.get("depth") or 0)] += 1
            right[int(record.get("depth") or 0)] += answer == record["gold"]
        found["negation_shortcut"] = {
            "accuracy": round(sum(right.values()) / len(records), 4),
            "by_depth": {str(depth): round(right[depth] / asked[depth], 4) for depth in sorted(asked)},
        }
    return found


def summarize(records: Iterable[Record]) -> dict[str, Any]:
    """Counts of a pool: records per split, kind, grader and source, the golds of closed answers, prompt lengths.

    `sources[name]` holds `records`, `kind`, `splits`, `checks`, `golds` (how often each label or letter is
    the gold), `split_answers` (the same inside every split, and for the other records how often each check
    occurs: what the held-out splits are balanced on), `domains`, and the dataset and licence the source
    stands for; a source whose records carry a `depth` also has `depths`, the table of its answers by depth
    (`depths[gold][depth]`). `split_kinds[split]` counts the kinds inside a split; `characters[kind]` gives
    quantiles of the length of the user turns.

    `direct_train` says what one pass over the direct training records is made of: their number, the
    characters of their user turns, and for every source its `records` and `characters` with their shares
    (`record_share`, `character_share`), the source with the most characters first. A pass teaches one
    label per record and costs about in proportion to the characters.

    The records of an evaluation-only split (`EVALUATION_ONLY`) are not part of the pool and of none of
    these counts: `evaluation_only[split]` holds theirs (see `_apart`), so a split that is named there is
    one that nothing may be trained or validated on.
    """
    known = pool_sources()
    summary: dict[str, Any] = {
        "records": 0, "splits": dict.fromkeys(SPLITS, 0), "kinds": {}, "split_kinds": {}, "checks": {}, "budgets": {},
        "sources": {},
    }  # fmt: skip
    lengths: dict[str, list[int]] = {}
    passes: dict[str, list[int]] = {}  # per source: its direct training records and their characters
    apart: dict[str, list[Record]] = {}
    for record in records:
        name, split, kind = record["source"], record["split"], record.get("kind") or "none"
        if split in EVALUATION_ONLY:
            apart.setdefault(split, []).append(record)
            continue
        check = record.get("check") or "none"
        entry = summary["sources"].setdefault(name, {
            "records": 0, "kind": kind, "splits": dict.fromkeys(SPLITS, 0), "checks": {}, "golds": {},
            "split_answers": {each: {} for each in SPLITS}, "domains": {},
            "dataset": known.get(name, {}).get("dataset"), "licence": known.get(name, {}).get("licence"),
        })  # fmt: skip
        for counts in (summary, entry):
            counts["records"] += 1
            counts["splits"][split] = counts["splits"].get(split, 0) + 1
            counts["checks"][check] = counts["checks"].get(check, 0) + 1
        summary["kinds"][kind] = summary["kinds"].get(kind, 0) + 1
        inside = summary["split_kinds"].setdefault(split, {})
        inside[kind] = inside.get(kind, 0) + 1
        budget = str(record.get("budget"))
        summary["budgets"][budget] = summary["budgets"].get(budget, 0) + 1
        domain = str(record.get("domain"))
        entry["domains"][domain] = entry["domains"].get(domain, 0) + 1
        answer = check
        if check in {"label", "choice"}:
            answer = str(record["gold"])
            entry["golds"][answer] = entry["golds"].get(answer, 0) + 1
        answers = entry["split_answers"].setdefault(split, {})
        answers[answer] = answers.get(answer, 0) + 1
        if record.get("depth") is not None:
            cells = entry.setdefault("depths", {})
            cells[answer, int(record["depth"])] = cells.get((answer, int(record["depth"])), 0) + 1
        length = len(record["messages"][0]["content"])
        lengths.setdefault(kind, []).append(length)
        if kind == DIRECT and split == "train":
            counted = passes.setdefault(name, [0, 0])
            counted[0] += 1
            counted[1] += length
    for entry in summary["sources"].values():
        entry["split_answers"] = {each: dict(sorted(found.items())) for each, found in entry["split_answers"].items()}
        if "depths" in entry:
            entry["depths"] = _by_depth(entry["depths"])
    kinds = summary["split_kinds"]  # the splits in their order, then any other name a record carries
    summary["split_kinds"] = {each: dict(sorted(kinds[each].items())) for each in (*SPLITS, *kinds) if each in kinds}
    summary["characters"] = {kind: _quantiles(values) for kind, values in lengths.items()}
    records, characters = (sum(counted[position] for counted in passes.values()) for position in (0, 1))
    summary["direct_train"] = {
        "records": records, "characters": characters,
        "sources": {
            name: {
                "records": count, "record_share": round(count / records, 4),
                "characters": length, "character_share": round(length / characters, 4),
            }
            for name, (count, length) in sorted(passes.items(), key=lambda entry: (-entry[1][1], entry[0]))
        },
    }  # fmt: skip
    summary["evaluation_only"] = {split: _apart(apart[split]) for split in EVALUATION_ONLY if split in apart}
    return summary
