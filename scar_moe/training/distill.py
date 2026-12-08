"""legacy, answer path: the base model's `reasoning_effort="high"` answers distilled into the adapter at `"off"`.

The teacher is the frozen base model answering a prompt after writing out its reasoning; the student is the same
model with the adapter, reading the prompt with the reasoning switched off and scored on the teacher's answer:

    teacher sequence = chat(messages, "high") + gen_ids          (reasoning, `</think>`, answer, `<|im_end|>`)
    answer           = gen_ids[think_end + 1:]                   (everything after `</think>`)
    student sequence = chat(messages, "off") + answer            (the "off" prompt already ends with `</think>`)

Both sequences end with the same answer tokens, each predicted from the token before it, so the teacher's
next-token distribution at an answer position is the target of the student at the matching position. A shard keeps
the student sequence with its trunk state and, for every answer token, the teacher's top-64 log-probabilities and
the mass of the rest (`chunked.topk_targets`); the loss is `CE + mu * KL(teacher || student)` on answer tokens.

What the real-model runs of legacy changed here :

- the commit gain `rho` collapsed to 0.03 when it was trained with the write paths. It is now chosen once, by a
  training-free sweep on validation shards (`sweep_rho`), and stays frozen;
- the falsifier is a pure critic, so the answer path is exactly the groups `bridge`, `relay_organ` and `aim`, and
  nothing else may move in this stage (`train_answer_path` checks it);
- the same loop, loss, sampling and schedule train a plain LoRA of the same size (`train_lora`), and
  `evaluate_distill` scores base model, adapter and LoRA on the same answer tokens, paired with the base model.

What the audit of legacy changed :

- records have a `kind`, which says what their answer is and what is asked of the student on it:
  `gold`: the canonical text of a gold label followed by the end of the turn; cross-entropy, nothing else. This
  is how a direct answer is taught (architecture: every direct record of the pool, a question with an exact grader
  whose user turn ends with an instruction to answer in a few tokens) and how a domain organ learns its task
  (D4). The model at reasoning effort high is the reference such a student is measured against, not the source
  of its targets: where it solves a record its verdict is the gold label, at the price of a long generation.
  `direct`: the same question with a teacher's answer as the target - the teacher reasoned at effort high, and
  the first `budget` tokens of its answer, where the direct track reads an answer, are taught with
  `CE + mu * KL(teacher || student)` (`grade_direct`, `clip_answer`); kept as an option.
  `free`: an ordinary prompt with the base model's own answer at effort off; the student must not move away from
  the base model there (`lam * KL(base || student)`, no cross-entropy): learn to answer directly when asked to,
  change nothing else;
- a training step is one batch of `gold` (or `direct`) records and, with `free_shards`, one batch of `free`
  records, each with its own forward and backward pass before the one optimiser step. Each term is the mean
  over the scored rows of its own batch and the step minimises `L_direct + lam * L_free`: a direct batch has a
  few loss rows per record and a free one hundreds, and neither count enters the other's term. Both walks are
  seeded and belong to the data, not to the system, so every variant of the adapter and the LoRA baseline see
  the same batches in the same order with the same loss rows;
- the labels of the training records are balanced inside every source (`balance_labels`), a direct answer is
  read by its first `budget` tokens wherever one is graded (`direct_budget`, `read_answer`, `answer_records`);
- the answer path comes in two variants (`ANSWER_VARIANTS`): `lean` trains the aim organ alone, on every row, with
  a relay that runs on decision rows only and commits nothing (gain 0, one cycle: it serves the critic); `deep`
  adds a bridge that starts as the identity and the relay organ, with the commit gain fixed at 1 - no sweep
  chooses it any more. In both the relay runs in training on exactly the rows it runs on at inference (the
  decision rows; for `deep` also the rows the entry gate selects): no row is forced because it is an answer row,
  and nothing explores. `identity_check` verifies that a fresh adapter leaves the validation loss where the base
  model has it, and `choose_variant` is the adoption rule, on the loss of the direct validation records.
"""

from __future__ import annotations

import glob
import json
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

from .batches import DECISION_WINDOW, Batch, BatchCycle, as_batches, decision_rows, labelled_rows, lm_targets
from .batches import prediction_mask, sample_rows, valid_mask
from .chunked import DEFAULT_CHUNK, label_nll, label_nll_and_kl, label_statistics
from .common import (
    ALL_PARAMETERS,
    LOSS_ROWS,
    RELAY_ROWS,
    FitResult,
    LossFn,
    RelayUsage,
    Selectors,
    TrainLog,
    check_runner,
    count_parameters,
    fit,
    frozen,
    inference,
    resolve_parameters,
    supports_session,
    warmup_cosine,
)
from .runner import FullRunner, Runner
from .shards import ANSWER_OFFSETS, TEACHER_TARGETS, step_slices, trunk_shard
from .relay_training import teacher_targets

if TYPE_CHECKING:
    from ..model import ScarMoE

#: The answer path of the adapter in legacy : what the distillation stage trains, where it exists.
ANSWER_GROUPS = ("bridge", "relay_organ", "aim")
SPLITS = ("train", "val", "test")
MIN_ANSWER, MAX_ANSWER = 2, 400  # answer length in tokens, the closing `<|im_end|>` included
RHO_GRID = (0.0, 0.1, 0.15, 0.25, 0.35, 0.5)
ANSWER_RELAY = "answer"  # `force_relay` value: the relay is forced on exactly the positions that predict the answer
DIRECT, FREE, GOLD = "direct", "free", "gold"
KINDS = (DIRECT, FREE, GOLD)  # what a record's answer is: the teacher's, the base model's own, a gold label
DEEP_MARGIN, DEEP_Z = 0.01, -3.0  # `deep` is adopted over `lean` only if it is this much better, this surely
IDENTITY_TOLERANCE = 0.002  # nats by which a fresh adapter may move the validation loss 

ChatFn = Callable[[Sequence[Mapping[str, Any]], str], Sequence[int]]  # (messages, reasoning effort) -> prompt ids
Activation = Callable[[Batch], AbstractContextManager[Any]]  # how a system is switched on for one batch


# ---------------------------------------------------------------------------------------------- teacher records
@dataclass(frozen=True)
class TeacherRecord:
    """One prompt answered by the teacher (a line of `teacher_*.jsonl`).

    `gen_ids` are the generated tokens after the generation prompt, `think_end` the index of `</think>` in them
    (`-1` when the teacher was itself run with the reasoning off, so that everything it wrote is the answer),
    `finished` whether the generation ended by itself. `correct` is the automatic grade where the prompt has a
    checkable `gold`, else `None`. `kind` says what the answer is (`KINDS`; a line without one is `direct`, as all
    of legacy was) and `budget` how many tokens a direct answer may take at inference, its end token included.
    Keys of the line this class does not know are kept in `extra`.
    """

    id: str
    source: str
    split: str
    messages: list[dict[str, Any]]
    gen_ids: list[int]
    think_end: int
    finished: bool
    gold: str | None = None
    correct: bool | None = None
    effort: str = "high"
    kind: str = DIRECT
    budget: int | None = None
    extra: dict[str, Any] = field(default_factory=dict, compare=False)

    @property
    def answer_ids(self) -> list[int]:
        """The tokens after `</think>`, the closing `<|im_end|>` included."""
        return self.gen_ids[self.think_end + 1 :]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TeacherRecord:
        known = {name for name in cls.__dataclass_fields__ if name != "extra"}
        missing = sorted({"id", "messages", "gen_ids", "think_end", "finished"} - set(data))
        if missing:
            raise ValueError(f"teacher record without {missing}: {sorted(data)}")
        values = {name: data[name] for name in known if name in data}
        values.setdefault("source", "unknown")
        values.setdefault("split", "train")
        values["gen_ids"] = [int(token) for token in values["gen_ids"]]
        values["think_end"] = int(values["think_end"])
        values["finished"] = bool(values["finished"])
        if values.get("effort") is None:
            values["effort"] = "high"
        if values.get("kind") is None:
            values["kind"] = DIRECT
        if values["kind"] not in KINDS:
            raise ValueError(f"teacher record {values['id']!r}: kind must be one of {KINDS}, got {values['kind']!r}")
        values["budget"] = None if values.get("budget") is None else int(values["budget"])
        return cls(**values, extra={key: value for key, value in data.items() if key not in known})

    def to_dict(self) -> dict[str, Any]:
        """The line of this record; `kind` and `budget` are written where they say something (not `direct`, set)."""
        record = {name: getattr(self, name) for name in self.__dataclass_fields__ if name != "extra"}
        if self.kind == DIRECT:
            del record["kind"]
        if self.budget is None:
            del record["budget"]
        return {**self.extra, **record}


def _paths(paths: str | Path | Iterable[str | Path]) -> list[Path]:
    """Files named by a path, a glob pattern or a list of either, in sorted order and without repeats."""
    items = [paths] if isinstance(paths, (str, Path)) else list(paths)
    found: list[Path] = []
    for item in items:
        text = str(item)
        matches = sorted(glob.glob(text)) if any(mark in text for mark in "*?[") else [text]
        found.extend(Path(match) for match in matches)
    return list(dict.fromkeys(found))


def read_teacher_records(
    paths: str | Path | Iterable[str | Path], report: dict[str, int] | None = None
) -> list[TeacherRecord]:
    """Teacher records from JSONL files (a path, a glob pattern such as `teacher_*.jsonl`, or a list of them).

    A prompt that occurs more than once (the generation driver was restarted) is kept once, a finished answer
    winning over an unfinished one. A line that does not parse - the last line of a file whose writer was
    interrupted - is skipped. `report` receives the counts (`files`, `lines`, `unreadable`, `duplicates`).
    """
    counts = {"files": 0, "lines": 0, "unreadable": 0, "duplicates": 0}
    records: dict[str, TeacherRecord] = {}
    for path in _paths(paths):
        counts["files"] += 1
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                counts["lines"] += 1
                try:
                    record = TeacherRecord.from_dict(json.loads(line))
                except (json.JSONDecodeError, ValueError, TypeError):
                    counts["unreadable"] += 1
                    continue
                previous = records.get(record.id)
                if previous is not None:
                    counts["duplicates"] += 1
                    if previous.finished or not record.finished:
                        continue
                records[record.id] = record
    if report is not None:
        report.update(counts)
    return list(records.values())


def write_teacher_records(path: str | Path, records: Iterable[TeacherRecord]) -> int:
    """Write records as JSON lines (the format `read_teacher_records` reads); returns the number written."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count


def filter_records(
    records: Iterable[TeacherRecord],
    *,
    min_answer: int = MIN_ANSWER,
    max_answer: int = MAX_ANSWER,
    drop_incorrect: bool = True,
    drop_ungraded: bool = False,
    split: str | None = None,
) -> tuple[list[TeacherRecord], dict[str, int]]:
    """The records worth distilling, and why the others were dropped.

    Kept: the generation finished, the reasoning was closed (`0 <= think_end < len(gen_ids)`; a teacher run with
    the reasoning off has none and is taken whole), the answer has at least `min_answer` tokens, with
    `drop_incorrect` it was not graded wrong (`correct is not False`) and with `drop_ungraded` it was graded at
    all (an answer nobody checked is not a target: architecture). The length of an answer decides only where nothing
    else says what counts of it: an answer without a `budget` (legacy) may have at most `max_answer` tokens. A
    direct answer with a budget is read and taught by its first `budget` tokens however long it goes on
    (`grade_direct` gives its grade, `clip_answer` the part that is a target), and a `free` record is the base
    model's own answer, where a prefix is enough: it only needs `min_answer` tokens and nobody has to have graded
    it (one that was graded wrong - a program that fails the tests of its dataset - is dropped like any other).
    `split` keeps one split only. The second value counts `kept` and each reason for dropping, the first that
    applies.
    """
    reasons = ("kept", "other_split", "unfinished", "no_answer", "short", "long", "incorrect", "ungraded")
    counts = dict.fromkeys(reasons, 0)
    kept = []
    for record in records:
        free = record.kind == FREE
        if split is not None and record.split != split:
            reason = "other_split"
        elif not record.finished and not free:
            reason = "unfinished"
        elif record.think_end >= len(record.gen_ids) or record.think_end < (-1 if record.effort == "off" else 0):
            reason = "no_answer"
        elif len(record.answer_ids) < min_answer:
            reason = "short"
        elif len(record.answer_ids) > max_answer and not free and record.budget is None:
            reason = "long"
        elif drop_incorrect and record.correct is False:
            reason = "incorrect"
        elif drop_ungraded and record.correct is None and record.kind == DIRECT:
            reason = "ungraded"
        else:
            reason = "kept"
            kept.append(record)
        counts[reason] += 1
    return kept, counts


def clip_answer(record: TeacherRecord, max_answer: int) -> TeacherRecord:
    """A record whose answer is its first `max_answer` tokens; the reasoning before it, if any, stays whole.

    A `free` record: a prefix of the base model's answer is as good a place to compare the two models as the
    whole of it. A `direct` record with `max_answer` = its budget: the verdict the teacher reached by reasoning
    stands in those tokens, and they alone are the target - what the teacher goes on to write is its way of
    explaining, which the student is not asked to copy . The end token is part of the answer only if
    it falls inside; a record that was cut is marked unfinished (filter first, then clip).
    """
    if max_answer < 1:
        raise ValueError(f"max_answer must be positive, got {max_answer}")
    if len(record.answer_ids) <= max_answer:
        return record
    return replace(record, gen_ids=record.gen_ids[: record.think_end + 1 + int(max_answer)], finished=False)


# ---------------------------------------------------------------------------------------------- direct answers
#: Answer type (`scar_moe.eval.direct.KINDS`) of a direct record by its grader (`check` of the pool).
ANSWER_TYPES = {"label": "yes_no", "choice": "letter", "number": "boxed", "alias": "boxed"}
_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
UNPARSED = "unparsed"  # the name of "no answer was read" in a distribution of predictions


def _field(record: TeacherRecord | Mapping[str, Any], name: str) -> Any:
    """A key of a pool record, wherever it is kept: in the mapping, or in a teacher record or its `extra`."""
    if isinstance(record, Mapping):
        return record.get(name)
    return getattr(record, name) if name in record.__dataclass_fields__ else record.extra.get(name)


def direct_budget(record: TeacherRecord | Mapping[str, Any]) -> int | None:
    """Tokens in which a direct answer is read (and, for a student, has to stand), or `None` for a record
    without a budget (a free prompt, a record of legacy).

    The number is the one of the record's answer type in `scar_moe.eval.direct.BUDGETS` (by its grader: a label
    or a letter, or a boxed answer), read when it is needed: a pool or a teacher file that was written under
    other budgets is read with the current ones, and no driver names a number. A record whose grader has no
    answer type keeps the budget it names.
    """
    stored = _field(record, "budget")
    if stored is None or (_field(record, "kind") or DIRECT) == FREE:
        return None
    kind = ANSWER_TYPES.get(str(_field(record, "check")))
    if kind is None:
        return int(stored)
    from ..eval.direct import BUDGETS

    return int(BUDGETS[kind])


def label_set(record: TeacherRecord | Mapping[str, Any]) -> tuple[str, ...] | None:
    """The closed set of answers of a record: its `labels`, or the letters of its `options`; `None` when the
    answer is open (a number, a name, free text)."""
    check = _field(record, "check")
    if check == "label" and _field(record, "labels"):
        return tuple(str(label) for label in _field(record, "labels"))
    if check == "choice" and _field(record, "options"):
        return tuple(_LETTERS[: int(_field(record, "options"))])
    return None


def read_answer(record: TeacherRecord | Mapping[str, Any], text: str) -> str | None:
    """What the parser of the record's answer type reads in `text` (`scar_moe.eval.direct`): one of its labels,
    an option letter, the content of the last box; `None` when it reads nothing or the record has no such parser."""
    from ..eval import direct

    check, labels = _field(record, "check"), label_set(record)
    if check == "label" and labels:
        return direct.parse_label(text, list(labels))
    if check == "choice" and labels:
        return direct.parse_letter(text, len(labels))
    if check in ("number", "alias"):
        return direct.parse_boxed(text)
    return None


def grade_direct(
    record: TeacherRecord,
    decode: Callable[[Sequence[int]], str],
    grade: Callable[[Mapping[str, Any], str], Any],
    *,
    budget: int | None = None,
    end_ids: Iterable[int] = (),
) -> bool | None:
    """Grade of a direct answer the way the direct track reads one : by what stands in its first
    `budget` tokens, whether or not the model went on writing.

    decode:  token ids -> text (the tokenizer's).
    grade:   `grade(pool record, answer text) -> True / False / None` (`scar_moe.data.distill_pool.grade`); it is
             given the record with the budget that was applied.
    budget:  default `direct_budget(record)`; a record without one is read whole.
    end_ids: tokens that end a turn; they are not part of the text.

    `None`: there is nothing to grade - the reasoning was never closed, the record has no gold, or the generation
    was cut off before those tokens were all written. An answer in which the parser reads nothing is wrong.
    """
    budget = direct_budget(record) if budget is None else int(budget)
    if record.think_end >= len(record.gen_ids) or record.think_end < (-1 if record.effort == "off" else 0):
        return None
    answer = record.answer_ids
    if not record.finished and (budget is None or len(answer) < budget):
        return None
    stop = {int(token) for token in end_ids}
    window = answer if budget is None else answer[:budget]
    line = {**record.to_dict(), "kind": record.kind}  # (a line names its kind only where it is not `direct`)
    if budget is not None:
        line["budget"] = budget
    verdict = grade(line, decode([token for token in window if token not in stop]).strip())
    return None if verdict is None else bool(verdict)


def balance_labels(
    records: Sequence[TeacherRecord], *, seed: int = 0, absent: str = "drop", within: Sequence[str] = ()
) -> tuple[list[TeacherRecord], dict[str, dict[str, Any]]]:
    """Training records with every gold label of a closed set equally frequent inside its source .

    Records are grouped by source and label set (`label_set`: Yes / No, True / False / Uncertain, option
    letters; an open answer is not touched), and every label of a group is cut down to the size of its rarest
    one by a seeded draw that depends on nothing but `seed`, the group and the ids. What the teacher gets right
    is not spread evenly over the labels, and a student must not be able to learn "mostly no" from the mix.

    absent: a label of the set with no record at all cannot be balanced by leaving records out. `"drop"`
            (default) leaves the whole group out, since whatever remained would teach that the label never
            occurs; `"keep"` balances the labels that are there.
    within: further fields of a record (`form`, `variables`, ...): where a record names them, the labels are
            balanced inside every combination of their values as well. A set whose builder balanced the labels
            inside such strata keeps that balance when it is capped or filtered (a label that is rarer among
            the long problems is a cue, whatever the overall counts); a set balanced there loses nothing.

    Returns the kept records in their order and, per group `"<source>|<label>/<label>/..."` (followed by
    `|<field>=<value>,...` for a stratum), the counts per label `before` and `after`, the labels that were
    `absent`, and how many records were `dropped`.
    """
    import random

    if absent not in ("drop", "keep"):
        raise ValueError(f"absent must be 'drop' or 'keep', got {absent!r}")
    groups: dict[tuple[str, tuple[str, ...], str], dict[str, list[int]]] = {}
    for index, record in enumerate(records):
        labels = label_set(record)
        if labels is None or record.gold is None:
            continue
        known = {label.casefold(): label for label in labels}
        gold = known.get(str(record.gold).casefold(), str(record.gold))  # a gold outside its set counts as itself
        stratum = ",".join(f"{name}={_field(record, name)}" for name in within if _field(record, name) is not None)
        key = (record.source, labels, stratum)
        groups.setdefault(key, {label: [] for label in labels}).setdefault(gold, []).append(index)
    left_out: set[int] = set()
    report: dict[str, dict[str, Any]] = {}
    for (source, labels, stratum), members in sorted(groups.items()):
        name = f"{source}|{'/'.join(labels)}" + (f"|{stratum}" if stratum else "")
        present = {label: rows for label, rows in members.items() if rows}
        missing = [label for label in members if not members[label]]
        size = 0 if missing and absent == "drop" else min(len(rows) for rows in present.values())
        after = {}
        for label, rows in members.items():
            order = sorted(rows, key=lambda index: records[index].id)
            random.Random(f"{seed}|{name}|{label}").shuffle(order)
            left_out.update(order[size:])
            after[label] = min(size, len(rows))
        before = {label: len(rows) for label, rows in members.items()}
        report[name] = {
            "before": before, "after": after, "absent": missing,
            "dropped": sum(before.values()) - sum(after.values()),
        }  # fmt: skip
    return [record for index, record in enumerate(records) if index not in left_out], report


def gold_record(
    identifier: str, messages: Sequence[Mapping[str, Any]], answer_ids: Sequence[int], *, source: str = "gold",
    split: str = "train", gold: str | None = None, budget: int | None = None, **extra: Any,
) -> TeacherRecord:
    """A record whose answer is a gold label: `answer_ids` are the tokens of its canonical text and the end token
    (`eval.chat.answer_ids`). The student reads the prompt with the reasoning off, as for any record; there is no
    teacher, so a shard of such records has no teacher targets and its loss is the cross-entropy alone."""
    return TeacherRecord(
        id=identifier, source=source, split=split, messages=[dict(message) for message in messages],
        gen_ids=[int(token) for token in answer_ids], think_end=-1, finished=True, gold=gold, correct=True,
        effort="off", kind=GOLD, budget=budget, extra=dict(extra),
    )  # fmt: skip


# ---------------------------------------------------------------------------------------------- domains
#: Domain of the prompts of each source of the distillation pool (`scar_moe.data.distill_pool`): the labels the
#: mode classifier is fitted to in legacy. `chat` and `arabic` have no source in this phase.
SOURCE_DOMAINS: dict[str, str] = {
    "gsm8k": "logic",
    "aqua": "logic",
    "folio": "logic",
    "mbpp": "code",
    "sciq": "science",
    "trivia": "general",
    "commonsense": "general",
    "corr2cause": "causal",
}
CAUSAL_PREFIX = "causal-"  # ids of the causal set (`scar_moe.data.causal`): every record of it is causal
FORGE_DOMAINS = ("causal", "logic")  # the pool's generated stories alternate between the two, starting with causal


def source_domain(record: TeacherRecord | Mapping[str, Any]) -> str | None:
    """The domain a teacher record stands for, derived from where its prompt comes from (`None`: unknown).

    A record of the causal set (id `causal-...`) is `causal` whatever its source. In the main pool the domain
    follows the source (`SOURCE_DOMAINS`); its `forge` rows are generated for the domains `causal` and `logic` in
    turn, so the number in their id decides (`forge-00000` is causal, `forge-00001` logic, ...). A record may
    also name its domain itself (a `domain` key of the line), which wins.
    """
    get = record.get if isinstance(record, Mapping) else lambda key, default=None: getattr(record, key, default)
    extra = get("extra") or {}
    named = get("domain") or extra.get("domain")
    if isinstance(named, str) and named:
        return named
    identifier, source = str(get("id") or ""), str(get("source") or "")
    if identifier.startswith(CAUSAL_PREFIX):
        return "causal"
    if source == "forge":
        digits = identifier.rsplit("-", 1)[-1]
        return FORGE_DOMAINS[int(digits) % len(FORGE_DOMAINS)] if digits.isdigit() else None
    return SOURCE_DOMAINS.get(source)


# ---------------------------------------------------------------------------------------------- sequences
def student_sequence(record: TeacherRecord, chat: ChatFn) -> tuple[list[int], int]:
    """`(ids, answer start)` of what the student reads: the prompt with the reasoning off, then the answer."""
    prompt = [int(token) for token in chat(record.messages, "off")]
    return prompt + record.answer_ids, len(prompt)


def teacher_sequence(record: TeacherRecord, chat: ChatFn) -> tuple[list[int], int]:
    """`(ids, answer start)` of what the teacher read and wrote: its prompt, its reasoning, then the answer."""
    prompt = [int(token) for token in chat(record.messages, record.effort)]
    return prompt + record.gen_ids, len(prompt) + record.think_end + 1


def alignment(record: TeacherRecord, chat: ChatFn) -> dict[str, Any]:
    """How the answer sits in the two sequences of a record; `aligned` must hold for every record that is used.

    `aligned`: both sequences end with the same answer tokens and each of them has a predecessor (so the teacher
    distribution at `teacher_start - 1 + j` is the target of the student at `student_start - 1 + j`).
    `same_predecessor`: the token before the answer is the same on both sides, as the chat protocol promises
    (`</think>`); the first answer token is then predicted from the same token in two different contexts.
    """
    student, start = student_sequence(record, chat)
    teacher, teacher_start = teacher_sequence(record, chat)
    answer = record.answer_ids
    same = student[start:] == answer and teacher[teacher_start:] == answer
    preceded = start >= 1 and teacher_start >= 1
    return {
        "student_tokens": len(student),
        "teacher_tokens": len(teacher),
        "answer_tokens": len(answer),
        "student_start": start,
        "teacher_start": teacher_start,
        "aligned": bool(same and preceded and len(answer) > 0),
        "same_predecessor": bool(preceded and student[start - 1] == teacher[teacher_start - 1]),
    }


def answer_batch(
    sequences: Sequence[tuple[Sequence[int], int]], pad_id: int, width: int | None = None
) -> dict[str, Tensor]:
    """Right-padded batch from `(ids, answer start)` rows; `completion_mask` marks the answer of every row.

    `width` pads further than the longest row needs (two batches that must have the same shape).
    """
    longest = max((len(ids) for ids, _ in sequences), default=0)
    if width is not None and width < longest:
        raise ValueError(f"width={width} is shorter than the longest sequence ({longest} tokens)")
    width = longest if width is None else int(width)
    input_ids = torch.full((len(sequences), width), int(pad_id), dtype=torch.long)
    attention_mask = torch.zeros((len(sequences), width), dtype=torch.long)
    completion_mask = torch.zeros((len(sequences), width), dtype=torch.bool)
    for row, (ids, start) in enumerate(sequences):
        input_ids[row, : len(ids)] = torch.tensor(list(ids), dtype=torch.long)
        attention_mask[row, : len(ids)] = 1
        completion_mask[row, start : len(ids)] = True
    return {"input_ids": input_ids, "attention_mask": attention_mask, "completion_mask": completion_mask}


# ---------------------------------------------------------------------------------------------- shards
def build_distill_shard(
    model: nn.Module,
    records: Sequence[TeacherRecord],
    chat: ChatFn,
    pad_id: int,
    *,
    l_start: int | None = None,
    top_k: int = 64,
    temperature: float = 1.0,
    teacher_tokens: int | None = None,
    annotate: bool = True,
    domain: Callable[[TeacherRecord], str | int | None] | None = None,
    chunk: int = DEFAULT_CHUNK,
) -> dict[str, Any]:
    """One distillation shard from teacher records (their order is the order of the sequences).

    The student sequences are captured at `l_start` (`shards.trunk_shard`; with `annotate` the base model's
    entropy and loss at every position, for the gate and the exit probe). The teacher sequences get one
    teacher-forced pass of the whole base model, at most `teacher_tokens` padded tokens at a time (they are much
    longer than the student's), and only their answer rows pass through the LM head: `teacher_targets` holds, per
    answer token and in row-major order of the student batch, the top-`top_k` ids and log-probabilities, the
    remaining mass and the teacher's own loss; `answer_offsets (B + 1,)` says which rows belong to which sequence.
    `domain(record)` adds a per-sequence domain for the mode classifier: indices are stored as a tensor, names
    (or `None` for a sequence without one, see `source_domain`) as a list, which `batches.domain_targets` resolves
    against the domains of whatever adapter reads the shard.

    `kinds` holds the kind of every sequence. For a `free` record the "teacher" is the base model reading the
    student's own sequence, so its targets are the base model's distributions on its own answer. `gold` records
    have no teacher: a shard of them carries no teacher targets (and they cannot share a shard with the others,
    whose teacher rows are counted off answer token by answer token).

    Needs every decoder layer of the model to be executable (the full layout); an attached adapter is switched
    off. Returns a dictionary for `shards.save_shard`.
    """
    if not records:
        raise ValueError("a shard needs at least one teacher record")
    taught = [record.kind != GOLD for record in records]
    if any(taught) and not all(taught):
        raise ValueError("gold records have no teacher targets: they cannot share a shard with records that have")
    students = [student_sequence(record, chat) for record in records]
    teachers = [teacher_sequence(record, chat) for record in records]
    answers = [len(record.answer_ids) for record in records]
    for record, (ids, start), (teacher_ids, teacher_start) in zip(records, students, teachers):
        if start < 1 or teacher_start < 1 or ids[start:] != teacher_ids[teacher_start:] or len(ids) == start:
            raise ValueError(f"record {record.id!r}: student and teacher do not end with the same, non-empty answer")
    batch = answer_batch(students, pad_id)
    shard = trunk_shard(model, batch, l_start, annotate=annotate, chunk=chunk)
    shard["record_ids"] = [record.id for record in records]
    shard["sources"] = [record.source for record in records]
    shard["kinds"] = [record.kind for record in records]
    if domain is not None:
        labels = [domain(record) for record in records]
        if all(isinstance(label, int) and not isinstance(label, bool) for label in labels):
            shard["domain"] = torch.tensor(labels, dtype=torch.long)
        else:
            shard["domain"] = [label if label is None or isinstance(label, str) else int(label) for label in labels]
    if not any(taught):
        return shard
    shard[ANSWER_OFFSETS] = torch.tensor([0, *answers], dtype=torch.long).cumsum(0)

    runner = FullRunner(model)
    pieces: dict[int, dict[str, Tensor]] = {}

    def teach(group: list[int], sequences: dict[str, Tensor]) -> None:
        record = teacher_targets(None, runner, sequences, k=top_k, temperature=temperature, chunk=chunk, with_nll=True)
        sizes = [answers[index] for index in group]
        if record["ids"].shape[0] != sum(sizes):
            raise RuntimeError(f"the teacher pass scored {record['ids'].shape[0]} answer tokens, expected {sum(sizes)}")
        start = 0
        for index, size in zip(group, sizes):
            pieces[index] = {name: record[name][start : start + size] for name in ("ids", "logp", "rest", "nll")}
            start += size

    # A row's states depend a little on the padded width of its batch (indexed attention). The "teacher" of a free
    # record is the base model on the student's own sequence, so it is run at the student batch's width: the base
    # model then reproduces its targets exactly when the shard is read, and the divergence starts at zero.
    width = batch["input_ids"].shape[1]
    own = [index for index, record in enumerate(records) if record.kind == FREE]
    rows_per_pass = len(own) if teacher_tokens is None else max(1, teacher_tokens // width)
    for start in range(0, len(own), max(rows_per_pass, 1)):
        group = own[start : start + rows_per_pass]
        teach(group, answer_batch([students[index] for index in group], pad_id, width))
    order = sorted((index for index in range(len(records)) if index not in own),
                   key=lambda index: (len(teachers[index][0]), index))
    lengths = [len(teachers[index][0]) for index in order]
    budget = max(lengths, default=0) * len(order) if teacher_tokens is None else teacher_tokens
    for rows in step_slices(lengths, budget, max(len(order), 1)) if order else ():
        group = order[rows]
        teach(group, answer_batch([teachers[index] for index in group], pad_id))
    shard[TEACHER_TARGETS] = {
        **{name: torch.cat([pieces[index][name] for index in range(len(records))]) for name in pieces[0]},
        "temperature": float(temperature),
    }
    return shard


# ---------------------------------------------------------------------------------------------- systems
def _relay_mask(force_relay: bool | str | None, batch: Batch) -> bool | Tensor | None:
    if force_relay == ANSWER_RELAY:
        return prediction_mask(batch)
    if force_relay is None or isinstance(force_relay, bool):
        return force_relay
    raise ValueError(f"force_relay must be None, True, False or {ANSWER_RELAY!r}, got {force_relay!r}")


def scar_activation(
    scar: ScarMoE,
    *,
    mode: str = "auto",
    window: int | None = DECISION_WINDOW,
    force_relay: bool | str | None = None,
    **session: Any,
) -> Activation:
    """The adapter as it answers at inference: `session(mode, decision_mask=<last prompt tokens>)`.

    The `window` prompt tokens before the answer are the decision rows (architecture: always relayed; the brake is
    read there), as `session(decision_window=window)` marks them when a prompt is generated from. `force_relay`
    changes which other rows are relayed: `None` leaves it to the gate, `True` / `False` relays all / none,
    `"answer"` exactly the positions that predict an answer token. A runtime without decision rows gets none.
    """

    def activate(batch: Batch) -> AbstractContextManager[Any]:
        options = dict(session)
        if window and supports_session(scar, "decision_mask"):
            options["decision_mask"] = decision_rows(batch, window)
        return scar.session(mode, force_relay_mask=_relay_mask(force_relay, batch), **options)

    return activate


def base_activation(scar: ScarMoE | None = None) -> Activation:
    """The frozen base model: an attached adapter is switched off, anything else is simply not switched on."""

    def activate(batch: Batch) -> AbstractContextManager[Any]:
        return scar.session("off") if scar is not None else nullcontext()

    return activate


def lora_activation(lora: Any, scar: ScarMoE | None = None) -> Activation:
    """A plain LoRA (`lora.active()`) on the base model; an attached adapter is switched off meanwhile."""

    @contextmanager
    def activate(batch: Batch) -> Iterator[None]:
        with scar.session("off") if scar is not None else nullcontext(), lora.active():
            yield

    return activate


class _Parameters(nn.Module):
    """Parameters of an object that is not a module (e.g. a hook-based LoRA), so that the loop can train them."""

    def __init__(self, parameters: Iterable[nn.Parameter]) -> None:
        super().__init__()
        self.parameters_ = nn.ParameterList(list(parameters))


def _module_of(system: Any) -> nn.Module:
    return system if isinstance(system, nn.Module) else _Parameters(system.parameters())


# ---------------------------------------------------------------------------------------------- objective
def _kind_rows(batch: Batch, rows: Tensor) -> dict[str, Tensor]:
    """For flat `rows` of a batch, which of them belong to sequences of each kind (a batch without kinds: direct)."""
    kinds = batch.get("kinds")
    if kinds is None:
        return {DIRECT: torch.ones(rows.numel(), dtype=torch.bool, device=rows.device)}
    width = batch["input_ids"].shape[1]
    index = torch.tensor([KINDS.index(kind) for kind in kinds], device=rows.device)[rows // width]
    return {kind: index == number for number, kind in enumerate(KINDS) if kind in kinds}


def distill_objective(
    runner: Runner,
    activate: Activation,
    *,
    mu: float = 1.0,
    lam: float = 1.0,
    loss_rows: int | None = LOSS_ROWS,
    chunk: int = DEFAULT_CHUNK,
    seed: int = 0,
    prefix: str = "",
) -> LossFn:
    """The loss of one distillation batch on its answer tokens, as a closure for the loop.

    Per kind of record (`batch["kinds"]`, one entry per sequence; a batch without them is `direct`), each term a
    mean over the scored answer positions of that kind:

        direct   CE + mu * KL(teacher || student)       the teacher's answer and its distribution
        free     lam * KL(base || student)              no cross-entropy: stay where the base model is
        gold     CE                                     a gold label; the batch needs no teacher targets

    The student is whatever `activate(batch)` switches on (the adapter's session, a LoRA, nothing). At most
    `loss_rows` answer positions are drawn uniformly for every step, and only those rows pass through the LM
    head: `(B*T, V)` logits never exist. The divergence compares the two distributions on the teacher's cached
    top-k tokens plus one bucket for the rest (`chunked.topk_kl`). Metrics: `ce` and `kl` of the direct and gold
    rows, `free_kl` of the free ones, each only when the batch has such rows, under `prefix`.
    """
    generator = torch.Generator().manual_seed(seed)

    def loss_fn(batch: Batch) -> tuple[Tensor, dict[str, Any]]:
        teacher = batch.get(TEACHER_TARGETS)
        kinds = set(batch.get("kinds") or (DIRECT,))
        if teacher is None and kinds != {GOLD}:
            raise ValueError(f'a distillation batch needs cached "{TEACHER_TARGETS}" (see build_distill_shard)')
        with activate(batch):
            logits = runner.lazy_logits(batch, grad=True)
        targets = lm_targets(batch)
        rows = sample_rows(labelled_rows(targets), loss_rows, generator)
        if teacher is None:
            nll, rows = label_nll(logits, targets, chunk, rows)
            divergence = torch.zeros_like(nll)
        else:
            nll, divergence, rows = label_nll_and_kl(logits, targets, teacher, chunk, rows)
        loss, metrics = nll.sum() * 0.0, {}
        for kind, chosen in _kind_rows(batch, rows).items():
            if not bool(chosen.any()):
                continue
            ce, kl = nll[chosen].mean(), divergence[chosen].mean()
            if kind == FREE:
                loss = loss + lam * kl
                metrics[f"{prefix}free_kl"] = kl.detach()
            else:
                loss = loss + ce + (mu * kl if kind == DIRECT else 0.0)
                metrics.update({f"{prefix}ce": ce.detach(), f"{prefix}kl": kl.detach()})
        scar = runner.adapter
        outputs = None if scar is None else scar.last_outputs
        if outputs is not None:
            relayed = outputs.num_rows / max(int(valid_mask(batch).sum()), 1)
            metrics[f"{prefix}free_relay_fraction" if kinds == {FREE} else f"{prefix}relay_fraction"] = relayed
        return loss, metrics

    return loss_fn


def _train_distill(
    module: nn.Module,
    runner: Runner,
    activate: Activation,
    shards: Iterable[Batch],
    *,
    stage: str,
    parameters: Selectors,
    steps: int,
    mu: float,
    lr: float,
    lrs: Mapping[str, float] | None,
    weight_decay: float,
    warmup: float,
    floor: float,
    loss_rows: int | None,
    start_step: int,
    total_steps: int | None,
    optimizer_state: Mapping[str, Any] | None,
    seed: int,
    log: TrainLog | None,
    chunk: int,
    free_shards: Iterable[Batch] | None = None,
    lam: float = 1.0,
    **config: Any,
) -> FitResult:
    """The one distillation run behind `train_answer_path`, `train_lora` and `train_distill_organ`.

    A step is one batch of `shards` and, with `free_shards`, one batch of those: two forwards, each backpropagated
    before the next (`common.Phase`), one optimiser step. The walk over `shards` is the loop's (seeded by `seed`,
    continued at `start_step`); the walk over `free_shards` is a second seeded cycle of its own (`seed + 1`),
    continued at the same step. Neither depends on what is trained, so the adapter's variants and the LoRA
    baseline see the same two batches at every step and score the same rows of them.
    """
    objective = distill_objective(
        runner, activate, mu=mu, lam=lam, loss_rows=loss_rows, chunk=chunk, seed=seed + start_step
    )
    loss_fn: LossFn = objective
    if free_shards is not None and lam > 0.0:
        free = BatchCycle(as_batches(free_shards), seed + 1)
        free.skip(start_step)

        def both(batch: Batch) -> Iterator[tuple[Tensor, dict[str, Any]]]:
            yield objective(batch)
            other = free.next()  # read after the first backward pass: one graph at a time
            if set(other.get("kinds") or (DIRECT,)) != {FREE}:
                raise ValueError("free_shards must hold `free` records only (the base model's own answers)")
            yield objective(other)

        loss_fn = both
    return fit(
        module,
        as_batches(shards),
        loss_fn,
        parameters=parameters,
        steps=steps,
        lr=lr,
        lrs=lrs,
        weight_decay=weight_decay,
        schedule=warmup_cosine(warmup, floor),
        optimizer_state=optimizer_state,
        start_step=start_step,
        total_steps=total_steps,
        seed=seed,
        log=log,
        stage=stage,
        **config,
    )


def _distill_summary(result: FitResult, start_step: int, total_steps: int | None) -> dict[str, Any]:
    free = {"free_kl_first": result.first("free_kl"), "free_kl_tail": result.tail("free_kl")}
    return {
        **result.summary(),
        "ce_first": result.first("ce"),
        "ce_tail": result.tail("ce"),
        "kl_first": result.first("kl"),
        "kl_tail": result.tail("kl"),
        **(free if free["free_kl_first"] is not None else {}),
        "start_step": start_step,
        "total_steps": start_step + result.steps + result.skipped if total_steps is None else total_steps,
    }


def answer_groups(scar: ScarMoE, groups: Selectors | None = None) -> tuple[str, ...]:
    """The selectors the answer-path stage trains: `groups`, or those of `ANSWER_GROUPS` this adapter has."""
    if groups is not None:
        return (groups,) if isinstance(groups, str) else tuple(groups)
    available = scar.parameters_by_group()
    return tuple(name for name in ANSWER_GROUPS if available.get(name))


# ---------------------------------------------------------------------------------------------- training
def train_answer_path(
    scar: ScarMoE,
    runner: Runner,
    shards: Iterable[Batch],
    steps: int = 600,
    *,
    rho: float | None = None,
    groups: Selectors | None = None,
    mu: float = 1.0,
    lr: float = 1e-3,
    lrs: Mapping[str, float] | None = None,
    weight_decay: float = 0.0,
    warmup: float = 0.05,
    floor: float = 0.1,
    explore_prob: float | None = None,
    force_relay: bool | str | None = None,
    window: int | None = DECISION_WINDOW,
    loss_rows: int | None = LOSS_ROWS,
    relay_rows: int | None = RELAY_ROWS,
    eval_shards: Iterable[Batch] | None = None,
    reference: DistillReference | None = None,
    free_shards: Iterable[Batch] | None = None,
    lam: float = 1.0,
    eval_free_shards: Iterable[Batch] | None = None,
    free_reference: DistillReference | None = None,
    start_step: int = 0,
    total_steps: int | None = None,
    optimizer_state: Mapping[str, Any] | None = None,
    seed: int = 0,
    log: TrainLog | None = None,
    chunk: int = DEFAULT_CHUNK,
) -> dict[str, Any]:
    """Distil the teacher's answers into the answer path of the adapter, with the commit gain frozen.

    Trained: exactly `groups`, by default those of `bridge`, `relay_organ` and `aim` the adapter has. The commit
    gain is set to `rho` first (`None` keeps the current value, e.g. the one `sweep_rho` installed) and must still
    hold that value, bit for bit, when the stage ends; selecting it for training is an error. The falsifier, the
    verdict head, the gates and the brake are not touched.

    The adapter runs as at inference (`scar_activation`: mode `auto`, the last `window` prompt tokens as decision
    rows, the gate - plus `explore_prob` exploration in training mode - choosing the other relayed rows unless
    `force_relay` says otherwise), in training mode, and `distill_objective` is minimised over `shards`, which
    are distillation batches with cached teacher targets, one batch per step (`shards.StepBatches` cuts shards
    into steps). At most `relay_rows` rows are relayed and `loss_rows` answer positions scored per step. The
    learning rate warms up over `warmup` of the run and decays along a cosine to `floor` of its value.

    With `free_shards` every step also takes one batch of `free` records, on which the adapter is held to the
    base model's own distributions with weight `lam` (see `distill_objective` and `_train_distill`: the direct-answer
    loss). `explore_prob=0.0` and a `relay_rows` that does not bind make the relay run on the rows it runs on at
    inference.

    `start_step` / `total_steps` / `optimizer_state` train the run in segments (see `common.run_phases`): the
    returned dictionary carries the optimiser state of this segment under `"optimizer_state"` - take it out before
    logging the rest. With `eval_shards` the dictionary also holds `evaluate_answer` before and after
    (`eval_before`, `eval`), against `reference` when one is given, with the free part on `eval_free_shards`.
    """
    check_runner(scar, runner)
    selectors = answer_groups(scar, groups)
    if not selectors:
        raise ValueError(f"this adapter has none of the answer-path groups {ANSWER_GROUPS}")
    chosen = resolve_parameters(scar, selectors)
    if any(parameter is scar.rho for parameters in chosen.values() for parameter in parameters):
        raise ValueError("the commit gain `rho` is frozen in the answer-path stage; it cannot be among the groups")
    behind_gain = [name for name in selectors if name != "aim"]
    if float(scar.rho.detach() if rho is None else rho) == 0.0 and behind_gain:
        raise ValueError(
            f"rho = 0: nothing in {behind_gain} receives a gradient behind a closed commit gate; "
            "pass `rho` or run `sweep_rho` first"
        )
    if rho is not None:
        with torch.no_grad():
            scar.rho.fill_(float(rho))
    frozen = scar.rho.detach().clone()
    activate = scar_activation(scar, window=window, force_relay=force_relay)

    def evaluate() -> dict[str, Any]:
        return evaluate_answer(
            runner, activate, eval_shards, eval_free_shards, mu=mu, lam=lam, reference=reference,
            free_reference=free_reference, chunk=chunk,
        )  # fmt: skip

    before = evaluate() if eval_shards is not None and start_step == 0 else None
    config = {} if explore_prob is None else {"explore_prob": explore_prob}
    result = _train_distill(
        scar,
        runner,
        activate,
        shards,
        stage="answer",
        parameters=selectors,
        steps=steps,
        mu=mu,
        lr=lr,
        lrs=lrs,
        weight_decay=weight_decay,
        warmup=warmup,
        floor=floor,
        loss_rows=loss_rows,
        start_step=start_step,
        total_steps=total_steps,
        optimizer_state=optimizer_state,
        seed=seed,
        log=log,
        chunk=chunk,
        free_shards=free_shards,
        lam=lam,
        relay_max_rows=relay_rows,
        **config,
    )
    if not torch.equal(scar.rho.detach(), frozen):
        raise RuntimeError(f"the frozen commit gain moved from {float(frozen)} to {float(scar.rho.detach())}")
    metrics: dict[str, Any] = {
        **_distill_summary(result, start_step, total_steps),
        "relay_fraction": result.tail("relay_fraction"),
        "rho": float(frozen),
        "mu": mu,
        "lam": lam if free_shards is not None else None,
        "groups": list(selectors),
        "parameters_by_group": {name: count_parameters(parameters) for name, parameters in chosen.items()},
        "trained_parameters": count_parameters(p for parameters in chosen.values() for p in parameters),
    }
    if before is not None:
        metrics["eval_before"] = before
    if eval_shards is not None:
        metrics["eval"] = evaluate()
    if log is not None:
        log.log("answer/summary", **metrics)
    metrics["optimizer_state"] = result.optimizer_state
    return metrics


def train_lora(
    lora: Any,
    runner: Runner,
    shards: Iterable[Batch],
    steps: int = 600,
    *,
    mu: float = 1.0,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    warmup: float = 0.05,
    floor: float = 0.1,
    loss_rows: int | None = LOSS_ROWS,
    eval_shards: Iterable[Batch] | None = None,
    reference: DistillReference | None = None,
    free_shards: Iterable[Batch] | None = None,
    lam: float = 1.0,
    eval_free_shards: Iterable[Batch] | None = None,
    free_reference: DistillReference | None = None,
    start_step: int = 0,
    total_steps: int | None = None,
    optimizer_state: Mapping[str, Any] | None = None,
    seed: int = 0,
    log: TrainLog | None = None,
    chunk: int = DEFAULT_CHUNK,
) -> dict[str, Any]:
    """The baseline: a plain LoRA trained on the same data by the same loop as `train_answer_path`.

    `lora` is anything with `parameters()` and an `active()` context manager that switches its deltas on
    (`scar_moe.eval.lora.PlainLoRA`). Loss, the walk over `shards`, the sampling of the scored answer positions
    and the learning-rate schedule are those of the adapter for the same `seed`, `mu`, `loss_rows`, `warmup` and
    `floor`; all LoRA parameters are trained. `free_shards` and `lam` add the same second batch per step with the
    same preservation term. An adapter attached to the same model is switched off for every forward, and the
    backbone is frozen for the duration even when no adapter has done so. Returns the same dictionary as
    `train_answer_path` (without the adapter-specific entries).
    """
    module = _module_of(lora)
    activate = lora_activation(lora, runner.adapter)

    def evaluate() -> dict[str, Any]:
        return evaluate_answer(
            runner, activate, eval_shards, eval_free_shards, mu=mu, lam=lam, reference=reference,
            free_reference=free_reference, chunk=chunk,
        )  # fmt: skip

    before = evaluate() if eval_shards is not None and start_step == 0 else None
    with frozen(runner.model, keep=module.parameters()):  # no base weight may collect a gradient
        result = _train_distill(
            module,
            runner,
            activate,
            shards,
            stage="lora",
            parameters=ALL_PARAMETERS,
            steps=steps,
            mu=mu,
            lr=lr,
            lrs=None,
            weight_decay=weight_decay,
            warmup=warmup,
            floor=floor,
            loss_rows=loss_rows,
            start_step=start_step,
            total_steps=total_steps,
            optimizer_state=optimizer_state,
            seed=seed,
            log=log,
            chunk=chunk,
            free_shards=free_shards,
            lam=lam,
        )
    metrics: dict[str, Any] = {
        **_distill_summary(result, start_step, total_steps),
        "mu": mu,
        "lam": lam if free_shards is not None else None,
        "trained_parameters": count_parameters(module.parameters()),
    }
    if before is not None:
        metrics["eval_before"] = before
    if eval_shards is not None:
        metrics["eval"] = evaluate()
    if log is not None:
        log.log("lora/summary", **metrics)
    metrics["optimizer_state"] = result.optimizer_state
    return metrics


def train_distill_organ(
    scar: ScarMoE,
    runner: Runner,
    name: str,
    domain: str,
    shards: Iterable[Batch],
    steps: int = 300,
    *,
    mu: float = 1.0,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    warmup: float = 0.05,
    floor: float = 0.1,
    explore_prob: float | None = None,
    force_relay: bool | str | None = None,
    window: int | None = DECISION_WINDOW,
    loss_rows: int | None = LOSS_ROWS,
    relay_rows: int | None = RELAY_ROWS,
    eval_shards: Iterable[Batch] | None = None,
    reference: DistillReference | None = None,
    start_step: int = 0,
    total_steps: int | None = None,
    optimizer_state: Mapping[str, Any] | None = None,
    seed: int = 0,
    log: TrainLog | None = None,
    chunk: int = DEFAULT_CHUNK,
    **organ: Any,
) -> dict[str, Any]:
    """Train the domain organ `name`: the loss, loop and shards of the answer path, one group.

    The shards hold the teacher's answers (distillation: `CE + mu * KL`) or gold labels (`gold_record`: the
    cross-entropy of the gold answer alone, no divergence term - architecturefor a task the base model does not
    solve, where its own answers are nothing to learn from).

    The organ is mounted first if needed (`scar.add_organ(name, domain, **organ)`: rank, experts per layer, ...;
    `domain` must be one of the adapter's domains). It is trained with the organ active, i.e. in the explicit mode
    `core=<domain>` with the last `window` prompt tokens as decision rows, on distillation batches of its domain
    (`build_distill_shard`), and only the group `organ:<name>` is trainable: the answer path, the critic, the
    gates and the brake stay exactly as the earlier stages left them, which is what lets the organ be locked out
    again without a trace (`organ_training.isolation_report`).

    Everything else works as in `train_answer_path`: `distill_objective`, warm-up and cosine decay, segments
    (`start_step` / `total_steps` / `optimizer_state`), `eval_shards` for `evaluate_distill` before and after
    (with the organ active). Returns the same kind of dictionary, with the optimiser state of this segment under
    `"optimizer_state"`.
    """
    check_runner(scar, runner)
    scar.config.domain_index(domain)
    if name not in scar.organs:
        scar.add_organ(name, domain, **organ)
    elif scar.organs[name].spec.domain != domain:
        raise ValueError(f"organ {name!r} is mounted for domain {scar.organs[name].spec.domain!r}, not {domain!r}")
    elif organ:
        raise ValueError(f"organ {name!r} is already mounted; its options {sorted(organ)} cannot be changed")
    group = f"organ:{name}"
    parameters = scar.parameters_by_group()[group]
    activate = scar_activation(scar, mode=f"core={domain}", window=window, force_relay=force_relay)

    def evaluate() -> dict[str, Any]:
        return evaluate_distill(runner, activate, eval_shards, reference=reference, mu=mu, chunk=chunk)

    before = evaluate() if eval_shards is not None and start_step == 0 else None
    config = {} if explore_prob is None else {"explore_prob": explore_prob}
    result = _train_distill(
        scar,
        runner,
        activate,
        shards,
        stage=group,
        parameters=(group,),
        steps=steps,
        mu=mu,
        lr=lr,
        lrs=None,
        weight_decay=weight_decay,
        warmup=warmup,
        floor=floor,
        loss_rows=loss_rows,
        start_step=start_step,
        total_steps=total_steps,
        optimizer_state=optimizer_state,
        seed=seed,
        log=log,
        chunk=chunk,
        relay_max_rows=relay_rows,
        **config,
    )
    spec = scar.organs[name].spec
    metrics: dict[str, Any] = {
        **_distill_summary(result, start_step, total_steps),
        "organ": name,
        "domain": domain,
        "mode": f"core={domain}",
        "mu": mu,
        "rank": spec.rank,
        "experts_per_layer": spec.experts_per_layer,
        "top_k": spec.top_k,
        "layers": list(spec.layers or ()),
        "trained_parameters": count_parameters(parameters),
    }
    if before is not None:
        metrics["eval_before"] = before
    if eval_shards is not None:
        metrics["eval"] = evaluate()
    if log is not None:
        log.log(f"{group}/summary", **metrics)
    metrics["optimizer_state"] = result.optimizer_state
    return metrics


# ---------------------------------------------------------------------------------------------- evaluation
@dataclass
class DistillReference:
    """The frozen base model on the answer tokens of some shards: what `evaluate_distill` pairs a system with.

    One CPU tensor per shard and quantity, each with one entry per answer token in row-major order: `nll` of the
    answer token, `kl` to the teacher and the arg-max token `top1`. Compute it once per kernel and layout
    (`distill_reference`) and hand it to every later evaluation of the same shards.
    """

    nll: list[Tensor] = field(default_factory=list)
    kl: list[Tensor] = field(default_factory=list)
    top1: list[Tensor] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.nll)


def _answer_statistics(runner: Runner, activate: Activation, batch: Batch, chunk: int) -> dict[str, Tensor]:
    teacher = batch.get(TEACHER_TARGETS)
    if teacher is None and set(batch.get("kinds") or (DIRECT,)) != {GOLD}:
        raise ValueError(f'a distillation batch needs cached "{TEACHER_TARGETS}" (see build_distill_shard)')
    with activate(batch):
        logits = runner.lazy_logits(batch, grad=False)
    return label_statistics(logits, lm_targets(batch), teacher, chunk)


def distill_reference(
    runner: Runner, shards: Iterable[Batch], *, base: Activation | None = None, chunk: int = DEFAULT_CHUNK
) -> DistillReference:
    """The base model's statistics on the answer tokens of `shards` (an attached adapter is switched off)."""
    scar = runner.adapter
    base = base_activation(scar) if base is None else base
    reference = DistillReference()
    with inference(scar):
        for batch in as_batches(shards):
            found = _answer_statistics(runner, base, batch, chunk)
            for name in ("nll", "kl", "top1"):
                getattr(reference, name).append(found[name].cpu())
    return reference


def _paired(diff: Tensor) -> tuple[float, float, float]:
    """Mean, standard error and z-score of paired differences."""
    count = diff.numel()
    if count == 0:
        return 0.0, 0.0, 0.0
    mean = float(diff.mean())
    error = float(diff.std(unbiased=True)) / math.sqrt(count) if count > 1 else 0.0
    return mean, error, mean / error if error > 0.0 else 0.0


def evaluate_distill(
    runner: Runner,
    activate: Activation,
    shards: Iterable[Batch],
    *,
    reference: DistillReference | None = None,
    base: Activation | None = None,
    mu: float = 1.0,
    chunk: int = DEFAULT_CHUNK,
    per_sequence: bool = False,
) -> dict[str, Any]:
    """How close a system is to the teacher on the answer tokens of `shards`, paired with the frozen base model.

    The system is what `activate(batch)` switches on: `scar_activation(scar)`, `lora_activation(lora)`,
    `base_activation()`. Reported for the system and (`base_*`) for the base model: `ce`, the cross-entropy of the
    teacher's answer tokens; `kl`, the divergence from the teacher's distribution; `loss = ce + mu * kl`;
    `agreement`, how often the arg-max token is the teacher's; `accuracy`, how often it is the answer token.
    `teacher_ce` is the teacher's own loss on its answer, the level a perfect student reaches.

    Paired statistics, system minus base on the same tokens: `delta_ce` / `delta_kl` / `delta_loss` with standard
    errors and z-scores over tokens, `delta_ce_sequence` with the z-score over per-sequence means (answer tokens
    of one sequence are not independent, so this is the one to quote), and the tokens whose agreement with the
    teacher was `agreement_gained` / `agreement_lost` with the sign-test z-score of their difference.

    With an adapter attached, everything runs in its eval mode (hard decisions); when the system is the adapter
    itself the relay usage of the pass and `relayed_delta_ce`, the paired difference on the answer positions that
    were relayed, are reported too. `reference` (`distill_reference`) saves the base pass.

    Shards of gold records have no teacher: `kl` is 0 there, `agreement` is the accuracy and `loss` the
    cross-entropy. `first_accuracy` is the accuracy on the first answer token of every sequence alone (the token
    that decides a direct answer). With `per_sequence` the result also carries, per sequence in the order of the
    shards, `sequence_tokens` and the sums `sequence_ce` and `sequence_kl` over its answer tokens (and
    `sequence_ids` where the shards name their records): what `compare_evaluations` pairs two systems with.
    Where the shards name the source of their records, `by_source` holds `ce`, `kl`, `agreement` and `accuracy`
    per source, with the base model's beside them.
    """
    scar = runner.adapter
    base = base_activation(scar) if base is None else base
    batches = as_batches(shards)
    if reference is not None and len(reference) != len(batches):
        raise ValueError(f"the reference covers {len(reference)} shards, not these {len(batches)}")
    parts: dict[str, list[Tensor]] = {
        name: [] for name in ("nll", "kl", "top1", "base_nll", "base_kl", "base_top1", "label", "teacher", "relayed")
    }
    sequences: list[Tensor] = []
    teacher_nll: list[Tensor] = []
    names: list[Any] = []
    origins: list[Any] = []
    usage, offset = RelayUsage(), 0
    with inference(scar):
        for index, batch in enumerate(batches):
            if reference is None:
                found = _answer_statistics(runner, base, batch, chunk)
                reference_rows = {name: found[name].cpu() for name in ("nll", "kl", "top1")}
            else:
                reference_rows = {name: getattr(reference, name)[index] for name in ("nll", "kl", "top1")}
            found = _answer_statistics(runner, activate, batch, chunk)
            rows = found["rows"].cpu()
            if reference_rows["nll"].numel() != rows.numel():
                raise ValueError(f"shard {index}: the reference holds {reference_rows['nll'].numel()} answer tokens, "
                                 f"the shard {rows.numel()}")
            for name in ("nll", "kl", "top1"):
                parts[name].append(found[name].cpu())
                parts[f"base_{name}"].append(reference_rows[name])
            parts["label"].append(found["label"].cpu())
            teacher = batch.get(TEACHER_TARGETS)
            parts["teacher"].append(found["label"].cpu() if teacher is None else teacher["ids"][:, 0].cpu())
            if teacher is not None and teacher.get("nll") is not None:
                teacher_nll.append(teacher["nll"].float().cpu())
            width = batch["input_ids"].shape[1]
            sequences.append(offset + rows // width)
            offset += batch["input_ids"].shape[0]
            names.extend(batch.get("record_ids") or [None] * batch["input_ids"].shape[0])
            origins.extend(batch.get("sources") or [None] * batch["input_ids"].shape[0])
            telemetry = None if scar is None else scar.last_telemetry
            if telemetry is not None:
                usage.add(scar)
                parts["relayed"].append(telemetry.relayed.reshape(-1)[rows])
            else:
                parts["relayed"].append(torch.zeros(rows.numel(), dtype=torch.bool))
    cat = {name: torch.cat(values) if values else torch.zeros(0) for name, values in parts.items()}
    count = cat["nll"].numel()
    if count == 0:
        return {"tokens": 0, "sequences": 0}
    nll, kl = cat["nll"].double(), cat["kl"].double()
    base_nll, base_kl = cat["base_nll"].double(), cat["base_kl"].double()
    agree, base_agree = cat["top1"] == cat["teacher"], cat["base_top1"] == cat["teacher"]
    sequence = torch.cat(sequences)
    owners, inverse = torch.unique(sequence, return_inverse=True)
    sizes = torch.zeros(owners.numel(), dtype=torch.float64).index_add_(0, inverse, torch.ones(count).double())
    by_sequence = torch.zeros(owners.numel(), dtype=torch.float64).index_add_(0, inverse, nll - base_nll) / sizes
    delta_ce, ce_error, ce_z = _paired(nll - base_nll)
    delta_kl, kl_error, kl_z = _paired(kl - base_kl)
    delta_loss, loss_error, loss_z = _paired((nll - base_nll) + mu * (kl - base_kl))
    sequence_delta, sequence_error, sequence_z = _paired(by_sequence)
    gained, lost = int((agree & ~base_agree).sum()), int((~agree & base_agree).sum())
    relayed = cat["relayed"].bool()
    metrics: dict[str, Any] = {
        "tokens": count,
        "sequences": int(owners.numel()),
        "ce": float(nll.mean()),
        "kl": float(kl.mean()),
        "loss": float(nll.mean() + mu * kl.mean()),
        "agreement": float(agree.double().mean()),
        "accuracy": float((cat["top1"] == cat["label"]).double().mean()),
        "base_ce": float(base_nll.mean()),
        "base_kl": float(base_kl.mean()),
        "base_loss": float(base_nll.mean() + mu * base_kl.mean()),
        "base_agreement": float(base_agree.double().mean()),
        "base_accuracy": float((cat["base_top1"] == cat["label"]).double().mean()),
        "teacher_ce": float(torch.cat(teacher_nll).double().mean()) if teacher_nll else None,
        "delta_ce": delta_ce,
        "delta_ce_se": ce_error,
        "z_ce": ce_z,
        "delta_kl": delta_kl,
        "delta_kl_se": kl_error,
        "z_kl": kl_z,
        "delta_loss": delta_loss,
        "delta_loss_se": loss_error,
        "z_loss": loss_z,
        "delta_ce_sequence": sequence_delta,
        "delta_ce_sequence_se": sequence_error,
        "z_ce_sequence": sequence_z,
        "agreement_gained": gained,
        "agreement_lost": lost,
        "z_agreement": (gained - lost) / math.sqrt(gained + lost) if gained + lost else 0.0,
        "relayed_answer_fraction": float(relayed.double().mean()),
        "relayed_delta_ce": float((nll - base_nll)[relayed].mean()) if bool(relayed.any()) else 0.0,
    }
    # The first answer token of every sequence is predicted at the last prompt position: what a greedy generation
    # would start with, and for a direct answer from a closed label set the answer itself.
    first = torch.ones(count, dtype=torch.bool)
    first[1:] = sequence[1:] != sequence[:-1]
    metrics["first_accuracy"] = float((cat["top1"] == cat["label"])[first].double().mean())
    metrics["base_first_accuracy"] = float((cat["base_top1"] == cat["label"])[first].double().mean())
    if usage.tokens:
        metrics.update(usage.summary())
    if any(origin is not None for origin in origins):
        # Per source of the records (the shards name it): where a system moves away from its targets. On free
        # records `kl` is the divergence from the base model's own distribution and `agreement` the share of
        # answer positions whose arg-max token is the base model's - the preservation numbers of architecture.
        source_of = [str(origins[int(owner)]) for owner in owners]
        token_source = [source_of[int(position)] for position in inverse]
        metrics["by_source"] = {}
        for source in sorted(set(source_of)):
            chosen = torch.tensor([name == source for name in token_source], dtype=torch.bool)
            metrics["by_source"][source] = {
                "sequences": source_of.count(source), "tokens": int(chosen.sum()),
                "ce": float(nll[chosen].mean()), "kl": float(kl[chosen].mean()),
                "agreement": float(agree[chosen].double().mean()),
                "accuracy": float((cat["top1"] == cat["label"])[chosen].double().mean()),
                "base_ce": float(base_nll[chosen].mean()), "base_kl": float(base_kl[chosen].mean()),
                "base_agreement": float(base_agree[chosen].double().mean()),
            }
    if per_sequence:
        zeros = torch.zeros(owners.numel(), dtype=torch.float64)
        metrics["sequence_tokens"] = [int(size) for size in sizes]
        metrics["sequence_ce"] = zeros.clone().index_add_(0, inverse, nll).tolist()
        metrics["sequence_kl"] = zeros.clone().index_add_(0, inverse, kl).tolist()
        if all(name is not None for name in names):
            metrics["sequence_ids"] = [names[int(owner)] for owner in owners]
    return metrics


def evaluate_answer(
    runner: Runner,
    activate: Activation,
    shards: Iterable[Batch],
    free_shards: Iterable[Batch] | None = None,
    *,
    mu: float = 1.0,
    lam: float = 1.0,
    reference: DistillReference | None = None,
    free_reference: DistillReference | None = None,
    chunk: int = DEFAULT_CHUNK,
    per_sequence: bool = False,
) -> dict[str, Any]:
    """The loss of architectureon held-out shards: `evaluate_distill` of the direct shards, and of the free ones.

    Returns the evaluation of `shards` (so `loss` is `ce + mu * kl` of the direct answers, as it always was) and,
    with `free_shards`, under `free` the evaluation of those, whose `kl` is the divergence from the base model on
    its own answers (the base model's own `base_kl` there is 0 up to the top-k bucket: it is the reference), and
    `total = loss + lam * free["kl"]`: the quantity a training step minimises and the adoption rule compares.
    """
    found = evaluate_distill(
        runner, activate, shards, reference=reference, mu=mu, chunk=chunk, per_sequence=per_sequence
    )
    if free_shards is None or not found.get("tokens"):
        return found
    free = evaluate_distill(
        runner, activate, free_shards, reference=free_reference, mu=mu, chunk=chunk, per_sequence=per_sequence
    )
    drift = free.get("kl", 0.0) if free.get("tokens") else 0.0
    return {**found, "free": free, "lam": lam, "total": found["loss"] + lam * drift,
            "base_total": found["base_loss"] + lam * (free.get("base_kl", 0.0) if free.get("tokens") else 0.0)}


def _paired_sums(first: Mapping[str, Any], second: Mapping[str, Any], weights: Mapping[str, float]) -> dict[str, Any]:
    """Token-weighted mean difference of two evaluations of the same sequences, with sequences as the unit.

    `sum_i d_i / N` with `d_i` the difference of the summed loss of sequence `i` and `N` the answer tokens; its
    standard error treats the sequences, not the tokens, as independent.
    """
    for name in ("sequence_tokens", *(f"sequence_{key}" for key in weights)):
        if name not in first or name not in second:
            raise ValueError(f'both evaluations need "{name}": run them with per_sequence=True')
    if first["sequence_tokens"] != second["sequence_tokens"] or first.get("sequence_ids") != second.get("sequence_ids"):
        raise ValueError("the two evaluations do not cover the same sequences in the same order")
    tokens = float(sum(first["sequence_tokens"]))
    diff = torch.zeros(len(first["sequence_tokens"]), dtype=torch.float64)
    for key, weight in weights.items():
        ours, theirs = (torch.tensor(found[f"sequence_{key}"]).double() for found in (first, second))
        diff += weight * (ours - theirs)
    count = diff.numel()
    if count == 0 or tokens == 0.0:
        return {"delta": 0.0, "se": 0.0, "z": 0.0, "sequences": 0, "tokens": 0}
    delta = float(diff.sum()) / tokens
    error = float(diff.std(unbiased=True)) * math.sqrt(count) / tokens if count > 1 else 0.0
    return {"delta": delta, "se": error, "z": delta / error if error > 0.0 else 0.0, "sequences": count,
            "tokens": int(tokens)}


def compare_evaluations(first: Mapping[str, Any], second: Mapping[str, Any], *, mu: float = 1.0) -> dict[str, Any]:
    """`first` minus `second`, two `evaluate_answer` (or `evaluate_distill`) results with `per_sequence=True` of two
    systems on the same shards: the difference of the loss with its standard error and z-score.

    Compared is `total` when both have a free part (`loss + lam * free kl`, the two parts being different sets of
    sequences, so their errors add in quadrature), else `loss`. Also returned: the two parts on their own.
    """
    direct = _paired_sums(first, second, {"ce": 1.0, "kl": mu})
    result: dict[str, Any] = {**direct, "direct": dict(direct), "free": None}
    if first.get("free") and second.get("free"):
        lam = float(first.get("lam", 1.0))
        if lam != float(second.get("lam", 1.0)):
            raise ValueError("the two evaluations weigh the free part differently")
        free = _paired_sums(first["free"], second["free"], {"kl": 1.0})
        delta = direct["delta"] + lam * free["delta"]
        error = math.sqrt(direct["se"] ** 2 + (lam * free["se"]) ** 2)
        result.update(delta=delta, se=error, z=delta / error if error > 0.0 else 0.0, free=free, lam=lam)
    return result


def choose_variant(
    lean: Mapping[str, Any], deep: Mapping[str, Any], *, margin: float = DEEP_MARGIN, z: float = DEEP_Z, mu: float = 1.0
) -> dict[str, Any]:
    """The adoption rule of architectureon two validation results (`evaluate_answer(..., per_sequence=True)`, each
    the best learning rate of its variant): `deep` only if its loss is lower than `lean`'s by at least `margin`
    nats and the paired z-score of the difference is below `z`; otherwise `lean`, which is the cheaper adapter.

    The loss of the rule is the one of the direct validation records - the cross-entropy of their gold verdicts
    (`validation_loss`); sequences are the unit of the z-score. What the two variants do to the base model's own
    answers (the free records) is returned beside it (`free`, and `total`, the difference of the whole training
    objective) and decides nothing.
    """
    found = compare_evaluations(deep, lean, mu=mu)
    direct = found["direct"]
    lower, significant = direct["delta"] <= -margin, direct["z"] < z
    reason = (f"deep - lean = {direct['delta']:+.4f} nats on the direct validation records (z {direct['z']:+.1f}): "
              + ("at least" if lower else "not") + f" {margin} lower; "
              + ("" if significant else "not ") + f"below z = {z} (both are needed for deep)")
    return {"variant": "deep" if lower and significant else "lean", "delta": direct["delta"], "se": direct["se"],
            "z": direct["z"], "margin": margin, "z_required": z, "reason": reason, "direct": direct,
            "free": found["free"], "total": {name: found[name] for name in ("delta", "se", "z")}}


# ---------------------------------------------------------------------------------------------- by generation
#: Fields of a pool record that `answer_records` copies into the `details` of its row: what the source says
#: about the record beyond its question and answer (ProofWriter: the proof depth; Corr2Cause: the form of the
#: hypothesis and the number of variables), and `shortcut`: the answer the wording of the question suggests by
#: itself, where somebody has put one there (`scar_moe.data.distill_pool.negation_shortcut`).
CARRIED = ("depth", "form", "variables", "shortcut")


def answer_records(
    system: Any,
    tok: Any,
    records: Sequence[Mapping[str, Any]],
    grade: Callable[[Mapping[str, Any], str], Any],
    *,
    effort: str = "off",
    benchmark: str = "pool",
    budget: int | None = None,
    think_tokens: int = 0,
    signals: Callable[[list[list[int]]], Mapping[str, Sequence[Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Pool records answered by generation and graded: what a system does with a task, not what it would score
    teacher-forced .

    system:  anything with `generate(prompts, budgets) -> new tokens per prompt` that stops at the end of the
             turn and returns neither that token nor padding (`scar_moe.eval.system.HFSystem`); its `name` is
             recorded.
    records: pool records (`messages`, `id`, `source`, `check`, `gold`, optionally `labels`, `options`, `kind`,
             `split`, and the fields of `CARRIED` - what a source says about a record, such as the proof depth
             of a ProofWriter statement).
    grade:   `grade(record, answer text) -> True / False / None` (`scar_moe.data.distill_pool.grade`).
    effort:  reasoning effort of the prompt. Other than `off` the model reasons first: every prompt gets
             `think_tokens` more budget and what follows `</think>` is the answer.
    budget:  answer budget in tokens of a record that has none of its own (`direct_budget`; default: the largest
             budget of the direct track).
    signals: `signals(prompts) -> {name: one value per prompt}`, stored with every row (as for the benchmarks).

    The reading is the one of the direct track : an answer is `correct`
    when the right answer stands in its first `budget` tokens, whether or not the model went on writing; nothing
    readable is wrong (`details.unparsed`). At effort off those tokens are all that is generated. After reasoning
    the answer is as long as the model makes it: it is read by the same window, and as a whole only if no answer
    stands there (`details.read` says which; the benchmarks read their reference line the same way).
    `metrics["strict"]` additionally asks that the answer ended within its budget, and is a diagnostic.
    `prediction` is what the parser read (a label, a letter, the content of the box; `None` if nothing), `output`
    the whole answer. Returns one row per record in the layout of a benchmark result
    (`scar_moe.eval.benchmarks.Result` as a dictionary: `id`, `benchmark`, `system`, `effort`, `correct`,
    `metrics`, `prediction`, `gold`, `group` = the record's source, `output`, `details`, `protocol`), so the same
    tools read both. `details` names the record's `source` and `split` and holds its `CARRIED` fields, so that a
    score by source, by split or by proof depth can be computed from the rows alone.
    """
    from ..eval.chat import chat_ids, split_ids
    from ..eval.direct import BUDGETS

    thinking = effort != "off"
    name = str(getattr(system, "name", type(system).__name__))
    fallback = max(BUDGETS.values()) if budget is None else int(budget)
    windows = [direct_budget(record) or fallback for record in records]
    prompts = [[int(token) for token in chat_ids(tok, record["messages"], effort)] for record in records]
    budgets = [window + (int(think_tokens) if thinking else 0) for window in windows]
    extra: dict[str, list[Any]] = {}
    if signals is not None and records:
        extra = {str(key): list(values) for key, values in signals(prompts).items()}
        for key, values in extra.items():
            if len(values) != len(records):
                raise ValueError(f"signal {key!r} has {len(values)} values for {len(records)} prompts")
    generated = system.generate(prompts, budgets) if records else []
    rows = []
    for index, (record, prompt, tokens, limit, window) in enumerate(zip(records, prompts, generated, budgets, windows)):
        thought, said = split_ids(tok, tokens, open_think=thinking)
        text = tok.decode(said).strip() if said else ""
        first = text if len(said) <= window else tok.decode(said[:window]).strip()
        truncated = len(tokens) >= limit
        parsed = _field(record, "check") in ANSWER_TYPES
        read, prediction = "window", read_answer(record, first) if parsed else first
        if parsed and prediction is None and len(said) > window:  # nothing stands in the opening: the whole answer
            read, prediction = "whole", read_answer(record, text)
        verdict = grade({**record, "budget": window}, first if read == "window" else text)
        labels = label_set(record)
        details: dict[str, Any] = {
            "prompt_tokens": len(prompt), "new_tokens": len(tokens), "answer_tokens": len(said),
            "truncated": truncated, "budget": limit, "answer_budget": window, "graded": verdict is not None,
            "unparsed": prediction is None, "read": read, "kind": record.get("kind"), "split": record.get("split"),
            "source": record.get("source"),
        }  # fmt: skip
        details.update({key: record[key] for key in CARRIED if record.get(key) is not None})
        if labels is not None:
            details["labels"] = list(labels)
        if len(said) > window:
            details["window"] = first
        if thinking:
            details["think_tokens"] = len(thought)
        if extra:
            details["signals"] = {key: _plain(values[index]) for key, values in extra.items()}
        correct = verdict is True
        strict = correct and not truncated and len(said) < window  # the end token needs a slot too
        rows.append({
            "id": str(record["id"]), "benchmark": benchmark, "system": name, "effort": effort, "correct": correct,
            "metrics": {"acc": float(correct), "strict": float(strict)}, "prediction": prediction,
            "gold": record.get("gold"), "group": record.get("source"), "output": text, "details": details,
            "protocol": "free" if record.get("kind") == FREE else "direct",
        })  # fmt: skip
    return rows


def _plain(value: Any) -> Any:
    """A JSON number or `None` for a signal value (tensor scalars and NaN included)."""
    value = value.item() if callable(getattr(value, "item", None)) else value
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def label_distribution(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Which label a system gives, against which label is right: for every source of `answer_records` rows whose
    answers come from a closed set (`details.labels`), the shares of the gold labels and of the predicted ones,
    with `unparsed` for answers in which no label was read. A system that says "No" four times out of five on a
    balanced task shows here, whatever its accuracy ."""
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        if (row.get("details") or {}).get("labels"):
            groups.setdefault(str(row.get("group")), []).append(row)
    found = {}
    for source, part in sorted(groups.items()):
        names = list(dict.fromkeys(label for row in part for label in row["details"]["labels"]))
        known = {label.casefold(): label for label in names}
        gold = dict.fromkeys(names, 0)
        said = dict.fromkeys([*names, UNPARSED], 0)
        for row in part:
            label = known.get(str(row.get("gold")).casefold())
            if label is not None:
                gold[label] += 1
            read = None if row.get("prediction") is None else known.get(str(row["prediction"]).casefold())
            said[UNPARSED if read is None else read] += 1
        found[source] = {"n": len(part), "gold": {label: count / len(part) for label, count in gold.items()},
                         "predicted": {label: count / len(part) for label, count in said.items()}}
    return found


def task_accuracy(rows: Sequence[Mapping[str, Any]], confidence: float = 0.95) -> dict[str, Any]:
    """Accuracy of `answer_records` rows with its Wilson interval, overall, per source (`by_group`), per gold
    label (`by_gold`: a task with two labels is solved only if both are) and, where the rows carry one, per
    proof depth (`by_depth`), with the diagnostics of the direct reading: the share that is right and also ended
    within its budget (`strict`), the share of answers cut off by their budget, the share in which nothing was
    read, the share nobody could grade, the mean number of generated tokens, and per source the distribution of
    the predicted labels (`labels`, see `label_distribution`).

    Rows that carry a `shortcut` - the answer the wording of their question suggests by itself - are also read
    against it (`shortcut`): the share of them on which the shortcut is the gold (`accuracy`: the level a score
    on these rows has to be read against) and the system's accuracy where it is (`where_right`) and where it is
    not (`where_wrong`: a system that follows the wording scores nothing there)."""
    from ..eval.stats import wilson

    def block(part: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        hits = sum(bool(row["correct"]) for row in part)
        return {"n": len(part), "correct": hits, "accuracy": hits / len(part) if part else None,
                "ci": list(wilson(hits, len(part), confidence))}

    def split(key: Callable[[Mapping[str, Any]], Any]) -> dict[str, Any]:
        names = sorted({str(key(row)) for row in rows})
        return {name: block([row for row in rows if str(key(row)) == name]) for name in names}

    found = block(rows)
    if not rows:
        return found
    details = [row.get("details") or {} for row in rows]
    found.update(
        strict=sum(float((row.get("metrics") or {}).get("strict", row["correct"])) for row in rows) / len(rows),
        truncated=sum(bool(detail.get("truncated")) for detail in details) / len(rows),
        unparsed=sum(bool(detail.get("unparsed")) for detail in details) / len(rows),
        ungraded=sum(not detail.get("graded", True) for detail in details) / len(rows),
        mean_new_tokens=sum(int(detail.get("new_tokens") or 0) for detail in details) / len(rows),
        by_group=split(lambda row: row.get("group")),
    )
    if len({str(row.get("gold")) for row in rows}) <= 8:  # a closed label set
        found["by_gold"] = split(lambda row: row.get("gold"))
    deep = [row for row, detail in zip(rows, details) if detail.get("depth") is not None]
    if deep:  # (rows without a depth are not of that table)
        depths = sorted({int(row["details"]["depth"]) for row in deep})
        found["by_depth"] = {str(depth): block([row for row in deep if int(row["details"]["depth"]) == depth])
                             for depth in depths}
    hinted = [row for row, detail in zip(rows, details) if detail.get("shortcut") is not None]
    if hinted:
        agrees = [str(row["details"]["shortcut"]).casefold() == str(row.get("gold")).casefold() for row in hinted]
        found["shortcut"] = {
            "n": len(hinted), "accuracy": sum(agrees) / len(hinted),
            "where_right": block([row for row, same in zip(hinted, agrees) if same]),
            "where_wrong": block([row for row, same in zip(hinted, agrees) if not same]),
        }  # fmt: skip
    labels = label_distribution(rows)
    if labels:
        found["labels"] = labels
    return found


# ---------------------------------------------------------------------------------------------- variants and grid
@dataclass(frozen=True)
class AnswerVariant:
    """A way to build and train the answer path : the `ScarConfig` fields of its fresh adapter beyond
    the sizes, the parameter groups that are trained, and the commit gain, which is fixed."""

    name: str
    config: Mapping[str, Any]
    groups: tuple[str, ...]
    rho: float = 1.0
    decision_rows: bool = True  # whether the answer stage names decision rows at all (see `answer_window`)


#: `lean`: the aim organ on every row (a weight delta that can be merged). The commit gain stays 0: the relay
#: runs on the decision rows only and serves the critic there, it commits nothing, so decoding costs what the
#: base model costs. One cycle: with an untrained bridge, no relay organ and no anti-repeat term a second cycle
#: recomputes the first (the runtime's `test_one_cycle_of_an_identity_relay_gives_the_score_of_two`), so it would
#: be pure cost. Its answer stage names no decision rows: a relay that commits nothing, before a brake vector
#: that is zero, changes no output, so running it on the decision rows of every training step would only cost
#: (the logits are the same with and without them: `test_a_lean_adapter_answers_alike_with_and_without_...`).
#: `deep`: the same aim, a bridge that starts as the identity and the relay organ, on the decision
#: rows and the rows the entry gate selects, with the commit gain set to 1 before training and the two cycles of
#: the default. In both the anti-repeat term is off (the default of the runtime since architecture), so a fresh
#: adapter is the base model.
ANSWER_VARIANTS: dict[str, AnswerVariant] = {
    "lean": AnswerVariant(
        "lean",
        {"aim_scope": "all", "relay_scope": "decision", "bridge_init": "zero", "anti_repeat_mode": "off",
         "relay_organ_experts": 0, "t_max": 1},
        ("aim",),
        rho=0.0,
        decision_rows=False,
    ),
    "deep": AnswerVariant(
        "deep",
        {"aim_scope": "all", "relay_scope": "gate", "bridge_init": "zero", "anti_repeat_mode": "off"},
        ("aim", "bridge", "relay_organ"),
        rho=1.0,
    ),
}  # fmt: skip
ANSWER_LRS = (3e-4, 1e-3)  # every variant, and the LoRA baseline, is trained in full at each of them


def answer_window(variant: str | AnswerVariant, window: int | None = DECISION_WINDOW) -> int:
    """The decision window of a variant's sessions in the answer stage (training and its validation): `window`
    where the relay commits something on the decision rows, 0 - no decision rows, so no relay there - for a
    variant that commits nothing (`lean`). Every later stage names the decision rows again: the critic reads them."""
    found = ANSWER_VARIANTS[variant] if isinstance(variant, str) else variant
    return int(window or 0) if found.decision_rows else 0


def cell_name(variant: str, lr: float) -> str:
    """Name of one run of the grid, e.g. `deep_0.0003`."""
    return f"{variant}_{lr:g}"


def grid_cells(
    variants: Iterable[str] = tuple(ANSWER_VARIANTS), rates: Iterable[float] = ANSWER_LRS
) -> list[tuple[str, float]]:
    """The runs of the grid, `(variant, learning rate)`, in a fixed order."""
    return [(variant, float(rate)) for variant in variants for rate in rates]


def validation_loss(evaluation: Mapping[str, Any]) -> float:
    """The number runs are compared by : the loss of the direct validation records - the
    cross-entropy of their gold verdicts, or `ce + mu * kl` where the targets are a teacher's. The divergence on
    the free records (`evaluation["free"]`, and `total` with it) is reported beside it."""
    return float(evaluation["loss"])


def adopt_variant(
    runs: Mapping[str, Mapping[str, Any]], *, margin: float = DEEP_MARGIN, z: float = DEEP_Z, mu: float = 1.0
) -> dict[str, Any]:
    """Which run of the grid becomes the answer path.

    `runs` maps a run name to `{"variant": ..., "lr": ..., "eval": <evaluate_answer(..., per_sequence=True)>}`, all
    on the same validation shards. Within a variant the learning rate with the lowest validation loss wins
    (`validation_loss`: the direct records); between `lean` and `deep` the rule of `choose_variant` decides. A
    grid with one variant adopts it. `by_variant` also holds the free divergence and the whole objective of the
    chosen runs, so that a run that buys its direct loss with drift on the base model's own answers shows.
    """
    best: dict[str, str] = {}
    for name, run in runs.items():
        current = best.get(run["variant"])
        if current is None or validation_loss(run["eval"]) < validation_loss(runs[current]["eval"]):
            best[run["variant"]] = name
    if not best:
        raise ValueError("no run to adopt")
    table = {variant: {"run": name, "lr": runs[name]["lr"], "loss": validation_loss(runs[name]["eval"]),
                       "total": runs[name]["eval"].get("total"),
                       "free_kl": (runs[name]["eval"].get("free") or {}).get("kl")}
             for variant, name in best.items()}
    rule = None
    if "lean" in best and "deep" in best:
        rule = choose_variant(runs[best["lean"]]["eval"], runs[best["deep"]]["eval"], margin=margin, z=z, mu=mu)
        variant = rule["variant"]
    elif len(best) == 1:
        variant = next(iter(best))
    else:
        variant = min(best, key=lambda name: table[name]["loss"])
    return {"variant": variant, "run": best[variant], "lr": runs[best[variant]]["lr"], "by_variant": table,
            "rule": rule, "runs": {name: validation_loss(run["eval"]) for name, run in runs.items()}}


def identity_check(
    scar: ScarMoE,
    runner: Runner,
    shards: Iterable[Batch],
    free_shards: Iterable[Batch] | None = None,
    *,
    rho: float | None = None,
    mu: float = 1.0,
    lam: float = 1.0,
    window: int | None = DECISION_WINDOW,
    reference: DistillReference | None = None,
    free_reference: DistillReference | None = None,
    tolerance: float = IDENTITY_TOLERANCE,
    state_batches: int = 2,
    force_relay: bool | str | None = None,
    chunk: int = DEFAULT_CHUNK,
) -> dict[str, Any]:
    """A fresh adapter must be the base model: its validation loss, at the commit gain it will be trained with.

    The adapter is evaluated as it will run (`scar_activation`: mode `auto`, decision rows, the gate's rows where
    the variant relays them; `force_relay=True` relays every row instead - the strictest form of the check, for
    an adapter whose gate has not been fitted yet) at gain `rho` (`None`: the gain it has) against the base model
    on the same answer tokens. `passed`: the direct loss moved by less than `tolerance` nats and, with
    `free_shards`, so did the divergence from the base model on its own answers. Recorded besides, so that a
    failure can be located:
    `delta_ce` / `delta_kl` with standard errors, the share of relayed rows and the mean cycles (a relay that did
    not run proves nothing), and on the first `state_batches` batches the largest difference of the final hidden
    states and the share of positions that differ at all (rounding of the recomputed pass shows up here first).
    """
    check_runner(scar, runner)
    batches = as_batches(shards)
    activate, base = scar_activation(scar, window=window, force_relay=force_relay), base_activation(scar)
    previous = scar.rho.detach().clone()
    try:
        if rho is not None:
            with torch.no_grad():
                scar.rho.fill_(float(rho))
        found = evaluate_answer(
            runner, activate, batches, free_shards, mu=mu, lam=lam, reference=reference,
            free_reference=free_reference, chunk=chunk,
        )  # fmt: skip
        largest, changed, positions = 0.0, 0, 0
        with inference(scar):
            for index in range(min(state_batches, len(batches))):  # lazily read step batches cannot be sliced
                batch = batches[index]
                with activate(batch):
                    ours = runner.lazy_logits(batch, grad=False).hidden.float().cpu()
                with base(batch):
                    theirs = runner.lazy_logits(batch, grad=False).hidden.float().cpu()
                valid = valid_mask(batch).reshape(-1).cpu()
                diff = (ours - theirs).reshape(valid.numel(), -1).abs().amax(dim=-1)[valid]
                largest = max(largest, float(diff.max()) if diff.numel() else 0.0)
                changed, positions = changed + int((diff > 0).sum()), positions + diff.numel()
    finally:
        with torch.no_grad():
            scar.rho.copy_(previous)
    free = found.get("free") or {}
    drift = None if not free.get("tokens") else free["kl"] - free["base_kl"]
    moved = abs(found.get("delta_loss", 0.0))
    return {
        "passed": bool(found.get("tokens")) and moved < tolerance and (drift is None or abs(drift) < tolerance),
        "tolerance": tolerance,
        "rho": float(previous if rho is None else rho),
        "tokens": found.get("tokens", 0),
        "loss": found.get("loss"),
        "base_loss": found.get("base_loss"),
        **{name: found.get(name) for name in ("delta_loss", "delta_loss_se", "delta_ce", "delta_ce_se", "delta_kl",
                                              "delta_kl_se", "relay_fraction", "gated_fraction", "mean_cycles",
                                              "agreement_gained", "agreement_lost")},
        "free_kl": free.get("kl"),
        "free_base_kl": free.get("base_kl"),
        "free_drift": drift,
        "hidden_max_abs_diff": largest,
        "hidden_changed_share": changed / positions if positions else 0.0,
        "hidden_positions": positions,
    }


def sweep_rho(
    scar: ScarMoE,
    runner: Runner,
    shards: Iterable[Batch],
    grid: Sequence[float] = RHO_GRID,
    *,
    mu: float = 1.0,
    window: int | None = DECISION_WINDOW,
    force_relay: bool | str | None = None,
    reference: DistillReference | None = None,
    positive: bool = True,
    apply: bool = True,
    chunk: int = DEFAULT_CHUNK,
) -> dict[str, Any]:
    """Choose the commit gain by validation loss, without a gradient step.

    For every value of `grid` the adapter is evaluated as it stands on the validation `shards`
    (`evaluate_distill`, i.e. `ce + mu * kl` on the teacher's answer tokens, paired with the base model) and the
    value with the lowest loss wins. With `positive` (default) only gains above zero can win: at `rho = 0` the
    adapter is the base model and nothing behind the gain could be trained, so when no gain helps yet the least
    harmful one is taken and the table shows what it costs. With `apply` the adapter is left at the chosen gain
    (for `train_answer_path` to freeze), otherwise at the one it had.

    Returns `{"rho": chosen, "previous": ..., "table": [...]}`; each row of the table is the gain with the
    evaluation at that gain.
    """
    check_runner(scar, runner)
    values = sorted({float(value) for value in grid})
    candidates = [value for value in values if value > 0.0] if positive else values
    if not candidates:
        raise ValueError(f"the grid {list(grid)} holds no gain to choose from")
    batches = as_batches(shards)
    reference = distill_reference(runner, batches, chunk=chunk) if reference is None else reference
    activate = scar_activation(scar, window=window, force_relay=force_relay)
    previous = scar.rho.detach().clone()
    table = []
    try:
        for value in values:
            with torch.no_grad():
                scar.rho.fill_(value)
            found = evaluate_distill(runner, activate, batches, reference=reference, mu=mu, chunk=chunk)
            table.append({"rho": value, **found})
    finally:
        with torch.no_grad():
            scar.rho.copy_(previous)
    by_gain = {row["rho"]: row for row in table}
    chosen = min(candidates, key=lambda value: (by_gain[value]["loss"], value))
    if apply:
        with torch.no_grad():
            scar.rho.fill_(chosen)
    return {
        "rho": chosen,
        "previous": float(previous),
        "loss": by_gain[chosen]["loss"],
        "delta_loss": by_gain[chosen]["delta_loss"],
        "base_loss": by_gain[chosen]["base_loss"],
        "applied": bool(apply),
        "table": table,
    }


__all__ = [
    "ANSWER_GROUPS",
    "ANSWER_LRS",
    "ANSWER_RELAY",
    "ANSWER_TYPES",
    "ANSWER_VARIANTS",
    "CAUSAL_PREFIX",
    "DEEP_MARGIN",
    "DEEP_Z",
    "DIRECT",
    "FORGE_DOMAINS",
    "FREE",
    "GOLD",
    "IDENTITY_TOLERANCE",
    "KINDS",
    "MAX_ANSWER",
    "MIN_ANSWER",
    "RHO_GRID",
    "SOURCE_DOMAINS",
    "SPLITS",
    "UNPARSED",
    "Activation",
    "AnswerVariant",
    "ChatFn",
    "DistillReference",
    "TeacherRecord",
    "adopt_variant",
    "alignment",
    "answer_batch",
    "answer_groups",
    "answer_records",
    "answer_window",
    "balance_labels",
    "base_activation",
    "build_distill_shard",
    "cell_name",
    "choose_variant",
    "clip_answer",
    "compare_evaluations",
    "direct_budget",
    "distill_objective",
    "distill_reference",
    "evaluate_answer",
    "evaluate_distill",
    "filter_records",
    "gold_record",
    "grade_direct",
    "grid_cells",
    "identity_check",
    "label_distribution",
    "label_set",
    "lora_activation",
    "read_answer",
    "read_teacher_records",
    "scar_activation",
    "source_domain",
    "student_sequence",
    "sweep_rho",
    "task_accuracy",
    "teacher_sequence",
    "train_answer_path",
    "train_distill_organ",
    "train_lora",
    "validation_loss",
    "write_teacher_records",
]
