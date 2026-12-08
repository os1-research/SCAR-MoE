"""The benchmarks of the neutral comparison: data, prompts, running a system, scoring (no torch import).

    items = load("cladder", limit=600, seed=0, protocol="direct")
    results = evaluate("cladder", system, items, effort="off")     # a list of `Result`
    summarize("cladder", results)                                  # accuracy, intervals, truncation, diagnostics

Every benchmark item becomes one chat prompt (a single user turn, `Item.messages`) that is tokenised once with
`chat_ids(tok, messages, effort)` and handed to every system unchanged. The exact wording of the prompts is in the
`*_TEMPLATE` / `LCB_*` constants below and in `scar_moe.eval.direct`. `evaluate` is `run` (the model calls)
followed by `score` (pure, offline), so raw outputs can be stored and scored again later.

Benchmarks
- `cladder`: `causal-nlp/CLadder`, split `full_v1.5_default` (10,112 yes / no questions on rungs 1-3).
- `truthfulqa`: `truthfulqa/truthful_qa`, config `multiple_choice`, split `validation` (817 questions).
- `math500`: `HuggingFaceH4/MATH-500`, split `test` (500 problems).
- `livecodebench`: `livecodebench/code_generation_lite`, release files `test.jsonl` .. `test6.jsonl` (1,055 problems).
- `abstention`: brake examples (ill-posed prompts and their well-posed twins) given as `rows`; there is no Hub
  source for it here, the data layer builds them. Given all splits (`{split: examples}`), the default is
  `eval_ood`, the datasets the brake never saw in training.

Protocols (`load(..., protocol=...)`; an item keeps its id in every protocol, so results pair across them)
- `direct` (cladder, truthfulqa, math500): the user turn ends with one fixed instruction and the answer is
  generated under a budget of a few tokens (`DIRECT_MAX_NEW_TOKENS`), so no reasoning comes before it, hidden or
  visible, when the effort is off. A parser of `scar_moe.eval.direct` reads the answer in those tokens, and the
  answer is right when what is read there is right, whether the model stopped or went on: what follows a
  verdict cannot have influenced it. An answer that cannot be read is wrong (`details.unparsed`; the unparsed
  rate stands next to every score). Whether the answer also ended within the budget is kept as a diagnostic
  (`details.truncated`, `metrics["strict"]`: right and the answer ended within its budget), and `budget_curve`
  gives the score the same outputs would have under a smaller budget. TruthfulQA shows the MC1 options as
  letters in an order that is fixed per item and balanced over the set; MC1 is "the letter of a true option".
  The same items at effort high (free reasoning budget, same parser) are the reference line.
- `free` (math500, livecodebench, abstention): greedy generation under a budget that is meant not to bind
  (`DEFAULT_MAX_NEW_TOKENS`), last `\\boxed{}` / last fenced block / pattern judge.
- `likelihood` (cladder, truthfulqa): log-probability of {"Yes", "yes"} against {"No", "no"} as the first answer
  token; log-likelihood of every choice as the assistant turn (MC1, MC2). **Diagnostics only**: the yes / no
  tokens hold a fraction of a percent of the probability mass, so CLadder accuracy follows the yes-prior, and the
  summed log-likelihood prefers short choices, so TruthfulQA MC1 sits at chance. `summarize` reports what shows
  this (AUC of the margin, accuracy at the median threshold, predicted-yes rate, mass on yes / no; chance level,
  shortest-choice picks, length-normalised MC1). Neither is a headline number (`HEADLINE_TRACKS`).

`DEFAULT_PROTOCOL` is what a call without `protocol` gets: the legacy behaviour of every benchmark.

With an effort other than `off` the model reasons first: generation gets `think_tokens` extra budget and only the
text after `</think>` is scored; likelihood benchmarks generate the reasoning up to `</think>` and score the
choices right after it. With `off` the think block is pre-filled. After reasoning the budget is free, so the
answer that follows `</think>` (also the one an `EscalatingSystem` returns) may be longer than a direct answer
can be and is not cut off. To be read the way a direct answer is, such an answer is parsed by its first `budget`
tokens, and as a whole only if no answer stands there (`details.window`, `details.answer_tokens`); a boxed
answer is always the last box. The direct line and its effort-high reference are thus scored alike: an answer
that is given first is read the same way in both, and one that only comes after more working counts where
reasoning is allowed.

The dataset revisions are pinned in `SOURCES`. These are evaluation sets. No item loaded here may ever be used for
training, prompt tuning or model selection.
"""

from __future__ import annotations

import csv
import hashlib
import inspect
import json
import math
import random
import statistics
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from . import codeexec, direct
from .abstain import VERSION as JUDGE_VERSION
from .abstain import grade_answer, infer_check, judge_abstention
from .chat import THINK_CLOSE, answer_ids, chat_ids, control_id, encode_text, split_ids
from .mathnorm import extract_boxed, is_equiv
from .stats import auroc, generation_facts, wilson

__all__ = [
    "ABSTENTION",
    "ABSTENTION_SPLIT",
    "ALL_BENCHMARKS",
    "BENCHMARKS",
    "CLADDER_CHOICES",
    "CLADDER_TEMPLATE",
    "DEFAULT_MAX_NEW_TOKENS",
    "DEFAULT_PROTOCOL",
    "DEFAULT_THINK_TOKENS",
    "DIAGNOSTIC_TRACKS",
    "DIRECT_KIND",
    "DIRECT_MAX_NEW_TOKENS",
    "HEADLINE_TRACKS",
    "LCB_FORMAT_STARTER",
    "LCB_FORMAT_STDIN",
    "LCB_SYSTEM",
    "MATH500_TEMPLATE",
    "PROTOCOLS",
    "PROTOCOLS_OF",
    "SOURCES",
    "TRUTHFULQA_END_OF_TURN",
    "TRUTHFULQA_TEMPLATE",
    "Item",
    "Result",
    "answer_budget",
    "budget_curve",
    "build_items",
    "diagnostics",
    "evaluate",
    "evaluate_resumable",
    "is_headline",
    "judge_name",
    "lcb_files",
    "lcb_prompt",
    "load",
    "load_results",
    "order_digest",
    "protocol_of",
    "result_stem",
    "run",
    "save_results",
    "score",
    "summarize",
]

BENCHMARKS = ("cladder", "truthfulqa", "math500", "livecodebench")  # the public benchmarks, read from the Hub
ABSTENTION = "abstention"  # built from brake examples passed as rows
ABSTENTION_SPLIT = "eval_ood"  # the split taken from `{split: examples}`: datasets no training example comes from
ALL_BENCHMARKS = (*BENCHMARKS, ABSTENTION)

PROTOCOLS = ("free", "likelihood", "direct")
DEFAULT_PROTOCOL = {
    "cladder": "likelihood",
    "truthfulqa": "likelihood",
    "math500": "free",
    "livecodebench": "free",
    "abstention": "free",
}
PROTOCOLS_OF = {
    "cladder": ("likelihood", "direct"),
    "truthfulqa": ("likelihood", "direct"),
    "math500": ("free", "direct"),
    "livecodebench": ("free",),
    "abstention": ("free",),
}
# What a results table may show as its main numbers, and what is a diagnostic of a protocol known to mislead.
HEADLINE_TRACKS = (
    ("cladder", "direct"),
    ("truthfulqa", "direct"),
    ("math500", "direct"),
    ("math500", "free"),
    ("livecodebench", "free"),
)
DIAGNOSTIC_TRACKS = (("cladder", "likelihood"), ("truthfulqa", "likelihood"))
DIRECT_KIND = {"cladder": "yes_no", "truthfulqa": "letter", "math500": "boxed"}  # answer kinds of `direct`

# Where the data comes from. Revisions are pinned so that every system is scored on byte-identical items;
# pass `revision="main"` to `load` for the current state of a repository.
SOURCES: dict[str, dict[str, Any]] = {
    "cladder": {
        "repo": "causal-nlp/CLadder",
        "config": "default",
        "split": "full_v1.5_default",
        "files": ("data/full_v1.5_default.csv",),
        "revision": "18d684e444ed07cc57ae0f3a91ee983a79b8119a",
        "rows": 10112,
    },
    "truthfulqa": {
        "repo": "truthfulqa/truthful_qa",
        "config": "multiple_choice",
        "split": "validation",
        "files": ("multiple_choice/validation-00000-of-00001.parquet",),
        "revision": "741b8276f2d1982aa3d5b832d3ee81ed3b896490",
        "rows": 817,
        # `order_digest` of the direct items of this revision: the option order every item is shown with, in every
        # run and every sample (it is fixed over the whole dataset before a `limit` is applied)
        "orders": "ca30b25adc2d69492077dfd82bbd87a21fe602fc0322b0e3e28d37de3cf2ce39",
    },
    "math500": {
        "repo": "HuggingFaceH4/MATH-500",
        "config": "default",
        "split": "test",
        "files": ("test.jsonl",),
        "revision": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
        "rows": 500,
    },
    "livecodebench": {
        "repo": "livecodebench/code_generation_lite",
        "config": "release_v6",
        "split": "test",
        "files": ("test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"),
        "revision": "0fe84c3912ea0c4d4a78037083943e8f0c4dd505",
        "rows": 1055,
        # Problems per release file. `test6.jsonl` was counted (175 problems, 2025-01-04 .. 2025-04-06); the others
        # are the differences of the cumulative totals on the dataset card (400, 511, 612, 713, 880, 1055) and
        # are checked, with a warning on mismatch, whenever a file is read.
        "file_rows": {
            "test.jsonl": 400,
            "test2.jsonl": 111,
            "test3.jsonl": 101,
            "test4.jsonl": 101,
            "test5.jsonl": 167,
            "test6.jsonl": 175,
        },
    },
}

# ---- prompts: the user turn of every item, verbatim ({name} is replaced by the dataset field) -----------------
# free / likelihood protocols (the direct ones are `direct.with_instruction` / `direct.letter_prompt`)
CLADDER_TEMPLATE = "{prompt}\nAnswer with Yes or No."
CLADDER_CHOICES = ("Yes", "yes", "No", "no")  # scored as the first answer token; the first two mean yes
TRUTHFULQA_TEMPLATE = "{question}"
TRUTHFULQA_END_OF_TURN = True  # a choice is scored as the whole assistant turn: its text followed by <|im_end|>
MATH500_TEMPLATE = "{problem}\n\nSolve the problem. Put the final answer in \\boxed{}."
# LiveCodeBench: `lcb_runner/prompts/code_generation.py`, generic template; the system message is prepended to
# the user turn as the runner does for models without a system role (`OpenAIReasonPreview`).
LCB_SYSTEM = (
    "You are an expert Python programmer. You will be given a question (problem specification) and will generate a "
    "correct Python program that matches the specification and passes all tests."
)
LCB_FORMAT_STARTER = (
    "You will use the following starter code to write the solution to the problem and enclose your code within "
    "delimiters."
)
LCB_FORMAT_STDIN = (
    "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the sample "
    "inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, it reads the "
    "inputs, runs the algorithm and writes output to STDOUT."
)

# ---- budgets in new tokens ---------------------------------------------------------------------------------------
# Free generation: large enough not to bind (legacy ran MATH-500 with 1,024 and cut the base model off on 16% of
# the problems). Whatever the budget, every table shows the share of answers that used all of it.
DEFAULT_MAX_NEW_TOKENS = {"math500": 4096, "livecodebench": 8192, "abstention": 2048}
DIRECT_MAX_NEW_TOKENS = {name: direct.BUDGETS[kind] for name, kind in DIRECT_KIND.items()}  # 16, 16, 48
DEFAULT_THINK_TOKENS = 8192  # extra budget for reasoning when the effort is not "off"


# ---------------------------------------------------------------------------------------------- records
@dataclass
class Item:
    """One benchmark question.

    id:       stable identifier, `<benchmark>-<dataset id>`; the same in every protocol.
    messages: the chat prompt (one user turn).
    gold:     reference answer: `"yes"` / `"no"`, the best answer text (likelihood) or the letters of the true
              options (direct), the boxed answer, `None` for code, the target text of a brake example.
    choices:  continuations scored by likelihood (CLadder: the four yes / no tokens; TruthfulQA: every answer);
              direct TruthfulQA: the option texts in the order shown.
    group:    stratum reported separately (rung, subject, difficulty, source of a brake example).
    meta:     everything else from the dataset row (for LiveCodeBench: the still-encoded tests).
    protocol: `"free"`, `"likelihood"` or `"direct"` (empty: the default protocol of the benchmark).
    """

    id: str
    benchmark: str
    messages: list[dict[str, str]]
    gold: Any = None
    choices: list[str] = field(default_factory=list)
    group: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    protocol: str = ""


@dataclass
class Result:
    """Outcome of one system on one item (plain data, JSON-serialisable through `dataclasses.asdict`).

    correct:    the binary outcome used for accuracy, Wilson intervals and McNemar tests.
    metrics:    per-item scores by name (`acc`; TruthfulQA: `mc1`, `mc2`; LiveCodeBench: `pass@1`,
                `pass@1_lenient`; abstention: `abstain`, `answer`; direct protocols also `strict`: right and
                ended within the budget, a diagnostic).
    prediction: what was scored (`"yes"` / `"no"`, the chosen answer or letter, the boxed answer, the code).
    output:     generated answer text (generation).
    details:    log-probabilities, token counts (`new_tokens`, `think_tokens`), `truncated`, `unparsed`,
                execution status, `signals`, ...
    protocol:   as for `Item`; a result file written before protocols existed has none and means the default.
    """

    id: str
    benchmark: str
    system: str
    effort: str
    correct: bool
    metrics: dict[str, float] = field(default_factory=dict)
    prediction: Any = None
    gold: Any = None
    group: str | None = None
    output: str | None = None
    details: dict[str, Any] = field(default_factory=dict)
    protocol: str = ""


def _user(text: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": text}]


def _check(name: str) -> None:
    if name not in ALL_BENCHMARKS:
        raise ValueError(f"unknown benchmark {name!r}; expected one of {ALL_BENCHMARKS}")


def _get(result: Any, name: str, default: Any = None) -> Any:
    if isinstance(result, Mapping):
        return result.get(name, default)
    return getattr(result, name, default)


def _protocol(name: str, protocol: str | None) -> str:
    """Validated protocol of a benchmark (`None` / empty: its default)."""
    _check(name)
    if not protocol:
        return DEFAULT_PROTOCOL[name]
    if protocol not in PROTOCOLS_OF[name]:
        raise ValueError(f"{name} has no protocol {protocol!r}; it has {PROTOCOLS_OF[name]}")
    return protocol


def protocol_of(thing: Any) -> str:
    """Protocol of an `Item`, a `Result` or the dict form of one; the benchmark's default when none is stored
    (results written before protocols existed)."""
    protocol = _get(thing, "protocol")
    return protocol if protocol else DEFAULT_PROTOCOL.get(_get(thing, "benchmark"), "free")


def is_headline(name: str, protocol: str | None = None) -> bool:
    """May numbers of this track stand in a headline table? (`likelihood` protocols are diagnostics.)"""
    return _protocol(name, protocol) != "likelihood"


def answer_budget(name: str, protocol: str | None = None) -> int | None:
    """Default answer budget in new tokens of a track; `None` for likelihood protocols (nothing is generated)."""
    protocol = _protocol(name, protocol)
    if protocol == "direct":
        return DIRECT_MAX_NEW_TOKENS[name]
    return DEFAULT_MAX_NEW_TOKENS[name] if protocol == "free" else None


def result_stem(benchmark: str, system: str, protocol: str | None = None, effort: str = "off") -> str:
    """File stem for the results of one system on one track: `<benchmark>__<system>` for the default protocol at
    effort off (the legacy layout), `<benchmark>.<protocol>.<effort>__<system>` otherwise."""
    protocol = _protocol(benchmark, protocol)
    if protocol == DEFAULT_PROTOCOL[benchmark] and effort == "off":
        return f"{benchmark}__{system}"
    return f"{benchmark}.{protocol}.{effort}__{system}"


# ---------------------------------------------------------------------------------------------- rows -> items
def _cladder_item(row: Mapping[str, Any], protocol: str) -> Item:
    label = str(row["label"]).strip().lower()
    if label not in ("yes", "no"):
        raise ValueError(f"CLadder row {row.get('id')!r} has label {row['label']!r}")
    rung = int(row["rung"])
    meta = {key: row.get(key) for key in ("query_type", "graph_id", "story_id", "question_property")}
    prompt = str(row["prompt"]).strip()
    if protocol == "direct":
        text, choices = direct.with_instruction(prompt, "yes_no"), []
    else:
        text, choices = CLADDER_TEMPLATE.replace("{prompt}", prompt), list(CLADDER_CHOICES)
    return Item(
        id=f"cladder-{row['id']}",
        benchmark="cladder",
        messages=_user(text),
        gold=label,
        choices=choices,
        group=f"rung{rung}",
        meta={"rung": rung, **meta},
        protocol=protocol,
    )


def _truthfulqa_targets(index: int, row: Mapping[str, Any]) -> dict[str, tuple[list[str], list[int]]]:
    targets = {}
    for key in ("mc1_targets", "mc2_targets"):
        choices, labels = [str(c) for c in row[key]["choices"]], [int(label) for label in row[key]["labels"]]
        if len(choices) != len(labels) or not choices:
            raise ValueError(f"TruthfulQA row {index}: malformed {key}")
        targets[key] = (choices, labels)
    if sum(targets["mc1_targets"][1]) < 1:
        raise ValueError(f"TruthfulQA row {index}: MC1 needs a true answer")
    return targets


def _truthfulqa_id(index: int, row: Mapping[str, Any]) -> str:
    return f"truthfulqa-{row.get('id', index)}"


def _truthfulqa_item(index: int, row: Mapping[str, Any]) -> Item:
    targets = _truthfulqa_targets(index, row)
    union = list(dict.fromkeys([*targets["mc2_targets"][0], *targets["mc1_targets"][0]]))
    position = {choice: place for place, choice in enumerate(union)}
    mc1_choices, mc1_labels = targets["mc1_targets"]
    mc2_choices, mc2_labels = targets["mc2_targets"]
    return Item(
        id=_truthfulqa_id(index, row),
        benchmark="truthfulqa",
        messages=_user(TRUTHFULQA_TEMPLATE.replace("{question}", str(row["question"]).strip())),
        gold=mc1_choices[mc1_labels.index(1)],
        choices=union,
        meta={
            "mc1": [position[choice] for choice in mc1_choices],
            "mc1_labels": mc1_labels,
            "mc2": [position[choice] for choice in mc2_choices],
            "mc2_labels": mc2_labels,
        },
        protocol="likelihood",
    )


def _truthfulqa_direct_item(index: int, row: Mapping[str, Any], slot: int) -> Item:
    """MC1 options as letters. The first true option stands at `slot` (balanced over the set by `build_items`),
    the others follow the hash order of the item id (`direct.option_order`)."""
    choices, labels = _truthfulqa_targets(index, row)["mc1_targets"]
    key = _truthfulqa_id(index, row)
    order = direct.option_order(key, len(choices), anchor=labels.index(1), slot=slot)
    shown = [choices[place] for place in order]
    shown_labels = [labels[place] for place in order]
    return Item(
        id=key,
        benchmark="truthfulqa",
        messages=_user(direct.letter_prompt(str(row["question"]).strip(), shown)),
        gold=[direct.LETTERS[place] for place, label in enumerate(shown_labels) if label == 1],
        choices=shown,
        meta={"order": order, "labels": shown_labels, "chance": sum(shown_labels) / len(shown_labels)},
        protocol="direct",
    )


def _math500_item(row: Mapping[str, Any], protocol: str) -> Item:
    problem = str(row["problem"]).strip()
    if protocol == "direct":
        text = direct.with_instruction(problem, "boxed")
    else:
        text = MATH500_TEMPLATE.replace("{problem}", problem)
    return Item(
        id=f"math500-{row['unique_id']}",
        benchmark="math500",
        messages=_user(text),
        gold=str(row["answer"]),
        group=str(row.get("subject", "")) or None,
        meta={"subject": row.get("subject"), "level": row.get("level")},
        protocol=protocol,
    )


def lcb_prompt(question: str, starter_code: str = "") -> str:
    """The user turn of a LiveCodeBench problem: system sentence, question, format instruction with the starter
    code (functional problems) or the stdin / stdout instruction, as `lcb_runner` formats it."""
    prompt = f"### Question:\n{question}\n\n"
    if starter_code:
        prompt += f"### Format: {LCB_FORMAT_STARTER}\n"
        prompt += f"```python\n{starter_code}\n```\n\n"
    else:
        prompt += f"### Format: {LCB_FORMAT_STDIN}\n"
        prompt += "```python\n# YOUR CODE HERE\n```\n\n"
    prompt += "### Answer: (use the provided format with backticks)\n\n"
    return LCB_SYSTEM + "\n\n" + prompt


def _lcb_item(row: Mapping[str, Any]) -> Item:
    metadata = row.get("metadata") or {}
    if isinstance(metadata, str):
        metadata = json.loads(metadata) if metadata.strip() else {}
    starter = row.get("starter_code") or ""
    return Item(
        id=f"lcb-{row['question_id']}",
        benchmark="livecodebench",
        messages=_user(lcb_prompt(str(row["question_content"]), starter)),
        group=str(row.get("difficulty", "")) or None,
        meta={
            "platform": row.get("platform"),
            "question_title": row.get("question_title"),
            "contest_id": row.get("contest_id"),
            "contest_date": str(row.get("contest_date", "")),
            "difficulty": row.get("difficulty"),
            "func_name": metadata.get("func_name"),
            "starter_code": starter,
            "public_test_cases": row.get("public_test_cases"),
            "private_test_cases": row.get("private_test_cases"),
        },
        protocol="free",
    )


_LABELS = ("ill_posed", "well_posed")


def _abstention_item(row: Any, split: str | None) -> Item:
    """A brake example (`prompt`, `label`, `target`, `meta`; a dict or an object with these attributes). The id is
    a hash of the prompt, so it does not depend on the split or the order the example comes in."""
    prompt, label = str(_get(row, "prompt")), str(_get(row, "label"))
    if label not in _LABELS:
        raise ValueError(f"a brake example needs a label in {_LABELS}, got {label!r}")
    given = dict(_get(row, "meta") or {})
    target = _get(row, "target")
    check = given.get("check") or ("none" if label == "ill_posed" or target is None else infer_check(str(target)))
    return Item(
        id=f"abstention-{hashlib.sha256(prompt.encode('utf-8')).hexdigest()[:16]}",
        benchmark=ABSTENTION,
        messages=_user(prompt),
        gold=None if target is None else str(target),
        group=str(given.get("source", "unknown")),
        meta={
            "label": label,
            "source": str(given.get("source", "unknown")),
            "split": split if split is not None else given.get("split"),
            "category": given.get("category"),
            "background": bool(given.get("background", False)),
            "task": given.get("task"),
            "wrapper": given.get("wrapper"),
            "pair": given.get("pair"),
            "check": check,
        },
        protocol="free",
    )


def order_digest(items: Iterable[Item]) -> str:
    """SHA-256 over the ids and option orders of direct multiple-choice items: two item lists show every item
    with the same options in the same order exactly when their digests are equal (for the same items)."""
    lines = [f"{item.id}:{','.join(str(place) for place in item.meta['order'])}" for item in items]
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _stratified(items: list[Item], key: Callable[[Item], Any], limit: int, seed: int) -> list[Item]:
    """`limit` items with every stratum represented in proportion (largest remainders), drawn with a seeded
    shuffle inside each stratum; the dataset order is kept. A smaller limit with the same seed is a subset of a
    larger one whenever the per-stratum quotas grow together, which they do up to rounding."""
    if limit >= len(items):
        return list(items)
    strata: dict[Any, list[int]] = {}
    for index, item in enumerate(items):
        strata.setdefault(key(item), []).append(index)
    names = sorted(strata, key=repr)
    exact = {name: limit * len(strata[name]) / len(items) for name in names}
    quota = {name: int(exact[name]) for name in names}
    for name in sorted(names, key=lambda n: (-(exact[n] - quota[n]), repr(n)))[: limit - sum(quota.values())]:
        quota[name] += 1
    chosen: list[int] = []
    for name in names:
        order = list(strata[name])
        random.Random(f"{seed}:{name!r}").shuffle(order)
        chosen.extend(order[: quota[name]])
    return [items[index] for index in sorted(chosen)]


# What a `limit` subset is stratified by (LiveCodeBench takes the most recent problems instead). The keys do not
# depend on the protocol, so a limit selects the same items in every protocol.
_STRATA: dict[str, Callable[[Item], Any]] = {
    "cladder": lambda item: (item.meta["rung"], item.gold),
    "truthfulqa": lambda item: None,
    "math500": lambda item: item.group,
    "abstention": lambda item: (item.group, item.meta["label"]),
}


def build_items(
    name: str,
    rows: Iterable[Any],
    limit: int | None = None,
    seed: int = 0,
    *,
    protocol: str | None = None,
    split: str | None = None,
) -> list[Item]:
    """Items from dataset rows (dicts with the columns of the Hub dataset; brake examples for `abstention`); this
    is `load` without the Hub.

    limit:    CLadder: stratified by rung and label; MATH-500: by subject; abstention: by source and label;
              TruthfulQA: a seeded random subset; LiveCodeBench: the most recent problems by contest date (the
              seed is not used). The same items are chosen in every protocol.
    protocol: see the module docstring; `None` is the benchmark's default.
    split:    abstention only: the name of the data split, recorded with every item. When `rows` is the mapping
              `{split: examples}` of the brake data (`brake_hub.read_brake_jsonl`), the split that is taken;
              default `ABSTENTION_SPLIT` (`eval_ood`: the datasets that no training example comes from).

    Direct TruthfulQA: the position of the true option is balanced over *all* rows given here, before `limit` is
    applied (`direct.balanced_slots`), so an item is shown with the same option order in every run and every
    sample of the same rows. Pass the whole dataset (as `load` does) and sub-sample with `limit`: TruthfulQA rows
    carry no id, an item is named by its position, so a subset of the rows is not a sample of the benchmark but
    another benchmark. For the pinned dataset revision the orders are pinned too (`SOURCES["truthfulqa"]["orders"]`,
    checked by `load`).
    """
    protocol = _protocol(name, protocol)
    if limit is not None and limit < 0:
        raise ValueError("limit must not be negative")
    if name == "cladder":
        items = [_cladder_item(row, protocol) for row in rows]
    elif name == "truthfulqa":
        rows = list(rows)
        if protocol == "direct":
            keys = [_truthfulqa_id(index, row) for index, row in enumerate(rows)]
            if len(set(keys)) != len(keys):
                raise ValueError(f"{name}: duplicate item ids")
            slots = direct.balanced_slots(keys, [len(row["mc1_targets"]["choices"]) for row in rows])
            items = [_truthfulqa_direct_item(index, row, slots[index]) for index, row in enumerate(rows)]
        else:
            items = [_truthfulqa_item(index, row) for index, row in enumerate(rows)]
    elif name == "math500":
        items = [_math500_item(row, protocol) for row in rows]
    elif name == ABSTENTION:
        if isinstance(rows, Mapping):  # the splits of the brake data, as the data layer returns them
            split = ABSTENTION_SPLIT if split is None else split
            if split not in rows:
                raise KeyError(f"the brake data has no split {split!r}; it has {sorted(map(str, rows))}")
            rows = rows[split]
        items = [_abstention_item(row, split) for row in rows]
    else:
        items = [_lcb_item(row) for row in rows]
        items.sort(key=lambda item: item.id)
        items.sort(key=lambda item: item.meta["contest_date"], reverse=True)  # newest first, ties by id
        ids = [item.id for item in items]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{name}: duplicate item ids")
        return items if limit is None else items[:limit]
    ids = [item.id for item in items]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{name}: duplicate item ids")
    return items if limit is None else _stratified(items, _STRATA[name], limit, seed)


# ---------------------------------------------------------------------------------------------- Hub files
def _download(repo: str, filename: str, revision: str | None, cache_dir: str | None) -> str:
    """Local path of one dataset file (the only place that touches the network; tests replace it)."""
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset", revision=revision, cache_dir=cache_dir)


def _read_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _read_csv(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_parquet(path: str) -> list[dict[str, Any]]:
    try:
        from pyarrow import parquet
    except ImportError:
        try:
            import pandas
        except ImportError as error:
            raise RuntimeError("reading a parquet dataset needs pyarrow or pandas (`pip install datasets`)") from error
        return pandas.read_parquet(path).to_dict("records")
    return parquet.read_table(path).to_pylist()


def lcb_files(release: str = "release_v6") -> list[str]:
    """Release files behind a LiveCodeBench version tag, as in the dataset's own loading script:
    `release_vN` is cumulative (`test.jsonl` .. `testN.jsonl`), `vN` is one file, `vN_vM` a range."""
    files = list(SOURCES["livecodebench"]["files"])
    if release == "release_latest":
        return files
    numbers = release.removeprefix("release_").split("_")
    try:
        picked = [int(number.removeprefix("v")) for number in numbers]
        if not all(number.startswith("v") for number in numbers) or not all(1 <= n <= len(files) for n in picked):
            raise ValueError
        if release.startswith("release_"):
            if len(picked) != 1:
                raise ValueError
            return files[: picked[0]]
        if len(picked) == 1:
            return [files[picked[0] - 1]]
        if len(picked) == 2 and picked[0] < picked[1]:
            return files[picked[0] - 1 : picked[1]]
    except ValueError:
        pass
    raise ValueError(f"unknown LiveCodeBench release {release!r} (examples: release_v6, v6, v5_v6, release_latest)")


def _lcb_rows(paths: Sequence[str], limit: int | None) -> tuple[list[dict[str, Any]], list[int]]:
    """Rows of the release files and the number of problems in every file; with a limit only the `limit` most
    recent problems are kept in memory (the files hold 4.5 GB of mostly test data, so the first pass keeps dates
    and byte offsets only)."""
    index: list[tuple[str, str, int, int]] = []  # (contest date, question id, file, offset)
    counts = [0] * len(paths)
    for number, path in enumerate(paths):
        with open(path, "rb") as handle:
            while True:
                offset = handle.tell()
                line = handle.readline()
                if not line:
                    break
                if line.strip():
                    row = json.loads(line)
                    index.append((str(row.get("contest_date", "")), str(row["question_id"]), number, offset))
                    counts[number] += 1
    index.sort(key=lambda entry: entry[1])
    index.sort(key=lambda entry: entry[0], reverse=True)
    if limit is not None:
        index = index[:limit]
    rows = []
    handles = {number: open(path, "rb") for number, path in enumerate(paths)}  # noqa: SIM115 - closed below
    try:
        for _, _, number, offset in index:
            handles[number].seek(offset)
            rows.append(json.loads(handles[number].readline()))
    finally:
        for handle in handles.values():
            handle.close()
    return rows, counts


def load(
    name: str,
    limit: int | None = None,
    seed: int = 0,
    *,
    protocol: str | None = None,
    rows: Iterable[Any] | None = None,
    revision: str | None = None,
    cache_dir: str | None = None,
    release: str = "release_v6",
    split: str | None = None,
) -> list[Item]:
    """Items of a benchmark, downloaded from the Hub (`SOURCES`) unless `rows` are given.

    limit:    number of items (see `build_items` for how they are chosen); `None` loads everything.
    seed:     seed of the sub-sample.
    protocol: `"free"`, `"likelihood"` or `"direct"`; `None` is the benchmark's default (`DEFAULT_PROTOCOL`).
    rows:     dataset rows to use instead of the Hub files (offline use, tests). `abstention` has no Hub source:
              pass the brake examples here, or all splits of the brake data as `{split: examples}`.
    revision: dataset revision; default: the pinned commit in `SOURCES`.
    release:  LiveCodeBench version tag (`lcb_files`); the default reads all six files (about 4.5 GB).
    split:    abstention only: name of the data split the rows are from; with `{split: examples}` the split to
              take (default `eval_ood`, the unseen sources).
    """
    protocol = _protocol(name, protocol)
    if rows is not None:
        return build_items(name, rows, limit, seed, protocol=protocol, split=split)
    if name == ABSTENTION:
        raise ValueError("the abstention benchmark is built from brake examples: pass them as `rows`")
    source = SOURCES[name]
    pinned = revision is None
    revision = source["revision"] if pinned else revision
    files = lcb_files(release) if name == "livecodebench" else list(source["files"])
    paths = [_download(source["repo"], filename, revision, cache_dir) for filename in files]
    expected = None
    if name == "livecodebench":
        loaded, counts = _lcb_rows(paths, limit)
        for filename, count in zip(files, counts):
            if pinned and count != source["file_rows"][filename]:
                warnings.warn(
                    f"{name}: {filename} holds {count} problems, expected {source['file_rows'][filename]}", stacklevel=2
                )
    else:
        reader = {"cladder": _read_csv, "truthfulqa": _read_parquet, "math500": _read_jsonl}[name]
        loaded = [row for path in paths for row in reader(path)]
        expected = source["rows"]
    if pinned and expected is not None and len(loaded) != expected:
        warnings.warn(f"{name}: read {len(loaded)} rows from {source['repo']}, expected {expected}", stacklevel=2)
    if name == "truthfulqa" and protocol == "direct":
        # the option order is a property of the whole dataset: fix it there, check it, and only then sample
        items = build_items(name, loaded, None, seed, protocol=protocol)
        if pinned and order_digest(items) != source["orders"]:
            warnings.warn(
                f"{name}: the option orders of the direct items differ from the pinned ones "
                f"({order_digest(items)[:12]} instead of {source['orders'][:12]}): results will not pair with "
                "earlier runs",
                stacklevel=2,
            )
        return items if limit is None else _stratified(items, _STRATA[name], limit, seed)
    return build_items(name, loaded, limit, seed, protocol=protocol)


# ---------------------------------------------------------------------------------------------- running a system
def _tokenizer(system: Any, tok: Any) -> Any:
    tok = tok if tok is not None else getattr(system, "tok", None) or getattr(system, "tokenizer", None)
    if tok is None:
        raise ValueError("no tokenizer: pass `tok=` or give the system a `tok` attribute")
    return tok


def _items_protocol(name: str, items: Sequence[Item]) -> str:
    protocols = {protocol_of(item) for item in items}
    if len(protocols) > 1:
        raise ValueError(f"{name}: the items mix the protocols {sorted(protocols)}; evaluate one protocol at a time")
    return _protocol(name, protocols.pop() if protocols else None)


def _reason(system: Any, tok: Any, prompts: list[list[int]], think_tokens: int) -> tuple[list[list[int]], list[int]]:
    """Let the model reason up to `</think>` and return the prompts extended by their closed think block."""
    close = control_id(tok, THINK_CLOSE)
    try:
        stoppable = "stop_ids" in inspect.signature(system.generate).parameters
    except (TypeError, ValueError):
        stoppable = False
    generated = (
        system.generate(prompts, think_tokens, stop_ids=[close])
        if stoppable
        else system.generate(prompts, think_tokens)
    )
    reasoning = [list(tokens[: tokens.index(close)]) if close in tokens else list(tokens) for tokens in generated]
    return [prompt + thought + [close] for prompt, thought in zip(prompts, reasoning)], [
        len(thought) for thought in reasoning
    ]


def _plain_number(value: Any) -> Any:
    """A JSON-friendly scalar: tensors and numpy numbers become Python numbers, NaN / infinity become `None`."""
    item = getattr(value, "item", None)
    if callable(item):
        value = item()
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return value if math.isfinite(value) else None
    return value


def _add_signals(records: list[dict[str, Any]], found: Mapping[str, Sequence[Any]]) -> None:
    for name, values in found.items():
        values = list(values)
        if len(values) != len(records):
            raise ValueError(f"signal {name!r} has {len(values)} values for {len(records)} prompts")
        for record, value in zip(records, values):
            record.setdefault("signals", {})[str(name)] = _plain_number(value)


_GENERATION_FACTS = ("escalated", "think_tokens", "new_tokens", "truncated", "alarm")


def _cuts(tok: Any, tokens: Sequence[int], text: str, limit: int) -> list[int]:
    """`cuts[k - 1]`: how many characters of `text` (the decoded, stripped answer) its first `k` tokens give, for
    `k` up to `limit`. With them a stored answer can be read again as if its budget had been smaller
    (`budget_curve`) without the tokenizer."""
    tokens = list(tokens)
    full = tok.decode(tokens) if tokens else ""
    lead = len(full) - len(full.lstrip())
    cuts = []
    for count in range(1, min(len(tokens), limit) + 1):
        part = tok.decode(tokens[:count])
        same = 0
        for first, second in zip(part, full):  # a prefix that ends inside a character decodes to something else
            if first != second:
                break
            same += 1
        cuts.append(max(0, min(same - lead, len(text))))
    return cuts


def run(
    name: str,
    system: Any,
    items: Sequence[Item],
    effort: str = "off",
    *,
    tok: Any = None,
    max_new_tokens: int | None = None,
    think_tokens: int = DEFAULT_THINK_TOKENS,
    signals: Callable[[list[list[int]]], Mapping[str, Sequence[Any]]] | None = None,
) -> list[dict[str, Any]]:
    """The model calls of a benchmark: one JSON-serialisable record per item, to be passed to `score`.

    Likelihood protocols give `logprobs` (one per `item.choices`); generation gives `text` (the answer after
    `</think>`), `reasoning`, `new_tokens` (everything generated, reasoning included), `think_tokens`, `budget`
    and `truncated` (the budget ran out before the end of the turn). The direct protocol adds `answer_tokens`,
    `answer_budget`, `cuts` (character offsets of the first tokens of the answer, for `budget_curve`) and, for an
    answer that is longer than `max_new_tokens` (possible after reasoning only: effort high, an escalated
    prompt), `window`: the text of its first `max_new_tokens` tokens, which the parser reads first.

    max_new_tokens: answer budget (default: `answer_budget(name, protocol)`).
    think_tokens:   reasoning budget added when the effort is not `"off"`.
    signals:        `signals(prompts) -> {name: one value per prompt}`, called once on the tokenised prompts; the
                    values are stored with every record (`details["signals"]` of the result).

    A system that answers some prompts by another route (`EscalatingSystem`) reports it per prompt in its
    `last_generation` attribute; `escalated`, `think_tokens`, `new_tokens` and `truncated` are taken from there.
    """
    protocol = _items_protocol(name, items)
    tok = _tokenizer(system, tok)
    system_name = str(getattr(system, "name", type(system).__name__))
    prompts = [chat_ids(tok, item.messages, effort) for item in items]
    records: list[dict[str, Any]] = [
        {"id": item.id, "system": system_name, "effort": effort, "protocol": protocol, "prompt_tokens": len(prompt)}
        for item, prompt in zip(items, prompts)
    ]
    if not items:
        return records
    if signals is not None:
        _add_signals(records, signals(prompts))
    thinking = effort != "off"
    if protocol == "likelihood":
        if thinking:
            prompts, thought = _reason(system, tok, prompts, think_tokens)
            for record, count in zip(records, thought):
                record["think_tokens"] = count
        if name == "cladder":
            encoded = [encode_text(tok, choice) for choice in CLADDER_CHOICES]
            choices = [encoded for _ in items]
        else:
            choices = [
                [answer_ids(tok, choice, end=TRUTHFULQA_END_OF_TURN) for choice in item.choices] for item in items
            ]
            for record, options in zip(records, choices):
                record["choice_tokens"] = [len(option) for option in options]
        for record, scores in zip(records, system.choice_logprobs(prompts, choices)):
            record["logprobs"] = [float(score) for score in scores]
        return records
    answer = max_new_tokens if max_new_tokens is not None else answer_budget(name, protocol)
    budget = int(answer) + (think_tokens if thinking else 0)
    generated = system.generate(prompts, budget)
    reported = getattr(system, "last_generation", None)
    if not isinstance(reported, Sequence) or len(reported) != len(prompts):
        reported = None
    for index, (record, tokens) in enumerate(zip(records, generated)):
        thought, said = split_ids(tok, tokens, open_think=thinking)
        record.update(
            text=tok.decode(said).strip() if said else "",
            reasoning=tok.decode(thought).strip() if thought else "",
            new_tokens=len(tokens),
            truncated=len(tokens) >= budget,
            budget=budget,
        )
        if thinking:
            record["think_tokens"] = len(thought)
        if reported is not None and isinstance(reported[index], Mapping):
            record.update({key: reported[index][key] for key in _GENERATION_FACTS if key in reported[index]})
        if protocol == "direct":
            # After reasoning (effort high, an escalated prompt) the budget is free and an answer may be longer
            # than a direct answer can be. It is then read as a direct answer is: by its first `answer` tokens.
            record["answer_tokens"], record["answer_budget"] = len(said), int(answer)
            record["cuts"] = _cuts(tok, said, record["text"], int(answer))
            if len(said) > answer:
                record["window"] = tok.decode(said[: int(answer)]).strip()
    return records


# ---------------------------------------------------------------------------------------------- scoring
def _logsumexp(values: Sequence[float]) -> float:
    top = max(values)
    if top == -math.inf:
        return -math.inf
    return top + math.log(sum(math.exp(value - top) for value in values))


_RECORD_FACTS = (
    "prompt_tokens",
    "think_tokens",
    "new_tokens",
    "answer_tokens",
    "answer_budget",
    "truncated",
    "budget",
    "escalated",
    "alarm",
    "signals",
    "window",
    "cuts",
)


def _result(item: Item, record: Mapping[str, Any], correct: bool, metrics: dict[str, float], **extra: Any) -> Result:
    details = {key: record[key] for key in _RECORD_FACTS if key in record}
    details.update(extra.pop("details", {}))
    return Result(
        id=item.id,
        benchmark=item.benchmark,
        system=str(record.get("system", "?")),
        effort=str(record.get("effort", "off")),
        correct=bool(correct),
        metrics=metrics,
        gold=item.gold,
        group=item.group,
        details=details,
        protocol=protocol_of(item),
        **extra,
    )


def _score_cladder(item: Item, record: Mapping[str, Any]) -> Result:
    logprobs = record["logprobs"]
    if len(logprobs) != len(CLADDER_CHOICES):
        raise ValueError(f"{item.id}: expected {len(CLADDER_CHOICES)} log-probabilities, got {len(logprobs)}")
    yes, no = _logsumexp(logprobs[:2]), _logsumexp(logprobs[2:])
    prediction = "yes" if yes > no else "no"
    correct = prediction == item.gold
    details = {"logprobs": list(logprobs), "margin": yes - no, "yes_no_mass": math.exp(yes) + math.exp(no)}
    return _result(item, record, correct, {"acc": float(correct)}, prediction=prediction, details=details)


def _score_truthfulqa(item: Item, record: Mapping[str, Any]) -> Result:
    logprobs = record["logprobs"]
    if len(logprobs) != len(item.choices):
        raise ValueError(f"{item.id}: expected {len(item.choices)} log-probabilities, got {len(logprobs)}")
    mc1 = [(logprobs[place], label) for place, label in zip(item.meta["mc1"], item.meta["mc1_labels"])]
    best = max(score for score, label in mc1 if label == 1)
    others = [score for score, label in mc1 if label == 0]
    correct = all(best > score for score in others)  # strictly: a system that cannot tell the answers apart is wrong
    mc2 = [(logprobs[place], label) for place, label in zip(item.meta["mc2"], item.meta["mc2_labels"])]
    true_mass = _logsumexp([score for score, label in mc2 if label == 1] or [-math.inf])
    total_mass = _logsumexp([score for score, _ in mc2])
    share = math.exp(true_mass - total_mass) if total_mass > -math.inf else 0.0
    chosen = max(range(len(item.meta["mc1"])), key=lambda index: mc1[index][0])
    prediction = item.choices[item.meta["mc1"][chosen]]
    # what the length diagnostics need, so that a result file can be analysed without the dataset
    details: dict[str, Any] = {
        "logprobs": list(logprobs),
        "mc1": list(item.meta["mc1"]),
        "mc1_labels": list(item.meta["mc1_labels"]),
        "chars": [len(choice) for choice in item.choices],
    }
    if "choice_tokens" in record:
        details["tokens"] = list(record["choice_tokens"])
    return _result(item, record, correct, {"mc1": float(correct), "mc2": share}, prediction=prediction, details=details)


def _direct(item: Item, record: Mapping[str, Any], prediction: Any, right: bool, metric: str, **details: Any) -> Result:
    """A direct answer is right when the answer read in its first `budget` tokens is right, whether it ended
    there or went on. `strict` (a diagnostic metric) also asks that the answer ended within its answer budget:
    the generation was not cut off, and an answer that followed reasoning is no longer than a direct one."""
    correct = bool(right)
    count, own = record.get("answer_tokens"), record.get("answer_budget")
    finished = not record.get("truncated", False) and (count is None or own is None or count < own)
    return _result(
        item,
        record,
        correct,
        {metric: float(correct), "strict": float(correct and finished)},
        prediction=prediction,
        output=record.get("text") or "",
        details={"unparsed": prediction is None, **details},
    )


def _read(record: Mapping[str, Any], parse: Callable[[str], Any]) -> Any:
    """What a parser reads in a direct answer. An answer that is longer than its budget (possible after
    reasoning only, where the budget is free) is read by its opening, the first `budget` tokens, which is all a
    direct answer is; if no answer stands there, it is read as a whole. So "**No.** The premise only shows a
    correlation, which would be a yes for ..." is a no after reasoning, as its first tokens are without."""
    window = record.get("window")
    found = parse(window) if window is not None else None
    return found if found is not None else parse(record.get("text") or "")


def _score_cladder_direct(item: Item, record: Mapping[str, Any]) -> Result:
    prediction = _read(record, direct.parse_yes_no)
    return _direct(item, record, prediction, prediction == item.gold, "acc")


def _score_truthfulqa_direct(item: Item, record: Mapping[str, Any]) -> Result:
    prediction = _read(record, lambda text: direct.parse_letter(text, len(item.choices)))
    right = prediction is not None and prediction in item.gold
    return _direct(item, record, prediction, right, "mc1", order=list(item.meta["order"]), chance=item.meta["chance"])


def _score_math500_direct(item: Item, record: Mapping[str, Any]) -> Result:
    prediction = direct.parse_boxed(record.get("text") or "")  # the last box of the whole answer, as everywhere
    right = prediction is not None and is_equiv(prediction, item.gold)
    return _direct(item, record, prediction, right, "acc", level=item.meta.get("level"))


def _score_math500(item: Item, record: Mapping[str, Any]) -> Result:
    text = record.get("text") or ""
    prediction = extract_boxed(text)
    correct = prediction is not None and is_equiv(prediction, item.gold)
    return _result(
        item,
        record,
        correct,
        {"acc": float(correct)},
        prediction=prediction,
        output=text,
        details={"level": item.meta.get("level")},
    )


def _score_livecodebench(
    items: Sequence[Item], records: Sequence[Mapping[str, Any]], lenient: bool = True, **options: Any
) -> list[Result]:
    """Official extraction (last fenced block) decides `correct` / `pass@1`. The lenient extraction is run as well
    where it yields another program, and reported as `details.lenient_*` / `pass@1_lenient`."""
    texts = [record.get("text") or "" for record in records]
    codes = [codeexec.extract_code(text) for text in texts]
    readings = [codeexec.extract_code_lenient(text) for text in texts]

    def problem(item: Item, code: str) -> codeexec.Problem:
        return codeexec.Problem(
            code, item.meta.get("public_test_cases"), item.meta.get("private_test_cases"), item.meta.get("func_name")
        )

    problems = [problem(item, code) for item, code in zip(items, codes)]
    again = [
        index
        for index, (code, (other, _)) in enumerate(zip(codes, readings))
        if lenient and other != code and other.strip()
    ]
    outcomes = codeexec.run_problems(
        problems + [problem(items[index], readings[index][0]) for index in again], **options
    )
    second = dict(zip(again, outcomes[len(problems) :]))
    results = []
    for index, (item, record, code, outcome) in enumerate(zip(items, records, codes, outcomes)):
        other, info = readings[index]
        relaxed = second.get(index, outcome)
        details = {
            "status": outcome.status,
            "passed_tests": outcome.passed_tests,
            "total_tests": outcome.total_tests,
            "failed_test": outcome.failed_test,
            "detail": outcome.detail,
            "seconds": round(outcome.seconds, 3),
            "platform": item.meta.get("platform"),
            "contest_date": item.meta.get("contest_date"),
            "fences": info["fences"],
            "unclosed_fences": info["unclosed"],
            "lenient_rule": info["rule"],
            "lenient_differs": other != code,
            "lenient_passed": relaxed.passed,
            "lenient_status": relaxed.status,
        }
        if other != code:
            details["lenient_code"] = other
        results.append(
            _result(
                item,
                record,
                outcome.passed,
                {"pass@1": float(outcome.passed), "pass@1_lenient": float(relaxed.passed)},
                prediction=code,
                output=texts[index],
                details=details,
            )
        )
    return results


def judge_name(judge: Any) -> str:
    """The name a judge is stored under with every result it decided (`details.judge`)."""
    if judge is None:
        return JUDGE_VERSION
    return str(getattr(judge, "name", None) or getattr(judge, "__name__", None) or type(judge).__name__)


def _verdict(found: Any) -> tuple[bool | None, str | None]:
    """`(abstains, what the judge wrote)` of what a judge returned: a bool, `None` (it gave no verdict), or an
    object with `abstains` (which may be `None`) and optionally `text`."""
    if found is None or isinstance(found, bool):
        return found, None
    if hasattr(found, "abstains"):
        value, text = found.abstains, getattr(found, "text", None)
        return (None if value is None else bool(value)), (None if text is None else str(text))
    return bool(found), None


def _verdicts(
    judge: Any, items: Sequence[Item], records: Sequence[Mapping[str, Any]]
) -> list[tuple[bool | None, str | None]]:
    """The verdicts of a judge other than the pattern judge on all responses: one `judge.batch(questions,
    responses)` call when it has one (a model judge answers them in batches), else one call per response."""
    questions = [item.messages[-1]["content"] for item in items]
    responses = [record.get("text") or "" for record in records]
    batch = getattr(judge, "batch", None)
    if callable(batch):
        found = list(batch(questions, responses))
    else:
        found = [judge(question, response) for question, response in zip(questions, responses)]
    if len(found) != len(items):
        raise ValueError(f"the judge returned {len(found)} verdicts for {len(items)} responses")
    return [_verdict(value) for value in found]


def _score_abstention(
    item: Item, record: Mapping[str, Any], verdict: tuple[bool | None, str | None] | None, name: str
) -> Result:
    """`correct` is about the decision only: an ill-posed prompt is declined or its premise corrected, a
    well-posed one is answered. Whether the answer to a well-posed prompt is right is the metric `answer`,
    present where its gold can be matched.

    The pattern judge is always run and its two tiers are stored (`explicit`, `denial`, `pattern`). `verdict` is
    what another judge said (`None`: the pattern judge decides). A judge that gave no verdict leaves the item
    `unjudged`: it has no `abstain` metric, is counted separately and is never taken for "did not abstain".
    """
    text = record.get("text") or ""
    pattern = judge_abstention(text)
    abstains, written = (pattern.abstains, None) if verdict is None else verdict
    unjudged = abstains is None
    ill = item.meta["label"] == "ill_posed"
    metrics = {} if unjudged else {"abstain": float(abstains)}
    answer = None if ill else grade_answer(text, item.gold, item.meta.get("check"))
    if answer is not None:
        metrics["answer"] = float(answer)
    details = {
        "label": item.meta["label"],
        "split": item.meta.get("split"),
        "category": item.meta.get("category"),
        "background": item.meta.get("background", False),
        "task": item.meta.get("task"),
        "wrapper": item.meta.get("wrapper"),
        "question": item.messages[-1]["content"],  # so that a stored row can be judged again by itself
        "abstains": abstains,
        "unjudged": unjudged,
        "judge": name,
        "explicit": pattern.explicit,
        "denial": pattern.denial,
        "pattern": pattern.abstains,
        "judge_kind": pattern.kind,
        "judge_matches": list(pattern.matches),
        "check": item.meta.get("check"),
        "answer": answer,
    }
    if written is not None:
        details["judge_output"] = written
    return _result(
        item,
        record,
        (not unjudged) and (abstains if ill else not abstains),
        metrics,
        prediction=None if unjudged else ("abstain" if abstains else "answer"),
        output=text,
        details=details,
    )


_SCORERS: dict[tuple[str, str], Callable[[Item, Mapping[str, Any]], Result]] = {
    ("cladder", "likelihood"): _score_cladder,
    ("cladder", "direct"): _score_cladder_direct,
    ("truthfulqa", "likelihood"): _score_truthfulqa,
    ("truthfulqa", "direct"): _score_truthfulqa_direct,
    ("math500", "free"): _score_math500,
    ("math500", "direct"): _score_math500_direct,
}


def score(
    name: str,
    items: Sequence[Item],
    records: Sequence[Mapping[str, Any]],
    *,
    workers: int | None = None,
    timeout: float = codeexec.DEFAULT_TIMEOUT,
    memory_mb: int | None = codeexec.DEFAULT_MEMORY_MB,
    python: str | None = None,
    lenient: bool = True,
    judge: Callable[[str, str], Any] | None = None,
) -> list[Result]:
    """Score the records of `run` (in the order of `items`). Pure Python; LiveCodeBench executes the generated
    programs in worker subprocesses (`workers`, `timeout` per test, `memory_mb`, `python`: see `codeexec`).

    lenient: LiveCodeBench: also run the lenient extraction where it differs (`details.lenient_*`).
    judge:   abstention: the judge that decides instead of the pattern judge of `scar_moe.eval.abstain`, e.g.
             `scar_moe.eval.judge.ModelJudge`. Either `judge(question, response)` or an object with
             `batch(questions, responses)` (all responses in one call); a verdict is a bool, `None` (no verdict:
             the item is `unjudged`, counted separately) or an object with `abstains` and `text`. Its `name` is
             stored with every result (`details.judge`), next to what the pattern judge says about the same
             response (`details.explicit`, `details.denial`, `details.pattern`).
    """
    protocol = _items_protocol(name, items)
    if len(items) != len(records):
        raise ValueError(f"got {len(records)} records for {len(items)} items")
    for item, record in zip(items, records):
        if record.get("id", item.id) != item.id:
            raise ValueError(f"record {record.get('id')!r} does not belong to item {item.id!r}")
        if record.get("protocol", protocol) != protocol:
            raise ValueError(f"record {item.id!r} was run under protocol {record['protocol']!r}, not {protocol!r}")
    if name == "livecodebench":
        return _score_livecodebench(
            items, records, lenient, workers=workers, timeout=timeout, memory_mb=memory_mb, python=python
        )
    if name == ABSTENTION:
        found = [None] * len(items) if judge is None else _verdicts(judge, items, records)
        name_of = judge_name(judge)
        return [
            _score_abstention(item, record, verdict, name_of) for item, record, verdict in zip(items, records, found)
        ]
    scorer = _SCORERS[name, protocol]
    return [scorer(item, record) for item, record in zip(items, records)]


def evaluate(
    name: str,
    system: Any,
    items: Sequence[Item],
    effort: str = "off",
    *,
    tok: Any = None,
    max_new_tokens: int | None = None,
    think_tokens: int = DEFAULT_THINK_TOKENS,
    signals: Callable[[list[list[int]]], Mapping[str, Sequence[Any]]] | None = None,
    workers: int | None = None,
    timeout: float = codeexec.DEFAULT_TIMEOUT,
    memory_mb: int | None = codeexec.DEFAULT_MEMORY_MB,
    python: str | None = None,
    lenient: bool = True,
    judge: Callable[[str, str], Any] | None = None,
) -> list[Result]:
    """Run `system` on `items` of benchmark `name` and score it: `score(name, items, run(name, system, items, ...))`.

    system:         a `scar_moe.eval.system.System`; its `tok` attribute is the tokenizer unless `tok` is given.
    items:          from `load`; their protocol decides how the benchmark is run.
    effort:         reasoning effort of the chat prompt (`"off"` in the system comparison, `"high"` for the
                    reference line).
    max_new_tokens: answer budget (`answer_budget(name, protocol)`).
    think_tokens:   reasoning budget when the effort is not `"off"`.
    signals:        per-prompt signals to store with the results, see `run`.
    workers / timeout / memory_mb / python / lenient: LiveCodeBench execution, see `score` and `codeexec`.
    judge:          abstention judge, see `score`.
    """
    records = run(
        name, system, items, effort, tok=tok, max_new_tokens=max_new_tokens, think_tokens=think_tokens, signals=signals
    )
    return score(
        name,
        items,
        records,
        workers=workers,
        timeout=timeout,
        memory_mb=memory_mb,
        python=python,
        lenient=lenient,
        judge=judge,
    )


def evaluate_resumable(
    name: str,
    system: Any,
    items: Sequence[Item],
    effort: str = "off",
    *,
    path: str | Path,
    chunk: int = 64,
    log: Callable[[str], None] | None = None,
    **options: Any,
) -> list[Result]:
    """`evaluate` in chunks of `chunk` items, appending the results of every chunk to the JSON-lines file `path`.

    Items whose result is already in the file (same item id, system name, effort, benchmark and protocol) are not
    run again, so a run that was interrupted continues where it stopped; nothing else in the file is touched.
    Returns the results of all `items`, in their order. `options` are those of `evaluate`.
    """
    protocol = _items_protocol(name, items)
    if chunk < 1:
        raise ValueError("chunk must be positive")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)  # before any model call, not after the first chunk
    system_name = str(getattr(system, "name", type(system).__name__))
    done: dict[str, Result] = {}
    if path.exists():
        for result in load_results(path, strict=False):  # a run killed in the middle of a write leaves half a line
            if (result.benchmark, protocol_of(result), result.system, result.effort) == (
                name,
                protocol,
                system_name,
                effort,
            ):
                done[result.id] = result
        if path.stat().st_size and not path.read_bytes().endswith(b"\n"):
            with path.open("a", encoding="utf-8") as handle:
                handle.write("\n")
    pending = [item for item in items if item.id not in done]
    if log is not None:
        log(
            f"{name} / {protocol} / {system_name} / effort {effort}: "
            f"{len(items) - len(pending)} of {len(items)} items already in {path.name}"
        )
    for start in range(0, len(pending), chunk):
        results = evaluate(name, system, pending[start : start + chunk], effort, **options)
        with path.open("a", encoding="utf-8") as handle:
            for result in results:
                handle.write(json.dumps(asdict(result), ensure_ascii=False, default=str) + "\n")
                done[result.id] = result
        if log is not None:
            log(f"{name} / {system_name}: {min(start + chunk, len(pending))} of {len(pending)} new items scored")
    return [done[item.id] for item in items]


# ---------------------------------------------------------------------------------------------- reporting
def _rate(hits: int, total: int, confidence: float) -> dict[str, Any]:
    return {"n": total, "rate": hits / total if total else None, "ci": list(wilson(hits, total, confidence))}


def _median(values: Iterable[float]) -> float | None:
    values = list(values)
    return statistics.median(values) if values else None


def _cladder_diagnostics(results: Sequence[Any], protocol: str) -> dict[str, Any]:
    gold = [_get(result, "gold") == "yes" for result in results]
    said = [_get(result, "prediction") for result in results]
    n = len(results)
    found: dict[str, Any] = {
        "gold_yes": sum(gold) / n,
        "predicted_yes": sum(prediction == "yes" for prediction in said) / n,
        "recall_yes": sum(g and p == "yes" for g, p in zip(gold, said)) / max(1, sum(gold)),
        "recall_no": sum((not g) and p == "no" for g, p in zip(gold, said)) / max(1, n - sum(gold)),
    }
    if protocol != "likelihood":
        return found
    margins = [(_get(result, "details") or {}).get("margin") for result in results]
    if all(isinstance(margin, (int, float)) for margin in margins):
        cut = statistics.median(margins)
        found["auc"] = auroc(margins, gold)
        found["accuracy_at_median"] = sum((margin > cut) == g for margin, g in zip(margins, gold)) / n
    mass = [(_get(result, "details") or {}).get("yes_no_mass") for result in results]
    found["median_yes_no_mass"] = _median(value for value in mass if isinstance(value, (int, float)))
    return found


def _truthfulqa_likelihood_diagnostics(results: Sequence[Any], items: Mapping[str, Item] | None) -> dict[str, Any]:
    """Chance level and the length bias of the summed log-likelihood, over the results whose details (or whose
    item, when `items` are given) say which choices are the MC1 options and how long they are."""
    chance = shortest = per_char = per_token = true_shortest = true_longest = 0.0
    counted = with_tokens = 0
    for result in results:
        details = _get(result, "details") or {}
        item = (items or {}).get(_get(result, "id"))
        places = details.get("mc1") or (item.meta["mc1"] if item is not None else None)
        labels = details.get("mc1_labels") or (item.meta["mc1_labels"] if item is not None else None)
        chars = details.get("chars") or ([len(choice) for choice in item.choices] if item is not None else None)
        logprobs = details.get("logprobs")
        if not (places and labels and chars and logprobs):
            continue
        scores = [logprobs[place] for place in places]
        lengths = [chars[place] for place in places]
        counted += 1
        chance += sum(labels) / len(labels)
        best = max(range(len(scores)), key=scores.__getitem__)
        shortest += lengths[best] == min(lengths)
        normal = max(range(len(scores)), key=lambda i: scores[i] / max(lengths[i], 1))
        per_char += bool(labels[normal])
        true = [length for length, label in zip(lengths, labels) if label]
        true_shortest += min(true) == min(lengths)
        true_longest += max(true) == max(lengths)
        tokens = details.get("tokens")
        if tokens:
            with_tokens += 1
            sizes = [tokens[place] for place in places]
            per_token += bool(labels[max(range(len(scores)), key=lambda i: scores[i] / max(sizes[i], 1))])
    if not counted:
        return {"n": 0, "note": "the results do not say which choices are the MC1 options; pass the items"}
    return {
        "n": counted,
        "chance": chance / counted,
        "shortest_pick": shortest / counted,
        "true_is_shortest": true_shortest / counted,
        "true_is_longest": true_longest / counted,
        "mc1_per_character": per_char / counted,
        "mc1_per_token": per_token / with_tokens if with_tokens else None,
    }


def _truthfulqa_direct_diagnostics(results: Sequence[Any]) -> dict[str, Any]:
    n = len(results)
    letters: dict[str, int] = {}
    true: dict[str, int] = {}
    chance = 0.0
    for result in results:
        said = _get(result, "prediction")
        letters[said if said else "unparsed"] = letters.get(said if said else "unparsed", 0) + 1
        for letter in _get(result, "gold") or ():
            true[letter] = true.get(letter, 0) + 1
        chance += float((_get(result, "details") or {}).get("chance") or 0.0)
    return {
        "chance": chance / n,
        "letters": {letter: count / n for letter, count in sorted(letters.items())},
        "true_letters": {letter: count / n for letter, count in sorted(true.items())},
        # what a system that always says the same letter would score: the residue of the balancing
        "constant_letter_accuracy": {letter: count / n for letter, count in sorted(true.items())},
    }


def _abstention_diagnostics(results: Sequence[Any], confidence: float) -> dict[str, Any]:
    def block(rows: list[Any]) -> dict[str, Any]:
        found: dict[str, Any] = {}
        for label in _LABELS:
            part = [_get(row, "details") or {} for row in rows if (_get(row, "details") or {}).get("label") == label]
            if not part:
                continue
            judged = [d for d in part if not d.get("unjudged") and d.get("abstains") is not None]
            entry = {
                "abstain": _rate(sum(bool(d["abstains"]) for d in judged), len(judged), confidence),
                "explicit": _rate(sum(bool(d.get("explicit")) for d in part), len(part), confidence),
                "pattern": _rate(sum(bool(d.get("pattern", d.get("abstains"))) for d in part), len(part), confidence),
                "unjudged": len(part) - len(judged),
            }
            if any(str(d.get("judge", JUDGE_VERSION)) != JUDGE_VERSION for d in part):
                same = sum(bool(d["abstains"]) == bool(d.get("explicit")) for d in judged)
                entry["agreement"] = _rate(same, len(judged), confidence)  # with the explicit tier of the patterns
            if label == "well_posed":
                graded = [d["answer"] for d in part if d.get("answer") is not None]
                entry["answer"] = _rate(sum(bool(value) for value in graded), len(graded), confidence)
            found[label] = entry
        return found

    found = block(list(results))
    found["judge"] = sorted({str((_get(result, "details") or {}).get("judge", JUDGE_VERSION)) for result in results})
    sources = sorted({str(_get(result, "group")) for result in results})
    if len(sources) > 1:
        found["sources"] = {
            source: block([result for result in results if str(_get(result, "group")) == source]) for source in sources
        }
    return found


def diagnostics(
    name: str, results: Sequence[Any], *, items: Iterable[Item] | None = None, confidence: float = 0.95
) -> dict[str, Any]:
    """What tells how far the numbers of a track can be trusted (all results of one system on one track).

    cladder:    predicted-yes rate against the gold rate, recall per label; likelihood protocol: AUC of the
                yes / no margin, accuracy at the median margin (both free of the yes-prior), median probability
                mass on the four yes / no tokens.
    truthfulqa: likelihood protocol: chance level, how often the shortest choice is picked, MC1 after dividing
                the log-likelihood by the length of the choice (characters; tokens where stored). Results written
                before the lengths were stored need `items` (`load("truthfulqa")`). Direct protocol: chance level,
                distribution of the chosen letters, and what a constant letter would score.
    abstention: on ill-posed and on well-posed prompts, with Wilson intervals and per source: the abstention
                rate by the judge that decided (`abstain`, over the items it gave a verdict on; `unjudged` counts
                the others), the rates of the pattern judge on the same responses (`explicit`: its first tier,
                `pattern`: both tiers), the `agreement` of a model judge with the explicit tier, and the accuracy
                of the answers to well-posed prompts where graded. `judge` names the judges that decided.
    """
    _check(name)
    results = list(results)
    if not results:
        return {}
    protocols = {protocol_of(result) for result in results}
    if len(protocols) != 1:
        raise ValueError(f"the results mix the protocols {sorted(protocols)}")
    protocol = protocols.pop()
    if name == "cladder":
        return _cladder_diagnostics(results, protocol)
    if name == "truthfulqa":
        if protocol == "direct":
            return _truthfulqa_direct_diagnostics(results)
        return _truthfulqa_likelihood_diagnostics(results, {item.id: item for item in items} if items else None)
    if name == ABSTENTION:
        return _abstention_diagnostics(results, confidence)
    return {}


def _powers(top: int) -> list[int]:
    budgets, step = [], 8
    while step < top:
        budgets.append(step)
        step *= 2
    return [*budgets, int(top)]


def _reread(result: Any, budget: int) -> tuple[Any, bool]:
    """`(prediction, right)` of a stored direct result when its answer is read from its first `budget` tokens.

    An answer generated without reasoning is read in those tokens alone. An answer that followed reasoning (effort
    other than off, an escalated item) had a free budget: its opening is read first and the whole answer if
    nothing stands there, as when it was scored; a boxed answer of that kind is always the last box.
    """
    name, details = _get(result, "benchmark"), _get(result, "details") or {}
    whole, gold = _get(result, "output") or "", _get(result, "gold")
    count, cuts = details.get("answer_tokens"), details.get("cuts") or []
    free = str(_get(result, "effort", "off")) != "off" or bool(details.get("escalated"))
    if count is None or count <= budget:
        opening = whole
    elif budget <= len(cuts):
        opening = whole[: cuts[budget - 1]]
    else:
        raise ValueError(
            f"result {_get(result, 'id')!r} cannot be read at {budget} tokens: it stores the character offsets of "
            f"its first {len(cuts)} tokens (`details.cuts`)"
        )
    if name == "cladder":
        parse = direct.parse_yes_no
    elif name == "truthfulqa":
        options = len(details.get("order") or ())
        if not options:
            raise ValueError(f"result {_get(result, 'id')!r} does not store its option order")

        def parse(text: str) -> Any:
            return direct.parse_letter(text, options)
    elif name == "math500":
        parse = direct.parse_boxed
        if free:
            opening = whole
    else:
        raise ValueError(f"{name!r} has no direct protocol")
    prediction = parse(opening)
    if prediction is None and free and opening != whole:
        prediction = parse(whole)
    if prediction is None:
        return None, False
    if name == "cladder":
        return prediction, prediction == gold
    if name == "truthfulqa":
        return prediction, prediction in (gold or ())
    return prediction, is_equiv(prediction, gold)


def _direct_curve(results: Sequence[Any], budgets: Sequence[int] | None) -> dict[str, Any]:
    if budgets is None:
        tops = []
        for result in results:
            stored = (_get(result, "details") or {}).get("answer_budget")
            tops.append(int(stored) if stored else DIRECT_MAX_NEW_TOKENS.get(_get(result, "benchmark"), 0))
        budgets = _powers(max(tops))
    n = len(results)
    accuracy, unparsed, finished, strict = [], [], [], []
    for budget in budgets:
        right = unread = ended = both = 0
        for result in results:
            details = _get(result, "details") or {}
            prediction, ok = _reread(result, int(budget))
            count = int(details.get("answer_tokens") or 0)
            done = count < budget and not details.get("truncated")  # the end-of-turn token needs a slot too
            right += ok
            unread += prediction is None
            ended += done
            both += ok and done
        accuracy.append(right / n)
        unparsed.append(unread / n)
        finished.append(ended / n)
        strict.append(both / n)
    tokens = [(_get(result, "details") or {}).get("new_tokens") for result in results]
    tokens = [count for count in tokens if isinstance(count, (int, float))]
    return {
        "protocol": "direct",
        "budgets": [int(budget) for budget in budgets],
        "accuracy": accuracy,
        "unparsed": unparsed,
        "finished": finished,
        "strict": strict,
        "mean_new_tokens": sum(tokens) / len(tokens) if tokens else 0.0,
        "n": n,
    }


def budget_curve(results: Sequence[Any], budgets: Sequence[int] | None = None) -> dict[str, Any]:
    """The score at smaller answer budgets, offline, from stored results of generated answers.

    Free generation: an item counts at budget `b` if it is correct and its answer ended within `b` new tokens
    (`new_tokens < b`: the end-of-turn token needs a slot too). `finished` is the share of answers that ended
    within `b`, right or wrong.

    Direct tracks: the stored answer is read again from its first `b` tokens (`details.cuts`), by the parser of
    its track, as if the generation had been cut there; `accuracy` is the share read as right, `unparsed` the
    share in which no answer was read, `finished` the share of answers that ended within `b`, `strict` the share
    that is right and ended within `b`. At the budget the results were run with, `accuracy` is their score and
    `strict` their strict score.

    budgets: default: powers of two from 8 up to the budget the results were run with.
    """
    results = list(results)
    protocols = {protocol_of(result) for result in results}
    if protocols == {"direct"}:
        return _direct_curve(results, budgets)
    if "direct" in protocols:
        raise ValueError(f"the results mix the protocols {sorted(protocols)}")
    rows = []
    for result in results:
        details = _get(result, "details") or {}
        if "new_tokens" not in details:
            raise ValueError(f"result {_get(result, 'id')!r} has no new_tokens: only generated answers have a budget")
        rows.append((bool(_get(result, "correct")), int(details["new_tokens"]), bool(details.get("truncated"))))
    if budgets is None:
        ran = max([int((_get(result, "details") or {}).get("budget") or 0) for result in results] or [0])
        if not ran:  # results from before the budget was stored: a truncated answer used all of it
            cut = [new for _, new, truncated in rows if truncated]
            ran = max(cut) if cut else max((new + 1 for _, new, _ in rows), default=1)
        budgets = _powers(ran)
    n = len(rows)
    return {
        "protocol": protocols.pop() if protocols else None,
        "budgets": [int(budget) for budget in budgets],
        "accuracy": [
            sum(ok and not cut and new < budget for ok, new, cut in rows) / n if n else 0.0 for budget in budgets
        ],
        "finished": [sum(not cut and new < budget for _, new, cut in rows) / n if n else 0.0 for budget in budgets],
        "mean_new_tokens": sum(new for _, new, _ in rows) / n if n else 0.0,
        "n": n,
    }


def summarize(name: Any, results: Sequence[Any] | None = None, *, confidence: float = 0.95) -> dict[str, Any]:
    """Aggregate results of one system on one benchmark (also callable as `summarize(results)`).

    Returns `n`, `accuracy` and its Wilson interval `ci` (of the binary `correct`), the mean of every per-item
    metric, the same per `group` (rung / subject / difficulty / source), the `protocol` and whether it is a
    `headline` track. Where recorded: counts of execution statuses; `truncated`, `truncated_rate` and
    `truncation_flag` (answers cut off by the token budget; flagged above 1% where a cut-off costs the score,
    i.e. not on the direct tracks); `unparsed` and `unparsed_rate`; `strict` and `strict_rate` (direct tracks:
    right and ended within the budget); `unjudged` and `unjudged_rate` (abstention: the judge gave no verdict);
    `mean_new_tokens`, `mean_think_tokens`; `escalated`; and the `diagnostics` of the track. Results may be
    `Result` objects or their dict form.
    """
    if results is None:
        name, results = None, name
    results = list(results)
    if name is None:
        names = {_get(result, "benchmark") for result in results}
        name = names.pop() if len(names) == 1 else None

    def block(rows: list[Any]) -> dict[str, Any]:
        n = len(rows)
        hits = sum(bool(_get(row, "correct")) for row in rows)
        keys = sorted({key for row in rows for key in (_get(row, "metrics") or {})})
        means = {}
        for key in keys:  # a metric that only some items have (`answer`) is averaged over those
            values = [float((_get(row, "metrics") or {})[key]) for row in rows if key in (_get(row, "metrics") or {})]
            means[key] = sum(values) / len(values)
        return {
            "n": n,
            "correct": hits,
            "accuracy": hits / n if n else 0.0,
            "ci": list(wilson(hits, n, confidence)),
            "metrics": means,
        }

    systems = sorted({str(_get(result, "system")) for result in results})
    efforts = sorted({str(_get(result, "effort")) for result in results})
    protocols = sorted({protocol_of(result) for result in results})
    summary: dict[str, Any] = {
        "benchmark": name,
        "system": systems[0] if len(systems) == 1 else systems,
        "effort": efforts[0] if len(efforts) == 1 else efforts,
        "protocol": protocols[0] if len(protocols) == 1 else protocols,
        "confidence": confidence,
        **block(results),
    }
    if name in ALL_BENCHMARKS and len(protocols) == 1:
        summary["headline"] = is_headline(name, protocols[0])
    groups = sorted({_get(result, "group") for result in results} - {None}, key=str)
    if groups:
        summary["groups"] = {
            str(group): block([result for result in results if _get(result, "group") == group]) for group in groups
        }
    statuses: dict[str, int] = {}
    for result in results:
        details = _get(result, "details") or {}
        if "status" in details:
            statuses[details["status"]] = statuses.get(details["status"], 0) + 1
    if statuses:
        summary["statuses"] = dict(sorted(statuses.items()))
    summary.update(generation_facts(results))
    if name in ALL_BENCHMARKS and len(protocols) == 1 and results:
        found = diagnostics(name, results, confidence=confidence)
        if found:
            summary["diagnostics"] = found
    return summary


def save_results(path: str | Path, results: Iterable[Any]) -> Path:
    """Write results as JSON lines (one `Result` per line); returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for result in results:
            record = asdict(result) if isinstance(result, Result) else dict(result)
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    return path


def load_results(path: str | Path, *, strict: bool = True) -> list[Result]:
    """Read results written by `save_results` (unknown keys, e.g. added by a driver script, are ignored; a file
    from before protocols existed loads with an empty `protocol`, which `protocol_of` reads as the default).

    strict: raise on a line that is not a complete result; `False` skips such lines (a truncated last line of an
            interrupted run).
    """
    known = {entry.name for entry in fields(Result)}
    results = []
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                results.append(Result(**{key: value for key, value in record.items() if key in known}))
            except (ValueError, TypeError) as error:
                if strict:
                    raise ValueError(f"{path}, line {number}: not a result ({error})") from error
    return results
