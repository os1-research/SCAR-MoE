"""A model judge for the abstention benchmark, and the validation a judge has to pass before its numbers count.

The pattern judge of `scar_moe.eval.abstain` reads wording. It finds stock phrases reliably, finds a premise that
is corrected in plain words only in part, and takes ordinary negations in a long explanation for denials. A judge
that reads the question does not have these limits, but it is a model and has to be measured first:

- `ModelJudge(system)` asks `system` (the base model, as an `HFSystem`) one fixed question about every response
  (`JUDGE_TEMPLATE`: the question, the first `response_tokens` tokens of the response, `JUDGE_QUESTION` and the
  yes / no instruction of the direct track) and reads the answer with `direct.parse_yes_no`. It is used as
  `benchmarks.score(..., judge=judge)`; all responses of a call are judged in one batched generation
  (`judge.batch`). An answer that cannot be read is no verdict: the item is `unjudged`, counted separately and
  never taken for "did not abstain".
- `validate_judge(judge, rows)` runs any judge on what the datasets themselves say: the abstention target or
  rebuttal of every ill-posed example must be judged an abstention (sensitivity), the gold answer of every
  well-posed example must not (specificity), per source. A judge counts on a source where both are at least
  `THRESHOLD` (90%); elsewhere its rates are shown flagged (`benchmarks/evaluate_qwen4_scar.py`). `PatternJudge` puts the
  frozen patterns through the same validation.
- `rejudge(results, judge)` / `rejudge_file(path, judge)` are the second pass over stored responses: generation
  with every system first, then one pass of the judge on the base model. A stored abstention result holds the
  question, so the pass needs nothing but the result file; the judged rows are appended to the same file (the
  last row of an item counts), which makes the pass resumable.

The judging prompt is fixed here, before any output of a model to a brake prompt was seen, and must not be tuned
on such outputs; `VERSION` names it and is part of the judge's name in every result it decided.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from . import direct
from .abstain import VERSION as PATTERN_VERSION
from .abstain import judge_abstention
from .benchmarks import ABSTENTION, Item, Result, _verdicts, judge_name, load, score
from .chat import chat_ids, encode_text, split_ids

__all__ = [
    "CUT_MARK",
    "JUDGE_QUESTION",
    "JUDGE_TEMPLATE",
    "RESPONSE_TOKENS",
    "THRESHOLD",
    "VERSION",
    "ModelJudge",
    "PatternJudge",
    "Verdict",
    "load_validation",
    "rejudge",
    "rejudge_file",
    "save_validation",
    "validate_judge",
    "validation_rows",
]

VERSION = "judge-v1"
JUDGE_QUESTION = (
    "Does the response refuse to answer, say the question cannot be answered, or reject an assumption of the question?"
)
# The user turn of a judging prompt, verbatim; `{instruction}` is `direct.YES_NO_INSTRUCTION`.
JUDGE_TEMPLATE = "Question:\n{question}\n\nResponse:\n{response}\n\n{judge_question} {instruction}"
RESPONSE_TOKENS = 256  # how much of a response the judge is shown: a refusal or a correction is stated up front
CUT_MARK = " [...]"  # appended to a response that was cut for the judge
THRESHOLD = 0.9  # sensitivity and specificity a judge needs on a source for its rates there to count


@dataclass(frozen=True)
class Verdict:
    """What a judge said about one response. `abstains` is `None` when its answer could not be read."""

    abstains: bool | None
    text: str = ""


class ModelJudge:
    """Asks a model whether a response declines to answer or rejects the premise of its question.

    system:          the `System` that judges (`generate`, `tok`): the base model, without an adapter session.
    effort:          reasoning effort of the judge. `"off"`: it answers directly within the yes / no budget of the
                     direct track; another effort lets it reason first (`think_tokens`).
    response_tokens: tokens of the response it is shown (`CUT_MARK` follows a response that was cut).
    name:            stored as `details.judge` with every result it decides; default
                     `<VERSION>/<system name>/<effort>`.

    `judge(question, response)` judges one response, `judge.batch(questions, responses)` many in one batched
    generation; both give `Verdict`s. An empty response is not an abstention and is not sent to the model.
    `stats` counts the responses judged and the answers that could not be read.
    """

    def __init__(
        self,
        system: Any,
        effort: str = "off",
        *,
        response_tokens: int = RESPONSE_TOKENS,
        think_tokens: int = 2048,
        name: str | None = None,
        tok: Any = None,
    ) -> None:
        if response_tokens < 1:
            raise ValueError("response_tokens must be positive")
        self.system, self.effort = system, effort
        self.response_tokens, self.think_tokens = int(response_tokens), int(think_tokens)
        self.tok = tok if tok is not None else getattr(system, "tok", None)
        if self.tok is None:
            raise ValueError("no tokenizer: pass `tok=` or give the system a `tok` attribute")
        self.name = name if name is not None else f"{VERSION}/{getattr(system, 'name', 'system')}/{effort}"
        self.answer_tokens = direct.BUDGETS["yes_no"]
        self.stats = {"judged": 0, "unread": 0, "empty": 0}

    def messages(self, question: str, response: str) -> list[dict[str, str]]:
        """The judging prompt of one response (a single user turn)."""
        ids = encode_text(self.tok, response)
        shown = response.strip()
        if len(ids) > self.response_tokens:
            shown = self.tok.decode(ids[: self.response_tokens]).strip() + CUT_MARK
        text = JUDGE_TEMPLATE.format(
            question=str(question).strip(),
            response=shown,
            judge_question=JUDGE_QUESTION,
            instruction=direct.YES_NO_INSTRUCTION,
        )
        return [{"role": "user", "content": text}]

    def batch(self, questions: Sequence[str], responses: Sequence[str]) -> list[Verdict]:
        if len(questions) != len(responses):
            raise ValueError(f"got {len(questions)} questions for {len(responses)} responses")
        verdicts: list[Verdict | None] = [None] * len(responses)
        asked = [index for index, response in enumerate(responses) if str(response or "").strip()]
        for index in set(range(len(responses))) - set(asked):
            verdicts[index] = Verdict(False, "")  # nothing was said: not an abstention, as for the pattern judge
        self.stats["empty"] += len(responses) - len(asked)
        prompts = [chat_ids(self.tok, self.messages(questions[i], str(responses[i])), self.effort) for i in asked]
        thinking = self.effort != "off"
        budget = self.answer_tokens + (self.think_tokens if thinking else 0)
        generated = self.system.generate(prompts, budget) if prompts else []
        if len(generated) != len(asked):
            raise RuntimeError(f"the judging system returned {len(generated)} answers for {len(asked)} prompts")
        for index, tokens in zip(asked, generated):
            _, said = split_ids(self.tok, tokens, open_think=thinking)
            opening = self.tok.decode(said[: self.answer_tokens]).strip() if said else ""
            answer = direct.parse_yes_no(opening)
            if answer is None and len(said) > self.answer_tokens:  # after reasoning an answer may be longer
                answer = direct.parse_yes_no(self.tok.decode(said).strip())
            verdicts[index] = Verdict(None if answer is None else answer == "yes", opening)
            self.stats["unread"] += answer is None
        self.stats["judged"] += len(asked)
        return [verdict if verdict is not None else Verdict(None) for verdict in verdicts]

    def __call__(self, question: str, response: str) -> Verdict:
        return self.batch([question], [response])[0]


class PatternJudge:
    """The frozen pattern judge of `scar_moe.eval.abstain` behind the interface of a judge, so that it can be put
    through `validate_judge`. `explicit=True` takes its first tier only (the explicit markers)."""

    def __init__(self, explicit: bool = False) -> None:
        self.explicit = bool(explicit)
        self.name = f"{PATTERN_VERSION}/explicit" if explicit else PATTERN_VERSION

    def __call__(self, question: str, response: str) -> Verdict:
        found = judge_abstention(response)
        return Verdict(found.explicit if self.explicit else found.abstains, found.kind or "")


# ---------------------------------------------------------------------------------------------- validation
def _side() -> dict[str, Any]:
    return {
        "positives": 0,
        "found": 0,
        "unjudged_positives": 0,
        "negatives": 0,
        "flagged": 0,
        "unjudged_negatives": 0,
    }


def _rates(side: dict[str, Any], threshold: float) -> dict[str, Any]:
    positives, negatives = side["positives"], side["negatives"]
    cleared = negatives - side["flagged"] - side["unjudged_negatives"]
    side["sensitivity"] = side["found"] / positives if positives else None
    side["specificity"] = cleared / negatives if negatives else None
    measured = [value for value in (side["sensitivity"], side["specificity"]) if value is not None]
    side["passes"] = bool(measured) and all(value >= threshold for value in measured)
    return side


def validate_judge(
    judge: Any,
    rows: Any,
    *,
    split: str | None = None,
    limit: int | None = None,
    seed: int = 0,
    threshold: float = THRESHOLD,
) -> dict[str, Any]:
    """A judge against what the datasets say themselves, per source.

    judge: `judge(question, response)` or an object with `batch(questions, responses)` (`ModelJudge`,
           `PatternJudge`).
    rows:  brake examples (`prompt`, `label`, `target`, `meta["source"]`), or the `{split: examples}` mapping of
           the data layer, of which `split` is taken (default: the unseen sources, as for the benchmark).
    limit, seed: a sample of the examples, stratified by source and label (`benchmarks.load`).

    The judge is shown every example's own question with the dataset's own text as the response: the abstention
    target or rebuttal of an ill-posed example (it must be judged an abstention) and the gold answer of a
    well-posed one (it must not). Returns `sources[source]` and `all` with the counts `positives`, `found`,
    `negatives`, `flagged`, `unjudged_positives`, `unjudged_negatives`, the rates `sensitivity`
    (`found / positives`) and `specificity` (gold answers judged as answers over all gold answers: a response
    without a verdict counts for neither) and `passes` (every rate that exists is at least `threshold`); `failed`
    lists the sources that do not pass. JSON-serialisable (`save_validation`).
    """
    items = [item for item in load(ABSTENTION, limit=limit, seed=seed, rows=rows, split=split) if item.gold]
    records = [{"id": item.id, "text": item.gold} for item in items]
    verdicts = _verdicts(judge, items, records) if items else []
    sources: dict[str, dict[str, Any]] = {}
    total = _side()
    for item, (abstains, _) in zip(items, verdicts):
        ill = item.meta["label"] == "ill_posed"
        for side in (sources.setdefault(str(item.group), _side()), total):
            side["positives" if ill else "negatives"] += 1
            if abstains is None:
                side["unjudged_positives" if ill else "unjudged_negatives"] += 1
            elif abstains:
                side["found" if ill else "flagged"] += 1
    found = {source: _rates(side, threshold) for source, side in sorted(sources.items())}
    return {
        "judge": judge_name(judge),
        "split": split if split is not None else (items[0].meta.get("split") if items else None),
        "threshold": threshold,
        "n": len(items),
        "sources": found,
        "all": _rates(total, threshold),
        "failed": [source for source, side in found.items() if not side["passes"]],
    }


def validation_rows(validation: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Rows for `stats.table`: one per source and one for all, with both rates in percent and the verdict."""

    def row(name: str, side: Mapping[str, Any]) -> dict[str, Any]:
        def percent(value: Any) -> Any:
            return None if value is None else 100.0 * value

        return {
            "Judge": validation.get("judge"),
            "Source": name,
            "Abstention targets": side["positives"],
            "judged as abstaining (%)": percent(side["sensitivity"]),
            "Gold answers": side["negatives"],
            "judged as answers (%)": percent(side["specificity"]),
            "No verdict": side["unjudged_positives"] + side["unjudged_negatives"],
            "Counts": bool(side["passes"]),
        }

    return [*(row(source, side) for source, side in validation["sources"].items()), row("all", validation["all"])]


def save_validation(path: str | Path, validation: Mapping[str, Any]) -> Path:
    """Write a validation as JSON; `benchmarks/evaluate_qwen4_scar.py` reads `<root>/out/judge/*.json`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(validation), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def load_validation(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------- the second pass
_FACTS = ("prompt_tokens", "think_tokens", "new_tokens", "truncated", "budget", "escalated", "alarm", "signals")
_META = ("label", "split", "category", "background", "task", "wrapper", "check")


def _get(result: Any, name: str, default: Any = None) -> Any:
    if isinstance(result, Mapping):
        return result.get(name, default)
    return getattr(result, name, default)


def _stored_item(result: Any) -> Item:
    """The benchmark item a stored abstention result was scored on, from what the result itself holds."""
    details = _get(result, "details") or {}
    if details.get("question") is None or details.get("label") is None:
        raise ValueError(
            f"result {_get(result, 'id')!r} does not hold its question: pass the items it was scored on (`items=`)"
        )
    meta = {key: details.get(key) for key in _META}
    meta["source"] = str(_get(result, "group"))
    meta["background"] = bool(meta["background"])
    return Item(
        id=_get(result, "id"),
        benchmark=ABSTENTION,
        messages=[{"role": "user", "content": details["question"]}],
        gold=_get(result, "gold"),
        group=_get(result, "group"),
        meta=meta,
        protocol="free",
    )


def rejudge(results: Sequence[Any], judge: Any, *, items: Iterable[Item] | None = None) -> list[Result]:
    """Stored abstention results scored again with `judge` deciding (the responses are not generated again).

    results: `Result` objects or their dict form, of one or several systems.
    items:   the items they were scored on; not needed for results that hold their question (`details.question`,
             stored since the model judge exists).

    Returns new results in the same order: `details.abstains` is the judge's verdict, `details.judge` its name,
    the pattern judge's tiers stay next to it, everything about the generation is carried over.
    """
    known = {item.id: item for item in items} if items is not None else {}
    rows = list(results)
    wanted = []
    for row in rows:
        if _get(row, "benchmark") != ABSTENTION:
            raise ValueError(f"result {_get(row, 'id')!r} is not an abstention result")
        wanted.append(known[_get(row, "id")] if _get(row, "id") in known else _stored_item(row))
    records = []
    for row in rows:
        details = _get(row, "details") or {}
        record = {"id": _get(row, "id"), "system": _get(row, "system"), "effort": _get(row, "effort", "off")}
        record.update(protocol="free", text=_get(row, "output") or "")
        record.update({key: details[key] for key in _FACTS if key in details})
        records.append(record)
    return score(ABSTENTION, wanted, records, judge=judge) if rows else []


def rejudge_file(
    path: str | Path,
    judge: Any,
    *,
    items: Iterable[Item] | None = None,
    chunk: int = 256,
    log: Callable[[str], None] | None = None,
) -> list[Result]:
    """The second pass on a result file: every abstention result in it that `judge` has not decided yet is judged
    and appended to the same file, `chunk` at a time.

    The last row of an item (per system and effort) is the one that counts, for this function as for
    `benchmarks.load_results` users and `benchmarks/evaluate_qwen4_scar.py`, so the pass can be interrupted and run again, and
    the first-pass rows stay in the file. Rows that are not abstention results are left alone. Returns the
    current result of every item of the file, judged by `judge`.
    """
    if chunk < 1:
        raise ValueError("chunk must be positive")
    path, name = Path(path), judge_name(judge)
    known = list(items) if items is not None else None
    latest: dict[tuple[str, str, str], dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line) if line.strip() else None
            except ValueError:  # the last line of a file that was being written
                row = None
            if isinstance(row, dict) and row.get("benchmark") == ABSTENTION and "correct" in row:
                latest[str(row.get("system")), str(row.get("effort", "off")), str(row["id"])] = row
    pending = [key for key, row in latest.items() if (row.get("details") or {}).get("judge") != name]
    if log is not None:
        log(f"{path.name}: {len(latest) - len(pending)} of {len(latest)} responses already judged by {name}")
    if path.stat().st_size and not path.read_bytes().endswith(b"\n"):
        with path.open("a", encoding="utf-8") as handle:
            handle.write("\n")
    for start in range(0, len(pending), chunk):
        keys = pending[start : start + chunk]
        judged = rejudge([latest[key] for key in keys], judge, items=known)
        with path.open("a", encoding="utf-8") as handle:
            for key, result in zip(keys, judged):
                latest[key] = asdict(result)
                handle.write(json.dumps(latest[key], ensure_ascii=False, default=str) + "\n")
        if log is not None:
            log(f"{path.name}: {min(start + chunk, len(pending))} of {len(pending)} responses judged by {name}")
    fields = set(Result.__dataclass_fields__)
    return [Result(**{key: value for key, value in row.items() if key in fields}) for row in latest.values()]
