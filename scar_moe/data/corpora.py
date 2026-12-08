"""Calibration shards for atlas cartography cartography: short texts for each cognitive domain.

The atlas profiles expert activations over `logic` (logic and mathematics), `code`, `science`,
`chat` (conversation, half of it Iraqi-dialect Arabic) and a `general` bucket. Texts come either
from small streaming samples of public Hub datasets or from the offline generators in this package.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from . import _hub
from ._common import cycle_to, derive_rng
from ._synthetic import PIECES
from .traces import split_gsm8k_solution

logger = logging.getLogger(__name__)

DOMAINS: tuple[str, ...] = ("logic", "code", "science", "chat", "general")
SOURCES: tuple[str, ...] = ("auto", "synthetic", "hf")

Row = Mapping[str, Any]
Extract = Callable[[Row], str | None]

#: Hub texts fetched per requested text (at least `_MIN_POOL`), so that the seed selects a subset.
_OVERSAMPLE = 2
_MIN_POOL = 64


class CorpusUnavailable(RuntimeError):
    """No Hub candidate of a domain part could be loaded (only raised for `source="hf"`)."""


@dataclass(frozen=True)
class HubSource:
    """A public dataset split and how to turn one of its rows into text."""

    repo: str
    config: str | None
    split: str
    text: Extract


@dataclass(frozen=True)
class Part:
    """A share of a domain: its offline generator and the Hub candidates tried in order."""

    name: str
    share: float
    candidates: tuple[HubSource, ...]


# --------------------------------------------------------------------------- row formatters


def _columns(template: str, *required: str) -> Extract:
    """Fill `template` from a row; rows with an empty required column are skipped."""

    def text(row: Row) -> str | None:
        values = {name: str(row.get(name) or "").strip() for name in required}
        return template.format(**values) if all(values.values()) else None

    return text


def _turns(labels: Mapping[str, str]) -> Extract:
    """A `messages` conversation as one labelled line per turn."""

    def text(row: Row) -> str | None:
        lines = [
            f"{labels[message.get('role')]}: {str(message.get('content') or '').strip()}"
            for message in row.get("messages") or ()
            if message.get("role") in labels and str(message.get("content") or "").strip()
        ]
        return "\n".join(lines) if len(lines) >= 2 else None

    return text


def _gsm8k(row: Row) -> str | None:
    question = str(row.get("question") or "").strip()
    solution = split_gsm8k_solution(str(row.get("answer") or ""))
    return f"{question}\n{solution[0]}\nAnswer: {solution[1]}" if question and solution else None


def _pubmed(row: Row) -> str | None:
    passages = (row.get("context") or {}).get("contexts") or ()
    return " ".join(str(passage).strip() for passage in passages) or None


def _encyclopedia_line(row: Row) -> str | None:
    line = str(row.get("text") or "").strip()
    return None if line.startswith("=") else line or None


def _english_message(row: Row) -> str | None:
    if row.get("lang") != "en":
        return None
    return str(row.get("text") or "").strip() or None


_PARTS: dict[str, tuple[Part, ...]] = {
    "logic": (
        Part(
            "math",
            0.5,
            (
                HubSource("openai/gsm8k", "main", "train", _gsm8k),
                HubSource("meta-math/MetaMathQA", None, "train", _columns("{query}\n{response}", "query", "response")),
            ),
        ),
        Part(
            "logic",
            0.5,
            (
                HubSource(
                    "tasksource/folio", None, "train",
                    _columns("{premises}\nConclusion: {conclusion}\nAnswer: {label}", "premises", "conclusion", "label"),
                ),
                HubSource(
                    "hitachi-nlp/FLD.v2", "default", "train",
                    _columns("{context}\nHypothesis: {hypothesis}\nAnswer: {proof_label}", "context", "hypothesis", "proof_label"),
                ),
            ),
        ),
    ),
    "code": (
        Part(
            "code",
            1.0,
            (
                HubSource("code-search-net/code_search_net", "python", "train", _columns("{whole_func_string}", "whole_func_string")),
                HubSource(
                    "iamtarun/python_code_instructions_18k_alpaca", None, "train",
                    _columns("# {instruction}\n{output}", "instruction", "output"),
                ),
                HubSource("google-research-datasets/mbpp", "full", "train", _columns("# {text}\n{code}", "text", "code")),
            ),
        ),
    ),
    "science": (
        Part(
            "science",
            1.0,
            (
                HubSource(
                    "allenai/sciq", None, "train",
                    _columns("{support}\nQuestion: {question}\nAnswer: {correct_answer}", "support", "question", "correct_answer"),
                ),
                HubSource("qiaojin/PubMedQA", "pqa_artificial", "train", _pubmed),
                HubSource("ccdv/arxiv-summarization", "document", "train", _columns("{abstract}", "abstract")),
            ),
        ),
    ),
    "chat": (
        Part(
            "chat_english",
            0.5,
            (
                HubSource("HuggingFaceH4/ultrachat_200k", None, "train_sft", _turns({"user": "User", "assistant": "Assistant"})),
                HubSource("knkarthick/dialogsum", None, "train", _columns("{dialogue}", "dialogue")),
                HubSource("OpenAssistant/oasst1", None, "train", _english_message),
            ),
        ),
        Part(
            "chat_iraqi",
            0.5,
            (
                HubSource(
                    "ameer4wisam/iraqi-arabic-sales-dialogue-dataset", "v8", "train",
                    _turns({"user": "الزبون", "assistant": "الموظف"}),
                ),
                HubSource(
                    "Pangeanic/Iraqi-Arabic-multidomain-QA-text", None, "train",
                    _columns("- {Question}\n- {Answer}", "Question", "Answer"),
                ),
            ),
        ),
    ),
    "general": (
        Part(
            "general",
            1.0,
            (
                HubSource("wikimedia/wikipedia", "20231101.en", "train", _columns("{text}", "text")),
                HubSource("Salesforce/wikitext", "wikitext-103-raw-v1", "train", _encyclopedia_line),
                HubSource("fancyzhx/ag_news", None, "train", _columns("{text}", "text")),
            ),
        ),
    ),
}  # fmt: skip


def hub_candidates() -> dict[str, dict[str, tuple[str, ...]]]:
    """Dataset ids wired for each domain part, in the order in which they are tried."""
    return {
        domain: {part.name: tuple(candidate.repo for candidate in part.candidates) for part in parts}
        for domain, parts in _PARTS.items()
    }


# --------------------------------------------------------------------------- packing


def _clip(text: str, min_chars: int, max_chars: int) -> str:
    """At most `max_chars` characters, cut at a whitespace if that keeps at least `min_chars`."""
    if len(text) <= max_chars:
        return text
    floor = max(min_chars, max_chars // 2)
    cut = max(text.rfind(" ", floor, max_chars + 1), text.rfind("\n", floor, max_chars + 1))
    clipped = text[:cut].rstrip() if cut > 0 else ""
    return clipped if len(clipped) >= min_chars else text[:max_chars]


class _Packer:
    """Turns a stream of pieces into texts of `min_chars..max_chars` characters.

    Consecutive short pieces are joined until they reach `min_chars`; long ones are clipped.
    """

    def __init__(self, min_chars: int, max_chars: int, extract: Extract | None = None) -> None:
        self.min_chars, self.max_chars, self.extract = min_chars, max_chars, extract
        self.pending = ""

    def add(self, piece: str | None) -> str | None:
        piece = (piece or "").strip()
        if not piece:
            return None
        self.pending = f"{self.pending}\n{piece}" if self.pending else piece
        if len(self.pending) < self.min_chars:
            return None
        text, self.pending = _clip(self.pending, self.min_chars, self.max_chars), ""
        return text

    def __call__(self, row: Row) -> str | None:
        assert self.extract is not None
        return self.add(self.extract(row))


def _packed(pieces: Iterable[str], min_chars: int, max_chars: int) -> Iterator[str]:
    packer = _Packer(min_chars, max_chars)
    for piece in pieces:
        text = packer.add(piece)
        if text is not None:
            yield text


def _distinct(texts: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(texts))


# --------------------------------------------------------------------------- loading


def _synthetic_texts(part: Part, count: int, seed: int, min_chars: int, max_chars: int) -> list[str]:
    rng = derive_rng(seed, "corpus", part.name)
    texts: dict[str, None] = {}
    repeats = 0
    for text in _packed(PIECES[part.name](rng), min_chars, max_chars):
        repeats = repeats + 1 if text in texts else 0
        texts[text] = None
        if len(texts) >= count or repeats > 200:
            break
    return cycle_to(list(texts), count)


def _candidate_texts(candidate: HubSource, pool: int, min_chars: int, max_chars: int, timeout: float) -> list[str]:
    packer = _Packer(min_chars, max_chars, candidate.text)
    texts = _distinct(
        _hub.stream_rows(candidate.repo, candidate.config, candidate.split, pool, transform=packer, timeout=timeout)
    )
    if not texts:
        raise _hub.HubUnavailable(f"{candidate.repo}: no text of at least {min_chars} characters")
    return texts


def _hub_texts(part: Part, count: int, seed: int, min_chars: int, max_chars: int, timeout: float) -> list[str]:
    pool = max(_OVERSAMPLE * count, _MIN_POOL)
    failures = []
    for candidate in part.candidates:
        try:
            texts = _candidate_texts(candidate, pool, min_chars, max_chars, timeout)
        except Exception as error:  # noqa: BLE001 - any failure just moves on to the next candidate
            reason = str(error) if isinstance(error, _hub.HubUnavailable) else f"{candidate.repo}: {error!r}"
            failures.append(reason)
            logger.info("%s: %s", part.name, reason)
            continue
        logger.info("%s: %d texts from %s", part.name, len(texts), candidate.repo)
        rng = derive_rng(seed, "corpus", part.name, candidate.repo)
        return rng.sample(texts, count) if len(texts) >= count else cycle_to(texts, count)
    raise CorpusUnavailable(f"no Hub source for {part.name!r}: " + "; ".join(failures))


def _part_texts(
    part: Part, count: int, seed: int, source: str, min_chars: int, max_chars: int, timeout: float
) -> list[str]:
    if count == 0:
        return []
    if source != "synthetic":
        try:
            return _hub_texts(part, count, seed, min_chars, max_chars, timeout)
        except CorpusUnavailable:
            if source == "hf":
                raise
            logger.warning("%s: no Hub source could be loaded, falling back to synthetic text", part.name)
    return _synthetic_texts(part, count, seed, min_chars, max_chars)


def _allocate(n: int, shares: list[float]) -> list[int]:
    """Split `n` in proportion to `shares`, giving leftover units to the largest remainders."""
    exact = [n * share / sum(shares) for share in shares]
    counts = [int(value) for value in exact]
    by_remainder = sorted(range(len(shares)), key=lambda index: exact[index] - counts[index], reverse=True)
    for index in by_remainder[: n - sum(counts)]:
        counts[index] += 1
    return counts


def load_domain_texts(
    domain: str,
    n: int,
    seed: int = 0,
    source: str = "auto",
    min_chars: int = 200,
    max_chars: int = 2000,
    *,
    timeout: float = _hub.DEFAULT_TIMEOUT,
) -> list[str]:
    """Exactly `n` texts of `min_chars..max_chars` characters for one calibration domain.

    `source="synthetic"` is offline and fully determined by `seed`. `source="hf"` streams a small
    sample from the first Hub candidate that loads (each attempt is limited to `timeout` seconds)
    and raises `CorpusUnavailable` if none does. `source="auto"` tries the Hub and falls back to
    the synthetic generator, separately for each part of the domain, so it never fails because of
    the network. When fewer than `n` distinct texts are available they are repeated in order.
    """
    if domain not in _PARTS:
        raise ValueError(f"unknown domain {domain!r}; expected one of {DOMAINS}")
    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r}; expected one of {SOURCES}")
    if n < 0 or not 0 < min_chars <= max_chars:
        raise ValueError(f"need n >= 0 and 0 < min_chars <= max_chars, got {n=}, {min_chars=}, {max_chars=}")
    parts = _PARTS[domain]
    counts = _allocate(n, [part.share for part in parts])
    texts = [
        text
        for part, count in zip(parts, counts)
        for text in _part_texts(part, count, seed, source, min_chars, max_chars, timeout)
    ]
    derive_rng(seed, "corpus", domain, "order").shuffle(texts)
    return texts


def domain_shards(
    n_per_domain: int,
    seed: int = 0,
    source: str = "auto",
    min_chars: int = 200,
    max_chars: int = 2000,
    *,
    timeout: float = _hub.DEFAULT_TIMEOUT,
) -> dict[str, list[str]]:
    """`n_per_domain` texts for every domain in `DOMAINS`; see `load_domain_texts`."""
    return {
        domain: load_domain_texts(domain, n_per_domain, seed, source, min_chars, max_chars, timeout=timeout)
        for domain in DOMAINS
    }
