"""(question, trace, answer) triples for CoT-to-latent distillation (relay alignment).

The trace is an explicit verification of the answer: a step-by-step derivation, a truth table or
counterexample, or the narrated execution of a function. The teacher reads question and trace, the
student reads the question alone, and both are scored on the answer.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from . import _hub, forge_code, forge_logic, forge_math
from ._common import cycle_to, derive_rng

DOMAINS: tuple[str, ...] = ("math", "logic", "code")
SOURCES: tuple[str, ...] = ("synthetic", "gsm8k", "auto")

_GSM8K = ("openai/gsm8k", "main", "train")
_CALCULATOR_NOTE = re.compile(r"<<[^>]*>>")
_MIN_POOL = 64
_DEDUP_ATTEMPTS = 8


@dataclass(frozen=True)
class TraceExample:
    question: str
    trace: str
    answer: str
    domain: str


def _math(rng: random.Random) -> TraceExample:
    solution = forge_math.worked_solution(rng)
    return TraceExample(solution.question, "\n".join(solution.steps), solution.answer_text, "math")


def _logic(rng: random.Random) -> TraceExample:
    form, spec = forge_logic.sample_argument(rng)
    return TraceExample(
        forge_logic.question(form, spec, explain=False),
        "\n".join(forge_logic.verification(form, spec)),
        "Yes" if form.valid else "No",
        "logic",
    )


def _code(rng: random.Random) -> TraceExample:
    question, lines, result = forge_code.traced_call(rng)
    return TraceExample(question, "\n".join(lines), result, "code")


_BUILDERS: dict[str, Callable[[random.Random], TraceExample]] = {"math": _math, "logic": _logic, "code": _code}


def _synthetic(n: int, seed: int) -> list[TraceExample]:
    examples: list[TraceExample] = []
    seen: set[str] = set()
    for index in range(n):
        domain = DOMAINS[index % len(DOMAINS)]
        for attempt in range(_DEDUP_ATTEMPTS):
            example = _BUILDERS[domain](derive_rng(seed, "trace", index, attempt))
            if example.question not in seen:
                break
        seen.add(example.question)
        examples.append(example)
    return examples


def split_gsm8k_solution(solution: str) -> tuple[str, str] | None:
    """Reasoning and final answer of a GSM8K solution, without its `<<...>>` calculator notes."""
    reasoning, marker, final = solution.partition("####")
    trace, answer = _CALCULATOR_NOTE.sub("", reasoning).strip(), final.strip()
    return (trace, answer) if marker and trace and answer else None


def _gsm8k_example(row: Mapping[str, Any]) -> TraceExample | None:
    question = str(row.get("question") or "").strip()
    parts = split_gsm8k_solution(str(row.get("answer") or ""))
    return TraceExample(question, *parts, "math") if question and parts else None


def _gsm8k(n: int, seed: int, timeout: float) -> list[TraceExample]:
    """`n` GSM8K training problems chosen by `seed` from the start of the stream."""
    repo, config, split = _GSM8K
    pool = _hub.stream_rows(repo, config, split, max(2 * n, _MIN_POOL), transform=_gsm8k_example, timeout=timeout)
    rng = derive_rng(seed, "trace", "gsm8k")
    return rng.sample(pool, n) if len(pool) >= n else cycle_to(pool, n)


def generate_traces(
    n: int,
    seed: int = 0,
    source: str = "synthetic",
    *,
    timeout: float = _hub.DEFAULT_TIMEOUT,
) -> list[TraceExample]:
    """`n` trace examples, reproducible for a given `seed`.

    `synthetic` cycles through generated math derivations, logic checks and code executions.
    `gsm8k` streams grade-school word problems from the Hub and raises `HubUnavailable` if that
    fails. `auto` takes half of the examples from GSM8K and the rest from the generators, and uses
    the generators alone whenever GSM8K cannot be loaded.
    """
    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r}; expected one of {SOURCES}")
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if n == 0:
        return []
    if source == "synthetic":
        return _synthetic(n, seed)
    if source == "gsm8k":
        return _gsm8k(n, seed, timeout)
    try:
        real = _gsm8k(n // 2, seed, timeout) if n > 1 else []
    except Exception:  # noqa: BLE001 - offline, missing `datasets`, schema change: all fall back
        real = []
    examples = real + _synthetic(n - len(real), seed)
    derive_rng(seed, "trace", "order").shuffle(examples)
    return examples
