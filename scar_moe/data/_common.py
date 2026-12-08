"""Shared building blocks for the synthetic data generators (standard library only)."""

from __future__ import annotations

import hashlib
import json
import random
import re
import unicodedata
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, TypeVar

T = TypeVar("T")

#: JSON-native description of one sampled item: every random choice a template made.
Spec = dict[str, Any]


_NOT_WORD = re.compile(r"[\W_]+")


class Rejected(ValueError):
    """A spec cannot be turned into a verified item (degenerate numbers or a failed check)."""


@dataclass(frozen=True)
class Candidate:
    """A rendered and verified contrastive item, before it is wrapped in a public record."""

    prompt: str
    positive: str
    negative: str
    flaw_type: str
    info: Spec = field(default_factory=dict)


@dataclass(frozen=True)
class Template:
    """Two-phase generator: `sample` draws every random choice, `build` renders and verifies.

    `build` is a pure function of the spec, so a stored item can be re-derived and checked later
    without trusting (or executing) any of its text.
    """

    name: str
    sample: Callable[[random.Random], Spec]
    build: Callable[[Spec], Candidate]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise Rejected(message)


def derive_rng(seed: int, *keys: object) -> random.Random:
    """Independent, process-stable random stream for `(seed, *keys)` (no reliance on `hash()`)."""
    digest = hashlib.blake2b(repr((seed, *keys)).encode("utf-8"), digest_size=8).digest()
    return random.Random(int.from_bytes(digest, "big"))


def text_key(text: str) -> str:
    """`text` reduced to its words, for comparing texts: case, punctuation and spacing are ignored."""
    return _NOT_WORD.sub(" ", unicodedata.normalize("NFKC", text).casefold()).strip()


def text_digest(text: str) -> str:
    """BLAKE2b-64 of `text_key(text)` as 16 hexadecimal digits: one value for all spellings of a text."""
    return hashlib.blake2b(text_key(text).encode("utf-8"), digest_size=8).hexdigest()


#: One question in `BRAKE_SLICE` of every dataset that both the distillation pool and the background
#: prompts of the brake read is set aside for the brake (`in_brake_slice`).
BRAKE_SLICE = 5


def in_brake_slice(question: str) -> bool:
    """Whether a question belongs to the brake's background prompts and not to the distillation pool.

    The two builders read some datasets in common (arithmetic, trivia, logic, code requests). The
    pool never takes a question for which this holds and the brake takes no other, so a background
    prompt cannot be a prompt of the pool, whatever the seeds, sizes and splits of the two are.
    """
    return int(text_digest(question), 16) % BRAKE_SLICE == 0


def canonical(value: T) -> T:
    """JSON round trip, so in-memory records equal the ones read back from disk."""
    return json.loads(json.dumps(value, ensure_ascii=False))


def draw(
    templates: Sequence[Template], rng: random.Random, *, attempts: int = 64
) -> tuple[Template, Spec, Candidate]:
    """Sample specs from a randomly chosen template until one builds into a verified candidate."""
    template = rng.choice(templates)
    return (template, *draw_from(template, rng, attempts=attempts))


def draw_from(template: Template, rng: random.Random, *, attempts: int = 64) -> tuple[Spec, Candidate]:
    last: Rejected | None = None
    for _ in range(attempts):
        try:
            spec = canonical(template.sample(rng))
            return spec, template.build(spec)
        except Rejected as error:
            last = error
    raise RuntimeError(f"template {template.name!r} produced no valid item in {attempts} attempts: {last}")


def cycle_to(items: Sequence[T], n: int) -> list[T]:
    """Exactly `n` items: trim, or repeat the sequence in order when it is too short."""
    if n <= 0:
        return []
    if not items:
        raise ValueError("cannot cycle an empty sequence")
    return [items[i % len(items)] for i in range(n)]


def chunked(items: Iterable[T], size: int) -> Iterator[list[T]]:
    if size < 1:
        raise ValueError(f"chunk size must be >= 1, got {size}")
    chunk: list[T] = []
    for item in items:
        chunk.append(item)
        if len(chunk) == size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def frac_text(value: Fraction | int) -> str:
    """`4`, `-3/5`: integers plainly, everything else as a reduced fraction."""
    value = Fraction(value)
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def decimal_text(value: Fraction | int, max_places: int = 3) -> str:
    """Exact decimal when it terminates within `max_places` digits, reduced fraction otherwise."""
    value = Fraction(value)
    for places in range(max_places + 1):
        scaled = value * 10**places
        if scaled.denominator == 1:
            digits = f"{abs(scaled.numerator):0{places + 1}d}"
            sign = "-" if scaled < 0 else ""
            return sign + (digits if places == 0 else f"{digits[:-places]}.{digits[-places:]}")
    return frac_text(value)


def capitalize(text: str) -> str:
    """Upper-case the first character only (unlike `str.capitalize`, the rest is left alone)."""
    return text[:1].upper() + text[1:]


def number_list(values: Iterable[object]) -> str:
    """`a, b and c`."""
    parts = [str(value) for value in values]
    if len(parts) <= 1:
        return "".join(parts)
    return f"{', '.join(parts[:-1])} and {parts[-1]}"
