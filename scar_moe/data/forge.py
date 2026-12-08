"""Counterfactual triplet forge (organ training).

Seed-deterministic generators of contrastive triplets `(prompt, positive, negative)` for training
the falsification organ: `positive` is a causally valid completion, `negative` a plausible one with
a single localised flaw. Four families are available: `math`, `code`, `causal` and `logic`.

Every triplet records the template and the sampled spec it came from, so `validate` can re-derive
it and repeat the family's verification (exact arithmetic, executing the code variants, checking
tables, model-checking arguments) without trusting, or executing, any stored text.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any, TypeVar, overload

from . import forge_causal, forge_code, forge_logic, forge_math
from ._common import Candidate, Template, canonical, derive_rng, draw_from

R = TypeVar("R")

DOMAINS: tuple[str, ...] = ("math", "code", "causal", "logic")

FAMILIES: dict[str, tuple[Template, ...]] = {
    "math": forge_math.TEMPLATES,
    "code": forge_code.TEMPLATES,
    "causal": forge_causal.TEMPLATES,
    "logic": forge_logic.TEMPLATES,
}
FLAW_TYPES: dict[str, tuple[str, ...]] = {
    "math": forge_math.FLAW_TYPES,
    "code": forge_code.FLAW_TYPES,
    "causal": forge_causal.FLAW_TYPES,
    "logic": forge_logic.FLAW_TYPES,
}
_TEMPLATES = {(domain, template.name): template for domain, family in FAMILIES.items() for template in family}
_TEXT_FIELDS = ("prompt", "positive", "negative", "flaw_type")
#: Fresh draws tried before a repeated prompt is accepted.
_DEDUP_ATTEMPTS = 8


class InvalidTriplet(ValueError):
    """A triplet is malformed or fails its family's verification."""


@dataclass(frozen=True)
class Triplet:
    """One contrastive item; `meta` holds the template, its spec and verification by-products."""

    domain: str
    prompt: str
    positive: str
    negative: str
    flaw_type: str
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Triplet:
        return cls(**data)


def _as_triplet(domain: str, template: Template, spec: dict[str, Any], candidate: Candidate) -> Triplet:
    meta = canonical({"template": template.name, "spec": spec, **candidate.info})
    return Triplet(domain, candidate.prompt, candidate.positive, candidate.negative, candidate.flaw_type, meta)


def _checked_domains(domains: Sequence[str]) -> tuple[str, ...]:
    domains = (domains,) if isinstance(domains, str) else tuple(domains)
    unknown = [domain for domain in domains if domain not in FAMILIES]
    if unknown or not domains:
        raise ValueError(f"domains must be a non-empty subset of {DOMAINS}, got {domains!r}")
    return domains


def _template_cycles(domains: Iterable[str], seed: int) -> dict[str, list[Template]]:
    """Per family, its templates in a seed-dependent order to be visited round-robin."""
    cycles = {}
    for domain in set(domains):
        cycles[domain] = list(FAMILIES[domain])
        derive_rng(seed, domain, "order").shuffle(cycles[domain])
    return cycles


def _generate(n: int | None, seed: int, domains: tuple[str, ...], balanced: bool) -> Iterator[Triplet]:
    cycles = _template_cycles(domains, seed)
    domain_picker = derive_rng(seed, "domains")
    produced = dict.fromkeys(domains, 0)
    seen: set[str] = set()
    index = 0
    while n is None or index < n:
        domain = domains[index % len(domains)] if balanced else domain_picker.choice(domains)
        position = produced[domain]
        for attempt in range(_DEDUP_ATTEMPTS):
            rng = derive_rng(seed, domain, position, attempt)
            cycle = cycles[domain]
            template = cycle[position % len(cycle)] if balanced else rng.choice(cycle)
            spec, candidate = draw_from(template, rng)
            if candidate.prompt not in seen:
                break
        seen.add(candidate.prompt)
        produced[domain] += 1
        index += 1
        yield _as_triplet(domain, template, spec, candidate)


def iter_triplets(
    n: int | None = None,
    seed: int = 0,
    domains: Sequence[str] = DOMAINS,
    balanced: bool = True,
) -> Iterator[Triplet]:
    """Lazily yield `n` triplets (endlessly when `n` is None); see `generate_triplets`."""
    if n is not None and n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    return _generate(n, seed, _checked_domains(domains), balanced)


def generate_triplets(
    n: int,
    seed: int = 0,
    domains: Sequence[str] = DOMAINS,
    balanced: bool = True,
) -> list[Triplet]:
    """Generate `n` verified triplets, reproducibly for a given `seed`.

    With `balanced=True` the domains are visited round-robin (counts differ by at most one) and each
    family cycles through its templates; otherwise both are drawn at random. Item `i` depends only
    on the seed and on the items before it, so a shorter run is a prefix of a longer one.
    """
    return list(iter_triplets(n, seed, domains, balanced))


def _problem(triplet: Triplet) -> str | None:
    if triplet.domain not in FAMILIES:
        return f"unknown domain {triplet.domain!r}"
    for name in _TEXT_FIELDS:
        value = getattr(triplet, name)
        if not isinstance(value, str) or not value.strip():
            return f"{name} must be a non-empty string"
    if triplet.positive.strip() == triplet.negative.strip():
        return "positive and negative are identical"
    if triplet.flaw_type not in FLAW_TYPES[triplet.domain]:
        return f"flaw type {triplet.flaw_type!r} does not belong to the {triplet.domain} family"
    meta = triplet.meta if isinstance(triplet.meta, dict) else {}
    template = _TEMPLATES.get((triplet.domain, meta.get("template")))
    if template is None or not isinstance(meta.get("spec"), dict):
        return "meta does not identify a template and spec to verify against"
    try:
        expected = _as_triplet(triplet.domain, template, meta["spec"], template.build(meta["spec"]))
    except Exception as error:  # noqa: BLE001 - a damaged spec can fail in arbitrary ways
        return f"verification failed: {error}"
    for name in (*_TEXT_FIELDS, "meta"):
        if getattr(triplet, name) != getattr(expected, name):
            return f"{name} differs from what the recorded spec generates"
    return None


def validate(triplet: Triplet) -> bool:
    """Return True for a sound triplet; raise `InvalidTriplet` describing the first defect otherwise.

    Checks the shape (known domain, non-empty texts, positive != negative), then rebuilds the item
    from `meta["template"]` and `meta["spec"]`. Rebuilding repeats the family verification: the
    positive answer is exact and the negative one differs (math), the correct code passes its tests
    and the buggy code fails one (code), the tables show the stated pattern (causal), the argument
    form is valid or invalid as claimed (logic). The stored texts must equal the rebuilt ones.
    """
    problem = _problem(triplet)
    if problem is not None:
        raise InvalidTriplet(problem)
    return True


def is_valid(triplet: Triplet) -> bool:
    return _problem(triplet) is None


def write_jsonl(path: str | Path, items: Iterable[Any]) -> int:
    """Write dataclass records (or plain dicts) as UTF-8 JSON lines; returns the number written."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8") as handle:
        for item in items:
            record = asdict(item) if is_dataclass(item) and not isinstance(item, type) else dict(item)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


@overload
def read_jsonl(path: str | Path) -> list[Triplet]: ...
@overload
def read_jsonl(path: str | Path, record: type[R]) -> list[R]: ...


def read_jsonl(path: str | Path, record: type[Any] = Triplet) -> list[Any]:
    """Read records written by `write_jsonl`; `record` is the dataclass to rebuild (default Triplet)."""
    with Path(path).open(encoding="utf-8") as handle:
        return [record(**json.loads(line)) for line in handle if line.strip()]
