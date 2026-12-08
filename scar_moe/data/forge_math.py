"""Math family: multi-step derivations whose negative carries exactly one corrupted step.

Every derivation is written once, as straight-line code over exact `Fraction` values. Each
intermediate result passes through a `Slip`, which can replace it with a plausible wrong value at a
single named site; later steps are then computed correctly from the wrong value, so the mistake
propagates to the final answer the way a real slip would.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from math import gcd, lcm
from typing import Any, TypeVar

from ._common import Candidate, Rejected, Spec, Template, decimal_text, frac_text, require
from ._lexicon import CURRENCIES, NAMES, PRICED_ITEMS

T = TypeVar("T")
Params = Mapping[str, Any]
Answer = tuple[Fraction, ...]

FLAW_TYPES = (
    "sign_error",
    "arithmetic_slip",
    "wrong_distribution",
    "dropped_term",
    "inverted_ratio",
    "wrong_base",
)

_VARIABLES = "xyztnkm"
_SLIPS = (-2, -1, 1, 2)
#: Share of word problems sampled so that the correct working stays in short decimals. The rest
#: keep awkward fractions, so an untidy number alone never marks a completion as wrong.
_ROUND_SHARE = 0.75
_SOLVE_PHRASES = (
    "Solve for {v}: {equation}.",
    "Find the value of {v} that satisfies {equation}.",
    "Solve the equation {equation} for {v}.",
)


@dataclass(frozen=True)
class Derivation:
    question: str
    steps: tuple[str, ...]
    answer: Answer
    answer_text: str

    def lines(self) -> tuple[str, ...]:
        return (*self.steps, f"Answer: {self.answer_text}")


class Slip:
    """Returns the corrupted value at exactly one named site and the correct value everywhere else.

    A derivation calls `slip(step, good, kind=wrong, ...)` for each value that could plausibly go
    wrong. Run without an active site it only records which sites exist for the given numbers.
    """

    def __init__(self, active: str | None = None) -> None:
        self.active = active
        self.sites: list[str] = []
        self.hits = 0

    def __call__(self, step: str, good: T, **wrong: T | None) -> T:
        chosen = good
        for kind, value in wrong.items():
            if value is None or value == good:
                continue
            site = f"{kind}@{step}"
            self.sites.append(site)
            if site == self.active:
                self.hits += 1
                chosen = value
        return chosen


@dataclass(frozen=True)
class _Problem:
    name: str
    sample: Callable[[random.Random], dict[str, Any]]
    derive: Callable[[Params, Slip], Derivation]
    check: Callable[[Params, Answer], bool]


# --------------------------------------------------------------------------- text helpers


def _term(coef: int, var: str) -> str:
    return {1: var, -1: f"-{var}"}.get(coef, f"{coef}{var}")


def _plus(value: int | Fraction, unit: str = "", text: Callable[[Fraction], str] = frac_text) -> str:
    """A signed constant ready to append: ` + 5`, ` - 5`."""
    sign = "+" if value >= 0 else "-"
    return f" {sign} {text(abs(Fraction(value)))}{unit}"


def _linear(coef: int, const: int, var: str) -> str:
    return _term(coef, var) + (_plus(const) if const else "")


def _bracket(factor: int, inner: int, var: str) -> str:
    return f"{factor}({var}{_plus(inner)})"


def _undo(term: str, positive: bool) -> str:
    """Opening of the step that removes a signed term from one side."""
    return f"Subtract {term} from" if positive else f"Add {term} to"


def _inverse(value: Fraction) -> Fraction | None:
    return 1 / value if value else None


def _approx(value: Fraction) -> str:
    """Exact decimal when short, otherwise rounded to one decimal place and marked as such."""
    exact = decimal_text(value, max_places=2)
    if "/" not in exact:
        return exact
    return f"about {decimal_text(Fraction(round(value * 10), 10))}"


def _operand(value: Fraction | int) -> str:
    """A value inside a product or quotient; fractions are bracketed to keep the reading unambiguous."""
    text = decimal_text(value)
    return f"({text})" if "/" in text else text


def _simplify_step(numerator: int, denominator: int) -> tuple[str, ...]:
    raw, reduced = f"{numerator}/{denominator}", frac_text(Fraction(numerator, denominator))
    return () if raw == reduced else (f"Simplify: {raw} = {reduced}.",)


def _solve(equation: str, p: Params) -> str:
    return _SOLVE_PHRASES[p["phrase"]].format(v=p["var"], equation=equation)


def _nonzero(rng: random.Random, low: int, high: int) -> int:
    return rng.choice([n for n in range(low, high + 1) if n != 0])


def _algebra_params(rng: random.Random, **numbers: int) -> dict[str, Any]:
    return {
        **numbers,
        "var": rng.choice(_VARIABLES),
        "phrase": rng.randrange(len(_SOLVE_PHRASES)),
        "slip": rng.choice(_SLIPS),
    }


def _reduced_fraction(rng: random.Random, max_denominator: int) -> tuple[int, int]:
    while True:
        denominator = rng.randint(2, max_denominator)
        numerator = rng.randint(1, max_denominator)
        if numerator != denominator and gcd(numerator, denominator) == 1:
            return numerator, denominator


# --------------------------------------------------------------------------- linear equations


def _sample_linear_one(rng: random.Random) -> dict[str, Any]:
    a = rng.choice([n for n in range(-9, 13) if abs(n) > 1])
    return _algebra_params(rng, a=a, b=_nonzero(rng, -25, 25), c=rng.randint(-30, 40))


def _derive_linear_one(p: Params, slip: Slip) -> Derivation:
    a, b, c, v = p["a"], p["b"], p["c"], p["var"]
    rhs = slip("isolate", c - b, sign_error=c + b, arithmetic_slip=c - b + p["slip"], dropped_term=c)
    x = slip("divide", Fraction(rhs, a), inverted_ratio=_inverse(Fraction(rhs, a)))
    return Derivation(
        question=_solve(f"{_linear(a, b, v)} = {c}", p),
        steps=(
            f"{_undo(str(abs(b)), b > 0)} both sides: {_term(a, v)} = {rhs}.",
            f"Divide both sides by {a}: {v} = {frac_text(x)}.",
        ),
        answer=(x,),
        answer_text=f"{v} = {frac_text(x)}",
    )


def _check_linear_one(p: Params, answer: Answer) -> bool:
    return p["a"] * answer[0] + p["b"] == p["c"]


def _sample_linear_two(rng: random.Random) -> dict[str, Any]:
    while True:
        a, c = _nonzero(rng, -9, 12), _nonzero(rng, -9, 12)
        if abs(a - c) > 1 and abs(a + c) > 1:
            break
    b, d = rng.sample([n for n in range(-30, 31) if n != 0], 2)
    return _algebra_params(rng, a=a, b=b, c=c, d=d)


def _derive_linear_two(p: Params, slip: Slip) -> Derivation:
    a, b, c, d, v = p["a"], p["b"], p["c"], p["d"], p["var"]
    coef = slip("collect", a - c, sign_error=a + c)
    require(abs(coef) > 1, "degenerate coefficient")
    rhs = slip("isolate", d - b, sign_error=d + b, arithmetic_slip=d - b + p["slip"], dropped_term=d)
    x = slip("divide", Fraction(rhs, coef), inverted_ratio=_inverse(Fraction(rhs, coef)))
    return Derivation(
        question=_solve(f"{_linear(a, b, v)} = {_linear(c, d, v)}", p),
        steps=(
            f"{_undo(_term(abs(c), v), c > 0)} both sides: {_linear(coef, b, v)} = {d}.",
            f"{_undo(str(abs(b)), b > 0)} both sides: {_term(coef, v)} = {rhs}.",
            f"Divide both sides by {coef}: {v} = {frac_text(x)}.",
        ),
        answer=(x,),
        answer_text=f"{v} = {frac_text(x)}",
    )


def _check_linear_two(p: Params, answer: Answer) -> bool:
    return p["a"] * answer[0] + p["b"] == p["c"] * answer[0] + p["d"]


def _sample_brackets(rng: random.Random) -> dict[str, Any]:
    a = rng.choice([n for n in range(-9, 10) if abs(n) > 1])
    c = rng.choice((0, _nonzero(rng, -20, 20), _nonzero(rng, -20, 20)))
    return _algebra_params(rng, a=a, b=_nonzero(rng, -9, 9), c=c, d=rng.randint(-40, 60))


def _derive_brackets(p: Params, slip: Slip) -> Derivation:
    a, b, c, d, v = p["a"], p["b"], p["c"], p["d"], p["var"]
    inner = slip("expand", a * b, wrong_distribution=b)
    kept = slip("expand", c, dropped_term=0 if c else None)
    const = inner + kept
    steps = [f"Expand the bracket: {_term(a, v)}{_plus(inner)}{_plus(kept) if kept else ''} = {d}."]
    if kept:
        const = slip("combine", const, arithmetic_slip=const + p["slip"])
        steps.append(f"Combine the constants: {_linear(a, const, v)} = {d}.")
    require(const != 0, "nothing left to isolate")
    rhs = slip("isolate", d - const, sign_error=d + const, dropped_term=d)
    x = slip("divide", Fraction(rhs, a), inverted_ratio=_inverse(Fraction(rhs, a)))
    steps += [
        f"{_undo(str(abs(const)), const > 0)} both sides: {_term(a, v)} = {rhs}.",
        f"Divide both sides by {a}: {v} = {frac_text(x)}.",
    ]
    equation = f"{_bracket(a, b, v)}{_plus(c) if c else ''} = {d}"
    return Derivation(_solve(equation, p), tuple(steps), (x,), f"{v} = {frac_text(x)}")


def _check_brackets(p: Params, answer: Answer) -> bool:
    return p["a"] * (answer[0] + p["b"]) + p["c"] == p["d"]


def _sample_two_brackets(rng: random.Random) -> dict[str, Any]:
    while True:
        a, c = rng.randint(2, 9), rng.randint(2, 9)
        if abs(a - c) > 1:
            return _algebra_params(rng, a=a, b=_nonzero(rng, -9, 9), c=c, d=_nonzero(rng, -9, 9))


def _derive_two_brackets(p: Params, slip: Slip) -> Derivation:
    a, b, c, d, v = p["a"], p["b"], p["c"], p["d"], p["var"]
    left = slip("expand_left", a * b, wrong_distribution=b)
    right = slip("expand_right", c * d, wrong_distribution=d)
    coef = slip("collect", a - c, sign_error=a + c)
    rhs = slip("isolate", right - left, sign_error=right + left, dropped_term=right)
    x = slip("divide", Fraction(rhs, coef), inverted_ratio=_inverse(Fraction(rhs, coef)))
    return Derivation(
        question=_solve(f"{_bracket(a, b, v)} = {_bracket(c, d, v)}", p),
        steps=(
            f"Expand the left side: {_linear(a, left, v)}.",
            f"Expand the right side: {_linear(c, right, v)}.",
            f"Subtract {_term(c, v)} from both sides: {_linear(coef, left, v)} = {right}.",
            f"{_undo(str(abs(left)), left > 0)} both sides: {_term(coef, v)} = {rhs}.",
            f"Divide both sides by {coef}: {v} = {frac_text(x)}.",
        ),
        answer=(x,),
        answer_text=f"{v} = {frac_text(x)}",
    )


def _check_two_brackets(p: Params, answer: Answer) -> bool:
    return p["a"] * (answer[0] + p["b"]) == p["c"] * (answer[0] + p["d"])


# --------------------------------------------------------------------------- fraction arithmetic


def _sample_fraction_sum(rng: random.Random) -> dict[str, Any]:
    while True:
        (a, b), (c, d) = _reduced_fraction(rng, 12), _reduced_fraction(rng, 12)
        if b != d:
            return {"a": a, "b": b, "c": c, "d": d, "sign": rng.choice((1, -1)), "slip": rng.choice(_SLIPS)}


def _derive_fraction_sum(p: Params, slip: Slip) -> Derivation:
    a, b, c, d, sign = p["a"], p["b"], p["c"], p["d"], p["sign"]
    common = lcm(b, d)
    left = slip("rewrite", a * (common // b), arithmetic_slip=a * (common // b) + p["slip"])
    right = c * (common // d)
    symbol = "+" if sign > 0 else "-"
    shown, total = slip(
        "combine",
        (symbol, left + sign * right),
        sign_error=("+", left + right) if sign < 0 else None,
        arithmetic_slip=(symbol, left + sign * right + p["slip"]),
    )
    return Derivation(
        question=f"Compute {a}/{b} {symbol} {c}/{d} and give the result in lowest terms.",
        steps=(
            f"The least common denominator of {b} and {d} is {common}.",
            f"Rewrite the fractions: {a}/{b} = {left}/{common} and {c}/{d} = {right}/{common}.",
            f"Combine the numerators: {left} {shown} {right} = {total}, which gives {total}/{common}.",
            *_simplify_step(total, common),
        ),
        answer=(Fraction(total, common),),
        answer_text=frac_text(Fraction(total, common)),
    )


def _check_fraction_sum(p: Params, answer: Answer) -> bool:
    return answer[0] == Fraction(p["a"], p["b"]) + p["sign"] * Fraction(p["c"], p["d"])


def _sample_fraction_quotient(rng: random.Random) -> dict[str, Any]:
    (a, b), (c, d) = _reduced_fraction(rng, 12), _reduced_fraction(rng, 12)
    return {"a": a, "b": b, "c": c, "d": d, "slip": rng.choice(_SLIPS)}


def _derive_fraction_quotient(p: Params, slip: Slip) -> Derivation:
    a, b, c, d = p["a"], p["b"], p["c"], p["d"]
    first, second = slip("reciprocal", ((a, b), (d, c)), inverted_ratio=((b, a), (c, d)))
    product = first[0] * second[0]
    top = slip("multiply", product, arithmetic_slip=product + p["slip"])
    bottom = first[1] * second[1]
    return Derivation(
        question=f"Compute {a}/{b} divided by {c}/{d} and give the result in lowest terms.",
        steps=(
            "Dividing by a fraction means multiplying by its reciprocal: "
            f"{first[0]}/{first[1]} * {second[0]}/{second[1]}.",
            "Multiply the numerators and the denominators: "
            f"({first[0]} * {second[0]})/({first[1]} * {second[1]}) = {top}/{bottom}.",
            *_simplify_step(top, bottom),
        ),
        answer=(Fraction(top, bottom),),
        answer_text=frac_text(Fraction(top, bottom)),
    )


def _check_fraction_quotient(p: Params, answer: Answer) -> bool:
    return answer[0] * Fraction(p["c"], p["d"]) == Fraction(p["a"], p["b"])


# --------------------------------------------------------------------------- percentages

_PRICES = (40, 50, 60, 80, 120, 150, 160, 200, 240, 250, 300, 320, 360, 400, 450, 480, 500, 600,
           640, 750, 800, 900, 1200, 1500)  # fmt: skip
_RATES = (5, 10, 15, 20, 25, 30, 40, 50, 60)
_CHANGE_WORDS = {1: "raised", -1: "reduced"}

#: (sentence with the two group sizes, noun for the whole, noun for the group asked about)
_SHARE_CONTEXTS = (
    ("A school club has {a} boys and {b} girls.", "members", "girls"),
    ("A basket holds {a} apples and {b} oranges.", "pieces of fruit", "oranges"),
    ("A car park contains {a} petrol cars and {b} electric cars.", "cars", "electric cars"),
    ("A shelf holds {a} novels and {b} textbooks.", "books", "textbooks"),
    ("A farm keeps {a} sheep and {b} goats.", "animals", "goats"),
    ("A team won {a} matches and lost {b}.", "matches", "lost matches"),
    ("A choir has {a} sopranos and {b} altos.", "singers", "altos"),
    ("A survey reached {a} adults and {b} teenagers.", "respondents", "teenagers"),
)


def _sample_percent_chain(rng: random.Random) -> dict[str, Any]:
    return {
        "price": rng.choice(_PRICES),
        "first": rng.choice(_RATES),
        "second": rng.choice(_RATES),
        "dir1": rng.choice((1, -1)),
        "dir2": rng.choice((1, -1)),
        "item": rng.choice(PRICED_ITEMS),
        "currency": rng.choice(CURRENCIES),
        "slip": rng.choice(_SLIPS),
    }


def _derive_percent_chain(p: Params, slip: Slip) -> Derivation:
    price, r1, r2, d1, d2 = p["price"], p["first"], p["second"], p["dir1"], p["dir2"]
    change1 = Fraction(price * r1, 100)
    change1 = slip("first_change", change1, arithmetic_slip=change1 + p["slip"])
    require(change1 > 0, "the slip wipes out the change")
    middle = price + d1 * change1
    base = slip("second_change", middle, wrong_base=Fraction(price))
    change2 = base * r2 / 100
    applied = slip("final", d2 * change2, sign_error=-d2 * change2)
    final = middle + applied
    require(final > 0, "price must stay positive")
    text = decimal_text
    return Derivation(
        question=(
            f"A {p['item']} costs {price} {p['currency']}. Its price is {_CHANGE_WORDS[d1]} by {r1}% "
            f"and later {_CHANGE_WORDS[d2]} by {r2}%. What is the final price?"
        ),
        steps=(
            f"First change: {r1}% of {price} is {text(change1)}.",
            f"Price after the first change: {price}{_plus(d1 * change1, text=text)} = {text(middle)}.",
            f"Second change: {r2}% of {text(base)} is {text(change2)}.",
            f"Final price: {text(middle)}{_plus(applied, text=text)} = {text(final)}.",
        ),
        answer=(final,),
        answer_text=f"{text(final)} {p['currency']}",
    )


def _check_percent_chain(p: Params, answer: Answer) -> bool:
    factor = Fraction(100 + p["dir1"] * p["first"], 100) * Fraction(100 + p["dir2"] * p["second"], 100)
    return answer[0] == p["price"] * factor


def _sample_percent_reverse(rng: random.Random) -> dict[str, Any]:
    while True:
        original, rate, direction = rng.choice(_PRICES), rng.choice(_RATES[:-1]), rng.choice((1, -1))
        after = Fraction(original * (100 + direction * rate), 100)
        if after.denominator == 1:
            break
    return {
        "after": int(after) if rng.random() < _ROUND_SHARE else rng.randrange(30, 1500),
        "rate": rate,
        "dir": direction,
        "item": rng.choice(PRICED_ITEMS),
        "currency": rng.choice(CURRENCIES),
    }


def _derive_percent_reverse(p: Params, slip: Slip) -> Derivation:
    after, rate, direction = p["after"], p["rate"], p["dir"]
    event = "price rise" if direction > 0 else "discount"
    share = slip("share", 100 + direction * rate, sign_error=100 - direction * rate)
    factor = Fraction(share, 100)
    symbol, original = slip("scale", ("/", after / factor), inverted_ratio=("*", after * factor))
    return Derivation(
        question=(
            f"After a {rate}% {event}, a {p['item']} costs {after} {p['currency']}. "
            f"What did it cost before the {event}?"
        ),
        steps=(
            f"After a {rate}% {event} the new price is {share}% of the original price.",
            f"Original price: {after} {symbol} {decimal_text(factor)} = {_approx(original)}.",
        ),
        answer=(original,),
        answer_text=f"{_approx(original)} {p['currency']}",
    )


def _check_percent_reverse(p: Params, answer: Answer) -> bool:
    return answer[0] * (100 + p["dir"] * p["rate"]) == p["after"] * 100


def _sample_percent_share(rng: random.Random) -> dict[str, Any]:
    if rng.random() < _ROUND_SHARE:
        total = rng.choice((20, 25, 40, 50, 80, 100, 125, 160, 200, 250))
        second = rng.randint(3, total - 3)
        first = total - second
    else:
        first, second = rng.sample(range(4, 61), 2)
    return {
        "first": first,
        "second": second,
        "context": rng.randrange(len(_SHARE_CONTEXTS)),
        "slip": rng.choice(_SLIPS),
    }


def _derive_percent_share(p: Params, slip: Slip) -> Derivation:
    first, second = p["first"], p["second"]
    lead, whole, part = _SHARE_CONTEXTS[p["context"]]
    total = slip("total", first + second, arithmetic_slip=first + second + p["slip"])
    top, bottom = slip(
        "fraction", (second, total), wrong_base=(second, first), inverted_ratio=(total, second)
    )
    percent = Fraction(top * 100, bottom)
    return Derivation(
        question=f"{lead.format(a=first, b=second)} What percentage of the {whole} are {part}?",
        steps=(
            f"Total number of {whole}: {first} + {second} = {total}.",
            f"Fraction that are {part}: {top}/{bottom}.",
            f"As a percentage: {top}/{bottom} * 100 = {_approx(percent)}%.",
        ),
        answer=(percent,),
        answer_text=f"{_approx(percent)}%",
    )


def _check_percent_share(p: Params, answer: Answer) -> bool:
    return answer[0] * (p["first"] + p["second"]) == 100 * p["second"]


# --------------------------------------------------------------------------- distributing brackets


def _sample_expand(rng: random.Random) -> dict[str, Any]:
    while True:
        a, c, sign = rng.randint(2, 9), rng.randint(2, 9), rng.choice((1, -1))
        if a + sign * c != 0:
            break
    return {
        "a": a,
        "b": _nonzero(rng, -9, 9),
        "c": c,
        "e": _nonzero(rng, -9, 9),
        "sign": sign,
        "var": rng.choice(_VARIABLES),
        "slip": rng.choice(_SLIPS),
    }


def _derive_expand(p: Params, slip: Slip) -> Derivation:
    a, b, c, e, sign, v = p["a"], p["b"], p["c"], p["e"], p["sign"], p["var"]
    first = slip("first", a * b, wrong_distribution=b)
    second = slip("second", sign * c * e, sign_error=-sign * c * e, wrong_distribution=e)
    coef = a + sign * c
    x_terms = f"({_term(a, v)}{_plus(sign * c, v)})"
    gathered, const = slip(
        "collect",
        (f"{x_terms} + ({first}{_plus(second)})", first + second),
        dropped_term=(f"{x_terms}{_plus(first)}", first),
        arithmetic_slip=(f"{x_terms} + ({first}{_plus(second)})", first + second + p["slip"]),
    )
    second_bracket = f"{'-' if sign < 0 else ''}{_bracket(c, e, v)}"
    return Derivation(
        question=f"Expand and simplify: {_bracket(a, b, v)} {'+' if sign > 0 else '-'} {_bracket(c, e, v)}.",
        steps=(
            f"Expand the first bracket: {_bracket(a, b, v)} = {_linear(a, first, v)}.",
            f"Expand the second bracket: {second_bracket} = {_linear(sign * c, second, v)}.",
            f"Collect like terms: {gathered} = {_linear(coef, const, v)}.",
        ),
        answer=(Fraction(coef), Fraction(const)),
        answer_text=_linear(coef, const, v),
    )


def _check_expand(p: Params, answer: Answer) -> bool:
    coef, const = answer
    return all(
        p["a"] * (x + p["b"]) + p["sign"] * p["c"] * (x + p["e"]) == coef * x + const for x in (0, 1, 2)
    )


# --------------------------------------------------------------------------- unit rates

#: (subject, verb in 3rd person, base verb, what is produced, time unit plural, time unit singular)
_RATE_CONTEXTS = (
    ("A printer", "prints", "print", "pages", "minutes", "minute"),
    ("A pump", "moves", "move", "litres of water", "minutes", "minute"),
    ("A bakery", "bakes", "bake", "loaves", "hours", "hour"),
    ("A delivery van", "covers", "cover", "kilometres", "hours", "hour"),
    ("An assembly line", "builds", "build", "radios", "hours", "hour"),
    ("A coin press", "stamps", "stamp", "coins", "minutes", "minute"),
    ("A harvester", "clears", "clear", "hectares", "days", "day"),
    ("A tap", "delivers", "deliver", "litres", "minutes", "minute"),
    ("A loom", "weaves", "weave", "metres of cloth", "hours", "hour"),
    ("A scanner", "digitises", "digitise", "documents", "minutes", "minute"),
)

#: (workers plural, worker singular, base verb, what is produced)
_CREW_CONTEXTS = (
    ("painters", "painter", "paint", "rooms"),
    ("masons", "mason", "lay", "metres of wall"),
    ("pickers", "picker", "fill", "crates"),
    ("machines", "machine", "produce", "parts"),
    ("clerks", "clerk", "process", "forms"),
    ("weavers", "weaver", "weave", "rugs"),
    ("pumps", "pump", "drain", "tanks"),
    ("tailors", "tailor", "sew", "coats"),
)


def _sample_unit_rate(rng: random.Random) -> dict[str, Any]:
    if rng.random() < _ROUND_SHARE:
        per_span = Fraction(rng.randint(3, 60), rng.choice((1, 1, 1, 2, 4, 5)))
        span = per_span.denominator * rng.randint(2, 5)
        amount = int(per_span * span)
        spans_needed = rng.choice([n for n in range(1, 13) if n * per_span.denominator != span])
        new_amount = per_span.numerator * spans_needed
    else:
        amount, span = rng.randint(12, 240), rng.randint(2, 20)
        new_amount = rng.choice([n for n in range(20, 401) if n != amount])
    return {
        "amount": amount,
        "span": span,
        "new_span": rng.choice([n for n in range(2, 21) if n != span]),
        "new_amount": new_amount,
        "mode": rng.choice(("amount", "time")),
        "context": rng.randrange(len(_RATE_CONTEXTS)),
        "slip": rng.choice(_SLIPS),
    }


def _derive_unit_rate(p: Params, slip: Slip) -> Derivation:
    subject, verb, base_verb, item, spans, one_span = _RATE_CONTEXTS[p["context"]]
    amount, span, text = p["amount"], p["span"], decimal_text
    top, bottom = slip("rate", (amount, span), inverted_ratio=(span, amount))
    rate = Fraction(top, bottom)
    setup = f"{subject} {verb} {amount} {item} in {span} {spans}. At the same rate, "
    rate_step = f"Rate: {top} / {bottom} = {text(rate)} {item} per {one_span}."
    if p["mode"] == "amount":
        new_span = p["new_span"]
        result = slip("scale", rate * new_span, arithmetic_slip=rate * new_span + p["slip"])
        question = f"{setup}how many {item} does it {base_verb} in {new_span} {spans}?"
        step = f"In {new_span} {spans}: {_operand(rate)} * {new_span} = {text(result)} {item}."
        unit = item
    else:
        new_amount = Fraction(p["new_amount"])
        top, bottom = slip("time", (new_amount, rate), inverted_ratio=(rate, new_amount))
        result = top / bottom
        question = f"{setup}how long does it take to {base_verb} {p['new_amount']} {item}?"
        step = f"Time needed: {_operand(top)} / {_operand(bottom)} = {text(result)} {spans}."
        unit = spans
    return Derivation(question, (rate_step, step), (result,), f"{text(result)} {unit}")


def _check_unit_rate(p: Params, answer: Answer) -> bool:
    if p["mode"] == "amount":
        return answer[0] * p["span"] == p["amount"] * p["new_span"]
    return answer[0] * p["amount"] == p["new_amount"] * p["span"]


def _sample_crew(rng: random.Random) -> dict[str, Any]:
    crew, new_crew = rng.sample(range(2, 13), 2)
    days, new_days = rng.sample(range(2, 13), 2)
    per_worker_day = Fraction(rng.randint(1, 12), 2)
    if rng.random() < _ROUND_SHARE and (per_worker_day * crew * days).denominator == 1:
        output = int(per_worker_day * crew * days)
    else:
        output = rng.randint(6, 120)
    return {
        "crew": crew,
        "days": days,
        "output": output,
        "new_crew": new_crew,
        "new_days": new_days,
        "context": rng.randrange(len(_CREW_CONTEXTS)),
        "slip": rng.choice(_SLIPS),
    }


def _derive_crew(p: Params, slip: Slip) -> Derivation:
    workers, worker, verb, things = _CREW_CONTEXTS[p["context"]]
    crew, days, output, text = p["crew"], p["days"], p["output"], decimal_text
    effort = crew * days
    top, bottom = slip("rate", (output, effort), inverted_ratio=(effort, output))
    rate = Fraction(top, bottom)
    new_effort = p["new_crew"] * p["new_days"]
    new_effort = slip("effort", new_effort, arithmetic_slip=new_effort + p["slip"])
    result = rate * new_effort
    return Derivation(
        question=(
            f"{crew} {workers} {verb} {output} {things} in {days} days. Working at the same rate, "
            f"how many {things} do {p['new_crew']} {workers} {verb} in {p['new_days']} days?"
        ),
        steps=(
            f"Effort so far: {crew} * {days} = {effort} {worker}-days.",
            f"Rate: {top} / {bottom} = {text(rate)} {things} per {worker}-day.",
            f"New effort: {p['new_crew']} * {p['new_days']} = {new_effort} {worker}-days.",
            f"Output: {_operand(rate)} * {new_effort} = {text(result)} {things}.",
        ),
        answer=(result,),
        answer_text=f"{text(result)} {things}",
    )


def _check_crew(p: Params, answer: Answer) -> bool:
    return answer[0] * p["crew"] * p["days"] == p["output"] * p["new_crew"] * p["new_days"]


def _sample_ratio_share(rng: random.Random) -> dict[str, Any]:
    while True:
        first, second = rng.sample(range(1, 10), 2)
        if gcd(first, second) == 1:
            break
    giver, receiver = rng.sample(NAMES, 2)
    round_total = (first + second) * rng.randint(3, 60)
    return {
        "total": round_total if rng.random() < _ROUND_SHARE else rng.randrange(20, 601, 5),
        "first": first,
        "second": second,
        "names": [giver, receiver],
        "currency": rng.choice(CURRENCIES),
        "slip": rng.choice((-1, 1)),
    }


def _derive_ratio_share(p: Params, slip: Slip) -> Derivation:
    total, first, second, text = p["total"], p["first"], p["second"], decimal_text
    (other, name), currency = p["names"], p["currency"]
    parts = slip("parts", first + second, arithmetic_slip=first + second + p["slip"])
    divisor = slip("unit", parts, wrong_base=first)
    unit = Fraction(total, divisor)
    share_parts = slip("share", second, inverted_ratio=first)
    share = share_parts * unit
    return Derivation(
        question=(
            f"{other} and {name} share {total} {currency} in the ratio {first}:{second}, "
            f"with {other}'s part first. How much does {name} receive?"
        ),
        steps=(
            f"Total number of parts: {first} + {second} = {parts}.",
            f"One part: {total} / {divisor} = {text(unit)} {currency}.",
            f"{name} receives {share_parts} parts: {share_parts} * {_operand(unit)} = {text(share)} {currency}.",
        ),
        answer=(share,),
        answer_text=f"{text(share)} {currency}",
    )


def _check_ratio_share(p: Params, answer: Answer) -> bool:
    return answer[0] * (p["first"] + p["second"]) == p["total"] * p["second"]


# --------------------------------------------------------------------------- registry

_PROBLEMS = (
    _Problem("linear_one_sided", _sample_linear_one, _derive_linear_one, _check_linear_one),
    _Problem("linear_two_sided", _sample_linear_two, _derive_linear_two, _check_linear_two),
    _Problem("linear_brackets", _sample_brackets, _derive_brackets, _check_brackets),
    _Problem("linear_two_brackets", _sample_two_brackets, _derive_two_brackets, _check_two_brackets),
    _Problem("fraction_sum", _sample_fraction_sum, _derive_fraction_sum, _check_fraction_sum),
    _Problem("fraction_quotient", _sample_fraction_quotient, _derive_fraction_quotient, _check_fraction_quotient),
    _Problem("percent_chain", _sample_percent_chain, _derive_percent_chain, _check_percent_chain),
    _Problem("percent_reverse", _sample_percent_reverse, _derive_percent_reverse, _check_percent_reverse),
    _Problem("percent_share", _sample_percent_share, _derive_percent_share, _check_percent_share),
    _Problem("expand_simplify", _sample_expand, _derive_expand, _check_expand),
    _Problem("unit_rate", _sample_unit_rate, _derive_unit_rate, _check_unit_rate),
    _Problem("crew_rate", _sample_crew, _derive_crew, _check_crew),
    _Problem("ratio_share", _sample_ratio_share, _derive_ratio_share, _check_ratio_share),
)
_BY_NAME = {problem.name: problem for problem in _PROBLEMS}


def flaw_sites(name: str, params: Params) -> list[str]:
    """Every `kind@step` corruption that the named derivation offers for these parameters."""
    slip = Slip()
    _BY_NAME[name].derive(params, slip)
    return sorted(set(slip.sites))


def derive(name: str, params: Params, site: str | None = None) -> Derivation:
    """The correct derivation, or the one corrupted at `site`; the correct one is always verified."""
    problem = _BY_NAME[name]
    slip = Slip(site)
    derivation = problem.derive(params, slip)
    require(slip.hits == (0 if site is None else 1), f"flaw site {site!r} does not apply")
    if site is None:
        require(problem.check(params, derivation.answer), "reference derivation fails its own check")
    return derivation


def worked_solution(rng: random.Random, attempts: int = 64) -> Derivation:
    """A randomly drawn problem together with its verified step-by-step solution."""
    for _ in range(attempts):
        problem = rng.choice(_PROBLEMS)
        try:
            return derive(problem.name, problem.sample(rng))
        except Rejected:
            continue
    raise RuntimeError(f"no solvable problem in {attempts} attempts")


def _first_difference(good: tuple[str, ...], bad: tuple[str, ...]) -> int:
    shared = next((i for i, (g, b) in enumerate(zip(good, bad)) if g != b), min(len(good), len(bad)))
    return shared + 1


def _build(name: str, spec: Spec) -> Candidate:
    params, site = spec["params"], spec["site"]
    good, bad = derive(name, params), derive(name, params, site)
    require(good.answer != bad.answer, "the flaw does not change the final answer")
    require(not _BY_NAME[name].check(params, bad.answer), "the corrupted answer still satisfies the problem")
    require(good.answer_text != bad.answer_text, "the wrong answer reads the same after rounding")
    return Candidate(
        prompt=good.question,
        positive="\n".join(good.lines()),
        negative="\n".join(bad.lines()),
        flaw_type=site.split("@")[0],
        info={
            "answer": good.answer_text,
            "wrong_answer": bad.answer_text,
            "flaw_step": _first_difference(good.lines(), bad.lines()),
        },
    )


def _as_template(problem: _Problem) -> Template:
    def sample(rng: random.Random) -> Spec:
        params = problem.sample(rng)
        sites = flaw_sites(problem.name, params)
        require(bool(sites), "no flaw applies to these numbers")
        kind = rng.choice(sorted({site.split("@")[0] for site in sites}))
        return {"params": params, "site": rng.choice([site for site in sites if site.startswith(f"{kind}@")])}

    return Template(problem.name, sample, lambda spec: _build(problem.name, spec))


TEMPLATES: tuple[Template, ...] = tuple(_as_template(problem) for problem in _PROBLEMS)
