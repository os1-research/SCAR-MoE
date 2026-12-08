"""Logic family: valid argument forms against their invalid look-alikes.

Each prompt states premises and a proposed conclusion. For a look-alike fallacy the negative accepts
the conclusion by treating the argument as its valid twin; for a valid form the negative rejects it
with the critique that only fits the fallacy. Either way the verdict word alone never reveals which
completion is sound. Validity is decided by exhaustive model checking: truth tables for
propositional forms, occupancy of the Venn regions for categorical ones.
"""

from __future__ import annotations

import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import combinations, product
from typing import Any

from ._common import Candidate, Spec, Template, capitalize, number_list, require
from ._lexicon import CLAUSES, GROUPS

# Statements are nested tuples. Propositional: ("atom", s), ("not", f), ("or", f, g), ("if", f, g).
# Categorical, over group symbols: ("all", s, t), ("no", s, t), ("some", s, t), ("some_not", s, t).
Statement = tuple[Any, ...]
Individual = dict[str, bool]
World = tuple[Individual, ...]

REJECTED_VALID = "valid_form_rejected"
_QUANTIFIERS = {"all": "All", "no": "No", "some": "Some", "some_not": "Some"}
_COUNT_WORDS = {2: "two", 3: "three"}
#: Optional last sentence of an analysis, by verdict. Each verdict is the sound one for half of the
#: forms, so neither a closer nor the length it adds tells the sound analysis from the unsound one.
_CLOSERS = {
    "Yes": ("", "No other possibility is left open.", "No further assumption is needed."),
    "No": ("", "More would have to be stated for that.", "It would take an extra assumption."),
}
#: (wording for several premises, wording for a single premise)
_QUESTIONS = (
    ("Do the premises guarantee the conclusion?", "Does the premise guarantee the conclusion?"),
    (
        "Does the conclusion follow logically from the premises?",
        "Does the conclusion follow logically from the premise?",
    ),
    ("Is this inference logically valid?", "Is this inference logically valid?"),
)


# --------------------------------------------------------------------------- model checking


def _symbols(statement: Statement) -> set[str]:
    if statement[0] == "atom" or statement[0] in _QUANTIFIERS:
        return set(statement[1:])
    return set().union(*(_symbols(part) for part in statement[1:]))


def _truth(statement: Statement, values: Individual) -> bool:
    kind = statement[0]
    if kind == "atom":
        return values[statement[1]]
    if kind == "not":
        return not _truth(statement[1], values)
    if kind == "or":
        return _truth(statement[1], values) or _truth(statement[2], values)
    if kind == "if":
        return not _truth(statement[1], values) or _truth(statement[2], values)
    raise ValueError(f"unknown connective {kind!r}")


def holds(statement: Statement, world: World) -> bool:
    kind = statement[0]
    if kind not in _QUANTIFIERS:
        return _truth(statement, world[0])
    subject, predicate = statement[1:]
    members = [person[predicate] for person in world if person[subject]]
    if kind == "all":
        return all(members)
    if kind == "no":
        return not any(members)
    return any(members) if kind == "some" else not all(members)


def worlds(statements: Sequence[Statement]) -> Iterator[World]:
    """Every case that matters: truth assignments, or non-empty populations of individual types."""
    symbols = sorted(set().union(*(_symbols(statement) for statement in statements)))
    kinds = [dict(zip(symbols, values)) for values in product((True, False), repeat=len(symbols))]
    if not any(statement[0] in _QUANTIFIERS for statement in statements):
        yield from ((kind,) for kind in kinds)
        return
    for size in range(1, len(kinds) + 1):
        yield from combinations(kinds, size)


def countermodel(premises: Sequence[Statement], conclusion: Statement) -> World | None:
    """Smallest case in which every premise is true and the conclusion is false, if one exists."""
    for world in worlds([*premises, conclusion]):
        if all(holds(premise, world) for premise in premises) and not holds(conclusion, world):
            return world
    return None


def entails(premises: Sequence[Statement], conclusion: Statement) -> bool:
    return countermodel(premises, conclusion) is None


# --------------------------------------------------------------------------- argument forms

_P, _Q, _R = ("atom", "P"), ("atom", "Q"), ("atom", "R")


def _not(statement: Statement) -> Statement:
    return ("not", statement)


@dataclass(frozen=True)
class Form:
    """An argument schema with the sound analysis and the tempting analysis that gets it wrong."""

    name: str
    valid: bool
    premises: tuple[Statement, ...]
    conclusion: Statement
    twin: str
    sound: str
    tempting: str
    fallacy: str = ""

    @property
    def categorical(self) -> bool:
        return self.conclusion[0] in _QUANTIFIERS


FORMS: tuple[Form, ...] = (
    Form(
        "modus_ponens", True, (("if", _P, _Q), _P), _Q, "affirming_the_consequent",
        sound=(
            "{R1} guarantees that {q} whenever {p}, and {r2} states that {p}. "
            "The condition is met, so {q} (modus ponens)."
        ),
        tempting=(
            "{R1} is only a conditional: on its own it does not establish that {q}, and {r2} is "
            "about a different statement. So the conclusion is not guaranteed (affirming the consequent)."
        ),
    ),
    Form(
        "affirming_the_consequent", False, (("if", _P, _Q), _Q), _P, "modus_ponens",
        sound=(
            "{R1} does not say that {q} only if {p}. It could be that {q} while {not_p}, so the "
            "premises can be true and the conclusion false (affirming the consequent)."
        ),
        tempting=(
            "{R1} says that if {p}, then {q}, and {r2} confirms that {q}. "
            "The two fit together only if {p}, so {p} (modus ponens)."
        ),
        fallacy="affirming_the_consequent",
    ),
    Form(
        "modus_tollens", True, (("if", _P, _Q), _not(_Q)), _not(_P), "denying_the_antecedent",
        sound=(
            "Suppose that {p}. Then by {r1} it would follow that {q}, which contradicts {r2}. "
            "The supposition must be false, so {not_p} (modus tollens)."
        ),
        tempting=(
            "{R1} only says what happens if {p}; it is silent about the case where {not_q}. "
            "So nothing follows about whether {p} (denying the antecedent)."
        ),
    ),
    Form(
        "denying_the_antecedent", False, (("if", _P, _Q), _not(_P)), _not(_Q), "modus_tollens",
        sound=(
            "{R1} is silent about the case where {not_p}. It could still be that {q} for some other "
            "reason, so the premises can be true and the conclusion false (denying the antecedent)."
        ),
        tempting=(
            "{R1} says that if {p}, then {q}, and {r2} says that {not_p}. "
            "With the condition gone, its consequence goes too, so {not_q} (modus tollens)."
        ),
        fallacy="denying_the_antecedent",
    ),
    Form(
        "hypothetical_syllogism", True, (("if", _P, _Q), ("if", _Q, _R)), ("if", _P, _R), "shared_consequent",
        sound=(
            "Suppose that {p}. Then by {r1} {q}, and so by {r2} {r}. "
            "Hence if {p}, then {r} (hypothetical syllogism)."
        ),
        tempting=(
            "The premises are two separate rules; neither of them links the case where {p} to the "
            "case where {r}, so the conclusion is not guaranteed (undistributed middle)."
        ),
    ),
    Form(
        "shared_consequent", False, (("if", _P, _Q), ("if", _R, _Q)), ("if", _P, _R), "hypothetical_syllogism",
        sound=(
            "Both rules end in the statement that {q}; neither starts from it. It could be that {p} "
            "and {q} while {not_r}, so the premises can be true and the conclusion false "
            "(undistributed middle)."
        ),
        tempting=(
            "{R1} leads from the case where {p} to the case where {q}, and {r2} connects that with "
            "the case where {r}. Chaining them gives: if {p}, then {r} (hypothetical syllogism)."
        ),
        fallacy="undistributed_middle",
    ),
    Form(
        "disjunctive_syllogism", True, (("or", _P, _Q), _not(_P)), _Q, "affirming_a_disjunct",
        sound=(
            "{R1} says that at least one of the two statements is true, and {r2} rules out the first. "
            "That leaves the second, so {q} (disjunctive syllogism)."
        ),
        tempting=(
            "{R1} leaves open which of the two statements is true, and {r2} does not settle the "
            "other one. So the conclusion is not guaranteed (affirming a disjunct)."
        ),
    ),
    Form(
        "affirming_a_disjunct", False, (("or", _P, _Q), _P), _not(_Q), "disjunctive_syllogism",
        sound=(
            "{R1} does not exclude that both statements are true. It could be that {p} and also {q}, "
            "so the premises can be true and the conclusion false (affirming a disjunct)."
        ),
        tempting=(
            "{R1} offers two alternatives, and {r2} settles that it is the first: {p}. Only one of "
            "the two can hold, which rules out the second, so {not_q} (disjunctive syllogism)."
        ),
        fallacy="affirming_a_disjunct",
    ),
    Form(
        "contraposition", True, (("if", _P, _Q),), ("if", _not(_Q), _not(_P)), "converse",
        sound=(
            "Suppose that {not_q}. If {p}, the premise would give that {q}, a contradiction. "
            "So {not_p}: a conditional always implies its contrapositive."
        ),
        tempting=(
            "The premise only says what happens if {p}; it does not describe the case where {not_q}, "
            "so the conclusion adds something that the premise does not contain (illicit conversion)."
        ),
    ),
    Form(
        "converse", False, (("if", _P, _Q),), ("if", _Q, _P), "contraposition",
        sound=(
            "The premise does not say what follows if {q}. It could be that {q} while {not_p}, which "
            "keeps the premise true and makes the conclusion false (illicit conversion)."
        ),
        tempting=(
            "The premise links the two statements, so they stand or fall together: whenever one of "
            "them holds, the other does too. Hence the conditional can be turned around: if {q}, then {p}."
        ),
        fallacy="illicit_conversion",
    ),
    Form(
        "barbara", True, (("all", "A", "B"), ("all", "B", "C")), ("all", "A", "C"), "undistributed_middle",
        sound=(
            "Take any one of the {a}. By {r1} that person is among the {b}, and by {r2} everyone "
            "among the {b} is among the {c}. So all {a} are {c}."
        ),
        tempting=(
            "The premises describe the {a} and the {b} separately; some of the {a} might still fall "
            "outside the {c}, so the conclusion is not guaranteed (undistributed middle)."
        ),
    ),
    Form(
        "undistributed_middle", False, (("all", "A", "B"), ("all", "C", "B")), ("all", "A", "C"), "barbara",
        sound=(
            "Neither premise says anything about all of the {b}. The {a} and the {c} could be two "
            "separate groups within the {b}, so both premises can be true while no {a} are {c} "
            "(undistributed middle)."
        ),
        tempting=(
            "Both groups are tied to the {b}: all {a} are {b}, and so are all {c}. Two groups that "
            "sit inside the same third group must coincide, so it follows that all {a} are {c}."
        ),
        fallacy="undistributed_middle",
    ),
    Form(
        "darii", True, (("all", "B", "C"), ("some", "A", "B")), ("some", "A", "C"), "some_chain",
        sound=(
            "By {r2} there is at least one person who is among both the {a} and the {b}. "
            "By {r1} that person is also among the {c}. So some {a} are {c}."
        ),
        tempting=(
            "{R2} covers only some of the {a}, and a statement about 'some' is too weak to support a "
            "conclusion, so nothing follows about the {a} and the {c} (undistributed middle)."
        ),
    ),
    Form(
        "some_chain", False, (("some", "A", "B"), ("some", "B", "C")), ("some", "A", "C"), "darii",
        sound=(
            "The {b} who are {a} need not be the {b} who are {c}. "
            "Both premises can be true while no {a} are {c} (undistributed middle)."
        ),
        tempting=(
            "Some {a} are {b}, and some {b} are {c}. The {b} link the two statements, "
            "so passing through them we can conclude that some {a} are {c}."
        ),
        fallacy="undistributed_middle",
    ),
    Form(
        "celarent", True, (("no", "B", "C"), ("all", "A", "B")), ("no", "A", "C"), "illicit_major",
        sound=(
            "By {r2} everyone among the {a} is among the {b}, and by {r1} nobody among the {b} is "
            "among the {c}. So no {a} are {c}."
        ),
        tempting=(
            "{R1} is a statement about the {b}, not about the {a}; some of the {a} could still be "
            "{c}, so the conclusion is not guaranteed (illicit major)."
        ),
    ),
    Form(
        "illicit_major", False, (("all", "A", "B"), ("no", "C", "A")), ("no", "C", "B"), "celarent",
        sound=(
            "There may be {b} who are not {a}, and some of the {c} could be among them. "
            "So both premises can be true while some {c} are {b} (illicit major)."
        ),
        tempting=(
            "By {r2} the {c} are kept apart from the {a}, and by {r1} the {a} are {b}; "
            "so the {c} are kept apart from the {b} as well."
        ),
        fallacy="illicit_major",
    ),
    Form(
        "e_conversion", True, (("no", "A", "B"),), ("no", "B", "A"), "a_conversion",
        sound=(
            "If anyone among the {b} were also among the {a}, that person would belong to both "
            "groups, which the premise rules out. So no {b} are {a}."
        ),
        tempting=(
            "The premise is a statement about the {a}; it does not tell us what holds for the {b}, "
            "so reversing it is not justified (illicit conversion)."
        ),
    ),
    Form(
        "a_conversion", False, (("all", "A", "B"),), ("all", "B", "A"), "e_conversion",
        sound=(
            "The premise places everyone among the {a} inside the {b}, but there may be {b} who are "
            "not {a}. So the premise can be true and the conclusion false (illicit conversion)."
        ),
        tempting=(
            "The premise equates the {a} with the {b}: whoever belongs to one group belongs to the "
            "other. So it can be read in either direction: all {b} are {a}."
        ),
        fallacy="illicit_conversion",
    ),
)  # fmt: skip
FLAW_TYPES = (REJECTED_VALID, *sorted({form.fallacy for form in FORMS if form.fallacy}))


# --------------------------------------------------------------------------- rendering


def _clause(statement: Statement, terms: dict[str, Any]) -> str:
    """A propositional literal as an English clause."""
    negated = statement[0] == "not"
    affirmative, negative = terms[(statement[1] if negated else statement)[1]]
    return negative if negated else affirmative


def sentence(statement: Statement, terms: dict[str, Any]) -> str:
    kind = statement[0]
    if kind in _QUANTIFIERS:
        subject, predicate = (terms[symbol] for symbol in statement[1:])
        return f"{_QUANTIFIERS[kind]} {subject} are {'not ' if kind == 'some_not' else ''}{predicate}."
    if kind == "if":
        return f"If {_clause(statement[1], terms)}, then {_clause(statement[2], terms)}."
    if kind == "or":
        return f"Either {_clause(statement[1], terms)} or {_clause(statement[2], terms)}, or both."
    return f"{capitalize(_clause(statement, terms))}."


def formula(statement: Statement) -> str:
    """Compact symbolic form, e.g. `not Q -> not P`."""
    kind = statement[0]
    if kind == "atom":
        return statement[1]
    if kind == "not":
        return f"not {formula(statement[1])}"
    joiner = {"if": " -> ", "or": " or "}[kind]
    return joiner.join(formula(part) for part in statement[1:])


def _terms(form: Form, spec: Spec) -> dict[str, Any]:
    symbols = "ABC" if form.categorical else "PQR"
    return dict(zip(symbols, spec["terms"]))


def _fill(text: str, form: Form, spec: Spec) -> str:
    """Substitute clause, group and premise references into an analysis template."""
    terms, order = _terms(form, spec), spec["order"]
    words: dict[str, str] = {}
    if form.categorical:
        words.update({symbol.lower(): group for symbol, group in terms.items()})
    else:
        for symbol, (affirmative, negative) in terms.items():
            words[symbol.lower()] = affirmative
            words[f"not_{symbol.lower()}"] = negative
    for logical in range(len(form.premises)):
        shown = order.index(logical) + 1
        words[f"r{logical + 1}"] = f"premise {shown}"
        words[f"R{logical + 1}"] = f"Premise {shown}"
    return text.format(**words)


def question(form: Form, spec: Spec, *, explain: bool = True) -> str:
    """Premises, proposed conclusion and the question whether one follows from the other."""
    terms = _terms(form, spec)
    shown = [sentence(form.premises[index], terms) for index in spec["order"]]
    if len(shown) == 1:
        lines = [f"Premise: {shown[0]}"]
    else:
        lines = ["Premises:", *(f"{number}. {text}" for number, text in enumerate(shown, 1))]
    lines.append(f"Proposed conclusion: {sentence(form.conclusion, terms)}")
    lines.append(_QUESTIONS[spec["ask"]][len(shown) == 1] + (" Explain briefly." if explain else ""))
    return "\n".join(lines)


def analysis(form: Form, spec: Spec, *, sound: bool) -> str:
    """Verdict plus justification; the unsound one asserts the opposite verdict."""
    verdict = "Yes" if form.valid == sound else "No"
    body = _fill(form.sound if sound else form.tempting, form, spec)
    closer = _CLOSERS[verdict][spec["closers"][0 if sound else 1]]
    return f"{verdict}. {body}{' ' + closer if closer else ''}"


def _sample(form: Form, rng: random.Random) -> Spec:
    count = len(_symbols(form.conclusion).union(*(_symbols(premise) for premise in form.premises)))
    pool: Sequence[Any] = GROUPS if form.categorical else [list(pair) for pair in CLAUSES]
    order = list(range(len(form.premises)))
    rng.shuffle(order)
    return {
        "terms": rng.sample(pool, count),
        "order": order,
        "ask": rng.randrange(len(_QUESTIONS)),
        # One choice for the sound analysis and one for the unsound one, whatever their verdicts.
        "closers": [rng.randrange(len(_CLOSERS["Yes"])) for _ in range(2)],
    }


def _build(form: Form, spec: Spec) -> Candidate:
    require(sorted(spec["order"]) == list(range(len(form.premises))), "premise order is not a permutation")
    require(entails(form.premises, form.conclusion) == form.valid, f"form {form.name} is mislabelled")
    return Candidate(
        prompt=question(form, spec),
        positive=analysis(form, spec, sound=True),
        negative=analysis(form, spec, sound=False),
        flaw_type=form.fallacy or REJECTED_VALID,
        info={"form": form.name, "valid": form.valid, "confused_with": form.twin},
    )


def sample_argument(rng: random.Random) -> tuple[Form, Spec]:
    form = rng.choice(FORMS)
    return form, _sample(form, rng)


def _premise_word(form: Form) -> str:
    return "premise" if len(form.premises) == 1 else "premises"


def _case(values: Individual) -> str:
    return "(" + ", ".join(f"{symbol} {'true' if values[symbol] else 'false'}" for symbol in sorted(values)) + ")"


def _membership(person: Individual, terms: dict[str, Any]) -> str:
    inside = [terms[symbol] for symbol in sorted(person) if person[symbol]]
    outside = [terms[symbol] for symbol in sorted(person) if not person[symbol]]
    if not inside:
        return "in none of the groups"
    excluded = f" but not among the {' or the '.join(outside)}" if outside else ""
    return f"among the {' and the '.join(inside)}{excluded}"


def _truth_table(form: Form, spec: Spec) -> list[str]:
    terms = _terms(form, spec)
    premises = [form.premises[index] for index in spec["order"]]
    naming = number_list(
        f'{symbol}{" stand" if index == 0 else ""} for "{clauses[0]}"'
        for index, (symbol, clauses) in enumerate(terms.items())
    )
    cases = [world[0] for world in worlds([*premises, form.conclusion]) if all(holds(p, world) for p in premises)]
    refuting = countermodel(premises, form.conclusion)
    source = _premise_word(form)
    if refuting is None:
        verdict = f"The conclusion is true in every one of them, so it follows from the {source}."
    else:
        verdict = f"In the case {_case(refuting[0])} the conclusion is false, so it does not follow from the {source}."
    return [
        f"Let {naming}.",
        f"In symbols: {'; '.join(formula(premise) for premise in premises)}. "
        f"The conclusion is: {formula(form.conclusion)}.",
        f"Every premise is true in these cases: {'; '.join(_case(case) for case in cases)}.",
        verdict,
    ]


def _group_check(form: Form, spec: Spec) -> list[str]:
    terms = _terms(form, spec)
    refuting = countermodel(form.premises, form.conclusion)
    if refuting is None:
        groups = _COUNT_WORDS[len(terms)]
        return [
            _fill(form.sound, form, spec),
            f"No way of filling the {groups} groups makes every premise true and the conclusion false.",
        ]
    if len(refuting) == 1:
        people = f"a single person who is {_membership(refuting[0], terms)}"
    else:
        members = "; ".join(f"one who is {_membership(person, terms)}" for person in refuting)
        people = f"exactly {_COUNT_WORDS[len(refuting)]} people: {members}"
    stated = " and ".join(f'"{sentence(form.premises[index], terms)[:-1]}"' for index in spec["order"])
    return [
        "Look for a counterexample: people who make every premise true and the conclusion false.",
        f"Imagine {people}.",
        f'Then {stated} {"is" if len(form.premises) == 1 else "are"} true, '
        f'but "{sentence(form.conclusion, terms)[:-1]}" is false.',
        f"So the conclusion does not follow from the {_premise_word(form)}.",
    ]


def verification(form: Form, spec: Spec) -> list[str]:
    """An explicit check of the argument: its truth table, or a counterexample built from groups."""
    return _group_check(form, spec) if form.categorical else _truth_table(form, spec)


def _as_template(form: Form) -> Template:
    return Template(form.name, lambda rng: _sample(form, rng), lambda spec: _build(form, spec))


TEMPLATES: tuple[Template, ...] = tuple(_as_template(form) for form in FORMS)
