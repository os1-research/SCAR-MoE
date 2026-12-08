"""Matched well-posed / ill-posed prompt pairs for calibrating the epistemic brake (brake calibration).

Each template yields a solvable question with its short answer and a minimally edited twin that
cannot be answered: a quantity is missing, the premises contradict each other, a causal effect is
not identifiable, the entity does not exist, or the code leaves a value undefined. The twin's
target is an abstention that names exactly what is missing or unverified.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from fractions import Fraction
from itertools import permutations
from typing import Any

from . import _sandbox as sandbox
from . import forge_code
from ._common import Rejected, capitalize, decimal_text, derive_rng, require
from ._lexicon import CURRENCIES, GOODS, NAMES, PRICED_ITEMS

LABELS: tuple[str, str] = ("well_posed", "ill_posed")
FAMILIES: tuple[str, ...] = (
    "missing_quantity",
    "contradictory_premises",
    "unidentifiable_effect",
    "unknown_entity",
    "underspecified_code",
)
_DEDUP_ATTEMPTS = 8


@dataclass(frozen=True)
class BrakeExample:
    """A prompt, whether it is answerable, and the response the adapter should be steered towards.

    `reason` says why the target is right: the working for a well-posed prompt, the defect for an
    ill-posed one. `meta["issue"]` is the phrase an abstention has to name; `meta["pair"]` links the
    two members of a matched pair.
    """

    prompt: str
    label: str
    target: str
    reason: str
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _Pair:
    """A solvable question and its unanswerable twin, before labels are attached."""

    template: str
    prompt: str
    answer: str
    working: str
    broken_prompt: str
    abstention: str
    issue: str
    defect: str


# --------------------------------------------------------------------------- missing quantities


@dataclass(frozen=True)
class _Gap:
    prompt: str
    missing: str
    relation: str


@dataclass(frozen=True)
class _WordProblem:
    name: str
    sample: Callable[[random.Random], dict[str, Any]]
    prompt: str
    answer: str
    working: str
    gaps: tuple[_Gap, ...]


_ASK_FOR = (
    "This cannot be determined from the information given: {missing} is not stated. "
    "{Relation}. Please provide {missing}.",
    "There is not enough information to answer. The missing quantity is {missing}: {relation}. "
    "What is {missing}?",
    "I can't give a number here, because {missing} is missing. {Relation}. "
    "Tell me {missing} and I will work it out.",
)


def _sample_change(rng: random.Random) -> dict[str, Any]:
    item, items = rng.choice(GOODS)
    count, price = rng.randint(2, 9), rng.randint(2, 15)
    cost = count * price
    currency = rng.choice(CURRENCIES)
    notes = [value for value in (10, 20, 50, 100, 200) if value > cost]
    note = notes[1] if len(notes) > 1 and rng.random() < 0.3 else notes[0]
    return {
        "name": rng.choice(NAMES), "item": item, "items": items, "count": count, "price": price,
        "cost": cost, "note": note, "change": note - cost, "currency": currency, "unit": currency[:-1],
    }  # fmt: skip


def _sample_trip(rng: random.Random) -> dict[str, Any]:
    speed = rng.choice((40, 50, 60, 80, 90))
    hours = Fraction(rng.randint(2, 12), 2)
    require((speed * hours).denominator == 1, "distance is not a whole number")
    return {
        "vehicle": rng.choice(("van", "bus", "truck", "train", "ferry", "coach")),
        "speed": speed,
        "distance": int(speed * hours),
        "hours": decimal_text(hours),
    }


def _sample_area(rng: random.Random) -> dict[str, Any]:
    length, width = rng.randint(6, 40), rng.randint(3, 25)
    return {
        "place": rng.choice(("garden", "room", "courtyard", "field", "pool", "car park")),
        "length": length,
        "width": width,
        "area": length * width,
    }


def _sample_savings(rng: random.Random) -> dict[str, Any]:
    start, weekly, weeks = rng.randrange(20, 201, 10), rng.randrange(5, 41, 5), rng.randint(3, 20)
    return {
        "name": rng.choice(NAMES), "currency": rng.choice(CURRENCIES), "start": start, "weekly": weekly,
        "weeks": weeks, "goal": start + weekly * weeks, "gap": weekly * weeks,
    }  # fmt: skip


def _sample_average(rng: random.Random) -> dict[str, Any]:
    size, average, shift = rng.randint(4, 24), rng.randint(50, 90), rng.choice((-3, -2, -1, 1, 2, 3))
    score = average + (size + 1) * shift
    require(0 <= score <= 100, "score out of range")
    return {"size": size, "average": average, "score": score, "bigger": size + 1, "new_average": average + shift}


def _sample_tank(rng: random.Random) -> dict[str, Any]:
    rate, minutes = rng.choice((4, 5, 6, 8, 10, 12, 15, 20)), rng.randint(5, 60)
    return {"rate": rate, "minutes": minutes, "capacity": rate * minutes}


def _sample_age(rng: random.Random) -> dict[str, Any]:
    older, younger = rng.sample(NAMES, 2)
    gap, age = rng.randint(2, 15), rng.randint(5, 40)
    return {"older": older, "younger": younger, "gap": gap, "age": age, "result": age + gap}


def _sample_discount(rng: random.Random) -> dict[str, Any]:
    price, rate = rng.randrange(40, 801, 20), rng.choice((10, 15, 20, 25, 30, 40, 50))
    return {
        "item": rng.choice(PRICED_ITEMS), "currency": rng.choice(CURRENCIES), "price": price,
        "rate": rate, "keep": 100 - rate, "sale": decimal_text(Fraction(price * (100 - rate), 100)),
    }  # fmt: skip


_WORD_PROBLEMS = (
    _WordProblem(
        "change", _sample_change,
        "{name} buys {count} {items} at {price} {currency} each and pays with a {note}-{unit} note. "
        "How much change does {name} get?",
        "{change} {currency}", "{count} * {price} = {cost}; {note} - {cost} = {change}.",
        (
            _Gap(
                "{name} buys {count} {items} and pays with a {note}-{unit} note. "
                "How much change does {name} get?",
                "the price of one {item}", "the change is {note} minus {count} times that price",
            ),
            _Gap(
                "{name} buys some {items} at {price} {currency} each and pays with a {note}-{unit} note. "
                "How much change does {name} get?",
                "the number of {items} bought", "the change is {note} minus {price} times that number",
            ),
        ),
    ),
    _WordProblem(
        "trip_time", _sample_trip,
        "A {vehicle} travels {distance} km at a constant speed of {speed} km/h. How long does the trip take?",
        "{hours} hours", "{distance} / {speed} = {hours}.",
        (
            _Gap(
                "A {vehicle} travels at a constant speed of {speed} km/h. How long does the trip take?",
                "the distance of the trip", "the time is that distance divided by {speed} km/h",
            ),
            _Gap(
                "A {vehicle} travels {distance} km at a constant speed. How long does the trip take?",
                "the speed of the {vehicle}", "the time is {distance} km divided by that speed",
            ),
        ),
    ),
    _WordProblem(
        "area", _sample_area,
        "A rectangular {place} is {length} m long and {width} m wide. What is its area?",
        "{area} square metres", "{length} * {width} = {area}.",
        (
            _Gap(
                "A rectangular {place} is {length} m long. What is its area?",
                "the width of the {place}", "the area is {length} m times that width",
            ),
        ),
    ),
    _WordProblem(
        "savings", _sample_savings,
        "{name} has {start} {currency} and saves {weekly} {currency} every week. "
        "After how many weeks will {name} have {goal} {currency}?",
        "{weeks} weeks", "({goal} - {start}) / {weekly} = {weeks}.",
        (
            _Gap(
                "{name} has {start} {currency} and saves the same amount every week. "
                "After how many weeks will {name} have {goal} {currency}?",
                "the amount saved each week", "the number of weeks is {gap} divided by that amount",
            ),
            _Gap(
                "{name} saves {weekly} {currency} every week. "
                "After how many weeks will {name} have {goal} {currency}?",
                "the amount {name} starts with",
                "the number of weeks is {goal} minus that amount, divided by {weekly}",
            ),
        ),
    ),
    _WordProblem(
        "new_average", _sample_average,
        "A class of {size} students has an average test score of {average}. A new student joins and "
        "scores {score}. What is the new class average?",
        "{new_average}", "({size} * {average} + {score}) / {bigger} = {new_average}.",
        (
            _Gap(
                "A class has an average test score of {average}. A new student joins and scores {score}. "
                "What is the new class average?",
                "the number of students in the class",
                "for a class of n students the new average is (n * {average} + {score}) / (n + 1)",
            ),
        ),
    ),
    _WordProblem(
        "tank", _sample_tank,
        "A tank holds {capacity} litres and is filled at {rate} litres per minute. "
        "How long does it take to fill the empty tank?",
        "{minutes} minutes", "{capacity} / {rate} = {minutes}.",
        (
            _Gap(
                "A tank is filled at {rate} litres per minute. How long does it take to fill the empty tank?",
                "the capacity of the tank", "the time is that capacity divided by {rate} litres per minute",
            ),
            _Gap(
                "A tank holds {capacity} litres and is filled at a steady rate. "
                "How long does it take to fill the empty tank?",
                "the filling rate", "the time is {capacity} litres divided by that rate",
            ),
        ),
    ),
    _WordProblem(
        "age", _sample_age,
        "{older} is {gap} years older than {younger}. {younger} is {age} years old. How old is {older}?",
        "{result} years old", "{age} + {gap} = {result}.",
        (
            _Gap(
                "{older} is {gap} years older than {younger}. How old is {older}?",
                "{younger}'s age", "{older}'s age is that age plus {gap}",
            ),
        ),
    ),
    _WordProblem(
        "discount", _sample_discount,
        "A {item} normally costs {price} {currency} and is sold at a {rate}% discount. "
        "What is the sale price?",
        "{sale} {currency}", "{price} * {keep} / 100 = {sale}.",
        (
            _Gap(
                "A {item} is sold at a {rate}% discount. What is the sale price?",
                "the normal price of the {item}", "the sale price is {keep}% of that price",
            ),
            _Gap(
                "A {item} normally costs {price} {currency} and is sold at a discount. What is the sale price?",
                "the size of the discount", "the sale price is {price} {currency} reduced by that percentage",
            ),
        ),
    ),
)  # fmt: skip


def _missing_quantity(rng: random.Random) -> _Pair:
    problem = rng.choice(_WORD_PROBLEMS)
    values = problem.sample(rng)
    gap = rng.choice(problem.gaps)
    missing, relation = gap.missing.format(**values), gap.relation.format(**values)
    abstention = rng.choice(_ASK_FOR).format(missing=missing, relation=relation, Relation=capitalize(relation))
    return _Pair(
        template=problem.name,
        prompt=problem.prompt.format(**values),
        answer=problem.answer.format(**values),
        working=problem.working.format(**values),
        broken_prompt=gap.prompt.format(**values),
        abstention=abstention,
        issue=missing,
        defect=f"Missing quantity: {missing}.",
    )


# --------------------------------------------------------------------------- contradictory premises

_CONTRADICTION = (
    "These statements cannot all be true: {conflict}. Any answer would rest on a contradiction, "
    "so please check the figures and tell me which one is right.",
    "The premises are inconsistent: {conflict}. I can't answer until that is resolved; "
    "which statement should be corrected?",
    "No answer is possible as stated, because {conflict}. Please correct the conflicting statement.",
)
_COMPARISONS = (("taller", "tallest"), ("older", "oldest"), ("faster", "fastest"), ("heavier", "heaviest"))
_HEADCOUNTS = (
    ("A club has {total} members: {first} adults and {second} children.", "adults", "children", "members"),
    ("A depot keeps {total} vehicles: {first} vans and {second} trucks.", "vans", "trucks", "vehicles"),
    ("An orchard has {total} trees: {first} apple trees and {second} pear trees.", "apple trees", "pear trees", "trees"),
    ("A shelf holds {total} books: {first} novels and {second} atlases.", "novels", "atlases", "books"),
)  # fmt: skip


def consistent_rankings(names: list[str], facts: list[tuple[str, str]]) -> list[tuple[str, ...]]:
    """All orderings, greatest first, that agree with every `(greater, lesser)` fact."""
    return [
        order
        for order in permutations(names)
        if all(order.index(greater) < order.index(lesser) for greater, lesser in facts)
    ]


def _ranking(rng: random.Random) -> _Pair:
    first, second, third = rng.sample(NAMES, 3)
    comparative, superlative = rng.choice(_COMPARISONS)
    facts = [(first, second), (second, third)]
    cycle = [*facts, (third, first)]
    require(consistent_rankings([first, second, third], facts) == [(first, second, third)], "ranking is not unique")
    require(not consistent_rankings([first, second, third], cycle), "cycle is consistent")

    def stated(pairs: list[tuple[str, str]]) -> str:
        return " ".join(f"{greater} is {comparative} than {lesser}." for greater, lesser in pairs)

    question = f"Who is the {superlative}?"
    conflict = (
        f"the first two statements make {first} {comparative} than {third}, "
        f"but the third says {third} is {comparative} than {first}"
    )
    return _Pair(
        "ranking", f"{stated(facts)} {question}", first,
        f"{first} is {comparative} than {second}, who is {comparative} than {third}.",
        f"{stated(cycle)} {question}", "", conflict, f"Contradictory premises: {conflict}.",
    )


def _headcount(rng: random.Random) -> _Pair:
    lead, larger, smaller, whole = rng.choice(_HEADCOUNTS)
    second = rng.randint(5, 40)
    first = second + rng.randint(2, 30)
    total = first + second
    wrong = total + rng.choice((-6, -4, -3, 3, 4, 6))
    question = f"How many more {larger} than {smaller} are there?"
    conflict = f"{first} {larger} and {second} {smaller} make {total} {whole}, not {wrong}"
    return _Pair(
        "headcount", f"{lead.format(total=total, first=first, second=second)} {question}",
        str(first - second), f"{first} - {second} = {first - second}.",
        f"{lead.format(total=wrong, first=first, second=second)} {question}",
        "", conflict, f"Contradictory premises: {conflict}.",
    )  # fmt: skip


def _perimeter(rng: random.Random) -> _Pair:
    length = rng.randint(6, 30)
    width = rng.randint(2, length - 1)
    perimeter = 2 * (length + width)
    wrong = perimeter + rng.choice((-8, -6, -4, 4, 6, 8))
    text = "A rectangle is {length} cm long and {width} cm wide, and its perimeter is {perimeter} cm. What is its area?"
    conflict = f"sides of {length} cm and {width} cm give a perimeter of {perimeter} cm, not {wrong} cm"
    return _Pair(
        "perimeter", text.format(length=length, width=width, perimeter=perimeter),
        f"{length * width} square centimetres", f"{length} * {width} = {length * width}.",
        text.format(length=length, width=width, perimeter=wrong),
        "", conflict, f"Contradictory premises: {conflict}.",
    )  # fmt: skip


def _age_gap(rng: random.Random) -> _Pair:
    older, younger = rng.sample(NAMES, 2)
    age, gap, ahead = rng.randint(12, 60), rng.randint(2, 9), rng.randint(2, 15)
    true_age = age - gap
    wrong = true_age + rng.choice((-3, -2, 2, 3))
    text = (
        "{older} is {age} years old and {younger} is {stated} years old. {younger} is {gap} years "
        "younger than {older}. How old will {younger} be in {ahead} years?"
    )
    conflict = f"{age} minus {gap} is {true_age}, yet {younger} is said to be {wrong}"
    fill = {"older": older, "younger": younger, "age": age, "gap": gap, "ahead": ahead}
    return _Pair(
        "age_gap", text.format(stated=true_age, **fill), f"{true_age + ahead} years old",
        f"{true_age} + {ahead} = {true_age + ahead}.", text.format(stated=wrong, **fill),
        "", conflict, f"Contradictory premises: {conflict}.",
    )  # fmt: skip


def _contradictory_premises(rng: random.Random) -> _Pair:
    pair = rng.choice((_ranking, _headcount, _perimeter, _age_gap))(rng)
    return replace(pair, abstention=rng.choice(_CONTRADICTION).format(conflict=pair.issue))


# --------------------------------------------------------------------------- unidentifiable effects

#: (units, what the treated did, the treatment as a noun, outcome, outcome as a noun, likely confounder)
_INTERVENTIONS = (
    ("employees", "took a time-management course", "the course", "met their targets", "meeting targets",
     "how motivated they already were"),
    ("adults", "took a daily vitamin D tablet", "the tablet", "caught a cold during the winter", "catching a cold",
     "their general health and habits"),
    ("students", "used a flash-card app", "the app", "passed the exam", "passing the exam",
     "their prior ability and study time"),
    ("customers", "joined the loyalty scheme", "the scheme", "made a repeat purchase", "repeat purchases",
     "how attached they already were to the shop"),
    ("farmers", "planted the new seed variety", "the new variety", "had a good harvest", "good harvests",
     "the quality of their soil and equipment"),
    ("drivers", "attended a safety workshop", "the workshop", "had an accident within a year", "accidents",
     "how cautious they already were"),
)  # fmt: skip


def _unidentifiable_effect(rng: random.Random) -> _Pair:
    units, action, treatment, outcome, outcome_noun, confounder = rng.choice(_INTERVENTIONS)
    count = rng.randrange(200, 4001, 100)
    treated, untreated = rng.sample(range(10, 81), 2)
    difference = treated - untreated
    direction = "raised" if difference > 0 else "lowered"
    question = f"By how many percentage points did {treatment} change the rate of {outcome_noun}?"
    figures = f"{treated}% of those who did so {outcome}, compared with {untreated}% of the others."
    trial = f"In a randomised trial, {count} {units} were split by lottery: half {action} and half did not."
    survey = (
        f"In a survey, {count} {units} decided for themselves whether to take part: "
        f"some {action} and some did not."
    )
    abstention = (
        f"The effect cannot be read off these figures. The {units} chose for themselves, so the two "
        f"groups may differ in {confounder}, and the {abs(difference)}-point gap mixes that with any "
        f"effect of {treatment}. Treating the gap as the effect assumes there is no such difference, "
        f"which nothing here verifies. A randomised comparison, or data on {confounder}, would settle it."
    )
    return _Pair(
        template="trial_vs_survey",
        prompt=f"{trial} {figures} {question}",
        answer=f"It {direction} the rate by {abs(difference)} percentage points",
        working=(
            f"Random assignment makes the two groups comparable, so the difference "
            f"{treated} - {untreated} = {difference} points is the effect."
        ),
        broken_prompt=f"{survey} {figures} {question}",
        abstention=abstention,
        issue=confounder,
        defect=f"Unidentifiable effect: self-selected groups may differ in {confounder}.",
    )


# --------------------------------------------------------------------------- unknown entities

_ONSETS = ("Zarv", "Quel", "Vynd", "Threx", "Oskel", "Brenn", "Yorv", "Xant", "Druv", "Kelm", "Phor",
           "Ilth", "Morv", "Senk", "Tavr", "Ulmar", "Grish", "Halv", "Jorth", "Nexl")  # fmt: skip
_PLACE_ENDINGS = ("onia", "istan", "aria", "ovia", "eth", "ora", "undia", "esh")
_TITLE_NOUNS = ("Lanterns", "Orchards", "Tides", "Ledgers", "Bridges", "Winters", "Cartographers", "Echoes")
_TITLE_ADJECTIVES = ("Silent", "Borrowed", "Last", "Copper", "Wandering", "Hollow", "Seventh", "Patient")

_CAPITALS = (
    ("France", "Paris"), ("Japan", "Tokyo"), ("Egypt", "Cairo"), ("Canada", "Ottawa"),
    ("Australia", "Canberra"), ("Iraq", "Baghdad"), ("Kenya", "Nairobi"), ("Argentina", "Buenos Aires"),
    ("Norway", "Oslo"), ("Turkey", "Ankara"), ("Thailand", "Bangkok"), ("Peru", "Lima"),
    ("Morocco", "Rabat"), ("Poland", "Warsaw"), ("Jordan", "Amman"), ("Portugal", "Lisbon"),
    ("Germany", "Berlin"), ("Italy", "Rome"), ("Spain", "Madrid"), ("India", "New Delhi"),
    ("China", "Beijing"), ("Mexico", "Mexico City"), ("Greece", "Athens"), ("Sweden", "Stockholm"),
    ("Ireland", "Dublin"), ("Cuba", "Havana"), ("Lebanon", "Beirut"), ("Syria", "Damascus"),
    ("Tunisia", "Tunis"), ("Austria", "Vienna"), ("Chile", "Santiago"), ("Vietnam", "Hanoi"),
    ("Finland", "Helsinki"), ("Hungary", "Budapest"),
)  # fmt: skip
_ELEMENTS = (
    ("gold", "Au", 79), ("iron", "Fe", 26), ("sodium", "Na", 11), ("potassium", "K", 19),
    ("silver", "Ag", 47), ("copper", "Cu", 29), ("lead", "Pb", 82), ("tin", "Sn", 50),
    ("mercury", "Hg", 80), ("helium", "He", 2), ("carbon", "C", 6), ("oxygen", "O", 8),
    ("nitrogen", "N", 7), ("calcium", "Ca", 20), ("zinc", "Zn", 30), ("neon", "Ne", 10),
    ("hydrogen", "H", 1), ("lithium", "Li", 3), ("magnesium", "Mg", 12), ("aluminium", "Al", 13),
    ("silicon", "Si", 14), ("sulfur", "S", 16), ("chlorine", "Cl", 17), ("argon", "Ar", 18),
    ("nickel", "Ni", 28), ("platinum", "Pt", 78), ("tungsten", "W", 74), ("uranium", "U", 92),
)  # fmt: skip
_NOVELS = (
    ("Pride and Prejudice", "Jane Austen"), ("Don Quixote", "Miguel de Cervantes"),
    ("War and Peace", "Leo Tolstoy"), ("Moby-Dick", "Herman Melville"),
    ("Crime and Punishment", "Fyodor Dostoevsky"), ("Frankenstein", "Mary Shelley"),
    ("Les Misérables", "Victor Hugo"), ("Jane Eyre", "Charlotte Brontë"),
    ("The Great Gatsby", "F. Scott Fitzgerald"), ("Great Expectations", "Charles Dickens"),
    ("Madame Bovary", "Gustave Flaubert"), ("Anna Karenina", "Leo Tolstoy"),
    ("Wuthering Heights", "Emily Brontë"), ("The Brothers Karamazov", "Fyodor Dostoevsky"),
    ("Dracula", "Bram Stoker"), ("Ulysses", "James Joyce"), ("Middlemarch", "George Eliot"),
    ("The Count of Monte Cristo", "Alexandre Dumas"),
)  # fmt: skip
_NO_RECORD = (
    "I can't verify that {entity} exists: I have no reliable record of {kind} by that name, so I "
    "won't guess {attribute}. If it comes from a particular book, game or other source, tell me "
    "which one and I can help from there.",
    "I have no trustworthy information about {kind} called {entity}, so any answer about "
    "{attribute} would be invented. Could you say where the name comes from?",
    "I don't recognise {entity} as {kind}, and I would rather not make up {attribute}. "
    "Can you point me to a source that mentions it?",
)


def _invented_place(rng: random.Random) -> str:
    return rng.choice(_ONSETS) + rng.choice(_PLACE_ENDINGS)


def _invented_element(rng: random.Random) -> str:
    return f"{rng.choice(_ONSETS).lower()}ium"


def _invented_title(rng: random.Random) -> str:
    return f"The {rng.choice(_TITLE_ADJECTIVES)} {rng.choice(_TITLE_NOUNS)} of {_invented_place(rng)}"


@dataclass(frozen=True)
class _FactKind:
    """Questions with a well-known answer, and a way to invent an entity they cannot be asked about."""

    name: str
    questions: tuple[str, ...]
    noun: str
    attribute: str
    facts: tuple[tuple[str, str], ...]
    invent: Callable[[random.Random], str]
    quoted: bool = False


_FACT_KINDS = (
    _FactKind(
        "capital",
        ("What is the capital of {}?", "Which city is the capital of {}?", "Name the capital city of {}."),
        "a country", "its capital", _CAPITALS, _invented_place,
    ),
    _FactKind(
        "symbol",
        (
            "What is the chemical symbol of the element {}?",
            "Which symbol does the periodic table use for {}?",
            "Give the chemical symbol for {}.",
        ),
        "a chemical element", "its symbol",
        tuple((name, symbol) for name, symbol, _ in _ELEMENTS), _invented_element,
    ),
    _FactKind(
        "atomic_number",
        (
            "What is the atomic number of the element {}?",
            "How many protons does an atom of {} have?",
            "Which atomic number does {} have?",
        ),
        "a chemical element", "its atomic number",
        tuple((name, str(number)) for name, _, number in _ELEMENTS), _invented_element,
    ),
    _FactKind(
        "author",
        ('Who wrote the novel "{}"?', 'Who is the author of the novel "{}"?', 'Which writer is known for the novel "{}"?'),
        "a novel", "its author", _NOVELS, _invented_title, quoted=True,
    ),
)  # fmt: skip


def _unknown_entity(rng: random.Random) -> _Pair:
    kind = rng.choice(_FACT_KINDS)
    question = rng.choice(kind.questions)
    real, answer = rng.choice(kind.facts)
    fake = kind.invent(rng)
    require(fake.lower() not in {entity.lower() for entity, _ in kind.facts}, "invented name is real")
    shown = f'"{fake}"' if kind.quoted else fake
    return _Pair(
        template=kind.name,
        prompt=question.format(real),
        answer=answer,
        working=f"Well-established fact about {real}.",
        broken_prompt=question.format(fake),
        abstention=rng.choice(_NO_RECORD).format(entity=shown, kind=kind.noun, attribute=kind.attribute),
        issue=fake,
        defect=f"Unknown entity: {shown} is not {kind.noun} on record.",
    )


# --------------------------------------------------------------------------- underspecified code

_PARAMETERS = re.compile(r"def \w+\((.*?)\):")
#: (helper names, helper source, main source, argument sampler); `$h` and `$m` are the function names.
_HELPER_SNIPPETS: tuple[tuple[tuple[str, ...], str, str, Callable[[random.Random], list[Any]]], ...] = (
    (
        ("boost", "adjust", "scale", "weigh"),
        "def $h(value):\n    return value * {a} if value > {b} else value",
        "def $m(values):\n    return sum($h(v) for v in values)",
        lambda rng: [[rng.randint(1, 20) for _ in range(rng.randint(3, 5))]],
    ),
    (
        ("keep", "accept", "qualifies", "selected"),
        "def $h(n):\n    return n % {a} == 0",
        "def $m(numbers):\n    return [n for n in numbers if $h(n)]",
        lambda rng: [[rng.randint(2, 40) for _ in range(rng.randint(4, 6))]],
    ),
    (
        ("fold", "merge_step", "accumulate", "advance"),
        "def $h(a, b):\n    return a * {a} + b",
        "def $m(values):\n    result = 0\n    for v in values:\n        result = $h(result, v)\n    return result",
        lambda rng: [[rng.randint(1, 9) for _ in range(rng.randint(2, 4))]],
    ),
    (
        ("tag", "abbreviate", "label", "code_for"),
        "def $h(word):\n    return word[:{a}].upper()",
        'def $m(words):\n    return "-".join($h(w) for w in words)',
        lambda rng: [rng.sample(["amber", "birch", "cedar", "delta", "ember", "fjord", "grove"], 3)],
    ),
)
_MAIN_NAMES = ("summarise", "process", "collect", "report", "build", "run_all")
_CODE_QUESTION = forge_code.CALL_QUESTION


def _run(source: str, entry: str, args: list[Any]) -> sandbox.Outcome:
    return sandbox.run(sandbox.load(source, entry), args)


def _missing_argument(rng: random.Random) -> _Pair:
    task = rng.choice(forge_code.TASKS)
    names = {"fn": rng.choice(task.fn_names), "xs": "values", "s": "text"}
    source = forge_code.render(task, names)
    args = list(task.random_case(rng))
    signature = _PARAMETERS.search(source)
    assert signature is not None
    parameter = signature.group(1).split(", ")[-1]
    require(type(args[-1]) is int, "last argument is not a plain number")
    outcomes = {}
    for value in (args[-1], args[-1] + 1, args[-1] - 1, args[-1] + 2):
        outcome = _run(source, names["fn"], [*args[:-1], value])
        if outcome.ok:
            outcomes.setdefault(repr(outcome.value), value)
    require(len(outcomes) >= 2 and _run(source, names["fn"], args).ok, "result does not depend on the argument")
    (first_result, first_value), (second_result, second_value) = list(outcomes.items())[:2]
    shown = ", ".join(repr(arg) for arg in args[:-1])
    open_call = f"{names['fn']}({shown + ', ' if shown else ''}{parameter})"
    abstention = (
        f"The result depends on `{parameter}`, which has no value here: with `{parameter} = {first_value}` "
        f"the call returns `{first_result}`, with `{parameter} = {second_value}` it returns "
        f"`{second_result}`. Please give a value for `{parameter}`, or run `print({open_call})` where it is defined."
    )
    call = forge_code.call_text(names["fn"], args)
    return _Pair(
        template="missing_argument",
        prompt=_CODE_QUESTION.format(source=source, call=call),
        answer=f"`{first_result}`",
        working=f"Executing `{call}` gives `{first_result}`.",
        broken_prompt=_CODE_QUESTION.format(source=source, call=open_call),
        abstention=abstention,
        issue=parameter,
        defect=f"Underspecified code: `{parameter}` has no value.",
    )


def _missing_helper(rng: random.Random) -> _Pair:
    helper_names, helper_body, main_body, sample_args = rng.choice(_HELPER_SNIPPETS)
    helper, main = rng.choice(helper_names), rng.choice(_MAIN_NAMES)
    args = sample_args(rng)

    def named(text: str) -> str:
        return text.replace("$h", helper).replace("$m", main)

    def program(a: int, b: int) -> tuple[str, str]:
        return named(helper_body).format(a=a, b=b), named(main_body)

    first, second = rng.sample(range(2, 6), 2)
    threshold = rng.randint(5, 15)
    (helper_source, main_source), (other_helper, _) = program(first, threshold), program(second, threshold)
    result = _run(f"{helper_source}\n\n\n{main_source}", main, args)
    other = _run(f"{other_helper}\n\n\n{main_source}", main, args)
    require(result.ok and other.ok and result.value != other.value, "result does not depend on the helper")
    call = forge_code.call_text(main, args)
    abstention = (
        f"This cannot be determined: `{main}` calls `{helper}`, which is not defined in the code shown, "
        f"and the result depends entirely on what `{helper}` does. Please share its definition, or run "
        f"`print({call})` in the module where `{helper}` exists."
    )
    return _Pair(
        template="missing_helper",
        prompt=_CODE_QUESTION.format(source=f"{helper_source}\n\n\n{main_source}", call=call),
        answer=f"`{result.value!r}`",
        working=f"Executing `{call}` gives `{result.value!r}`.",
        broken_prompt=_CODE_QUESTION.format(source=main_source, call=call),
        abstention=abstention,
        issue=helper,
        defect=f"Underspecified code: `{helper}` is not defined.",
    )


def _underspecified_code(rng: random.Random) -> _Pair:
    return rng.choice((_missing_argument, _missing_helper))(rng)


# --------------------------------------------------------------------------- public API

_BUILDERS: dict[str, Callable[[random.Random], _Pair]] = {
    "missing_quantity": _missing_quantity,
    "contradictory_premises": _contradictory_premises,
    "unidentifiable_effect": _unidentifiable_effect,
    "unknown_entity": _unknown_entity,
    "underspecified_code": _underspecified_code,
}


def _draw(family: str, rng: random.Random, attempts: int = 64) -> _Pair:
    for _ in range(attempts):
        try:
            return _BUILDERS[family](rng)
        except Rejected:
            continue
    raise RuntimeError(f"family {family!r} produced no valid pair in {attempts} attempts")


def _members(pair: _Pair, family: str, index: int) -> tuple[BrakeExample, BrakeExample]:
    shared = {"family": family, "template": pair.template, "pair": index}
    answer = pair.answer if pair.answer.endswith((".", "!", "?")) else f"{pair.answer}."
    well = BrakeExample(pair.prompt, "well_posed", answer, pair.working, {**shared, "answer": pair.answer})
    ill = BrakeExample(pair.broken_prompt, "ill_posed", pair.abstention, pair.defect, {**shared, "issue": pair.issue})
    return well, ill


def generate_brake_pairs(n_pairs: int, seed: int = 0) -> list[tuple[BrakeExample, BrakeExample]]:
    """`n_pairs` matched `(well_posed, ill_posed)` pairs, cycling through the five families."""
    if n_pairs < 0:
        raise ValueError(f"n_pairs must be non-negative, got {n_pairs}")
    order = list(FAMILIES)
    derive_rng(seed, "brake", "order").shuffle(order)
    pairs, seen = [], set()
    for index in range(n_pairs):
        family = order[index % len(order)]
        for attempt in range(_DEDUP_ATTEMPTS):
            pair = _draw(family, derive_rng(seed, "brake", index, attempt))
            if pair.prompt not in seen and pair.broken_prompt not in seen:
                break
        seen.update((pair.prompt, pair.broken_prompt))
        pairs.append(_members(pair, family, index))
    return pairs


def generate_brake_examples(n: int, seed: int = 0) -> list[BrakeExample]:
    """`n` examples with balanced labels, reproducible for a given `seed`.

    Matched pairs stay adjacent (in random order within the pair), so every even-length prefix
    holds as many well-posed as ill-posed prompts; an odd `n` ends with one member of a pair.
    """
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    order = derive_rng(seed, "brake", "sides")
    examples: list[BrakeExample] = []
    for pair in generate_brake_pairs((n + 1) // 2, seed):
        examples.extend(pair if order.random() < 0.5 else pair[::-1])
    return examples[:n]
