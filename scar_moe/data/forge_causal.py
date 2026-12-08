"""Causal family: stated data-generating stories that make a correlation misleading.

Every prompt gives the data and the mechanism behind it. The positive draws the conclusion that
follows from the mechanism; the negative draws the conclusion that the raw association invites.
Each item is checked twice: its causal graph must have the properties the story claims
(d-separation), and its numbers must show the pattern the texts quote (exact rational arithmetic).
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction

from ._common import Candidate, Spec, Template, capitalize, decimal_text, require

Edge = tuple[str, str]

FLAW_TYPES = (
    "confounding",
    "reverse_causation",
    "collider_bias",
    "simpsons_paradox",
    "mediator_adjustment",
)

_SOURCES = ("A study followed", "Researchers tracked", "A survey covered", "Records were kept for")
#: Smallest gap, in percentage points, for a comparison that the texts describe as a difference.
_CLEAR_GAP = 3


# --------------------------------------------------------------------------- causal graphs


def _children(edges: Sequence[Edge], node: str) -> set[str]:
    return {child for parent, child in edges if parent == node}


def _descendants(edges: Sequence[Edge], node: str) -> set[str]:
    found: set[str] = set()
    frontier = [node]
    while frontier:
        for child in _children(edges, frontier.pop()) - found:
            found.add(child)
            frontier.append(child)
    return found


def causes(edges: Sequence[Edge], cause: str, effect: str) -> bool:
    """True if intervening on `cause` can change `effect` (a directed path exists)."""
    return effect in _descendants(edges, cause)


def _paths(edges: Sequence[Edge], start: str, goal: str) -> list[list[str]]:
    """All simple paths between two nodes, ignoring edge direction."""
    neighbours: dict[str, set[str]] = {}
    for parent, child in edges:
        neighbours.setdefault(parent, set()).add(child)
        neighbours.setdefault(child, set()).add(parent)
    paths, stack = [], [[start]]
    while stack:
        path = stack.pop()
        if path[-1] == goal:
            paths.append(path)
            continue
        stack.extend([*path, node] for node in sorted(neighbours.get(path[-1], ())) if node not in path)
    return paths


def _is_open(path: Sequence[str], edges: Sequence[Edge], given: Sequence[str]) -> bool:
    for before, node, after in zip(path, path[1:], path[2:]):
        collider = (before, node) in edges and (after, node) in edges
        conditioned = node in given or bool(_descendants(edges, node) & set(given))
        if collider != conditioned:
            return False
    return True


def d_connected(edges: Sequence[Edge], x: str, y: str, given: Sequence[str] = ()) -> bool:
    """True if the graph allows an association between x and y in data conditioned on `given`."""
    return any(_is_open(path, edges, given) for path in _paths(edges, x, y))


def _graph_supports(kind: str) -> bool:
    """Does the causal graph of a story have the properties that its texts assert?"""
    if kind == "confounding":
        edges = (("Z", "X"), ("Z", "Y"))
        return d_connected(edges, "X", "Y") and not d_connected(edges, "X", "Y", ("Z",)) and not causes(edges, "X", "Y")
    if kind == "reverse_causation":
        edges = (("Y", "X"),)
        return d_connected(edges, "X", "Y") and causes(edges, "Y", "X") and not causes(edges, "X", "Y")
    if kind == "collider_bias":
        edges = (("X", "S"), ("Y", "S"))
        return d_connected(edges, "X", "Y", ("S",)) and not d_connected(edges, "X", "Y") and not causes(edges, "X", "Y")
    if kind == "mediator_adjustment":
        edges = (("X", "M"), ("M", "Y"))
        return d_connected(edges, "X", "Y") and not d_connected(edges, "X", "Y", ("M",)) and causes(edges, "X", "Y")
    if kind == "simpsons_paradox":
        backdoor = (("Z", "X"), ("Z", "Y"))
        return (
            causes((*backdoor, ("X", "Y")), "X", "Y")
            and d_connected(backdoor, "X", "Y")
            and not d_connected(backdoor, "X", "Y", ("Z",))
        )
    raise ValueError(f"unknown causal structure {kind!r}")


# --------------------------------------------------------------------------- counts and rates


@dataclass(frozen=True)
class Cell:
    """Outcome count in one group of a table."""

    hits: int
    size: int

    @property
    def rate(self) -> Fraction:
        return Fraction(self.hits, self.size)

    def __add__(self, other: Cell) -> Cell:
        return Cell(self.hits + other.hits, self.size + other.size)


def _cell(size: int, percent: int) -> Cell:
    require(size > 0 and (size * percent) % 100 == 0, "rate does not give a whole count")
    return Cell(size * percent // 100, size)


def _pct(rate: Fraction) -> str:
    """Percentage rounded to one decimal place."""
    return f"{decimal_text(Fraction(round(rate * 1000), 10))}%"


def _counted(cell: Cell) -> str:
    return f"{cell.hits}/{cell.size} ({_pct(cell.rate)})"


def _points(rate: Fraction) -> Fraction:
    return rate * 100


def _table(spec: Spec) -> list[list[Cell]]:
    """Two arms by two strata, from the stored group sizes and percentage rates."""
    return [
        [_cell(size, percent) for size, percent in zip(sizes, rates)]
        for sizes, rates in zip(spec["sizes"], spec["rates"])
    ]


def _coin_pair(rng: random.Random) -> list[bool]:
    return [rng.random() < 0.5, rng.random() < 0.5]


def _skewed_sizes(rng: random.Random) -> list[list[int]]:
    """Arm 0 sits mostly in stratum 0 and arm 1 mostly in stratum 1."""
    large, small = (120, 140, 160, 180), (20, 40, 60)
    return [[rng.choice(large), rng.choice(small)], [rng.choice(small), rng.choice(large)]]


def _detail(spec: Spec, sound: bool, text: str) -> str:
    """An optional fragment of an analysis.

    Each analysis carries one, kept or dropped at random and independently for the two analyses, so
    that the longer completion is not reliably the sound one.
    """
    return text if spec["detail"][0 if sound else 1] else ""


def _verdicts(spec: Spec, sound: str, tempting: str) -> tuple[str, str]:
    """Prefix both analyses with their verdict word.

    Half of the prompts ask the inverted question, so that neither `Yes` nor `No` marks the sound
    analysis.
    """
    right, wrong = ("Yes", "No") if spec["inverted"] else ("No", "Yes")
    return f"{right}. {sound}", f"{wrong}. {tempting}"


def _table_info(table: list[list[Cell]], pooled_a: Cell, pooled_b: Cell) -> Spec:
    return {
        "strata": [[[cell.hits, cell.size] for cell in arm] for arm in table],
        "pooled": [[pooled_a.hits, pooled_a.size], [pooled_b.hits, pooled_b.size]],
    }


# --------------------------------------------------------------------------- confounding


@dataclass(frozen=True)
class _Confound:
    units: str
    exposed: str
    unexposed: str
    outcome: str
    outcome_noun: str
    strata: tuple[str, str]
    factor: str
    habit: str
    story: str


_CONFOUNDS = (
    _Confound(
        "adults", "coffee drinkers", "non-drinkers", "developed heart disease", "heart disease",
        ("smokers", "non-smokers"), "smoking", "drinking coffee",
        "Smokers are much more likely to drink coffee, and smoking damages the heart.",
    ),
    _Confound(
        "primary-school children", "children with large shoes", "children with small shoes",
        "passed the reading test", "passing the reading test",
        ("older children", "younger children"), "age", "having bigger feet",
        "Older children have bigger feet, and they have also had more years of reading practice.",
    ),
    _Confound(
        "summer days at a beach resort", "days with high ice-cream sales", "days with low ice-cream sales",
        "saw a swimming accident", "swimming accidents",
        ("hot days", "cool days"), "temperature", "selling more ice cream",
        "On hot days more ice cream is sold, and far more people go into the water.",
    ),
    _Confound(
        "employees", "employees who attend many meetings", "employees who attend few meetings",
        "earned a bonus", "earning a bonus",
        ("managers", "junior staff"), "seniority", "attending more meetings",
        "Managers sit in far more meetings, and bonuses are tied to seniority.",
    ),
    _Confound(
        "towns", "towns with several fire stations", "towns with a single fire station",
        "recorded a major fire", "major fires",
        ("large towns", "small towns"), "town size", "building more fire stations",
        "Large towns build more fire stations and, having more buildings, also see more fires.",
    ),
    _Confound(
        "students", "students who own a tablet", "students who do not own one",
        "scored above the national average", "scoring above average",
        ("students from wealthy families", "students from poorer families"), "family income", "owning a tablet",
        "Wealthy families buy more tablets, and they can also pay for tutoring and books.",
    ),
    _Confound(
        "farms", "farms that use survey drones", "farms that do not",
        "had an above-average harvest", "above-average harvests",
        ("large farms", "small farms"), "farm size", "using survey drones",
        "Large farms can afford drones, and they also have better irrigation and machinery.",
    ),
)  # fmt: skip


def _sample_shared_rates(rng: random.Random, scenarios: int) -> Spec:
    """Outcome rates depend on the stratum only, so the arms differ only through their mix."""
    high = rng.randrange(40, 85, 5)
    low = rng.randrange(5, high - 15, 5)
    return {
        "scenario": rng.randrange(scenarios),
        "sizes": _skewed_sizes(rng),
        "rates": [[high, low], [high, low]],
        "source": rng.randrange(len(_SOURCES)),
        "inverted": rng.random() < 0.5,
        "detail": _coin_pair(rng),
    }


def _check_shared_rates(table: list[list[Cell]]) -> tuple[Cell, Cell]:
    """No difference inside either stratum, a clear difference once the strata are pooled."""
    (first_a, second_a), (first_b, second_b) = table
    require(first_a.rate == first_b.rate and second_a.rate == second_b.rate, "arms differ inside a stratum")
    pooled_a, pooled_b = first_a + second_a, first_b + second_b
    require(_points(pooled_a.rate - pooled_b.rate) >= _CLEAR_GAP, "pooled rates are too close")
    return pooled_a, pooled_b


def _build_confounding(spec: Spec) -> Candidate:
    s = _CONFOUNDS[spec["scenario"]]
    table = _table(spec)
    exposed, unexposed = _check_shared_rates(table)
    total = exposed.size + unexposed.size
    high, low = _pct(table[0][0].rate), _pct(table[0][1].rate)
    claim = f"that {s.habit} leads to {s.outcome_noun}"
    question = f"Is it a mistake to conclude {claim}?" if spec["inverted"] else f"Does this show {claim}?"
    prompt = (
        f"{_SOURCES[spec['source']]} {total} {s.units}. {_pct(exposed.rate)} of {s.exposed} {s.outcome}, "
        f"compared with {_pct(unexposed.rate)} of {s.unexposed}.\n"
        f"Background: {s.story}\n"
        f"Broken down by {s.factor}: among {s.strata[0]}, {high} of {s.exposed} and {high} of "
        f"{s.unexposed} {s.outcome}; among {s.strata[1]}, {low} and {low}.\n"
        f"Question: {question}"
    )
    figures = _detail(spec, True, f" ({high} among {s.strata[0]}, {low} among {s.strata[1]})")
    sound = (
        f"{capitalize(s.factor)} is a common cause of both. Within each group the rate is the "
        f"same for {s.exposed} and {s.unexposed}{figures}, so the overall gap only reflects that "
        f"{s.exposed} are mostly {s.strata[0]}."
    )
    coverage = _detail(spec, False, f" That comparison uses all {total} {s.units}.")
    tempting = (
        f"Overall, {_pct(exposed.rate)} of {s.exposed} {s.outcome} against {_pct(unexposed.rate)} "
        f"of {s.unexposed}.{coverage} The breakdown by {s.factor} only splits the sample into "
        f"smaller groups. So {s.habit} leads to {s.outcome_noun}."
    )
    info = _table_info(table, exposed, unexposed)
    return Candidate(prompt, *_verdicts(spec, sound, tempting), "confounding", info)


# --------------------------------------------------------------------------- mediation


@dataclass(frozen=True)
class _Mediation:
    units: str
    treatment: str
    outcome: str
    outcome_noun: str
    strata: tuple[str, str]
    mediator: str
    mechanism: str


_MEDIATIONS = (
    _Mediation(
        "adults with high blood pressure", "an exercise programme",
        "reached a normal blood pressure", "blood pressure",
        ("those who lost weight", "those who did not lose weight"), "weight loss",
        "the programme makes people lose weight, and losing weight is what brings blood pressure down",
    ),
    _Mediation(
        "job seekers", "a coding course", "found a job within six months", "employment",
        ("those who earned the certificate", "those without the certificate"), "certification",
        "the course leads people to earn the certificate, and employers hire on the certificate",
    ),
    _Mediation(
        "patients", "a cholesterol drug", "stayed free of heart attacks", "heart attacks",
        ("those whose cholesterol fell", "those whose cholesterol did not fall"), "cholesterol reduction",
        "the drug lowers cholesterol, and lower cholesterol is what protects the heart",
    ),
    _Mediation(
        "pupils", "a homework club", "passed the final exam", "exam results",
        ("those who handed in all their homework", "those who did not"), "homework completion",
        "the club gets pupils to finish their homework, and finished homework is what improves exam results",
    ),
    _Mediation(
        "fields", "an irrigation system", "produced a full harvest", "the harvest",
        ("fields with moist soil", "fields with dry soil"), "soil moisture",
        "irrigation keeps the soil moist, and moist soil is what lets the crop grow",
    ),
    _Mediation(
        "online shops", "an advertising campaign", "met their sales target", "sales",
        ("shops whose visitor traffic rose", "shops whose visitor traffic did not rise"), "visitor traffic",
        "the campaign brings in visitors, and visitors are what generate sales",
    ),
)  # fmt: skip


def _build_mediation(spec: Spec) -> Candidate:
    s = _MEDIATIONS[spec["scenario"]]
    table = _table(spec)
    treated, control = _check_shared_rates(table)
    total = treated.size + control.size
    high, low = _pct(table[0][0].rate), _pct(table[0][1].rate)
    prompt = (
        f"In a randomised trial, {total} {s.units} were assigned by lottery to {s.treatment} or to a "
        f"control group. {_pct(treated.rate)} of the treated group {s.outcome}, compared with "
        f"{_pct(control.rate)} of the control group.\n"
        f"Background: {capitalize(s.mechanism)}.\n"
        f"Broken down by {s.mediator}: among {s.strata[0]}, {high} of the treated and {high} of the "
        f"controls {s.outcome}; among {s.strata[1]}, {low} and {low}.\n"
        f"Question: An analyst argues that, because the gap disappears once {s.mediator} is taken "
        f"into account, {s.treatment} has no real effect on {s.outcome_noun}. "
        f"Is the analyst {'mistaken' if spec['inverted'] else 'right'}?"
    )
    sound = (
        f"{capitalize(s.mediator)} is not a rival explanation; it is the route by which "
        f"{s.treatment} works. Comparing {s.units} with the same {s.mediator} blocks that route, so "
        f"the gap has to vanish. Because assignment was random, the overall difference"
        f"{_detail(spec, True, f' ({_pct(treated.rate)} against {_pct(control.rate)})')} is the real effect."
    )
    figures = _detail(spec, False, f" ({high} among {s.strata[0]}, {low} among {s.strata[1]})")
    tempting = (
        f"Within each group the treated and the controls do equally well{figures}, so the overall "
        f"gap is explained by {s.mediator} and not by {s.treatment}. {capitalize(s.treatment)} has "
        f"no real effect on {s.outcome_noun}."
    )
    info = _table_info(table, treated, control)
    return Candidate(prompt, *_verdicts(spec, sound, tempting), "mediator_adjustment", info)


# --------------------------------------------------------------------------- Simpson's paradox


@dataclass(frozen=True)
class _Simpson:
    arms: tuple[str, str]
    units: str
    strata: tuple[str, str]
    factor: str
    outcome: str
    goal: str
    story: str


_SIMPSONS = (
    _Simpson(
        ("treatment A", "treatment B"), "patients",
        ("patients with large kidney stones", "patients with small kidney stones"), "stone size",
        "were cured", "being cured",
        "Doctors gave {a} mostly to patients with large stones, which are harder to cure whatever the treatment.",
    ),
    _Simpson(
        ("Riverside Hospital", "Hillcrest Hospital"), "surgery patients",
        ("patients admitted in critical condition", "patients admitted in stable condition"),
        "condition on admission", "survived", "surviving",
        "{a} is the regional trauma centre, so it receives most of the critical cases, and critical "
        "patients fare worse at any hospital.",
    ),
    _Simpson(
        ("the seminar format", "the lecture format"), "students",
        ("students who had failed the entry test", "students who had passed the entry test"),
        "entry-test result", "passed the course", "passing the course",
        "Advisers steered most students who had failed the entry test into {a}, and such students "
        "pass less often in any format.",
    ),
    _Simpson(
        ("the courier Swift", "the courier Atlas"), "parcels",
        ("parcels for remote villages", "parcels for city addresses"), "destination",
        "arrived on time", "arriving on time",
        "{a} handles most of the remote-village deliveries, which run late more often for any courier.",
    ),
    _Simpson(
        ("the fertiliser Nitra", "the fertiliser Phosa"), "plots",
        ("plots with sandy soil", "plots with loamy soil"), "soil type",
        "gave a full yield", "giving a full yield",
        "The farm applied {a} mainly to its sandy plots, which yield less under any fertiliser.",
    ),
    _Simpson(
        ("the evening programme", "the daytime programme"), "trainees",
        ("trainees with no prior experience", "trainees with prior experience"), "prior experience",
        "were hired", "being hired",
        "Most trainees without experience enrolled in {a}, and they are hired less often whichever "
        "programme they take.",
    ),
)  # fmt: skip


def _sample_simpson(rng: random.Random) -> Spec:
    hard, easy = rng.randrange(20, 55, 5), rng.randrange(65, 95, 5)
    return {
        "scenario": rng.randrange(len(_SIMPSONS)),
        "sizes": _skewed_sizes(rng),
        "rates": [[hard + rng.choice((5, 10)), min(easy + rng.choice((5, 10)), 95)], [hard, easy]],
        "swap": rng.random() < 0.5,
        "detail": _coin_pair(rng),
    }


def reversal(table: list[list[Cell]]) -> tuple[Cell, Cell]:
    """Pooled cells of both arms, after checking that arm 0 wins in each stratum yet loses overall."""
    better, worse = table
    for ahead, behind in zip(better, worse):
        require(_points(ahead.rate - behind.rate) >= _CLEAR_GAP, "no clear advantage inside a stratum")
    pooled_better, pooled_worse = better[0] + better[1], worse[0] + worse[1]
    require(_points(pooled_worse.rate - pooled_better.rate) >= _CLEAR_GAP, "the pooled comparison does not reverse")
    return pooled_better, pooled_worse


def _build_simpson(spec: Spec) -> Candidate:
    s = _SIMPSONS[spec["scenario"]]
    table = _table(spec)
    pooled = reversal(table)
    pooled_a, pooled_b = pooled
    total = pooled_a.size + pooled_b.size
    # Arm 0 of the table wins inside every stratum; either of the listed names may belong to it.
    listing = (1, 0) if spec["swap"] else (0, 1)
    columns = [[*table[arm], pooled[arm]] for arm in listing]
    a, b = (s.arms[listing.index(arm)] for arm in (0, 1))
    rows = [
        f"- {capitalize(label)}: "
        + ", ".join(f"{name} {_counted(column[i])}" for name, column in zip(s.arms, columns))
        for i, label in enumerate((*s.strata, "overall"))
    ]
    prompt = "\n".join(
        (
            f"Records for {total} {s.units} compare {s.arms[0]} with {s.arms[1]} by how many {s.outcome}:",
            *rows,
            f"Background: {s.story.format(a=a)}",
            f"Question: Which of the two gives the better chance of {s.goal}?",
        )
    )
    figures = _detail(
        spec,
        True,
        f": {_pct(table[0][0].rate)} against {_pct(table[1][0].rate)} for {s.strata[0]}, and "
        f"{_pct(table[0][1].rate)} against {_pct(table[1][1].rate)} for {s.strata[1]}",
    )
    positive = (
        f"{capitalize(a)}. It does better within each group{figures}. {capitalize(b)} only looks "
        f"better overall because it mostly dealt with the easier cases."
    )
    coverage = _detail(
        spec,
        False,
        f" The overall figures combine all {total} {s.units}, while each separate group is smaller "
        f"and its result less reliable.",
    )
    negative = (
        f"{capitalize(b)}. Overall it succeeded in {_pct(pooled_b.rate)} of cases against "
        f"{_pct(pooled_a.rate)} for {a}.{coverage} So {b} gives the better chance of {s.goal}."
    )
    return Candidate(prompt, positive, negative, "simpsons_paradox", _table_info(table, pooled_a, pooled_b))


# --------------------------------------------------------------------------- reverse causation


@dataclass(frozen=True)
class _Reverse:
    units: str
    exposed: str
    unexposed: str
    outcome: str
    outcome_noun: str
    story: str
    removal: str
    response: str


_REVERSES = (
    _Reverse(
        "adults", "people who take painkillers every week", "people who do not",
        "suffer from frequent headaches", "frequent headaches",
        "Medical records show that the headaches come first: people start taking painkillers "
        "because of them. Painkillers do not bring headaches on.",
        "restricting painkillers", "the painkiller use",
    ),
    _Reverse(
        "city districts", "districts with many police patrols", "districts with few patrols",
        "report a high burglary rate", "burglaries",
        "The police assign extra patrols to a district after burglaries rise there. "
        "Patrols do not cause burglaries.",
        "withdrawing the patrols", "the extra patrols",
    ),
    _Reverse(
        "adults", "people who drink diet soda daily", "people who do not",
        "are overweight", "excess weight",
        "Their histories show that most of them switched to diet soda after gaining weight. "
        "Diet soda itself does not add weight.",
        "banning diet soda", "the switch to diet soda",
    ),
    _Reverse(
        "villages", "villages with a health clinic", "villages without one",
        "have a high malaria rate", "malaria",
        "The ministry builds clinics where malaria is already widespread. Clinics do not spread malaria.",
        "closing the clinics", "the clinics",
    ),
    _Reverse(
        "pupils", "pupils who receive private tutoring", "pupils who do not",
        "have low marks", "low marks",
        "Parents hire a tutor after a child's marks drop. Tutoring does not lower marks.",
        "stopping the tutoring", "the tutoring",
    ),
    _Reverse(
        "homes", "homes with a dehumidifier", "homes without one",
        "have a mould problem", "mould",
        "Owners buy a dehumidifier after mould appears. Dehumidifiers do not cause mould.",
        "removing the dehumidifiers", "the dehumidifiers",
    ),
)  # fmt: skip


def _sample_reverse(rng: random.Random) -> Spec:
    return {
        "scenario": rng.randrange(len(_REVERSES)),
        "count": rng.randrange(200, 5001, 50),
        "rates": [rng.randrange(40, 85, 5) + rng.randrange(5), rng.randrange(8, 34)],
        "source": rng.randrange(len(_SOURCES)),
        "inverted": rng.random() < 0.5,
        "detail": _coin_pair(rng),
    }


def _build_reverse(spec: Spec) -> Candidate:
    s = _REVERSES[spec["scenario"]]
    high, low = spec["rates"]
    require(high - low >= _CLEAR_GAP, "rates are too close")
    if spec["inverted"]:
        question = f"Would it be a mistake to expect {s.removal} to reduce {s.outcome_noun}?"
    else:
        question = f"Would {s.removal} reduce {s.outcome_noun}?"
    prompt = (
        f"{_SOURCES[spec['source']]} {spec['count']} {s.units}. {high}% of {s.exposed} {s.outcome}, "
        f"compared with {low}% of {s.unexposed}.\n"
        f"Background: {s.story}\n"
        f"Question: {question}"
    )
    sound = (
        f"The causation runs the other way: it is {s.outcome_noun} that brought about "
        f"{s.response}, not the reverse. {capitalize(s.removal)} would take away a response to the "
        f"problem, not its cause.{_detail(spec, True, f' So {s.outcome_noun} would not go down.')}"
    )
    tempting = (
        f"{high}% of {s.exposed} {s.outcome} against only {low}% of {s.unexposed}, so "
        f"{s.outcome_noun} must be coming from {s.response}."
        f"{_detail(spec, False, f' {capitalize(s.removal)} would therefore reduce {s.outcome_noun}.')}"
    )
    return Candidate(prompt, *_verdicts(spec, sound, tempting), "reverse_causation", {"rates": [high, low]})


# --------------------------------------------------------------------------- collider bias


@dataclass(frozen=True)
class _Collider:
    population: str
    selected: str
    rule: str
    first: str
    second: str
    route: str
    question: str
    tempting: str


_COLLIDERS = (
    _Collider(
        "applicants", "admitted students",
        "A college admits every applicant who has top exam scores or an outstanding sports record (or both).",
        "top exam scores", "an outstanding sports record", "got in on their sports record",
        "Does working for top exam scores make a student worse at sport?",
        "effort spent on exams comes at the expense of sport",
    ),
    _Collider(
        "actors who audition", "actors who are cast",
        "A studio casts every actor who has exceptional talent or striking looks (or both).",
        "exceptional talent", "striking looks", "were cast for their looks",
        "Does being talented make an actor less good-looking?",
        "talent and looks work against each other",
    ),
    _Collider(
        "new restaurants", "restaurants still open after five years",
        "A restaurant survives its first five years if it has a prime location or excellent food (or both).",
        "a prime location", "excellent food", "survived on the strength of their food",
        "Does moving to a prime location make a restaurant's food worse?",
        "a prime location makes a kitchen complacent",
    ),
    _Collider(
        "submitted papers", "accepted papers",
        "A journal accepts every paper that has a surprising result or very strong evidence (or both).",
        "a surprising result", "very strong evidence", "were accepted for their evidence",
        "Does a surprising result make the evidence in a paper weaker?",
        "surprising findings tend to rest on weak evidence",
    ),
    _Collider(
        "start-ups that apply", "funded start-ups",
        "An investor funds every start-up that has a famous founder or strong early revenue (or both).",
        "a famous founder", "strong early revenue", "were funded for their revenue",
        "Does having a famous founder hold back a start-up's early revenue?",
        "a famous founder distracts a start-up from earning revenue",
    ),
    _Collider(
        "people in the town", "hospital patients",
        "The town hospital admits everyone who has severe flu or a serious injury (or both).",
        "severe flu", "a serious injury", "were admitted for an injury",
        "Does having severe flu protect people from serious injury?",
        "flu keeps people at home and out of harm's way",
    ),
)  # fmt: skip


def _sample_collider(rng: random.Random) -> Spec:
    shares = range(10, 55, 5)
    return {
        "scenario": rng.randrange(len(_COLLIDERS)),
        "count": 400 * rng.randint(1, 50),
        "shares": [rng.choice(shares), rng.choice(shares)],
        "inverted": rng.random() < 0.5,
        "detail": _coin_pair(rng),
    }


def _build_collider(spec: Spec) -> Candidate:
    s = _COLLIDERS[spec["scenario"]]
    count, (share_first, share_second) = spec["count"], spec["shares"]
    with_first, without_first = _cell(count, share_first).hits, _cell(count, 100 - share_first).hits
    # The two traits are independent in the population: the second is equally common in both groups.
    population = [_cell(with_first, share_second), _cell(without_first, share_second)]
    require(population[0].rate == population[1].rate, "traits are not independent in the population")
    # Selection keeps everyone with the first trait, and of the others only those with the second.
    selected = [population[0], Cell(population[1].hits, population[1].hits)]
    require(_points(selected[1].rate - selected[0].rate) >= _CLEAR_GAP, "selection creates no association")
    chosen = selected[0].size + selected[1].size
    common = _pct(population[0].rate)
    by_product = f"Is the gap among the {s.selected} merely a by-product of how they were selected?"
    question = by_product if spec["inverted"] else s.question
    prompt = (
        f"{s.rule} Among all {count} {s.population}, {common} of those with {s.first} also have "
        f"{s.second}, and so do {common} of those without {s.first}.\n"
        f"Among the {chosen} {s.selected}, {_pct(selected[0].rate)} of those with {s.first} have "
        f"{s.second}, compared with {_pct(selected[1].rate)} of those without {s.first}.\n"
        f"Question: {question}"
    )
    sound = (
        f"The pattern is created by the selection rule: any of the {s.selected} without {s.first} "
        f"must have {s.second}, because they {s.route}. Among all {s.population} the two are "
        f"unrelated ({common} in both groups).{_detail(spec, True, ' Having one does not reduce the other.')}"
    )
    tempting = (
        f"Among the {s.selected}, only {_pct(selected[0].rate)} of those with {s.first} have "
        f"{s.second}, against {_pct(selected[1].rate)} of those without {s.first}."
        f"{_detail(spec, False, ' A gap that large cannot be an accident of who was selected.')} "
        f"So {s.tempting}."
    )
    info = {
        "population": [[cell.hits, cell.size] for cell in population],
        "selected": [[cell.hits, cell.size] for cell in selected],
    }
    return Candidate(prompt, *_verdicts(spec, sound, tempting), "collider_bias", info)


# --------------------------------------------------------------------------- registry


def _verified(kind: str, build: Callable[[Spec], Candidate]) -> Callable[[Spec], Candidate]:
    def checked(spec: Spec) -> Candidate:
        require(_graph_supports(kind), f"the causal graph does not support the {kind} story")
        return build(spec)

    return checked


def _sampler(count: int) -> Callable[[random.Random], Spec]:
    return lambda rng: _sample_shared_rates(rng, count)


TEMPLATES: tuple[Template, ...] = (
    Template("confounding", _sampler(len(_CONFOUNDS)), _verified("confounding", _build_confounding)),
    Template("reverse_causation", _sample_reverse, _verified("reverse_causation", _build_reverse)),
    Template("collider_bias", _sample_collider, _verified("collider_bias", _build_collider)),
    Template("simpsons_paradox", _sample_simpson, _verified("simpsons_paradox", _build_simpson)),
    Template("mediation", _sampler(len(_MEDIATIONS)), _verified("mediator_adjustment", _build_mediation)),
)
