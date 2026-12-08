"""Offline text pieces for the calibration shards: endless, seed-deterministic streams per sub-domain."""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator, Mapping, Sequence
from fractions import Fraction

from . import forge_code, forge_logic, forge_math
from ._common import Template, decimal_text, draw
from ._lexicon import NAMES
from ._seed_texts import (
    CHAT_SCENARIOS,
    GENERAL_CARDS,
    IRAQI_CLOSINGS,
    IRAQI_MARKET_CLOSINGS,
    IRAQI_MARKET_EXCHANGES,
    IRAQI_MARKET_OPENINGS,
    IRAQI_MARKET_SPEAKERS,
    IRAQI_NAMES,
    IRAQI_OPENINGS,
    IRAQI_TOPICS,
    ISOTOPES,
    SCIENCE_CARDS,
)

Pieces = Callable[[random.Random], Iterator[str]]


def _worked_examples(templates: Sequence[Template]) -> Pieces:
    """Forge items rendered as a task followed by its correct completion."""

    def pieces(rng: random.Random) -> Iterator[str]:
        while True:
            _, _, candidate = draw(templates, rng)
            yield f"{candidate.prompt}\n{candidate.positive}"

    return pieces


# --------------------------------------------------------------------------- science


def _ohm(rng: random.Random) -> str:
    resistance, current = rng.choice((2, 4, 5, 8, 10, 20, 25, 40, 50)), Fraction(rng.randint(1, 8), 2)
    voltage = decimal_text(resistance * current)
    return (
        f"For example, a {resistance}-ohm resistor connected to a {voltage}-volt supply carries a "
        f"current of {voltage} / {resistance} = {decimal_text(current)} amperes."
    )


def _second_law(rng: random.Random) -> str:
    mass, acceleration = rng.randint(2, 50), Fraction(rng.randint(1, 10), 2)
    force = decimal_text(mass * acceleration)
    return (
        f"For example, a net force of {force} newtons on a {mass}-kilogram trolley produces an "
        f"acceleration of {force} / {mass} = {decimal_text(acceleration)} metres per second squared."
    )


def _kinetic(rng: random.Random) -> str:
    mass, speed = 2 * rng.randint(1, 30), rng.randint(2, 30)
    return (
        f"For example, a {mass}-kilogram object moving at {speed} metres per second has a kinetic "
        f"energy of 0.5 * {mass} * {speed}^2 = {mass * speed * speed // 2} joules."
    )


def _wave_speed(rng: random.Random) -> str:
    frequency, wavelength = rng.choice((50, 100, 200, 250, 400, 500, 1000)), Fraction(rng.randint(1, 16), 4)
    return (
        f"For example, a wave with a frequency of {frequency} hertz and a wavelength of "
        f"{decimal_text(wavelength)} metres travels at {frequency} * {decimal_text(wavelength)} = "
        f"{decimal_text(frequency * wavelength)} metres per second."
    )


def _boyle(rng: random.Random) -> str:
    pressure, final_volume, factor = rng.choice((100, 120, 150, 200)), rng.randint(1, 6), rng.randint(2, 4)
    volume = final_volume * factor
    return (
        f"For example, if a gas at {pressure} kilopascals is compressed from {volume} litres to "
        f"{final_volume} litres at constant temperature, its pressure rises to "
        f"{pressure} * {volume} / {final_volume} = {pressure * factor} kilopascals."
    )


def _heating(rng: random.Random) -> str:
    mass, rise = rng.randint(2, 20), rng.randrange(5, 65, 5)
    return (
        f"For example, warming {mass} kilograms of water by {rise} degrees Celsius takes about "
        f"{mass} * 4.2 * {rise} = {decimal_text(Fraction(42 * mass * rise, 10))} kilojoules."
    )


def _ph(rng: random.Random) -> str:
    value = rng.choice([n for n in range(1, 14) if n != 7])
    return (
        f"For example, a solution with a hydrogen-ion concentration of 10^-{value} moles per litre "
        f"has a pH of {value}, which makes it {'acidic' if value < 7 else 'basic'}."
    )


def _isotope(rng: random.Random) -> str:
    element, protons, masses = rng.choice(ISOTOPES)
    mass = rng.choice(masses)
    return (
        f"For example, every atom of {element} has {protons} protons, so the isotope {element}-{mass} "
        f"has {mass} - {protons} = {mass - protons} neutrons."
    )


def _energy_pyramid(rng: random.Random) -> str:
    captured = 1000 * rng.randint(2, 90)
    return (
        f"For example, if the producers capture {captured} kilojoules, only about {captured // 10} "
        f"kilojoules reach the herbivores and about {captured // 100} the carnivores that eat them."
    )


def _base_pairs(rng: random.Random) -> str:
    adenine = rng.randint(15, 35)
    return (
        f"For example, if {adenine} percent of the bases in a sample are adenine, then {adenine} percent "
        f"are thymine, and guanine and cytosine make up {50 - adenine} percent each."
    )


def _half_life(rng: random.Random) -> str:
    periods, remaining = rng.randint(2, 5), rng.randint(1, 12)
    return (
        f"For example, after {periods} half-lives only 1/{2**periods} of a radioactive sample is left, "
        f"so {remaining * 2**periods} grams decay to {remaining} grams."
    )


#: Worked numerical examples that can follow a science paragraph.
_EXAMPLES: Mapping[str, tuple[Callable[[random.Random], str], ...]] = {
    "electricity": (_ohm,),
    "forces": (_second_law,),
    "energy": (_kinetic,),
    "waves": (_wave_speed,),
    "gases": (_boyle,),
    "heat": (_heating,),
    "acids": (_ph,),
    "atoms": (_isotope, _half_life),
    "ecosystems": (_energy_pyramid,),
    "dna": (_base_pairs,),
}


def _paragraph(sentences: Sequence[str], rng: random.Random) -> list[str]:
    """The opening sentence plus a random selection of the others, in their original order."""
    kept = sorted(rng.sample(range(1, len(sentences)), rng.randint(2, len(sentences) - 1)))
    return [sentences[0], *(sentences[index] for index in kept)]


def _card_pieces(
    cards: Mapping[str, Sequence[str]],
    examples: Mapping[str, Sequence[Callable[[random.Random], str]]],
) -> Pieces:
    """Two paragraphs on different topics, each optionally closed by a worked example."""

    def pieces(rng: random.Random) -> Iterator[str]:
        topics = list(cards)
        while True:
            paragraphs = []
            for topic in rng.sample(topics, 2):
                sentences = _paragraph(cards[topic], rng)
                if topic in examples and rng.random() < 0.8:
                    sentences.append(rng.choice(examples[topic])(rng))
                paragraphs.append(" ".join(sentences))
            yield "\n".join(paragraphs)

    return pieces


# --------------------------------------------------------------------------- conversation


def _transcript(speakers: Sequence[str], lines: Sequence[str]) -> str:
    """Lines attributed to the two speakers in turn, starting with the first."""
    return "\n".join(f"{speakers[index % 2]}: {line}" for index, line in enumerate(lines))


def _english_dialogues(rng: random.Random) -> Iterator[str]:
    while True:
        scenario = rng.choice(CHAT_SCENARIOS)
        first, second = rng.sample(NAMES, 2)
        fill = {name: rng.choice(options) for name, options in scenario.slots.items()}
        fill.update(a=first, b=second)
        speakers = [label.format(**fill) for label in scenario.speakers]
        yield _transcript(speakers, [turn.format(**fill) for turn in scenario.turns])


def _friends_dialogue(rng: random.Random) -> str:
    """Two friends chatting: the conversation passes back and forth across a few subjects."""
    subjects = rng.sample(sorted(IRAQI_TOPICS), rng.randint(2, 4))
    exchanges = [
        rng.choice(IRAQI_OPENINGS),
        *(rng.choice(IRAQI_TOPICS[subject]) for subject in subjects),
        rng.choice(IRAQI_CLOSINGS),
    ]
    return _transcript(rng.sample(IRAQI_NAMES, 2), [line for exchange in exchanges for line in exchange])


def _market_dialogue(rng: random.Random) -> str:
    exchanges = [
        rng.choice(IRAQI_MARKET_OPENINGS),
        *rng.sample(IRAQI_MARKET_EXCHANGES, rng.randint(2, 4)),
        rng.choice(IRAQI_MARKET_CLOSINGS),
    ]
    return "\n".join(_transcript(IRAQI_MARKET_SPEAKERS, exchange) for exchange in exchanges)


def _iraqi_dialogues(rng: random.Random) -> Iterator[str]:
    while True:
        yield _market_dialogue(rng) if rng.random() < 0.25 else _friends_dialogue(rng)


PIECES: dict[str, Pieces] = {
    "math": _worked_examples(forge_math.TEMPLATES),
    "logic": _worked_examples(forge_logic.TEMPLATES),
    "code": _worked_examples(forge_code.TEMPLATES),
    "science": _card_pieces(SCIENCE_CARDS, _EXAMPLES),
    "chat_english": _english_dialogues,
    "chat_iraqi": _iraqi_dialogues,
    "general": _card_pieces(GENERAL_CARDS, {}),
}
