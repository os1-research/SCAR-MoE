"""Small shared word banks for the synthetic generators."""

from __future__ import annotations

NAMES: tuple[str, ...] = (
    "Sara", "Omar", "Lina", "Ali", "Noor", "Hassan", "Maya", "Yusuf", "Zainab", "Karim",
    "Layla", "Tariq", "Huda", "Sami", "Dina", "Amir", "Rana", "Idris", "Salma", "Nabil",
    "Emma", "Lucas", "Mia", "Noah", "Ava", "Ethan", "Chloe", "Leo", "Sofia", "Daniel",
    "Priya", "Ravi", "Mei", "Kenji", "Elena", "Marco", "Ingrid", "Tomas", "Aisha", "Kofi",
)  # fmt: skip

CURRENCIES: tuple[str, ...] = ("dollars", "euros", "dinars", "pounds")

PRICED_ITEMS: tuple[str, ...] = (
    "jacket", "bicycle", "phone", "laptop", "desk", "camera", "guitar", "sofa", "printer",
    "watch", "tent", "microwave", "carpet", "drill", "telescope", "keyboard",
)  # fmt: skip

#: Countable goods as (singular, plural), for prices, counts and shares.
GOODS: tuple[tuple[str, str], ...] = (
    ("notebook", "notebooks"), ("pen", "pens"), ("ticket", "tickets"), ("mug", "mugs"),
    ("candle", "candles"), ("battery", "batteries"), ("towel", "towels"), ("brick", "bricks"),
    ("bottle", "bottles"), ("poster", "posters"), ("lamp", "lamps"), ("cable", "cables"),
    ("marble", "marbles"), ("sticker", "stickers"), ("coin", "coins"), ("stamp", "stamps"),
)  # fmt: skip

#: Neutral groups of people (plural nouns) for syllogisms: no pair implies or excludes another.
GROUPS: tuple[str, ...] = (
    "architects", "cyclists", "gardeners", "poets", "pilots", "painters", "chess players",
    "bakers", "swimmers", "violinists", "translators", "beekeepers", "sailors", "runners",
    "collectors", "dancers", "climbers", "novelists", "carpenters", "volunteers", "anglers",
    "drummers", "tutors", "weavers", "surfers", "potters", "singers", "hikers", "jugglers",
    "astronomers", "divers", "editors", "farmers", "goalkeepers", "inventors", "knitters",
    "librarians", "mechanics", "nurses", "photographers",
)  # fmt: skip

#: Independent state clauses as (affirmative, negative), for conditional arguments.
CLAUSES: tuple[tuple[str, str], ...] = (
    ("the pump is running", "the pump is not running"),
    ("the valve is open", "the valve is not open"),
    ("the alarm is armed", "the alarm is not armed"),
    ("the server is online", "the server is not online"),
    ("the gate is locked", "the gate is not locked"),
    ("the tank is full", "the tank is not full"),
    ("the heater is on", "the heater is not on"),
    ("the bridge is closed", "the bridge is not closed"),
    ("the backup has finished", "the backup has not finished"),
    ("the light is green", "the light is not green"),
    ("the fan is spinning", "the fan is not spinning"),
    ("the door is sealed", "the door is not sealed"),
    ("the sensor is active", "the sensor is not active"),
    ("the queue is empty", "the queue is not empty"),
    ("the battery is charged", "the battery is not charged"),
    ("the filter is clean", "the filter is not clean"),
    ("the printer is jammed", "the printer is not jammed"),
    ("the road is icy", "the road is not icy"),
    ("the shop is open", "the shop is not open"),
    ("the river is rising", "the river is not rising"),
    ("the engine is warm", "the engine is not warm"),
    ("the window is shut", "the window is not shut"),
    ("the signal is strong", "the signal is not strong"),
    ("the lift is working", "the lift is not working"),
    ("the report is signed", "the report is not signed"),
    ("the oven is hot", "the oven is not hot"),
    ("the train is late", "the train is not late"),
    ("the field is flooded", "the field is not flooded"),
    ("the cache is warm", "the cache is not warm"),
    ("the meeting has started", "the meeting has not started"),
)
