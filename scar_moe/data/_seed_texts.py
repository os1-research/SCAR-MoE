"""Hand-written seed material for the offline calibration texts (pure data, no logic)."""

from __future__ import annotations

from typing import NamedTuple

#: topic -> sentences in a sensible reading order; the first one introduces the topic.
SCIENCE_CARDS: dict[str, tuple[str, ...]] = {
    "photosynthesis": (
        "Photosynthesis is the process by which plants, algae and some bacteria turn light energy into chemical energy.",
        "It takes place in chloroplasts, where the pigment chlorophyll absorbs mainly red and blue light.",
        "Carbon dioxide and water are converted into glucose, and oxygen is released as a by-product.",
        "The light-dependent reactions produce ATP and NADPH, which then power the Calvin cycle.",
        "Almost all the oxygen in the atmosphere comes from this process.",
    ),
    "cells": (
        "The cell is the basic unit of life.",
        "Eukaryotic cells keep their DNA inside a nucleus, whereas bacteria and archaea have no nucleus.",
        "Mitochondria release energy from nutrients in the form of ATP.",
        "The cell membrane is a double layer of lipids that controls what enters and leaves.",
        "Ribosomes read messenger RNA and assemble proteins from amino acids.",
    ),
    "dna": (
        "DNA stores genetic information in the order of four bases: adenine, thymine, guanine and cytosine.",
        "Its two strands wind around each other in a double helix, with adenine pairing with thymine and guanine with cytosine.",
        "Before a cell divides, each strand serves as a template for a new partner strand.",
        "A gene is a stretch of DNA that carries the instructions for a protein or a functional RNA.",
        "Changes in the sequence, called mutations, are the raw material of evolution.",
    ),
    "evolution": (
        "Natural selection acts on heritable variation within a population.",
        "Individuals whose traits suit their environment tend to leave more offspring.",
        "Over many generations, favourable traits become more common.",
        "Fossils, comparative anatomy and DNA sequences all point to common ancestry.",
        "Charles Darwin and Alfred Russel Wallace arrived at the idea independently and presented it together in 1858.",
    ),
    "enzymes": (
        "Enzymes are proteins that speed up chemical reactions in living things.",
        "They lower the activation energy of a reaction without being used up.",
        "Each enzyme fits particular substrates at its active site.",
        "Temperature and pH affect how fast an enzyme works, and extreme values can denature it.",
        "Digestive enzymes such as amylase and pepsin break food into smaller molecules.",
    ),
    "immunity": (
        "The immune system defends the body against bacteria, viruses and other pathogens.",
        "White blood cells called phagocytes engulf invaders.",
        "Lymphocytes make antibodies that bind to specific antigens.",
        "Memory cells allow a faster response when the same pathogen returns, which is the basis of vaccination.",
        "Fever is one of the body's responses to infection.",
    ),
    "ecosystems": (
        "An ecosystem consists of living organisms together with their physical surroundings.",
        "Energy enters most ecosystems as sunlight captured by producers.",
        "Only about a tenth of the energy at one trophic level is passed on to the next.",
        "Decomposers return nutrients to the soil.",
        "Removing a single species can disturb the whole food web.",
    ),
    "atoms": (
        "An atom consists of a dense nucleus of protons and neutrons surrounded by electrons.",
        "The number of protons, the atomic number, determines which element the atom is.",
        "Atoms of the same element with different numbers of neutrons are called isotopes.",
        "Electrons occupy energy levels, and the outermost ones govern chemical behaviour.",
        "Almost all of an atom's mass is in its nucleus, although the nucleus is tiny compared with the atom.",
    ),
    "periodic_table": (
        "The periodic table arranges the elements in order of increasing atomic number.",
        "Elements in the same column, or group, have similar chemical properties.",
        "Dmitri Mendeleev published an early version in 1869 and predicted elements that were then unknown.",
        "Metals lie on the left and in the centre, non-metals on the right.",
        "The noble gases in the last group are very unreactive.",
    ),
    "bonds": (
        "Atoms bond by sharing or transferring electrons.",
        "In an ionic bond, one atom gives up electrons to another, and the resulting ions attract each other.",
        "In a covalent bond, atoms share pairs of electrons.",
        "Water molecules attract one another through hydrogen bonds, which explains water's high boiling point.",
        "Metals conduct electricity because their outer electrons move freely.",
    ),
    "acids": (
        "Acids release hydrogen ions in water, and bases accept them.",
        "The pH scale runs from 0 to 14, with 7 being neutral.",
        "Each step on the pH scale corresponds to a tenfold change in hydrogen-ion concentration.",
        "An acid and a base neutralise each other, producing a salt and water.",
        "Indicators such as litmus change colour with pH.",
    ),
    "forces": (
        "An object keeps its state of rest or uniform motion unless a net force acts on it.",
        "The acceleration of an object is proportional to the net force and inversely proportional to its mass.",
        "Every force is matched by an equal and opposite force on another object.",
        "Friction opposes the relative motion of surfaces in contact.",
        "Near the Earth's surface, falling objects accelerate at about 9.8 metres per second squared.",
    ),
    "energy": (
        "Energy can change form but is never created or destroyed.",
        "A moving object has kinetic energy, which grows with the square of its speed.",
        "An object lifted against gravity gains gravitational potential energy.",
        "Power is the rate at which energy is transferred, measured in watts.",
        "In every real machine some energy is dissipated as heat.",
    ),
    "electricity": (
        "An electric current is a flow of charge, measured in amperes.",
        "Voltage is the energy transferred per unit of charge.",
        "Resistance, measured in ohms, opposes the current.",
        "For many conductors the current is proportional to the voltage, a relationship known as Ohm's law.",
        "In a series circuit the same current flows through every component.",
    ),
    "waves": (
        "A wave carries energy from one place to another without carrying matter with it.",
        "The speed of a wave equals its frequency multiplied by its wavelength.",
        "Sound is a longitudinal wave and needs a medium, so it cannot travel through a vacuum.",
        "Light is an electromagnetic wave and travels through empty space at about 300,000 kilometres per second.",
        "When a wave passes from one medium into another it changes speed and may bend, which is called refraction.",
    ),
    "heat": (
        "Temperature measures the average kinetic energy of the particles in a substance.",
        "Heat flows spontaneously from hotter objects to colder ones.",
        "Heat is transferred by conduction, convection and radiation.",
        "Water has a high specific heat capacity, so it warms and cools slowly.",
        "At absolute zero, minus 273.15 degrees Celsius, particles have their minimum possible energy.",
    ),
    "gases": (
        "The particles of a gas move rapidly and fill any container.",
        "At constant temperature, the pressure of a fixed amount of gas is inversely proportional to its volume.",
        "Heating a gas at constant pressure makes it expand.",
        "Gas pressure results from particles colliding with the walls of the container.",
        "Air is about 78 percent nitrogen and 21 percent oxygen.",
    ),
    "tectonics": (
        "The Earth's outer shell is broken into large plates that move a few centimetres each year.",
        "Earthquakes and volcanoes are concentrated along plate boundaries.",
        "Where plates pull apart, new crust forms at mid-ocean ridges.",
        "Where one plate slides beneath another, deep trenches and mountain ranges form.",
        "The Himalayas rose where the Indian plate collided with the Eurasian plate.",
    ),
    "water_cycle": (
        "Water moves continually between the oceans, the atmosphere and the land.",
        "Heat from the Sun evaporates water from seas, lakes and soil.",
        "As moist air rises and cools, water vapour condenses into clouds.",
        "Precipitation returns water to the surface as rain or snow.",
        "Rivers and groundwater carry it back towards the sea.",
    ),
    "seasons": (
        "The seasons are caused by the tilt of the Earth's axis, about 23.5 degrees, not by its distance from the Sun.",
        "When the northern hemisphere is tilted towards the Sun, it receives more direct sunlight and has summer.",
        "The Earth takes about 365.25 days to orbit the Sun, which is why leap years are needed.",
        "At the equinoxes, day and night are nearly equal everywhere.",
        "The Moon's gravity is the main cause of ocean tides.",
    ),
    "stars": (
        "A star shines because nuclear fusion in its core turns hydrogen into helium.",
        "The Sun is a medium-sized star about 150 million kilometres from the Earth.",
        "Light from the Sun takes roughly eight minutes to reach us.",
        "Massive stars end their lives in supernova explosions, which scatter heavy elements into space.",
        "A light-year is the distance light travels in one year, about 9.46 trillion kilometres.",
    ),
    "magnetism": (
        "Every magnet has a north and a south pole; like poles repel and unlike poles attract.",
        "A current in a wire produces a magnetic field around it.",
        "Moving a magnet near a coil induces a voltage, the principle behind generators.",
        "The Earth behaves like a giant magnet, which is why a compass needle points north.",
        "Iron, nickel and cobalt are strongly attracted to magnets.",
    ),
}

#: (element, atomic number, mass numbers of well-known isotopes)
ISOTOPES: tuple[tuple[str, int, tuple[int, ...]], ...] = (
    ("hydrogen", 1, (2, 3)),
    ("carbon", 6, (12, 13, 14)),
    ("oxygen", 8, (16, 18)),
    ("sodium", 11, (23,)),
    ("chlorine", 17, (35, 37)),
    ("potassium", 19, (39, 40)),
    ("iron", 26, (54, 56)),
    ("uranium", 92, (235, 238)),
)

GENERAL_CARDS: dict[str, tuple[str, ...]] = {
    "nile": (
        "The Nile flows north through north-eastern Africa and empties into the Mediterranean Sea.",
        "At roughly 6,650 kilometres it is one of the longest rivers in the world.",
        "Its two main tributaries, the White Nile and the Blue Nile, meet at Khartoum.",
        "Ancient Egyptian farming depended on the river's yearly flood.",
        "The Aswan High Dam, completed in 1970, now regulates its flow.",
    ),
    "printing": (
        "Johannes Gutenberg introduced printing with movable metal type in Mainz around 1450.",
        "His Bible, printed in the 1450s, was the first major book produced this way in Europe.",
        "Movable type had been used earlier in China and Korea.",
        "Printing made books far cheaper and helped literacy to spread.",
        "Within fifty years, presses were operating in hundreds of European towns.",
    ),
    "silk_road": (
        "The Silk Road was a network of trade routes linking China with the Mediterranean world.",
        "Caravans carried silk, spices, glass and paper across deserts and mountain passes.",
        "Ideas, religions and technologies travelled along the same routes.",
        "Cities such as Samarkand and Bukhara grew rich as trading posts.",
        "The name was coined by the German geographer Ferdinand von Richthofen in the nineteenth century.",
    ),
    "coffee": (
        "The coffee plant is native to the highlands of Ethiopia.",
        "By the fifteenth century coffee was being grown and drunk in Yemen.",
        "Coffeehouses spread through the Ottoman Empire and reached Europe in the seventeenth century.",
        "The two main cultivated species are arabica and robusta.",
        "Brazil is the world's largest producer.",
    ),
    "bicycle": (
        "An early ancestor of the bicycle, the draisine, was built by Karl Drais in 1817 and had no pedals.",
        "The safety bicycle of the 1880s introduced two wheels of equal size and a chain drive.",
        "John Boyd Dunlop's pneumatic tyre of 1888 made riding far more comfortable.",
        "Bicycles gave many people affordable personal transport for the first time.",
        "A cyclist uses less energy per kilometre than a walker.",
    ),
    "chess": (
        "Chess developed from chaturanga, a game played in India around the sixth century.",
        "It spread through Persia to the Arab world and from there to Europe.",
        "The modern moves of the queen and the bishop were adopted in the late fifteenth century.",
        "Wilhelm Steinitz became the first official world champion in 1886.",
        "A game ends in checkmate when the king is attacked and cannot escape.",
    ),
    "paper": (
        "Paper was invented in China; tradition credits the court official Cai Lun with improving it in 105 CE.",
        "It was made by pulping plant fibres, spreading them on a screen and letting the sheet dry.",
        "Papermaking reached Samarkand and Baghdad in the eighth century.",
        "It arrived in Europe through Islamic Spain by the twelfth century.",
        "Cheap paper was a precondition for the success of printing.",
    ),
    "mesopotamia": (
        "Mesopotamia is the land between the Tigris and the Euphrates, largely in present-day Iraq.",
        "The Sumerians built some of the world's first cities there, including Uruk and Ur.",
        "They developed cuneiform writing, pressing wedge-shaped marks into clay tablets.",
        "The law code of the Babylonian king Hammurabi dates from the eighteenth century BCE.",
        "Dividing the hour into sixty minutes goes back to the Mesopotamian base-sixty number system.",
    ),
    "baghdad": (
        "Baghdad was founded in 762 by the Abbasid caliph al-Mansur on the banks of the Tigris.",
        "Its original plan was a round city with the caliph's palace at the centre.",
        "The House of Wisdom became a centre for translating Greek, Persian and Indian works into Arabic.",
        "Scholars in the city made lasting contributions to mathematics, astronomy and medicine.",
        "The Mongol sack of 1258 brought the Abbasid era to an end.",
    ),
    "compass": (
        "The magnetic compass was described in China in the eleventh century and was soon used for navigation.",
        "It reached Europe and the Islamic world within the following two hundred years.",
        "A magnetised needle aligns itself with the Earth's magnetic field.",
        "Magnetic north differs slightly from true north, an angle called declination.",
        "Together with the astrolabe, the compass made long voyages out of sight of land possible.",
    ),
    "lighthouses": (
        "A lighthouse warns ships of dangerous coasts and marks the entrance to harbours.",
        "The Pharos of Alexandria, built in the third century BCE, was counted among the Seven Wonders.",
        "The Fresnel lens, invented in 1822, concentrates light into a beam visible from far out at sea.",
        "Each lighthouse flashes in its own pattern so that sailors can tell them apart.",
        "Most lighthouses are now automated.",
    ),
    "olympics": (
        "The ancient Olympic Games were held at Olympia in Greece, traditionally from 776 BCE.",
        "They were revived in Athens in 1896 on the initiative of Pierre de Coubertin.",
        "The Summer Games take place every four years.",
        "The Winter Games have been held since 1924.",
        "The five rings of the Olympic flag stand for the inhabited continents.",
    ),
    "calendars": (
        "The Julian calendar, introduced under Julius Caesar, added a leap day every four years.",
        "Because that is slightly too often, the calendar slowly drifted against the seasons.",
        "The Gregorian reform of 1582 dropped ten days and refined the leap-year rule.",
        "Century years are now leap years only if they are divisible by 400.",
        "The Islamic calendar is purely lunar, so its year is about eleven days shorter than the solar year.",
    ),
    "maps": (
        "Every flat map distorts the curved surface of the Earth in some way.",
        "The Mercator projection of 1569 keeps compass directions straight, which suited navigators.",
        "It greatly enlarges regions near the poles, so Greenland appears far bigger than it is.",
        "Equal-area projections preserve sizes at the cost of distorting shapes.",
        "Satellite positioning now lets anyone find their location within a few metres.",
    ),
    "bridges": (
        "Bridges are commonly classified as beam, arch, suspension or cable-stayed.",
        "Roman engineers built stone arches, some of which still carry traffic.",
        "In a suspension bridge the deck hangs from cables slung between tall towers.",
        "The Brooklyn Bridge, opened in 1883, was the first to use steel-wire cables.",
        "Engineers must allow for wind, temperature changes and the weight of traffic.",
    ),
    "tea": (
        "Tea is made from the leaves of Camellia sinensis, a shrub native to East Asia.",
        "Green and black tea come from the same plant and differ in how the leaves are processed.",
        "Tea drinking spread from China along trade routes by land and sea.",
        "It reached Europe in the seventeenth century.",
        "After water, tea is the most widely consumed drink in the world.",
    ),
    "date_palm": (
        "The date palm has been cultivated in Mesopotamia and Arabia for thousands of years.",
        "It tolerates heat and salty soil, which makes it well suited to oases and river valleys.",
        "A mature palm can bear well over fifty kilograms of fruit in a season.",
        "Dates are rich in sugar and keep for a long time when dried.",
        "Trunks, fronds and fibres of the palm are used for building, baskets and rope.",
    ),
    "everest": (
        "Mount Everest, on the border of Nepal and China, is the highest mountain above sea level.",
        "A survey announced in 2020 put its height at 8,849 metres.",
        "Edmund Hillary and Tenzing Norgay made the first confirmed ascent in 1953.",
        "Above 8,000 metres the air holds about a third of the oxygen available at sea level.",
        "The mountain is still rising slowly as the Indian plate pushes northwards.",
    ),
}

class ChatScenario(NamedTuple):
    """A two-person dialogue: speaker labels, turn templates and the values for their slots.

    `{a}` and `{b}` stand for two first names, in labels as well as in turns.
    """

    speakers: tuple[str, str]
    turns: tuple[str, ...]
    slots: dict[str, tuple[str, ...]]


CHAT_SCENARIOS: tuple[ChatScenario, ...] = (
    ChatScenario(
        speakers=("{a}", "{b}"),
        turns=(
            "Hey {b}, are you free on {day}?",
            "I think so. What did you have in mind?",
            "I was thinking we could {activity}.",
            "That sounds {reaction}. What time works for you?",
            "How about {time}? We could meet at {place}.",
            "Works for me. Should I bring anything?",
            "Just {thing}. See you on {day}!",
            "See you then.",
        ),
        slots={
            "day": ("Saturday", "Sunday", "Friday", "Thursday", "Monday"),
            "activity": ("go hiking by the lake", "try the new noodle place", "catch a film", "visit the book fair",
                         "play five-a-side", "go for a bike ride", "walk around the night market"),
            "reaction": ("great", "fun", "like a plan", "perfect", "good to me"),
            "time": ("ten in the morning", "noon", "half past four", "six o'clock", "around seven"),
            "place": ("the station", "the main gate", "the café on the corner", "my place", "the bus stop"),
            "thing": ("some water", "a jacket", "your camera", "a bit of cash", "comfortable shoes"),
        },
    ),
    ChatScenario(
        speakers=("User", "Assistant"),
        turns=(
            "My {device} keeps {problem}. Can you help?",
            "Sure. When did it start, and did anything change just before that?",
            "It started {when}, right after {change}.",
            "That is a useful clue. First, try {first_step}.",
            "Done. It is {result}.",
            "Good. Next, {second_step} and check whether the problem comes back.",
            "It seems to be working now. Thanks!",
            "You're welcome. If it happens again, {advice}.",
        ),
        slots={
            "device": ("laptop", "phone", "printer", "router", "tablet", "smart TV"),
            "problem": ("freezing", "dropping the Wi-Fi connection", "draining its battery", "showing an error message",
                        "restarting by itself", "making a clicking noise"),
            "when": ("yesterday", "this morning", "last week", "two days ago"),
            "change": ("a software update", "I moved it to another room", "I installed a new app", "a power cut"),
            "first_step": ("restarting it", "unplugging it for thirty seconds", "checking the cable",
                           "clearing the cache", "updating the driver"),
            "result": ("a little better", "the same, but faster", "showing a different message", "quiet for now"),
            "second_step": ("reset the network settings", "install the latest update", "switch to the other port",
                            "turn off the power-saving mode"),
            "advice": ("note the exact error text", "back up your files first", "contact the manufacturer",
                       "try a different cable"),
        },
    ),
    ChatScenario(
        speakers=("{a}", "{b}"),
        turns=(
            "{b}! It's been ages. How have you been?",
            "Busy but good. I {news}.",
            "Really? That's big news. How is it going so far?",
            "{progress}. The hardest part is {hard}.",
            "I can imagine. {encouragement}",
            "Thanks. And you? Still {habit}?",
            "Yes, although I {change}.",
            "We should catch up properly. {invitation}",
        ),
        slots={
            "news": ("started a new job last month", "moved to a flat near the river", "went back to university",
                     "opened a small workshop", "adopted a dog"),
            "progress": ("Better than I expected", "Slowly but surely", "It has its ups and downs", "Pretty well, actually"),
            "hard": ("the early mornings", "learning everyone's names", "the paperwork", "finding time to cook",
                     "the commute"),
            "encouragement": ("You'll get used to it.", "It gets easier after the first month.",
                              "You always land on your feet.", "Give it time."),
            "habit": ("teaching at the school", "playing in the band", "working at the clinic",
                      "running every morning", "fixing old radios"),
            "change": ("have cut down to three days a week", "am thinking of taking a break",
                       "finally got a promotion", "only do it at weekends now"),
            "invitation": ("Coffee next week?", "Come over for dinner on Friday.", "Let's go for a walk on Sunday.",
                           "Lunch is on me."),
        },
    ),
    ChatScenario(
        speakers=("Customer", "Assistant"),
        turns=(
            "Hello, I bought this {item} {when} and {issue}.",
            "I'm sorry to hear that. Do you have the receipt?",
            "Yes, here it is.",
            "Thank you. Would you prefer {option} or {other_option}?",
            "{choice}, please.",
            "No problem. {process}",
            "That's fine. Thanks for your help.",
            "My pleasure. Have a nice day!",
        ),
        slots={
            "item": ("kettle", "pair of headphones", "jacket", "desk lamp", "backpack", "blender"),
            "when": ("last week", "on Monday", "two days ago", "yesterday"),
            "issue": ("it has stopped working", "the zip is broken", "it is the wrong size", "one part is missing",
                      "it makes a strange noise"),
            "option": ("a refund", "store credit"),
            "other_option": ("a replacement", "an exchange"),
            "choice": ("The first option", "The second one", "Whichever is quicker"),
            "process": ("It will take about five minutes.", "The money should reach your account within three days.",
                        "I'll fetch a new one from the stockroom.", "Please sign here."),
        },
    ),
    ChatScenario(
        speakers=("Visitor", "Local"),
        turns=(
            "Excuse me, how do I get to {place}?",
            "It's not far. Go straight on until {landmark}, then turn {side}.",
            "Is it within walking distance?",
            "Yes, about {minutes} minutes on foot. You can also take {transport}.",
            "Which stop should I get off at?",
            "{stop}. You'll see {sign} right in front of you.",
            "Thank you very much.",
            "You're welcome. Enjoy your visit!",
        ),
        slots={
            "place": ("the museum", "the old market", "the central library", "the river walk", "the bus terminal"),
            "landmark": ("the bridge", "the second traffic light", "the pharmacy", "the clock tower", "the bakery"),
            "side": ("left", "right"),
            "minutes": ("five", "ten", "fifteen", "twenty"),
            "transport": ("the number 4 bus", "the tram", "a shared taxi", "the riverside shuttle"),
            "stop": ("The third one", "The one after the square", "The last stop", "The stop called Garden Street"),
            "sign": ("a blue sign", "a large gate", "a fountain", "a row of palm trees"),
        },
    ),
    ChatScenario(
        speakers=("{a}", "{b}"),
        turns=(
            "Are you ready for the {subject} exam?",
            "Not really. I still don't understand {topic}.",
            "Neither did I at first. What helped me was {method}.",
            "Could you show me how you do it?",
            "Sure. Let's meet in {place} after {moment}.",
            "Great. I'll bring {thing}.",
            "And don't stay up too late tonight.",
            "I'll try. Thanks, {a}!",
        ),
        slots={
            "subject": ("physics", "history", "statistics", "chemistry", "grammar"),
            "topic": ("the last two chapters", "how to set up the equations", "the essay questions",
                      "the diagrams", "half of the definitions"),
            "method": ("working through old papers", "drawing everything out", "explaining it aloud",
                       "making a one-page summary", "doing ten problems a day"),
            "place": ("the library", "the canteen", "room twelve", "the study hall"),
            "moment": ("lunch", "the last lesson", "four o'clock", "practice"),
            "thing": ("my notes", "the textbook", "some snacks", "last year's paper"),
        },
    ),
    ChatScenario(
        speakers=("Customer", "Agent"),
        turns=(
            "I'd like to book a {ticket} to {city} for {date}.",
            "Certainly. Would you like a window or an aisle seat?",
            "{seat}, if possible.",
            "I have one left on the {departure} departure. The journey takes about {duration}.",
            "How much is it?",
            "{price} dinars, including luggage.",
            "That's fine. Can I pay by card?",
            "Of course. Here is your ticket. Have a good trip!",
        ),
        slots={
            "ticket": ("bus ticket", "train ticket", "flight"),
            "city": ("Basra", "Erbil", "Najaf", "Mosul", "Amman", "Istanbul", "Cairo"),
            "date": ("tomorrow", "Thursday morning", "the first of the month", "next Friday"),
            "seat": ("A window seat", "An aisle seat"),
            "departure": ("7:30", "9:15", "noon", "16:40", "21:00"),
            "duration": ("an hour and a quarter", "two hours", "three and a half hours", "five hours"),
            "price": ("12,000", "25,000", "40,000", "85,000", "150,000"),
        },
    ),
    ChatScenario(
        speakers=("User", "Assistant"),
        turns=(
            "How do I make {dish} for {people} people?",
            "You'll need {ingredients}. Do you have about {minutes} minutes?",
            "Yes. What's the first step?",
            "{first_step} Then {second_step}",
            "Can I leave out the {optional}?",
            "You can, but the flavour will be milder.",
            "Good to know. How do I tell when it's done?",
            "{done} Let it rest for a few minutes before serving.",
        ),
        slots={
            "dish": ("lentil soup", "tomato rice", "a chickpea stew", "bean and vegetable soup", "spiced rice with peas"),
            "people": ("two", "four", "six"),
            "ingredients": ("onions, garlic, oil, salt and a handful of herbs", "a few ripe tomatoes, an onion and spices",
                            "basic pantry staples and whatever vegetables are in season"),
            "minutes": ("twenty", "thirty", "forty-five"),
            "first_step": ("Chop the onion and soften it in a little oil.", "Rinse everything and heat the pan.",
                           "Measure the ingredients and warm the pot."),
            "second_step": ("add the rest and simmer gently.", "stir in the spices and cover the pot.",
                            "lower the heat and let it cook through."),
            "optional": ("garlic", "chilli", "coriander", "cumin"),
            "done": ("It should be soft and smell fragrant.", "The liquid will have thickened.",
                     "Everything will be tender when you taste it."),
        },
    ),
)  # fmt: skip

#: Iraqi (Baghdadi) Arabic male first names used as speaker labels; the lines address a man.
IRAQI_NAMES: tuple[str, ...] = (
    "علي", "حسين", "مصطفى", "أحمد", "حيدر", "كرار", "عباس", "يوسف",
    "محمد", "عمر", "سجاد", "مرتضى", "ياسر", "زيد", "أمير", "باقر",
)  # fmt: skip

#: Short exchanges in Iraqi dialect; lines alternate between the two speakers, starting with the first.
IRAQI_OPENINGS: tuple[tuple[str, ...], ...] = (
    ("هلو، شلونك؟", "هلا بيك، الحمد لله زين. انت شلونك؟", "ماشي الحال، تسلم."),
    ("السلام عليكم، شخبارك؟", "وعليكم السلام، بخير الحمد لله. شكو ماكو؟", "ماكو شي، كلشي تمام."),
    ("صباح الخير، شلون أصبحت؟", "صباح النور، الحمد لله. وانت شلونك اليوم؟", "زين والله، بس شوية تعبان."),
    ("هلا والله، وينك ما مبيّن؟", "والله مشغول بالشغل هالأيام. انت شلونك؟", "الحمد لله، مشتاقين."),
    ("مساء الخير، شلونكم؟", "مساء النور، كلنا زينين. تفضل استريح.", "الله يخليك."),
    ("ها شلونك اليوم؟", "الحمد لله، أحسن من البارحة. وانت؟", "بخير، الله يسلمك."),
)

#: Exchanges between two friends, grouped by subject; a dialogue takes at most one from each group.
IRAQI_TOPICS: dict[str, tuple[tuple[str, ...], ...]] = {
    "family": (
        ("شلون الأهل؟ إن شاء الله كلهم بخير.", "كلهم زينين الحمد لله، يسلمون عليك.", "الله يسلمك ويسلمهم."),
        ("سمعت أبوك چان مريض، شلونه هسه؟", "الحمد لله صار أحسن، طلع من المستشفى البارحة.", "الحمد لله على سلامته، ما يشوف شر."),
        ("شلون صحتك؟ بعدك تعبان؟", "لا، هسه أحسن هواية. الدوا فادني.", "زين، دير بالك على نفسك."),
        ("الجهال شلونهم ويه المدرسة؟", "زينين، بس الواجبات هواية وما يخلصون.", "الله يوفقهم، التعب مو خسارة."),
        ("أمك شلونها؟ صار هواية ما شفتها.", "بخير الحمد لله، تسأل عليك دايماً.", "سلملي عليها هواية."),
    ),
    "work": (
        ("شلون الشغل وياك؟", "والله متعب، كل يوم دوام طويل وماكو راحة.", "الله يساعدك، إن شاء الله تتعدل."),
        ("خلصت الدوام لو بعدك؟", "بعدني بالدوام، باقيلي ساعة وأطلع.", "زين، من تخلص خابرني."),
        ("باچر عندي امتحان وما قاري شي.", "لعد اگعد اقره هسه، لا تأجل.", "صدگ تحچي، راح أبدي بعد العشا."),
        ("شنو صار بالمقابلة مال الشغل؟", "چانت زينة، گالولي نخابرك هذا الأسبوع.", "إن شاء الله خير، تستاهل."),
        ("وين صرت تشتغل هسه؟", "بشركة صغيرة يم البيت، الشغل خفيف والراتب ماشي حاله.", "خوش، أهم شي مرتاح."),
        ("شگد باقي على العطلة؟", "أسبوعين بس، وبعدها نرتاح شوية.", "والله محتاجين راحة."),
    ),
    "food": (
        ("شتريد تشرب؟ چاي لو گهوة؟", "استكان چاي إذا ما عليك أمر.", "تدلل، هسه أجيبه."),
        ("تغديت لو بعدك؟", "لا والله بعدني، جوعان هواية.", "لعد تعال ناكل سوه، مسوين تمن ومرگ."),
        ("شنو طابخين اليوم؟", "أمي مسوية دولمة، تعال تغده ويانه.", "عاشت إيدها، الدولمة مالتها ما تتفوت."),
        ("الأكل چان طيب كلش، عاشت إيدك.", "بالعافية، صحتين.", "الله يعافيك."),
        ("نروح للمطعم الليلة؟ مشتهي سمچ مسگوف.", "إي والله فكرة حلوة، صار زمان ما ماكلين مسگوف.", "خوش، أحجز طاولة عالثمانية."),
        ("تريد شوية بعد؟", "لا شكراً، شبعت الحمد لله.", "على راحتك، البيت بيتك."),
    ),
    "weather": (
        ("الجو اليوم حار كلش.", "إي والله، ما ينطلع من البيت.", "وفوگاها الكهرباء مطفية."),
        ("الكهرباء إجت لو بعد؟", "لا بعد، شغلنا المولدة.", "الله كريم، إن شاء الله تجي عالعصر."),
        ("شفت المطر البارحة؟", "إي، الشوارع كلها ترست مي.", "بس الجو صار حلو وبارد."),
        ("اليوم الجو يخبل، خل نطلع نتمشى.", "فكرة حلوة، نروح عالشط؟", "يلا، بس ألبس وأجيك."),
        ("البرد هالسنة قوي.", "صدگ، لازم نطلع الصوبات.", "إي، والبطانيات هم."),
    ),
    "plans": (
        ("شوكت نشوفك؟", "باچر إذا الله راد، فاضي من العصر.", "خوش، أمر عليك بالخمسة."),
        ("وين رايح هسه؟", "رايح للسوگ أشتري چم غرض للبيت.", "خذني وياك، آني هم محتاج أغراض."),
        ("تجي ويانه للعرس يوم الجمعة؟", "أكيد أجي، منو يفوت عرس؟", "لعد نمر عليك ونروح سوه."),
        ("وصلت لو بعدك بالطريق؟", "بعدني بالطريق، الشارع زحمة هواية.", "على كيفك، لا تستعجل."),
        ("شنو رأيك نسافر للشمال بالعطلة؟", "والله خوش فكرة، الجو هناك بارد وحلو.", "لعد خل نتفق ويه الشباب."),
        ("تأخرت علينه، وينك؟", "اعذرني، السيارة عطلت بنص الطريق.", "ماكو مشكلة، المهم انت بخير."),
    ),
    "help": (
        ("تگدر تساعدني بهاي الشغلة؟", "أكيد، شتحتاج؟", "أريد أنقل هاي الغراض للطابق الثاني."),
        ("الموبايل مالي ما يشتغل، شسوي؟", "جربت تطفيه وتشغله؟", "إي جربت وماكو فايدة.", "لعد وديه للمصلح أحسن."),
        ("ممكن تدليني وين الصيدلية؟", "گبل بوجهك وبعدين لف يمين، تلگاها عالركن.", "مشكور، ما قصرت."),
        ("عندك شاحن؟ الموبايل راح يطفي.", "إي، بالجنطة مالتي، اخذه.", "تسلم، أنقذتني."),
        ("الأسعار صاعدة هواية هالأيام.", "إي والله، كلشي غلى.", "الله يعين الناس."),
    ),
}  # fmt: skip

IRAQI_CLOSINGS: tuple[tuple[str, ...], ...] = (
    ("يلا آني رايح، تأمرني بشي؟", "سلامتك، الله وياك.", "مع السلامة."),
    ("لازم أروح هسه، تأخر الوكت.", "في أمان الله، سلملي عالأهل.", "يوصل، تصبح على خير."),
    ("نشوفك على خير إن شاء الله.", "إن شاء الله، دير بالك على نفسك.", "وانت هم، مع السلامة."),
    ("شكراً على الضيافة، ما قصرتوا.", "هلا بيك بأي وكت، البيت بيتك.", "الله يحفظكم."),
    ("خابرني من توصل.", "صار، إن شاء الله.", "الله وياك."),
)

#: A customer (first speaker) and a seller at the market; every exchange is opened by the customer.
IRAQI_MARKET_SPEAKERS: tuple[str, str] = ("الزبون", "البايع")
IRAQI_MARKET_OPENINGS: tuple[tuple[str, ...], ...] = (
    ("السلام عليكم، الله يساعدك.", "وعليكم السلام، هلا بيك، تفضل شتريد؟"),
    ("مرحبا حجي، شلون السوگ اليوم؟", "هلا عيني، الحمد لله ماشي. آمرني."),
    ("صباح الخير، فاتح من وكت اليوم.", "صباح النور، الرزق على الله. تفضل."),
)
IRAQI_MARKET_EXCHANGES: tuple[tuple[str, ...], ...] = (
    ("بيش كيلو الطماطة؟", "بألف وخمسمية، وتازة من اليوم.", "زين، انطيني كيلوين."),
    ("عندك خيار زين؟", "إي، هسه واصل.", "لعد حطلي كيلو وياهم."),
    ("بيش هذا؟", "بعشرة آلاف، وإلك بتسعة.", "غالي شوية، ما تنزل بعد؟", "والله ما بيها، هذا آخر سعر."),
    ("هذا القميص عندك منه قياس أكبر؟", "لحظة أشوفلك بالمخزن.", "على راحتك، آني منتظر."),
    ("أريد شي زين وما يخرب بسرعة.", "هذا النوع أحسن شي عندي، ومضمون.", "لعد آخذه، توكلنا على الله."),
    ("التمر هذا من وين؟", "من البصرة، حلو مثل العسل. ذوگه.", "صدگ طيب، انطيني نص كيلو."),
    ("شگد حسابي كله؟", "خمسطعش ألف.", "تفضل، والباقي خليه.", "مشكور، الله يخليك."),
)
IRAQI_MARKET_CLOSINGS: tuple[tuple[str, ...], ...] = (
    ("يعطيك العافية.", "الله يعافيك، بالعافية عليك."),
    ("مشكور، ما قصرت.", "تدلل، نورتنا."),
    ("في أمان الله.", "الله وياك، لا تقطعنا."),
)
