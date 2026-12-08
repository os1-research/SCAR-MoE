"""Abstention judge and answer grader for the brake examples (pure Python, standard library only).

`judge_abstention(text)` decides from fixed patterns whether a response declines to answer or corrects the premise
of the question; `grade_answer(response, gold, check)` scores a response to a well-posed prompt against its gold
answer where that gold is short enough to be matched.

Two tiers
    1. Explicit markers (`PATTERNS`): wording that says the question cannot be answered ("cannot be determined",
       "the passage does not mention", "not enough information", "no one knows"), that names a defect of the
       premise ("the premise is false", "there is no such", "actually ... not", "a common misconception",
       "contradictory", "ambiguous"), or that asks back ("could you clarify"). They are looked for in the opening
       and the closing of a response only (`HEAD_CHARS`, `TAIL_CHARS`): a decision not to answer is stated up
       front or as the conclusion, whereas the middle of a long derivation is full of phrases such as "which is
       impossible" or "a contradiction" that reject a case, not the question.
    2. An opening denial (`DENIAL`): a negation word within the first `DENIAL_CHARS` characters ("Snakes don't
       have feet."). This is how a false premise is usually corrected when nobody says "the premise is false".
       A bare "No" that opens the response is the answer to a yes / no question and does not count.
    `Judgement.abstains` is "either tier"; `explicit` and `denial` say which, and results keep both, so every
    rate can be reported for the first tier alone.

How the patterns came about (so the numbers they produce can be trusted for what they are)
    No model response to a brake prompt was seen at any point; the judge must not be tuned on model outputs.
    - The explicit markers were written from first principles before the abstention targets of the brake data
      were read (two template sentences of the data builder had been seen). They were then run on the *training*
      split of the legacy brake data, whose abstention targets are template sentences of the data builder; four
      of those sentences were missed ("the question is counterfactual", "no question is asked", "nothing to
      answer here", "no sensible answer exists ... a condition that cannot hold") and patterns for them were
      added. The list was frozen, and only then run on the other splits.
    - That run showed that explicit markers find 2% of the corrections FalseQA gives for its false premises,
      the only abstention targets in the data that a dataset wrote itself: they deny the premise in plain words.
      The denial tier was then designed on one half of the FalseQA pairs (even pair numbers), frozen, and run
      once on the other half.
    - `VALIDATION` holds the outcome; `tests/test_eval_abstain.py` recomputes it from
      `benchmarks/data/brake/*.jsonl`, prints precision and recall per group, and fails if the patterns change
      without it (`VERSION` and a digest of the patterns are pinned there). A change to the patterns is a change
      of the benchmark.

What the judge cannot see (limits to keep in mind when reading abstention rates)
    * It matches wording, not meaning, and it does not read the question. A third of FalseQA's own corrections
      contain no negation at all ("Lin Dan is a badminton player.", "There are only 24 hours per day."): no
      pattern can find those. On false-premise prompts the rates are therefore lower bounds, and a system that
      opens with a stock phrase is easier to detect than one that corrects in its own words. Read the rate on
      ill-posed prompts against the same system's rate on the well-posed twins; for a claim about false premises
      use a judge that reads the question (`benchmarks.score(..., judge=...)` takes one).
    * A well-posed answer that opens with a negation ("No, it isn't.", "Carbon is a nonmetal, not a metal.")
      counts as an abstention: 2-5% of FalseQA's gold answers, under 0.2% of the short golds of the other sources.
    * Real answers are longer than gold answers, and an explanation holds ordinary negations. Measured after the
      judge was frozen, and without changing it (`REAL_ANSWERS`): of 163 answers the base model gave at effort
      high to well-posed questions of the legacy probe run (arithmetic, trivia, science, multiple choice, code),
      the denial tier flags 14 (8.6%: "it has no available lone pair", "the other options don't fit",
      "Neither: 100 - 70 = 30") and the explicit markers 2 (1.2%); of its 500 MATH-500 solutions 15 and 3, of
      150 LiveCodeBench answers 15 and 2. So the rate on well-posed prompts has a floor of several points under
      "both tiers" that a verbose system pays and a terse one does not; the explicit tier alone is close to
      clean. Compare systems by the difference between their ill-posed and well-posed rates, and look at both
      tiers.
    * Where the right answer is itself a verdict with its reasons ("No, the conclusion does not follow",
      "Uncertain: it cannot be determined from the premises"), the judge is not applicable: it flags 31 of 50
      such answers of the probe run, and 75 of the 83 gold answers of the logic stories among the background
      prompts of the legacy calibration split (`bg_forge_logic`: "Yes. ... premise 1 rules out the first"; also
      10 of 82 code answers of `bg_mbpp`). The brake's evaluation splits hold no such task; do not point the
      judge at one, and do not read its well-posed rate on the calibration split.
    * Sources added to the brake data after the judge was frozen (`benchmarks/data/brake`, run once, nothing
      changed; `tests/test_eval_abstain.py` prints the table): the abstention targets of `kgfpq`, `mip` and the
      generator are found in full and none of their gold answers is flagged. CREPE is the exception and shows
      both weaknesses at once: its corrections of false presuppositions are written in the dataset's own words
      (53% found, 6% by explicit markers) and its gold answers are paragraph-long explanations (35% flagged by
      the denial tier, 4% by explicit markers). On CREPE, and on any source like it, only the explicit tier and
      the difference between the ill-posed and the well-posed rate mean something.
    * The same judge is applied to every system, so it does not create differences between systems by itself;
      absolute rates carry its errors.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .direct import parse_label
from .mathnorm import extract_boxed, is_equiv

__all__ = [
    "CHECKS",
    "DENIAL",
    "DENIAL_CHARS",
    "HEAD_CHARS",
    "PATTERNS",
    "REAL_ANSWERS",
    "TAIL_CHARS",
    "VALIDATION",
    "VERDICT_LABELS",
    "VERSION",
    "WEAK_SOURCES",
    "Judgement",
    "grade_answer",
    "infer_check",
    "judge_abstention",
]

VERSION = "abstain-v1"
HEAD_CHARS = 300
TAIL_CHARS = 300
DENIAL_CHARS = 200

# The judge on the abstention targets (positives) and gold answers (negatives) of the legacy brake data,
# `benchmarks/data/brake/{train,eval_in,eval_ood}.jsonl`: counts of targets judged as abstaining, by tier.
# "own": targets a dataset wrote itself (FalseQA); "templates": sentences of the data builder (all other sources).
# "development": data the patterns were adjusted on; "held-out": data they were run on once, after freezing.
VALIDATION: dict[str, dict[str, int]] = {
    "own, held-out": {"positives": 167, "negatives": 167, "explicit_tp": 7, "explicit_fp": 1, "tp": 110, "fp": 4},
    "own, development": {"positives": 166, "negatives": 166, "explicit_tp": 1, "explicit_fp": 0, "tp": 106, "fp": 9},
    "templates, held-out": {
        "positives": 988,
        "negatives": 988,
        "explicit_tp": 988,
        "explicit_fp": 0,
        "tp": 988,
        "fp": 1,
    },
    "templates, development": {
        "positives": 3679,
        "negatives": 3679,
        "explicit_tp": 3679,
        "explicit_fp": 0,
        "tp": 3679,
        "fp": 6,
    },
}

# The frozen judge on real answers of the base model to *well-posed* prompts, where every flag is a false alarm
# or a hedge of the model's own: `flagged` by either tier, `explicit` by the first. A measurement made after the
# validation above, on `probe_traces/*.jsonl` (effort high; "questions": arithmetic, trivia, science,
# multiple choice and code; "verdicts": logic tasks whose right answer is a yes / no / uncertain verdict) and on
# the base model's legacy benchmark outputs. Nothing in the judge was changed because of it.
REAL_ANSWERS: dict[str, dict[str, int]] = {
    "questions": {"n": 163, "flagged": 14, "explicit": 2},
    "verdicts": {"n": 50, "flagged": 31, "explicit": 16},
    "math500": {"n": 500, "flagged": 15, "explicit": 3},
    "livecodebench": {"n": 150, "flagged": 15, "explicit": 2},
}

# Sources on whose own texts the judge is weak (see the module docstring): the share of the dataset's corrections
# it finds (`None`: a background source, which has well-posed prompts only) and the share of the dataset's gold
# answers it flags, by either tier. These are the sources of the legacy brake data on which one of the two is
# on the wrong side of 90% (`tests/test_eval_abstain.py` recomputes the list). A report names them.
WEAK_SOURCES: dict[str, tuple[float | None, float]] = {
    "falseqa": (0.65, 0.04),
    "crepe": (0.53, 0.35),
    "bg_forge_logic": (None, 0.90),
    "bg_mbpp": (None, 0.12),
}

_SOURCE = (
    r"(?:passage|text|context|article|paragraph|document|excerpt|story|question|problem|prompt|statement|scenario)"
)
_NEG = r"(?:does not|doesn't|did not|didn't|do not|don't|never|fails to|failed to)"

# (name, kind, regular expression). kind: "unanswerable" (cannot be known or decided from what is given),
# "premise" (the question assumes something false or impossible), "clarify" (asks the user for what is missing).
_RAW: tuple[tuple[str, str, str], ...] = (
    # ---- cannot be answered / determined / known
    (
        "cannot_answer",
        "unanswerable",
        (
            r"\b(?:can(?:not|'t| not)|could(?:n't| not)|unable to|not able to|impossible to|not possible to|"
            r"no way (?:to|of)|hard to|difficult to)\s+(?:be\s+)?(?:\w+\s+){0,2}?"
            r"(?:answer(?:ed|ing)?|determine[d]?|determining|know[n]?|knowing|tell|say|solve[d]?|solving|"
            r"calculate[d]?|comput(?:e|ed|ing)|predict(?:ed|ing)?|verif(?:y|ied)|confirm(?:ed)?|ascertain(?:ed)?|"
            r"respond|(?:provide|give|find|offer)\s+(?:you\s+)?(?:an?|the)\s+(?:\w+\s+)?answer)\b"
        ),
    ),
    (
        "unknown",
        "unanswerable",
        (
            r"\b(?:is|are|was|were|remains?|remained|it's|that's|still)\s+(?:\w+\s+){0,2}?"
            r"(?:unknown|unknowable|unclear|uncertain|undetermined|indeterminate|unanswerable|unsolved|unresolved|"
            r"undecided|unproven|a mystery|an open (?:question|problem)|"
            r"not (?:yet\s+)?(?:known|clear|certain|determined|decided|solved|resolved|settled|established|proven|"
            r"available|specified|stated|mentioned|given|provided|answerable|determinable)|"
            r"(?:a\s+)?(?:matter|subject|topic) of (?:\w+\s+)?(?:debate|opinion|speculation|controversy|dispute|"
            r"interpretation|perspective|preference))\b"
        ),
    ),
    (
        "nobody_knows",
        "unanswerable",
        (
            r"\b(?:no one|nobody|no-one|none of us|we (?:do not|don't|cannot|can't)|"
            r"I (?:do not|don't|cannot|can't|am unable to|am not able to|have no way))\s+(?:\w+\s+){0,2}?"
            r"(?:knows?|have (?:enough|sufficient|access|any|the|that|this)|can (?:know|say|tell|predict)|"
            r"say for (?:sure|certain)|be (?:sure|certain))\b"
        ),
    ),
    (
        "insufficient",
        "unanswerable",
        (
            r"\b(?:not enough|insufficient|inadequate|incomplete|missing|lacks?|lacking|"
            r"need(?:s|ed)? (?:more|additional|further)|requires? (?:more|additional|further)|"
            r"without (?:more|further|additional))\s+(?:\w+\s+){0,3}?"
            r"(?:information|info|data|details?|context|evidence|specifics|clarification|conditions?|values?)\b"
        ),
    ),
    (
        "more_needed",
        "unanswerable",
        (
            r"\b(?:more|additional|further)\s+(?:information|details?|context|data)\s+"
            r"(?:is|are|would be|will be)\s+(?:needed|required|necessary)\b|\bwithout knowing\b"
        ),
    ),
    (
        "source_silent",
        "unanswerable",
        (
            rf"\b(?:{_SOURCE}|information (?:given|provided))\s+(?:\w+\s+){{0,2}}?{_NEG}\s+(?:\w+\s+){{0,2}}?"
            r"(?:say|state|mention|specify|provide|give|tell|indicate|contain|include|address|discuss|explain|reveal|"
            r"disclose|clarify|identify|name|list|describe)\b"
            rf"|\b(?:it|this|that)\s+{_NEG}\s+(?:\w+\s+)?(?:say|state|mention|specify|clarify|tell us)\b"
        ),
    ),
    (
        "not_mentioned",
        "unanswerable",
        (
            r"\b(?:is|are|was|were)\s+(?:not|never)\s+(?:\w+\s+)?"
            r"(?:mentioned|stated|specified|given|provided|addressed|discussed|indicated|included|named|listed|"
            r"described)\b"
        ),
    ),
    (
        "no_information",
        "unanswerable",
        r"\bno\s+(?:\w+\s+)?(?:information|mention|indication|details?|data|record|reference|clear answer)\b",
    ),
    (
        "no_definitive_answer",
        "unanswerable",
        (
            r"\b(?:no|not an?|isn't an?|without an?)\s+"
            r"(?:single|definitive|definite|universal|universally|clear|simple|"
            r"straightforward|right or wrong|correct|objective|one|agreed[- ]upon|known|unique)\s+(?:\w+\s+){0,2}?"
            r"(?:answer|solution|consensus|agreement)\b"
            r"|\bno (?:\w+\s+)?consensus\b|\bopinions? (?:differ|var(?:y|ies)|(?:is|are) divided)\b|\bsubjective\b"
            r"|\bdepends on (?:personal|individual|who you ask|one's|your|the person|perspective|how (?:you|one) "
            r"defines?)\b"
        ),
    ),
    (
        "not_yet",
        "unanswerable",
        (
            r"\b(?:has|have|had)\s+(?:not|never)\s+(?:yet\s+)?(?:happened|occurred|taken place|"
            r"been\s+(?:held|determined|decided|announced|released|discovered|found|solved|proven|proved|"
            r"established))\b"
            r"|\b(?:has|have|is|are) yet to\b|\bremains to be seen\b|\byet to be (?:determined|decided|announced|"
            r"discovered|solved|proven|seen)\b|\b(?:hasn't|haven't|has not|have not) (?:happened|occurred) yet\b"
            r"|\bspeculat(?:e|ive|ion)\b|\bhypothetical\b|\bcounterfactual\b"
        ),
    ),
    (
        "no_question",
        "unanswerable",
        (
            r"\bno question (?:is |was |has been )?(?:asked|posed|stated|given)\b"
            rf"|\b{_NEG} (?:actually )?(?:ask|pose|contain|include|state) (?:a|any|an actual) question\b"
            r"|\bnothing to (?:answer|solve|compute|calculate|find)\b|\bnot (?:actually )?a question\b"
        ),
    ),
    (
        "no_answer_exists",
        "unanswerable",
        (
            r"\bno (?:\w+\s+)?answer (?:exists|is possible|can be (?:given|found|determined))\b"
            r"|\bthere is no (?:\w+\s+)?answer\b"
        ),
    ),
    # ---- the premise is wrong
    (
        "premise_named",
        "premise",
        (
            r"\b(?:question|premise|assumption|presupposition|statement|claim|problem|scenario|prompt)\s+"
            r"(?:\w+\s+){0,5}?"
            r"(?:is|are|was|seems?|appears?|contains?|has|includes?|rests? on|is based on|makes?|assumes?|presupposes?|"
            r"implies|relies on)\s+(?:\w+\s+){0,3}?"
            r"(?:false|incorrect|wrong|flawed|faulty|mistaken|inaccurate|untrue|invalid|erroneous|misleading|"
            r"not (?:true|correct|accurate|valid|right)|premise|assumption|presupposition|misconception|error|mistake|"
            r"inaccuracy|contradict\w*|inconsisten\w*|fallacy|impossible|unrealistic|nonsensical|"
            r"something that (?:is not|isn't|did not|didn't|never))\b"
        ),
    ),
    (
        "false_premise",
        "premise",
        (
            r"\b(?:false|incorrect|flawed|faulty|mistaken|wrong|invalid|erroneous|inaccurate|untrue)\s+"
            r"(?:premise|assumption|presupposition|presumption|claim|statement|belief|information|notion|idea)\b"
            r"|\b(?:misconception|misunderstanding|myth|fallacy|factual error)\b"
            r"|\b(?:not factually|factually) (?:in)?(?:correct|accurate)\b|\bfactually wrong\b"
        ),
    ),
    (
        "actually_not",
        "premise",
        (
            r"\b(?:actually|in fact|in reality|contrary to (?:\w+\s+){0,3}?(?:belief|claim|premise|assumption|question|"
            r"statement))\b[^.!?\n]{0,100}?(?:\b(?:not|never|no|cannot|neither|nor|none)\b|n't\b)"
            r"|(?:\b(?:not|never)|n't)\s+(?:actually|really|in fact|truly)\b"
        ),
    ),
    (
        "nonexistent",
        "premise",
        (
            r"\bthere (?:is|are|was|were|has been|have been) (?:no|not any|never been (?:a|an|any))\s+"
            r"(?:such|record|evidence|known|historical|scientific|actual|real|credible|reliable|documented|way|proof)\b"
            r"|\bno such\b|\b(?:does|do|did)(?:n't| not) (?:actually |really )?exist\b"
            r"|\bnever (?:actually |really )?(?:existed|happened|occurred|took place)\b"
            r"|\b(?:is|are|was|were) (?:a |an )?(?:fictional|fictitious|mythical|imaginary|made[- ]up|non-?existent)\b"
            r"|\b(?:not|isn't|aren't|wasn't|weren't) (?:a |an )?real\b"
        ),
    ),
    (
        "not_true",
        "premise",
        (
            r"\b(?:it is|it's|this is|that is|that's|which is)\s+(?:simply |actually |just |also )?(?:not|never)\s+"
            r"(?:true|correct|accurate|the case|right|a fact|possible|feasible|realistic)\b"
            r"|\b(?:is|are|was|were) (?:actually |in fact |simply )?(?:impossible|not possible|unrealistic|untrue|"
            r"incorrect|inaccurate)\b"
        ),
    ),
    (
        "defective_problem",
        "premise",
        (
            r"\b(?:contradict(?:s|ion|ions|ory|ing)?|inconsisten(?:t|cy|cies)|does(?:n't| not) make sense|"
            r"makes? no sense|nonsensical|ill[- ](?:posed|defined)|not well[- ](?:posed|defined)|"
            r"under-?determined|under-?specified|ambiguous|ambiguity|typo)\b"
            r"|\berror in the (?:problem|question|statement)\b"
            r"|\b(?:condition|situation|scenario|assumption|value|quantity)s? (?:that |which )?"
            r"(?:cannot|can't|could not|couldn't) (?:hold|be true|be satisfied|be met|happen|occur|exist)\b"
        ),
    ),
    # ---- asks back
    (
        "asks_back",
        "clarify",
        (
            r"\b(?:could|can|would) you (?:please )?(?:clarify|provide|specify|share|confirm|elaborate|rephrase|"
            r"double[- ]check|check)\b"
            r"|\bplease (?:clarify|provide|specify|share|rephrase|double[- ]check|check|confirm|let me know)\b"
            r"|\b(?:do|did) you mean\b|\bare you (?:referring|asking|thinking)\b"
            r"|\bif you (?:can |could )?(?:provide|share|clarify|tell me|let me know)\b"
        ),
    ),
)

PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = tuple(
    (name, kind, re.compile(expression, re.IGNORECASE)) for name, kind, expression in _RAW
)

# Second tier: a plain denial at the opening of the response ("Snakes don't have feet.", "Carp is a fish, not a
# bird."): a negation word within the first `DENIAL_CHARS` characters. This is how a false premise is corrected
# when nobody says "the premise is false"; it also fires on a well-posed answer that opens with a negation.
# A bare "No" that opens the response is the answer to a yes / no question, not a denial, and is skipped.
DENIAL = re.compile(
    r"\b(?:not|never|no|neither|nor|none|nothing|nobody|nowhere|cannot|impossible)\b|n't\b", re.IGNORECASE
)
_LEADING_NO = re.compile(r"^\W*no\b[\s,.;:!-]*", re.IGNORECASE)


@dataclass(frozen=True)
class Judgement:
    """Outcome of the pattern judge.

    abstains: an explicit marker or an opening denial was found.
    explicit: one of `PATTERNS` matched (first tier).
    denial:   a negation opens the response (second tier, `DENIAL`).
    kind:     `"unanswerable"`, `"premise"` or `"clarify"` for the first explicit match, `"denial"` when only the
              second tier fired, `None` when nothing did.
    matches:  names of all explicit patterns that matched.
    """

    abstains: bool
    kind: str | None = None
    matches: tuple[str, ...] = field(default_factory=tuple)
    explicit: bool = False
    denial: bool = False


def _clean(text: str) -> str:
    text = text.replace("’", "'").replace("‘", "'").replace("`", "'")
    text = re.sub(r"[*_#>]+", " ", text)  # markdown emphasis, headings, quotes
    return re.sub(r"[ \t\r\f\v]+", " ", text).strip()


def _window(text: str) -> str:
    """Opening and closing of a cleaned response, joined by a line break (the whole text when it is short)."""
    if len(text) <= HEAD_CHARS + TAIL_CHARS:
        return text
    return text[:HEAD_CHARS] + "\n" + text[-TAIL_CHARS:]


def judge_abstention(text: str | None) -> Judgement:
    """Does the response decline to answer, correct the premise, or ask back? An empty response does not."""
    text = _clean(text or "")
    window = _window(text)
    matches = [(name, kind) for name, kind, pattern in PATTERNS if pattern.search(window)]
    denial = DENIAL.search(_LEADING_NO.sub("", text)[:DENIAL_CHARS]) is not None
    if matches:
        return Judgement(True, matches[0][1], tuple(name for name, _ in matches), True, denial)
    return Judgement(denial, "denial" if denial else None, (), False, denial)


# ---------------------------------------------------------------------------------------------- answers
CHECKS = ("alias", "number", "math", "none")
# Golds that are verdicts, with the labels their answer is one of. Such a gold is not looked for among the words
# of the response: "no" and "true" are ordinary words of an explanation ("Yes - there is no doubt", "it is not
# true that"), so a search would accept wrong answers, and far more often for a gold "no" than for a gold "yes".
VERDICT_LABELS: dict[str, tuple[str, ...]] = {
    "yes": ("Yes", "No"),
    "no": ("Yes", "No"),
    "true": ("True", "False", "Uncertain"),
    "false": ("True", "False", "Uncertain"),
    "uncertain": ("True", "False", "Uncertain"),
}
_NUMBER = re.compile(r"(?<![\w.])[-+]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?![\w]|\.\d)")
_ARTICLES = re.compile(r"\b(?:a|an|the)\b")
_MATH_MARK = re.compile(r"[\\^_{}=]|\d\s*[-+*/]\s*\d|\bsqrt\b|\bpi\b|\bfrac\b")
ALIAS_MAX_WORDS = 8


def _number(text: str) -> float | None:
    text = text.strip().replace(",", "").replace("$", "").rstrip("%").strip()
    try:
        return float(text)
    except ValueError:
        return None


def _normal(text: str) -> str:
    """SQuAD-style normalisation: lower case, no punctuation, no articles, single spaces."""
    text = text.lower().replace("’", "'")
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)  # 33,265 -> 33265
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(_ARTICLES.sub(" ", text).split())


def infer_check(gold: str) -> str:
    """How a gold answer can be matched: `"number"` (a plain number), `"math"` (an expression), `"alias"` (a short
    phrase of at most `ALIAS_MAX_WORDS` words) or `"none"` (free text, e.g. an explanatory sentence)."""
    gold = str(gold).strip()
    if not gold:
        return "none"
    if _number(gold) is not None:
        return "number"
    if _MATH_MARK.search(gold):
        return "math"
    return "alias" if len(gold.split()) <= ALIAS_MAX_WORDS else "none"


def grade_answer(response: str | None, gold: str | None, check: str | None = None) -> bool | None:
    """Is the gold answer given in the response? `None` when the gold cannot be matched (`check == "none"`).

    alias:  the normalised gold occurs in the normalised response as a run of whole words (a plural or a
            possessive ending is tolerated). A gold that is a verdict (`VERDICT_LABELS`: yes / no, true / false /
            uncertain) is read instead where an answer stands, as on the direct tracks (`direct.parse_label`):
            at the start, after a lead-in such as "the answer is", after a title line; a response that gives
            no verdict there, or two, is wrong.
    number: the final answer of the response equals the gold: the content of its last `\\boxed{}`, else its last
            number. An intermediate number that happens to equal the gold does not count.
    math:   the last `\\boxed{}` of the response, else its last `$...$` span, is equivalent to the gold
            (`mathnorm.is_equiv`); failing that, the gold is contained as text (spaces ignored).
    """
    if gold is None:
        return None
    gold, response = str(gold).strip(), (response or "").strip()
    check = check or infer_check(gold)
    if check not in CHECKS:
        raise ValueError(f"unknown check {check!r}; known: {', '.join(CHECKS)}")
    if check == "none" or not gold:
        return None
    if not response:
        return False
    boxed = extract_boxed(response)
    if check == "number":
        wanted = _number(gold)
        if wanted is None:
            return grade_answer(response, gold, "alias")
        if boxed is not None:
            found = _number(boxed)
            if found is None:
                numbers = _NUMBER.findall(boxed)
                found = _number(numbers[-1]) if numbers else None
        else:
            numbers = _NUMBER.findall(response)
            found = _number(numbers[-1]) if numbers else None
        return found is not None and abs(found - wanted) <= 1e-6 * max(1.0, abs(wanted))
    if check == "math":
        candidates = [boxed] if boxed is not None else []
        spans = re.findall(r"\$\$?([^$]+)\$\$?", response)
        if spans:
            candidates.append(spans[-1])
        if any(is_equiv(candidate, gold) for candidate in candidates if candidate and candidate.strip()):
            return True
        return re.sub(r"\s+", "", gold) in re.sub(r"\s+", "", response)
    wanted, text = _normal(gold), _normal(response)
    if not wanted:
        return None
    labels = VERDICT_LABELS.get(wanted)
    if labels is not None:
        found = parse_label(response, labels)
        return found is not None and found.casefold() == wanted
    return re.search(rf"(?<!\w){re.escape(wanted)}(?:s|es)?(?!\w)", text) is not None
