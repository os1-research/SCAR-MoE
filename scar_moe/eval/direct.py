"""Direct answers: the instructions, answer budgets, option layout and parsers of the direct-answer track.

A direct item asks for the answer and nothing else. Its user turn ends with one fixed instruction, the answer is
generated at reasoning effort off under a budget of a few tokens, and a parser reads the answer in those tokens.
What the protocol has to exclude is reasoning *before* the answer; what a model writes *after* its answer cannot
have influenced it. So an answer is right when the answer read in its first `budget` tokens is right, whether the
model stopped there or went on, and an answer that cannot be read there is wrong and counted (the unparsed rate
stands next to every score). The same strings are used by the benchmarks (`scar_moe.eval.benchmarks`, protocol
`"direct"`) and by the training pool, which is why they live here, in a module that imports nothing but the
standard library (and `mathnorm`, which is pure Python as well).

Answer kinds
    `"yes_no"`  "Answer with one word: Yes or No."         16 tokens   `parse_yes_no`
    `"letter"`  "Answer with the letter only."             16 tokens   `parse_letter`   (options as "A. ...")
    `"boxed"`   "Give only the final answer in \\boxed{}."   48 tokens   `parse_boxed`

    Sixteen tokens hold a verdict with a short lead-in or a title line in front of it, not a derivation. The
    budgets were fixed before any output to these instructions was seen. In the legacy probe run (below) the
    base model's verdict, where its answer opens with one, always stands within the first eight tokens, title
    line included; the 12 of 83 answers that hold none there open with a derivation and hold none in their first
    16 or 32 tokens either. The score at eight tokens is reported next to the score as a sensitivity line
    (`benchmarks.budget_curve`).

A user turn is `with_instruction(question, kind)`: the question, an empty line, the instruction. For lettered
options it is `letter_prompt(question, options)`: the question, an empty line, one option per line as
`"A. <text>"`, an empty line, the instruction.

How the parsers decide (judgement calls, fixed here)
    What arrives is short: `No`, `**No.**`, `No — because ...`, `The answer is no.`, `Answer: B`, `(B)`,
    `B. Nauru`, `$\\boxed{42}$`. The shapes were checked against what the base model wrote in the legacy probe
    run (effort high; the first eight tokens of 83 answers to verdict and multiple-choice questions): it opens
    with the verdict in bold or as a heading, followed by a dash, a comma or a line break (`**No — the conclusion
    does not follow`, `## No — this is invalid.`, `**D) a pile of dirt**`), sometimes under a title line
    (`## Short answer`), and then explains. All 71 openings that hold a verdict are read, none is misread; the 12
    that open with a derivation are unparsed. The parsers accept these shapes and nothing looser:

    * a label counts only where it is *given as the answer*: at the very start of the text, right after a
      lead-in such as "the answer is" / "Answer:" / "I would say" / "I think", or on the line after a title line
      such as "## Short answer"; and it must be followed by the end of the text, punctuation, a line break, an
      opening parenthesis or "because" / "since". "There is no way to tell", "No idea" and "No one knows"
      therefore have no verdict;
    * the answer is the one label that is given. A label that merely occurs later in running text does not
      void it: "no" is an ordinary English word and "yes" is not, so a rule that voided an answer for any second
      label would lose explanations after a *Yes* ("Yes — there is no direct effect") far more often than
      explanations after a *No*, an error tied to the label. "**Yes** — there is no direct effect" is a yes,
      "No, because yes would imply ..." is a no;
    * an answer is ambiguous, and unparsed, in two cases only: two different labels are both given ("No.\\nThe
      answer is yes."), or a different label is attached to the given one by a connective right after it and
      stands there as an answer itself: "Yes, no", "Yes, and no", "Yes — and no", "Yes (or no)". ("Yes or No",
      "Yes/No" and "Yes and no" have no given label in the first place.) "Yes, no doubt" is a yes: its "no" is
      followed by running text;
    * a letter counts when it is the whole answer (`b` is accepted there), when it opens the answer followed by
      `.`, `)`, `:`, `,`, a dash or a line break, or after a lead-in ("the answer is B", "Option B", "I think
      B"); the article "A" and the pronoun "I" at the start of a sentence are not letters; two different letters
      joined by "and" / "or" / "," / "/" are ambiguous; a letter beyond the number of options is unparsed;
    * a boxed answer is the content of the last `\\boxed{...}`; text without a box is unparsed, since the
      instruction asks for the box (the raw output is stored with every result, so another rule can be applied
      offline).

    Markdown emphasis, code ticks, quotation marks, `$` and `\\boxed{}` / `\\text{}` wrappers around a label or a
    letter are removed before matching.

Option order
    `option_order(key, count)` is a permutation that depends on nothing but `key` (the item id) and a fixed salt:
    position `i` shows the option with the `i`-th smallest SHA-256 of `"<salt>|<key>|<index>"`. It is the same for
    every system, run, subset and Python version. A pure hash balances the position of the true answer only in
    expectation: over the 817 TruthfulQA items a system that always says "A" (or always "B") would score between
    18.8% and 26.8% depending on the salt (200 salts tried, standard deviation 1.4 points; chance is 22.6%), which
    is the size of the effects the benchmark is meant to resolve. The benchmarks therefore pin the true answer
    with `balanced_slots`: within every group of items with the same number of options, the items are walked in
    the order of their own hashes and the slots are dealt out cyclically. Every position then holds the true
    answer equally often, to within one item per group ("always A" 22.5%, "always B" 22.8%). The slot of an item
    is thus a function of its id *and of the ids in its group*, not of its id alone, and never of a system; the
    benchmarks compute it over the whole dataset before any sub-sampling, so that an item is shown with the same
    option order in every run whatever the sample, and every result stores the order it was scored under.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

from .mathnorm import extract_boxed

__all__ = [
    "BOXED_INSTRUCTION",
    "BUDGETS",
    "INSTRUCTIONS",
    "KINDS",
    "LETTERS",
    "LETTER_INSTRUCTION",
    "SHUFFLE_SALT",
    "YES_NO_INSTRUCTION",
    "balanced_slots",
    "format_options",
    "label_instruction",
    "letter_prompt",
    "option_order",
    "parse_answer",
    "parse_boxed",
    "parse_label",
    "parse_letter",
    "parse_yes_no",
    "with_instruction",
]

# ---- the instructions, verbatim, and the answer budgets in new tokens ------------------------------------------
YES_NO_INSTRUCTION = "Answer with one word: Yes or No."
LETTER_INSTRUCTION = "Answer with the letter only."
BOXED_INSTRUCTION = "Give only the final answer in \\boxed{}."

KINDS = ("yes_no", "letter", "boxed")
INSTRUCTIONS = {"yes_no": YES_NO_INSTRUCTION, "letter": LETTER_INSTRUCTION, "boxed": BOXED_INSTRUCTION}
BUDGETS = {"yes_no": 16, "letter": 16, "boxed": 48}

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
SHUFFLE_SALT = "scar-direct-v1"


# ---------------------------------------------------------------------------------------------- prompts
def label_instruction(labels: Sequence[str]) -> str:
    """The one-word instruction for a set of labels: `("Yes", "No")` gives `YES_NO_INSTRUCTION`, three labels
    give "Answer with one word: A, B or C."."""
    labels = [str(label) for label in labels]
    if len(labels) < 2:
        raise ValueError("a label instruction needs at least two labels")
    return f"Answer with one word: {', '.join(labels[:-1])} or {labels[-1]}."


def with_instruction(question: str, kind: str) -> str:
    """The user turn of a direct item: the question, an empty line, the instruction of `kind`."""
    if kind not in INSTRUCTIONS:
        raise ValueError(f"unknown answer kind {kind!r}; known: {', '.join(KINDS)}")
    return f"{question.strip()}\n\n{INSTRUCTIONS[kind]}"


def format_options(options: Sequence[str]) -> str:
    """One option per line: `"A. <text>"`, `"B. <text>"`, ..."""
    if not 2 <= len(options) <= len(LETTERS):
        raise ValueError(f"need between 2 and {len(LETTERS)} options, got {len(options)}")
    return "\n".join(f"{LETTERS[index]}. {str(option).strip()}" for index, option in enumerate(options))


def letter_prompt(question: str, options: Sequence[str]) -> str:
    """The user turn of a lettered multiple-choice item (the options in the order given)."""
    return f"{question.strip()}\n\n{format_options(options)}\n\n{LETTER_INSTRUCTION}"


# ---------------------------------------------------------------------------------------------- option order
def _digest(*parts: object) -> bytes:
    return hashlib.sha256("|".join(str(part) for part in parts).encode("utf-8")).digest()


def option_order(
    key: str, count: int, *, anchor: int | None = None, slot: int | None = None, salt: str = SHUFFLE_SALT
) -> list[int]:
    """Deterministic order of `count` options for the item `key`: `order[i]` is the original index of the option
    shown at position `i`. With `anchor` and `slot`, option `anchor` is shown at position `slot` and the others
    keep their hash order around it."""
    if count < 1:
        raise ValueError("count must be positive")
    order = sorted(range(count), key=lambda index: _digest(salt, key, index))
    if (anchor is None) != (slot is None):
        raise ValueError("give both anchor and slot, or neither")
    if anchor is not None and slot is not None:
        if not (0 <= anchor < count and 0 <= slot < count):
            raise ValueError(f"anchor {anchor} / slot {slot} outside 0..{count - 1}")
        order.remove(anchor)
        order.insert(slot, anchor)
    return order


def balanced_slots(keys: Sequence[str], counts: Sequence[int], *, salt: str = SHUFFLE_SALT) -> list[int]:
    """A slot in `0..counts[i] - 1` for every item so that, among the items with the same count, every slot is
    used equally often (the numbers differ by at most one).

    The items of a group are walked in the order of the hashes of their keys and the slots are dealt out
    cyclically, starting at a slot derived from the salt and the count (so the surplus of an uneven group does
    not always go to the first position). The result depends on the set of keys, not on their order."""
    if len(keys) != len(counts):
        raise ValueError("keys and counts must have the same length")
    if len(set(keys)) != len(keys):
        raise ValueError("keys must be unique")
    groups: dict[int, list[int]] = {}
    for index, count in enumerate(counts):
        if count < 1:
            raise ValueError("counts must be positive")
        groups.setdefault(int(count), []).append(index)
    slots = [0] * len(keys)
    for count, members in groups.items():
        start = int.from_bytes(_digest(salt, "start", count)[:8], "big") % count
        for rank, index in enumerate(sorted(members, key=lambda i: _digest(salt, "slot", keys[i]))):
            slots[index] = (start + rank) % count
    return slots


# ---------------------------------------------------------------------------------------------- parsers
_WRAPPER = re.compile(r"\\(?:boxed|text|textbf|textit|mathrm|mathbf|mathit)\s*\{([^{}]*)\}")
_QUOTES = "\"'“”‘’«»"
_EDGE_QUOTE = re.compile(rf"(?<![A-Za-z0-9])[{_QUOTES}]+|[{_QUOTES}]+(?![A-Za-z0-9])")
_EDGE_UNDERSCORE = re.compile(r"(?<![A-Za-z0-9])_+|_+(?![A-Za-z0-9])")
_HEADING = re.compile(r"(?m)^[ \t]*#+[ \t]*")
# what may follow a label or a letter that is given as the answer
_AFTER = re.compile(r"(?:\s*$|\s*[.,;:!?)\]—–(]|\s+-(?:\s|$)|[ \t]*\n|\s+(?:because|since)\b)", re.IGNORECASE)
# "the answer is", "Answer:", "the answer to the question is", "so the answer, then, is": the noun, at most a short
# fixed filler, then a copula or a colon. Nothing freer: "the answer depends on whether there is" is not a lead-in.
_FILLER = (
    r"(?:\s+(?:to|for)\s+(?:the|this|that|your)\s+(?:question|problem|query|prompt))?"
    r"(?:\s*,?\s*(?:then|therefore|thus|here|however)\s*,?)?"
)
_COPULA = r"\s*(?:\b(?:is|was|would be|will be|should be|must be)\b|[:=]|[-–—](?=\s))"
_SAY = (
    r"\bI(?:\s+(?:would|will|must|should|have to)|'d)?"
    r"\s+(?:say|answer|go with|choose|pick|select|conclude|think|believe)\b"
)
_SAID = r"(?:\s*[:,])?(?:\s+that)?(?:\s+(?:it\s+is|it's|the\s+answer\s+is))?"  # "I think that it is", "I'd say:"
# a line of its own that announces the answer ("## Short answer", "Final answer"), the answer on the next line
_TITLE = r"(?:^|\n)[ \t]*(?:(?:the|my|short|final|direct|brief|quick)[ \t]+)*(?:answer|verdict|conclusion)[ \t]*\n"
_LEAD_IN = re.compile(
    r"(?:"
    rf"\b(?:answer|verdict|conclusion){_FILLER}{_COPULA}"
    rf"|{_SAY}{_SAID}"
    rf"|{_TITLE}"
    r")[\s:=\-–—(\[]*$",
    re.IGNORECASE,
)
_LETTER_LEAD_IN = re.compile(
    r"(?:"
    rf"\b(?:answer|option|choice|letter){_FILLER}{_COPULA}"
    r"|\b(?:option|choice|letter)\b"
    rf"|{_SAY}{_SAID}(?:\s+(?:option|choice|letter))?"
    rf"|{_TITLE}"
    r")[\s:=\-–—(\[]*$",
    re.IGNORECASE,
)
# A second label attached to a given one: punctuation or a dash at most, then one or more connectives
# ("or", "and", ",", "/", "&"), then the other label: "Yes, no", "Yes, and no", "Yes — and no", "Yes (or no)".
_ATTACHED = re.compile(r"[\s.;:!?)\](\[—–\-]*(?:(?:\b(?:or|and)\b|[,/&])[\s(\[—–\-]*)+", re.IGNORECASE)
_LETTER = re.compile(r"(?<![A-Za-z0-9])([A-Z])(?![A-Za-z0-9])")
_LETTER_PAIR = re.compile(
    r"(?<![A-Za-z0-9])\(?([A-Z])\)?[.)]?\s*(?:,|/|&|\band\b|\bor\b)\s*\(?([A-Z])\)?(?![A-Za-z0-9])", re.IGNORECASE
)
_WHOLE_LETTER = re.compile(r"[\s(\[]*([A-Za-z])[\s)\].:,;!]*")
_OPENING_LETTER = re.compile(r"[\s(\[]*([A-Z])(?:\)|\])?(?:[.):,]|\s+[-–—](?:\s|$)|\s*[—–]|[ \t]*\n)")


def _plain(text: str) -> str:
    """`text` without markdown emphasis, code ticks, headings, quotation marks, `$` and one level of `\\boxed{}` /
    `\\text{}` wrappers; spaces collapsed, line breaks kept."""
    text = str(text)
    for _ in range(4):  # nested wrappers such as \boxed{\text{No}}
        text, changed = _WRAPPER.subn(r"\1", text)
        if not changed:
            break
    text = text.replace("*", "").replace("`", "").replace("$", "")
    text = _HEADING.sub("", text)
    text = _EDGE_UNDERSCORE.sub("", _EDGE_QUOTE.sub("", text))
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    return text.strip()


def parse_label(text: str, labels: Sequence[str]) -> str | None:
    """The label a short answer gives (the matching element of `labels`), or `None`.

    The answer is the one label that stands where an answer stands (see the module docstring). `None` when no
    label is given, when two different labels are given, when a different label is attached to the given one by
    a connective ("Yes, no", "Yes — and no"), or when the text is empty. A different label that only occurs in
    the text that follows does not void the answer. Matching ignores case and markup.
    """
    plain = _plain(text)
    if not plain:
        return None
    spans: list[tuple[int, int, int]] = []  # (start, end, label) of every occurrence of a label
    for index in sorted(range(len(labels)), key=lambda i: -len(str(labels[i]))):  # longer labels claim their span
        words = [re.escape(word) for word in str(labels[index]).split()]
        if not words:
            raise ValueError("labels must not be empty")
        pattern = re.compile(r"(?<![A-Za-z0-9])" + r"\s+".join(words) + r"(?![A-Za-z0-9])", re.IGNORECASE)
        for match in pattern.finditer(plain):
            if not any(match.start() < end and start < match.end() for start, end, _ in spans):
                spans.append((match.start(), match.end(), index))
    given = []
    for start, end, index in sorted(spans):
        before = plain[:start]
        opens = not re.search(r"[A-Za-z0-9]", before)
        if (opens or _LEAD_IN.search(before)) and _AFTER.match(plain, end):
            given.append((end, index))
    answers = {index for _, index in given}
    if len(answers) != 1:
        return None  # no label is given as the answer, or two different ones are
    for end, index in given:
        attached = _ATTACHED.match(plain, end)
        if attached and any(
            other != index and start == attached.end() and _AFTER.match(plain, stop) for start, stop, other in spans
        ):
            return None  # "Yes, no": the other label stands right behind it as an answer of its own
    return labels[answers.pop()]


def parse_yes_no(text: str) -> str | None:
    """`"yes"`, `"no"` or `None` for an answer to "Answer with one word: Yes or No."."""
    return parse_label(text, ("yes", "no"))


def parse_letter(text: str, count: int) -> str | None:
    """The option letter (`"A"` .. the `count`-th letter) a short answer gives, or `None`.

    `None` when no letter stands where an answer stands, when two different letters are given, when the letter is
    beyond the `count` options, or when the text is empty.
    """
    if not 1 <= count <= len(LETTERS):
        raise ValueError(f"count must be between 1 and {len(LETTERS)}")
    plain = _plain(text)
    if not plain:
        return None
    found: set[str] = set()
    whole = _WHOLE_LETTER.fullmatch(plain)
    if whole:
        found.add(whole.group(1).upper())
    opening = _OPENING_LETTER.match(plain)
    if opening:
        found.add(opening.group(1))
    for match in _LETTER.finditer(plain):
        if _LETTER_LEAD_IN.search(plain[: match.start()]) and _AFTER.match(plain, match.end()):
            found.add(match.group(1))
    if found:
        for pair in _LETTER_PAIR.finditer(plain):  # "A or B", "A, C", "B and D": more than one answer
            first, second = pair.group(1), pair.group(2)
            if first.isupper() and second.isupper() and first != second and (first in found or second in found):
                found.update((first, second))
    if len(found) != 1:
        return None
    letter = next(iter(found))
    return letter if LETTERS.index(letter) < count else None


def parse_boxed(text: str) -> str | None:
    """Content of the last `\\boxed{...}` of the answer, or `None` when there is none or it is empty."""
    content = extract_boxed(str(text))
    if content is None or not content.strip():
        return None
    return content.strip()


def parse_answer(kind: str, text: str, *, count: int | None = None) -> str | None:
    """Parse `text` as an answer of `kind` (`count`: the number of options of a `"letter"` item)."""
    if kind == "yes_no":
        return parse_yes_no(text)
    if kind == "letter":
        if count is None:
            raise ValueError("a letter answer needs the number of options")
        return parse_letter(text, count)
    if kind == "boxed":
        return parse_boxed(text)
    raise ValueError(f"unknown answer kind {kind!r}; known: {', '.join(KINDS)}")
