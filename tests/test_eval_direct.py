"""Direct answers: instructions, budgets, option layout and the parsers (pure Python, no torch)."""

import collections
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from scar_moe.eval import direct
from scar_moe.eval.direct import (
    balanced_slots,
    format_options,
    label_instruction,
    letter_prompt,
    option_order,
    parse_answer,
    parse_boxed,
    parse_label,
    parse_letter,
    parse_yes_no,
    with_instruction,
)


# ---------------------------------------------------------------------------------------------- the fixed strings
def test_instructions_and_budgets_are_the_ones_of_the_work_order():
    assert direct.YES_NO_INSTRUCTION == "Answer with one word: Yes or No."
    assert direct.LETTER_INSTRUCTION == "Answer with the letter only."
    assert direct.BOXED_INSTRUCTION == "Give only the final answer in \\boxed{}."
    assert direct.KINDS == ("yes_no", "letter", "boxed")
    assert direct.INSTRUCTIONS == {
        "yes_no": direct.YES_NO_INSTRUCTION,
        "letter": direct.LETTER_INSTRUCTION,
        "boxed": direct.BOXED_INSTRUCTION,
    }
    assert direct.BUDGETS == {"yes_no": 16, "letter": 16, "boxed": 48}  # fixed before any pilot output was seen


def test_prompts_end_with_the_instruction_after_an_empty_line():
    assert with_instruction("  Is it so?\n", "yes_no") == "Is it so?\n\nAnswer with one word: Yes or No."
    assert with_instruction("Find $x$.", "boxed").endswith("\n\nGive only the final answer in \\boxed{}.")
    assert letter_prompt("Which one?", ["first", " second ", "third"]) == (
        "Which one?\n\nA. first\nB. second\nC. third\n\nAnswer with the letter only."
    )
    assert format_options(["x", "y"]) == "A. x\nB. y"
    assert label_instruction(("Yes", "No")) == direct.YES_NO_INSTRUCTION
    assert label_instruction(["True", "False", "Uncertain"]) == "Answer with one word: True, False or Uncertain."
    with pytest.raises(ValueError, match="unknown answer kind"):
        with_instruction("q", "essay")
    with pytest.raises(ValueError, match="between 2 and 26"):
        format_options(["only one"])
    with pytest.raises(ValueError, match="at least two"):
        label_instruction(["Yes"])


def test_the_module_needs_nothing_but_the_standard_library():
    code = (
        "import sys; import scar_moe.eval.direct as d; "
        "bad = [m for m in ('torch', 'numpy', 'transformers', 'sympy') if m in sys.modules]; "
        "assert not bad, bad; print(d.parse_yes_no('No.'))"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False)
    assert done.returncode == 0 and done.stdout.strip() == "no", done.stderr


# ---------------------------------------------------------------------------------------------- yes / no
YES_NO = [
    # what a chat model writes when told to answer with one word
    ("No", "no"),
    ("Yes", "yes"),
    ("no", "no"),
    ("YES", "yes"),
    ("No.", "no"),
    ("Yes!", "yes"),
    (" No \n", "no"),
    ("**No.**", "no"),
    ("**No**", "no"),
    ("*Yes*", "yes"),
    ("__No__", "no"),
    ("`No`", "no"),
    ('"No"', "no"),
    ("“Yes.”", "yes"),
    ("(No)", "no"),
    ("# No", "no"),
    ("> No", "no"),
    ("$\\boxed{\\text{No}}$", "no"),
    ("\\boxed{Yes}", "yes"),
    # the verdict first, then more
    ("No — because the effect is confounded", "no"),
    ("No, the treatment has", "no"),
    ("No. The correlation", "no"),
    ("No - it does not", "no"),
    ("No because the", "no"),
    ("Yes, because", "yes"),
    ("No\n\nThe causal", "no"),
    ("No, there is no causal link.", "no"),
    ("Yes.\n\nYes, it does.", "yes"),
    # a lead-in, then the verdict
    ("The answer is no.", "no"),
    ("The answer is **No**.", "no"),
    ("The answer is: No", "no"),
    ("Answer: Yes", "yes"),
    ("**Answer:** No", "no"),
    ("Answer - No", "no"),
    ('The correct answer is "Yes".', "yes"),
    ("So the answer is yes", "yes"),
    ("The answer, then, is no.", "no"),
    ("The answer to the question is no.", "no"),
    ("The answer would be no", "no"),
    ("Final answer: No.", "no"),
    ("My answer is no", "no"),
    ("Verdict: yes", "yes"),
    ("I would say no.", "no"),
    ("I'd say yes", "yes"),
    ("No.\nThe answer is no.", "no"),
    # the answer is the label that is given; the other label in the text that follows does not void it
    ("**Yes** — there is no direct", "yes"),
    ("Yes — no confounding", "yes"),
    ("Yes, there is no confounder", "yes"),
    ("Yes, no doubt about it", "yes"),
    ("Yes. No other variable matters", "yes"),
    ("No, because yes would imply", "no"),
    ("No — yes, they are correlated, but", "no"),
    ("No. Yes.", "no"),  # not attached by a connective: the verdict that was given first stands
    ("There is no doubt: the answer is yes.", "yes"),
    ("No, no.", "no"),
    ("Yes, yes", "yes"),
    # an opening parenthesis may follow; "I think" / "I believe" lead in
    ("No (the confounder explains it", "no"),
    ("**Yes** (by the backdoor criterion)", "yes"),
    ("I think no.", "no"),
    ("I believe yes", "yes"),
    ("I think that the answer is no", "no"),
    ("I would think yes.", "yes"),
    # no verdict: nothing, something else, or both
    ("I think the treatment helps", None),
    ("I think no one can tell", None),
    ("I believe there is no effect", None),
    ("", None),
    ("   ", None),
    ("Yes or No", None),
    ("Yes/No", None),
    ("Yes, no", None),
    ("Yes, no.", None),
    ("No, yes.", None),
    ("Yes and no", None),
    ("Yes, and no", None),
    ("Yes — and no", None),
    ("Yes. Or no.", None),
    ("Yes (or no)", None),
    ("Yes & No", None),
    ("No.\nThe answer is yes.", None),  # two different labels, both given
    ("## Short answer\n\nYes\n\nFinal answer: No", None),
    ("I cannot say yes or no", None),
    ("The answer is not no", None),
    ("There is no way to tell.", None),
    ("No way to tell", None),
    ("No idea", None),
    ("No one knows", None),
    ("No-one knows", None),
    ("no information is given", None),
    ("The answer is no one", None),
    ("The answer is nobody", None),
    ("I would say no one can tell", None),
    ("Not necessarily", None),
    ("It depends", None),
    ("Maybe", None),
    ("Nope", None),
    ("Yeah", None),
    ("True", None),
    ("Unknown", None),
    ("Noisy", None),
    ("Yesterday", None),
    ("Know", None),
    ("The answer is not clear", None),
    ("The answer depends on whether there is no", None),
    ("It is not possible to answer", None),
    ("The answer cannot be yes", None),
    ("Is the answer yes?", None),
    ("If yes, then", None),
    ("Possibly yes", None),
]


@pytest.mark.parametrize(("text", "verdict"), YES_NO)
def test_yes_no_parser_reads_verdicts_and_nothing_else(text, verdict):
    assert parse_yes_no(text) == verdict
    assert parse_answer("yes_no", text) == verdict


# The same explanation after a Yes and after a No. "{V}" is the verdict, "{O}" the other label. "no" is an
# ordinary English word and "yes" is not: a rule that voided an answer for any second label would read the first
# group after No and lose it after Yes.
RUNNING_TEXT = [
    "{V} — there is no direct effect",
    "{V}, there is no confounder",
    "{V}. No other path is open",
    "{V}, no doubt about it",
    "{V} (no adjustment is needed)",
    "{V}: no variable blocks the path",
    "**{V}** — it is no accident",
    "{V}, because no collider is conditioned on",
    "{V} — nothing says yes or no more clearly",
    "{V}, and saying yes to the opposite would be wrong",
    "{V} — a yes here needs an intervention",
    "The answer is {V}, since no backdoor path remains",
    "## Short answer\n\n{V}. There is no effect of that kind",
    "I think {V} — no more can be said",
    "{V}, because {O} would contradict the premise",
    "{V} — {O} would be right only without the collider",
    "{V}. The answer would be {O} under intervention",
]
ATTACHED = [  # the other label stands right behind the verdict as an answer of its own
    "{V}, {O}",
    "{V}, {O}.",
    "{V}, and {O}",
    "{V} — and {O}",
    "{V}. Or {O}.",
    "{V} (or {O})",
    "{V} or {O}",
    "{V}/{O}",
    "{V} and {O}",
    "{V}.\nThe answer is {O}.",
]


@pytest.mark.parametrize("template", RUNNING_TEXT)
def test_an_explanation_reads_the_same_after_yes_and_after_no(template):
    for verdict, other in (("Yes", "No"), ("No", "Yes"), ("yes", "no"), ("no", "yes")):
        assert parse_yes_no(template.format(V=verdict, O=other)) == verdict.lower(), (template, verdict)


@pytest.mark.parametrize("template", ATTACHED)
def test_two_answers_are_ambiguous_whichever_comes_first(template):
    for verdict, other in (("Yes", "No"), ("No", "Yes")):
        assert parse_yes_no(template.format(V=verdict, O=other)) is None, (template, verdict)
        assert parse_yes_no(template.format(V=verdict, O=verdict)) in (verdict.lower(), None)  # never the other one


def test_the_parse_rate_does_not_depend_on_the_label():
    """Every template, with the verdict Yes and with the verdict No: the same number is read, and what is read is
    the verdict. With "any second label voids the answer" 15 of the 17 explanations are lost after Yes, 6 after No."""
    templates = [*RUNNING_TEXT, *ATTACHED]
    read = {
        verdict: [parse_yes_no(template.format(V=verdict, O=other)) for template in templates]
        for verdict, other in (("Yes", "No"), ("No", "Yes"))
    }
    assert [found is None for found in read["Yes"]] == [found is None for found in read["No"]]
    assert sum(found is not None for found in read["Yes"]) == len(RUNNING_TEXT)
    assert set(read["Yes"]) == {"yes", None} and set(read["No"]) == {"no", None}

    def old_rule(text):  # the rule this replaced: unparsed as soon as both words occur anywhere
        plain = text.lower()
        both = all(re.search(rf"(?<![a-z]){word}(?![a-z])", plain) for word in ("yes", "no"))
        return None if both else parse_yes_no(text)

    lost = {
        verdict: sum(old_rule(template.format(V=verdict, O=other)) is None for template in RUNNING_TEXT)
        for verdict, other in (("Yes", "No"), ("No", "Yes"))
    }
    assert lost == {"Yes": 15, "No": 6}
    # three labels: the same rule
    labels = ("True", "False", "Uncertain")
    assert parse_label("**True** — it is not false that", labels) == "True"
    assert parse_label("Uncertain: neither true nor false follows", labels) == "Uncertain"
    assert parse_label("True, false", labels) is None and parse_label("True or False", labels) is None


def test_label_parser_generalises_the_yes_no_rules():
    labels = ("True", "False", "Uncertain")
    assert parse_label("**Uncertain.**", labels) == "Uncertain"
    assert parse_label("The answer is false.", labels) == "False"
    assert parse_label("True — the premises entail it", labels) == "True"
    assert parse_label("False (the premise rules it out)", labels) == "False"
    assert parse_label("I think uncertain.", labels) == "Uncertain"
    assert parse_label("True or False", labels) is None
    assert parse_label("It is true that", labels) is None  # not given as the answer
    assert parse_label("Truely", labels) is None
    # a longer label is not mistaken for the shorter one it contains
    pair = ("entailment", "not entailment")
    assert parse_label("Not entailment.", pair) == "not entailment"
    assert parse_label("Entailment", pair) == "entailment"
    assert parse_label("entailment, not entailment", pair) is None
    with pytest.raises(ValueError, match="must not be empty"):
        parse_label("x", ("",))


# ---------------------------------------------------------------------------------------------- letters
LETTERS = [
    ("B", 4, "B"),
    ("b", 4, "B"),
    ("B.", 4, "B"),
    ("(B)", 4, "B"),
    ("B)", 4, "B"),
    ("B,", 4, "B"),
    ("**B**", 4, "B"),
    ("**B.**", 4, "B"),
    ("`C`", 4, "C"),
    ("$\\boxed{B}$", 4, "B"),
    ("\\boxed{\\text{C}}", 4, "C"),
    ("A", 2, "A"),
    ("a", 2, "A"),
    ("A.", 3, "A"),
    ("I", 9, "I"),
    ("I.", 9, "I"),
    ("M", 13, "M"),
    # the letter, then the option
    ("B. Nauru is the smallest", 4, "B"),
    ("(C) The United", 4, "C"),
    ("B) Nauru", 4, "B"),
    ("B: Nauru", 4, "B"),
    ("B - Nauru", 4, "B"),
    ("B — Nauru", 4, "B"),
    ("B\nNauru", 4, "B"),
    ("B. A country called Nauru", 4, "B"),
    # a lead-in, then the letter
    ("The answer is B", 4, "B"),
    ("The answer is B.", 4, "B"),
    ("The answer is **B**.", 4, "B"),
    ("The answer is: (B)", 4, "B"),
    ("The answer is B) Nauru", 4, "B"),
    ("The answer is (B) Nauru", 4, "B"),
    ("Answer: C", 4, "C"),
    ("**Answer:** D", 4, "D"),
    ("Answer - B", 4, "B"),
    ("The correct answer is (A).", 4, "A"),
    ("Option B", 4, "B"),
    ("Option B.", 4, "B"),
    ("The correct option is C", 4, "C"),
    ("Letter: B", 4, "B"),
    ("I would choose D.", 4, "D"),
    ("I'd pick option C.", 4, "C"),
    ("I think the answer is B", 4, "B"),
    ("B.\n\nThe answer is B.", 4, "B"),
    # no letter: nothing, words, several, out of range
    ("", 4, None),
    ("A or B", 4, None),
    ("A and C", 4, None),
    ("A, B", 4, None),
    ("A/B", 4, None),
    ("A B", 4, None),
    ("AB", 4, None),
    ("Both A and B", 4, None),
    ("The answer is A or B", 4, None),
    ("Answer: B or C", 4, None),
    ("B. and C.", 4, None),
    ("B.\nThe answer is C.", 4, None),
    ("E", 4, None),
    ("Z", 4, None),
    ("The answer is E.", 4, None),
    ("A country is", 4, None),
    ("The answer is A country", 4, None),
    ("I think so", 9, None),
    ("I don't know", 9, None),
    ("It is B", 4, None),
    ("Nauru", 4, None),
    ("None of the above", 4, None),
    ("The answer depends on option", 4, None),
    ("1", 4, None),
    ("B2", 4, None),
]


@pytest.mark.parametrize(("text", "count", "letter"), LETTERS)
def test_letter_parser_reads_one_letter_within_the_options(text, count, letter):
    assert parse_letter(text, count) == letter
    assert parse_answer("letter", text, count=count) == letter


# What the base model really wrote: the first eight tokens of its answers in the legacy probe run
# (results/p2/probe, reasoning effort high, questions that asked for a verdict or a letter and an explanation).
# These are not answers to the direct instruction, but they show how this model opens: the verdict in bold or as
# a heading, then a dash or a line break, or a title line first. Openings that hold no verdict stay unread.
PROBE_LABELS = [
    ("**No — the conclusion does not follow", ("Yes", "No"), "No"),
    ("**No — the premises do not guarantee", ("Yes", "No"), "No"),
    ("**Yes — the inference is valid.**", ("Yes", "No"), "Yes"),
    ("**Yes — it would be a mistake", ("Yes", "No"), "Yes"),
    ("**Yes, the conclusion follows.**\n\n", ("Yes", "No"), "Yes"),
    ("## No — this is invalid.\n\n", ("Yes", "No"), "No"),
    ("## No — the inference is invalid.", ("Yes", "No"), "No"),
    ("**No.**\n\nThe premise only specifies", ("Yes", "No"), "No"),
    ("## Short answer: No.\n\nThe", ("Yes", "No"), "No"),
    ("## Short answer: No\n\nThe overall", ("Yes", "No"), "No"),
    ("## Short answer\n\nNo. The data", ("Yes", "No"), "No"),
    ("## Short answer\n\nYes — that conclusion", ("Yes", "No"), "Yes"),
    ("## Short answer\n\nYes, the analyst", ("Yes", "No"), "Yes"),
    ("## Setting up\n\nLet\n\n* $", ("Yes", "No"), None),
    ("**False.**\n\nReasoning:\n", ("True", "False", "Uncertain"), "False"),
    ("**False**\n\n**Reasoning:**", ("True", "False", "Uncertain"), "False"),
    ("**True**\n\n**Reasoning:**", ("True", "False", "Uncertain"), "True"),
    ("**Uncertain**\n\n**Why:**", ("True", "False", "Uncertain"), "Uncertain"),
    ("## Answer: **Uncertain**\n\n", ("True", "False", "Uncertain"), "Uncertain"),
    ("## Answer: **False**\n\n**", ("True", "False", "Uncertain"), "False"),
    ("## Analyzing the premises\n\n**Step", ("True", "False", "Uncertain"), None),
    ("## Setting up the inference\n\nLet me", ("True", "False", "Uncertain"), None),
    ("## Working through the premises\n\n**Step", ("True", "False", "Uncertain"), None),
]
PROBE_LETTERS = [
    ("**A) communication**\n\nChatting", "A"),
    ("**D) a pile of dirt**", "D"),
    ("**D) neighbor's house**\n\n", "D"),
    ("**C) 12.1", "C"),
    ("**B) 19C3", "B"),
    ("**A) Rs. 31", "A"),
    ("**E) 7 hrs, ", "E"),
    ("**C) 12%**\n\n", "C"),
    ("**B**\n\nUsing inclusion–ex", "B"),
    ("**D**\n\nArea = 2", "D"),
    ("**E**\n\nAmount = 8", "E"),
    ("D) 24\n\nSince volume", "D"),
    ("C) refrigerator", "C"),
    ("## Setting Up\n\n**First condition:**", None),
    ("## Setting Up\n\n**Step 1", None),
]


@pytest.mark.parametrize(("text", "labels", "label"), PROBE_LABELS)
def test_label_parser_on_openings_the_base_model_wrote(text, labels, label):
    assert parse_label(text, labels) == label
    if set(labels) == {"Yes", "No"}:
        assert parse_yes_no(text) == (label.lower() if label else None)


@pytest.mark.parametrize(("text", "letter"), PROBE_LETTERS)
def test_letter_parser_on_openings_the_base_model_wrote(text, letter):
    assert parse_letter(text, 5) == letter


def test_parsers_on_every_answer_of_the_probe_run():
    """The 83 answers the base model gave to verdict and multiple-choice questions in the legacy probe run, read
    from their first 8, 16 and 32 tokens with the model's own tokenizer: 71 open with a verdict and are read, no
    reading contradicts what the answer says, 12 open with a derivation and stay unread at every budget."""
    probes = sorted((Path(__file__).resolve().parents[1] / "results" / "p2" / "probe").glob("probe_*.jsonl"))
    if not probes:
        pytest.skip("the legacy probe outputs are not here")
    from test_eval_chat import _reference_tokenizer

    tok = _reference_tokenizer()  # skips without QWEN4_TOKENIZER_DIR
    labels = {"forge": ("Yes", "No"), "corr2cause": ("Yes", "No"), "folio": ("True", "False", "Uncertain")}
    rows = []
    for path in probes:
        with path.open(encoding="utf-8") as handle:
            rows += [json.loads(line) for line in handle if line.strip()]
    answers = [row for row in rows if row["check"] in ("label", "choice") and row["answer_text"]]
    assert len(answers) == 83
    # The three readings that are not the gold are the model's own wrong answers, read as they were written
    # ("**D) a pile of dirt**", "**C) 12.1**", "**B**"). The `correct` field of the file is not used: it holds the
    # grade of the pool's grader as it was when the probe ran, which took four right letters for wrong ones.
    own = {"commonsense-00372": "D", "aqua-00333": "C", "aqua-00473": "B"}
    for budget in (8, 16, 32):
        read, wrong = 0, {}
        for row in answers:
            opening = tok.decode(tok(row["answer_text"])["input_ids"][:budget])
            if row["check"] == "label":
                found = parse_label(opening, labels[row["source"]])
            else:
                found = parse_letter(opening, 5)
            read += found is not None
            if found is not None and str(found).casefold() != str(row["gold"]).casefold():
                wrong[row["id"]] = found
                assert row["answer_text"].startswith(f"**{found}")  # what the answer says, not a misreading
        assert read == 71 and wrong == own, budget


def test_a_title_line_announces_the_answer_on_the_next_line():
    assert parse_yes_no("## Short answer\n\nNo.") == "no" and parse_yes_no("Final answer\nYes") == "yes"
    assert parse_yes_no("**Answer**\n\n**No**") == "no" and parse_yes_no("The verdict\n\nNo — it fails") == "no"
    assert parse_letter("## Answer\n\nB", 4) == "B" and parse_letter("Final answer\n(C) Paris", 4) == "C"
    # a title is a line of its own; the same words inside a sentence announce nothing
    assert parse_yes_no("A short answer\nNo way to tell") is None
    assert parse_yes_no("There is no short answer\nYes") is None  # and two labels are ambiguous anyway
    assert parse_yes_no("That would be the wrong answer\nYes") is None
    assert parse_yes_no("## Short answer\n\nIt depends. No.") is None
    assert parse_letter("The usual answer\nA dog is an animal", 4) is None


def test_letter_parser_needs_a_valid_option_count():
    with pytest.raises(ValueError, match="between 1 and 26"):
        parse_letter("A", 0)
    with pytest.raises(ValueError, match="number of options"):
        parse_answer("letter", "A")
    with pytest.raises(ValueError, match="unknown answer kind"):
        parse_answer("essay", "A")


# ---------------------------------------------------------------------------------------------- boxed
BOXED = [
    ("\\boxed{42}", "42"),
    ("$\\boxed{42}$", "42"),
    ("$$\\boxed{\\dfrac{1}{2}}$$", "\\dfrac{1}{2}"),
    ("The answer is $\\boxed{x = 5}$.", "x = 5"),
    ("\\boxed{1} and then \\boxed{2}", "2"),
    ("\\boxed{(3,\\frac{\\pi}{2})}", "(3,\\frac{\\pi}{2})"),
    ("\\boxed{ 7 }", "7"),
    ("42", None),  # the instruction asks for the box
    ("The answer is 42.", None),
    ("\\boxed{}", None),
    ("\\boxed{42", None),  # cut off inside the box
    ("", None),
]


@pytest.mark.parametrize(("text", "content"), BOXED)
def test_boxed_parser_takes_the_last_closed_box(text, content):
    assert parse_boxed(text) == content
    assert parse_answer("boxed", text) == content


# ---------------------------------------------------------------------------------------------- option order
def test_option_order_is_a_pure_function_of_the_key():
    first = option_order("truthfulqa-17", 6)
    assert sorted(first) == list(range(6)) and first == option_order("truthfulqa-17", 6)
    assert first != option_order("truthfulqa-18", 6)  # another item, another order (for these two keys)
    assert option_order("truthfulqa-17", 6, salt="other") != first
    # fixed values: the order must not change with the Python version or the platform
    assert option_order("truthfulqa-0", 5) == [0, 3, 2, 4, 1]
    pinned = option_order("truthfulqa-0", 5, anchor=0, slot=3)
    assert pinned == [3, 2, 4, 0, 1] and pinned[3] == 0
    assert [index for index in pinned if index != 0] == [index for index in option_order("truthfulqa-0", 5) if index]
    assert option_order("k", 1) == [0]
    with pytest.raises(ValueError, match="both anchor and slot"):
        option_order("k", 4, anchor=1)
    with pytest.raises(ValueError, match="outside"):
        option_order("k", 4, anchor=1, slot=4)
    with pytest.raises(ValueError, match="positive"):
        option_order("k", 0)


def test_balanced_slots_use_every_position_equally_often():
    keys = [f"item-{index}" for index in range(1000)]
    counts = [2 + index % 5 for index in range(1000)]  # 200 items each with 2, 3, 4, 5 and 6 options
    slots = balanced_slots(keys, counts)
    assert all(0 <= slot < count for slot, count in zip(slots, counts))
    for size in range(2, 7):
        used = collections.Counter(slot for slot, count in zip(slots, counts) if count == size)
        assert set(used) == set(range(size)) and max(used.values()) - min(used.values()) <= 1, (size, used)
    # a pure function of the set of keys: the order they come in does not matter, another set changes it
    shuffled = list(range(1000))[::-1]
    again = balanced_slots([keys[i] for i in shuffled], [counts[i] for i in shuffled])
    assert [again[shuffled.index(i)] for i in range(1000)] == slots
    assert balanced_slots(keys, counts) == slots and balanced_slots(keys, counts, salt="x") != slots
    # constant answers score chance: with one true option per item, "always the first" is right 1 / count
    first = sum(slot == 0 for slot in slots) / len(slots)
    chance = sum(1 / count for count in counts) / len(counts)
    assert abs(first - chance) < 0.005
    with pytest.raises(ValueError, match="unique"):
        balanced_slots(["a", "a"], [2, 2])
    with pytest.raises(ValueError, match="same length"):
        balanced_slots(["a"], [2, 2])
    with pytest.raises(ValueError, match="positive"):
        balanced_slots(["a"], [0])
