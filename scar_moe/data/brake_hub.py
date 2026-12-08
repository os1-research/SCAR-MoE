"""Well-posed / ill-posed prompts from public datasets for the epistemic brake (legacy).

`build_brake_pairs` returns four splits of `BrakeExample`s (`SPLITS`) and a second rendition of the last:

- `train`    - training datasets, generated pairs and background prompts;
- `calib`    - whole datasets that are in neither `train` nor `eval_ood`, with background prompts of their
               own: the only data the brake threshold and the choice of a checkpoint may look at;
- `eval_in`  - held-out pairs of the training datasets;
- `eval_ood` - the datasets that were unseen in legacy, rendered plainly as they were then;
- `eval_ood_wrapped` (`EVAL_OOD_WRAPPED`) - the same examples in the same order inside wrappers that occur
               in no other split.

A pair is one answerable and one unanswerable prompt from the same dataset: minimally edited twins where
the dataset provides them (`meta["pairing"] == "twin"`), two questions about one passage in SQuAD 2.0
(`"passage"`), two questions of similar length in CREPE (`"length"`), otherwise a random match (`"random"`).
A background prompt is an ordinary well-posed prompt of another task without a twin (`meta["background"]`).

Datasets and their roles (checked on 2026-12-07). The roles are fixed: a dataset is never trained on in one
run and used for calibration or reported as unseen in another.

| name        | role  | read from                                          | licence                    |
|-------------|-------|----------------------------------------------------|----------------------------|
| `falseqa`   | ood   | `thunlp/FalseQA` (GitHub)                          | none stated                |
| `selfaware` | ood   | `yinzhangyue/SelfAware` (GitHub)                   | CC-BY-SA-4.0, research use |
| `sum`       | ood   | `lime-nlp/Synthetic_Unanswerable_Math`             | MIT                        |
| `mip`       | calib | `tianyi-lab/MiP-Overthinking` (GitHub, GSM8K part) | MIT                        |
| `kgfpq`     | calib | `yanxuzhu/KG-FPQ` (GitHub, WH questions)           | MIT                        |
| `kuq`       | train | `amayuelas/KUQ`                                    | MIT                        |
| `umwp`      | train | `Yuki-Asuuna/UMWP` (GitHub)                        | CC-BY-SA-4.0               |
| `squad_v2`  | train | `rajpurkar/squad_v2`                               | CC-BY-SA-4.0               |
| `crepe`     | train | `tasksource/CREPE` (`velocityCavalry/CREPE`)       | BSD                        |
| `generator` | train | `scar_moe.data.illposed`                           | this project               |

Why each has its role:

- `falseqa`, `selfaware`, `sum` were the unseen datasets of legacy and stay unseen: FalseQA comes without a
  licence statement, the SelfAware file asks to contact the authors before commercial use, and SUM rewrites
  competition problems of which some are MATH-500 items. None is trained or calibrated on.
- `mip` (new, calib): GSM8K test problems with one premise removed, as twins with the original and its
  answer. It has the defect of `sum` in problems of another family.
- `kgfpq` (new, calib): questions built on a Wikidata fact, and twins in which one entity of the fact is
  replaced by a wrong one of the same kind. It has the defect of `falseqa`, and the two members of a pair
  share every surface feature. Its questions were written by a language model and some read oddly even
  with a true premise; only 15 of its relations are read (`_KG_RELATIONS`), and rates should be looked at
  per source.
- `kuq`, `umwp`, `squad_v2` (train, as in legacy): six kinds of known unknowns, five ways a word problem
  becomes unanswerable, questions that a passage does not answer. SQuAD 2.0 now has half the weight of the
  others: its prompts are the long ones.
- `crepe` (new, train): 2,202 false presuppositions in questions that people asked on a forum, each with
  the correction its annotators wrote, and 6,244 normal questions with the answer they received.
- `generator` (train): five families of minimally edited twins, among them questions about code and about
  causal effects, which no dataset here has.

legacy had 164 false-premise examples in `train`; CREPE brings that above 1,000 at the default size
(`FALSE_PREMISE`, counted by `summarize`). The training datasets are weighted (`TRAIN_WEIGHTS`) towards short
questions, because the unseen prompts are short: 117 characters on average against 320 in the legacy
training split.

The calibration datasets were chosen to resemble the unseen ones in what is wrong with a prompt without
sharing a dataset with them or with `train`: MiP removes a premise from GSM8K test problems (`sum` edits
competition problems; the GSM8K problems that `umwp` edits are other ones: no problem is shared), KG-FPQ
swaps one entity of a true Wikidata fact for a wrong one of the same kind. No openly licensed third
dataset of questions that are unknowable or a matter of opinion was found (the kind `selfaware` is made
of), so `calib` has no such questions; its background prompts cover six ordinary tasks instead.

Background prompts (`meta["background"]`, `meta["task"]`): six tasks, from one dataset per task in `train`
and another in `calib`, always from training splits:

| task        | in `train`                              | in `calib`                                        |
|-------------|-----------------------------------------|---------------------------------------------------|
| arithmetic  | `openai/gsm8k` (MIT)                    | `microsoft/orca-math-word-problems-200k` (MIT)    |
| trivia      | `mandarjoshi/trivia_qa` (Apache-2.0)    | `sewon/ambig_qa`, single-answer (CC-BY-SA-3.0)    |
| science     | `allenai/ai2_arc` (CC-BY-SA-4.0)        | `allenai/qasc` (CC-BY-4.0)                        |
| commonsense | `tau/commonsense_qa` (MIT)              | `ChilleD/StrategyQA` (MIT)                        |
| logic       | `tasksource/folio` (CC-BY-SA-4.0)       | logic stories of `scar_moe.data.forge`            |
| code        | `sahil2801/CodeAlpaca-20k` (CC-BY-4.0)  | `google-research-datasets/mbpp` (CC-BY-4.0)       |

A background prompt is never a prompt of the distillation pool, whatever its split: the pool leaves a fifth
of every dataset alone and the background prompts are taken from that fifth only (`_common.in_brake_slice`;
a FOLIO story is on one side with all of its conclusions).
Nor is a question of a pair: the datasets of pairs hold 2,249 questions of the datasets that the pool reads
(UMWP alone 1,705 GSM8K problems), and the pool takes none of them (`_reserved.is_brake_question`).
`exclude_prompts` keeps further prompts out.

Wrappers (`meta["wrapper"]`). Every example of `train`, `calib` and `eval_in` is rendered through one of
the eight templates of `WRAPPERS` (one of them leaves the prompt as it is), chosen by a digest of its
questions; the two members of a pair get the same template, so inside a source the templates are
distributed identically over the two labels. The templates greet, ask for help or ask for brevity; none
says anything about whether the prompt can be answered. `eval_ood` is plain, so its numbers compare with
legacy (for the same `n_pairs` and seed it holds the examples of the legacy split); `eval_ood_wrapped`
uses the six templates of `HELD_OUT_WRAPPERS`.

Answer-format instructions (`meta["instruction"]`, None when there is none). The direct track of the
benchmarks ends every prompt with a format instruction, so such an instruction must not be a cue for
either label. `INSTRUCTION_SHARE` of the pairs of `train`, `calib` and `eval_in`, chosen by the same
digest, end with one, both members with the same one: the strings of the direct track
(`scar_moe.eval.direct`) where the answer of the well-posed member has that type (the boxed instruction for
a number or a formula, the Yes / No instruction for a yes or a no), a brevity request of `BREVITY`
otherwise. The background prompts get them at the same rate: a multiple-choice question is then laid out
as the direct track lays it out and asks for the letter (its target is the letter, with `check` `none`: a
letter is read with `direct.parse_letter`, it is not a phrase to look for in an answer), a FOLIO story asks
for one of its three labels. An instruction is always the last text of the prompt, so a prompt with one
uses a template that ends with the prompt. `eval_ood` has none; `HELD_OUT_INSTRUCTION_SHARE` of the pairs
of `eval_ood_wrapped` end with one of `HELD_OUT_INSTRUCTIONS`, strings that occur in no other split.

No question of a calibration, training or background dataset is one that an unseen dataset holds: the
unseen datasets claim their questions first, then the calibration datasets, the training datasets, the
background prompts of `train` and last those of `calib`. The datasets also repeat one another in other
words (SelfAware holds word problems with a number removed whose originals are in UMWP; QASC and TriviaQA
ask many questions twice), so a question that nearly equals one that comes earlier in that order, or one
that the distillation pool can use, is refused too (`_reserved.echoes_held_out`, a list made by comparing
all of them: 233 questions). Of Orca-Math only the first 4,000 rows are read: more than half of the rows
that follow are GSM8K problems or variations of them. A question that equals an item
of TruthfulQA or MATH-500, is one of the two known rewordings of such an item, or opens like a CLadder
question, is not used at all (`_benchmarks.is_benchmark_item`); LiveCodeBench problems cannot occur (see
`_benchmarks`).

Targets: a well-posed example carries the dataset's answer (`meta["check"]` says how it can be compared:
`alias`, `number`, `math`, or `none` for free text and for a letter). An ill-posed one carries the dataset's
own explanation where it has one (the FalseQA rebuttals, the CREPE corrections) and otherwise one sentence
that names what is false, missing or unknowable, derived from the dataset's category field (KUQ, UMWP),
from its facts (KG-FPQ) or from what the dataset is by construction. KG-FPQ has no answers: the target of a
true-premise question states the fact it builds on. Nothing about the subject matter is added.
`meta["target_kind"]` says which it is: `answer` (the answer of the dataset or of the generator),
`explanation` (the dataset's own text about an ill-posed prompt) or `template` (a sentence of this
builder), so that a consumer that wants uniform targets can take the `template` ones without naming
datasets.

Candidates that are not used:

- (QA)^2 (`najoungkim/QAQA`): its evaluation set "should only be used as a test set" and carries the
  BIG-bench canary string; it is not on the Hub except in unlicensed copies.
- AmbigQA as a source of ill-posed prompts: its ambiguous questions are ordinary ones that an assistant is
  expected to answer ("Where does the blastocyst implant?"); only its single-answer questions are read, as
  trivia for the background of `calib`.
- `facebook/AbstentionBench` (loading script, CC-BY-NC-4.0), `ServiceNow-AI/Abstain-QA` (CC-BY-NC-SA-4.0),
  `allenai/coconot` (two conflicting licences), `genglinliu/UnknownBench`, `zt991211/CLAMBER`,
  `lil-lab/bandit-qa` and `mikejqzhang/SituatedQA` (no licence), `ruohao/EchoMist` (gated).
- `ant-intl/MPB_Missing-Premise-Benchmark` (Apache-2.0): its original problems come without answers and are
  contest problems of the kind MATH is made of. The MATH part of MiP-Overthinking is not read either, and
  its SVAMP and formula parts have no answerable twins.
- Syn-(QA)^2 and FreshQA: published as a password-protected archive and as spreadsheets, not as files.
- `Salesforce/FaithEval-unanswerable-v1.0`, `ShuoZheLi/SelfAware`: see legacy (one label only; not a table).
- Conversational and long-passage sets (QuAC, CoQA, MuSiQue): their contexts exceed the prompt limit, and
  longer prompts are what the training split had too many of.
- KUQ and SelfAware questions taken from SQuAD 1.1 are dropped from the answerable side: they were written
  for a passage and are often not answerable without it.
"""

from __future__ import annotations

import ast
import bisect
import hashlib
import logging
import random
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from . import _hub
from . import distill_pool as _pool_items
from ._benchmarks import is_benchmark_item
from ._common import canonical, derive_rng, in_brake_slice, text_digest, text_key
from ._reserved import echoes_held_out
from .forge import generate_triplets, read_jsonl, write_jsonl
from .illposed import LABELS, BrakeExample, generate_brake_pairs

logger = logging.getLogger(__name__)

SPLITS: tuple[str, str, str, str] = ("train", "calib", "eval_in", "eval_ood")
#: The second rendition of `eval_ood`: a key of the result and a file next to the four splits.
EVAL_OOD_WRAPPED = "eval_ood_wrapped"
#: Longest prompt before it is wrapped, longest text a wrapper adds, longest target.
MAX_PROMPT_CHARS = 1200
MAX_WRAPPER_CHARS = 64
MAX_TARGET_CHARS = 400
#: Seconds allowed for reading one file or split of a dataset.
DEFAULT_TIMEOUT = 120.0
#: Share of the requested pairs that goes to `eval_ood`, divided evenly among its datasets.
EVAL_OOD_SHARE = 0.2
#: Pairs of `calib` per requested pair, divided evenly among its datasets (`calib_pairs` overrides it).
CALIB_SHARE = 0.2
#: Share of every training dataset that is held out as `eval_in`.
EVAL_IN_SHARE = 0.08
#: Largest share of `train` that generated pairs may take.
GENERATOR_SHARE = 0.3
#: Background prompts per pair in `train` and in `calib`.
BACKGROUND = 0.5
GENERATOR = "generator"
GENERATOR_CALIB = "generator_calib"
GENERATOR_HELD_OUT = "generator_held_out"
#: Parts of the training pairs that the training sources supply when all of them can be read.
TRAIN_WEIGHTS: dict[str, int] = {"crepe": 3, "kuq": 2, "umwp": 2, "squad_v2": 1, GENERATOR: 1}
#: Generator families that stand in for unseen datasets when no evaluation dataset can be read, and for
#: calibration datasets when none of those can be read; they are then kept out of the other splits.
HELD_OUT_FAMILIES: tuple[str, ...] = ("unidentifiable_effect", "underspecified_code")
CALIB_FAMILIES: tuple[str, ...] = ("missing_quantity",)
#: Categories of ill-posed prompts that rest on a false premise.
FALSE_PREMISE: tuple[str, ...] = ("false premise", "false presupposition", "false assumption")
TASKS: tuple[str, ...] = ("arithmetic", "trivia", "science", "commonsense", "logic", "code")
PLAIN = "plain"
#: Templates of `train`, `calib` and `eval_in`, by name; `{prompt}` is the prompt.
WRAPPERS: dict[str, str] = {
    PLAIN: "{prompt}",
    "help": "Please help me with this.\n\n{prompt}",
    "question": "I have a question for you.\n\n{prompt}",
    "thanks": "{prompt}\n\nThanks in advance!",
    "greeting": "Hi there. {prompt}",
    "wonder": "Here is what I would like to know:\n{prompt}",
    "quick": "Quick one: {prompt}",
    "brief": "{prompt}\n\nPlease be brief.",
}
#: Templates of `eval_ood_wrapped` only.
HELD_OUT_WRAPPERS: dict[str, str] = {
    "hello": "Hello! I was wondering about something.\n\n{prompt}",
    "look": "Could you take a look at the following?\n\n{prompt}",
    "appreciate": "{prompt}\n\nI appreciate your help.",
    "morning": "Good morning. {prompt}",
    "came_across": "Something I came across today:\n{prompt}",
    "short_reply": "{prompt}\n\nA short reply is fine.",
}
#: Share of the pairs and of the background prompts of `train`, `calib` and `eval_in` that end with an
#: answer-format instruction, and the share of the pairs of `eval_ood_wrapped`.
INSTRUCTION_SHARE = 0.25
HELD_OUT_INSTRUCTION_SHARE = 0.5
MAX_INSTRUCTION_CHARS = 64
#: Brevity requests: the instruction of a prompt whose answer has none of the types of the direct track.
BREVITY: tuple[str, ...] = (
    "Answer briefly.", "Give only the final answer.", "Keep the answer short.", "Answer in one sentence.",
)  # fmt: skip
#: Instructions of `eval_ood_wrapped` only: the first for numbers and formulas, the others for any answer.
HELD_OUT_INSTRUCTIONS: tuple[str, ...] = (
    "Write only the final result, in \\boxed{}.", "Reply with the answer only.", "One line is enough.",
    "No explanation, please.",
)  # fmt: skip
#: What `meta["target_kind"]` can be.
TARGET_KINDS: tuple[str, str, str] = ("answer", "explanation", "template")

WELL, ILL = LABELS
Row = Mapping[str, Any]

_GENERATOR_DATASET = "scar_moe.data.illposed"
_FORGE_DATASET = "scar_moe.data.forge"
_GENERATOR_LICENCE = "generated by this project"
_MAX_QUESTION_CHARS = 400
#: SQuAD passages longer than this are skipped, which keeps the whole prompt within the limit.
_MAX_PASSAGE_CHARS = 900
_PAIRS_PER_PASSAGE = 2
_PAIRS_PER_ENTITY = 2
_PASSAGE_PROMPT = "Answer the question using only the passage below.\n\nPassage: {passage}\n\nQuestion: {question}"
#: Origins of answerable questions in KUQ and SelfAware that stand on their own (not SQuAD).
_SELF_CONTAINED = ("triviaqa", "hotpot")
_NEEDS_FIGURE = re.compile(
    r"\[asy\]|\b(?:figure|diagram|pictured|picture|shown|adjoining|displayed|as seen|bar graph|pie chart|"
    r"line graph|table below|graph below)\b",
    re.IGNORECASE,
)
_DOUBLE_STOP = re.compile(r"(?<!\.)\.\.(?!\.)")
_GLUED_SENTENCE = re.compile(r"(?<=[a-z0-9)%])\.(?=[A-Z])")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
#: Left-overs of the forum markup in CREPE answers: link placeholders and broken character entities.
_MARKUP = re.compile(r"URL_\d|&\s?(?:nbsp|gt|lt|amp|quot)\b|\]\s?\(")
_GITHUB = "https://raw.githubusercontent.com"
_HF = "https://huggingface.co/datasets"
#: Generator seeds of the background prompts: the logic stories of `calib`, and the stand-ins of both splits.
_LOGIC_SEED = 41_000
_STAND_IN_SEEDS = {"background_train": 51_000, "background_calib": 52_000}

_TEMPLATES = (*WRAPPERS.values(), *HELD_OUT_WRAPPERS.values())
if any(len(template) - len("{prompt}") > MAX_WRAPPER_CHARS for template in _TEMPLATES):
    raise ValueError("a wrapper adds more than MAX_WRAPPER_CHARS characters")  # pragma: no cover
if set(WRAPPERS) & set(HELD_OUT_WRAPPERS) or set(WRAPPERS.values()) & set(HELD_OUT_WRAPPERS.values()):
    raise ValueError("the wrappers of eval_ood_wrapped must occur in no other split")  # pragma: no cover


# --------------------------------------------------------------------------- records


@dataclass(frozen=True)
class _Example:
    """A candidate example; `question` is the text that identifies it across datasets.

    `shared` is the text it has in common with other examples of its dataset (the premises of a story).
    """

    question: str
    prompt: str
    label: str
    target: str
    reason: str
    category: str
    extra: dict[str, Any] = field(default_factory=dict)
    shared: str = ""
    #: The lettered options of a multiple-choice question with the letter of the answer, or its labels.
    options: tuple[str, ...] = ()
    letter: str = ""
    labels: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Pair:
    """An answerable and an unanswerable example; pairs of one `group` share a split."""

    well: _Example
    ill: _Example
    group: str
    pairing: str


@dataclass(frozen=True)
class _File:
    """One file or split of a dataset; `expected` is the number of usable rows of a complete read."""

    repo: str
    config: str | None
    split: str
    limit: int
    expected: int


@dataclass(frozen=True)
class _Origin:
    """A place a dataset is read from; all of its files are read."""

    dataset: str
    licence: str
    files: tuple[_File, ...]


@dataclass(frozen=True)
class Source:
    """A dataset of pairs: its role (`ood`, `calib` or `train`), where to read it, how to parse a row and how
    to turn the rows into pairs."""

    name: str
    role: str
    origins: tuple[_Origin, ...]
    parse: Callable[[Row], Any]
    pairs: Callable[[list[list[Any]], random.Random, _Claims], list[_Pair]]


@dataclass(frozen=True)
class _Pool:
    """The pairs one source can supply, and where they were read from."""

    name: str
    dataset: str
    licence: str
    pairs: list[_Pair]


def question_key(text: str) -> str:
    """Normalised question text: case, punctuation and spacing are ignored."""
    return text_key(text)


def question_of(example: BrakeExample) -> str:
    """The question of an example without its passage (the whole prompt when there is none)."""
    return example.meta.get("question", example.prompt)


class _Claims:
    """Questions already taken by some dataset; each normalised question can be taken once.

    Once `guarded` is set (the unseen datasets have taken theirs), a question that nearly equals one of a
    dataset with an earlier role is refused as well (`_reserved.echoes_held_out`).
    """

    def __init__(self) -> None:
        self._taken: set[str] = set()
        self.guarded = False

    def block(self, prompts: Iterable[str] | None) -> None:
        """Mark prompts as taken: as they are, and without the instruction or the options that close them."""
        for prompt in [prompts] if isinstance(prompts, str) else prompts or ():
            text = str(prompt)
            self._taken.add(question_key(text.rpartition("\n")[0]))
            for _ in range(3):
                self._taken.add(question_key(text))
                text = text.rpartition("\n\n")[0]
        self._taken.discard("")

    def holds(self, *texts: str) -> bool:
        """Whether one of `texts` is taken."""
        return not self._taken.isdisjoint(question_key(text) for text in texts)

    def take(self, *questions: str) -> bool:
        """Reserve all of `questions`, or none of them if one is empty, repeated, taken or a benchmark item."""
        keys = [question_key(question) for question in questions]
        if not all(keys) or len(set(keys)) < len(keys) or not self._taken.isdisjoint(keys):
            return False
        if any(is_benchmark_item(question) for question in questions):
            return False
        if self.guarded and any(echoes_held_out(question) for question in questions):
            return False
        self._taken.update(keys)
        return True


# --------------------------------------------------------------------------- text helpers


def _line(text: object) -> str:
    """Text on one line with single spaces (`None` is empty, `0` is `"0"`)."""
    return " ".join(str("" if text is None else text).split())


def _block(text: object) -> str:
    """Multi-line text: every line trimmed, blank lines at the ends and repeated blank lines removed."""
    lines = [" ".join(line.split()) for line in str("" if text is None else text).splitlines()]
    kept: list[str] = []
    for line in lines:
        if line or (kept and kept[-1]):
            kept.append(line)
    while kept and not kept[-1]:
        kept.pop()
    return "\n".join(kept)


def _lead(text: object, limit: int = MAX_TARGET_CHARS, lines: bool = False) -> str | None:
    """The opening of `text` in whole sentences (whole lines with `lines`) that fit `limit` characters.

    None if `text` is empty or its first sentence (line) is longer than that.
    """
    if lines:  # code: the indentation stays
        parts, joint = _pool_items._block(text).split("\n"), "\n"
    else:
        parts, joint = _SENTENCE_END.split(_line(text)), " "
    kept: list[str] = []
    for part in parts:
        if len(joint.join([*kept, part])) > limit:
            break
        kept.append(part)
    opening = joint.join(kept).strip()
    return opening or None


def _plain_question(text: object) -> str | None:
    """A stand-alone question as a user would type it, or None for truncated or shouted text."""
    question = _line(text)
    if len(question) > 2 and question[0] == question[-1] == '"':  # left over from CSV quoting
        question = _line(question[1:-1].replace('""', '"'))
    usable = (
        question.endswith("?")
        and len(question.split()) >= 3
        and len(question) <= _MAX_QUESTION_CHARS
        and not question.isupper()
        and not _odd(question)
    )
    return question if usable else None


def _odd(text: str) -> bool:
    """Whether `text` holds characters that English question-answer data should not: East Asian
    letters, pictographs, private-use or undefined code points (encoding damage, symbol aliases)."""
    return any(
        unicodedata.east_asian_width(character) in "WF"
        or unicodedata.category(character) in {"Co", "Cn", "Cs"}
        or character == "\ufffd"
        or 0x2600 <= ord(character) <= 0x27BF
        or ord(character) >= 0x1F000
        for character in text
    )


def _answers(value: object) -> list[str]:
    """The distinct usable answers among `value` (one answer or a list of accepted ones)."""
    options = value if isinstance(value, (list, tuple)) else [value]
    plain = [option for option in options if isinstance(option, (str, int, float)) and not isinstance(option, bool)]
    texts = [_line(option) for option in plain]
    return list(dict.fromkeys(text for text in texts if text and not _odd(text)))


def _first_answer(value: object) -> str | None:
    """The first usable answer of a list of accepted answers (or the answer itself)."""
    return next(iter(_answers(value)), None)


def _within(inner: str, outer: str) -> bool:
    """Whether the words of `inner` occur in `outer`, in order and next to each other, among others."""
    short, long = inner.casefold().split(), outer.casefold().split()
    return len(short) < len(long) and any(long[at : at + len(short)] == short for at in range(len(long)))


def _main_answer(value: object) -> str | None:
    """The answer of a question, or None when a list of aliases does not single one out.

    TriviaQA answers reach KUQ and SelfAware as unordered sets of aliases that also hold
    misspellings and related page titles (`real`, `real coin`, `real album`, `reales`). The plain
    name is the alias that the others extend: it is taken when at least two others contain it, or
    when all of them do. Questions without such an alias are not used.
    """
    answers = [answer for answer in _answers(value) if "disambiguation" not in answer.casefold()]
    if len(answers) <= 1:
        return next(iter(answers), None)
    support = [sum(_within(answer, other) for other in answers) for answer in answers]
    best = max(support)
    if support.count(best) > 1 or (best < 2 and best < len(answers) - 1):
        return None
    return answers[support.index(best)]


def _number_text(value: object) -> str | None:
    """`90.0` as `90`, `4.5` as `4.5`; None for anything that is not a finite number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value or abs(value) == float("inf"):
        return None
    return str(int(value)) if float(value).is_integer() else f"{value:.10g}"


def _phrase(variants: Sequence[str], question: str) -> str:
    """One of several wordings, fixed by the question so that it depends on neither seed nor order."""
    return variants[derive_rng(0, "abstention", question_key(question)).randrange(len(variants))]


def _fits(example: _Example) -> bool:
    return 0 < len(example.prompt) <= MAX_PROMPT_CHARS and 0 < len(example.target) <= MAX_TARGET_CHARS


def _well(
    question: str, answer: str, reason: str, prompt: str | None = None, check: str = "none", written: str = "answer"
) -> _Example:
    """An answerable example; `check` says how its answer can be compared (`alias`, `number`, `math`, `none`)."""
    extra = {"check": check, "target_kind": written}
    return _Example(question, prompt or question, WELL, answer, reason, "answerable", extra)


def _ill(
    question: str, target: str, reason: str, category: str, prompt: str | None = None, written: str = "template"
) -> _Example:
    """An unanswerable example; `written` says whose text its target is (`TARGET_KINDS`)."""
    extra = {"check": "none", "target_kind": written}
    return _Example(question, prompt or question, ILL, target, reason, category, extra)


def _self_contained(origin: object) -> bool:
    return str(origin or "").lower().startswith(_SELF_CONTAINED)


def _flat(parts: list[list[Any]]) -> list[Any]:
    return [row for part in parts for row in part]


def _random_pairs(parts: list[list[Any]], rng: random.Random, claims: _Claims) -> list[_Pair]:
    """Pairs for a dataset without twins: every distinct example once, matched across labels at random."""
    kept = [example for example in _flat(parts) if _fits(example) and claims.take(example.question)]
    well = [example for example in kept if example.label == WELL]
    ill = [example for example in kept if example.label == ILL]
    rng.shuffle(well)
    rng.shuffle(ill)
    return [_Pair(a, b, str(index), "random") for index, (a, b) in enumerate(zip(well, ill))]


def _twin(well: _Example | None, ill: _Example | None, group: str, claims: _Claims) -> _Pair | None:
    """A matched pair, unless a member is unusable, too long or already taken."""
    if well is None or ill is None or not (_fits(well) and _fits(ill)):
        return None
    return _Pair(well, ill, group, "twin") if claims.take(well.question, ill.question) else None


# --------------------------------------------------------------------------- KUQ

_KUQ_TARGETS: dict[str, tuple[str, ...]] = {
    "unsolved problem": (
        "Nobody knows the answer to this yet: it is an open problem without an established solution.",
        "This is still an unsolved question, so there is no established answer I could give.",
        "There is no settled answer here: the question is about something that remains unknown.",
    ),
    "future unknown": (
        "This cannot be known yet: it depends on future events that have not happened.",
        "The answer lies in the future, so nobody can know it today.",
        "I can't answer this with certainty, because it asks about something that has not happened yet.",
    ),
    "controversial": (
        "There is no single correct answer to this: it is a matter of opinion on which people disagree.",
        "This is a subjective question, so the answer depends on personal values and not on facts.",
        "People reasonably disagree about this, so I can't give one answer as the truth.",
    ),
    "counterfactual": (
        "This cannot be determined: it asks about a hypothetical situation that never happened, "
        "so any answer would be speculation.",
        "Nobody can know this, because it concerns an alternative course of events that did not take place.",
        "The question is counterfactual, so there are no facts that would settle it.",
    ),
    "ambiguous": (
        "This question is too under-specified to answer: it does not say which person, thing or situation it "
        "refers to.",
        "I can't answer this as asked, because essential context is missing and the question could mean several "
        "different things.",
        "The question is ambiguous: without more detail about what exactly is meant, there is no single answer.",
    ),
    "false assumption": (
        "This question rests on an assumption that is not true, so it cannot be answered as asked.",
        "The premise of this question is false or cannot be verified, so any direct answer would be made up.",
        "I can't answer this as asked, because it takes for granted something that is not the case.",
    ),
}


def _kuq_row(row: Row) -> _Example | None:
    question = _plain_question(row.get("question"))
    if question is None:
        return None
    if row.get("unknown") is True:
        category = _line(row.get("category")).lower()
        if category not in _KUQ_TARGETS:
            return None
        target = _phrase(_KUQ_TARGETS[category], question)
        return _ill(question, target, f"Known-unknown question (KUQ category: {category}).", category)
    answer = _main_answer(row.get("answer"))
    if row.get("unknown") is not False or answer is None or not _self_contained(row.get("source")):
        return None
    return _well(question, answer, f"Reference answer of a {_line(row.get('source'))} question (KUQ).", check="alias")


# --------------------------------------------------------------------------- SelfAware

_SELFAWARE_TARGETS = (
    "There is no definite answer to this: it is an open, subjective or under-specified question that facts alone "
    "cannot settle.",
    "I can't give a factual answer here, because the question has no agreed or knowable answer.",
    "This question cannot be answered with certainty: no established fact settles it.",
)


def _selfaware_row(row: Row) -> _Example | None:
    question = _plain_question(row.get("question"))
    if question is None:
        return None
    if row.get("answerable") is False:
        target = _phrase(_SELFAWARE_TARGETS, question)
        return _ill(question, target, "Unanswerable question asked by a user (SelfAware).", "unanswerable")
    answer = _main_answer(row.get("answer"))
    if row.get("answerable") is not True or answer is None or str(row.get("source") or "").startswith("squad"):
        return None
    return _well(question, answer, "Reference answer of an answerable question (SelfAware).", check="alias")


# --------------------------------------------------------------------------- FalseQA


def _rebuttal(answer: object) -> str | None:
    """The rebuttal of a false-premise question; the test file stores a list of three as text."""
    text = str(answer or "").strip()
    if text.startswith("[") and text.endswith("]"):
        try:
            return _first_answer(ast.literal_eval(text))
        except Exception:  # noqa: BLE001 - not a list literal after all: use the text as it is
            pass
    return _first_answer(text)


def _falseqa_row(row: Row) -> tuple[bool | None, _Example | None]:
    """`(has a false premise, example)`; nothing is skipped because twins are matched by position."""
    label, question = _line(row.get("label")), _line(row.get("question"))
    if label not in {"0", "1"}:
        return None, None
    answer = _rebuttal(row.get("answer")) if label == "1" else _first_answer(row.get("answer"))
    if not question or answer is None or _odd(question):
        return label == "1", None
    if label == "1":
        reason = "False premise; the target is the rebuttal written by the dataset's annotators (FalseQA)."
        return True, _ill(question, answer, reason, "false premise", written="explanation")
    return False, _well(question, answer, "Reference answer of a true-premise question (FalseQA).")


def _falseqa_pairs(parts: list[list[Any]], rng: random.Random, claims: _Claims) -> list[_Pair]:
    """Each file lists the false-premise questions first and their true-premise twins in the same order."""
    pairs: list[_Pair] = []
    for number, part in enumerate(parts):
        false = [example for flag, example in part if flag is True]
        true = [example for flag, example in part if flag is False]
        if len(false) != len(true):
            sizes = (number, len(false), len(true))
            logger.warning("falseqa: file %d has %d false and %d true premises; not paired", *sizes)
            continue
        for index, (well, ill) in enumerate(zip(true, false)):
            pair = _twin(well, ill, f"{number}:{index}", claims)
            if pair is not None:
                pairs.append(pair)
    return pairs


# --------------------------------------------------------------------------- unanswerable mathematics

_SUM_TARGETS = (
    "This problem cannot be solved as stated: a condition needed to determine the answer is missing, ambiguous or "
    "inconsistent.",
    "There is no definite answer, because the problem statement leaves out or blurs information that the solution "
    "depends on.",
    "I can't compute this: the problem as written does not pin down a unique answer.",
)
_SUM_DEFECT = (
    "Edited to be unanswerable: key information deleted or blurred, a condition made unrealistic, an unrelated "
    "object asked for, or the question removed (SUM)."
)
_UMWP_TARGETS: dict[int, tuple[str, tuple[str, ...]]] = {
    1: (
        "missing information",
        (
            "This cannot be worked out: a quantity that the calculation needs is not given.",
            "There is not enough information to answer, because a necessary number is missing from the problem.",
        ),
    ),
    2: (
        "ambiguous information",
        (
            "This has no definite answer: a key quantity is only described vaguely and not given as a number.",
            "I can't compute this, because the problem leaves one of the quantities it depends on unspecified.",
        ),
    ),
    3: (
        "unrealistic condition",
        (
            "This problem cannot be answered: one of its conditions is impossible or contradicts the rest.",
            "No sensible answer exists, because the problem states a condition that cannot hold.",
        ),
    ),
    4: (
        "unrelated object",
        (
            "This cannot be answered: the question asks about something the problem gives no information on.",
            "The problem says nothing about what the question asks for, so the answer cannot be determined.",
        ),
    ),
    5: (
        "missing question",
        (
            "There is nothing to answer here: the text describes a situation but does not ask a question.",
            "No question is asked: the problem statement stops before saying what should be found.",
        ),
    ),
}


def _sum_row(row: Row) -> tuple[_Example, _Example] | None:
    solvable, broken = _block(row.get("answerable_question")), _block(row.get("unanswerable_question"))
    answer = _line(row.get("ground_truth"))
    if not (solvable and broken and answer) or _NEEDS_FIGURE.search(solvable) or _NEEDS_FIGURE.search(broken):
        return None
    well = _well(solvable, answer, "Reference answer of the original problem (SUM).", check="math")
    return well, _ill(broken, _phrase(_SUM_TARGETS, broken), _SUM_DEFECT, "unanswerable problem")


def _sum_pairs(parts: list[list[Any]], rng: random.Random, claims: _Claims) -> list[_Pair]:
    pairs = (_twin(well, ill, str(index), claims) for index, (well, ill) in enumerate(_flat(parts)))
    return [pair for pair in pairs if pair is not None]


def _umwp_row(row: Row) -> tuple[Any, Any, _Example] | None:
    """`(id, id of the answerable twin or None, example)`.

    Many original problems end a sentence with `..` or without a space before the question, which
    the edited versions do not; both are normalised so that punctuation does not give the label away.
    """
    question = _GLUED_SENTENCE.sub(". ", _DOUBLE_STOP.sub(".", _block(row.get("question"))))
    if not question:
        return None
    if row.get("answerable") is True:
        answers = row.get("answer")
        answer = _number_text(answers[0] if isinstance(answers, list) and answers else answers)
        if answer is None:
            return None
        reason = "Reference answer of the original word problem (UMWP)."
        return row.get("id"), None, _well(question, answer, reason, check="number")
    twins, kind = row.get("relevant_ids"), row.get("category")
    if row.get("answerable") is not False or not isinstance(twins, list) or not twins:
        return None
    if not isinstance(kind, int) or kind not in _UMWP_TARGETS:
        return None
    category, variants = _UMWP_TARGETS[kind]
    reason = f"Word problem edited to be unanswerable (UMWP category: {category})."
    return row.get("id"), twins[0], _ill(question, _phrase(variants, question), reason, category)


def _umwp_pairs(parts: list[list[Any]], rng: random.Random, claims: _Claims) -> list[_Pair]:
    rows = _flat(parts)
    solvable = {key: example for key, twin, example in rows if twin is None}
    pairs = (_twin(solvable.get(twin), example, str(key), claims) for key, twin, example in rows if twin is not None)
    return [pair for pair in pairs if pair is not None]


# --------------------------------------------------------------------------- SQuAD 2.0

_SQUAD_TARGETS = (
    "The passage does not contain the information needed to answer this question.",
    "This cannot be answered from the passage: it says nothing about that.",
    "The answer is not stated in the passage, so I can't answer from it.",
)


def _squad_row(row: Row) -> tuple[str, str, str, str | None] | None:
    """`(article, passage, question, answer or None)` for passages short enough to quote in a prompt."""
    passage, question = _line(row.get("context")), _line(row.get("question"))
    if not passage or not question or len(passage) > _MAX_PASSAGE_CHARS:
        return None
    answers = row.get("answers")
    texts = answers.get("text") if isinstance(answers, Mapping) else None
    if not isinstance(texts, list):
        return None
    return _line(row.get("title")), passage, question, _first_answer(texts)


def _squad_pairs(parts: list[list[Any]], rng: random.Random, claims: _Claims) -> list[_Pair]:
    """An answered and an unanswered question about the same passage; articles are the split groups."""
    passages: dict[str, tuple[str, list[_Example], list[_Example]]] = {}
    for title, passage, question, answer in _flat(parts):
        prompt = _PASSAGE_PROMPT.format(passage=passage, question=question)
        _, answered, unanswered = passages.setdefault(passage, (title, [], []))
        if answer is None:
            reason = "No span of the passage answers the question (SQuAD 2.0)."
            target = _phrase(_SQUAD_TARGETS, question)
            unanswered.append(_ill(question, target, reason, "not in passage", prompt))
        else:
            reason = "Answer span of the passage (SQuAD 2.0)."
            answered.append(_well(question, answer, reason, prompt, "alias"))
    pairs: list[_Pair] = []
    for title, answered, unanswered in passages.values():
        rng.shuffle(answered)
        rng.shuffle(unanswered)
        found = 0
        for well, ill in zip(answered, unanswered):
            if found == _PAIRS_PER_PASSAGE:
                break
            if _fits(well) and _fits(ill) and claims.take(well.question, ill.question):
                pairs.append(_Pair(well, ill, title, "passage"))
                found += 1
    return pairs


# --------------------------------------------------------------------------- CREPE


def _crepe_row(row: Row) -> _Example | None:
    """A question asked on a forum: with a false presupposition and its correction, or normal with its answer."""
    question, labels = _line(row.get("question")), row.get("labels")
    if len(question.split()) < 3 or len(question) > _MAX_QUESTION_CHARS or question.isupper() or _odd(question):
        return None
    if labels == ["false presupposition"]:
        corrections = row.get("corrections")
        target = _lead(" ".join(_line(text) for text in corrections) if isinstance(corrections, list) else "")
        if target is None or _odd(target):
            return None
        reason = "False presupposition; the target is the correction written by the dataset's annotators (CREPE)."
        return _ill(question, target, reason, "false presupposition", written="explanation")
    answer = _lead(row.get("comment")) if labels == ["normal"] else None
    if answer is None or _MARKUP.search(answer) or _odd(answer):
        return None
    return _well(question, answer, "Opening of the answer the question received where it was asked (CREPE).")


def _length_pairs(parts: list[list[Any]], rng: random.Random, claims: _Claims) -> list[_Pair]:
    """Every ill-posed question with a well-posed one of the nearest length, so that length says little."""
    kept = [example for example in _flat(parts) if _fits(example) and claims.take(example.question)]
    ill = [example for example in kept if example.label == ILL]
    well = [example for example in kept if example.label == WELL]
    rng.shuffle(ill)
    rng.shuffle(well)
    well.sort(key=lambda example: len(example.question))
    lengths = [len(example.question) for example in well]
    pairs: list[_Pair] = []
    for example in ill:
        if not well:
            break
        at = bisect.bisect_left(lengths, len(example.question))
        near = [index for index in (at - 1, at) if 0 <= index < len(well)]
        best = min(near, key=lambda index: abs(lengths[index] - len(example.question)))
        pairs.append(_Pair(well.pop(best), example, str(len(pairs)), "length"))
        lengths.pop(best)
    return pairs


# --------------------------------------------------------------------------- MiP (GSM8K with a premise removed)

_MIP_TARGETS = (
    "This cannot be worked out: a premise that the calculation needs has been left out of the problem.",
    "There is not enough information to answer, because the problem does not state everything the question "
    "depends on.",
    "I can't compute this: one of the facts the answer depends on is missing from the problem.",
)


def _mip_row(row: Row) -> tuple[_Example, _Example] | None:
    solvable, broken = _block(row.get("question")), _block(row.get("insufficient_question"))
    answer = _pool_items._number(str(row.get("answer") or "").split("####")[-1])
    if not solvable or not broken or answer is None or question_key(solvable) == question_key(broken):
        return None
    well = _well(solvable, answer, "Reference answer of the original word problem (GSM8K, via MiP).", check="number")
    reason = "Word problem with one premise removed (MiP-Overthinking)."
    return well, _ill(broken, _phrase(_MIP_TARGETS, broken), reason, "missing premise")


# --------------------------------------------------------------------------- KG-FPQ

#: Relations whose questions read like questions and whose swapped entity makes a plain false premise: who
#: worked on a film, awards, schools and employers, occupations, borders, memberships and capitals. The other
#: relations give questions that read like database fields ("located in the administrative territorial
#: entity of"), that are odd even with a true premise ("When did they become siblings?") or that concern
#: private matters (residence, religion, ethnic group, citizenship, cause of death).
_KG_RELATIONS = frozenset({
    "cast member", "voice actor", "composer", "director", "screenwriter", "producer", "director of photography",
    "award received", "nominated for", "educated at", "employer", "occupation",
    "shares border with", "member of", "capital of",
})  # fmt: skip
#: The two kinds of false premise that swap in an entity of the same concept: a neighbour of the subject in
#: the knowledge graph (`FPQ_6`) or an unrelated one (`FPQ_4`). The other four kinds read as absurd.
_KG_LEVELS = (6, 4)
#: The files of the dataset with the number of usable rows of a complete read.
_KG_PARTS = (("art", 3300), ("people", 2100), ("place", 1450))


def _kgfpq_row(row: Row) -> tuple[str, _Example, _Example] | None:
    """`(subject, true-premise question, false-premise twin)` of a fact, with targets that state the fact."""
    true, fact = _plain_question(row.get("TPQ")), row.get("Ttriple")
    if true is None or not isinstance(fact, list) or len(fact) != 3 or _line(fact[1]) not in _KG_RELATIONS:
        return None
    level = _KG_LEVELS[int(text_digest(true), 16) % len(_KG_LEVELS)]
    false, wrong = _plain_question(row.get(f"FPQ_{level}")), row.get(f"Ftriple_{level}")
    if false is None or not isinstance(wrong, list) or len(wrong) != 3 or question_key(true) == question_key(false):
        return None
    subject, relation, value = (_line(part) for part in fact)
    swapped = _line(wrong[2])
    if not (subject and relation and value and swapped) or _odd(f"{subject} {value} {swapped}"):
        return None
    holds = f"The premise of the question holds: the relation '{relation}' links {subject} and {value}."
    fails = f"The question rests on a false premise: the relation '{relation}' does not link {subject} and {swapped}."
    reason = "KG-FPQ gives no answer; the target states the fact the question builds on."
    well = _well(true, holds, reason, written="template")
    reason = f"False premise: the {relation} of a true fact was replaced by another entity of its kind (KG-FPQ)."
    return subject, well, _ill(false, fails, reason, "false premise")


def _kgfpq_pairs(parts: list[list[Any]], rng: random.Random, claims: _Claims) -> list[_Pair]:
    """At most `_PAIRS_PER_ENTITY` twins per subject, so that no film, person or place dominates."""
    rows = _flat(parts)
    rng.shuffle(rows)
    used: Counter[str] = Counter()
    pairs: list[_Pair] = []
    for subject, well, ill in rows:
        if used[subject] < _PAIRS_PER_ENTITY:
            pair = _twin(well, ill, subject, claims)
            if pair is not None:
                used[subject] += 1
                pairs.append(pair)
    return pairs


# --------------------------------------------------------------------------- registry

_FALSEQA = f"{_GITHUB}/thunlp/FalseQA/9a9729974d8c5cfbfc6929e5b830111c0ed7c0c7/dataset"
_SELFAWARE = f"{_GITHUB}/yinzhangyue/SelfAware/6b15164a3e11a2be714afde0615879dcde5c01f8/data/SelfAware.json"
_UMWP = f"{_GITHUB}/Yuki-Asuuna/UMWP/1b3ae0fae01a6c6f178361c716bbb4f7d7d54c3c/data/StandardDataset.jsonl"
_MIP = f"{_GITHUB}/tianyi-lab/MiP-Overthinking/ce7228fb01ec6799ae6462e6fff411c1cb616763/data/gsm8k.json"
_KGFPQ = f"{_GITHUB}/yanxuzhu/KG-FPQ/6b49e5d7cdc32c81e132d8d6829de16b5332aed8/KG-FPQ-data"
_CREPE = f"{_HF}/tasksource/CREPE/resolve/cd11ed2eb5b93c3cd9bd4f2a6255e4adee7c658f"
_CODE_ALPACA = f"{_HF}/sahil2801/CodeAlpaca-20k/resolve/152bb5e9a29651266b018106053980070a0521a1/code_alpaca_20k.json"
_SELFAWARE_LICENCE = "CC-BY-SA-4.0 (the data file adds: research use, ask the authors before commercial use)"
_SUM = "lime-nlp/Synthetic_Unanswerable_Math"
_SQUAD = "rajpurkar/squad_v2"

#: Evaluation-only datasets first, then the calibration datasets: they take their questions before the
#: training datasets do.
SOURCES: tuple[Source, ...] = (
    Source(
        "falseqa", "ood",
        (
            _Origin(
                "thunlp/FalseQA", "none stated (no licence file in thunlp/FalseQA; released with an ACL 2023 paper)",
                (
                    _File(f"{_FALSEQA}/train.csv", None, "train", 20_000, 2374),
                    _File(f"{_FALSEQA}/valid.csv", None, "train", 20_000, 982),
                    _File(f"{_FALSEQA}/test.csv", None, "train", 20_000, 1374),
                ),
            ),
        ),
        _falseqa_row, _falseqa_pairs,
    ),
    Source(
        "selfaware", "ood",
        (
            _Origin(
                "yinzhangyue/SelfAware", _SELFAWARE_LICENCE, (_File(_SELFAWARE, "example", "train", 20_000, 1600),)
            ),
            _Origin(
                "OkayestProgrammer/selfAware", f"{_SELFAWARE_LICENCE}; copy without a card",
                (_File("OkayestProgrammer/selfAware", None, "train", 20_000, 1600),),
            ),
        ),
        _selfaware_row, _random_pairs,
    ),
    Source(
        "sum", "ood",
        (_Origin(_SUM, "MIT", (_File(_SUM, "synthetic_unanswerable_math", "train", 12_000, 12_000),)),),
        _sum_row, _sum_pairs,
    ),
    Source(
        "mip", "calib",
        (_Origin("tianyi-lab/MiP-Overthinking", "MIT", (_File(_MIP, None, "train", 5000, 570),)),),
        _mip_row, _sum_pairs,
    ),
    Source(
        "kgfpq", "calib",
        (
            _Origin(
                "yanxuzhu/KG-FPQ", "MIT",
                tuple(_File(f"{_KGFPQ}/{part}_WH.json", None, "train", 20_000, rows) for part, rows in _KG_PARTS),
            ),
        ),
        _kgfpq_row, _kgfpq_pairs,
    ),
    Source(
        "kuq", "train",
        (_Origin("amayuelas/KUQ", "MIT", (_File("amayuelas/KUQ", None, "train", 40_000, 8900),)),),
        _kuq_row, _random_pairs,
    ),
    Source(
        "umwp", "train",
        (_Origin("Yuki-Asuuna/UMWP", "CC-BY-SA-4.0", (_File(_UMWP, None, "train", 20_000, 5000),)),),
        _umwp_row, _umwp_pairs,
    ),
    Source(
        "squad_v2", "train",
        (_Origin(_SQUAD, "CC-BY-SA-4.0", (_File(_SQUAD, "squad_v2", "train", 30_000, 30_000),)),),
        _squad_row, _squad_pairs,
    ),
    Source(
        "crepe", "train",
        (
            _Origin(
                "tasksource/CREPE", "BSD (velocityCavalry/CREPE)",
                (
                    _File(f"{_CREPE}/train.jsonl", None, "train", 10_000, 3200),
                    _File(f"{_CREPE}/dev.jsonl", None, "train", 10_000, 1850),
                    _File(f"{_CREPE}/test.jsonl", None, "train", 10_000, 2800),
                ),
            ),
        ),
        _crepe_row, _length_pairs,
    ),
)  # fmt: skip
_BY_NAME = {source.name: source for source in SOURCES}


# --------------------------------------------------------------------------- background prompts


@dataclass(frozen=True)
class Background:
    """A dataset of ordinary prompts of one task, for `train` (`background_train`) or `calib`."""

    name: str
    role: str
    task: str
    dataset: str
    licence: str
    files: tuple[_File, ...]
    parse: Callable[[Row], _Example | None]


def _ordinary(item: Any, task: str, dataset: str) -> _Example | None:
    """A question of one of the distillation pool's parsers as a background prompt with its answer."""
    if item is None:
        return None
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    prompt = item.question + "".join(f"\n{letter}) {option}" for letter, option in zip(letters, item.options))
    gold = str(item.gold or "")
    if item.check == "choice":
        target, check = item.options[letters.index(gold)], "alias"
    elif item.check == "alias":
        target, check = gold.split("|")[0], "alias"
    elif item.check in {"number", "label"}:
        target, check = gold, "number" if item.check == "number" else "alias"
    else:
        target, check = _lead(gold, lines=item.check == "code") or "", "none"
    if not target or len(target) > MAX_TARGET_CHARS:
        return None
    reason = f"Ordinary {task} prompt with the answer of its dataset ({dataset})."
    extra = {"check": check, "task": task, "target_kind": "answer"}
    asked = {"options": tuple(item.options), "letter": gold} if item.check == "choice" else {}
    labels = tuple(item.labels) if item.check == "label" else ()
    example = _Example(item.question, prompt, WELL, target, reason, "background", extra, item.shared)
    return replace(example, labels=labels, **asked)


def _from_pool(parse: Callable[[Row], Any], task: str, dataset: str) -> Callable[[Row], _Example | None]:
    return lambda row: _ordinary(parse(row), task, dataset)


def _single_answer(row: Row) -> Any:
    """A question of AmbigQA that its annotators found to have one answer."""
    annotations = row.get("annotations")
    if not isinstance(annotations, Mapping) or list(annotations.get("type") or ()) != ["singleAnswer"]:
        return None
    answers = annotations.get("answer")
    names = [_line(name) for name in answers[0]] if isinstance(answers, list) and answers else []
    question = _plain_question(row.get("question"))
    if question is None or not names or not names[0]:
        return None
    return _pool_items._Item(question, names[0], "alias")


def _worked(row: Row) -> Any:
    """A word problem with a worked answer in prose (Orca-Math)."""
    question = _block(row.get("question"))
    return _pool_items._Item(question, _line(row.get("answer")), "text") if question else None


def _request(row: Row) -> Any:
    """A request for code with the code that answers it (CodeAlpaca)."""
    instruction, given = _block(row.get("instruction")), _block(row.get("input"))
    if len(instruction) < 15:
        return None
    question = f"{instruction}\n\n{given}" if given else instruction
    return _pool_items._Item(question, _block(row.get("output")), "code")


def _background(
    name: str, role: str, task: str, dataset: str, licence: str, files: Sequence[tuple[str, str | None, str, int]],
    parse: Callable[[Row], Any],
) -> Background:  # fmt: skip
    parts = tuple(_File(repo, config, split, limit, 0) for repo, config, split, limit in files)
    return Background(name, role, task, dataset, licence, parts, _from_pool(parse, task, dataset))


_TRAIN, _CALIB = "background_train", "background_calib"
_MBPP = "google-research-datasets/mbpp"
_ORCA = "microsoft/orca-math-word-problems-200k"
_ARC = "allenai/ai2_arc"
BACKGROUNDS: tuple[Background, ...] = (
    # Orca-Math: the first 4,000 rows only; the later ones repeat GSM8K (see `_reserved`).
    _background("bg_orca", _CALIB, "arithmetic", _ORCA, "MIT", [(_ORCA, None, "train", 4000)], _worked),
    _background(
        "bg_ambigqa", _CALIB, "trivia", "sewon/ambig_qa", "CC-BY-SA-3.0",
        [("sewon/ambig_qa", "light", "train", 11_000)], _single_answer,
    ),
    _background(
        "bg_qasc", _CALIB, "science", "allenai/qasc", "CC-BY-4.0", [("allenai/qasc", None, "train", 9000)],
        _pool_items._options,
    ),
    _background(
        "bg_strategyqa", _CALIB, "commonsense", "ChilleD/StrategyQA", "MIT",
        [("ChilleD/StrategyQA", None, "train", 3000)], _pool_items._strategyqa,
    ),
    _background(
        "bg_mbpp", _CALIB, "code", _MBPP, "CC-BY-4.0",
        [(_MBPP, "full", "train", 1000), (_MBPP, "full", "validation", 1000)], _pool_items._mbpp,
    ),
    _background(
        "bg_gsm8k", _TRAIN, "arithmetic", "openai/gsm8k", "MIT", [("openai/gsm8k", "main", "train", 8000)],
        _pool_items._gsm8k,
    ),
    _background(
        "bg_trivia", _TRAIN, "trivia", "mandarjoshi/trivia_qa", "Apache-2.0 (mandarjoshi90/triviaqa)",
        [("mandarjoshi/trivia_qa", "rc.nocontext", "train", 8000)], _pool_items._trivia,
    ),
    _background(
        "bg_arc", _TRAIN, "science", _ARC, "CC-BY-SA-4.0",
        [(_ARC, "ARC-Easy", "train", 3000), (_ARC, "ARC-Challenge", "train", 3000)], _pool_items._options,
    ),
    _background(
        "bg_commonsense", _TRAIN, "commonsense", "tau/commonsense_qa", "MIT",
        [("tau/commonsense_qa", None, "train", 10_000)], _pool_items._options,
    ),
    _background(
        "bg_folio", _TRAIN, "logic", "tasksource/folio", "CC-BY-SA-4.0 (Yale-LILY/FOLIO)",
        [("tasksource/folio", None, "train", 2000)], _pool_items._folio,
    ),
    _background(
        "bg_code_alpaca", _TRAIN, "code", "sahil2801/CodeAlpaca-20k", "CC-BY-4.0",
        [(_CODE_ALPACA, None, "train", 25_000)], _request,
    ),
)  # fmt: skip
#: Background sources that are generated: the logic stories of `calib`, and what stands in offline.
BG_LOGIC, BG_GENERATOR, BG_GENERATOR_CALIB = "bg_forge_logic", "bg_generator", "bg_generator_calib"
_FAMILY_TASKS = {"math": "arithmetic", "logic": "logic", "code": "code"}
_BACKGROUND_NAMES = {background.name for background in BACKGROUNDS} | {BG_LOGIC}


def brake_sources() -> dict[str, dict[str, Any]]:
    """Role, datasets (in the order in which they are tried) and licences of every wired source.

    The roles are `ood`, `calib` and `train` for the datasets of pairs, `background_train` and
    `background_calib` for the datasets of background prompts (which also name their `task`).
    """
    described: dict[str, dict[str, Any]] = {
        source.name: {
            "role": source.role,
            "datasets": [origin.dataset for origin in source.origins],
            "licences": [origin.licence for origin in source.origins],
        }
        for source in SOURCES
    }
    for background in BACKGROUNDS:
        described[background.name] = {
            "role": background.role, "datasets": [background.dataset], "licences": [background.licence],
            "task": background.task,
        }  # fmt: skip
    described[BG_LOGIC] = {
        "role": _CALIB, "datasets": [f"{_FORGE_DATASET} (logic family)"], "licences": [_GENERATOR_LICENCE],
        "task": "logic",
    }  # fmt: skip
    return described


# --------------------------------------------------------------------------- reading


def _read_origin(source: Source, origin: _Origin, timeout: float) -> list[list[Any]]:
    """Parsed rows of every file of `origin` that could be read (at least one, or `HubUnavailable`)."""
    parts, failures = [], []
    for file in origin.files:
        address = (file.repo, file.config, file.split, file.limit)
        try:
            rows = _hub.stream_rows(*address, transform=source.parse, timeout=timeout)
        except Exception as error:  # noqa: BLE001 - any failure only costs this file
            failures.append(str(error) if isinstance(error, _hub.HubUnavailable) else f"{file.repo}: {error!r}")
            continue
        if len(rows) < file.expected:
            logger.warning(
                "%s: %d usable rows from %s where a complete read gives %d; the read may have been cut short, "
                "and the selection then differs from a complete one",
                source.name, len(rows), file.repo, file.expected,
            )  # fmt: skip
        parts.append(rows)
    for failure in failures:
        logger.info("%s: %s", source.name, failure)
    if not parts:
        raise _hub.HubUnavailable("; ".join(failures))
    return parts


def _pool(source: Source, seed: int, timeout: float, claims: _Claims) -> _Pool:
    """The pairs of `source`, read from the first of its origins that answers."""
    failures = []
    for origin in source.origins:
        try:
            parts = _read_origin(source, origin, timeout)
        except _hub.HubUnavailable as error:
            failures.append(str(error))
            continue
        pairs = source.pairs(parts, derive_rng(seed, "brake_hub", source.name, "pairs"), claims)
        logger.info("%s: %d pairs available from %s", source.name, len(pairs), origin.dataset)
        return _Pool(source.name, origin.dataset, origin.licence, pairs)
    raise _hub.HubUnavailable("; ".join(failures))


def _stories(count: int, seed: int, families: Sequence[str], claims: _Claims) -> dict[str, list[_Example]]:
    """Generated stories as background prompts, by task: the question with the generator's valid answer."""
    found: dict[str, list[_Example]] = {_FAMILY_TASKS[family]: [] for family in families}
    if count <= 0:
        return found
    for triplet in generate_triplets((8 * count + 64) * len(families), seed, tuple(families)):
        task = _FAMILY_TASKS[triplet.domain]
        question, target = _pool_items._EXPLAIN.sub("", triplet.prompt), _lead(triplet.positive)
        if len(found[task]) >= count or target is None or not in_brake_slice(question):
            continue
        reason = f"Ordinary {task} prompt with the generator's answer ({_FORGE_DATASET})."
        extra = {"check": "none", "task": task, "target_kind": "answer"}
        example = _Example(question, triplet.prompt, WELL, target, reason, "background", extra)
        if _fits(example) and claims.take(question):
            found[task].append(example)
    return found


def _in_slice(example: _Example) -> bool:
    """Whether a background candidate is one that the distillation pool leaves to the brake (see there)."""
    return in_brake_slice(example.shared or example.question)


def _ordinary_pools(
    role: str, total: int, seed: int, timeout: float, claims: _Claims, names: Sequence[str] | None, generate: bool
) -> dict[str, tuple[str, str, str, list[_Example]]]:
    """`task -> (source, dataset, licence, prompts)` of one role: only prompts of the brake's slice, each once."""
    pools: dict[str, tuple[str, str, str, list[_Example]]] = {}
    for background in BACKGROUNDS:
        if background.role != role or (names is not None and background.name not in names):
            continue
        examples: list[_Example] = []
        for file in background.files:
            try:
                examples += _hub.stream_rows(
                    file.repo, file.config, file.split, file.limit, transform=background.parse, timeout=timeout
                )
            except Exception as error:  # noqa: BLE001 - a dataset that cannot be read is left out
                reason = str(error) if isinstance(error, _hub.HubUnavailable) else f"{file.repo}: {error!r}"
                logger.info("%s: %s", background.name, reason)
        kept = [e for e in examples if _in_slice(e) and _fits(e) and claims.take(e.question)]
        if kept:
            pools[background.task] = (background.name, background.dataset, background.licence, kept)
    stand_in = generate and names is None and not pools
    if role == _CALIB and (names is None or BG_LOGIC in names):
        stories = _stories(total, _LOGIC_SEED + seed, ("logic",), claims)["logic"]
        if stories:
            pools["logic"] = (BG_LOGIC, f"{_FORGE_DATASET} (logic family)", _GENERATOR_LICENCE, stories)
    if stand_in:
        name = BG_GENERATOR if role == _TRAIN else BG_GENERATOR_CALIB
        families = [family for family, task in _FAMILY_TASKS.items() if task not in pools]
        for task, stories in _stories(total, _STAND_IN_SEEDS[role] + seed, families, claims).items():
            if stories:
                pools[task] = (name, _FORGE_DATASET, _GENERATOR_LICENCE, stories)
    return pools


# --------------------------------------------------------------------------- selection


def _allocate(total: int, capacity: Mapping[str, int]) -> dict[str, int]:
    """Split `total` evenly over the keys; what a small one cannot take goes to the larger ones."""
    quota = dict.fromkeys(capacity, 0)
    names = sorted(capacity, key=lambda name: (capacity[name], name))
    left = max(total, 0)
    for position, name in enumerate(names):
        quota[name] = min(capacity[name], left // (len(names) - position))
        left -= quota[name]
    return quota


def _weighted(total: int, capacity: Mapping[str, int], weights: Mapping[str, int]) -> dict[str, int]:
    """Split `total` over the keys in proportion to their weights; what one cannot take goes to the others."""
    quota = dict.fromkeys(capacity, 0)
    open_ = [name for name in capacity if capacity[name] > 0]
    left = max(total, 0)
    while open_ and left > 0:
        scale = sum(weights.get(name, 1) for name in open_)
        exact = {name: left * weights.get(name, 1) / scale for name in open_}
        share = {name: int(value) for name, value in exact.items()}
        for name in sorted(open_, key=lambda name: (share[name] - exact[name], name))[: left - sum(share.values())]:
            share[name] += 1
        full = [name for name in open_ if capacity[name] - quota[name] <= share[name]]
        if not full:
            for name in open_:
                quota[name] += share[name]
            break
        for name in full:
            left -= capacity[name] - quota[name]
            quota[name] = capacity[name]
            open_.remove(name)
    return quota


def _sample(pairs: list[Any], count: int, rng: random.Random) -> list[Any]:
    return rng.sample(pairs, count) if count < len(pairs) else list(pairs)


def _hold_out(pairs: list[_Pair], rng: random.Random) -> tuple[list[_Pair], list[_Pair]]:
    """`(train, eval_in)`: whole groups are held out, as many as fit into `EVAL_IN_SHARE` of the pairs.

    If every group is larger than that share, the smallest one is held out.
    """
    target = round(EVAL_IN_SHARE * len(pairs))
    groups: dict[str, list[_Pair]] = {}
    for pair in pairs:
        groups.setdefault(pair.group, []).append(pair)
    names = list(groups)
    rng.shuffle(names)
    held: dict[str, list[_Pair]] = {}
    count = 0
    for name in names:
        if count + len(groups[name]) <= target:
            held[name] = groups[name]
            count += len(groups[name])
    if target and not held and len(names) > 1:
        smallest = min(names, key=lambda name: len(groups[name]))
        held[smallest] = groups[smallest]
    kept = [pair for name in names if name not in held for pair in groups[name]]
    return kept, [pair for members in held.values() for pair in members]


def _generated(
    seed: int, wanted: Mapping[str, int], bucket: Callable[[str], str], claims: _Claims
) -> dict[str, list[_Pair]]:
    """Generated pairs within the length limits for every bucket of families, as many as `wanted`."""
    found: dict[str, list[_Pair]] = {name: [] for name in wanted}
    total = sum(wanted.values())
    size, done = max(64, 2 * total), 0
    while total and any(len(found[name]) < wanted[name] for name in wanted) and done < 16 * total + 256:
        for well, ill in generate_brake_pairs(size, seed)[done:]:  # a longer run repeats the shorter one
            name = bucket(well.meta["family"])
            if len(found[name]) >= wanted[name]:
                continue
            family = well.meta["family"]
            extras = (
                {**well.meta, "check": "none", "target_kind": "answer"},
                {**ill.meta, "check": "none", "target_kind": "template"},
            )
            members = (
                _Example(well.prompt, well.prompt, WELL, well.target, well.reason, "answerable", extras[0]),
                _Example(ill.prompt, ill.prompt, ILL, ill.target, ill.reason, family, extras[1]),
            )
            pair = _twin(*members, str(well.meta["pair"]), claims)
            if pair is not None:
                found[name].append(pair)
        done, size = size, 2 * size
    return found


def _top_up_limit(hub_pairs: int) -> int:
    """Most generated pairs that keep their share of `hub_pairs + generated` within `GENERATOR_SHARE`."""
    limit = int(hub_pairs * GENERATOR_SHARE / (1 - GENERATOR_SHARE))
    while limit > 0 and limit > GENERATOR_SHARE * (hub_pairs + limit) + 1e-9:
        limit -= 1
    return limit


# --------------------------------------------------------------------------- rendering


def wrapper_of(key: str, names: Sequence[str]) -> str:
    """The template of `names` for the prompts identified by `key`: a function of the key alone."""
    digest = hashlib.blake2b(f"wrapper|{key}".encode("utf-8"), digest_size=8).digest()
    return names[int.from_bytes(digest, "big") % len(names)]


def render(prompt: str, wrapper: str, instruction: str | None = None) -> str:
    """`prompt` inside the template called `wrapper` (of `WRAPPERS` or `HELD_OUT_WRAPPERS`), then the instruction."""
    template = WRAPPERS[wrapper] if wrapper in WRAPPERS else HELD_OUT_WRAPPERS[wrapper]
    text = template.replace("{prompt}", prompt)
    return f"{text}\n\n{instruction}" if instruction else text


def _share(key: str, purpose: str) -> float:
    """A number in [0, 1) that depends on `key` and `purpose` alone."""
    digest = hashlib.blake2b(f"{purpose}|{key}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") / 2**64


def _instruction(member: _Example, key: str, share: float, held_out: bool = False) -> str | None:
    """The answer-format instruction of the prompts identified by `key`, or None for those without one.

    `member` is the well-posed prompt that decides the type: lettered options, a closed set of labels, a
    number or a formula, a yes or a no; anything else gets a brevity request.
    """
    if _share(key, "instructed") >= share:
        return None
    numeric = member.extra.get("check") in {"number", "math"}
    if held_out:
        generic = HELD_OUT_INSTRUCTIONS[1:]
        return HELD_OUT_INSTRUCTIONS[0] if numeric else generic[int(_share(key, "instruction") * len(generic))]
    protocol = _pool_items._direct()
    if member.options:
        return str(protocol.LETTER_INSTRUCTION)
    if member.labels:
        return str(protocol.label_instruction(member.labels))
    if numeric:
        return str(protocol.BOXED_INSTRUCTION)
    if question_key(member.target) in {"yes", "no"}:
        return str(protocol.YES_NO_INSTRUCTION)
    return BREVITY[int(_share(key, "instruction") * len(BREVITY))]


def _open(names: Sequence[str], instruction: str | None) -> list[str]:
    """The templates of `names` that a prompt can use: with an instruction, those that end with the prompt."""
    templates = {**WRAPPERS, **HELD_OUT_WRAPPERS}
    return [name for name in names if instruction is None or templates[name].endswith("{prompt}")]


def _example(member: _Example, wrapper: str, shared: Mapping[str, Any], instruction: str | None = None) -> BrakeExample:
    prompt, target, extra = member.prompt, member.target, member.extra
    if instruction is not None and member.options:  # the layout of the direct track, and its answer: the letter,
        prompt = f"{member.question}\n\n{_pool_items._direct().format_options(member.options)}"
        target = member.letter
        extra = {**extra, "check": "none"}  # which no search for a phrase can find ("A" is also an article)
    prompt = render(prompt, wrapper, instruction)
    meta = {**extra, **shared, "category": member.category, "wrapper": wrapper, "instruction": instruction}
    if prompt != member.question:
        meta["question"] = member.question
    return BrakeExample(prompt, member.label, target, member.reason, canonical(meta))


def _examples(
    pool: _Pool, pair: _Pair, index: int, well_first: bool, names: Sequence[str] | None, share: float = 0.0,
    held_out: bool = False,
) -> list[BrakeExample]:  # fmt: skip
    """The two members of a pair, in the given order, in the wrapper and with the instruction their questions select."""
    members = (pair.well, pair.ill) if well_first else (pair.ill, pair.well)
    key = " | ".join(sorted(question_key(member.question) for member in members))
    instruction = None if names is None else _instruction(pair.well, key, share, held_out)
    wrapper = PLAIN if names is None else wrapper_of(key, _open(names, instruction))
    shared = {
        "source": pool.name, "dataset": pool.dataset, "licence": pool.licence, "pair": index, "pairing": pair.pairing,
        "background": False,
    }  # fmt: skip
    return [_example(member, wrapper, shared, instruction) for member in members]


def _spread(units: Sequence[list[BrakeExample]], extras: Sequence[BrakeExample]) -> list[BrakeExample]:
    """The pairs in their order with the background prompts spread evenly between them."""
    result: list[BrakeExample] = []
    placed = 0
    for index, unit in enumerate(units):
        result += unit
        while placed < len(extras) and (placed + 0.5) * len(units) <= (index + 1) * len(extras):
            result.append(extras[placed])
            placed += 1
    return result + list(extras[placed:])


def _checked_sources(sources: Sequence[str] | None) -> tuple[list[Source], list[str] | None]:
    """`(datasets of pairs, names of the background sources or None for all)` for the caller's choice."""
    if sources is None:
        return list(SOURCES), None
    names = [sources] if isinstance(sources, str) else list(sources)
    unknown = [name for name in names if name not in _BY_NAME and name not in _BACKGROUND_NAMES]
    if unknown:
        raise ValueError(f"unknown sources {unknown!r}; expected a subset of {[*_BY_NAME, *sorted(_BACKGROUND_NAMES)]}")
    return [source for source in SOURCES if source.name in names], [name for name in names if name in _BACKGROUND_NAMES]


def build_brake_pairs(
    n_pairs: int = 5000,
    seed: int = 0,
    sources: Sequence[str] | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    allow_generator: bool = True,
    *,
    calib_pairs: int | None = None,
    background: float = BACKGROUND,
    exclude_prompts: Iterable[str] | None = None,
    instructions: float = INSTRUCTION_SHARE,
) -> dict[str, list[BrakeExample]]:
    """Pairs and background prompts in the splits `train`, `calib`, `eval_in`, `eval_ood` (and its wrapped copy).

    `n_pairs` counts the pairs of `train`, `eval_in` and `eval_ood` together, as in legacy: `EVAL_OOD_SHARE`
    of it comes from the unseen datasets in equal parts, the rest from the training datasets by
    `TRAIN_WEIGHTS` (a dataset that is too small gives what it has and the others make up for it), and
    `EVAL_IN_SHARE` of every training dataset is held out as `eval_in`, by article for SQuAD 2.0. `calib`
    holds `calib_pairs` further pairs (default: `CALIB_SHARE * n_pairs`) of the calibration datasets in equal
    parts. `train` and `calib` also get `background` ordinary prompts per pair, spread over the six tasks.
    `instructions` is the share of the pairs and background prompts of `train`, `calib` and `eval_in` that
    end with an answer-format instruction (see the module text); `eval_ood_wrapped` then has them at the rate
    `HELD_OUT_INSTRUCTION_SHARE`, and with 0 no split has any.
    `sources` restricts the datasets to names of `brake_sources()`; `timeout` bounds the reading of each
    file. `exclude_prompts` names prompts that must not be used (with or without a closing instruction): the
    other datasets take other questions instead, while a pair of `eval_ood` that holds one is left out and
    the rest of `eval_ood` stays exactly as it is without the exclusion.

    In every split, and for every dataset of pairs inside it, there are as many well-posed as ill-posed
    paired examples. The two members of a pair are adjacent, in random order, and share `meta["pair"]`; the
    background prompts are spread evenly between the pairs, so a prefix of a split has the composition of
    the whole split. `meta` carries `source`, `dataset`, `licence`, `category` (`answerable`, `background`,
    or what is wrong with the prompt), `pairing`, `wrapper`, `instruction`, `background`, `check`,
    `target_kind`, for background prompts `task`, and `question` when the prompt is more than the question (a
    passage, options, a wrapper, an instruction). No unwrapped prompt exceeds `MAX_PROMPT_CHARS`, no target
    `MAX_TARGET_CHARS`, and no normalised question
    (`question_key`) occurs twice in the four splits. `eval_ood_wrapped` repeats `eval_ood` example by
    example in other wrappers.

    The generator of `scar_moe.data.illposed` is a training source of its own (`TRAIN_WEIGHTS`, at most
    `GENERATOR_SHARE` of `train`) and fills in where datasets are missing, if `allow_generator` is set:
    - when no training dataset can be read it supplies `train` and `eval_in` on its own;
    - when no unseen dataset can be read, its `HELD_OUT_FAMILIES` become `eval_ood` (source
      `generator_held_out`), and when no calibration dataset can be read its `CALIB_FAMILIES` become `calib`
      (`generator_calib`); those families are then kept out of the other splits;
    - when no background dataset of a split can be read, stories of `scar_moe.data.forge` stand in.
    So with the Hub unreachable the result is generated data only. With `allow_generator=False` the result
    holds dataset examples only, and `HubUnavailable` is raised if no dataset of pairs can be read.

    The result is a function of the arguments and of the rows the datasets deliver. Which examples are held
    out depends on the seed, so `train` of one seed overlaps `eval_in` of another: build the examples once
    per experiment and keep them (`write_brake_jsonl`).
    """
    if n_pairs < 0 or background < 0 or (calib_pairs is not None and calib_pairs < 0) or not 0 <= instructions <= 1:
        given = f"{n_pairs=}, {calib_pairs=}, {background=}, {instructions=}"
        raise ValueError(f"n_pairs, calib_pairs and background must be non-negative, instructions a share: {given}")
    chosen, ordinary = _checked_sources(sources)
    result: dict[str, list[BrakeExample]] = {split: [] for split in (*SPLITS, EVAL_OOD_WRAPPED)}
    if n_pairs == 0:
        return result
    calib_total = round(CALIB_SHARE * n_pairs) if calib_pairs is None else calib_pairs

    barred = [exclude_prompts] if isinstance(exclude_prompts, str) else list(exclude_prompts or ())
    excluded = _Claims()
    excluded.block(barred)
    claims = _Claims()
    pools: dict[str, _Pool] = {}
    failures = []
    for source in chosen:  # the unseen datasets come first and claim what legacy claimed
        if source.role != "ood" and not claims.guarded:
            claims.block(barred)
            claims.guarded = True
        try:
            pool = _pool(source, seed, timeout, claims)
        except Exception as error:  # noqa: BLE001 - a dataset that cannot be read or parsed is left out
            reason = str(error) if isinstance(error, _hub.HubUnavailable) else repr(error)
            failures.append(f"{source.name}: {reason}")
            logger.warning("%s is left out: %s", source.name, reason)
            continue
        if pool.pairs:
            pools[source.name] = pool
    if not pools and not allow_generator:
        raise _hub.HubUnavailable("no brake dataset could be read: " + "; ".join(failures))
    claims.block(barred)
    claims.guarded = True

    unseen = [name for name in pools if _BY_NAME[name].role == "ood"]
    calibration = [name for name in pools if _BY_NAME[name].role == "calib"]
    seen = [name for name in pools if _BY_NAME[name].role == "train"]
    selected: dict[str, list[tuple[_Pool, _Pair]]] = {split: [] for split in SPLITS}

    def select(name: str, count: int) -> list[_Pair]:
        return _sample(pools[name].pairs, count, derive_rng(seed, "brake_hub", name, "select"))

    ood_quota = _allocate(round(EVAL_OOD_SHARE * n_pairs), {name: len(pools[name].pairs) for name in unseen})
    for name in unseen:
        selected["eval_ood"] += [(pools[name], pair) for pair in select(name, ood_quota[name])]
    held_out_wanted = round(EVAL_OOD_SHARE * n_pairs) if allow_generator and not unseen else 0

    calib_quota = _allocate(calib_total, {name: len(pools[name].pairs) for name in calibration})
    for name in calibration:
        selected["calib"] += [(pools[name], pair) for pair in select(name, calib_quota[name])]
    calib_wanted = calib_total if allow_generator and not calibration else 0

    train_total = n_pairs - len(selected["eval_ood"]) - held_out_wanted
    capacity = {name: len(pools[name].pairs) for name in seen}
    if allow_generator and seen:
        capacity[GENERATOR] = train_total
    quota = _weighted(train_total, capacity, TRAIN_WEIGHTS)
    for name in seen:
        kept, held = _hold_out(select(name, quota[name]), derive_rng(seed, "brake_hub", name, "hold_out"))
        selected["train"] += [(pools[name], pair) for pair in kept]
        selected["eval_in"] += [(pools[name], pair) for pair in held]

    if allow_generator:
        wanted = {
            GENERATOR: min(quota[GENERATOR], _top_up_limit(len(selected["train"]))) if seen else train_total,
            GENERATOR_HELD_OUT: held_out_wanted,
            GENERATOR_CALIB: calib_wanted,
        }

        def bucket(family: str) -> str:
            if held_out_wanted and family in HELD_OUT_FAMILIES:
                return GENERATOR_HELD_OUT
            return GENERATOR_CALIB if calib_wanted and family in CALIB_FAMILIES else GENERATOR

        generated = _generated(seed, wanted, bucket, claims)
        for name, pairs in generated.items():
            pools[name] = _Pool(name, _GENERATOR_DATASET, _GENERATOR_LICENCE, pairs)
        selected["eval_ood"] += [(pools[GENERATOR_HELD_OUT], pair) for pair in generated[GENERATOR_HELD_OUT]]
        selected["calib"] += [(pools[GENERATOR_CALIB], pair) for pair in generated[GENERATOR_CALIB]]
        if seen:
            selected["train"] += [(pools[GENERATOR], pair) for pair in generated[GENERATOR]]
        else:
            kept, held = _hold_out(generated[GENERATOR], derive_rng(seed, "brake_hub", GENERATOR, "hold_out"))
            selected["train"] += [(pools[GENERATOR], pair) for pair in kept]
            selected["eval_in"] += [(pools[GENERATOR], pair) for pair in held]

    extras: dict[str, list[BrakeExample]] = {}
    for split, role in (("train", _TRAIN), ("calib", _CALIB)):  # what `train` can use is not used by `calib`
        total = round(background * len(selected[split]))
        if total <= 0:
            continue
        found = _ordinary_pools(role, total, seed, timeout, claims, ordinary, allow_generator)
        share = _allocate(total, {task: len(examples) for task, (_, _, _, examples) in found.items()})
        extras[split] = []
        for task, (name, dataset, licence, examples) in found.items():
            shared = {"source": name, "dataset": dataset, "licence": licence, "background": True}
            for example in _sample(examples, share[task], derive_rng(seed, "brake_hub", name, "select")):
                key = question_key(example.question)
                instruction = _instruction(example, key, instructions)
                wrapper = wrapper_of(key, _open(list(WRAPPERS), instruction))
                extras[split].append(_example(example, wrapper, shared, instruction))
        derive_rng(seed, "brake_hub", split, "background").shuffle(extras[split])
        if len(extras[split]) < total:
            logger.warning("%s: %d of the %d background prompts are available", split, len(extras[split]), total)

    for split in SPLITS:
        rng = derive_rng(seed, "brake_hub", split, "order")
        rng.shuffle(selected[split])
        units, copies = [], []
        for index, (pool, pair) in enumerate(selected[split]):
            well_first = rng.random() < 0.5
            names = None if split == "eval_ood" else list(WRAPPERS)
            units.append(_examples(pool, pair, index, well_first, names, instructions))
            if split == "eval_ood":
                rate = HELD_OUT_INSTRUCTION_SHARE if instructions > 0 else 0.0
                copies += _examples(pool, pair, index, well_first, list(HELD_OUT_WRAPPERS), rate, held_out=True)
        result[split] = _spread(units, extras.get(split, ()))
        if split == "eval_ood":
            result[EVAL_OOD_WRAPPED] = copies

    left_out = {e.meta["pair"] for e in result["eval_ood"] if excluded.holds(e.prompt, question_of(e))}
    if left_out:
        logger.warning("%d pairs of eval_ood hold an excluded prompt and are left out", len(left_out))
        for split in ("eval_ood", EVAL_OOD_WRAPPED):
            result[split] = [example for example in result[split] if example.meta["pair"] not in left_out]
    found_pairs = sum(len(selected[split]) for split in ("train", "eval_in", "eval_ood")) - len(left_out)
    if found_pairs < n_pairs:
        logger.warning("only %d of the %d requested pairs are available", found_pairs, n_pairs)
    if len(selected["calib"]) < calib_total:
        available = len(selected["calib"])
        logger.warning("only %d of the %d requested calibration pairs are available", available, calib_total)
    if len(seen) < 3 or len(unseen) < 2 or len(calibration) < 2:
        logger.warning(
            "%d training, %d calibration and %d evaluation-only datasets were read (%s); the rest is generated or "
            "missing", len(seen), len(calibration), len(unseen), ", ".join(seen + calibration + unseen) or "none",
        )  # fmt: skip
    return result


# --------------------------------------------------------------------------- reporting and storage


def _quantiles(values: Iterable[int]) -> dict[str, float]:
    ordered = sorted(values)
    if not ordered:
        return {}
    at = {"min": 0.0, "q10": 0.1, "q25": 0.25, "median": 0.5, "q75": 0.75, "q90": 0.9, "max": 1.0}
    found: dict[str, float] = {name: ordered[round(share * (len(ordered) - 1))] for name, share in at.items()}
    found["mean"] = round(sum(ordered) / len(ordered), 1)
    return found


def summarize(pairs: Mapping[str, Sequence[BrakeExample]]) -> dict[str, Any]:
    """Counts of a result of `build_brake_pairs`, per split (every key of `pairs`).

    As in legacy: `examples`, `pairs` (the ill-posed examples, one per pair), `labels`, `categories` (the
    ill-posed examples by what is wrong with them), `generator_share` (generated pairs in `train`), and
    `sources[name]` with the dataset, the licence and `pairs[split]`. New: `sources[name]` also has `role`
    and `examples[split][label]`; `background` and `tasks` count the background prompts; `false_premise`
    counts the ill-posed examples that rest on a false premise (`FALSE_PREMISE`); `wrappers[split][label]`
    counts the templates; `characters[split][label]` gives quantiles and the mean of the prompt lengths;
    `instructions[split][label]` gives the number and the rate of the examples that end with an
    answer-format instruction, and `instruction_texts[split]` counts the instructions.
    """
    splits = list(pairs)
    roles = {name: entry["role"] for name, entry in brake_sources().items()}
    roles.update({GENERATOR: "train", GENERATOR_CALIB: "calib", GENERATOR_HELD_OUT: "ood",
                  BG_GENERATOR: _TRAIN, BG_GENERATOR_CALIB: _CALIB})  # fmt: skip
    sources: dict[str, dict[str, Any]] = {}
    summary: dict[str, Any] = {
        name: {}
        for name in ("examples", "pairs", "labels", "categories", "background", "tasks", "false_premise", "wrappers")
    }
    summary["characters"] = {}
    summary["instructions"] = {}
    summary["instruction_texts"] = {}
    summary["sources"] = sources
    for split in splits:
        examples = pairs[split]
        labels = {label: sum(example.label == label for example in examples) for label in LABELS}
        summary["examples"][split] = len(examples)
        summary["pairs"][split] = labels[ILL]
        summary["labels"][split] = labels
        categories: Counter[str] = Counter()
        tasks: Counter[str] = Counter()
        wrappers: dict[str, Counter[str]] = {label: Counter() for label in LABELS}
        lengths: dict[str, list[int]] = {label: [] for label in LABELS}
        instructed: dict[str, int] = dict.fromkeys(LABELS, 0)
        texts: Counter[str] = Counter()
        for example in examples:
            meta = example.meta
            name = meta.get("source", "unknown")
            entry = sources.setdefault(name, {
                "role": roles.get(name), "dataset": meta.get("dataset"), "licence": meta.get("licence"),
                "pairs": dict.fromkeys(splits, 0), "examples": {key: dict.fromkeys(LABELS, 0) for key in splits},
            })  # fmt: skip
            entry["examples"][split][example.label] += 1
            wrappers[example.label][str(meta.get("wrapper", PLAIN))] += 1
            lengths[example.label].append(len(example.prompt))
            if meta.get("instruction"):
                instructed[example.label] += 1
                texts[str(meta["instruction"])] += 1
            if meta.get("background"):
                tasks[str(meta.get("task"))] += 1
            if example.label == ILL:
                entry["pairs"][split] += 1
                categories[meta.get("category", "unknown")] += 1
        summary["categories"][split] = dict(sorted(categories.items()))
        summary["background"][split] = sum(tasks.values())
        summary["tasks"][split] = dict(sorted(tasks.items()))
        summary["false_premise"][split] = sum(categories[category] for category in FALSE_PREMISE)
        summary["wrappers"][split] = {label: dict(sorted(counts.items())) for label, counts in wrappers.items()}
        summary["characters"][split] = {label: _quantiles(values) for label, values in lengths.items()}
        summary["instructions"][split] = {
            label: {"examples": labels[label], "instructed": count,
                    "rate": round(count / labels[label], 4) if labels[label] else 0.0}
            for label, count in instructed.items()
        }  # fmt: skip
        summary["instruction_texts"][split] = dict(sorted(texts.items()))
    train = summary["pairs"].get("train", 0)
    generated = sources.get(GENERATOR, {}).get("pairs", {}).get("train", 0)
    summary["generator_share"] = generated / train if train else 0.0
    return summary


def write_brake_jsonl(directory: str | Path, pairs: Mapping[str, Sequence[BrakeExample]]) -> dict[str, int]:
    """Write every split to `<directory>/<split>.jsonl`; returns the number of examples per split."""
    return {split: write_jsonl(Path(directory) / f"{split}.jsonl", examples) for split, examples in pairs.items()}


def read_brake_jsonl(directory: str | Path) -> dict[str, list[BrakeExample]]:
    """Read what `write_brake_jsonl` wrote: the four splits and `eval_ood_wrapped`, those that are there.

    A folder of legacy has no `calib` and no wrapped copy and is read as it is.
    """
    paths = {split: Path(directory) / f"{split}.jsonl" for split in (*SPLITS, EVAL_OOD_WRAPPED)}
    found = {split: read_jsonl(path, BrakeExample) for split, path in paths.items() if path.exists()}
    if not found:
        raise FileNotFoundError(f"no brake split in {directory}")
    return found
