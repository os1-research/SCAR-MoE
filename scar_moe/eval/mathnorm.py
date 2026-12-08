r"""Answer extraction and equivalence for MATH-style problems (pure Python; sympy is used only if importable).

Three layers, most conservative first:

1. Ports of the two standard graders:
   - Hendrycks et al. (`math_equivalence.py` of the MATH dataset): `last_boxed_only_string`, `remove_boxed`,
     `strip_string` (`_strip_string` there) and `hendrycks_equiv`;
   - Lewkowycz et al. 2022 (Minerva, appendix D; `minerva_math` in lm-evaluation-harness): `normalize_final_answer`.
2. `canonical`: one normal form built from both (plus `\text{}` unwrapping, spacing, degree / percent / currency
   signs, thousands separators, trailing unit words).
3. `is_equiv`: the graders above, then structure-aware comparison of the canonical forms: matrices entry by entry,
   tuples / intervals with matching brackets, unions and unbracketed lists as unordered collections, and single
   expressions by exact rational value (`fractions`) or, with sympy, by symbolic / high-precision equality.

Deliberate choices: answers are compared by value (`\frac{6}{4}` equals `\frac{3}{2}`, `0.75` equals `\frac34`),
decimals never equal irrational numbers (`3.14` is not `\pi`), brackets of intervals must agree, a list given
without brackets is unordered, a missing base subscript is accepted when the reference has one (`52` for `52_8`),
and a prediction written as `name = value` (`f(x) = 2x + 3`, `m + n = 5`) is compared by its value when the
reference is not an equation; `0` does not answer `5x - 7y + 11z + 4 = 0`, nor does that equation answer `0`.
Model text is never passed to `eval`: expressions are parsed by a small tokenizer and evaluated over a whitelist.
"""

from __future__ import annotations

import ast
import re
import signal
import threading
from contextlib import contextmanager
from fractions import Fraction
from typing import Any

__all__ = [
    "canonical",
    "extract_boxed",
    "hendrycks_equiv",
    "is_equiv",
    "last_boxed_only_string",
    "normalize_final_answer",
    "remove_boxed",
    "strip_string",
]


# ============================================================================================ Hendrycks et al.
def last_boxed_only_string(string: str) -> str | None:
    r"""The last `\boxed{...}` (or `\fbox{...}`) of `string` with its braces balanced, else `None`.

    As in the original, the brace-less form `\boxed 5` is returned up to the next `$`; unlike the original it is
    only used when it is the last `\boxed` of the text, so a stray "\boxed " in prose cannot hide a later answer.
    """
    index, command = string.rfind("\\boxed"), "\\boxed"
    if index < 0:
        index, command = string.rfind("\\fbox"), "\\fbox"
        if index < 0:
            return None
    start = index + len(command)
    rest = string[start:].lstrip(" ")
    if rest.startswith("{"):  # `\boxed{...}`, also written `\boxed {...}`
        start = len(string) - len(rest)
        end = _matching_brace(string, start)
        return command + string[start : end + 1] if end >= 0 else None
    if command == "\\boxed" and string.startswith(" ", start):
        return "\\boxed " + rest.split("$")[0]
    return None


def remove_boxed(string: str | None) -> str | None:
    r"""Content of a string returned by `last_boxed_only_string` (`None` for anything else)."""
    if string is None:
        return None
    if string.startswith("\\boxed "):
        return string[len("\\boxed ") :]
    for left in ("\\boxed{", "\\fbox{"):
        if string.startswith(left) and string.endswith("}"):
            return string[len(left) : -1]
    return None


def extract_boxed(text: str) -> str | None:
    r"""The final answer of a worked solution: content of its last `\boxed{}`, or `None` if there is none."""
    answer = remove_boxed(last_boxed_only_string(text))
    return answer.strip() if answer is not None else None


def _fix_fracs(string: str) -> str:
    substrs = string.split("\\frac")
    new_str = substrs[0]
    if len(substrs) > 1:
        for substr in substrs[1:]:
            new_str += "\\frac"
            if substr[0] == "{":
                new_str += substr
            else:
                if len(substr) < 2:
                    return string
                a, b = substr[0], substr[1]
                if b != "{":
                    new_str += "{" + a + "}{" + b + "}" + substr[2:]
                else:
                    new_str += "{" + a + "}" + b + substr[2:]
    return new_str


def _fix_a_slash_b(string: str) -> str:
    parts = string.split("/")
    if len(parts) != 2:
        return string
    try:
        a, b = int(parts[0]), int(parts[1])
    except ValueError:
        return string
    if string != f"{a}/{b}":
        return string
    return "\\frac{" + str(a) + "}{" + str(b) + "}"


def _remove_right_units(string: str) -> str:
    # "\\text{ " only ever occurs (at least in the val set) when describing units
    if "\\text{ " in string:
        splits = string.split("\\text{ ")
        assert len(splits) == 2
        return splits[0]
    return string


def _fix_sqrt(string: str) -> str:
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    new_string = splits[0]
    for split in splits[1:]:
        if split[0] != "{":
            new_string += "\\sqrt{" + split[0] + "}" + split[1:]
        else:
            new_string += "\\sqrt" + split
    return new_string


def strip_string(string: str) -> str:
    r"""`_strip_string` of the MATH grader, step for step. It may raise on malformed input (a `\frac` or `\sqrt`
    at the very end, two `\text{ ` units), exactly where the original does; `hendrycks_equiv` handles that."""
    string = string.replace("\n", "")  # linebreaks
    string = string.replace("\\!", "")  # remove inverse spaces
    string = string.replace("\\\\", "\\")  # replace \\ with \
    string = string.replace("tfrac", "frac")  # replace tfrac and dfrac with frac
    string = string.replace("dfrac", "frac")
    string = string.replace("\\left", "")  # remove \left and \right
    string = string.replace("\\right", "")
    string = string.replace("^{\\circ}", "")  # remove circ (degrees)
    string = string.replace("^\\circ", "")
    string = string.replace("\\$", "")  # remove dollar signs
    string = _remove_right_units(string)  # remove units (on the right)
    string = string.replace("\\%", "")  # remove percentage
    # " 0." equivalent to " ." and "{0." equivalent to "{." Alternatively, add "0" if "." is the start of the string
    string = string.replace(" .", " 0.")
    string = string.replace("{.", "{0.")
    if len(string) == 0:
        return string
    if string[0] == ".":
        string = "0" + string
    # to consider: get rid of e.g. "k = " or "q = " at beginning
    if len(string.split("=")) == 2 and len(string.split("=")[0]) <= 2:
        string = string.split("=")[1]
    string = _fix_sqrt(string)  # fix sqrt3 --> sqrt{3}
    string = string.replace(" ", "")  # remove spaces
    # \frac1b or \frac12 --> \frac{1}{b} and \frac{1}{2}, etc. Even works with \frac1{72} (but not \frac{72}1)
    string = _fix_fracs(string)
    if string == "0.5":  # manually change 0.5 --> \frac{1}{2}
        string = "\\frac{1}{2}"
    # NOTE: X/Y changed to \frac{X}{Y} in dataset, but in simple cases fix in case the model output is X/Y
    return _fix_a_slash_b(string)


def hendrycks_equiv(str1: str | None, str2: str | None) -> bool:
    """`is_equiv` of the MATH grader: equal after `strip_string`, or equal as given if stripping fails."""
    if str1 is None or str2 is None:
        return False
    try:
        return strip_string(str1) == strip_string(str2)
    except Exception:  # noqa: BLE001 - the original falls back on any failure
        return str1 == str2


# ============================================================================================ Minerva
SUBSTITUTIONS = [
    ("an ", ""), ("a ", ""), (".$", "$"), ("\\$", ""), (r"\ ", ""), (" ", ""), ("mbox", "text"),
    (",\\text{and}", ","), ("\\text{and}", ","), ("\\text{m}", "\\text{}"),
]  # fmt: skip
REMOVED_EXPRESSIONS = [
    "square", "ways", "integers", "dollars", "mph", "inches", "ft", "hours", "km", "units", "\\ldots", "sue",
    "points", "feet", "minutes", "digits", "cents", "degrees", "cm", "gm", "pounds", "meters", "meals", "edges",
    "students", "childrentickets", "multiples", "\\text{s}", "\\text{.}", "\\text{\ns}", "\\text{}^2",
    "\\text{}^3", "\\text{\n}", "\\text{}", r"\mathrm{th}", r"^\circ", r"^{\circ}", r"\;", r",\!", "{,}", '"',
    "\\dots",
]  # fmt: skip


def normalize_final_answer(final_answer: str) -> str:
    """Normalize a final answer to a quantitative reasoning question (Lewkowycz et al. 2022, appendix D)."""
    final_answer = final_answer.split("=")[-1]

    for before, after in SUBSTITUTIONS:
        final_answer = final_answer.replace(before, after)
    for expr in REMOVED_EXPRESSIONS:
        final_answer = final_answer.replace(expr, "")

    # Extract answer that is in LaTeX math, is bold, is surrounded by a box, etc.
    final_answer = re.sub(r"(.*?)(\$)(.*?)(\$)(.*)", "$\\3$", final_answer)
    final_answer = re.sub(r"(\\text\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\textbf\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\overline\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\boxed\{)(.*)(\})", "\\2", final_answer)

    # Normalize shorthand TeX:
    #  \fracab -> \frac{a}{b}
    #  \frac{abc}{bef} -> \frac{abc}{bef}
    #  \fracabc -> \frac{a}{b}c
    #  \sqrta -> \sqrt{a}
    #  \sqrtab -> sqrt{a}b
    final_answer = re.sub(r"(frac)([^{])(.)", "frac{\\2}{\\3}", final_answer)
    final_answer = re.sub(r"(sqrt)([^{])", "sqrt{\\2}", final_answer)
    final_answer = final_answer.replace("$", "")

    # Normalize 100,000 -> 100000
    if final_answer.replace(",", "").isdigit():
        final_answer = final_answer.replace(",", "")

    return final_answer


# ============================================================================================ canonical form
_WRAPPERS = (
    "text",
    "textbf",
    "textit",
    "textrm",
    "textsf",
    "mathrm",
    "mathbf",
    "mathit",
    "mathsf",
    "mbox",
    "boxed",
    "fbox",
    "operatorname",
)
_WRAPPER = re.compile(r"\\(?:" + "|".join(_WRAPPERS) + r")\{")
_SPACING = ("\\,", "\\;", "\\:", "\\!", "\\quad", "\\qquad", "~", "\\displaystyle", "\\textstyle", "\\limits")
_THOUSANDS = re.compile(r"^[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
# Whole-word units only (two-letter ones are limited to unambiguous abbreviations): `5m` may be five times m.
_UNITS = (
    "squareunits", "squareinches", "squarefeet", "squaremeters", "squarecentimeters", "cubicunits", "cubicinches",
    "cubicfeet", "cubicmeters", "cubiccentimeters", "centimeters", "millimeters", "kilometers", "meters", "inches",
    "inch", "feet", "foot", "yards", "miles", "units", "unit", "degrees", "degree", "dollars", "dollar", "cents",
    "hours", "hour", "minutes", "minute", "seconds", "second", "days", "years", "pounds", "ounces", "gallons",
    "liters", "grams", "kilograms", "percent", "mph", "cm", "mm", "km", "ft", "kg",
)  # fmt: skip
_UNIT_SUFFIX = re.compile(r"(?<=[\d})])(?:" + "|".join(sorted(_UNITS, key=len, reverse=True)) + r")(?:\^\{?[23]\}?)?$")


def _matching_brace(string: str, start: int) -> int:
    """Index of the `}` closing the `{` at `start`, or -1."""
    depth = 0
    for position in range(start, len(string)):
        if string[position] == "{":
            depth += 1
        elif string[position] == "}":
            depth -= 1
            if depth == 0:
                return position
    return -1


def _unwrap(string: str) -> str:
    r"""`\text{x}`, `\mathrm{x}`, `\boxed{x}` ... -> `x` (balanced braces, innermost last)."""
    while True:
        match = _WRAPPER.search(string)
        if match is None:
            return string
        end = _matching_brace(string, match.end() - 1)
        if end < 0:
            return string
        string = string[: match.start()] + string[match.end() : end] + string[end + 1 :]


_CONJUNCTION = re.compile(r",?\s*\\text\{\s*(?:and|or)\s*\}\s*|,?\s+(?:and|or)\s+")


def _join_conjunctions(string: str) -> str:
    r"""`1 \text{ and } 2`, `1, and 2`, `1 or 2` -> `1,2`: the items of a list, not a unit after the first one
    (the MATH grader cuts an answer at its first `\text{ `)."""
    return _CONJUNCTION.sub(",", string)


def canonical(answer: str) -> str:
    r"""Normal form of a final answer: the MATH grader's `strip_string` plus safe clean-ups.

    Removed: surrounding `$` / `\(...\)`, a trailing period, spacing commands, `\text{}`-like wrappers, degree,
    percent and currency signs, thousands separators, trailing unit words after a number, braces of a base
    subscript; purely alphabetic answers are lower-cased and `(B)` becomes `b`.
    """
    string = _join_conjunctions(answer.strip())
    for left, right in (("\\(", "\\)"), ("\\[", "\\]"), ("$$", "$$"), ("$", "$")):
        if len(string) >= len(left) + len(right) and string.startswith(left) and string.endswith(right):
            string = string[len(left) : len(string) - len(right)].strip()
    string = string.replace("\\ ", " ")
    for spacing in _SPACING:
        string = string.replace(spacing, " " if spacing in ("~", "\\quad", "\\qquad") else "")
    string = string.strip()
    while string.endswith(".") and len(string) > 1:
        string = string[:-1].rstrip()
    string = string.replace("\\sqrt[", "\\nthroot[")  # `_fix_sqrt` would brace the `[` of an n-th root
    try:
        string = strip_string(string)
    except Exception:  # noqa: BLE001 - malformed LaTeX: keep going with the cheap part of the normalisation
        string = string.replace("\n", "").replace("dfrac", "frac").replace("tfrac", "frac").replace(" ", "")
    string = _unwrap(string.replace("\\nthroot[", "\\sqrt["))
    for sign in ("^{\\circ}", "^\\circ", "\\degree", "°", "\\%", "%", "\\$", "$", "{,}"):
        string = string.replace(sign, "")
    if _THOUSANDS.match(string):
        string = string.replace(",", "")
    string = re.sub(r"_\{(\w+)\}", r"_\1", string)
    stripped = _UNIT_SUFFIX.sub("", string)
    if stripped != string and stripped:
        string = stripped
    choice = re.fullmatch(r"\(([A-Za-z])\)", string)
    if choice:
        string = choice.group(1)
    if string.isalpha():
        string = string.lower()
    return string


# ============================================================================================ expression values
class _Unparseable(ValueError):
    pass


_FUNCTIONS = ("sqrt", "sin", "cos", "tan", "cot", "sec", "csc", "log", "ln", "exp", "arcsin", "arccos", "arctan")
_CONSTANTS = ("pi", "oo")
_COMMANDS = {
    "pi": "pi", "infty": "oo", "cdot": "*", "times": "*", "div": "/", "left": "", "right": "",
    "ln": "ln ", "log": "log ",
    "sin": "sin ", "cos": "cos ", "tan": "tan ", "cot": "cot ", "sec": "sec ", "csc": "csc ", "exp": "exp ",
    "arcsin": "arcsin ", "arccos": "arccos ", "arctan": "arctan ",
}  # fmt: skip
_MAX_EXPRESSION = 200
_MAX_EXPONENT = 512
_MAX_SYMBOLIC_EXPONENT = 64


_COMMAND_NAMES = sorted(_COMMANDS, key=len, reverse=True)
_LETTERS = re.compile(r"\\([A-Za-z]+)")


def _command(latex: str, start: int) -> tuple[str, int]:
    r"""The known command starting at the backslash at `start`, and the index after it.

    Spaces are gone by now (`\pi r^2` arrives as `\pir^2`, `\sin x` as `\sinx`), so the longest known name that
    prefixes the letters is taken.
    """
    match = _LETTERS.match(latex, start)
    known = next((name for name in _COMMAND_NAMES if match is not None and match.group(1).startswith(name)), None)
    if known is None:
        raise _Unparseable(f"unsupported LaTeX at {latex[start : start + 12]!r}")
    return known, start + 1 + len(known)


def _group(string: str, start: int) -> tuple[str, int]:
    """A `{...}` group starting at `start` (content, next index), or the single character there."""
    if start >= len(string):
        raise _Unparseable("missing argument")
    if string[start] == "{":
        end = _matching_brace(string, start)
        if end < 0:
            raise _Unparseable("unbalanced braces")
        return string[start + 1 : end], end + 1
    if string[start] == "\\":  # a command as an argument, e.g. x^\pi
        name, end = _command(string, start)
        return "\\" + name, end
    if string[start].isdigit():  # `2^10` is written by people who mean 2^{10}
        match = re.compile(r"\d+").match(string, start)
        return match.group(), match.end()
    return string[start], start + 1


def _to_expression(latex: str) -> str:
    r"""Translate (canonical) LaTeX into an arithmetic expression over numbers, letters and whitelisted names.

    `\frac{a}{b}` -> `((a)/(b))`, `\sqrt[n]{a}` -> `((a)**(1/(n)))`, `a^{b}` -> `a**(b)`, `\pi` -> `pi`,
    `\cdot` -> `*`. Anything else that starts with a backslash is not an expression.
    """
    out: list[str] = []
    index = 0
    while index < len(latex):
        char = latex[index]
        if latex.startswith("\\frac", index):
            numerator, index = _group(latex, index + 5)
            denominator, index = _group(latex, index)
            out.append(f"(({_to_expression(numerator)})/({_to_expression(denominator)}))")
        elif latex.startswith("\\sqrt", index):
            index += 5
            root = None
            if index < len(latex) and latex[index] == "[":
                close = latex.find("]", index)
                if close < 0:
                    raise _Unparseable("unbalanced root")
                root, index = latex[index + 1 : close], close + 1
            radicand, index = _group(latex, index)
            if root is None:
                out.append(f"sqrt({_to_expression(radicand)})")
            else:
                out.append(f"(({_to_expression(radicand)})**(1/({_to_expression(root)})))")
        elif char == "^":
            exponent, index = _group(latex, index + 1)
            out.append(f"**({_to_expression(exponent)})")
        elif char == "{":
            group, index = _group(latex, index)
            out.append(f"({_to_expression(group)})")
        elif char == "\\":
            name, index = _command(latex, index)
            out.append(_COMMANDS[name])
        elif char in "[]|_=<>!&'\"}":
            raise _Unparseable(f"unsupported character {char!r}")
        else:
            out.append(char)
            index += 1
    return "".join(out)


_TOKEN = re.compile(r"\s*(?:(?P<number>\d+(?:\.\d+)?|\.\d+)|(?P<name>[A-Za-z]+)|(?P<op>\*\*|[-+*/(),]))")
_NAMES = sorted(_FUNCTIONS + _CONSTANTS, key=len, reverse=True)
_MAX_SYMBOL_RUN = 3


def _number(text: str) -> str:
    """A decimal literal as an exact ratio of integers, so that no float is ever involved."""
    whole, _, fraction = text.partition(".")
    if not fraction:
        return whole
    return f"({int((whole or '0') + fraction)}/{10 ** len(fraction)})"


def _tokens(expression: str) -> list[tuple[str, str]]:
    """`(kind, text)` tokens with implicit multiplication made explicit and functions applied to their argument.

    kinds: `number`, `symbol` (one letter), `constant`, `function`, `op`. A run of letters is read as known names
    and one-letter symbols (`2xy` -> `2*x*y`, `sinx` -> `sin(x)`); runs of more than three unknown letters, and
    expressions made of unknown letters only, are words rather than algebra and are rejected (`east` is not
    `e*a*s*t`, `no` is not `n*o`).
    """
    expression = expression.strip()
    letters_only = expression.replace(" ", "").isalpha() and len(expression.replace(" ", "")) > 1
    raw: list[tuple[str, str]] = []
    position = 0
    while position < len(expression):
        match = _TOKEN.match(expression, position)
        if match is None:
            raise _Unparseable(f"unexpected {expression[position : position + 8]!r}")
        position = match.end()
        if match.group("number"):
            raw.append(("number", _number(match.group("number"))))
        elif match.group("op"):
            raw.append(("op", match.group("op")))
        else:
            name, unknown = match.group("name"), 0
            while name:
                known = next((word for word in _NAMES if name.startswith(word)), None)
                if known is not None:
                    raw.append(("function" if known in _FUNCTIONS else "constant", known))
                    name = name[len(known) :]
                else:
                    unknown += 1
                    if unknown > _MAX_SYMBOL_RUN:
                        raise _Unparseable("a word, not an expression")
                    raw.append(("symbol", name[0]))
                    name = name[1:]
    if letters_only and all(kind == "symbol" for kind, _ in raw):
        raise _Unparseable("a word, not an expression")  # `no` is not n*o
    out: list[tuple[str, str]] = []
    index = 0

    def ends_value(token: tuple[str, str]) -> bool:
        return token[0] in ("number", "symbol", "constant") or token == ("op", ")")

    def starts_value(token: tuple[str, str]) -> bool:
        return token[0] in ("number", "symbol", "constant", "function") or token == ("op", "(")

    while index < len(raw):
        token = raw[index]
        if out and ends_value(out[-1]) and starts_value(token):
            out.append(("op", "*"))
        out.append(token)
        index += 1
        if token[0] == "function" and (index >= len(raw) or raw[index] != ("op", "(")):
            # `sin x`, `sin 2x`, `ln 2`: the argument is an optional number followed by an optional symbol / constant
            argument: list[tuple[str, str]] = []
            if index < len(raw) and raw[index][0] == "number":
                argument.append(raw[index])
                index += 1
            if index < len(raw) and raw[index][0] in ("symbol", "constant"):
                if argument:
                    argument.append(("op", "*"))
                argument.append(raw[index])
                index += 1
            if not argument:
                raise _Unparseable("function without an argument")
            out += [("op", "("), *argument, ("op", ")")]
    return out


def _parse(expression: str) -> ast.AST:
    if len(expression) > _MAX_EXPRESSION:
        raise _Unparseable("expression too long")
    source = " ".join(text for _, text in _tokens(expression))
    try:
        return ast.parse(source, mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError) as error:
        raise _Unparseable(str(error)) from error


def _evaluate(node: ast.AST, backend: Any) -> Any:
    """Evaluate a parsed expression with `backend` (`None`: exact rationals only; else the sympy module)."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int):
            raise _Unparseable("unexpected constant")
        return Fraction(node.value) if backend is None else backend.Integer(node.value)
    if isinstance(node, ast.Name):
        if backend is None:
            raise _Unparseable("symbols need sympy")
        if node.id == "pi":
            return backend.pi
        if node.id == "oo":
            return backend.oo
        if node.id == "i":
            return backend.I
        if node.id == "e":
            return backend.E
        if len(node.id) == 1:
            return backend.Symbol(node.id)
        raise _Unparseable(f"unknown name {node.id}")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate(node.operand, backend)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp):
        left, right = _evaluate(node.left, backend), _evaluate(node.right, backend)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise _Unparseable("division by zero")
            return left / right
        if isinstance(node.op, ast.Pow):
            return _power(left, right, backend)
        raise _Unparseable("unsupported operator")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords and len(node.args) == 1:
        argument = _evaluate(node.args[0], backend)
        name = node.func.id
        if name == "sqrt":
            return _power(argument, Fraction(1, 2) if backend is None else backend.Rational(1, 2), backend)
        if backend is None:
            raise _Unparseable("functions need sympy")
        functions = {"ln": backend.log, "arcsin": backend.asin, "arccos": backend.acos, "arctan": backend.atan}
        function = functions.get(name) or getattr(backend, name, None)
        if name not in _FUNCTIONS or function is None:
            raise _Unparseable(f"unknown function {name}")
        return function(argument)
    raise _Unparseable("unsupported syntax")


def _root(value: int, degree: int) -> int | None:
    """Exact integer `degree`-th root of a positive integer, or `None`."""
    low, high = 1, 1 << (value.bit_length() // degree + 1)
    while low <= high:
        middle = (low + high) // 2
        power = middle**degree
        if power == value:
            return middle
        if power < value:
            low = middle + 1
        else:
            high = middle - 1
    return None


def _power(base: Any, exponent: Any, backend: Any) -> Any:
    """`base ** exponent` with a bound on the size of numeric powers (no `9^{9^9}` blow-ups)."""
    if backend is None:
        if not isinstance(exponent, Fraction):
            raise _Unparseable("non-rational exponent")
        if exponent.denominator == 1:
            if abs(exponent.numerator) > _MAX_EXPONENT or (base == 0 and exponent < 0):
                raise _Unparseable("exponent out of range")
            return Fraction(base) ** exponent.numerator
        if exponent.denominator <= 8 and abs(exponent.numerator) <= _MAX_EXPONENT and base > 0:  # exact roots only
            numerator, denominator = (
                _root(base.numerator, exponent.denominator),
                _root(base.denominator, exponent.denominator),
            )
            if numerator is not None and denominator is not None:
                return Fraction(numerator, denominator) ** exponent.numerator
        raise _Unparseable("irrational power needs sympy")
    if getattr(exponent, "is_number", False):
        bound = _MAX_EXPONENT if getattr(base, "is_number", False) else _MAX_SYMBOLIC_EXPONENT
        if not exponent.is_real or abs(exponent) > bound:
            raise _Unparseable("exponent out of range")
    if base == 0 and getattr(exponent, "is_negative", False):
        raise _Unparseable("division by zero")
    return backend.Pow(base, exponent)


_MIXED = re.compile(r"^(?P<sign>[-+]?)(?P<whole>\d+)\\frac\{(?P<num>\d+)\}\{(?P<den>\d+)\}$")


def _rational(string: str) -> Fraction | None:
    r"""Exact value of a plain number: integer, decimal, `a/b`, `\frac{a}{b}`, mixed number, or arithmetic on them."""
    mixed = _MIXED.match(string)
    if mixed:
        if int(mixed.group("den")) == 0:
            return None
        value = int(mixed.group("whole")) + Fraction(int(mixed.group("num")), int(mixed.group("den")))
        return -value if mixed.group("sign") == "-" else value
    try:
        value = _evaluate(_parse(_to_expression(string)), None)
    except (_Unparseable, ZeroDivisionError, OverflowError, RecursionError):
        return None
    return value if isinstance(value, Fraction) else None


def _sympy() -> Any:
    try:
        import sympy
    except Exception:  # noqa: BLE001 - optional dependency, any import failure means "not available"
        return None
    return sympy


@contextmanager
def _time_limit(seconds: float):
    """Interrupt the block after `seconds` (main thread on POSIX only; elsewhere the block runs unbounded)."""
    usable = (
        hasattr(signal, "setitimer")
        and threading.current_thread() is threading.main_thread()
        and signal.getsignal(signal.SIGALRM) in (signal.SIG_DFL, signal.SIG_IGN, None)
    )
    if not usable:
        yield
        return

    def expired(signum, frame):
        raise TimeoutError("symbolic comparison took too long")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _symbolic_equiv(a: str, b: str, sympy: Any) -> bool | None:
    """Whether two expressions are equal as sympy expressions; `None` if either cannot be read as one."""
    try:
        with _time_limit(3.0):
            left = _evaluate(_parse(_to_expression(a)), sympy)
            right = _evaluate(_parse(_to_expression(b)), sympy)
            difference = left - right
            if difference == 0:
                return True
            if not difference.free_symbols:
                if difference.has(sympy.oo, sympy.zoo, sympy.nan):
                    return bool(left == right)
                if sympy.simplify(difference) == 0:
                    return True
                # exact arithmetic: a decimal never equals an irrational, nested radicals that simplify do
                scale = max(abs(sympy.N(left, 60)), abs(sympy.N(right, 60)), 1)
                return bool(abs(sympy.N(difference, 60)) < scale * sympy.Float("1e-45"))
            return bool(sympy.simplify(difference) == 0 or sympy.expand(difference) == 0)
    except _Unparseable:
        return None
    except Exception:  # noqa: BLE001 - sympy can fail in many ways on odd input; that is "cannot tell"
        return None


def _element_equiv(a: str, b: str, use_sympy: bool) -> bool:
    if a == b:
        return True
    left, right = _rational(a), _rational(b)
    if left is not None and right is not None:
        return left == right
    sympy = _sympy() if use_sympy else None
    if sympy is not None:
        return bool(_symbolic_equiv(a, b, sympy))
    return False


# ============================================================================================ structures
def _split_top(string: str, separator: str) -> list[str]:
    """Split at `separator` outside of any bracket or brace."""
    parts, depth, start, index = [], 0, 0, 0
    while index < len(string):
        char = string[index]
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth = max(0, depth - 1)
        elif depth == 0 and string.startswith(separator, index):
            parts.append(string[start:index])
            index += len(separator)
            start = index
            continue
        index += 1
    parts.append(string[start:])
    return parts


def _bracketed(string: str) -> tuple[str, list[str], str] | None:
    """`(open, elements, close)` if the whole string is one `(...)` / `[...]` group with top-level commas."""
    if len(string) < 2 or string[0] not in "([" or string[-1] not in ")]":
        return None
    depth = 0
    for index, char in enumerate(string):
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
            if depth == 0 and index != len(string) - 1:
                return None  # the first bracket closes early: `(a)(b)` is a product, not a tuple
    elements = _split_top(string[1:-1], ",")
    return (string[0], elements, string[-1]) if len(elements) > 1 else None


_SET = re.compile(r"^\\\{(.*)\\\}$", re.DOTALL)
_MATRIX = re.compile(r"^\\begin\{([pbvV]?matrix|array)\}(?:\{[^}]*\})?(.*)\\end\{\1\}$", re.DOTALL)


def _matrix(string: str) -> list[list[str]] | None:
    r"""Rows of a `pmatrix` / `bmatrix` / ... answer. `strip_string` has already turned `\\` into `\`."""
    match = _MATRIX.match(string)
    if match is None:
        return None
    body = match.group(2)
    rows = [row for row in re.split(r"\\(?![A-Za-z])", body) if row.strip()]
    return [[cell.strip() for cell in row.split("&")] for row in rows]


def _unordered_equiv(left: list[str], right: list[str], use_sympy: bool) -> bool:
    if len(left) != len(right):
        return False
    remaining = list(right)
    for item in left:
        match = next(
            (index for index, other in enumerate(remaining) if _structured_equiv(item, other, use_sympy)), None
        )
        if match is None:
            return False
        remaining.pop(match)
    return True


def _structured_equiv(a: str, b: str, use_sympy: bool) -> bool:
    if a == b:
        return True
    if not a or not b:
        return False
    left_matrix, right_matrix = _matrix(a), _matrix(b)
    if left_matrix is not None or right_matrix is not None:
        if left_matrix is None or right_matrix is None or len(left_matrix) != len(right_matrix):
            return False
        return all(
            len(x) == len(y) and all(_element_equiv(p, q, use_sympy) for p, q in zip(x, y))
            for x, y in zip(left_matrix, right_matrix)
        )
    if "\\cup" in a or "\\cup" in b:
        return _unordered_equiv(_split_top(a, "\\cup"), _split_top(b, "\\cup"), use_sympy)
    left_set, right_set = _SET.match(a), _SET.match(b)
    if left_set or right_set:
        if not (left_set and right_set):
            return False
        return _unordered_equiv(_split_top(left_set.group(1), ","), _split_top(right_set.group(1), ","), use_sympy)
    left_tuple, right_tuple = _bracketed(a), _bracketed(b)
    if left_tuple is not None or right_tuple is not None:
        if left_tuple is None or right_tuple is None:
            return False
        if (left_tuple[0], left_tuple[2]) != (right_tuple[0], right_tuple[2]) or len(left_tuple[1]) != len(
            right_tuple[1]
        ):
            return False
        return all(_structured_equiv(x, y, use_sympy) for x, y in zip(left_tuple[1], right_tuple[1]))
    left_list, right_list = _split_top(a, ","), _split_top(b, ",")
    if len(left_list) > 1 or len(right_list) > 1:
        return _unordered_equiv(left_list, right_list, use_sympy)
    return _element_equiv(a, b, use_sympy)


_BASE = re.compile(r"^(\w+)_(\d+)$")
# What may stand left of "=" in `name = value`: a (LaTeX) name with an optional index and an optional argument list.
_NAME = re.compile(r"^\\?[A-Za-z]+(?:_\{?\w+\}?)?(?:\([^()=]{0,12}\))?$")


def is_equiv(prediction: str | None, reference: str | None, *, use_sympy: bool = True) -> bool:
    """Whether a predicted final answer equals the reference answer of a MATH-style problem.

    use_sympy: allow symbolic comparison when sympy is importable (off: string normal forms and exact rationals).
    """
    if prediction is None or reference is None:
        return False
    prediction, reference = str(prediction), str(reference)
    if not prediction.strip() or not reference.strip():
        return False
    left, right = canonical(prediction), canonical(reference)
    if not left:
        return False
    prediction, reference = _join_conjunctions(prediction), _join_conjunctions(reference)
    if left == right or hendrycks_equiv(prediction, reference):
        return True
    # Minerva keeps only what follows the last "=" (so `0` would equal any equation `... = 0`) and drops the commas
    # of digit strings ("3,5,7" -> "357"): trust it for answers that are not equations and list as many items.
    comparable = "=" not in left and "=" not in right and len(_split_top(left, ",")) == len(_split_top(right, ","))
    if comparable and normalize_final_answer(prediction) == normalize_final_answer(reference):
        return True
    based = _BASE.match(right)
    if based and left == based.group(1):  # the base is fixed by the question
        return True
    candidates = [left]
    name, _, value = left.rpartition("=")
    if value and "=" not in right and (_NAME.match(name) or _rational(value) != 0):
        candidates.append(value)  # `f(x) = 2x + 3`, `m + n = 5`; but `x^2 - 4 = 0` is an equation, not a value
    try:
        return any(_structured_equiv(candidate, right, use_sympy) for candidate in candidates)
    except (RecursionError, MemoryError, OverflowError, TimeoutError):  # pathological input is simply not equal
        return False
