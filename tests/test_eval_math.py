r"""MATH answer extraction and equivalence: the ported graders, the canonical form and the structured comparison."""

from __future__ import annotations

import subprocess
import sys
import time

import pytest

from scar_moe.eval import mathnorm
from scar_moe.eval.mathnorm import (
    canonical,
    extract_boxed,
    hendrycks_equiv,
    is_equiv,
    last_boxed_only_string,
    normalize_final_answer,
    remove_boxed,
    strip_string,
)

# Hand-written (prediction, reference) pairs that must be judged equal without sympy ...
EQUAL = [
    # fractions
    ("\\frac{1}{2}", "\\dfrac{1}{2}"),
    ("1/2", "\\frac{1}{2}"),
    ("0.5", "\\frac{1}{2}"),
    ("\\frac12", "\\frac{1}{2}"),
    ("$\\frac{7}{3}$", "\\frac73"),
    ("-\\frac{1}{2}", "\\frac{-1}{2}"),
    ("\\frac{6}{4}", "\\frac{3}{2}"),
    ("0.75", "\\tfrac{3}{4}"),
    ("2\\frac{1}{2}", "\\frac{5}{2}"),
    ("\\frac{2}{3} ", " \\frac{2}{3}"),
    # decimals and plain numbers
    ("1.250", "1.25"),
    ("3.0", "3"),
    (".15", "0.15"),
    ("5.", "5"),
    ("1,000", "1000"),
    ("12{,}345", "12345"),
    ("2^{10}", "1024"),
    ("2^10", "1024"),
    ("\\sqrt{16}", "4"),
    ("\\sqrt[3]{8}", "2"),
    # units, currency, percent
    ("5 \\text{ cm}", "5"),
    ("5\\text{cm}", "5"),
    ("10\\text{ inches}", "10"),
    ("12\\text{ square units}", "12"),
    ("5.4 \\text{ cents}", "5.4"),
    ("\\$18.90", "18.90"),
    ("18.9", "\\$18.90"),
    ("50\\%", "50"),
    ("10 \\%", "10"),
    # degrees
    ("90^\\circ", "90"),
    ("90^{\\circ}", "90^\\circ"),
    ("90 degrees", "90^\\circ"),
    ("\\frac{270}{7}", "\\frac{270}7\\text{ degrees}"),
    # \text{} and words
    ("\\text{Evelyn}", "Evelyn"),
    ("Evelyn", "\\text{Evelyn}"),
    ("\\text{east}", "East"),
    ("\\textbf{(B)}", "B"),
    ("\\text{(B)}", "\\text{B}"),
    ("\\mathrm{no\\ solution}", "\\text{no solution}"),
    # \dfrac, \left / \right, spacing
    ("\\dfrac{9}{2}", "\\frac{9}{2}"),
    ("\\left(3,\\dfrac{1}{2}\\right)", "(3, \\frac{1}{2})"),
    ("4\\pi", "4 \\pi"),
    ("11\\sqrt2", "11\\sqrt{2}"),
    ("p-q", "p - q"),
    ("3\\,\\sqrt{13}", "3\\sqrt{13}"),
    # intervals and tuples: brackets must agree, entries are compared by value
    ("(3, 4]", "(3,4]"),
    ("[2,5)", "\\left[2, 5\\right)"),
    ("(0.5, 2)", "\\left(\\frac{1}{2}, 2\\right)"),
    ("(6,31,-1)", "(6, 31, -1)"),
    ("(-\\infty, 2) \\cup (3, \\infty)", "(3,\\infty)\\cup(-\\infty,2)"),
    ("[1, 2] \\cup [3, 4.0]", "[1,2]\\cup[3,4]"),
    # lists without brackets are unordered
    ("1, -2", "-2,1"),
    ("3, 5, 7", "3,5,7"),
    ("7,5,3", "3, 5, 7"),
    ("1 \\text{ and } 2", "1,2"),
    ("\\frac{1}{2}, 3", "3, 0.5"),
    ("\\{1,2\\}", "\\{2, 1\\}"),
    # equations, boxes, bases, matrices
    ("x=5", "5"),
    ("5", "x = 5"),
    ("\\boxed{12}", "12"),
    ("52_{8}", "52_8"),
    (
        "\\begin{pmatrix} -1/3 \\\\ 2/3 \\\\ 5/3 \\end{pmatrix}",
        "\\begin{pmatrix} -\\frac{1}{3} \\\\ \\frac{2}{3} \\\\ \\frac{5}{3} \\end{pmatrix}",
    ),
    ("\\begin{pmatrix} 1 & 2 \\\\ 3 & 4 \\end{pmatrix}", "\\begin{pmatrix}1&2\\\\3&4.0\\end{pmatrix}"),
    ("1 \\pm \\sqrt{19}", "1\\pm\\sqrt{19}"),
    ("\\cot x", "\\cot x"),
    ("5x-7y+11z+4=0", "5x - 7y + 11z + 4 = 0"),
]

# Leniencies that apply to the prediction only: a missing base subscript, an answer written as `name = value`.
EQUAL_ONE_WAY = [
    ("52", "52_8"),
    ("f(x)=2x+3", "2x+3"),
    ("f(x) = \\frac{1}{2}", "0.5"),
    ("a_n = 42", "42"),
    ("S_{10} = 55", "55"),
    ("f(2) = 7", "7"),
    ("\\theta = \\frac{\\pi}{6}", "\\frac{\\pi}{6}"),
    ("\\text{area} = 12", "12"),
    ("m + n = 5", "5"),
    ("a + b + c = \\frac{3}{2}", "1.5"),
    ("f(0) = 0", "0"),
]

# ... pairs that need symbolic comparison (sympy) ...
EQUAL_WITH_SYMPY = [
    ("\\frac{3\\sqrt{3}}{4}", "\\frac{3}{4}\\sqrt{3}"),
    ("\\frac{1}{\\sqrt{2}}", "\\frac{\\sqrt{2}}{2}"),
    ("\\sqrt{8}", "2\\sqrt{2}"),
    ("\\frac{\\pi}{6}", "\\pi/6"),
    ("\\dfrac{9}{2}\\pi", "\\frac{9\\pi}{2}"),
    ("\\left( 3, \\frac{\\pi}{2} \\right)", "(3,\\pi/2)"),
    ("6 - 5i", "-5i+6"),
    ("x^2+2x+1", "(x+1)^2"),
    ("x^5 - x^4 + x^3 - x^2 + x - 1", "-1+x-x^2+x^3-x^4+x^5"),
    ("(a+5)(b+2)", "(b+2)(a+5)"),
    ("y = 2x + 3", "y=3+2x"),
    ("2k+2", "2(k+1)"),
    ("\\sin 2x", "2\\sin x\\cos x"),
    ("\\tan\\frac{\\pi}{4}", "1"),
    ("3\\sqrt[3]{2}", "\\sqrt[3]{54}"),
    ("\\pi r^2", "r^2\\pi"),
]

# ... and pairs that must never be judged equal.
DIFFERENT = [
    ("\\frac{1}{3}", "0.33"),
    ("\\frac{1}{2}", "\\frac{1}{3}"),
    ("5", "6"),
    ("-5", "5"),
    ("2x", "2"),
    ("5m", "5"),
    ("x+1", "x-1"),
    ("x^2", "x^3"),
    ("\\sqrt{2}", "1.41421356"),
    ("3.14", "\\pi"),
    ("90", "60^\\circ"),
    ("\\text{east}", "\\text{west}"),
    ("\\text{east}", "\\text{seat}"),
    ("stop", "pots"),
    ("no", "on"),
    ("(3,4]", "[3,4]"),
    ("(1,2)", "(2,1)"),
    ("(1,2)", "1,2"),
    ("2", "2,3"),
    ("1,2", "12"),
    ("12", "1,2"),
    ("3,5,7", "35,7"),
    ("1 \\text{ and } 2", "1 \\text{ and } 3"),
    ("52_8", "52"),
    ("53", "52_8"),
    ("\\begin{pmatrix} 1 \\\\ 2 \\end{pmatrix}", "\\begin{pmatrix} 2 \\\\ 1 \\end{pmatrix}"),
    ("\\begin{pmatrix} 1 \\\\ 2 \\end{pmatrix}", "(1,2)"),
    ("9^{9^{9}}", "1"),
    ("0", "5x - 7y + 11z + 4 = 0"),  # the right-hand side of an equation is not the answer
    ("x + y = 0", "5x - 7y + 11z + 4 = 0"),
    ("x + y = 0", "0"),  # an equation is not a named value
    ("5x - 7y + 11z + 4 = 0", "0"),
    ("x^2 - 4 = 0", "0"),
    ("2x+3", "f(x)=2x+4"),
    ("f(x)=2x+4", "2x+3"),
    ("", "5"),
    ("   ", "5"),
    (None, "5"),
    ("5", None),
    ("\\text{}", "5"),
]


@pytest.fixture
def no_sympy(monkeypatch):
    monkeypatch.setattr(mathnorm, "_sympy", lambda: None)


# ---------------------------------------------------------------------------------------------- equivalence
@pytest.mark.parametrize("prediction, reference", EQUAL)
def test_equal_answers_without_sympy(no_sympy, prediction, reference):
    assert is_equiv(prediction, reference)
    assert is_equiv(prediction, reference, use_sympy=False)


@pytest.mark.parametrize("prediction, reference", EQUAL + EQUAL_WITH_SYMPY)
def test_equal_answers_with_sympy(prediction, reference):
    pytest.importorskip("sympy")
    assert is_equiv(prediction, reference)
    assert is_equiv(reference, prediction)


@pytest.mark.parametrize("prediction, reference", EQUAL_ONE_WAY)
def test_prediction_side_leniencies_are_one_way(no_sympy, prediction, reference):
    assert is_equiv(prediction, reference)
    assert not is_equiv(reference, prediction)


def test_a_named_value_is_compared_symbolically_too():
    pytest.importorskip("sympy")
    assert is_equiv("f(x) = 2x + 3", "3+2x") and not is_equiv("f(x) = 2x + 4", "3+2x")


@pytest.mark.parametrize("prediction, reference", EQUAL_WITH_SYMPY)
def test_symbolic_pairs_are_not_equal_as_strings(no_sympy, prediction, reference):
    assert not is_equiv(prediction, reference)


@pytest.mark.parametrize("prediction, reference", DIFFERENT)
def test_different_answers(prediction, reference):
    assert not is_equiv(prediction, reference)
    assert not is_equiv(prediction, reference, use_sympy=False)


def test_the_hand_written_set_is_large_and_covers_the_required_categories():
    pairs = EQUAL + EQUAL_ONE_WAY + EQUAL_WITH_SYMPY + DIFFERENT
    assert len(EQUAL) >= 25 and len(pairs) >= 100 and len(set(pairs)) == len(pairs)
    text = " ".join(str(a) + " " + str(b) for a, b in pairs)
    for marker in (
        "\\frac",
        "\\dfrac",
        "\\text{",
        "^\\circ",
        "\\text{ cm}",
        "(3,4]",
        "3, 5, 7",
        "\\cup",
        "pmatrix",
        "\\%",
    ):
        assert marker in text


def test_is_equiv_accepts_non_strings_and_is_reflexive_on_awkward_input():
    assert is_equiv(5, "5") and is_equiv("0.50", 0.5)
    for answer in (
        "\\frac{1}{",
        "\\sqrt",
        "\\frac",
        "x\\in[1,2]",
        "10!",
        "\\binom{5}{2}",
        "\\log_2 8",
        "a\\text{ b }c\\text{ d }",
        "{",
        "}{",
        "\\\\",
    ):
        assert is_equiv(answer, answer), answer
        assert not is_equiv(answer, "7")


def test_model_text_is_never_evaluated_and_pathological_input_is_cheap(tmp_path):
    marker = tmp_path / "pwned"
    attacks = [
        f"__import__('os').system('touch {marker}')",
        f"open('{marker}','w')",
        "().__class__.__bases__[0].__subclasses__()",
        "lambda: 1",
        "exec('x=1')",
    ]
    started = time.perf_counter()
    for attack in attacks:
        assert not is_equiv(attack, "1") and not is_equiv("1", attack)
        assert is_equiv(attack, attack)
    for huge in (
        "9^{9^{9^{9}}}",
        "10^{1000000}",
        "2^{2^{2^{2^{2}}}}",
        "(x+1)^{5000}",
        "1" * 5000,
        "(" * 3000,
        "\\frac{1}{2}" * 400,
        "\\sqrt{" * 500,
    ):
        assert not is_equiv(huge, "1")
        assert not is_equiv("x+1", huge)
    assert time.perf_counter() - started < 5.0
    assert not marker.exists()


# ---------------------------------------------------------------------------------------------- boxed answers
def test_last_boxed_only_string_and_remove_boxed():
    solution = "First $\\boxed{1}$, then finally the answer is $\\boxed{\\frac{a}{b^{2}}}$."
    assert last_boxed_only_string(solution) == "\\boxed{\\frac{a}{b^{2}}}"
    assert remove_boxed(last_boxed_only_string(solution)) == "\\frac{a}{b^{2}}" == extract_boxed(solution)
    assert extract_boxed("so \\boxed{\\text{(B)}}") == "\\text{(B)}"
    assert extract_boxed("Thus \\fbox{42} is it") == "42"
    assert (
        extract_boxed("we get $\\boxed 5$ here") == "5"
        and last_boxed_only_string("we get $\\boxed 5$ here") == "\\boxed 5"
    )
    assert extract_boxed("we get \\boxed {7} here") == "7"
    assert extract_boxed("\\boxed{ 3 }") == "3"
    # nothing boxed, or an unfinished box
    assert last_boxed_only_string("no answer") is None and extract_boxed("no answer") is None
    assert last_boxed_only_string("\\boxed{12") is None and remove_boxed(None) is None and remove_boxed("12") is None
    # a stray "\boxed " in prose does not hide a later proper box (the original grader returns garbage here)
    assert extract_boxed("Put it in \\boxed and so $x=\\boxed{9}$") == "9"
    assert extract_boxed("nested \\boxed{\\boxed{2}}") == "2"


# ---------------------------------------------------------------------------------------------- ported graders
@pytest.mark.parametrize(
    "raw, stripped",
    [
        ("\\frac12", "\\frac{1}{2}"),
        ("\\frac1b", "\\frac{1}{b}"),
        ("\\frac1{72}", "\\frac{1}{72}"),
        ("1/2", "\\frac{1}{2}"),
        (" \\tfrac{1}{2} ", "\\frac{1}{2}"),
        ("\\dfrac{a}{b}", "\\frac{a}{b}"),
        ("0.5", "\\frac{1}{2}"),
        (".5", "\\frac{1}{2}"),
        ("x = 5", "5"),
        ("xyz = 5", "xyz=5"),
        ("10\\%", "10"),
        ("\\$10", "10"),
        ("5 \\text{ units}", "5"),
        ("\\sqrt3", "\\sqrt{3}"),
        ("\\left(1, 2\\right)", "(1,2)"),
        ("90^\\circ", "90"),
        ("90^{\\circ}", "90"),
        ("a\\!b", "ab"),
        ("a\\\\b", "a\\b"),
        ("1\n2", "12"),
        ("{.5}", "{0.5}"),
        ("", ""),
    ],
)
def test_strip_string_reproduces_the_math_grader(raw, stripped):
    assert strip_string(raw) == stripped


def test_hendrycks_equiv_and_its_fallback_on_malformed_input():
    assert hendrycks_equiv("\\frac12", "1/2") and hendrycks_equiv("0.5", "\\dfrac{1}{2}")
    assert not hendrycks_equiv("0.75", "\\frac{3}{4}")  # the original grader compares strings, not values
    assert not hendrycks_equiv(None, "1") and not hendrycks_equiv("1", None)
    with pytest.raises(IndexError):
        strip_string("3\\sqrt")
    with pytest.raises(AssertionError):
        strip_string("1\\text{ a}\\text{ b}")
    assert hendrycks_equiv("3\\sqrt", "3\\sqrt") and not hendrycks_equiv("3\\sqrt", "3")


@pytest.mark.parametrize(
    "raw, normalized",
    [
        ("100,000", "100000"),
        ("x = \\frac12", "\\frac{1}{2}"),
        ("\\sqrt3", "\\sqrt{3}"),
        ("5 \\text{ feet}", "5"),
        ("\\boxed{7}", "7"),
        ("10^\\circ", "10"),
        ("\\textbf{(A)}", "(A)"),
        ("\\text{Evelyn}", "Evelyn"),
        ("3\\text{ and }4", "34"),  # the published normaliser drops the commas of digit lists
        ("12 inches", "12"),
        ("the answer is $x^2$ ok", "x^2"),
        ("\\overline{AB}", "AB"),
    ],
)
def test_normalize_final_answer_reproduces_minerva(raw, normalized):
    assert normalize_final_answer(raw) == normalized


@pytest.mark.parametrize(
    "raw, form",
    [
        ("$\\dfrac{3}{4}$.", "\\frac{3}{4}"),
        ("\\(5\\text{ cm}\\)", "5"),
        ("5\\text{cm}^2", "5"),
        ("\\text{Evelyn}", "evelyn"),
        ("\\textbf{(C)}", "c"),
        ("1,234,567", "1234567"),
        ("1,23", "1,23"),
        ("17_{8}", "17_8"),
        ("3 \\text{ and } 4", "3,4"),
        ("x \\in \\left[1,\\ 2\\right]", "x\\in[1,2]"),
        ("45^\\circ", "45"),
        ("\\sqrt[3]{2}", "\\sqrt[3]{2}"),
        ("5m", "5m"),
        ("\\mathbf{v}", "v"),
    ],
)
def test_canonical_form(raw, form):
    assert canonical(raw) == form


# ---------------------------------------------------------------------------------------------- import hygiene
def test_math_module_needs_neither_torch_nor_sympy_at_import():
    code = (
        "import sys; import scar_moe.eval.mathnorm as m; assert m.is_equiv('1/2', '0.5', use_sympy=False); "
        "print(sorted(k for k in ('torch', 'sympy', 'numpy') if k in sys.modules))"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"
