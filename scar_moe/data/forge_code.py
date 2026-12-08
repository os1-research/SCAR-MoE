"""Code family: small Python functions whose negative carries one injected boundary bug.

Both variants are rendered from the task table below and executed on generated inputs. The correct
version must agree with an independent oracle on every input; the buggy one must disagree (or
crash) on at least one and must still terminate. Only source rendered here is ever executed.
"""

from __future__ import annotations

import copy
import random
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import groupby
from string import Template as Placeholders
from typing import Any

from . import _sandbox as sandbox
from ._common import Candidate, Spec, Template, require

FLAW_TYPES = (
    "off_by_one",
    "wrong_comparison",
    "wrong_boundary",
    "wrong_initial_value",
    "swapped_arguments",
)

_LEADS = (
    "Write a Python function",
    "Implement a Python function",
    "Complete the Python function",
)
_ARGUMENT_NAMES = {
    "xs": ("xs", "nums", "values", "items", "data"),
    "s": ("text", "s", "word", "line"),
}
_RANDOM_CASES = 6
_SIGNATURE = re.compile(r"def (\w+\(.*?\)):")
CALL_QUESTION = "```python\n{source}\n```\nWhat does `{call}` return?"


@dataclass(frozen=True)
class Bug:
    """One localised edit: `old` occurs exactly once in the task source and is replaced by `new`."""

    kind: str
    old: str
    new: str


@dataclass(frozen=True)
class Task:
    name: str
    fn_names: tuple[str, ...]
    task: str
    source: str
    bugs: tuple[Bug, ...]
    oracle: Callable[..., Any]
    edge_cases: tuple[tuple[Any, ...], ...]
    random_case: Callable[[random.Random], Sequence[Any]]


# --------------------------------------------------------------------------- input generators


def _ints(rng: random.Random, min_len: int = 0, max_len: int = 7, low: int = -9, high: int = 20) -> list[int]:
    return [rng.randint(low, high) for _ in range(rng.randint(min_len, max_len))]


def _ascending(rng: random.Random, min_len: int = 0, max_len: int = 7, distinct: bool = False) -> list[int]:
    size = rng.randint(min_len, max_len)
    pool = range(-9, 31)
    return sorted(rng.sample(pool, size) if distinct else rng.choices(pool, k=size))


def _word(rng: random.Random, min_len: int = 0, max_len: int = 9, alphabet: str = "abc") -> str:
    return "".join(rng.choice(alphabet) for _ in range(rng.randint(min_len, max_len)))


def _member_or_not(rng: random.Random, xs: list[int]) -> int:
    return rng.choice(xs) if xs and rng.random() < 0.7 else rng.randint(-10, 32)


def _search_case(rng: random.Random) -> list[Any]:
    xs = _ascending(rng, 1, 8, distinct=True)
    return [xs, _member_or_not(rng, xs)]


def _bound_case(rng: random.Random) -> list[Any]:
    xs = _ascending(rng)
    return [xs, _member_or_not(rng, xs)]


def _window_case(rng: random.Random) -> list[Any]:
    xs = _ints(rng, 1, 8)
    return [xs, rng.randint(1, len(xs))]


def _slice_case(rng: random.Random) -> list[Any]:
    xs = _ints(rng, 1, 8)
    i = rng.randrange(len(xs))
    return [xs, i, rng.randrange(i, len(xs))]


def _limits_case(rng: random.Random) -> list[Any]:
    low = rng.randint(-5, 8)
    return [_ints(rng), low, low + rng.randint(0, 9)]


def _palindrome_case(rng: random.Random) -> list[Any]:
    half = _word(rng, 0, 4)
    middle = _word(rng, 0, 1)
    return [half + middle + half[::-1] if rng.random() < 0.6 else _word(rng, 1, 8)]


def _truncate_case(rng: random.Random) -> list[Any]:
    text = _word(rng, 0, 14, "abcdefgh ")
    return [text, rng.randint(3, 12)]


def _substring_case(rng: random.Random) -> list[Any]:
    text = _word(rng, 1, 10)
    start = rng.randrange(len(text))
    inside = text[start : start + rng.randint(1, 3)]
    return [text, inside if rng.random() < 0.7 else _word(rng, 1, 3)]


def _last_n_case(rng: random.Random) -> list[Any]:
    xs = _ints(rng)
    return [xs, rng.randint(0, len(xs))]


def _span_case(rng: random.Random) -> list[Any]:
    low = rng.randint(-10, 20)
    return [low, low + rng.randint(1, 12)]


def _last_index_case(rng: random.Random) -> list[Any]:
    xs = _ints(rng, 0, 7, 0, 5)
    return [xs, _member_or_not(rng, xs)]


def _order_case(rng: random.Random) -> list[Any]:
    xs = _ints(rng, 0, 6, 0, 9)
    return [sorted(xs) if rng.random() < 0.5 else xs]


def _fibonacci(n: int) -> int:
    series = [0, 1]
    while len(series) <= n:
        series.append(series[-1] + series[-2])
    return series[n]


# --------------------------------------------------------------------------- task table


def _count_task(suffix: str, symbol: str, relaxed: str, wording: str) -> Task:
    compare = {
        ">=": lambda v, limit: not v < limit,
        ">": lambda v, limit: limit < v,
        "<=": lambda v, limit: not limit < v,
        "<": lambda v, limit: v < limit,
    }[symbol]
    return Task(
        name=f"count_{suffix}",
        fn_names=(f"count_{suffix}", f"how_many_{suffix}", f"tally_{suffix}"),
        task=f"returns how many elements of the list `$xs` are {wording} `limit`",
        source=f"""
def $fn($xs, limit):
    count = 0
    for value in $xs:
        if value {symbol} limit:
            count += 1
    return count
""",
        bugs=(
            Bug("wrong_comparison", f"value {symbol} limit", f"value {relaxed} limit"),
            Bug("wrong_initial_value", "count = 0", "count = 1"),
        ),
        oracle=lambda xs, limit: len([v for v in xs if compare(v, limit)]),
        edge_cases=(([], 3), ([3], 3), ([1, 3, 3, 8], 3)),
        random_case=lambda rng: [_ints(rng), rng.randint(-5, 15)],
    )


def _window_task(kind: str, wording: str, extreme: Callable[..., int]) -> Task:
    return Task(
        name=f"{kind}_window_sum",
        fn_names=(f"{kind}_window_sum", f"{kind}_run_total", f"{kind}_block_sum"),
        task=(
            f"returns the {wording} sum of `k` consecutive elements of the list `$xs` "
            "(assume `1 <= k <= len($xs)`)"
        ),
        source=f"""
def $fn($xs, k):
    window = sum($xs[:k])
    best = window
    for i in range(k, len($xs)):
        window += $xs[i] - $xs[i - k]
        best = {kind}(best, window)
    return best
""",
        bugs=(
            Bug("wrong_initial_value", "best = window", "best = 0"),
            Bug("off_by_one", "range(k, len($xs))", "range(k, len($xs) - 1)"),
            Bug("off_by_one", "$xs[i - k]", "$xs[i - k + 1]"),
        ),
        oracle=lambda xs, k: extreme(sum(xs[i : i + k]) for i in range(len(xs) - k + 1)),
        edge_cases=(([-5, -2, -7], 2), ([4, 2, 6], 2), ([1, 2, 9], 2), ([9, 8, 1], 2), ([3], 1)),
        random_case=_window_case,
    )


def _extreme_index_task(kind: str, wording: str, symbol: str, extreme: Callable[..., int]) -> Task:
    return Task(
        name=f"index_of_{kind}",
        fn_names=(f"index_of_{kind}", f"arg{kind}", f"position_of_{kind}"),
        task=(
            f"returns the index of the {wording} element of the non-empty list `$xs`; "
            "if that value occurs more than once, the first occurrence wins"
        ),
        source=f"""
def $fn($xs):
    best = 0
    for i in range(1, len($xs)):
        if $xs[i] {symbol} $xs[best]:
            best = i
    return best
""",
        bugs=(
            Bug("wrong_comparison", f"$xs[i] {symbol} $xs[best]", f"$xs[i] {symbol}= $xs[best]"),
            Bug("off_by_one", "range(1, len($xs))", "range(1, len($xs) - 1)"),
        ),
        oracle=lambda xs: xs.index(extreme(xs)),
        edge_cases=(([4],), ([4, 9, 9],), ([4, 1, 1],), ([1, 2, 9],), ([9, 2, 1],)),
        random_case=lambda rng: [_ints(rng, 1, 7, 0, 6)],
    )


TASKS: tuple[Task, ...] = (
    Task(
        name="sum_between",
        fn_names=("sum_between", "range_total", "sum_range", "add_up"),
        task="returns the sum of all integers from `a` to `b`, both ends included (0 when `a > b`)",
        source="""
def $fn(a, b):
    total = 0
    for value in range(a, b + 1):
        total += value
    return total
""",
        bugs=(
            Bug("off_by_one", "range(a, b + 1)", "range(a, b)"),
            Bug("off_by_one", "range(a, b + 1)", "range(a + 1, b + 1)"),
            Bug("wrong_initial_value", "total = 0", "total = 1"),
        ),
        oracle=lambda a, b: (a + b) * (b - a + 1) // 2 if a <= b else 0,
        edge_cases=((1, 1), (5, 4), (-3, 3)),
        random_case=_span_case,
    ),
    _count_task("at_least", ">=", ">", "greater than or equal to"),
    _count_task("above", ">", ">=", "strictly greater than"),
    _count_task("at_most", "<=", "<", "less than or equal to"),
    _count_task("below", "<", "<=", "strictly less than"),
    Task(
        name="binary_search",
        fn_names=("binary_search", "find_sorted", "locate", "index_in_sorted"),
        task=(
            "returns the index of `target` in the list `$xs`, which is sorted in increasing order "
            "without duplicates, or -1 if `target` is absent"
        ),
        source="""
def $fn($xs, target):
    lo, hi = 0, len($xs) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if $xs[mid] == target:
            return mid
        if $xs[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1
""",
        bugs=(
            Bug("off_by_one", "len($xs) - 1", "len($xs)"),
            Bug("wrong_comparison", "while lo <= hi", "while lo < hi"),
            Bug("wrong_comparison", "$xs[mid] < target", "$xs[mid] > target"),
        ),
        oracle=lambda xs, target: xs.index(target) if target in xs else -1,
        edge_cases=(([], 4), ([5], 5), ([1, 3, 5], 5), ([1, 3, 5], 9), ([1, 3, 5], 0)),
        random_case=_search_case,
    ),
    Task(
        name="insertion_point",
        fn_names=("insertion_point", "lower_bound", "first_not_below", "rank_of"),
        task=(
            "returns the smallest index `i` such that `$xs[i] >= target` in the sorted list `$xs`, "
            "or `len($xs)` if every element is smaller than `target`"
        ),
        source="""
def $fn($xs, target):
    lo, hi = 0, len($xs)
    while lo < hi:
        mid = (lo + hi) // 2
        if $xs[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo
""",
        bugs=(
            Bug("wrong_comparison", "$xs[mid] < target", "$xs[mid] <= target"),
            Bug("wrong_boundary", "lo, hi = 0, len($xs)", "lo, hi = 0, len($xs) - 1"),
        ),
        oracle=lambda xs, target: sum(1 for value in xs if value < target),
        edge_cases=(([], 2), ([1, 3, 5], 3), ([1, 3, 5], 9), ([2, 2, 2], 2)),
        random_case=_bound_case,
    ),
    _window_task("max", "largest", max),
    _window_task("min", "smallest", min),
    Task(
        name="slice_sum",
        fn_names=("slice_sum", "sum_span", "partial_sum", "segment_total"),
        task=(
            "returns the sum of the elements of the list `$xs` from index `i` to index `j`, "
            "both included (assume `0 <= i <= j < len($xs)`)"
        ),
        source="""
def $fn($xs, i, j):
    prefix = [0]
    for value in $xs:
        prefix.append(prefix[-1] + value)
    return prefix[j + 1] - prefix[i]
""",
        bugs=(
            Bug("off_by_one", "prefix[j + 1] - prefix[i]", "prefix[j] - prefix[i]"),
            Bug("off_by_one", "prefix[j + 1] - prefix[i]", "prefix[j + 1] - prefix[i + 1]"),
        ),
        oracle=lambda xs, i, j: sum(xs[i : j + 1]),
        edge_cases=(([7], 0, 0), ([3, 4, 5], 0, 2), ([3, 4, 5], 1, 1)),
        random_case=_slice_case,
    ),
    Task(
        name="is_palindrome",
        fn_names=("is_palindrome", "reads_same_backwards", "is_mirrored", "is_symmetric"),
        task="returns True if the string `$s` reads the same forwards and backwards, and False otherwise",
        source="""
def $fn($s):
    i, j = 0, len($s) - 1
    while i < j:
        if $s[i] != $s[j]:
            return False
        i += 1
        j -= 1
    return True
""",
        bugs=(
            Bug("off_by_one", "len($s) - 1", "len($s)"),
            Bug("wrong_boundary", "i, j = 0,", "i, j = 1,"),
            Bug("wrong_comparison", "$s[i] != $s[j]", "$s[i] == $s[j]"),
        ),
        oracle=lambda s: s == s[::-1],
        edge_cases=(("",), ("a",), ("aba",), ("abba",), ("abca",)),
        random_case=_palindrome_case,
    ),
    Task(
        name="last_index_of",
        fn_names=("last_index_of", "find_last", "rightmost_index", "last_position"),
        task="returns the index of the last occurrence of `target` in the list `$xs`, or -1 if it is absent",
        source="""
def $fn($xs, target):
    for i in range(len($xs) - 1, -1, -1):
        if $xs[i] == target:
            return i
    return -1
""",
        bugs=(
            Bug("off_by_one", "range(len($xs) - 1, -1, -1)", "range(len($xs) - 1, 0, -1)"),
            Bug("off_by_one", "range(len($xs) - 1, -1, -1)", "range(len($xs), -1, -1)"),
        ),
        oracle=lambda xs, target: max((i for i, value in enumerate(xs) if value == target), default=-1),
        edge_cases=(([], 1), ([7], 7), ([7, 2], 7), ([2, 7, 2], 2)),
        random_case=_last_index_case,
    ),
    Task(
        name="clamp_all",
        fn_names=("clamp_all", "clip_values", "bound_all", "limit_range"),
        task=(
            "returns a new list in which every element of `$xs` below `low` is replaced by `low` and "
            "every element above `high` is replaced by `high` (assume `low <= high`)"
        ),
        source="""
def $fn($xs, low, high):
    result = []
    for value in $xs:
        result.append(max(low, min(value, high)))
    return result
""",
        bugs=(
            Bug("swapped_arguments", "max(low, min(value, high))", "max(high, min(value, low))"),
            Bug("off_by_one", "min(value, high)", "min(value, high - 1)"),
        ),
        oracle=lambda xs, low, high: [low if v < low else high if v > high else v for v in xs],
        edge_cases=(([], 0, 5), ([-4, 2, 9], 0, 5), ([5, 6], 0, 5)),
        random_case=_limits_case,
    ),
    Task(
        name="chunk",
        fn_names=("chunk", "split_into_groups", "batches", "paginate"),
        task=(
            "splits the list `$xs` into consecutive sublists of length `size` and returns them as a "
            "list; the last sublist may be shorter (assume `size >= 1`)"
        ),
        source="""
def $fn($xs, size):
    chunks = []
    for start in range(0, len($xs), size):
        chunks.append($xs[start:start + size])
    return chunks
""",
        bugs=(
            Bug("off_by_one", "$xs[start:start + size]", "$xs[start:start + size - 1]"),
            Bug("wrong_boundary", "range(0, len($xs), size)", "range(0, len($xs) - size + 1, size)"),
            Bug("swapped_arguments", "range(0, len($xs), size)", "range(0, size, len($xs))"),
        ),
        oracle=lambda xs, size: [xs[i * size : (i + 1) * size] for i in range((len(xs) + size - 1) // size)],
        edge_cases=(([], 2), ([1, 2, 3], 2), ([1, 2, 3, 4], 2), ([1, 2, 3], 1)),
        random_case=lambda rng: [_ints(rng, 0, 9), rng.randint(1, 4)],
    ),
    _extreme_index_task("max", "largest", ">", max),
    _extreme_index_task("min", "smallest", "<", min),
    Task(
        name="has_pair_sum",
        fn_names=("has_pair_sum", "two_sum_exists", "pair_adds_to", "contains_pair"),
        task=(
            "returns True if two elements at different positions of the sorted list `$xs` add up "
            "to `target`, and False otherwise"
        ),
        source="""
def $fn($xs, target):
    lo, hi = 0, len($xs) - 1
    while lo < hi:
        total = $xs[lo] + $xs[hi]
        if total == target:
            return True
        if total < target:
            lo += 1
        else:
            hi -= 1
    return False
""",
        bugs=(
            Bug("wrong_comparison", "while lo < hi", "while lo <= hi"),
            Bug("off_by_one", "len($xs) - 1", "len($xs)"),
            Bug("wrong_comparison", "total < target", "total > target"),
        ),
        oracle=lambda xs, target: any(
            xs[i] + xs[j] == target for i in range(len(xs)) for j in range(i + 1, len(xs))
        ),
        edge_cases=(([], 3), ([1, 3], 6), ([1, 3], 4), ([1, 2, 4], 6)),
        random_case=lambda rng: [_ascending(rng), rng.randint(-6, 40)],
    ),
    Task(
        name="merge_sorted",
        fn_names=("merge_sorted", "merge_lists", "combine_sorted", "zip_sorted"),
        task="merges the two sorted lists `left` and `right` into one sorted list and returns it",
        source="""
def $fn(left, right):
    merged = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1
    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged
""",
        bugs=(
            Bug("off_by_one", "merged.extend(left[i:])", "merged.extend(left[i + 1:])"),
            Bug("wrong_boundary", "i < len(left) and", "i < len(left) - 1 and"),
            Bug("wrong_comparison", "left[i] <= right[j]", "left[i] >= right[j]"),
        ),
        oracle=lambda left, right: sorted(left + right),
        edge_cases=(([], []), ([1, 5], [2]), ([1, 5], [2, 3]), ([4], [])),
        random_case=lambda rng: [_ascending(rng, 0, 5), _ascending(rng, 0, 5)],
    ),
    Task(
        name="longest_run",
        fn_names=("longest_run", "longest_streak", "max_repeat", "longest_plateau"),
        task="returns the length of the longest run of equal neighbouring elements in the list `$xs` (0 if it is empty)",
        source="""
def $fn($xs):
    if not $xs:
        return 0
    best = current = 1
    for i in range(1, len($xs)):
        if $xs[i] == $xs[i - 1]:
            current += 1
        else:
            current = 1
        best = max(best, current)
    return best
""",
        bugs=(
            Bug("off_by_one", "range(1, len($xs))", "range(len($xs))"),
            Bug("wrong_initial_value", "else:\n            current = 1", "else:\n            current = 0"),
            Bug("wrong_initial_value", "best = current = 1", "best = current = 0"),
        ),
        oracle=lambda xs: max((len(list(group)) for _, group in groupby(xs)), default=0),
        edge_cases=(([],), ([5],), ([1, 2, 2],), ([3, 3, 1, 3],)),
        random_case=lambda rng: [_ints(rng, 0, 9, 0, 2)],
    ),
    Task(
        name="truncate",
        fn_names=("truncate", "shorten", "ellipsize", "fit_width"),
        task=(
            "returns `$s` unchanged when it has at most `limit` characters; otherwise returns its "
            "first `limit - 3` characters followed by `...`, so the result is exactly `limit` "
            "characters long (assume `limit >= 3`)"
        ),
        source="""
def $fn($s, limit):
    if len($s) <= limit:
        return $s
    return $s[:limit - 3] + "..."
""",
        bugs=(
            Bug("wrong_comparison", "len($s) <= limit", "len($s) < limit"),
            Bug("off_by_one", "$s[:limit - 3]", "$s[:limit - 2]"),
        ),
        oracle=lambda s, limit: s if not len(s) > limit else s[0 : limit - 3] + "." * 3,
        edge_cases=(("", 3), ("hello", 5), ("hello world", 8), ("abcd", 3)),
        random_case=_truncate_case,
    ),
    Task(
        name="insert_sorted",
        fn_names=("insert_sorted", "add_in_order", "sorted_insert", "place_in_order"),
        task=(
            "returns a new list containing the elements of the sorted list `$xs` together with "
            "`value`, still in sorted order"
        ),
        source="""
def $fn($xs, value):
    position = 0
    while position < len($xs) and $xs[position] < value:
        position += 1
    result = list($xs)
    result.insert(position, value)
    return result
""",
        bugs=(
            Bug("swapped_arguments", "result.insert(position, value)", "result.insert(value, position)"),
            Bug("wrong_comparison", "$xs[position] < value", "$xs[position] > value"),
            Bug("off_by_one", "position < len($xs) and", "position < len($xs) - 1 and"),
        ),
        oracle=lambda xs, value: sorted([*xs, value]),
        edge_cases=(([], 4), ([1, 5], 3), ([1, 5], 9), ([2, 4], 0)),
        random_case=lambda rng: [_ascending(rng, 0, 6), rng.randint(-10, 32)],
    ),
    Task(
        name="pages_needed",
        fn_names=("pages_needed", "page_count", "boxes_needed", "trips_required"),
        task=(
            "returns the number of pages needed to list `total_items` items when a page holds "
            "`per_page` items (assume `total_items >= 0` and `per_page >= 1`)"
        ),
        source="""
def $fn(total_items, per_page):
    pages, leftover = divmod(total_items, per_page)
    if leftover > 0:
        pages += 1
    return pages
""",
        bugs=(
            Bug("swapped_arguments", "divmod(total_items, per_page)", "divmod(per_page, total_items)"),
            Bug("wrong_comparison", "leftover > 0", "leftover >= 0"),
        ),
        oracle=lambda total_items, per_page: -(-total_items // per_page),
        edge_cases=((0, 5), (10, 5), (10, 3), (1, 1)),
        random_case=lambda rng: [rng.randint(0, 60), rng.randint(1, 12)],
    ),
    Task(
        name="count_in_range",
        fn_names=("count_in_range", "count_between", "how_many_within", "tally_inside"),
        task=(
            "returns how many elements `v` of the list `$xs` satisfy `low <= v <= high`, "
            "with both limits included"
        ),
        source="""
def $fn($xs, low, high):
    count = 0
    for value in $xs:
        if low <= value <= high:
            count += 1
    return count
""",
        bugs=(
            Bug("wrong_comparison", "low <= value <= high", "low < value <= high"),
            Bug("wrong_comparison", "low <= value <= high", "low <= value < high"),
        ),
        oracle=lambda xs, low, high: len([v for v in xs if not (v < low or high < v)]),
        edge_cases=(([], 0, 5), ([0, 3, 5, 8], 0, 5), ([4], 4, 4)),
        random_case=_limits_case,
    ),
    Task(
        name="dedupe_sorted",
        fn_names=("dedupe_sorted", "unique_sorted", "drop_repeats", "collapse_runs"),
        task="returns a new list with the repeated values of the sorted list `$xs` removed, keeping one copy of each",
        source="""
def $fn($xs):
    result = []
    for i in range(len($xs)):
        if i == 0 or $xs[i] != $xs[i - 1]:
            result.append($xs[i])
    return result
""",
        bugs=(
            Bug("wrong_boundary", "if i == 0 or $xs[i] != $xs[i - 1]:", "if $xs[i] != $xs[i - 1]:"),
            Bug("off_by_one", "range(len($xs))", "range(1, len($xs))"),
        ),
        oracle=lambda xs: sorted(set(xs)),
        edge_cases=(([],), ([4],), ([1, 2],), ([2, 2, 2],), ([1, 1, 3],)),
        random_case=lambda rng: [sorted(_ints(rng, 0, 8, 0, 5))],
    ),
    Task(
        name="fibonacci",
        fn_names=("fibonacci", "fib", "nth_fibonacci", "fib_number"),
        task="returns the `n`-th Fibonacci number, counting from `$fn(0) == 0` and `$fn(1) == 1` (assume `n >= 0`)",
        source="""
def $fn(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a
""",
        bugs=(
            Bug("wrong_initial_value", "a, b = 0, 1", "a, b = 1, 1"),
            Bug("off_by_one", "range(n)", "range(n - 1)"),
            Bug("off_by_one", "return a", "return b"),
        ),
        oracle=_fibonacci,
        edge_cases=((0,), (1,), (2,), (7,)),
        random_case=lambda rng: [rng.randint(3, 25)],
    ),
    Task(
        name="adjacent_differences",
        fn_names=("adjacent_differences", "deltas", "step_sizes", "successive_gaps"),
        task=(
            "returns the list of differences between neighbouring elements of `$xs`, each computed "
            "as the later element minus the earlier one (empty if `$xs` has fewer than two elements)"
        ),
        source="""
def $fn($xs):
    gaps = []
    for i in range(len($xs) - 1):
        gaps.append($xs[i + 1] - $xs[i])
    return gaps
""",
        bugs=(
            Bug("off_by_one", "range(len($xs) - 1)", "range(len($xs))"),
            Bug("off_by_one", "range(len($xs) - 1)", "range(1, len($xs) - 1)"),
        ),
        oracle=lambda xs: [later - earlier for earlier, later in zip(xs, xs[1:])],
        edge_cases=(([],), ([3],), ([1, 4],), ([1, 4, 9],)),
        random_case=lambda rng: [_ints(rng, 0, 7)],
    ),
    Task(
        name="find_substring",
        fn_names=("find_substring", "index_of_pattern", "locate_text", "first_match"),
        task=(
            "returns the index of the first occurrence of the non-empty string `pattern` in `$s`, "
            "or -1 if it does not occur"
        ),
        source="""
def $fn($s, pattern):
    for start in range(len($s) - len(pattern) + 1):
        if $s[start:start + len(pattern)] == pattern:
            return start
    return -1
""",
        bugs=(
            Bug("off_by_one", "range(len($s) - len(pattern) + 1)", "range(len($s) - len(pattern))"),
            Bug("off_by_one", "$s[start:start + len(pattern)]", "$s[start:start + len(pattern) - 1]"),
        ),
        oracle=lambda s, pattern: s.find(pattern),
        edge_cases=(("", "a"), ("abc", "bc"), ("abc", "abc"), ("abc", "d"), ("aab", "ab")),
        random_case=_substring_case,
    ),
    Task(
        name="last_n",
        fn_names=("last_n", "tail", "take_last", "final_items"),
        task="returns a list with the last `n` elements of the list `$xs` (assume `0 <= n <= len($xs)`)",
        source="""
def $fn($xs, n):
    return $xs[len($xs) - n:]
""",
        bugs=(
            Bug("wrong_boundary", "$xs[len($xs) - n:]", "$xs[-n:]"),
            Bug("off_by_one", "len($xs) - n:", "len($xs) - n - 1:"),
        ),
        oracle=lambda xs, n: [xs[i] for i in range(len(xs) - n, len(xs))],
        edge_cases=(([], 0), ([1, 2, 3], 0), ([1, 2, 3], 1), ([1, 2, 3], 3)),
        random_case=_last_n_case,
    ),
    Task(
        name="running_totals",
        fn_names=("running_totals", "cumulative_sums", "prefix_sums", "partial_totals"),
        task=(
            "returns a list of the same length as `$xs` whose element at index `i` is the sum of "
            "`$xs[0]` through `$xs[i]`"
        ),
        source="""
def $fn($xs):
    totals = []
    running = 0
    for value in $xs:
        running += value
        totals.append(running)
    return totals
""",
        bugs=(
            Bug(
                "off_by_one",
                "running += value\n        totals.append(running)",
                "totals.append(running)\n        running += value",
            ),
            Bug("wrong_initial_value", "running = 0", "running = 1"),
        ),
        oracle=lambda xs: [sum(xs[: i + 1]) for i in range(len(xs))],
        edge_cases=(([],), ([4],), ([1, 2, 3],)),
        random_case=lambda rng: [_ints(rng, 0, 7)],
    ),
    Task(
        name="is_sorted",
        fn_names=("is_sorted", "is_non_decreasing", "in_order", "never_drops"),
        task=(
            "returns True if the list `$xs` is in non-decreasing order (equal neighbours are "
            "allowed), and False otherwise"
        ),
        source="""
def $fn($xs):
    for i in range(len($xs) - 1):
        if $xs[i] > $xs[i + 1]:
            return False
    return True
""",
        bugs=(
            Bug("wrong_comparison", "$xs[i] > $xs[i + 1]", "$xs[i] >= $xs[i + 1]"),
            Bug("off_by_one", "range(len($xs) - 1)", "range(len($xs))"),
            Bug("off_by_one", "range(len($xs) - 1)", "range(len($xs) - 2)"),
        ),
        oracle=lambda xs: xs == sorted(xs),
        edge_cases=(([],), ([1],), ([2, 2],), ([1, 3, 2],), ([1, 2, 3],)),
        random_case=_order_case,
    ),
)


# --------------------------------------------------------------------------- rendering and checks


def render(task: Task, names: dict[str, str], bug: Bug | None = None) -> str:
    """Source of the task with identifiers filled in, optionally with one bug applied."""
    source = task.source if bug is None else task.source.replace(bug.old, bug.new)
    return Placeholders(source).substitute(names).strip()


def call_text(fn: str, args: Sequence[Any]) -> str:
    return f"{fn}({', '.join(repr(arg) for arg in args)})"


def _same(outcome: sandbox.Outcome, expected: Any) -> bool:
    return outcome.ok and type(outcome.value) is type(expected) and outcome.value == expected


def _fenced(source: str) -> str:
    return f"```python\n{source}\n```"


def _names(spec: Spec) -> dict[str, str]:
    return {"fn": spec["fn"], **spec["names"]}


def expected_outputs(task: Task, tests: Sequence[Sequence[Any]]) -> list[Any]:
    return [task.oracle(*copy.deepcopy(list(args))) for args in tests]


def _sample(task: Task, rng: random.Random) -> Spec:
    edge = [list(case) for case in task.edge_cases]
    cases = [list(task.random_case(rng)) for _ in range(_RANDOM_CASES)]
    # The prompt quotes the random case with the richest input rather than a trivial one.
    richest = max(range(_RANDOM_CASES), key=lambda index: len(repr(cases[index])))
    return {
        "fn": rng.choice(task.fn_names),
        "names": {key: rng.choice(options) for key, options in _ARGUMENT_NAMES.items() if f"${key}" in task.source},
        "bug": rng.randrange(len(task.bugs)),
        "tests": edge + cases,
        "example": len(edge) + richest,
        "lead": rng.randrange(len(_LEADS)),
    }


def _build(task: Task, spec: Spec) -> Candidate:
    names, bug, tests = _names(spec), task.bugs[spec["bug"]], spec["tests"]
    good_source, bad_source = render(task, names), render(task, names, bug)
    require(good_source != bad_source, "the bug does not change the source")
    expected = expected_outputs(task, tests)
    correct = sandbox.load(good_source, spec["fn"])
    passes = all(_same(sandbox.run(correct, args), want) for args, want in zip(tests, expected))
    require(passes, "the reference solution fails one of its tests")
    buggy = sandbox.load(bad_source, spec["fn"])
    observed = [sandbox.run(buggy, args) for args in tests]
    require(all(outcome.error != "StepLimit" for outcome in observed), "buggy variant does not terminate")
    failing = [i for i, (outcome, want) in enumerate(zip(observed, expected)) if not _same(outcome, want)]
    require(bool(failing), "the tests do not expose the bug")

    signature = _SIGNATURE.search(good_source)
    assert signature is not None
    example = spec["example"]
    prompt = (
        f"{_LEADS[spec['lead']]} `{signature.group(1)}` that "
        f"{Placeholders(task.task).substitute(names)}.\n"
        f"Example: `{call_text(spec['fn'], tests[example])}` returns `{expected[example]!r}`."
    )
    first = failing[0]
    return Candidate(
        prompt=prompt,
        positive=_fenced(good_source),
        negative=_fenced(bad_source),
        flaw_type=bug.kind,
        info={
            "entry_point": spec["fn"],
            "expected": expected,
            "failing_tests": failing,
            "counterexample": {
                "call": call_text(spec["fn"], tests[first]),
                "expected": repr(expected[first]),
                "observed": observed[first].describe(),
            },
        },
    )


def traced_call(rng: random.Random, min_lines: int = 3, max_lines: int = 14) -> tuple[str, list[str], str]:
    """A question about one call of a correct function, its narrated execution and the result."""
    for _ in range(256):
        task = rng.choice(TASKS)
        spec = _sample(task, rng)
        args = spec["tests"][spec["example"]]
        source = render(task, _names(spec))
        outcome, lines = sandbox.trace(sandbox.load(source, spec["fn"]), args)
        if _same(outcome, expected_outputs(task, [args])[0]) and min_lines <= len(lines) <= max_lines:
            question = CALL_QUESTION.format(source=source, call=call_text(spec["fn"], args))
            return question, lines, repr(outcome.value)
    raise RuntimeError("no call with a trace of suitable length")


def _as_template(task: Task) -> Template:
    return Template(task.name, lambda rng: _sample(task, rng), lambda spec: _build(task, spec))


TEMPLATES: tuple[Template, ...] = tuple(_as_template(task) for task in TASKS)
