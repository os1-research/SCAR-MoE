"""Compile, run and trace the generators' own code templates in a restricted namespace.

Only source rendered from templates defined in this package is ever passed in. The static check and
the stripped-down builtins are defence in depth, and the line budget stops a faulty template from
hanging the generator.
"""

from __future__ import annotations

import ast
import builtins
import copy
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from types import FrameType
from typing import Any

FILENAME = "<scar-moe-template>"
STEP_LIMIT = 20_000

_BUILTIN_NAMES = (
    "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "float", "int", "len", "list", "max",
    "min", "range", "reversed", "round", "set", "sorted", "str", "sum", "tuple", "zip",
)  # fmt: skip
_BUILTINS = {name: getattr(builtins, name) for name in _BUILTIN_NAMES}

_FORBIDDEN_NODES = (
    ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef, ast.AsyncFunctionDef,
    ast.AsyncFor, ast.AsyncWith, ast.Await, ast.Yield, ast.YieldFrom, ast.Lambda, ast.With, ast.Try,
    ast.TryStar, ast.Raise, ast.Delete,
)  # fmt: skip


class UnsafeTemplate(ValueError):
    """Template source uses a construct that the sandbox does not allow."""


class _StepLimit(Exception):
    pass


@dataclass(frozen=True)
class Program:
    source: str
    entry: Callable[..., Any]
    loop_lines: frozenset[int]


@dataclass(frozen=True)
class Outcome:
    """Result of one call: the returned value, or the name of the error that ended it."""

    value: Any = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None

    def describe(self) -> str:
        return repr(self.value) if self.ok else f"raises {self.error}"


def _checked_tree(source: str) -> ast.Module:
    tree = ast.parse(source, FILENAME)
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_NODES):
            raise UnsafeTemplate(f"{type(node).__name__} is not allowed in template code")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise UnsafeTemplate(f"private attribute {node.attr!r} is not allowed in template code")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise UnsafeTemplate(f"name {node.id!r} is not allowed in template code")
    return tree


def load(source: str, entry: str) -> Program:
    """Compile template `source` and return its function `entry`."""
    tree = _checked_tree(source)
    namespace: dict[str, Any] = {"__builtins__": dict(_BUILTINS)}
    exec(compile(tree, FILENAME, "exec"), namespace)  # noqa: S102 - our own template source only
    function = namespace.get(entry)
    if not callable(function):
        raise UnsafeTemplate(f"template code does not define a function named {entry!r}")
    loops = frozenset(node.lineno for node in ast.walk(tree) if isinstance(node, ast.For | ast.While))
    return Program(source=source, entry=function, loop_lines=loops)


def run(
    program: Program,
    args: Sequence[Any],
    *,
    step_limit: int = STEP_LIMIT,
    observe: Callable[[FrameType, str, Any], None] | None = None,
) -> Outcome:
    """Call the program on a private copy of `args`, stopping it after `step_limit` executed lines."""
    budget = step_limit

    def tracer(frame: FrameType, event: str, arg: Any) -> Any:
        nonlocal budget
        if frame.f_code.co_filename != FILENAME:
            return None
        if event == "line":
            budget -= 1
            if budget < 0:
                raise _StepLimit
        if observe is not None:
            observe(frame, event, arg)
        return tracer

    previous = sys.gettrace()
    sys.settrace(tracer)
    try:
        return Outcome(value=program.entry(*copy.deepcopy(list(args))))
    except _StepLimit:
        return Outcome(error="StepLimit")
    except Exception as error:  # noqa: BLE001 - any failure of a buggy variant is a legitimate outcome
        return Outcome(error=type(error).__name__)
    finally:
        sys.settrace(previous)


def trace(program: Program, args: Sequence[Any]) -> tuple[Outcome, list[str]]:
    """Run the program and narrate its variable updates, one line per loop iteration."""
    lines: list[list[str]] = [[]]
    seen: dict[str, Any] = {}
    started = False

    def record_changes(frame: FrameType) -> None:
        for name, value in frame.f_locals.items():
            if name not in seen or seen[name] != value:
                seen[name] = copy.deepcopy(value)
                lines[-1].append(f"{name} = {value!r}")

    def observe(frame: FrameType, event: str, arg: Any) -> None:
        nonlocal started
        if frame.f_code is not program.entry.__code__:  # type: ignore[attr-defined]
            return
        if not started:  # the arguments are part of the question, not of the narration
            seen.update(copy.deepcopy(dict(frame.f_locals)))
            started = True
        if event == "line":
            record_changes(frame)
            if frame.f_lineno in program.loop_lines:
                lines.append([])
        elif event == "return":
            record_changes(frame)
            lines.append([f"return {arg!r}"])

    outcome = run(program, args, observe=observe)
    return outcome, ["; ".join(parts) for parts in lines if parts]
