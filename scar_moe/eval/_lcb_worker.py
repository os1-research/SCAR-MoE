"""Runs one LiveCodeBench-style problem inside a throw-away interpreter.

This file is two things at once:

- a standalone script (standard library only) that `scar_moe.eval.codeexec` starts as `python -I <this file>` in an
  empty temporary directory: it reads one JSON job from stdin, decodes the tests, runs the candidate solution and
  reports one JSON line per event on its original stdout;
- an importable module, so the pure parts (test decoding, the output checker, source assembly) have one definition
  and can be unit-tested without executing anything.

Semantics follow `lcb_runner/evaluation/testing_util.py` and `lcb_runner/benchmarks/code_generation.py` of the
official LiveCodeBench runner (checked against commit 28fef95e):

- tests are `public + private`; private tests are JSON, or base64 + zlib + pickle of a JSON string;
- every solution is prefixed with the runner's `import_string` (star imports of the usual modules,
  `sys.setrecursionlimit(50000)`), and integers may be converted to strings of up to 50,000 digits;
- functional problems (`func_name` given): the solution is executed once as a module, then `Solution().<func_name>`
  (or the module-level function when the code has no `class Solution`) is called with the JSON-decoded lines of the
  test input; a returned tuple is turned into a list and compared with `==` to the JSON-decoded expected output;
- stdin problems: the program gets the test input on stdin and its stdout is compared with the expected output line
  by line after stripping: the texts are stripped, split on newlines, every line is stripped; two lines match if
  they are equal as strings or if both split into the same number of tokens that are all `decimal.Decimal` numbers
  with equal values (so `1.0` matches `1`, and there is no tolerance);
- a problem passes when every test passes; evaluation stops at the first failing test; each test has a wall-clock
  limit.

Differences, all deliberate: stdin programs run as real programs (`__name__ == "__main__"`, real stdin / stdout, a
fresh interpreter per test) instead of being wrapped into a function with a mocked `sys.stdin`; `from __future__`
imports are moved above the prelude instead of becoming a syntax error; the timeout exception cannot be swallowed
by `except Exception`; the private tests are unpickled with globals disabled.

This is isolation against accidents (resource limits, no network sockets, destructive `os` / `shutil` /
`subprocess` calls disabled, a scratch working directory), not a security sandbox.
"""

from __future__ import annotations

import ast
import base64
import io
import json
import os
import pickle
import signal
import subprocess
import sys
import time
import types
import zlib
from decimal import Decimal

# `import_string` of the official runner, one source line per literal.
IMPORT_STRING = (
    "from string import *\n"
    "from re import *\n"
    "from datetime import *\n"
    "from collections import *\n"
    "from heapq import *\n"
    "from bisect import *\n"
    "from copy import *\n"
    "from math import *\n"
    "from random import *\n"
    "from statistics import *\n"
    "from itertools import *\n"
    "from functools import *\n"
    "from operator import *\n"
    "from io import *\n"
    "from sys import *\n"
    "from json import *\n"
    "from builtins import *\n"
    "from typing import *\n"
    "import string\n"
    "import re\n"
    "import datetime\n"
    "import collections\n"
    "import heapq\n"
    "import bisect\n"
    "import copy\n"
    "import math\n"
    "import random\n"
    "import statistics\n"
    "import itertools\n"
    "import functools\n"
    "import operator\n"
    "import io\n"
    "import sys\n"
    "import json\n"
    "sys.setrecursionlimit(50000)\n"
)

INT_MAX_STR_DIGITS = 50000
RUNTIME_ERROR_EXIT = 97
DETAIL_LIMIT = 300

# Executed before any candidate code, in the worker (functional problems) and in every test process (stdin
# problems). Mirrors `reliability_guard` of the official runner and additionally refuses network sockets.
GUARD_SOURCE = r"""
def _scar_guard():
    import builtins, os, shutil, socket, subprocess, sys
    os.environ["OMP_NUM_THREADS"] = "1"
    for name in (
        "kill", "killpg", "system", "putenv", "remove", "removedirs", "rmdir", "fchdir", "setuid", "fork", "forkpty",
        "rename", "renames", "truncate", "replace", "unlink", "fchmod", "fchown", "chmod", "chown", "chroot",
        "lchflags", "lchmod", "lchown", "chdir",
    ):
        if hasattr(os, name):
            setattr(os, name, None)
    shutil.rmtree = shutil.move = shutil.chown = None
    subprocess.Popen = None
    builtins.quit = None

    class NoSocket(socket.socket):  # still a class: modules that subclass `socket.socket` keep importing
        def __init__(self, *args, **kwargs):
            raise OSError("network access is disabled while tests run")

    socket.socket = NoSocket
    for module in ("ipdb", "joblib", "resource", "psutil", "tkinter"):
        sys.modules[module] = None
_scar_guard()
del _scar_guard
"""

# `python -I -c RUNNER solution.py`: the program of a stdin problem, run as `__main__`.
RUNNER = (
    GUARD_SOURCE
    + f"""
import sys
def _scar_run(path):
    scope = sys.modules["__main__"].__dict__
    scope.pop("_scar_run", None)
    scope["__file__"] = path
    sys.argv = [path]
    try:
        with open(path, "rb") as handle:
            source = handle.read()
        exec(compile(source, path, "exec"), scope)
    except SystemExit:
        pass  # like the official runner: leaving through exit() is not an error, the output still counts
    except BaseException:
        import traceback
        traceback.print_exc()
        raise SystemExit({RUNTIME_ERROR_EXIT}) from None
_scar_run(sys.argv[1])
"""
)


# ---------------------------------------------------------------------------------------------- pure helpers
class _NoGlobals(pickle.Unpickler):
    """The private tests are a pickled `str`: nothing has to be imported to load them."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refusing to load {module}.{name} from a test file")


def decode_tests(public, private):
    """`public + private` test dicts (`input`, `output`, `testtype`) from the dataset fields.

    Each field is a list of dicts, a JSON string of one, or (private tests) base64 + zlib + pickle of such a JSON
    string, exactly as `CodeGenerationProblem.__post_init__` of the official runner decodes them.
    """

    def load(value, allow_packed):
        if value is None:
            return []
        if isinstance(value, (list, tuple)):
            return list(value)
        try:
            return json.loads(value)
        except ValueError:
            if not allow_packed:
                raise
        packed = zlib.decompress(base64.b64decode(value.encode("utf-8")))
        return json.loads(_NoGlobals(io.BytesIO(packed)).load())

    tests = list(load(public, False)) + list(load(private, True))
    for test in tests:
        if not isinstance(test, dict) or "input" not in test or "output" not in test:
            raise ValueError("a test must be an object with `input` and `output`")
    return tests


def assemble(code):
    """Program text that is executed: the runner's import prelude, a blank line, the candidate code.

    `from __future__` imports of the candidate are lifted above the prelude, where they are still legal.
    """
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return IMPORT_STRING + "\n\n" + code
    future = [node for node in tree.body if isinstance(node, ast.ImportFrom) and node.module == "__future__"]
    if not future:
        return IMPORT_STRING + "\n\n" + code
    lines = code.split("\n")
    lifted = []
    for node in future:
        lifted.extend(lines[node.lineno - 1 : node.end_lineno])
        for index in range(node.lineno - 1, node.end_lineno):
            lines[index] = ""
    return "\n".join(lifted) + "\n" + IMPORT_STRING + "\n\n" + "\n".join(lines)


def _decimals(line):
    try:
        return True, [Decimal(element) for element in line.split()]
    except Exception:  # noqa: BLE001 - decimal raises InvalidOperation, which is not a ValueError
        return False, []


def stdout_matches(prediction, expected):
    """The official stdin checker: line-wise comparison after stripping, numbers compared by `Decimal` value."""
    predicted_lines = [line.strip() for line in prediction.strip().split("\n")]
    expected_lines = [line.strip() for line in expected.strip().split("\n")]
    if len(predicted_lines) != len(expected_lines):
        return False
    for predicted, wanted in zip(predicted_lines, expected_lines):
        if predicted == wanted:
            continue
        ok, predicted_numbers = _decimals(predicted)
        if not ok:
            return False
        ok, wanted_numbers = _decimals(wanted)
        if not ok:
            return False
        if predicted_numbers == wanted_numbers:
            continue
        return False
    return True


def truncate(value, length=DETAIL_LIMIT):
    text = value if isinstance(value, str) else repr(value)
    if len(text) <= length:
        return text
    return text[: length // 2] + "...(truncated) ..." + text[-length // 2 :]


# ---------------------------------------------------------------------------------------------- worker
class SolutionTimeout(BaseException):
    """Raised by the alarm inside candidate code; not an `Exception`, so `except Exception` cannot swallow it."""


def _on_alarm(signum, frame):
    raise SolutionTimeout()


class _TimeLimit:
    def __init__(self, seconds):
        self.seconds = seconds

    def __enter__(self):
        if hasattr(signal, "setitimer"):
            signal.signal(signal.SIGALRM, _on_alarm)
            signal.setitimer(signal.ITIMER_REAL, self.seconds)
        return self

    def __exit__(self, *exc_info):
        if hasattr(signal, "setitimer"):
            signal.setitimer(signal.ITIMER_REAL, 0)
        return False


def _limit_resources(memory_mb):
    """Address-space, core-dump and file-size limits, inherited by every test process (POSIX only)."""
    try:
        import resource
    except ImportError:
        return

    def clamp(kind, wanted):
        hard = resource.getrlimit(kind)[1]
        if hard != resource.RLIM_INFINITY:
            wanted = min(wanted, hard)
        try:
            resource.setrlimit(kind, (wanted, wanted))
        except (ValueError, OSError):
            pass

    clamp(resource.RLIMIT_CORE, 0)
    clamp(resource.RLIMIT_FSIZE, 256 * 1024 * 1024)
    if memory_mb:
        clamp(resource.RLIMIT_AS, int(memory_mb) * 1024 * 1024)


def _describe(error):
    return truncate(f"{type(error).__name__}: {error}")


def _run_functional(code, func_name, tests, timeout, emit, stop_on_failure):
    """Call-based grading (`grade_call_based`): returns `(status, passed, failed_index, detail)`."""
    source = assemble(code)
    try:
        inputs = [[json.loads(line) for line in test["input"].split("\n")] for test in tests]
        outputs = [json.loads(test["output"]) for test in tests]
    except ValueError as error:
        return "sandbox_error", 0, None, f"cannot decode functional tests: {_describe(error)}"
    exec(GUARD_SOURCE, {"__name__": "scar_guard"})  # noqa: S102 - our own guard
    module = types.ModuleType("tmp_sol", "")
    try:
        with _TimeLimit(timeout):
            exec(compile(source, "<solution>", "exec"), module.__dict__)  # noqa: S102 - the point of this process
            target = module.Solution() if "class Solution" in code else module
            method = getattr(target, func_name)
    except SolutionTimeout:
        return "timeout", 0, None, "time limit exceeded while loading the solution"
    except BaseException as error:  # noqa: BLE001 - candidate code may raise anything, including SystemExit
        return "runtime_error", 0, None, f"error while loading the solution: {_describe(error)}"
    emit(event="compiled")
    passed, first_failure = 0, None
    for index, (arguments, expected) in enumerate(zip(inputs, outputs)):
        started = time.perf_counter()
        status, detail = "passed", ""
        try:
            with _TimeLimit(timeout):
                prediction = method(*arguments)
            if isinstance(prediction, tuple):  # don't penalize tuples: ground-truth sequences are lists
                prediction = list(prediction)
            if not bool(prediction == expected):
                status = "wrong_answer"
                detail = f"output {truncate(prediction)} expected {truncate(expected)} inputs {truncate(arguments)}"
        except SolutionTimeout:
            status, detail = "timeout", f"time limit exceeded, inputs {truncate(arguments)}"
        except BaseException as error:  # noqa: BLE001
            status, detail = "runtime_error", f"{_describe(error)}, inputs {truncate(arguments)}"
        emit(event="test", index=index, status=status, seconds=round(time.perf_counter() - started, 4))
        if status == "passed":
            passed += 1
        elif first_failure is None:
            first_failure = (status, index, detail)
            if stop_on_failure:
                break
    if first_failure is None:
        return "passed", passed, None, ""
    return first_failure[0], passed, first_failure[1], first_failure[2]


def _run_stdin(code, tests, timeout, emit, stop_on_failure):
    """Standard-input grading: one fresh interpreter per test, official output checker."""
    with open("solution.py", "w", encoding="utf-8") as handle:
        handle.write(assemble(code))
    command = [sys.executable, "-I", "-X", "utf8"]
    if hasattr(sys, "set_int_max_str_digits"):
        command += ["-X", f"int_max_str_digits={INT_MAX_STR_DIGITS}"]
    command += ["-c", RUNNER, "solution.py"]
    emit(event="compiled")
    passed, first_failure = 0, None
    for index, test in enumerate(tests):
        started = time.perf_counter()
        status, detail = "passed", ""
        with open("input.txt", "w", encoding="utf-8", newline="") as handle:
            handle.write(test["input"])
        with open("input.txt", "rb") as stdin, open("output.txt", "wb") as stdout, open("error.txt", "wb") as stderr:
            process = subprocess.Popen(command, stdin=stdin, stdout=stdout, stderr=stderr)
            try:
                code_ = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                code_ = None
        if code_ is None:
            status, detail = "timeout", f"time limit exceeded, inputs {truncate(test['input'])}"
        elif code_ != 0:
            with open("error.txt", "rb") as handle:
                message = handle.read()[-2000:].decode("utf-8", "replace").strip().splitlines()
            reason = message[-1] if message else (f"killed by signal {-code_}" if code_ < 0 else f"exit status {code_}")
            status, detail = "runtime_error", f"{truncate(reason)}, inputs {truncate(test['input'])}"
        else:
            with open("output.txt", "rb") as handle:
                prediction = handle.read().decode("utf-8", "replace")
            if not stdout_matches(prediction, test["output"]):
                status = "wrong_answer"
                detail = (
                    f"output {truncate(prediction)} expected {truncate(test['output'])} "
                    f"inputs {truncate(test['input'])}"
                )
        emit(event="test", index=index, status=status, seconds=round(time.perf_counter() - started, 4))
        if status == "passed":
            passed += 1
        elif first_failure is None:
            first_failure = (status, index, detail)
            if stop_on_failure:
                break
    if first_failure is None:
        return "passed", passed, None, ""
    return first_failure[0], passed, first_failure[1], first_failure[2]


def main():
    job = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    channel = os.fdopen(os.dup(1), "w", encoding="utf-8")  # the protocol keeps the original stdout ...
    null = os.open(os.devnull, os.O_RDWR)
    os.dup2(null, 0)
    os.dup2(null, 1)  # ... and candidate code prints into the void
    sys.stdin = open(os.devnull, encoding="utf-8")  # noqa: SIM115 - redirected for the life of the worker
    sys.stdout = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115

    def emit(**event):
        channel.write(json.dumps(event) + "\n")
        channel.flush()

    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(INT_MAX_STR_DIGITS)
    _limit_resources(job.get("memory_mb"))
    try:
        tests = decode_tests(job.get("public"), job.get("private"))
    except Exception as error:  # noqa: BLE001 - a broken test file must be reported, not crash the worker
        emit(
            event="done",
            status="sandbox_error",
            passed=0,
            total=0,
            failed=None,
            detail=f"cannot decode tests: {_describe(error)}",
        )
        return
    emit(event="ready", total=len(tests))
    if not tests:
        emit(event="done", status="sandbox_error", passed=0, total=0, failed=None, detail="the problem has no tests")
        return
    timeout, stop = float(job.get("timeout", 6.0)), bool(job.get("stop_on_failure", True))
    if job.get("func_name"):
        status, passed, failed, detail = _run_functional(job["code"], job["func_name"], tests, timeout, emit, stop)
    else:
        status, passed, failed, detail = _run_stdin(job["code"], tests, timeout, emit, stop)
    emit(event="done", status=status, passed=passed, total=len(tests), failed=failed, detail=detail)
    channel.flush()
    os._exit(0)  # do not wait for threads or exit handlers that candidate code may have left behind


if __name__ == "__main__":
    main()
