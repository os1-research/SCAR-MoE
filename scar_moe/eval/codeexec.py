"""Execution of generated programs against LiveCodeBench-style tests (no torch import).

`run_problems` grades many `(code, tests)` jobs with a pool of worker processes: every problem gets a fresh
interpreter (`_lcb_worker.py`, started with `python -I` in its own session and its own temporary working directory,
with a minimal environment and resource limits), stdin problems additionally get a fresh interpreter per test.
Candidate code never runs in the calling process. A watchdog in the caller enforces the wall-clock limits from the
outside and kills the whole process group, so a solution cannot hang the evaluation whatever it does.

The grading rules are those of the official `lcb_runner` (see `_lcb_worker.py`); `extract_code` is its
`extract_code` for chat models and stays the rule every headline number is computed with. `extract_code_lenient`
reads the fences the way a person would (blocks are opened and closed in turn; an answer that was cut inside its
last block still has that block) and is reported next to it, never instead of it.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ._lcb_worker import IMPORT_STRING, assemble, decode_tests, stdout_matches

__all__ = [
    "DEFAULT_MEMORY_MB",
    "DEFAULT_TIMEOUT",
    "IMPORT_STRING",
    "Execution",
    "Problem",
    "assemble",
    "decode_tests",
    "extract_code",
    "extract_code_lenient",
    "run_problem",
    "run_problems",
    "stdout_matches",
]

DEFAULT_TIMEOUT = 6.0  # seconds of wall-clock time per test, the default of the official runner
DEFAULT_MEMORY_MB = 4096
_WORKER = Path(__file__).with_name("_lcb_worker.py")
_GRACE = 5.0  # seconds a test may overrun its limit before the watchdog steps in (process start-up, big outputs)
_STARTUP = 60.0


@dataclass(frozen=True)
class Problem:
    """One grading job.

    code:          the candidate program (already extracted from the model output).
    public_tests / private_tests: the dataset fields as they are (JSON strings; private tests may be base64 + zlib +
                   pickle), or lists of `{"input", "output"}` dicts.
    func_name:     method of `class Solution` to call (functional problems); `None` for stdin / stdout programs.
    """

    code: str
    public_tests: Any = None
    private_tests: Any = None
    func_name: str | None = None


@dataclass
class Execution:
    """Outcome of one problem.

    status: `passed`, `wrong_answer`, `runtime_error` (exceptions, syntax errors, crashes), `timeout`, `no_code`
            (nothing to run) or `sandbox_error` (the harness itself failed: undecodable tests, worker start-up).
    passed_tests / total_tests: tests passed before the first failure, and the number of tests.
    failed_test: index of the first failing test.
    """

    passed: bool
    status: str
    passed_tests: int = 0
    total_tests: int = 0
    failed_test: int | None = None
    detail: str = ""
    seconds: float = 0.0


def extract_code(model_output: str) -> str:
    """Code of the last fenced block of a chat answer, as `lcb_runner.utils.extraction_utils.extract_code` does:
    the lines between the last two lines containing three backticks; an empty string with fewer than two."""
    lines = model_output.split("\n")
    fences = [index for index, line in enumerate(lines) if "```" in line]
    if len(fences) < 2:
        return ""
    return "\n".join(lines[fences[-2] + 1 : fences[-1]])


_CODE_TAGS = ("", "python", "py", "python3", "python2", "py3", "python3.12")


def _compiles(code: str) -> bool:
    """Is `code` syntactically complete Python? (Compiled, never executed.)"""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            compile(code, "<answer>", "exec")
    except (SyntaxError, ValueError, OverflowError, MemoryError, RecursionError):
        return False
    return True


def extract_code_lenient(model_output: str) -> tuple[str, dict[str, Any]]:
    """`(code, info)`: the program a reader would take from a chat answer whose fences are not in order.

    Fence lines (lines containing three backticks, as in the official rule) open and close blocks in turn, so an
    odd number of them means that the answer ends inside a block: it was cut off, or the closing fence is missing.

    - All blocks closed: the last block that is Python or untagged (a trailing ```` ```text ```` block with sample
      output is skipped); when no such block exists, the last block. With ordinary answers this is the official
      extraction.
    - Unclosed last block: that block up to the end of the answer when it is syntactically complete Python (the
      cut fell between statements, or only the closing fence is missing); otherwise the last closed block, which
      is the last program the answer finished; when there is none, the unclosed block as it is.
    - No fence at all: nothing (as in the official rule).

    `info`: `fences` (number of fence lines), `unclosed` (1 when the last block is not closed, else 0) and `rule`:
    `"official"` (the result equals `extract_code`), `"last_python"`, `"unclosed_final"`, `"last_complete"` or
    `"none"`.
    """
    lines = model_output.split("\n")
    fences = [index for index, line in enumerate(lines) if "```" in line]
    info: dict[str, Any] = {"fences": len(fences), "unclosed": len(fences) % 2, "rule": "none"}
    closed = []
    for opening, closing in zip(fences[0::2], fences[1::2]):
        tag = lines[opening].split("```", 1)[1].strip().lower()
        closed.append(("\n".join(lines[opening + 1 : closing]), tag in _CODE_TAGS))
    python_blocks = [code for code, is_code in closed if is_code]
    last_closed = python_blocks[-1] if python_blocks else (closed[-1][0] if closed else None)
    if info["unclosed"]:
        tail = "\n".join(lines[fences[-1] + 1 :])
        if tail.strip() and _compiles(tail):
            info["rule"] = "unclosed_final"
            return tail, info
        if last_closed is not None:
            info["rule"] = "last_complete"
            return last_closed, info
        info["rule"] = "unclosed_final"
        return tail, info
    if last_closed is None:
        return "", info
    info["rule"] = "official" if last_closed == extract_code(model_output) else "last_python"
    return last_closed, info


def _environment(workdir: str) -> dict[str, str]:
    """A minimal environment: nothing of the caller's (tokens, proxies, CUDA devices) reaches candidate code."""
    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": workdir,
        "TMPDIR": workdir,
        "TEMP": workdir,
        "TMP": workdir,
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }
    if os.name == "nt":
        for win_key in ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT"):
            val = os.environ.get(win_key)
            if val:
                env[win_key] = val
    return env


def _kill(process: subprocess.Popen) -> None:
    """Kill the worker and everything it started (it leads its own session / process group)."""
    try:
        if hasattr(os, "killpg"):
            os.killpg(process.pid, signal.SIGKILL)
        else:  # pragma: no cover - non-POSIX
            process.kill()
    except (ProcessLookupError, PermissionError):
        pass
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:  # pragma: no cover - a process that survives SIGKILL
        pass


def run_problem(
    problem: Problem,
    *,
    timeout: float = DEFAULT_TIMEOUT,
    memory_mb: int | None = DEFAULT_MEMORY_MB,
    python: str | None = None,
    stop_on_failure: bool = True,
) -> Execution:
    """Grade one problem in a fresh worker process (see the module docstring); never raises for candidate faults.

    timeout:   wall-clock seconds per test (also for importing a functional solution).
    memory_mb: address-space limit of the worker and of every test process (`resource`, where available).
    python:    interpreter that runs the candidate code (default: the current one).
    stop_on_failure: stop at the first failing test, as the official runner does.
    """
    started = time.perf_counter()
    if not problem.code or not problem.code.strip():
        return Execution(False, "no_code", detail="no code block in the answer")
    job = json.dumps(
        {
            "code": problem.code,
            "func_name": problem.func_name,
            "public": problem.public_tests,
            "private": problem.private_tests,
            "timeout": timeout,
            "memory_mb": memory_mb,
            "stop_on_failure": stop_on_failure,
        }
    ).encode("utf-8")
    workdir = tempfile.mkdtemp(prefix="scar_lcb_")
    process = None
    try:
        with open(os.path.join(workdir, "worker.log"), "wb") as log:
            process = subprocess.Popen(
                [python or sys.executable, "-I", "-X", "utf8", str(_WORKER)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                cwd=workdir,
                env=_environment(workdir),
                start_new_session=True,
            )
        events: queue.Queue[str | None] = queue.Queue()

        def pump(stream=process.stdout) -> None:
            try:
                for line in stream:
                    events.put(line.decode("utf-8", "replace"))
            except (OSError, ValueError):
                pass
            finally:
                events.put(None)

        threading.Thread(target=pump, name="lcb-events", daemon=True).start()

        def feed(stream=process.stdin) -> None:  # a separate thread: the worker may die before reading everything
            try:
                stream.write(job)
                stream.close()
            except (OSError, ValueError):
                pass

        threading.Thread(target=feed, name="lcb-job", daemon=True).start()

        total, passed, current = 0, 0, 0
        deadline = time.monotonic() + _STARTUP + len(job) / 2e6
        while True:
            try:
                line = events.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                _kill(process)
                if total == 0:
                    return Execution(
                        False,
                        "sandbox_error",
                        detail="the worker did not start in time",
                        seconds=time.perf_counter() - started,
                    )
                return Execution(
                    False,
                    "timeout",
                    passed,
                    total,
                    current,
                    f"test {current} exceeded the time limit and was killed",
                    time.perf_counter() - started,
                )
            if line is None:  # no verdict and nothing more to read: the solution took the interpreter down
                try:
                    code = process.wait(timeout=_GRACE)
                    reason = f"killed by signal {-code}" if code < 0 else f"exit status {code}"
                except subprocess.TimeoutExpired:  # it only closed the channel: stop it
                    _kill(process)
                    reason = "it stopped reporting"
                tail = _tail(os.path.join(workdir, "worker.log"))
                status = "runtime_error" if total else "sandbox_error"
                return Execution(
                    False,
                    status,
                    passed,
                    total,
                    current if total else None,
                    f"the interpreter died ({reason}) {tail}".strip(),
                    time.perf_counter() - started,
                )
            try:
                event = json.loads(line)
            except ValueError:
                continue
            kind = event.get("event")
            if kind == "ready":
                total = int(event["total"])
            elif kind == "test":
                current = int(event["index"]) + 1
                passed += event.get("status") == "passed"
            elif kind == "done":
                status = str(event["status"])
                return Execution(
                    status == "passed",
                    status,
                    int(event.get("passed", passed)),
                    int(event.get("total", total)),
                    event.get("failed"),
                    str(event.get("detail", "")),
                    time.perf_counter() - started,
                )
            deadline = time.monotonic() + timeout + _GRACE
    except OSError as error:
        return Execution(
            False, "sandbox_error", detail=f"cannot run the worker: {error}", seconds=time.perf_counter() - started
        )
    finally:
        if process is not None:
            _kill(process)
            for stream in (process.stdin, process.stdout):
                try:
                    stream.close()
                except (OSError, ValueError):
                    pass
        shutil.rmtree(workdir, ignore_errors=True)


def _tail(path: str, limit: int = 300) -> str:
    try:
        with open(path, "rb") as handle:
            lines = handle.read()[-4000:].decode("utf-8", "replace").strip().splitlines()
    except OSError:
        return ""
    return lines[-1][:limit] if lines else ""


def default_workers() -> int:
    """Half of the CPUs, at most 16: tests have wall-clock limits, so the machine must not be oversubscribed."""
    return max(1, min(16, (os.cpu_count() or 2) // 2))


def run_problems(
    problems: Sequence[Problem],
    *,
    workers: int | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    memory_mb: int | None = DEFAULT_MEMORY_MB,
    python: str | None = None,
    stop_on_failure: bool = True,
    progress: Callable[[int, int], None] | None = None,
) -> list[Execution]:
    """Grade `problems` with `workers` concurrent worker processes; results are in the order of `problems`.

    progress: optional `progress(done, total)` called from the scheduling threads as problems finish.
    """
    workers = default_workers() if workers is None else max(1, int(workers))
    results: list[Execution | None] = [None] * len(problems)
    done = 0
    lock = threading.Lock()

    def grade(index: int) -> None:
        nonlocal done
        try:
            outcome = run_problem(
                problems[index], timeout=timeout, memory_mb=memory_mb, python=python, stop_on_failure=stop_on_failure
            )
        except Exception as error:  # noqa: BLE001 - one broken job must not lose the others
            outcome = Execution(False, "sandbox_error", detail=f"{type(error).__name__}: {error}")
        results[index] = outcome
        with lock:
            done += 1
            if progress is not None:
                progress(done, len(problems))

    if problems:
        with ThreadPoolExecutor(max_workers=min(workers, len(problems)), thread_name_prefix="lcb") as pool:
            list(pool.map(grade, range(len(problems))))
    return [result for result in results if result is not None]
