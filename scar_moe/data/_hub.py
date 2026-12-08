"""Single gateway to the Hugging Face Hub: bounded streaming reads with a hard timeout.

Rows are streamed by a short-lived child process and handed over as JSON lines. The child is killed
as soon as enough rows have arrived or the deadline passes. That makes the timeout a hard one (a
stalled connection cannot outlive it) and keeps the streaming machinery out of the calling process.
The isolation matters: with `datasets` 5.2.0 and `pyarrow` 26.0.1, a process that stops reading a
streamed parquet split early was seen to abort at interpreter exit (`PyGILState_Release` fatal
error), which must not happen to a program that merely asked for a few calibration texts.

A few datasets are published as CSV or JSON files in a GitHub repository rather than on the Hub.
`stream_rows` reads those too when it is given their `https://` address, through a second reader
script that needs nothing beyond the standard library.

Everything in this package that touches the network goes through `stream_rows`, so callers can
fall back to offline data on `HubUnavailable` and tests can replace one function.
"""

from __future__ import annotations

import importlib.util
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from collections.abc import Callable, Mapping
from typing import IO, Any, NamedTuple, TypeVar

T = TypeVar("T")

DEFAULT_TIMEOUT = 45.0
#: Rows inspected per accepted row before a stream is given up as unsuitable.
_SCAN_FACTOR = 20
#: Seconds during which no new attempt is made after the Hub failed to answer at all.
_RETRY_AFTER = 300.0
_OFFLINE_FLAGS = ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE")
_READY = "ready"

#: Run with `python -P -c`: prints `ready` once the Hub has answered, then one JSON object per row,
#: and skips interpreter finalisation.
_WORKER = """
import json, os, sys
from datasets import load_dataset

repo, config, split = sys.argv[1], sys.argv[2] or None, sys.argv[3]
stream = load_dataset(repo, config, split=split, streaming=True)
print("ready", flush=True)
for row in stream:
    sys.stdout.write(json.dumps(row, default=str) + "\\n")
    sys.stdout.flush()
os._exit(0)
"""

#: Run with `python -P -c`: the same protocol for a CSV, JSON-lines or JSON file behind an https
#: address. `sys.argv[2]` names the key that holds the list of rows in a JSON document, if any.
_FILE_WORKER = """
import csv, io, json, os, sys, urllib.request

url, field = sys.argv[1], sys.argv[2]
request = urllib.request.Request(url, headers={"User-Agent": "scar-moe-data"})
with urllib.request.urlopen(request, timeout=60) as response:
    print("ready", flush=True)
    text = io.TextIOWrapper(response, encoding="utf-8-sig", newline="")
    name = url.split("?", 1)[0].lower()
    if name.endswith(".csv"):
        rows = csv.DictReader(text)
    elif name.endswith(".jsonl"):
        rows = (json.loads(line) for line in text if line.strip())
    else:
        document = json.load(text)
        rows = document[field] if field else document
    for row in rows:
        sys.stdout.write(json.dumps(row, default=str) + "\\n")
        sys.stdout.flush()
os._exit(0)
"""

#: Until when no new attempt is made: `_blocked_until` for the Hub, `_blocked_hosts` per file host.
_blocked_until = 0.0
_blocked_hosts: dict[str, float] = {}


class HubUnavailable(RuntimeError):
    """The dataset could not be read: `datasets` is missing, the request failed or it timed out."""


class _Read(NamedTuple):
    rows: list[Any]
    #: `full` (limit reached), `ended` (the reader closed its output), `timeout`, or `exhausted`
    #: (too many rows inspected for the number kept).
    stopped: str
    #: Whether the reader reported that the Hub answered its request for the dataset.
    answered: bool


def _identity(row: Mapping[str, Any]) -> Any:
    return dict(row)


def _offline() -> bool:
    return any(os.environ.get(flag, "").strip().upper() in {"1", "ON", "YES", "TRUE"} for flag in _OFFLINE_FLAGS)


def _file_host(repo: str) -> str | None:
    """Host of a file address; None when `repo` names a dataset on the Hub."""
    return urllib.parse.urlsplit(repo).netloc if "://" in repo else None


def _paused(host: str | None) -> bool:
    until = _blocked_until if host is None else _blocked_hosts.get(host, 0.0)
    return time.monotonic() < until


def _pause_attempts(host: str | None = None) -> None:
    global _blocked_until
    until = time.monotonic() + _RETRY_AFTER
    if host is None:
        _blocked_until = until
    else:
        _blocked_hosts[host] = until


def _pump(stream: IO[str]) -> tuple[queue.Queue[str | None], threading.Thread]:
    """Queue receiving the lines of `stream` as they arrive, then None at end of stream."""
    lines: queue.Queue[str | None] = queue.Queue()

    def pump() -> None:
        try:
            for line in stream:
                lines.put(line)
        finally:
            lines.put(None)

    thread = threading.Thread(target=pump, name="hub-stream", daemon=True)
    thread.start()
    return lines, thread


def _collect(
    lines: queue.Queue[str | None],
    limit: int,
    transform: Callable[[Mapping[str, Any]], T | None],
    deadline: float,
) -> _Read:
    """Transformed rows read before `deadline`, with the reason why reading stopped."""
    kept: list[T] = []
    answered = False
    for _ in range(limit * _SCAN_FACTOR):
        try:
            line = lines.get(timeout=max(deadline - time.monotonic(), 0.0))
        except queue.Empty:
            return _Read(kept, "timeout", answered)
        if line is None:
            return _Read(kept, "ended", answered)
        if line.strip() == _READY:
            answered = True
            continue
        try:
            row = json.loads(line)
        except ValueError:  # something other than a row was printed on the reader's stdout
            continue
        value = transform(row)
        if value is not None:
            kept.append(value)
            if len(kept) >= limit:
                return _Read(kept, "full", answered)
    return _Read(kept, "exhausted", answered)


def _exit_code(process: subprocess.Popen[str]) -> int | None:
    """Exit status of a reader that has closed its output; None if it lingers."""
    try:
        return process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        return None


def _last_line(log: IO[bytes]) -> str:
    log.seek(0)
    lines = [line.strip() for line in log.read().decode("utf-8", "replace").splitlines() if line.strip()]
    return lines[-1] if lines else "the reader failed without a message"


def stream_rows(
    repo: str,
    config: str | None,
    split: str,
    limit: int,
    *,
    transform: Callable[[Mapping[str, Any]], T | None] = _identity,
    timeout: float = DEFAULT_TIMEOUT,
) -> list[T]:
    """Up to `limit` transformed rows from the start of a public dataset split.

    The split is read with `datasets.load_dataset(..., streaming=True)`, so no file is downloaded
    in full, and reading stops `timeout` seconds after the call at the latest. `transform` maps a
    row (as decoded from JSON) to the value to keep, or to None to skip it. Rows that arrived
    before the deadline are returned even if the stream was cut short; with none, the call raises
    `HubUnavailable`.

    `repo` may also be the `https://` address of a `.csv`, `.jsonl` or `.json` file. Its rows are
    then read without the `datasets` package; `config` names the key that holds the list of rows
    in a JSON document (None when the document is the list) and `split` is ignored.

    The call fails at once when Hub offline mode is set in the environment, and for a few minutes
    after an attempt in which the Hub (or the host of a file) did not answer at all, so that an
    unreachable network costs one timeout rather than one per dataset.
    """
    if limit < 1:
        return []
    host = _file_host(repo)
    if host is not None and not repo.startswith("https://"):
        raise HubUnavailable(f"{repo}: only https addresses are read")
    if not sys.executable:
        raise HubUnavailable(f"{repo}: no Python interpreter is available to run the reader")
    if host is None and importlib.util.find_spec("datasets") is None:
        raise HubUnavailable(f"{repo}: the `datasets` package is not available")
    if _offline():
        raise HubUnavailable(f"{repo}: Hub offline mode is set in the environment")
    if _paused(host):
        raise HubUnavailable(f"{repo}: {host or 'the Hub'} did not answer a moment ago; not retrying yet")
    deadline = time.monotonic() + timeout
    if host is None:
        command = [sys.executable, "-P", "-c", _WORKER, repo, config or "", split]
    else:
        command = [sys.executable, "-P", "-c", _FILE_WORKER, repo, config or ""]
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(  # noqa: S603 - fixed interpreter and script, no shell
            command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log, text=True, encoding="utf-8"
        )
        assert process.stdout is not None
        lines, pump = _pump(process.stdout)
        try:
            read = _collect(lines, limit, transform, deadline)
            crashed = read.stopped == "ended" and _exit_code(process) != 0
        finally:
            process.kill()
            process.wait()
            pump.join(timeout=5)  # the killed reader closes its end, so the pump reaches end of stream
            process.stdout.close()
        if read.rows:
            return read.rows
        if read.stopped == "timeout":
            if not read.answered:
                _pause_attempts(host)
            reason = f"no rows within {timeout:g}s"
        else:
            reason = _last_line(log) if crashed else "no usable rows"
    raise HubUnavailable(f"{repo}: {reason}")
