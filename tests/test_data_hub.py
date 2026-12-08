"""Hub gateway: the child-process reader, its hard timeout and its failure modes (no network used)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import time

import pytest

from scar_moe.data import _hub

COUNTING_READER = """
import json, sys
for index in range(1000):
    print(json.dumps({"index": index, "argv": sys.argv[1:]}), flush=True)
"""
HANGING_READER = "import time\ntime.sleep(120)\n"
STALLING_READER = """
import json, time
print(json.dumps({"index": 0}), flush=True)
time.sleep(120)
"""
SLOW_READER = "import time\nprint('ready', flush=True)\ntime.sleep(120)\n"
FAILING_READER = "raise SystemExit('DatasetNotFoundError: no such dataset')\n"
NOISY_READER = """
import json
print("Downloading readme: 100%")
print(json.dumps({"index": 7}))
"""


@pytest.fixture
def reader(monkeypatch):
    """Replace the reader script that the gateway runs in a child process, from a clean state."""
    monkeypatch.setattr(_hub, "_blocked_until", 0.0)
    monkeypatch.setattr(_hub, "_blocked_hosts", {})
    for flag in _hub._OFFLINE_FLAGS:
        monkeypatch.delenv(flag, raising=False)

    def install(script: str) -> None:
        monkeypatch.setattr(_hub, "_WORKER", script)

    return install


def test_rows_are_streamed_transformed_and_limited(reader):
    reader(COUNTING_READER)
    rows = _hub.stream_rows("org/name", None, "train", 4, timeout=20)
    assert [row["index"] for row in rows] == [0, 1, 2, 3]
    assert rows[0]["argv"] == ["org/name", "", "train"]
    doubled = _hub.stream_rows("org/name", "cfg", "test", 3, transform=lambda row: row["index"] * 2, timeout=20)
    assert doubled == [0, 2, 4]


def test_skipped_rows_do_not_count_towards_the_limit(reader):
    reader(COUNTING_READER)
    odd = _hub.stream_rows("r", None, "s", 3, transform=lambda row: row["index"] if row["index"] % 2 else None)
    assert odd == [1, 3, 5]


def test_a_stream_without_usable_rows_is_abandoned(reader):
    reader(COUNTING_READER)
    started = time.monotonic()
    with pytest.raises(_hub.HubUnavailable, match="no usable rows"):
        _hub.stream_rows("r", None, "s", 2, transform=lambda row: None, timeout=30)
    assert time.monotonic() - started < 15
    reader("pass\n")  # an empty split: the reader ends normally without printing a row
    with pytest.raises(_hub.HubUnavailable, match="no usable rows"):
        _hub.stream_rows("r", None, "s", 2, timeout=30)


def test_the_timeout_is_hard(reader):
    reader(HANGING_READER)
    started = time.monotonic()
    with pytest.raises(_hub.HubUnavailable, match="no rows within 1s"):
        _hub.stream_rows("r", None, "s", 5, timeout=1.0)
    assert 0.9 <= time.monotonic() - started < 6


def test_rows_received_before_the_deadline_are_kept(reader):
    reader(STALLING_READER)
    started = time.monotonic()
    assert _hub.stream_rows("r", None, "s", 5, timeout=1.5) == [{"index": 0}]
    assert time.monotonic() - started < 6


def test_an_unanswered_attempt_pauses_further_attempts(reader):
    reader(HANGING_READER)
    with pytest.raises(_hub.HubUnavailable, match="no rows within"):
        _hub.stream_rows("r", None, "s", 5, timeout=1.0)
    reader(COUNTING_READER)
    started = time.monotonic()
    with pytest.raises(_hub.HubUnavailable, match="not retrying yet"):
        _hub.stream_rows("r", None, "s", 5, timeout=20)
    assert time.monotonic() - started < 0.5
    _hub._blocked_until = 0.0
    assert len(_hub.stream_rows("r", None, "s", 5, timeout=20)) == 5


def test_a_slow_dataset_does_not_pause_attempts(reader):
    reader(SLOW_READER)  # the Hub answered, only the data is slow
    with pytest.raises(_hub.HubUnavailable, match="no rows within"):
        _hub.stream_rows("r", None, "s", 5, timeout=1.0)
    reader(COUNTING_READER)
    assert len(_hub.stream_rows("r", None, "s", 5, timeout=20)) == 5


def test_offline_mode_skips_the_hub(reader, monkeypatch):
    reader("raise SystemExit('the reader must not run')\n")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    started = time.monotonic()
    with pytest.raises(_hub.HubUnavailable, match="offline mode"):
        _hub.stream_rows("r", None, "s", 5, timeout=20)
    assert time.monotonic() - started < 0.5


def test_reader_failures_are_reported(reader):
    reader(FAILING_READER)
    with pytest.raises(_hub.HubUnavailable, match="org/name: DatasetNotFoundError: no such dataset"):
        _hub.stream_rows("org/name", None, "train", 5, timeout=20)


def test_other_output_of_the_reader_is_ignored(reader):
    reader(NOISY_READER)
    assert _hub.stream_rows("r", None, "s", 5, timeout=20) == [{"index": 7}]


def test_nothing_is_started_when_it_cannot_succeed(reader, monkeypatch):
    reader("raise SystemExit('the reader must not run')\n")
    assert _hub.stream_rows("r", None, "s", 0) == []
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(_hub.HubUnavailable, match="`datasets` package is not available"):
        _hub.stream_rows("r", None, "s", 5)


def test_the_real_reader_is_valid_python_and_streams():
    code = compile(_hub._WORKER, "<hub-reader>", "exec")
    assert "load_dataset" in code.co_names
    assert "streaming=True" in _hub._WORKER and "os._exit(0)" in _hub._WORKER
    assert f'print("{_hub._READY}", flush=True)' in _hub._WORKER


# --------------------------------------------------------------------------- files behind an https address

FILE = "https://files.example.org/owner/repo/data/rows.csv"


def test_an_https_address_is_read_by_the_file_reader(reader, monkeypatch):
    reader("raise SystemExit('the Hub reader must not run')\n")
    monkeypatch.setattr(_hub, "_FILE_WORKER", COUNTING_READER)
    rows = _hub.stream_rows(FILE, "example", "ignored", 3, timeout=20)
    assert [row["index"] for row in rows] == [0, 1, 2]
    assert rows[0]["argv"] == [FILE, "example"]  # the address and the key of the rows; no split
    assert _hub.stream_rows(FILE, None, "train", 1, timeout=20)[0]["argv"] == [FILE, ""]
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)  # files do not need `datasets`
    assert len(_hub.stream_rows(FILE, None, "train", 2, timeout=20)) == 2


def test_only_https_addresses_are_read(reader, monkeypatch):
    monkeypatch.setattr(_hub, "_FILE_WORKER", "raise SystemExit('the reader must not run')\n")
    for address in ("http://files.example.org/rows.csv", "file:///etc/passwd", "ftp://files.example.org/rows.csv"):
        started = time.monotonic()
        with pytest.raises(_hub.HubUnavailable, match="only https addresses are read"):
            _hub.stream_rows(address, None, "train", 5)
        assert time.monotonic() - started < 0.5
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    with pytest.raises(_hub.HubUnavailable, match="offline mode"):
        _hub.stream_rows(FILE, None, "train", 5)


def test_an_unanswered_host_is_paused_on_its_own(reader, monkeypatch):
    reader(COUNTING_READER)
    monkeypatch.setattr(_hub, "_FILE_WORKER", HANGING_READER)
    with pytest.raises(_hub.HubUnavailable, match="no rows within 1s"):
        _hub.stream_rows(FILE, None, "train", 5, timeout=1.0)
    monkeypatch.setattr(_hub, "_FILE_WORKER", COUNTING_READER)
    started = time.monotonic()
    with pytest.raises(_hub.HubUnavailable, match="files.example.org did not answer a moment ago; not retrying yet"):
        _hub.stream_rows(FILE.replace("rows.csv", "other.jsonl"), None, "train", 5, timeout=20)
    assert time.monotonic() - started < 0.5
    assert len(_hub.stream_rows("org/name", None, "train", 5, timeout=20)) == 5  # the Hub is not affected
    assert len(_hub.stream_rows("https://other.example.org/rows.csv", None, "train", 5, timeout=20)) == 5
    assert _hub._file_host("org/name") is None and _hub._file_host(FILE) == "files.example.org"


def test_a_failing_file_reader_is_reported(reader, monkeypatch):
    monkeypatch.setattr(_hub, "_FILE_WORKER", "raise SystemExit('urllib.error.HTTPError: HTTP Error 404: Not Found')\n")
    with pytest.raises(_hub.HubUnavailable, match="rows.csv: urllib.error.HTTPError: HTTP Error 404: Not Found"):
        _hub.stream_rows(FILE, None, "train", 5, timeout=20)


def run_file_reader(address: str, field: str = "") -> subprocess.CompletedProcess:
    """Run the real file reader on its own; it accepts any address, the https rule is the caller's."""
    command = [sys.executable, "-P", "-c", _hub._FILE_WORKER, address, field]
    return subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=60)


def test_the_real_file_reader_parses_csv_json_lines_and_json(tmp_path):
    files = {
        "rows.csv": '\ufeffquestion,answer,label\n"Why, then?","He said ""no"".",1\nSecond \u00e9,,0\n',
        "rows.jsonl": '{"id": 1, "answer": [2.0]}\n\n{"id": 2, "answer": null}\n',
        "rows.json": json.dumps({"license": "x", "example": [{"id": 1}, {"id": 2, "text": "\u0639"}]}),
        "list.json": '[{"id": 7}]',
    }
    for name, content in files.items():
        (tmp_path / name).write_text(content, encoding="utf-8")

    def rows(name: str, field: str = "") -> list:
        result = run_file_reader((tmp_path / name).as_uri(), field)
        lines = result.stdout.splitlines()
        assert result.returncode == 0 and lines[0] == _hub._READY, result.stderr
        return [json.loads(line) for line in lines[1:]]

    assert rows("rows.csv") == [
        {"question": "Why, then?", "answer": 'He said "no".', "label": "1"},
        {"question": "Second \u00e9", "answer": "", "label": "0"},
    ]
    assert rows("rows.jsonl") == [{"id": 1, "answer": [2.0]}, {"id": 2, "answer": None}]
    assert rows("rows.json", "example") == [{"id": 1}, {"id": 2, "text": "\u0639"}]
    assert rows("list.json") == [{"id": 7}]
    missing = run_file_reader((tmp_path / "absent.csv").as_uri())
    assert missing.returncode != 0 and _hub._READY not in missing.stdout and "Error" in missing.stderr
    code = compile(_hub._FILE_WORKER, "<file-reader>", "exec")
    assert "urlopen" in code.co_names and "load_dataset" not in _hub._FILE_WORKER and "os._exit(0)" in _hub._FILE_WORKER
