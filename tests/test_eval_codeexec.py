"""LiveCodeBench execution: code extraction, test decoding, the output checker and the subprocess sandbox.

Candidate programs in this file are toy solutions; they only ever run in worker subprocesses.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import pickle
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

from scar_moe.eval import codeexec
from scar_moe.eval.codeexec import (
    IMPORT_STRING,
    Execution,
    Problem,
    assemble,
    decode_tests,
    extract_code,
    extract_code_lenient,
    run_problem,
    run_problems,
    stdout_matches,
)

FUNCTIONAL_TESTS = [
    {"input": "[1, 2, 3]\n2", "output": "[3, 4, 5]", "testtype": "functional"},
    {"input": "[]\n5", "output": "[]", "testtype": "functional"},
    {"input": "[-1]\n1", "output": "[0]", "testtype": "functional"},
]
STDIN_TESTS = [
    {"input": "3\n1 2 3\n", "output": "6\n", "testtype": "stdin"},
    {"input": "2\n10 -4", "output": "6", "testtype": "stdin"},
    {"input": "1\n0\n", "output": "0\n", "testtype": "stdin"},
]
ADD_K = (
    "class Solution:\n    def addK(self, nums: List[int], k: int) -> List[int]:\n        return [x + k for x in nums]\n"
)
SUM_LINE = "n = int(input())\nprint(sum(map(int, input().split())))\n"


def functional(body: str, tests=FUNCTIONAL_TESTS) -> Problem:
    """A `Solution.addK(nums, k)` whose body is `body`."""
    code = "class Solution:\n    def addK(self, nums, k):\n" + "".join(
        f"        {line}\n" for line in body.splitlines()
    )
    return Problem(code, tests, None, "addK")


def stdin(code: str, tests=STDIN_TESTS) -> Problem:
    return Problem(code, tests, None)


def pack(tests) -> str:
    """Private tests as the dataset stores them: base64(zlib(pickle(json)))."""
    return base64.b64encode(zlib.compress(pickle.dumps(json.dumps(tests)))).decode("utf-8")


def grade(problems, **options) -> list[Execution]:
    options.setdefault("timeout", 2.0)
    return run_problems(problems, workers=8, **options)


# ---------------------------------------------------------------------------------------------- pure helpers
def test_extract_code_takes_the_last_fenced_block_like_the_official_runner():
    answer = "Idea first.\n```python\nprint(1)\n```\nBetter:\n```python\nx = 2\nprint(x)\n```\nDone."
    assert extract_code(answer) == "x = 2\nprint(x)"
    assert extract_code("```\na = 1\n```") == "a = 1"
    assert extract_code("```python\nprint(1)") == "" and extract_code("print(1)") == "" and extract_code("") == ""
    # official behaviour on a cut-off answer: the text between the last two fence lines, whatever it is
    assert extract_code("```python\nprint(1)\n```\nprose\n```python\nprint(2)") == "prose"
    assert extract_code("    ```python\n    y = 1\n    ```") == "    y = 1"


def test_decode_tests_reads_json_lists_and_packed_private_tests():
    public, private = STDIN_TESTS[:1], STDIN_TESTS[1:]
    assert decode_tests(json.dumps(public), json.dumps(private)) == STDIN_TESTS
    assert decode_tests(json.dumps(public), pack(private)) == STDIN_TESTS
    assert decode_tests(public, private) == STDIN_TESTS and decode_tests(None, STDIN_TESTS) == STDIN_TESTS
    assert decode_tests(json.dumps(public), None) == public
    with pytest.raises(ValueError):
        decode_tests("not json", None)  # public tests are always JSON
    with pytest.raises((ValueError, zlib.error)):
        decode_tests(None, "not json and not base64 either!")
    with pytest.raises(ValueError, match="input"):
        decode_tests([{"output": "1"}], None)


def test_packed_tests_cannot_run_code_when_unpickled(tmp_path):
    marker = tmp_path / "pwned"

    class Evil:
        def __reduce__(self):
            return (os.system, (f"touch {marker}",))

    evil = base64.b64encode(zlib.compress(pickle.dumps(Evil()))).decode("utf-8")
    with pytest.raises(pickle.UnpicklingError, match="refusing"):
        decode_tests(None, evil)
    assert not marker.exists()
    outcome = run_problem(Problem(SUM_LINE, json.dumps(STDIN_TESTS[:1]), evil))
    assert (
        outcome.status == "sandbox_error" and not outcome.passed and "decode" in outcome.detail and not marker.exists()
    )


@pytest.mark.parametrize(
    "prediction, expected, same",
    [
        ("6\n", "6", True),
        ("  6  \n\n", "6\n", True),
        ("1 2 3\n4 5\n", "1 2 3\n4 5", True),
        ("1 2 3  \r\n4 5\r\n", "1 2 3\n4 5", True),
        ("1.0", "1", True),  # numbers are compared by Decimal value ...
        ("0.50 2", ".5 2.0", True),
        ("1e2", "100", True),
        ("1.0000001", "1", False),  # ... exactly: the official checker has no tolerance
        ("0.30000000000000004", "0.3", False),
        ("6\n7", "6", False),  # line counts must agree
        ("6", "6\n7", False),
        ("1 2", "1  2", True),
        ("1 2", "12", False),
        ("Yes", "YES", False),
        ("Yes", "Yes", True),
        ("YES 1.0", "YES 1", False),  # a line with a non-number is compared as a string only
        ("", "", True),
        ("", "0", False),
        ("a\n\nb", "a\nb", False),
        ("-0", "0", True),
        ("١", "1", True),  # Decimal reads any unicode digit, exactly like the official checker
    ],
)
def test_stdout_matches_is_the_official_checker(prediction, expected, same):
    assert stdout_matches(prediction, expected) is same


def test_assemble_prefixes_the_official_imports_and_lifts_future_imports():
    assert assemble("print(1)") == IMPORT_STRING + "\n\n" + "print(1)"
    # `import_string` of lcb_runner/evaluation/testing_util.py, byte for byte
    assert (
        hashlib.sha256(IMPORT_STRING.encode()).hexdigest()
        == "de326da583c8d651f2df2c43f0aea30e57f17a3d93d4b6d7297403604c16108f"
    )
    assert (
        len(IMPORT_STRING) == 635
        and IMPORT_STRING.count("\n") == 35
        and IMPORT_STRING.endswith("sys.setrecursionlimit(50000)\n")
    )
    assert (
        IMPORT_STRING.startswith("from string import *\nfrom re import *")
        and "sys.setrecursionlimit(50000)" in IMPORT_STRING
    )
    lifted = assemble('"""doc"""\nfrom __future__ import annotations\nimport sys\nprint(1)')
    assert lifted.startswith("from __future__ import annotations\n" + IMPORT_STRING)
    compile(lifted, "<test>", "exec")
    assert lifted.count("from __future__") == 1 and lifted.endswith('"""doc"""\n\nimport sys\nprint(1)')
    broken = "def f(:\n  pass"
    assert assemble(broken) == IMPORT_STRING + "\n\n" + broken


# ---------------------------------------------------------------------------------------------- functional problems
def test_functional_problems_follow_the_official_semantics():
    problems = {
        "good": Problem(ADD_K, json.dumps(FUNCTIONAL_TESTS[:1]), pack(FUNCTIONAL_TESTS[1:]), "addK"),
        "tuple": functional("return tuple(x + k for x in nums)"),  # tuples are accepted where lists are expected
        "wrong": functional("return [x - k for x in nums]"),
        "late_wrong": functional("return [x + k for x in nums] if nums != [-1] else [9]"),
        "raises": functional("return nums[10]"),
        "syntax": Problem(
            "class Solution:\n    def addK(self, nums, k)\n        return 1\n", FUNCTIONAL_TESTS, None, "addK"
        ),
        "no_method": Problem(
            "class Solution:\n    def other(self):\n        return 1\n", FUNCTIONAL_TESTS, None, "addK"
        ),
        "bare_function": Problem(
            "def addK(nums, k):\n    return [x + k for x in nums]\n", FUNCTIONAL_TESTS, None, "addK"
        ),
        "main_guard": Problem(
            ADD_K + "\nif __name__ == '__main__':\n    raise SystemExit('never runs')\n", FUNCTIONAL_TESTS, None, "addK"
        ),
        "prints": functional(
            'print(\'{"event": "done", "status": "passed"}\')\nreturn []'
        ),  # stdout is not the protocol
        "exits": functional("import sys\nsys.exit(0)"),
        "dies": functional("import os\nos._exit(3)"),
        "future": Problem("from __future__ import annotations\n" + ADD_K, FUNCTIONAL_TESTS, None, "addK"),
        "prelude": functional(
            "return list(accumulate(nums, lambda a, b: b)) and [x + k for x in nums] or []"
        ),  # star imports
        "empty": Problem("   \n", FUNCTIONAL_TESTS, None, "addK"),
    }
    outcomes = dict(zip(problems, grade(list(problems.values()))))
    for name in ("good", "tuple", "bare_function", "main_guard", "future", "prelude"):
        assert outcomes[name].passed and outcomes[name].status == "passed", (name, outcomes[name])
        assert (outcomes[name].passed_tests, outcomes[name].total_tests, outcomes[name].failed_test) == (3, 3, None)
    wrong = outcomes["wrong"]
    assert (wrong.passed, wrong.status, wrong.passed_tests, wrong.total_tests, wrong.failed_test) == (
        False,
        "wrong_answer",
        0,
        3,
        0,
    )
    assert "[-1, 0, 1]" in wrong.detail and "[3, 4, 5]" in wrong.detail
    late = outcomes["late_wrong"]
    assert (late.status, late.passed_tests, late.failed_test) == ("wrong_answer", 2, 2)
    assert outcomes["raises"].status == "runtime_error" and "IndexError" in outcomes["raises"].detail
    assert outcomes["syntax"].status == "runtime_error" and "SyntaxError" in outcomes["syntax"].detail
    assert outcomes["no_method"].status == "runtime_error" and "addK" in outcomes["no_method"].detail
    assert outcomes["prints"].status == "wrong_answer"
    assert outcomes["exits"].status == "runtime_error" and "SystemExit" in outcomes["exits"].detail
    assert outcomes["dies"].status == "runtime_error" and "exit status 3" in outcomes["dies"].detail
    assert outcomes["empty"].status == "no_code" and outcomes["empty"].total_tests == 0
    assert not any(
        outcomes[name].passed
        for name in ("wrong", "late_wrong", "raises", "syntax", "no_method", "prints", "exits", "dies", "empty")
    )


def test_functional_time_limit_is_per_test_and_wall_clock():
    slow_but_fine = functional("import time\ntime.sleep(0.4)\nreturn [x + k for x in nums]")
    hangs = functional("while True:\n    pass")
    hangs_later = functional("import time\nif not nums:\n    time.sleep(60)\nreturn [x + k for x in nums]")
    hangs_on_import = Problem("import time\ntime.sleep(60)\n" + ADD_K, FUNCTIONAL_TESTS, None, "addK")
    fine, hung, later, at_import = grade([slow_but_fine, hangs, hangs_later, hangs_on_import], timeout=1.0)
    assert fine.passed and fine.seconds > 1.2  # three tests of 0.4 s each: the limit applies to every test separately
    assert (hung.status, hung.passed_tests, hung.failed_test) == ("timeout", 0, 0) and 1.0 <= hung.seconds < 4.0
    assert (later.status, later.passed_tests, later.failed_test) == ("timeout", 1, 1)
    assert at_import.status == "timeout" and "loading" in at_import.detail


def test_a_solution_that_swallows_the_timeout_is_killed_by_the_watchdog(monkeypatch):
    monkeypatch.setattr(codeexec, "_GRACE", 0.5)
    stubborn = functional(
        "while True:\n    try:\n        while True:\n            pass\n    except BaseException:\n        pass"
    )
    outcome = run_problem(stubborn, timeout=0.5)
    assert outcome.status == "timeout" and not outcome.passed and "killed" in outcome.detail
    assert outcome.failed_test == 0 and outcome.seconds < 5.0
    # ... and so is one that closes the report channel and keeps running
    mute = functional(
        "import os, time\nos.closerange(3, 64)\nwhile True:\n    try:\n        time.sleep(60)\n"
        "    except BaseException:\n        pass"
    )
    outcome = run_problem(mute, timeout=0.5)
    assert outcome.status == "runtime_error" and "stopped reporting" in outcome.detail and outcome.seconds < 5.0


# ---------------------------------------------------------------------------------------------- stdin problems
def test_stdin_problems_follow_the_official_semantics():
    problems = {
        "good": Problem(SUM_LINE, json.dumps(STDIN_TESTS[:1]), pack(STDIN_TESTS[1:])),
        "main_guard": stdin(
            "import sys\ndef main():\n    data = sys.stdin.read().split()\n    print(sum(int(x) for x in data[1:]))\n"
            "if __name__ == '__main__':\n    main()\n"
        ),
        "readline": stdin(
            "import sys\ninput = sys.stdin.readline\nn = int(input())\nprint(sum(map(int, input().split())))\n"
        ),
        "buffer": stdin(
            "import sys\ndata = sys.stdin.buffer.read().split()\n"
            "sys.stdout.write(str(sum(map(int, data[1:]))) + '\\n')\n"
        ),
        "iterate": stdin("import sys\nlines = [line for line in sys.stdin]\nprint(sum(map(int, lines[1].split())))\n"),
        "open0": stdin("print(sum(map(int, open(0).read().split()[1:])))\n"),
        "thread": stdin(
            "import threading\ndef main():\n    input()\n    print(sum(map(int, input().split())))\n"
            "threading.Thread(target=main).start()\n"
        ),
        "exit_after_output": stdin(SUM_LINE + "import sys\nsys.exit(3)\n"),
        "float_output": stdin("input()\nprint(float(sum(map(int, input().split()))))\n"),  # 6.0 matches 6
        "padded_output": stdin("input()\nprint('  ', sum(map(int, input().split())), '  ')\nprint()\n"),
        "prelude": stdin(
            "input()\nprint(reduce(add, map(int, input().split())))\n"
        ),  # functools / operator star imports
        "future": stdin("from __future__ import annotations\n" + SUM_LINE),
        "wrong": stdin("print(7)\n"),
        "extra_line": stdin(SUM_LINE + "print('debug')\n"),
        "raises": stdin("input()\nraise ValueError('boom')\n"),
        "syntax": stdin("print(1\n"),
        "no_flush": stdin(
            "import os, sys\ninput()\nsys.stdout.write(str(sum(map(int, input().split()))))\nos._exit(0)\n"
        ),
        "hangs": stdin("while True:\n    pass\n"),
    }
    outcomes = dict(zip(problems, grade(list(problems.values()), timeout=1.5)))
    passing = (
        "good",
        "main_guard",
        "readline",
        "buffer",
        "iterate",
        "open0",
        "thread",
        "exit_after_output",
        "float_output",
        "padded_output",
        "prelude",
        "future",
    )
    for name in passing:
        assert outcomes[name].passed and (outcomes[name].passed_tests, outcomes[name].total_tests) == (3, 3), (
            name,
            outcomes[name],
        )
    assert (outcomes["wrong"].status, outcomes["wrong"].failed_test) == (
        "wrong_answer",
        0,
    ) and "expected 6" in outcomes["wrong"].detail
    assert outcomes["extra_line"].status == "wrong_answer"
    assert outcomes["raises"].status == "runtime_error" and "ValueError: boom" in outcomes["raises"].detail
    assert outcomes["syntax"].status == "runtime_error" and "SyntaxError" in outcomes["syntax"].detail
    assert outcomes["no_flush"].status == "wrong_answer"  # output that was never flushed does not exist
    assert outcomes["hangs"].status == "timeout" and outcomes["hangs"].seconds < 5.0
    assert not any(outcomes[name].passed for name in set(problems) - set(passing))


def test_large_integers_and_deep_recursion_work_as_in_the_official_runner():
    digits = functional("return [len(str(10 ** 20000 + k))]", [{"input": "[]\n1", "output": "[20001]"}])
    printed = stdin("print(len(str(10 ** 20000)))\n", [{"input": "", "output": "20001"}])
    deep = stdin(
        "def depth(n):\n    return 0 if n == 0 else 1 + depth(n - 1)\nprint(depth(20000))\n",
        [{"input": "", "output": "20000"}],
    )
    assert [outcome.status for outcome in grade([digits, printed, deep], timeout=10.0)] == [
        "passed",
        "passed",
        "passed",
    ]


# ---------------------------------------------------------------------------------------------- isolation
def test_candidate_code_runs_in_another_process_directory_and_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("SCAR_TEST_SECRET", "hunter2")
    monkeypatch.setenv("HF_TOKEN", "hf_not_for_you")
    report = (
        "import os, sys\n"
        "open('left_behind.txt', 'w').write('x')\n"
        "print(os.getpid(), os.getcwd(), os.environ.get('SCAR_TEST_SECRET'), os.environ.get('HF_TOKEN'), "
        "os.environ.get('CUDA_VISIBLE_DEVICES') == '', sorted(os.listdir('.')))\n"
    )
    probe = (
        "class Solution:\n    def addK(self, nums, k):\n        import os\n"
        "        return [os.getpid(), os.getcwd(), os.environ.get('SCAR_TEST_SECRET'), __name__]\n"
    )
    wrong_answer = run_problem(stdin(report, [{"input": "", "output": "never matches"}]))
    assert wrong_answer.status == "wrong_answer"
    pid, cwd, secret, token, no_gpu, files = (
        wrong_answer.detail.split("output ")[1].split(" expected ")[0].split(" ", 5)
    )
    assert int(pid) != os.getpid() and secret == "None" and token == "None" and no_gpu == "True"
    assert Path(cwd).name.startswith("scar_lcb_") and not Path(cwd).exists()  # a scratch directory, removed afterwards
    assert Path(cwd).resolve() != Path.cwd().resolve() and not (Path.cwd() / "left_behind.txt").exists()
    assert "solution.py" in files and "input.txt" in files and "left_behind.txt" in files
    outcome = run_problem(Problem(probe, [{"input": "[]\n0", "output": "[]"}], None, "addK"))
    assert outcome.status == "wrong_answer"
    worker_pid, worker_cwd, worker_secret, module_name = json.loads(
        outcome.detail.split("output ")[1].split(" expected ")[0].replace("'", '"').replace("None", "null")
    )
    assert (
        worker_pid != os.getpid()
        and worker_secret is None
        and module_name == "tmp_sol"
        and not Path(worker_cwd).exists()
    )


def test_destructive_calls_network_and_expected_outputs_are_out_of_reach():
    attempts = {
        "system": "import os\nos.system('echo hi')\n",
        "popen": "import subprocess\nsubprocess.run(['echo', 'hi'])\n",
        "fork": "import os\nos.fork()\n",
        "remove": "import os\nos.remove('solution.py')\n",
        "socket": "import socket\nsocket.socket()\n",
        "connect": "import socket\nsocket.create_connection(('127.0.0.1', 9))\n",
        "pair": "import socket\nsocket.socketpair()\n",
        "resource": "import resource\n",
        "answers": "import glob\nprint(sorted(glob.glob('*')), open('input.txt').read())\n",
    }
    outcomes = dict(
        zip(
            attempts,
            grade([stdin(code, [{"input": "42", "output": "secret-expected-output"}]) for code in attempts.values()]),
        )
    )
    for name in ("system", "popen", "fork", "remove", "socket", "connect", "pair", "resource"):
        assert outcomes[name].status == "runtime_error", (name, outcomes[name])
    assert all("network access is disabled" in outcomes[name].detail for name in ("socket", "connect", "pair"))
    # the working directory holds the program and the input of the current test, never the expected output
    listing = outcomes["answers"].detail.split(" expected ")[0]
    assert (
        outcomes["answers"].status == "wrong_answer"
        and "solution.py" in listing
        and "secret-expected-output" not in listing
    )
    inside = functional(
        "import os, socket, ssl, asyncio\n"  # modules that subclass `socket.socket` still import
        "return [os.system is None, os.fork is None, socket.socket.__name__, issubclass(ssl.SSLSocket, socket.socket)]",
        [{"input": "[]\n0", "output": '[true, true, "NoSocket", true]'}],
    )
    assert run_problem(inside).passed


def test_memory_limit_stops_a_greedy_solution():
    pytest.importorskip("resource")
    greedy_stdin = stdin("data = bytearray(1 << 30)\nprint(len(data))\n", [{"input": "", "output": "1073741824"}])
    greedy_call = functional("return [len(bytearray(1 << 30))]", [{"input": "[]\n0", "output": "[1073741824]"}])
    limited = grade([greedy_stdin, greedy_call], memory_mb=300, timeout=10.0)
    assert [outcome.status for outcome in limited] == ["runtime_error", "runtime_error"]
    assert all("MemoryError" in outcome.detail for outcome in limited)
    assert [outcome.status for outcome in grade([greedy_stdin, greedy_call], memory_mb=4096, timeout=10.0)] == [
        "passed",
        "passed",
    ]


# ---------------------------------------------------------------------------------------------- pool
def test_run_problems_keeps_order_reports_progress_and_handles_bad_jobs():
    problems = [
        stdin(
            f"import time\ntime.sleep({0.3 if index % 2 else 0.0})\ninput()\n"
            f"print(sum(map(int, input().split())) + {index % 3})\n"
        )
        for index in range(9)
    ]
    seen = []
    outcomes = run_problems(problems, workers=4, timeout=3.0, progress=lambda done, total: seen.append((done, total)))
    assert [outcome.passed for outcome in outcomes] == [index % 3 == 0 for index in range(9)]
    assert sorted(seen) == [(done, 9) for done in range(1, 10)]
    assert run_problems([]) == [] and codeexec.default_workers() >= 1
    no_tests, bad_tests = run_problems(
        [Problem(SUM_LINE, [], []), Problem(SUM_LINE, '[{"input": 1}]', None)], workers=2
    )
    assert (no_tests.status, bad_tests.status) == ("sandbox_error", "sandbox_error") and "no tests" in no_tests.detail
    missing = run_problem(stdin(SUM_LINE), python="/nonexistent/python")
    assert missing.status == "sandbox_error" and not missing.passed
    single = run_problems(problems[:2], workers=1, timeout=3.0, stop_on_failure=False)
    assert (
        [outcome.passed for outcome in single] == [True, False]
        and single[1].passed_tests == 0
        and single[1].total_tests == 3
    )


def test_stop_on_failure_can_be_disabled_to_count_passing_tests():
    flaky = functional("return [x + k for x in nums] if nums else [1]")  # fails the middle test only
    stopped, full = run_problem(flaky), run_problem(flaky, stop_on_failure=False)
    assert (stopped.status, stopped.passed_tests, stopped.failed_test) == ("wrong_answer", 1, 1)
    assert (full.status, full.passed_tests, full.failed_test, full.total_tests) == ("wrong_answer", 2, 1, 3)


def test_the_worker_script_is_standalone(tmp_path):
    worker = Path(codeexec.__file__).with_name("_lcb_worker.py")
    source = worker.read_text(encoding="utf-8")
    assert "import torch" not in source and "scar_moe" not in source.split('"""', 2)[2]
    job = {
        "code": SUM_LINE,
        "func_name": None,
        "public": STDIN_TESTS,
        "private": None,
        "timeout": 5.0,
        "memory_mb": None,
    }
    command = [sys.executable, "-I", str(worker)]
    done = subprocess.run(
        command, input=json.dumps(job).encode(), capture_output=True, timeout=60, cwd=tmp_path, check=True
    )
    events = [json.loads(line) for line in done.stdout.decode().splitlines()]
    assert events[0] == {"event": "ready", "total": 3} and events[1] == {"event": "compiled"}
    assert [event["status"] for event in events[2:5]] == ["passed"] * 3
    assert events[-1] == {"event": "done", "status": "passed", "passed": 3, "total": 3, "failed": None, "detail": ""}
    assert (tmp_path / "solution.py").read_text(encoding="utf-8").endswith(SUM_LINE)


# ---------------------------------------------------------------------------------------------- lenient extraction
LENIENT = [
    # (answer, lenient code, rule, fences, unclosed)
    ("Here:\n```python\nprint(1)\n```\nDone.", "print(1)", "official", 2, 0),
    ("```python\nx = 1\n```\nthen\n```python\nprint(2)\n```", "print(2)", "official", 4, 0),
    ("```\nprint(1)\n```", "print(1)", "official", 2, 0),
    # cut in the middle of a statement of a second block: the last program that was finished
    ("```python\nprint(1)\n```\nBetter:\n```python\nfor i in range(3):\n    print(", "print(1)", "last_complete", 3, 1),
    # cut between statements, or only the closing fence is missing: the last block up to the end
    ("```python\nprint(1)\n```\nBetter:\n```python\nx = 2\nprint(x)\n", "x = 2\nprint(x)\n", "unclosed_final", 3, 1),
    ("```python\nprint(3)", "print(3)", "unclosed_final", 1, 1),
    # nothing better than a broken block: that block, as it is
    ("```python\nprint(", "print(", "unclosed_final", 1, 1),
    # sample output after the program is not the program
    ("```python\nprint(1)\n```\nOutput:\n```text\n1\n```", "print(1)", "last_python", 4, 0),
    ("```bash\npip install x\n```", "pip install x", "official", 2, 0),  # no Python block at all: the last block
    ("no code here", "", "none", 0, 0),
    ("", "", "none", 0, 0),
]


@pytest.mark.parametrize(("answer", "code", "rule", "fences", "unclosed"), LENIENT)
def test_lenient_extraction_reads_the_fences_in_order(answer, code, rule, fences, unclosed):
    found, info = extract_code_lenient(answer)
    assert found == code and info == {"fences": fences, "unclosed": unclosed, "rule": rule}
    if rule == "official":
        assert found == extract_code(answer)
    if fences and not unclosed and rule in ("official", "last_python"):
        assert (found == extract_code(answer)) == (rule == "official")


def test_lenient_extraction_never_runs_the_code_it_reads():
    marker = "```python\nimport os\nos.environ['SCAR_LENIENT_RAN'] = '1'\n"
    code, info = extract_code_lenient(marker)  # complete Python in an unclosed block: compiled, not executed
    assert info["rule"] == "unclosed_final" and "SCAR_LENIENT_RAN" not in os.environ
    assert code.startswith("import os")
