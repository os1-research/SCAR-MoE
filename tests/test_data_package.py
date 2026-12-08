"""Package hygiene: light imports, no dependency on the runtime, a complete public API."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

import scar_moe.data as data

PACKAGE = Path(data.__file__).parent
ROOT = PACKAGE.parent.parent
MODULES = sorted(PACKAGE.glob("*.py"))
#: Heavy packages that a module may import, and only inside a function.
LAZY_IMPORTS = {"batching.py": {"torch"}, "causal.py": {"numpy"}}  # numpy: the surface baseline of the organ
#: Modules of `scar_moe.eval` that the distillation pool uses, and only inside a function: the wording and the
#: parsers of direct answers, the comparison of numbers and the execution of programs (none of them needs torch).
EVAL_IMPORTS = {"distill_pool.py": {"scar_moe.eval", "scar_moe.eval.mathnorm"}}

PROBE = """
import importlib, pathlib, sys
import scar_moe.data
for path in sorted(pathlib.Path(scar_moe.data.__file__).parent.glob("*.py")):
    if path.stem != "__init__":
        importlib.import_module(f"scar_moe.data.{path.stem}")
heavy = [name for name in ("torch", "datasets", "numpy", "transformers", "pyarrow") if name in sys.modules]
runtime = sorted(
    name for name in sys.modules
    if name.startswith("scar_moe.") and not name.startswith("scar_moe.data")
)
print(heavy, runtime)
"""

GRADING = """
import sys
from scar_moe.data import distill_pool, gold_answer, grade

code = "def twice(x):\\n    return 2 * x"
records = [
    {"kind": "direct", "check": "label", "gold": "Yes", "labels": ["Yes", "No"]},
    {"kind": "direct", "check": "choice", "gold": "B", "options": 4},
    {"kind": "direct", "check": "number", "gold": "18"},
    {"kind": "direct", "check": "alias", "gold": "Paris|Lutetia"},
    {"kind": "free", "check": "number", "gold": "18"},
    {"kind": "free", "check": "code", "gold": code,
     "tests": {"style": "assert", "setup": "", "cases": ["assert twice(2) == 4"]}},
]
grades = [grade(record, gold_answer(record)) for record in records]
pool = distill_pool.build_pool({"forge": 4}, seed=0, val=0, test=0)
heavy = [name for name in ("torch", "datasets", "numpy", "transformers", "pyarrow", "sympy") if name in sys.modules]
print(grades, len(pool), heavy, sorted(name for name in sys.modules if name.startswith("scar_moe.eval")))
"""


def imported_modules(path: Path) -> list[tuple[str, int, bool]]:
    """`(module, relative level, guarded)` for every import; guarded means inside a function or TYPE_CHECKING."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    guarded_nodes = set()
    for node in ast.walk(tree):
        is_type_checking = isinstance(node, ast.If) and ast.unparse(node.test) == "TYPE_CHECKING"
        if is_type_checking or isinstance(node, ast.FunctionDef):
            guarded_nodes.update(id(child) for child in ast.walk(node))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [(alias.name, 0, id(node) in guarded_nodes) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            found.append((node.module or "", node.level, id(node) in guarded_nodes))
    return found


def test_importing_the_package_loads_no_heavy_dependency_and_no_runtime_module():
    result = subprocess.run(
        [sys.executable, "-c", PROBE], cwd=ROOT, capture_output=True, text=True, timeout=120, check=True
    )
    assert result.stdout.strip() == "[] []"


@pytest.mark.parametrize("path", MODULES, ids=lambda path: path.name)
def test_modules_depend_only_on_the_standard_library_and_each_other(path):
    for module, level, guarded in imported_modules(path):
        if level:
            assert level == 1, f"{path.name} reaches outside scar_moe.data"
            continue
        top = module.split(".")[0]
        if top in LAZY_IMPORTS.get(path.name, ()) or module in EVAL_IMPORTS.get(path.name, ()):
            assert guarded, f"{path.name} must import {module} inside the function that needs it"
            continue
        assert top in sys.stdlib_module_names, f"{path.name} imports {module}"


def test_grading_and_building_need_only_the_light_part_of_the_evaluation_package():
    result = subprocess.run(
        [sys.executable, "-c", GRADING], cwd=ROOT, capture_output=True, text=True, timeout=120, check=True
    )
    used = ["scar_moe.eval", "scar_moe.eval._lcb_worker", "scar_moe.eval.codeexec", "scar_moe.eval.direct",
            "scar_moe.eval.mathnorm"]  # fmt: skip
    assert result.stdout.strip() == f"{[True] * 6} 4 [] {used}"


DIGEST = """
import dataclasses, hashlib, json
from scar_moe import data

items = [
    *data.generate_triplets(120, seed=7),
    *data.generate_triplets(40, seed=7, balanced=False),
    *data.generate_brake_examples(60, seed=7),
    *data.generate_traces(60, seed=7),
]
shards = data.domain_shards(10, seed=7, source="synthetic")
blob = json.dumps([[dataclasses.asdict(item) for item in items], shards], ensure_ascii=False, sort_keys=True)
print(hashlib.sha256(blob.encode("utf-8")).hexdigest())
"""


def test_generation_is_identical_across_processes_and_hash_seeds():
    digests = set()
    for hash_seed in ("0", "4242"):
        result = subprocess.run(
            [sys.executable, "-c", DIGEST],
            cwd=ROOT,
            env={**os.environ, "PYTHONHASHSEED": hash_seed},
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
        digests.add(result.stdout.strip())
    assert len(digests) == 1 and len(digests.pop()) == 64


def test_only_the_hub_reader_loads_datasets():
    for path in MODULES:
        if path.name != "_hub.py":
            assert "load_dataset" not in path.read_text(encoding="utf-8"), path.name
    expected = {"_hub.py", "_benchmarks.py", "brake_hub.py", "causal.py", "distill_pool.py"}
    assert expected <= {path.name for path in MODULES}


def test_public_api_is_complete():
    assert sorted(data.__all__) == sorted(set(data.__all__))
    for name in data.__all__:
        assert getattr(data, name) is not None
    assert data.DOMAINS == ("logic", "code", "science", "chat", "general")
    assert data.TRIPLET_DOMAINS == ("math", "code", "causal", "logic")
    for name in (
        "Triplet", "generate_triplets", "iter_triplets", "validate", "write_jsonl", "read_jsonl",
        "BrakeExample", "generate_brake_examples", "TraceExample", "generate_traces",
        "load_domain_texts", "domain_shards", "encode_texts", "encode_prompt_completion",
        "triplet_batches", "iter_batches",
        "build_brake_pairs", "read_brake_jsonl", "write_brake_jsonl", "load_causal_prompts",
        "build_pool", "grade", "gold_answer",
    ):  # fmt: skip
        assert name in data.__all__
