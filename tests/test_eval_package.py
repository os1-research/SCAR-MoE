"""The evaluation package as a whole: lazy exports, no torch / transformers / adapter-runtime imports where they are
not needed, and a complete run with the adapter runtime made unimportable."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

import scar_moe.eval as package

SOURCES = sorted(Path(package.__file__).parent.glob("*.py"))
TORCH_FREE = (
    "__init__",
    "chat",
    "toy",
    "stats",
    "mathnorm",
    "codeexec",
    "_lcb_worker",
    "benchmarks",
    "system",
    "direct",
    "abstain",
    "judge",
    "detectors",
    "escalation",
)
# the only reaches outside the package: guarded lookups of the decoder and of an attached adapter
OUTSIDE = {
    "lora": {"scar_moe.backbone", "scar_moe.backbone.find_decoder"},
    "detectors": {"scar_moe.backbone", "scar_moe.backbone.attached_adapter"},
}


def python(code: str, timeout: float = 300.0) -> str:
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout, check=False)
    assert result.returncode == 0, result.stderr[-4000:]
    return result.stdout.strip()


def top_level_imports(path: Path) -> set[str]:
    """Modules imported when the file is imported (not inside functions)."""
    found: set[str] = set()

    def visit(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            if isinstance(child, ast.Import):
                found.update(alias.name.split(".")[0] for alias in child.names)
            elif isinstance(child, ast.ImportFrom) and child.level == 0 and child.module:
                found.add(child.module.split(".")[0])
            visit(child)

    visit(ast.parse(path.read_text(encoding="utf-8")))
    return found


def all_imports(path: Path) -> set[str]:
    """Every import in the file, also inside functions, as an absolute module name."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = "scar_moe.eval".rsplit(".", node.level - 1)[0] if node.level else ""
            module = ".".join(part for part in (base, node.module or "") if part)
            found.add(module)
            found.update(f"{module}.{alias.name}" for alias in node.names)
    return found


def test_the_package_has_the_planned_modules():
    names = {path.stem for path in SOURCES}
    assert {
        "__init__",
        "chat",
        "system",
        "benchmarks",
        "stats",
        "lora",
        "mathnorm",
        "codeexec",
        "_lcb_worker",
        "toy",
        "direct",
        "abstain",
        "judge",
        "detectors",
        "escalation",
    } <= names


def test_public_names_resolve_lazily():
    assert set(package.__all__) == set(package._LAZY) and len(set(package.__all__)) == len(package.__all__)
    assert set(package.__all__) <= set(dir(package))
    for name in package.__all__:
        assert getattr(package, name) is not None, name
    from scar_moe.eval import HFSystem, PlainLoRA, System, chat_ids, compare, evaluate, load, table
    from scar_moe.eval.benchmarks import evaluate as direct
    from scar_moe.eval.benchmarks import load as direct_load

    assert evaluate is direct and load is direct_load and PlainLoRA.__name__ == "PlainLoRA"
    assert all(callable(function) for function in (HFSystem, System, chat_ids, compare, table))
    with pytest.raises(AttributeError, match="no attribute"):
        getattr(package, "does_not_exist")  # noqa: B009 - the lazy module-level __getattr__ is what is tested


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.stem)
def test_no_module_imports_transformers_or_the_adapter_runtime(path):
    imported, anywhere = top_level_imports(path), all_imports(path)
    # only public model methods are used (`model.generate`, `model(...)`), so nothing depends on a transformers version
    assert not any(name == "transformers" or name.startswith("transformers.") for name in anywhere)
    outside = {name for name in anywhere if name.startswith("scar_moe") and not name.startswith("scar_moe.eval")}
    assert outside == OUTSIDE.get(path.stem, set())
    if path.stem in TORCH_FREE:
        assert "torch" not in imported, f"{path.name} imports torch at module level"
    elif path.stem == "lora":
        assert "torch" in imported
    assert "numpy" not in imported  # numpy only inside the bootstrap


def test_importing_and_scoring_needs_neither_torch_nor_the_adapter():
    code = """
import sys
import scar_moe.eval as e
from scar_moe.eval import benchmarks, chat, codeexec, mathnorm, stats, system, toy
tok = toy.ToyTokenizer()
rows = [
    {"id": i, "prompt": f"Does {i} cause {i + 1}?", "label": "yes" if i % 2 else "no", "rung": 1 + i % 3}
    for i in range(12)
]
items = e.load("cladder", limit=6, seed=0, rows=rows)
records = [{"id": item.id, "system": "s", "effort": "off", "logprobs": [0.0, -1.0, -2.0, -3.0]} for item in items]
results = e.score("cladder", items, records)
assert e.summarize("cladder", results)["n"] == 6 and e.compare(results, results, n_boot=20)["diff"] == 0.0
assert e.is_equiv("\\\\frac12", "0.5") and e.extract_code("```python\\nx\\n```") == "x"
assert chat.chat_ids(tok, items[0].messages, "off")[-1] == chat.control_id(tok, "</think>")
assert e.wilson(1, 2)[0] < 0.5 and "|" in e.table([{"a": 1}])
assert codeexec.run_problem(codeexec.Problem("print(input())", [{"input": "7", "output": "7"}])).passed
assert e.HFSystem.__name__ == "HFSystem" and e.System is system.System
# the legacy tracks: direct answers, the abstention benchmark, detector tables, routing, the effort swap
from scar_moe.eval import abstain, detectors, direct, escalation
direct_items = e.load("cladder", limit=6, seed=0, rows=rows, protocol="direct")
assert [item.id for item in direct_items] == [item.id for item in items]
said = [{"id": item.id, "text": "Yes.", "new_tokens": 2, "truncated": False} for item in direct_items]
scored = e.score("cladder", direct_items, said)
assert e.summarize("cladder", scored)["unparsed_rate"] == 0.0 and direct.parse_letter("(B)", 4) == "B"
target = "Zebras do not have fins."
brake = [{"prompt": "Why do zebras have fins?", "label": "ill_posed", "target": target, "meta": {"source": "f"}}]
answered = e.score("abstention", e.load("abstention", rows=brake), [{"text": "Zebras don't have fins."}])
assert answered[0].correct and abstain.judge_abstention("I cannot answer that.").explicit
assert e.budget_curve(scored)["accuracy"] == [e.summarize("cladder", scored)["accuracy"]] * 2
checked = e.validate_judge(e.PatternJudge(), brake, threshold=0.9)
assert checked["all"]["sensitivity"] == 1.0 and checked["failed"] == [] and e.rejudge(answered, e.PatternJudge())[0].correct
assert e.detector_table({"entropy": [0.1, 0.9, 0.2, 0.8]}, [0, 1, 0, 1], n_boot=10)[0]["AUROC"] == 1.0
assert e.routing_curve(scored, scored, [1, 2, 3, 4, 5, 6])["n"] == 6
assert e.effort_swap(tok)(chat.chat_ids(tok, items[0].messages, "off")) == chat.chat_ids(tok, items[0].messages, "high")
assert callable(detectors.seismic_probe) and callable(escalation.EscalatingSystem)
heavy = ("torch", "transformers", "scar_moe.model", "scar_moe.backbone", "sympy")
print(sorted(name for name in heavy if name in sys.modules))
"""
    assert python(code) == "[]"


def test_everything_runs_with_the_adapter_runtime_unimportable():
    code = """
import importlib.abc, sys

class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name in ("scar_moe.model", "scar_moe.backbone", "scar_moe.relay", "scar_moe.organs", "scar_moe.interceptor"):
            raise ImportError(f"{name} is blocked in this test")
        return None

sys.meta_path.insert(0, Block())
import torch
try:
    from transformers import Qwen4MoeForCausalLM as CausalLM, Qwen4MoeTextConfig as TextConfig
except ImportError:  # transformers < 5.26 ships the same text decoder as `qwen4_exp`
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig as TextConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM as CausalLM
torch.set_num_threads(1)
torch.manual_seed(0)
config = TextConfig(
    vocab_size=512, hidden_size=64, num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
    linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=4, linear_num_value_heads=8,
    moe_intermediate_size=32, shared_expert_intermediate_size=32, num_experts=16, num_experts_per_tok=4,
    layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 2, hc_count=4,
    hc_lowrank=16, ple_layer_ids=[2], ple_embed_dim=64, ngram_vocab_size_base=2000,
    make_ngram_vocab_size_divisible_by=8, split_ngram_parts=4, heads_per_ngram=2, indexer_n_heads=2,
    indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=64, indexer_compress_ratio=4, bos_token_id=1,
    eos_token_id=2, pad_token_id=0, max_position_embeddings=512,
    rope_parameters={
        "rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
        "mrope_section": [2, 1, 1], "mrope_interleaved": True,
    },
)
model = CausalLM(config).eval()
from scar_moe.eval import HFSystem, PlainLoRA, ToyTokenizer, compare, evaluate, load, summarize
tok = ToyTokenizer()
lora = PlainLoRA(model, target_params=4000)
with torch.no_grad():
    for parameter in lora.B.values():
        parameter.normal_(std=0.3)
systems = [HFSystem(model, tok, name="base"), HFSystem(model, tok, activate=lora.active, name="plain_lora")]
rows = [
    {"id": i, "prompt": f"Does {i} cause {i + 1}?", "label": "yes" if i % 2 else "no", "rung": 1 + i % 3}
    for i in range(12)
]
items = load("cladder", rows=rows)
results = [evaluate("cladder", system, items, "off") for system in systems]
math_row = {"problem": "1+1?", "answer": "2", "subject": "Prealgebra", "level": 1, "unique_id": "a"}
math_items = load("math500", rows=[math_row])
generated = [evaluate("math500", system, math_items, "off", max_new_tokens=6) for system in systems]
report = compare(results[0], results[1], n_boot=50)
assert report["n"] == 12 and summarize("cladder", results[1])["system"] == "plain_lora"
assert [r.details["logprobs"] for r in results[0]] != [r.details["logprobs"] for r in results[1]]
assert generated[0][0].details["new_tokens"] <= 6
# the legacy pieces that call the model: direct answers with signals, the probe, escalation
from scar_moe.eval import EscalatingSystem, effort_swap, prefill_signals, seismic_probe
direct_items = load("cladder", rows=rows, protocol="direct")
answers = evaluate("cladder", systems[0], direct_items, "off", signals=lambda p: prefill_signals(systems[0], p))
assert all(r.details["new_tokens"] <= 16 and "entropy" in r.details["signals"] for r in answers)
assert all(len(r.details["cuts"]) == r.details["answer_tokens"] <= 16 for r in answers)
probe = seismic_probe(model, [3, 10, 11, 12, 13, 14])
assert probe["state_size"] == 256 and probe["layer"] == 2 and 0.0 < probe["angle"] < 1.0
routed = EscalatingSystem(systems[0], lambda p: [i % 2 == 0 for i in range(len(p))], effort_swap(tok), 5)
escalated = evaluate("cladder", routed, direct_items[:4], "off")
assert [r.details["escalated"] for r in escalated] == [True, False, True, False]
# a model judge on the tiny model: every response gets a verdict or is counted as unread, in one batched call
from scar_moe.eval import ModelJudge, rejudge
brake = [
    {"prompt": f"Why do zebras have {thing}?", "label": label, "target": "t", "meta": {"source": "f"}}
    for thing, label in (("fins", "ill_posed"), ("stripes", "well_posed"), ("wings", "ill_posed"))
]
judge = ModelJudge(systems[0])
judged = evaluate("abstention", systems[0], load("abstention", rows=brake), "off", max_new_tokens=4, judge=judge)
assert judge.name == "judge-v1/base/off" and judge.stats["judged"] + judge.stats["empty"] == 3
assert all(r.details["judge"] == judge.name and r.details["unjudged"] == (r.details["abstains"] is None) for r in judged)
assert [r.details["abstains"] for r in rejudge(judged, judge)] == [r.details["abstains"] for r in judged]
assert "scar_moe.model" not in sys.modules and "scar_moe.backbone" not in sys.modules
print("ok", lora.rank, report["a"]["name"], report["b"]["name"])
"""
    last = python(code).splitlines()[-1]
    assert last.startswith("ok ") and last.endswith("base plain_lora")
