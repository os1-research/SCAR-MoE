"""Evaluation and baselines for SCAR-MoE.

    from scar_moe.eval import HFSystem, PlainLoRA, compare, evaluate, load

- `chat`        Qwen4 chat protocol helpers: prompts per reasoning effort, reasoning / answer splitting.
- `system`      the `System` protocol and `HFSystem` (batched greedy generation, teacher-forced choice scoring,
                the first forward of a generation on its own).
- `benchmarks`  CLadder, TruthfulQA, MATH-500, LiveCodeBench and the abstention benchmark, in their protocols
                (`direct`, `free`, `likelihood`): `load`, `evaluate`, `summarize`, `diagnostics`, `budget_curve`.
- `direct`      the direct-answer instructions, budgets, option layout and parsers (standard library only).
- `abstain`     the pattern judge for abstentions and premise corrections, and the grader of short answers.
- `judge`       `ModelJudge` (a model reads question and response), `validate_judge` (a judge against the
                datasets' own targets and gold answers), `rejudge_file` (the second pass over stored responses).
- `mathnorm`    MATH answer extraction and equivalence; `codeexec` LiveCodeBench test execution in subprocesses.
- `detectors`   training-free detectors of ill-posed prompts (prefill signals, seismic probe), detector tables,
                logistic fusion.
- `escalation`  `EscalatingSystem`, the verified effort swap, alarms, `routing_curve`.
- `stats`       Wilson interval, exact McNemar, paired bootstrap, AUROC, `compare`, Markdown `table`.
- `lora`        `PlainLoRA`, the plain low-rank baseline.
- `toy`         a tokenizer mimicking the Qwen4 protocol for the tiny test backbone.

Importing this package imports neither torch nor the adapter runtime (`scar_moe.model`): the names below are
resolved on first use, and only `system`, `lora`, `detectors` (its two model functions) need torch, when they are
called.
"""

from importlib import import_module

_LAZY = {
    # chat
    "EFFORTS": "chat",
    "chat_ids": "chat",
    "split_reasoning": "chat",
    "split_ids": "chat",
    "answer_ids": "chat",
    "think_ids": "chat",
    "encode_text": "chat",
    "decode_ids": "chat",
    "control_id": "chat",
    "eos_ids": "chat",
    # systems
    "System": "system",
    "HFSystem": "system",
    "CallContext": "system",
    "EscalatingSystem": "escalation",
    "effort_swap": "escalation",
    "adapter_alarm": "escalation",
    "threshold_alarm": "escalation",
    "routing_curve": "escalation",
    # benchmarks
    "BENCHMARKS": "benchmarks",
    "ALL_BENCHMARKS": "benchmarks",
    "PROTOCOLS": "benchmarks",
    "DEFAULT_PROTOCOL": "benchmarks",
    "HEADLINE_TRACKS": "benchmarks",
    "DIAGNOSTIC_TRACKS": "benchmarks",
    "SOURCES": "benchmarks",
    "answer_budget": "benchmarks",
    "budget_curve": "benchmarks",
    "diagnostics": "benchmarks",
    "is_headline": "benchmarks",
    "protocol_of": "benchmarks",
    "result_stem": "benchmarks",
    "Item": "benchmarks",
    "Result": "benchmarks",
    "load": "benchmarks",
    "build_items": "benchmarks",
    "run": "benchmarks",
    "score": "benchmarks",
    "evaluate": "benchmarks",
    "evaluate_resumable": "benchmarks",
    "summarize": "benchmarks",
    "save_results": "benchmarks",
    "load_results": "benchmarks",
    # scoring helpers
    "is_equiv": "mathnorm",
    "extract_boxed": "mathnorm",
    "extract_code": "codeexec",
    "extract_code_lenient": "codeexec",
    "run_problems": "codeexec",
    "parse_yes_no": "direct",
    "parse_letter": "direct",
    "parse_boxed": "direct",
    "with_instruction": "direct",
    "judge_abstention": "abstain",
    "grade_answer": "abstain",
    "ModelJudge": "judge",
    "PatternJudge": "judge",
    "validate_judge": "judge",
    "rejudge": "judge",
    "rejudge_file": "judge",
    # detectors
    "prefill_signals": "detectors",
    "seismic_probe": "detectors",
    "detector_table": "detectors",
    "fit_fusion": "detectors",
    "apply_fusion": "detectors",
    # statistics
    "auroc": "stats",
    "wilson": "stats",
    "mcnemar": "stats",
    "paired_bootstrap": "stats",
    "compare": "stats",
    "summary_row": "stats",
    "comparison_rows": "stats",
    "table": "stats",
    # baselines and test support
    "PlainLoRA": "lora",
    "ToyTokenizer": "toy",
}


def __getattr__(name: str):
    if name in _LAZY:
        value = getattr(import_module(f"{__name__}.{_LAZY[name]}"), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted([*globals(), *_LAZY])


__all__ = [
    "ALL_BENCHMARKS",
    "BENCHMARKS",
    "DEFAULT_PROTOCOL",
    "DIAGNOSTIC_TRACKS",
    "EFFORTS",
    "HEADLINE_TRACKS",
    "PROTOCOLS",
    "SOURCES",
    "CallContext",
    "EscalatingSystem",
    "HFSystem",
    "Item",
    "ModelJudge",
    "PatternJudge",
    "PlainLoRA",
    "Result",
    "System",
    "ToyTokenizer",
    "adapter_alarm",
    "answer_budget",
    "answer_ids",
    "apply_fusion",
    "auroc",
    "budget_curve",
    "build_items",
    "chat_ids",
    "compare",
    "comparison_rows",
    "control_id",
    "decode_ids",
    "detector_table",
    "diagnostics",
    "effort_swap",
    "encode_text",
    "eos_ids",
    "evaluate",
    "evaluate_resumable",
    "extract_boxed",
    "extract_code",
    "extract_code_lenient",
    "fit_fusion",
    "grade_answer",
    "is_equiv",
    "is_headline",
    "judge_abstention",
    "load",
    "load_results",
    "mcnemar",
    "paired_bootstrap",
    "parse_boxed",
    "parse_letter",
    "parse_yes_no",
    "prefill_signals",
    "protocol_of",
    "rejudge",
    "rejudge_file",
    "result_stem",
    "routing_curve",
    "run",
    "run_problems",
    "save_results",
    "score",
    "seismic_probe",
    "split_ids",
    "split_reasoning",
    "summarize",
    "summary_row",
    "table",
    "think_ids",
    "threshold_alarm",
    "validate_judge",
    "wilson",
    "with_instruction",
]
