"""Data layer of SCAR-MoE: synthetic and Hub-backed datasets for the four training stages.

- atlas cartography   `corpora`:  calibration shards per cognitive domain.
- organ training  `forge`:    counterfactual triplets for the falsification organ.
- relay alignment `traces`:   (question, trace, answer) triples for latent distillation.
- brake calibration  `illposed`: matched well-posed / ill-posed prompts for the epistemic brake.
- `batching`: tokenizer-agnostic tensors for all of the above.

Phases 2 and 3 add `brake_hub` (well-posed / ill-posed prompts from public datasets, with datasets
held out for calibration and for evaluation), `distill_pool` (the distillation pool: direct questions
with exact graders and free prompts, `grade`, `gold_answer`) and `causal` (the gold-supervised task of
the causal organ). `_benchmarks` and `_reserved` hold the digests that keep the items of the evaluation
benchmarks out of all of them, the questions of the brake's datasets out of the distillation pool, and
near copies of held-out questions out of the brake's training and calibration data.

Importing this package loads neither `torch` nor `datasets`; they are imported where needed. The
wording and the parsers of direct answers and the execution of programs belong to `scar_moe.eval`
(`direct`, `codeexec`, both without torch); `distill_pool` imports them when a record is built or graded.
"""

from ._hub import HubUnavailable
from .batching import (
    TripletBatch,
    encode_prompt_completion,
    encode_texts,
    iter_batches,
    triplet_batches,
)
from .brake_hub import build_brake_pairs, read_brake_jsonl, write_brake_jsonl
from .causal import load_causal_prompts
from .corpora import (
    DOMAINS,
    CorpusUnavailable,
    domain_shards,
    hub_candidates,
    load_domain_texts,
)
from .distill_pool import build_pool, gold_answer, grade
from .forge import DOMAINS as TRIPLET_DOMAINS
from .forge import (
    InvalidTriplet,
    Triplet,
    generate_triplets,
    is_valid,
    iter_triplets,
    read_jsonl,
    validate,
    write_jsonl,
)
from .illposed import BrakeExample, generate_brake_examples, generate_brake_pairs
from .traces import TraceExample, generate_traces

__all__ = [
    "DOMAINS",
    "TRIPLET_DOMAINS",
    "BrakeExample",
    "CorpusUnavailable",
    "HubUnavailable",
    "InvalidTriplet",
    "TraceExample",
    "Triplet",
    "TripletBatch",
    "build_brake_pairs",
    "build_pool",
    "domain_shards",
    "encode_prompt_completion",
    "encode_texts",
    "generate_brake_examples",
    "generate_brake_pairs",
    "generate_traces",
    "generate_triplets",
    "gold_answer",
    "grade",
    "hub_candidates",
    "is_valid",
    "iter_batches",
    "iter_triplets",
    "load_causal_prompts",
    "load_domain_texts",
    "read_brake_jsonl",
    "read_jsonl",
    "triplet_batches",
    "validate",
    "write_brake_jsonl",
    "write_jsonl",
]
