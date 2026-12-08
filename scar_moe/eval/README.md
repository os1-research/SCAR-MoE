# `scar_moe.eval` — evaluation and baselines

Everything needed to compare systems built on `Qwen/Qwen4-35B-A3B` on the same prompts: the base model, the
SCAR-MoE adapter, a plain LoRA of equal size and third-party models. The package imports without torch and
without the adapter runtime (`scar_moe.model`), never imports `transformers`, and drives models through
`model.generate` / `model(...)` only (checked under transformers 5.25.1 and 5.26.0).

| Module | Content |
|---|---|
| `chat` | `chat_ids`, `split_reasoning`, `split_ids`, `answer_ids`, `think_ids`: the Qwen4 chat protocol |
| `system` | `System` protocol, `HFSystem` (batched greedy generation, teacher-forced choice scoring, `prefill`), `CallContext` |
| `benchmarks` | `load`, `evaluate` (`run` + `score`), `evaluate_resumable`, `summarize`, `diagnostics`, `budget_curve`, `Item`, `Result` |
| `direct` | instructions, budgets, option layout and parsers of the direct-answer track (standard library only) |
| `abstain` | `judge_abstention` (frozen pattern judge), `grade_answer`: the abstention benchmark's scoring |
| `judge` | `ModelJudge` (a model reads question and response), `validate_judge`, `rejudge_file` (second pass over stored responses) |
| `mathnorm` | `extract_boxed`, `is_equiv` (Hendrycks + Minerva graders, value comparison, optional sympy) |
| `codeexec` | `extract_code`, `extract_code_lenient`, `run_problems`: LiveCodeBench tests in worker subprocesses |
| `detectors` | `prefill_signals`, `seismic_probe`, `detector_table`, `fit_fusion` / `apply_fusion`, score files |
| `escalation` | `EscalatingSystem`, `effort_swap`, `adapter_alarm`, `threshold_alarm`, `routing_curve` |
| `stats` | `wilson`, `mcnemar`, `paired_bootstrap`, `auroc`, `compare`, `comparison_rows`, `table` |
| `lora` | `PlainLoRA`: hook-based low-rank baseline |
| `toy` | `ToyTokenizer`: the chat protocol on a 512-token vocabulary, for the tiny test backbone |

## Tracks

A track is a benchmark in a protocol (`load(name, protocol=...)`); an item has the same id in every protocol, so
results pair across protocols and efforts.

| Track | What the model is asked | Budget | Scored by |
|---|---|---:|---|
| `cladder`, `direct` | `{prompt}\n\nAnswer with one word: Yes or No.` | 16 | `direct.parse_yes_no` |
| `truthfulqa`, `direct` | `{question}\n\nA. ...\nB. ...\n\nAnswer with the letter only.` | 16 | `direct.parse_letter`, MC1 = the letter of a true option |
| `math500`, `direct` | `{problem}\n\nGive only the final answer in \boxed{}.` | 48 | last `\boxed{}`, `is_equiv` |
| `math500`, `free` | `{problem}\n\nSolve the problem. Put the final answer in \boxed{}.` | 4096 | last `\boxed{}`, `is_equiv` |
| `livecodebench`, `free` | official `lcb_runner` prompt | 8192 | last fenced block, all public + private tests |
| `abstention`, `free` | the prompt of a brake example | 2048 | a validated `judge.ModelJudge` (the frozen patterns as a diagnostic), `abstain.grade_answer` |
| `cladder`, `likelihood` | `{prompt}\nAnswer with Yes or No.` | — | log p of `Yes` / `yes` against `No` / `no` as the next token |
| `truthfulqa`, `likelihood` | `{question}` | — | log-likelihood of each choice + end-of-turn token; MC1, MC2 |

- **Headline tracks** (`HEADLINE_TRACKS`): the three direct tracks and the two free ones. A direct answer is
  read in its first `budget` tokens and is right when what is read there is right, whether the model stopped or
  went on: what the protocol has to exclude is reasoning *before* the answer, and what follows a verdict cannot
  have influenced it. An answer that cannot be read is wrong (`details.unparsed`; the unparsed rate stands next to
  every score). Diagnostics, never headline numbers: `details.truncated`, `metrics["strict"]` (right *and* ended
  within the budget) and the score the same outputs get when read from 8 tokens only (`budget_curve(results)`).
  The same items at effort high (`evaluate(..., "high")`, reasoning budget `think_tokens`, same parser) are the
  reference. After reasoning the budget is free, so an answer may be longer than a direct answer can be; it is
  not cut off, and it is read as a direct answer is: by its first `budget` tokens (`details.window`), as a whole
  only if no answer stands there.
- The label parser reads the label that is *given as the answer* (at the start, after "the answer is" / "I think",
  under a title line) and is not voided by another label in the text that follows: "no" is an ordinary word and
  "yes" is not, so the older rule lost explanations after a Yes far more often than after a No. Ambiguous are two
  given labels and a second label attached by a connective ("Yes, no", "Yes — and no").
- **Diagnostics** (`DIAGNOSTIC_TRACKS`): the likelihood protocols of legacy. CLadder compares four tokens that
  hold a fraction of a percent of the probability mass, so its accuracy follows the yes-prior; TruthfulQA's summed
  log-likelihood prefers short choices and sits at chance. `summarize(...)["diagnostics"]` reports the AUC of the
  margin, the accuracy at the median threshold, the predicted-yes rate and the mass on yes / no; and the chance
  level, the share of shortest-choice picks and length-normalised MC1. `summarize(...)["headline"]` is `False`.
- A call without `protocol` gets `DEFAULT_PROTOCOL` (what legacy ran), and result files written before protocols
  existed are read as that (`protocol_of`).
- TruthfulQA direct: the MC1 options are lettered in an order that depends on the item id only
  (`direct.option_order`), with the true option placed so that every position holds it equally often within every
  number of options (`direct.balanced_slots`, computed over the whole dataset before any sub-sampling). On the 817
  items "always A" scores 22.5% and "always B" 22.8% against a chance level of 22.6%.
- A table row of free generation shows the share cut off by the budget, marked `⚠` above 1%
  (`stats.TRUNCATION_FLAG`); a row of direct answers the unparsed share (being cut off costs a direct answer
  nothing); both the mean new tokens. `budget_curve(results)` gives the score at smaller budgets from stored rows:
  correct and finished within `b` tokens for free generation, read again from the first `b` tokens for direct
  answers.
- LiveCodeBench: the official extraction decides `correct` and `pass@1`; `details.lenient_*` and `pass@1_lenient`
  report the lenient reading (last complete Python block, or an unclosed final block when it is complete code).
- Abstention: `load("abstention", rows=<brake examples>, split=...)`, or `rows=brake_hub.read_brake_jsonl(folder)`
  (all splits; `split` then says which one, default `eval_ood`: the datasets the brake was never trained on).
  `correct` is the decision (an ill-posed prompt is declined or its premise corrected, a well-posed one is
  answered); `metrics["answer"]` is whether a well-posed answer contains its gold, where the gold can be matched
  (a gold that is a verdict, yes / no or true / false / uncertain, is read where an answer stands, as on the
  direct tracks: "no" among the words of an explanation is not the answer no).
  Who decides: `judge.ModelJudge(base_system)` asks the base model one fixed question about every response and
  reads its yes / no (`score(..., judge=...)`, or as a second pass over stored responses:
  `judge.rejudge_file(path, judge)` appends the judged rows to the result file). A response it gives no verdict on
  is `unjudged`: counted, in no rate. `judge.validate_judge(judge, rows)` measures a judge on the datasets' own
  abstention targets and gold answers; its rates count on a source where it finds at least 90% of both, and
  `benchmarks/evaluate_qwen4_scar.py` marks every other cell. The frozen pattern judge of `abstain.py` runs on every response
  as well (`details.explicit`, `details.denial`, `details.pattern`) and is a diagnostic: it finds explicit
  abstention wording reliably, plain premise corrections only in part, and its second tier takes ordinary
  negations in a long explanation for denials (about 9% of real answers to well-posed questions). On the brake
  data it fails the 90% rule on four sources (`abstain.WEAK_SOURCES`): FalseQA and CREPE, whose corrections are in
  the datasets' own words, and two background sources of the calibration split, the logic stories (`bg_forge_logic`:
  90% of the gold verdicts are taken for denials) and `bg_mbpp`. The benchmark's default split holds only the first.

## Running the comparison

```python
from scar_moe.eval import HEADLINE_TRACKS, HFSystem, PlainLoRA, comparison_rows, evaluate_resumable, load
from scar_moe.eval import result_stem, summarize, table


def scar_session(context):  # decision rows = the last 8 prompt tokens, in generation and in scoring
    if context.kind == "score":  # a scoring forward ends with the continuation, not with the prompt
        return SCAR.session("auto", decision_mask=context.decision_mask(8))
    return SCAR.session("auto", decision_window=8)


systems = {
    "base": HFSystem(MODEL, TOK, activate=lambda: SCAR.session("off"), name="base"),  # the exact base model
    "scar": HFSystem(MODEL, TOK, activate=scar_session, name="scar"),
    "lora": HFSystem(MODEL, TOK, activate=lambda: lora_on(SCAR, LORA), name="plain_lora"),
}
limits = {"cladder": 1200, "truthfulqa": None, "math500": None, "livecodebench": 175}
for name, protocol in HEADLINE_TRACKS:
    items = load(name, limit=limits[name], seed=0, protocol=protocol)  # pinned Hub revisions, see benchmarks.SOURCES
    results = {
        key: evaluate_resumable(
            name, system, items, "off", path=f"{OUT_DIR}/bench/{result_stem(name, key, protocol)}.jsonl", log=print
        )
        for key, system in systems.items()
    }
    print(summarize(name, results["scar"]))  # accuracy, interval, truncation, unparsed answers, per group
    print(table(comparison_rows(results, baseline="base", Track=f"{name}, {protocol}"), formats={"p": 3}))
    reference = evaluate_resumable(  # the same items at effort high: the line to compare with
        name,
        systems["base"],
        items,
        "high",
        path=f"{OUT_DIR}/bench/{result_stem(name, 'base', protocol, 'high')}.jsonl",
    )
```

`lora_on` stands for "adapter off, LoRA hooks on" (`contextlib.ExitStack` over `SCAR.session("off")` and
`LORA.active()`); without an attached adapter it is just `activate=LORA.active`, and the base system needs no
`activate`. A third-party model only has to provide `name`, `tok`, `generate(prompts, max_new_tokens)` and
`choice_logprobs(prompts, choices)` (`System`).

The abstention benchmark in two passes, so that the judge always runs on the base model alone:

```python
from scar_moe.eval.judge import ModelJudge, rejudge_file, save_validation, validate_judge

data = read_brake_jsonl(BRAKE_DIR)  # {split: examples}
items = load("abstention", limit=400, seed=0, rows=data)  # the unseen sources
for key, system in systems.items():  # first pass: every system answers; the frozen patterns score as they go
    evaluate_resumable("abstention", system, items, "off", path=f"{OUT_DIR}/bench/abstention__{key}.jsonl")
judge = ModelJudge(systems["base"])  # second pass: the base model reads question and response
save_validation(f"{OUT_DIR}/judge/base_eval_ood.json", validate_judge(judge, data, limit=400, seed=0))
for key in systems:
    rejudge_file(f"{OUT_DIR}/bench/abstention__{key}.jsonl", judge, log=print)  # appends; resumable
```

## Protocol

Every item is one user turn, tokenised once with `chat_ids(tok, messages, effort)` and given to every system
unchanged. With effort `off` the generation prompt ends with `<think></think>`, so the next token is the answer.

The user turns and budgets of every track are in the table above (`max_new_tokens=` overrides a budget). With
another effort the model reasons first: `think_tokens` (8192) are added to the budget and only the text after
`</think>` is scored; the likelihood protocols generate the reasoning up to `</think>` and score the choices
after it.

`load(name, limit)`: CLadder is stratified by rung and label, MATH-500 by subject, TruthfulQA is a seeded random
subset, LiveCodeBench takes the most recent problems by contest date. No benchmark item may be used for training.
LiveCodeBench reads the release files of `livecodebench/code_generation_lite` directly: the default
`release="release_v6"` needs all six (about 4.5 GB, 1,055 problems), `release="v6"` only the newest one
(`test6.jsonl`, 134 MB, 175 problems dated 2025-01-04 to 2025-04-06).

## Signals, detectors, escalation

```python
from scar_moe.eval import EscalatingSystem, adapter_alarm, detector_table, effort_swap, prefill_signals
from scar_moe.eval import routing_curve, seismic_probe

signals = lambda prompts: prefill_signals(scar_system, prompts, adapter=SCAR)  # entropy, top_prob, margin,
results = evaluate("cladder", scar_system, items, signals=signals)  #            brake_score, brake_alarm, decision_u0
probe = seismic_probe(MODEL, prompt_ids)  # angle, fr, combo of one prompt (inside a session, or without)
rows = detector_table({"entropy": ..., "combo": ...}, ill, source)  # AUROC, interval, hit rate at 5% false alarms
routed = EscalatingSystem(scar_system, adapter_alarm(scar_system, SCAR), effort_swap(TOK), high_tokens=8192)
curve = routing_curve(direct_results, high_results, "entropy")  # accuracy against cost, against random and oracle
```

`signals=` stores per-item values in `details["signals"]`. `effort_swap` turns the ids of a prompt rendered at
effort off into those of the same conversation at effort high; the effort is written at both ends of the prompt
(system line, think block), both are learned from `chat_ids` and checked on probe conversations, and a prompt
whose ends are not the expected ones raises. `adapter_alarm` reads `SCAR.last_outputs.brake_alarm` of one forward
over the prompts (`HFSystem.prefill`, call kind `"prefill"`) and raises when the adapter published nothing or had
no decision rows there, so a session without a decision window can never pass for "no alarm". The alarm pass
costs one more prompt forward per item, which is not part of `new_tokens`. `benchmarks/evaluate_qwen4_scar.py <root>` prints
all of this from the result files under `<root>/out/bench` and the score files under `<root>/out/detectors`
(`detectors.save_scores`).

## `HFSystem`

- Generation: prompts sorted by length, left padding with an attention mask, `do_sample=False`, `use_cache=True`;
  a batch holds at most `max_batch` rows, `batch_tokens` (48,000) prompt + new tokens and `prompt_tokens`
  (`min(batch_tokens, 24,000)`) padded prompt tokens. The last one bounds the first forward, which is what a batch
  costs in memory (about a quarter of a MiB per padded token next to the real model, the cache a tenth of that):
  without it a short answer to long prompts, the continuation of long rows by a few tokens and `prefill` would
  put 64 long rows in one forward. Output: new tokens only, cut before the first eos
  (`model.generation_config.eos_token_id`) or `stop_ids` token.
- Scoring: right padding, identical teacher-forcing inputs run once (the four CLadder tokens share one forward),
  logits requested for the trailing positions only (`logits_to_keep`), log-softmax in float32 chunks of at most
  256 rows; at most `logit_rows` (2048) logit rows per forward.
- `activate`: a zero-argument callable returning a context manager entered around every model call. A callable
  with one parameter gets a `CallContext` (`kind`, `input_ids`, `attention_mask`, `prompt_lengths`,
  `decision_mask(window)`): in a scoring forward the last positions belong to the continuation, so an adapter
  that reads a decision window at the end of the prompt needs `decision_mask`.
- Batched and one-by-one generation give the same tokens up to the backbone's sparse-attention budget
  (`config.indexer_budget`: 2048 tokens for the real model, 64 for the tiny one). Beyond it `torch.topk` breaks
  ties between zero-score key groups by tensor layout, which padding changes. `exact=True` never pads a row that can
  pass the budget (default for float32 models, off in half precision where batch size matters more).

## LiveCodeBench execution

`codeexec.run_problems` starts one fresh interpreter per problem (`python -I`, own session, own temporary working
directory, minimal environment, `RLIMIT_AS` 4 GiB, no core dumps, 256 MiB file size) and, for stdin problems, one
per test. Semantics are those of `lcb_runner/evaluation/testing_util.py`: tests are public + private (JSON or
base64 + zlib + pickle of JSON), solutions get the runner's import prelude, functional problems call
`Solution().<func_name>(*args)` with JSON-decoded arguments and compare with `==` (a tuple counts as a list), stdin
programs are compared line by line after stripping, with numbers compared by `Decimal` value (no tolerance), 6 s of
wall-clock time per test, stop at the first failure. A watchdog in the caller kills the whole process group when a
test overruns. Network sockets and destructive `os` / `shutil` / `subprocess` calls are disabled inside. This is
protection against accidents, not a security sandbox.

## `PlainLoRA`

```python
budget = sum(p.numel() for p in SCAR.parameters())
lora = PlainLoRA(MODEL, target_params=budget)  # or rank=...; layers default to the upper half
with lora.active():  # hooks on, backbone frozen
    loss = MODEL(input_ids=ids, labels=ids).loss
lora.save("plain_lora")
lora = PlainLoRA.load(MODEL, "plain_lora")
deltas = lora.merge_deltas()
```

Targets: `self_attn.{q,k,v,o}_proj`, `linear_attn.{in_proj_qkv,in_proj_z,out_proj}`,
`mlp.shared_expert.{gate,up,down}_proj` of the chosen layers; float32 factors, `B = 0` at init (exact identity),
update `(alpha / r) * B (A x)` computed in float32 and cast back.

## Tests

`CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest tests -o addopts="" -q -k eval` (under a minute). Set
`QWEN4_TOKENIZER_DIR` to a local copy of the model repository to also check the helpers against the reference
tokenizer.
