"""End-to-end training pipeline on the synthetic data generators.

legacy order (the default): atlas cartography (atlas) -> gate and exit-probe pre-training -> answer path (distillation with
the commit gain frozen) -> critic -> brake -> domain organ. Every stage can be skipped, logs to a `TrainLog`, and
after atlas cartography runs from cached trunk states: the lower half of the backbone is executed once per batch, when the
cache is built. Each stage after the answer path measures the distillation loss again, so a stage that undoes an
earlier one shows at once.

The stages of legacy (`LEGACY_STAGES`: falsifier, language-model relay, the joint phase, the sigmoid brake) stay
available by name. They were trained one after the other first and then together, because on the real model each
of them undid part of the other when run alone (see `relay_training.train_joint`); with the falsifier as a pure
critic that problem is gone by construction, and so are they from the default.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from ..backbone import attached_adapter
from ..data import DOMAINS as CORPUS_DOMAINS
from ..data import generate_brake_examples, generate_traces, generate_triplets, load_domain_texts, triplet_batches
from ..data.batching import Encode
from .batches import (
    DECISION_WINDOW,
    Batch,
    SplitBatches,
    Zipped,
    brake_batches,
    lm_batches,
    prediction_mask,
    split_holdout,
    trace_batches,
)
from .brake import (
    apply_brake_threshold,
    brake_ship_decision,
    calibrate_brake,
    evaluate_brake_split,
    ship_brake,
    train_brake_vector,
)
from .common import TrainLog, evaluate_lm, organ_lock, seed_everything, to_jsonable, write_json
from .critic import collect_decision_scores, evaluate_critic, train_critic
from .distill import (
    RHO_GRID,
    distill_reference,
    evaluate_distill,
    scar_activation,
    sweep_rho,
    train_answer_path,
    train_distill_organ,
)
from .gate_pretrain import calibrate_tau_loop, pretrain_exit_probe, pretrain_gate
from .runner import CachedTrunkRunner, FullRunner, Runner, TrunkCache
from .shards import ANSWER_OFFSETS, TEACHER_TARGETS, StepBatches
from .atlas_cartography import allocation_overlap, atlas_report, build_atlas, save_atlas
from .organ_training import evaluate_falsifier, isolation_report, train_falsifier
from .relay_training import SECOND_OPINION, teacher_targets, train_joint, train_relay_lm, zero_shot_preset
from .brake_calibration import apply_thresholds, calibrate_thresholds, collect_brake_features, train_brake

if TYPE_CHECKING:
    from ..model import ScarMoE

#: The stages of legacy, in the order they run: the default of `run_pipeline`.
STAGES = ("atlas", "gate", "exit_probe", "answer", "critic", "brake", "organ")
#: The stages of legacy, kept for comparison; `legacy_brake` is the sigmoid brake with its threshold search.
LEGACY_STAGES = ("falsifier", "relay", "joint", "legacy_brake")
#: Every stage, in the order a selection of them is run.
ALL_STAGES = ("atlas", "gate", "exit_probe", *LEGACY_STAGES, "answer", "critic", "brake", "organ")
ADAPTER_DIR = "adapter"
METRICS_FILE = "metrics.json"
CALIBRATION_FILE = "training_calibration.json"
BRAKE_VECTOR_FILE = "v_brake_trained.pt"
ZERO_SHOT_RHO = 0.25  # commit gain of the training-free operating point; the legacy relay alignment starts from it
_PER_LAYER = ("_per_layer", "js_divergence_domain_vs_pooled")


@dataclass
class PipelineSizes:
    """Data and step budget of `run_pipeline`; the defaults are a smoke run on synthetic data.

    For the real model on a 40 GB card: `batch_size=16, max_len=256, step_sequences=2`.
    """

    texts_per_domain: int = 8
    eval_texts_per_domain: int = 2
    min_chars: int = 200
    max_chars: int = 600
    max_len: int = 96
    batch_size: int = 4  # sequences per batch: trunk shards, probe pre-training, triplets, evaluation
    step_sequences: int | None = None  # sequences per step where the loss needs logits (None: `batch_size`)
    triplets: int = 16
    brake_examples: int = 16
    eval_brake_examples: int = 8  # per held-out brake split (`eval_in`, `eval_ood`)
    traces: int = 12  # distillation examples (question, trace, answer) the answer path and the organ train on
    eval_traces: int = 4
    gate_steps: int = 100
    exit_probe_steps: int = 100
    answer_steps: int = 50
    critic_steps: int = 50
    brake_steps: int = 50
    organ_steps: int = 30
    falsifier_steps: int = 50  # legacy stages
    relay_steps: int = 50
    joint_steps: int = 50
    gate_quantile: float = 0.5
    gate_fraction: float | None = None  # compute-budget target for tau_loop after gate pre-training; None keeps it
    budget: float = 0.3  # legacy relay alignment ponder budget on the mean gate activation
    holdout: float = 0.2  # fraction of the triplet pairs kept out of training for the detector metrics
    rho_grid: tuple[float, ...] = RHO_GRID  # commit gains the answer-path stage chooses from
    teacher_top_k: int = 64  # tokens of the teacher distribution that are cached per answer token
    organ_name: str | None = None  # default: the organ's domain
    organ_domain: str | None = None  # default: "causal" when the adapter has that domain, else its first domain


def _selected(stages: Iterable[str]) -> tuple[str, ...]:
    chosen = set([stages] if isinstance(stages, str) else stages)
    unknown = sorted(chosen - set(ALL_STAGES))
    if unknown:
        raise ValueError(f"unknown pipeline stages {unknown}; choose from {ALL_STAGES}")
    return tuple(stage for stage in ALL_STAGES if stage in chosen)


def _without(metrics: Mapping[str, Any], *names: str) -> dict[str, Any]:
    return {key: value for key, value in metrics.items() if key not in names}


def run_pipeline(
    scar: ScarMoE,
    model: nn.Module,
    encode: Encode,
    out_dir: str | Path,
    sizes: PipelineSizes | None = None,
    device: torch.device | str | None = None,
    *,
    stages: Iterable[str] = STAGES,
    options: Mapping[str, Mapping[str, Any]] | None = None,
    trunk_cache: bool = True,
    pad_id: int | None = None,
    seed: int = 0,
    log: TrainLog | None = None,
) -> dict[str, Any]:
    """Train `scar` (attached to `model`) through the selected stages and write the results to `out_dir`.

    `encode(text) -> token ids` is the tokenizer (no special tokens); `sizes` sets the amount of synthetic data and
    the steps per stage; `options[stage]` passes extra keyword arguments to the function of that stage
    (`pretrain_gate`, `pretrain_exit_probe`, `train_answer_path`, `train_critic`, `train_brake_vector`,
    `train_distill_organ`; for the legacy stages `train_falsifier`, `train_relay_lm`, `train_joint`,
    `train_brake`), e.g. `{"answer": {"lr": 3e-4}}`. `options["organ"]` may also hold the options of
    `scar.add_organ` (`rank`, `experts_per_layer`, ...).
    `device` is where the token ids of atlas cartography go (default, and everywhere else: the model's input device). With
    `trunk_cache`, the trunk state of every batch is captured once into `out_dir/trunk_cache` and all later
    forwards start at layer `l_start`.

    The stages of legacy (`STAGES`, the default):

    - `answer`: the teacher is the frozen base model reading question and trace, the student the adapter reading
      the question alone (`data.generate_traces`); the commit gain is chosen on held-out examples by `sweep_rho`
      and frozen, then `train_answer_path` trains the bridge, the relay organ and the aim organ, as far as the
      adapter has them;
    - `critic`: `train_critic` on counterfactual triplets, with the text anchor on the language-model batches and
      the decision-window anchors on brake examples from the first step;
    - `brake`: `calibrate_brake` on the training examples, `train_brake_vector`, `evaluate_brake_split` on two
      held-out sets and `brake_ship_decision`. The generators have no unseen dataset to offer, so `eval_ood` is
      merely a third draw; a vector that is not shipped is zeroed in the package and written to
      `v_brake_trained.pt`;
    - `organ`: `train_distill_organ` on the distillation examples (organ `sizes.organ_name` for
      `sizes.organ_domain`), then `isolation_report` with the organ locked.

    `critic`, `brake` and `organ` each measure the distillation loss of the answer path again (`distill`; for
    the organ with the organ locked): equal numbers mean the stages compose. The legacy stages work as before:
    `falsifier`, `relay` (from the training-free commit gain 0.25), `joint`, and `legacy_brake`, whose options
    `span` / `window` / `hold_tau_safe` steer its threshold search.

    Written: `metrics.json` (also returned), `train_log.jsonl`, the Stage-I export under `atlas/`, the brake
    calibration, and the adapter package under `adapter/` (`scar.save_pretrained`) with the calibration records
    next to it. The atlas of atlas cartography is installed with `scar.set_atlas`, which keeps the organ experts the
    adapter was built with; `metrics["atlas"]["falsifier_least_used_overlap"]` tells how well they match it.
    """
    if attached_adapter(model) is not scar:
        raise ValueError("`scar` must be attached to `model`")
    sizes = PipelineSizes() if sizes is None else sizes
    chosen = _selected(stages)
    options = dict(options or {})
    unknown = sorted(set(options) - set(ALL_STAGES))
    if unknown:
        raise ValueError(f"options given for unknown stages {unknown}; choose from {ALL_STAGES}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log = TrainLog(out / "train_log.jsonl") if log is None else log
    seed_everything(seed)
    started = time.perf_counter()
    config = scar.config
    if pad_id is None:
        pad_id = getattr(getattr(model, "config", None), "pad_token_id", None) or 0
    domains = [domain for domain in config.domains if domain in CORPUS_DOMAINS]
    metrics: dict[str, Any] = {"stages": list(chosen), "sizes": asdict(sizes), "seed": seed, "domains": domains}

    def texts(count: int, offset: int) -> dict[str, list[str]]:
        total = sizes.texts_per_domain + sizes.eval_texts_per_domain
        return {
            domain: load_domain_texts(domain, total, seed, "synthetic", sizes.min_chars, sizes.max_chars)[
                offset : offset + count
            ]
            for domain in domains
        }

    train_texts = texts(sizes.texts_per_domain, 0)
    eval_texts = texts(sizes.eval_texts_per_domain, sizes.texts_per_domain)

    if "atlas" in chosen:
        atlas = build_atlas(scar, encode, train_texts, sizes.max_len, sizes.batch_size, device, pad_id=pad_id)
        scar.set_atlas(atlas)
        report = atlas_report(atlas)
        save_atlas(atlas, out / "atlas", report)
        summary = {key: value for key, value in report.items() if not key.endswith(_PER_LAYER)}
        summary["falsifier_least_used_overlap"] = allocation_overlap(scar, atlas)
        metrics["atlas"] = summary
        log.log("atlas", **summary)

    runner: Runner = CachedTrunkRunner(model) if trunk_cache else FullRunner(model)

    def prepared(name: str, batches: Sequence[Batch], annotate: bool = False) -> Sequence[Batch]:
        if not trunk_cache:
            return batches
        return TrunkCache.build(out / "trunk_cache" / name, model, batches, annotate=annotate, overwrite=True)

    def encoded(domain_texts: Mapping[str, Sequence[str]]) -> list[dict[str, Any]]:
        return lm_batches(domain_texts, encode, sizes.batch_size, sizes.max_len, pad_id, config.domains)

    cut = sizes.step_sequences is not None and sizes.step_sequences < sizes.batch_size

    def stepped(batches: Sequence[Batch]) -> Sequence[Batch]:
        """The batches as training steps of the stages that back-propagate through the upper layers and the head."""
        return SplitBatches(batches, sizes.step_sequences) if cut else batches

    def steps_of(batches: Sequence[Any]) -> Sequence[Any]:
        """The same for batches that carry teacher targets, and for pairs of batches."""
        return StepBatches(batches, sizes.batch_size * sizes.max_len * 4, sizes.step_sequences) if cut else batches

    def extra(stage: str, **defaults: Any) -> dict[str, Any]:
        return {"seed": seed, "log": log, **defaults, **options.get(stage, {})}

    lm_train = prepared("lm_train", encoded(train_texts), annotate=True)
    lm_eval = prepared("lm_eval", encoded(eval_texts), annotate=True)
    lm_steps = stepped(lm_train)
    metrics["eval_before"] = evaluate_lm(runner, scar, lm_eval)

    if "gate" in chosen:
        gate = pretrain_gate(
            scar, runner, lm_train, sizes.gate_quantile, sizes.gate_steps, **extra("gate", eval_batches=lm_eval)
        )
        if sizes.gate_fraction is not None:
            gate["budget_controller"] = calibrate_tau_loop(scar, runner, lm_train, sizes.gate_fraction)
        metrics["gate"] = gate

    if "exit_probe" in chosen:
        metrics["exit_probe"] = pretrain_exit_probe(
            scar,
            runner,
            lm_train,
            sizes.gate_quantile,
            sizes.exit_probe_steps,
            **extra("exit_probe", eval_batches=lm_eval),
        )

    # ------------------------------------------------------------------ data shared by several stages
    triplet_train: Sequence[Any] = ()
    triplet_eval: Sequence[Any] = ()
    if {"falsifier", "joint", "critic"} & set(chosen):
        forged = generate_triplets(sizes.triplets, seed)
        pairs = list(triplet_batches(forged, encode, sizes.batch_size, sizes.max_len, pad_id))
        triplets = Zipped(
            prepared("triplets_positive", [pair.positive for pair in pairs]),
            prepared("triplets_negative", [pair.negative for pair in pairs]),
        )
        triplet_train, triplet_eval = split_holdout(triplets, sizes.holdout, seed)
        if len(triplet_eval) == 0:  # a single batch of pairs: nothing can be held out
            triplet_eval = triplet_train

    def brake_data(name: str, count: int, draw: int, window: int = DECISION_WINDOW) -> Sequence[Batch]:
        examples = generate_brake_examples(count, seed + draw)
        room = min(window, sizes.max_len // 2)
        return prepared(name, brake_batches(examples, encode, sizes.batch_size, sizes.max_len, pad_id, min_prompt=room))

    brake_train: Sequence[Batch] = ()
    if {"critic", "brake"} & set(chosen):
        brake_train = brake_data("brake", sizes.brake_examples, 0)

    distill_train: Sequence[Batch] = ()
    distill_eval: Sequence[Batch] = ()
    reference = None
    if {"answer", "critic", "brake", "organ"} & set(chosen):
        traces = generate_traces(sizes.traces + sizes.eval_traces, seed)
        full = FullRunner(model)

        def distilled(examples: Sequence[Any]) -> list[dict[str, Any]]:
            batches = []
            for batch in trace_batches(examples, encode, sizes.batch_size, sizes.max_len, pad_id):
                teacher = batch.pop("teacher")
                batch[TEACHER_TARGETS] = teacher_targets(scar, full, teacher, k=sizes.teacher_top_k, with_nll=True)
                answers = prediction_mask(batch).sum(dim=-1)
                if int(answers.sum()) != batch[TEACHER_TARGETS]["ids"].shape[0]:
                    raise ValueError("student and teacher of a trace do not end with the same answer; raise max_len")
                batch[ANSWER_OFFSETS] = torch.cat([answers.new_zeros(1), answers.cumsum(0)])
                batches.append(batch)
            return batches

        distill_train = prepared("distill_train", distilled(traces[: sizes.traces]))
        distill_eval = prepared("distill_eval", distilled(traces[sizes.traces :]))
        if len(distill_eval) == 0:
            distill_eval = distill_train
        reference = distill_reference(runner, distill_eval)

    def distill_now(**session: Any) -> dict[str, Any]:
        """The distillation loss of the answer path as it stands, on the held-out examples."""
        return evaluate_distill(runner, scar_activation(scar, **session), distill_eval, reference=reference)

    # ------------------------------------------------------------------ legacy stages (legacy)
    if "falsifier" in chosen:
        metrics["falsifier"] = train_falsifier(
            scar,
            runner,
            triplet_train,
            sizes.falsifier_steps,
            **extra(
                "falsifier", text_batches=lm_steps, eval_batches=triplet_eval, eval_text_batches=lm_eval
            ),
        )

    if "relay" in chosen:
        # The training-free operating point of RESULTS §3, measured here for reference and then undone.
        previous = zero_shot_preset(scar, ZERO_SHOT_RHO, **SECOND_OPINION)
        try:
            zero_shot = {
                "all_tokens": evaluate_lm(runner, scar, lm_eval, force_relay_mask=True),
                "gated": evaluate_lm(runner, scar, lm_eval),
            }
        finally:
            zero_shot_preset(scar, **previous)
        log.log("relay/zero_shot", **zero_shot)
        relay = train_relay_lm(
            scar, runner, lm_steps, sizes.relay_steps, **extra("relay", budget=sizes.budget, rho_init=ZERO_SHOT_RHO)
        )
        metrics["relay"] = {**relay, "zero_shot": zero_shot}

    if "joint" in chosen:
        metrics["joint"] = train_joint(
            scar,
            runner,
            lm_steps,
            triplet_train,
            sizes.joint_steps,
            **extra("joint", budget=sizes.budget, eval_lm_batches=lm_eval, eval_triplet_batches=triplet_eval),
        )

    if "legacy_brake" in chosen:
        brake_options = extra("legacy_brake")
        span = brake_options.pop("span", "decision")
        hold_tau_safe = brake_options.pop("hold_tau_safe", True)
        window = brake_options.get("window", DECISION_WINDOW)
        legacy_data = brake_data("legacy_brake", sizes.brake_examples, 0, window)

        def fit_thresholds() -> dict[str, Any]:
            features = collect_brake_features(scar, runner, legacy_data, span=span, window=window)
            found = calibrate_thresholds(features, tau_safe=config.tau_safe if hold_tau_safe else None)
            apply_thresholds(scar, found["tau_safe"], found["tau_danger"])
            return found

        calibration = fit_thresholds()
        brake = train_brake(scar, runner, stepped(legacy_data), sizes.brake_steps, **brake_options)
        if brake_options.get("train_verdict"):  # the clash scores moved: fit the thresholds again
            calibration = fit_thresholds()
        write_json(out / "brake_calibration.json", calibration)
        thresholds = {"span": span, "window": window, **_without(calibration, "surface")}
        log.log("legacy_brake/thresholds", **thresholds)
        metrics["legacy_brake"] = {**brake, "thresholds": thresholds}

    # ------------------------------------------------------------------ legacy
    if "answer" in chosen:
        sweep = sweep_rho(scar, runner, distill_eval, sizes.rho_grid, reference=reference)
        log.log("answer/sweep", **sweep)
        answer = train_answer_path(
            scar,
            runner,
            steps_of(distill_train),
            sizes.answer_steps,
            **extra("answer", eval_shards=distill_eval, reference=reference),
        )
        metrics["answer"] = {**_without(answer, "optimizer_state"), "sweep": sweep}

    if "critic" in chosen:
        critic = train_critic(
            scar,
            runner,
            steps_of(triplet_train),
            sizes.critic_steps,
            **extra(
                "critic",
                decision_batches=brake_train,
                text_batches=lm_steps,
                eval_triplet_batches=triplet_eval,
                eval_decision_batches=brake_train,
                eval_text_batches=lm_eval,
                invariance_batches=distill_eval,
            ),
        )
        metrics["critic"] = {**_without(critic, "optimizer_state"), "distill": distill_now()}

    if "brake" in chosen:
        calibration = calibrate_brake(collect_decision_scores(scar, runner, brake_train), floor=config.tau_safe)
        apply_brake_threshold(scar, calibration["tau_danger"])
        write_json(out / "brake_calibration.json", calibration)
        log.log("brake/calibration", **_without(calibration, "curve"))
        vector = train_brake_vector(scar, runner, stepped(brake_train), sizes.brake_steps, **extra("brake"))
        held_out = {
            "eval_in": brake_data("brake_eval_in", sizes.eval_brake_examples, 1),
            "eval_ood": brake_data("brake_eval_ood", sizes.eval_brake_examples, 2),
        }
        evaluation = {name: evaluate_brake_split(scar, runner, data) for name, data in held_out.items()}
        shipped, reasons = brake_ship_decision(evaluation)
        torch.save(ship_brake(scar, shipped, reasons), out / BRAKE_VECTOR_FILE)
        metrics["brake"] = {
            "calibration": _without(calibration, "curve"),
            "vector": vector,
            **evaluation,
            "shipped": shipped,
            "reasons": reasons,
            "distill": distill_now(),
        }
        log.log("brake/decision", shipped=shipped, reasons=reasons, **evaluation)

    if "organ" in chosen:
        organ_options = extra("organ")
        domain = organ_options.pop("domain", sizes.organ_domain)
        if domain is None:
            domain = "causal" if "causal" in config.domains else config.domains[0]
        name = organ_options.pop("name", sizes.organ_name) or domain
        organ = train_distill_organ(
            scar,
            runner,
            name,
            domain,
            steps_of(distill_train),
            sizes.organ_steps,
            **{"eval_shards": distill_eval, "reference": reference, **organ_options},
        )
        locked = {"mode": "auto", **organ_lock(scar, [name])}
        metrics["organ"] = {
            **_without(organ, "optimizer_state"),
            "isolation": isolation_report(scar, runner, distill_eval, locked, name=name),
            "distill": distill_now(**organ_lock(scar, [name])),
        }

    metrics["eval"] = evaluate_lm(runner, scar, lm_eval)
    metrics["final"] = {"lm": metrics["eval"], "rho": float(scar.rho.detach())}
    if len(triplet_eval):
        if "critic" in chosen:
            final = evaluate_critic(
                scar, runner, triplet_batches=triplet_eval, decision_batches=brake_train, text_batches=lm_eval,
                seed=seed,
            )
            metrics["final"].update(falsifier=final["triplets"], decision=final["decision"])
        else:
            metrics["final"]["falsifier"] = evaluate_falsifier(
                scar, runner, triplet_eval, text_batches=lm_eval, seed=seed
            )
    if len(distill_eval):
        metrics["final"]["distill"] = distill_now(**organ_lock(scar))
    log.log("final", **metrics["final"])
    adapter_dir = out / ADAPTER_DIR
    scar.save_pretrained(adapter_dir)
    metrics["calibration"] = dict(getattr(config, "calibration", None) or {})
    write_json(adapter_dir / CALIBRATION_FILE, metrics["calibration"])
    metrics["adapter"] = str(adapter_dir)
    metrics["seconds"] = time.perf_counter() - started
    metrics = to_jsonable(metrics)
    write_json(out / METRICS_FILE, metrics)
    return metrics
