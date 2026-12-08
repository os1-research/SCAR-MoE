"""Probe pre-training and the compute-budget controller .

Two uncertainty probes are fitted to the same binary target, "the frozen base model's final next-token entropy lies
above a quantile of the calibration entropies":

- the entry gate, which reads the state entering layer `l_start` and decides which tokens are relayed (held-out
  AUC 0.89 on the real model); the mode classifier is fitted to the domain labels at the same time;
- the exit probe, which reads the state leaving layer `l_end` and decides whether a relayed token still looks
  uncertain (AUC 0.95 on the real model). It is fitted on the zone-end state of the base model (mode `off`).

The relay never runs here. The entry heads read nothing but the trunk state, so a batch that carries it (a trunk
shard) is served without running a single decoder layer; any other batch is run in control mode `fast` up to the
end of the zone, where the adapter publishes the same two outputs. The exit probe needs one zone-only forward per
batch, done once before training.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .batches import Augmented, Batch, Zipped, as_batches, domain_targets, split_holdout, valid_mask
from .chunked import DEFAULT_CHUNK, token_entropy
from .common import TrainLog, binary_auc, check_runner, fit, inference, record_calibration, tensor_quantile

if TYPE_CHECKING:
    from ..gate import UncertaintyProbe
    from ..model import ScarMoE
    from .runner import Runner

NO_RELAY = "fast"  # control mode of this stage: pass 0 only, the relay never runs
ZONE_END = "zone_end"  # batch key of a pre-computed state leaving layer `l_end` in mode `off`

# (batch, grad) -> probe output (B, T), mode-classifier logits (B, T, C) or None, non-padding mask (B, T)
ScoreFn = Callable[[Batch, bool], "tuple[Tensor, Tensor | None, Tensor]"]


# ---------------------------------------------------------------------------------------------- features and targets
def _beside(module: nn.Module, value: Tensor) -> Tensor:
    """`value` on the device of the adapter head that is about to read it."""
    parameter = next(module.parameters(), None)
    return value if parameter is None else value.to(parameter.device)


def base_entropy(scar: ScarMoE, runner: Runner, batch: Batch, chunk: int = DEFAULT_CHUNK) -> Tensor:
    """Next-token entropy of the frozen base model per position, `(B, T)` float32 on the CPU.

    Read from the batch when it carries a cached `entropy` (trunk shards do), otherwise computed in mode `off`
    with the LM head applied `chunk` rows at a time.
    """
    cached = batch.get("entropy")
    if cached is not None:
        return cached.float().cpu()
    with torch.no_grad(), scar.session("off"):
        return token_entropy(runner.lazy_logits(batch, grad=False), chunk).cpu()


def gate_outputs(scar: ScarMoE, runner: Runner, batch: Batch, *, grad: bool = False) -> tuple[Tensor, Tensor, Tensor]:
    """Entry-gate uncertainty `(B, T)`, mode-classifier logits `(B, T, C)` and the non-padding mask `(B, T)`.

    These are `last_outputs.u0_all` and `last_outputs.mode_logits`. When the batch carries the state entering the
    adapter's `l_start`, the two heads are applied to it directly, which gives the same tensors with no layer run.
    """
    trunk = batch.get("trunk")
    hidden = batch.get("hidden") if trunk is None else trunk.hidden
    entered = batch.get("l_start", getattr(runner, "l_start", None)) if trunk is None else trunk.l_start
    if hidden is not None and entered == scar.config.l_start:
        with torch.set_grad_enabled(grad):
            flat = _beside(scar.gate, hidden.reshape(-1, hidden.shape[-1]))  # a cached state lives on the CPU
            u = scar.gate(flat).view(hidden.shape[:2])
            logits = scar.mode_classifier(_beside(scar.mode_classifier, flat)).view(*hidden.shape[:2], -1)
        return u, logits, valid_mask(batch).to(u.device)
    with scar.session(NO_RELAY):
        outputs = runner.adapter_outputs(batch, grad=grad)
    valid = valid_mask(batch) if outputs.valid is None else outputs.valid
    return outputs.u0_all, outputs.mode_logits, valid.to(outputs.u0_all.device)


def zone_end_state(scar: ScarMoE, runner: Runner, batch: Batch) -> Tensor:
    """The state leaving layer `l_end` in the base model (mode `off`), `(B, T, hc*d)`: the exit probe's features.

    Read from the batch when it carries one under `"zone_end"`.
    """
    cached = batch.get(ZONE_END)
    if cached is not None:
        return cached
    with scar.session("off"):
        return runner(batch, grad=False, zone_only=True)


def exit_probe_outputs(
    scar: ScarMoE, runner: Runner, batch: Batch, *, grad: bool = False
) -> tuple[Tensor, None, Tensor]:
    """Exit-probe uncertainty `(B, T)` on the base model's zone-end state, and the non-padding mask `(B, T)`."""
    state = zone_end_state(scar, runner, batch)
    with torch.set_grad_enabled(grad):
        flat = _beside(scar.exit_probe, state.reshape(-1, state.shape[-1]))  # pre-computed features are on the CPU
        u = scar.exit_probe(flat).view(state.shape[:2])
    return u, None, valid_mask(batch).to(u.device)


def _scores(
    scar: ScarMoE, runner: Runner, batches: Iterable[Batch], score: ScoreFn, chunk: int, with_entropy: bool
) -> dict[str, Tensor]:
    """Probe output, base entropy and mode-classifier hits of every non-padding token, on the CPU."""
    domains = scar.config.domains
    parts: dict[str, list[Tensor]] = {"u": [], "entropy": [], "hit": [], "label": []}
    with inference(scar):
        for batch in batches:
            entropy = base_entropy(scar, runner, batch, chunk) if with_entropy else None
            u, logits, valid = score(batch, False)
            parts["u"].append(u[valid].float().cpu())
            if entropy is not None:
                parts["entropy"].append(entropy[valid.cpu()])
            labels = None if logits is None else domain_targets(batch, domains)
            if labels is not None:
                per_token = labels.to(logits.device)[:, None].expand(logits.shape[:2])
                keep = valid.to(logits.device) & (per_token >= 0)  # sequences without a domain are not scored
                parts["hit"].append((logits.argmax(dim=-1) == per_token)[keep].cpu())
                parts["label"].append(per_token[keep].cpu())
    if not parts["u"]:
        raise ValueError("no batches to read the probe on")
    return {name: torch.cat(values) for name, values in parts.items() if values}


def _evaluate(
    scar: ScarMoE,
    runner: Runner,
    batches: Iterable[Batch],
    score: ScoreFn,
    threshold: float,
    chunk: int,
    fraction: str = "gated_fraction",
) -> dict[str, Any]:
    check_runner(scar, runner)
    scores = _scores(scar, runner, as_batches(batches), score, chunk, with_entropy=True)
    u, uncertain = scores["u"], scores["entropy"] > threshold
    fired = u >= scar.config.tau_loop
    hits = int((fired & uncertain).sum())
    metrics: dict[str, Any] = {
        "eval_tokens": u.numel(),
        "auc": binary_auc(u, uncertain),
        "precision": hits / max(int(fired.sum()), 1),
        "recall": hits / max(int(uncertain.sum()), 1),
        fraction: float(fired.float().mean()) if u.numel() else 0.0,
        "tau_loop": scar.config.tau_loop,
    }
    if "hit" in scores and scores["hit"].numel():
        hit, label = scores["hit"], scores["label"]
        metrics["mode_accuracy"] = float(hit.float().mean())
        metrics["mode_accuracy_by_domain"] = {
            scar.config.domains[index]: float(hit[label == index].float().mean())
            for index in sorted(set(label.tolist()))
        }
    return metrics


def evaluate_gate(
    scar: ScarMoE,
    runner: Runner,
    batches: Iterable[Batch],
    entropy_threshold: float,
    *,
    chunk: int = DEFAULT_CHUNK,
) -> dict[str, Any]:
    """How well the entry gate predicts `base entropy > entropy_threshold`, and what it would gate.

    AUC of the gate output, precision / recall and gated fraction at the current `tau_loop`, and the token
    accuracy of the mode classifier on batches that carry a `domain` (else `None`).
    """

    def score(batch: Batch, grad: bool) -> tuple[Tensor, Tensor | None, Tensor]:
        return gate_outputs(scar, runner, batch, grad=grad)

    metrics = _evaluate(scar, runner, batches, score, entropy_threshold, chunk)
    metrics.setdefault("mode_accuracy", None)
    return metrics


def evaluate_exit_probe(
    scar: ScarMoE,
    runner: Runner,
    batches: Iterable[Batch],
    entropy_threshold: float,
    *,
    chunk: int = DEFAULT_CHUNK,
) -> dict[str, Any]:
    """How well the exit probe predicts `base entropy > entropy_threshold` from the base model's zone-end state.

    AUC, and precision / recall / `uncertain_fraction` at `tau_loop`, the level below which the relay takes a
    token for settled.
    """

    def score(batch: Batch, grad: bool) -> tuple[Tensor, None, Tensor]:
        return exit_probe_outputs(scar, runner, batch, grad=grad)

    return _evaluate(scar, runner, batches, score, entropy_threshold, chunk, fraction="uncertain_fraction")


# ---------------------------------------------------------------------------------------------- pre-training
def _pretrain(
    scar: ScarMoE,
    runner: Runner,
    train: Sequence[Batch],
    held: Sequence[Batch],
    score: ScoreFn,
    *,
    name: str,
    probe: UncertaintyProbe,
    parameters: tuple[str, ...],
    fraction: str,
    quantile: float,
    threshold: float | None,
    steps: int,
    lr: float,
    mode_weight: float,
    init_bias: bool,
    weight_decay: float,
    seed: int,
    log: TrainLog | None,
    chunk: int,
) -> dict[str, Any]:
    """Fit one uncertainty probe (and the mode classifier, when `score` returns its logits) on `train`."""
    if len(train) == 0:
        raise ValueError(f"{name} pre-training needs at least one batch")
    entropies = [base_entropy(scar, runner, batch, chunk) for batch in train]
    pooled = torch.cat([entropy[valid_mask(batch).cpu()] for entropy, batch in zip(entropies, train)])
    threshold = tensor_quantile(pooled, quantile) if threshold is None else float(threshold)
    positive_rate = float((pooled > threshold).float().mean())
    targets = [(entropy > threshold).float() for entropy in entropies]
    record = {
        "target": "base_entropy_above_quantile",
        "quantile": quantile,
        "entropy_threshold": threshold,
        "positive_rate": positive_rate,
        "tokens": pooled.numel(),
    }
    record_calibration(scar, name, record)
    if init_bias:  # what the loss would otherwise spend its first steps learning
        rate = min(max(positive_rate, 1e-3), 1.0 - 1e-3)
        with torch.no_grad():
            probe.bias.fill_(math.log(rate / (1.0 - rate)))

    domains: Sequence[str] = scar.config.domains

    def loss_fn(item: tuple[Batch, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
        batch, target = item
        u, logits, mask = score(batch, True)
        bce = F.binary_cross_entropy(u[mask].float(), target.to(u.device)[mask])
        loss, metrics = bce, {"bce": bce.detach()}
        labels = None if logits is None else domain_targets(batch, domains)
        if labels is not None:
            per_token = labels.to(logits.device)[:, None].expand(mask.shape)
            keep = mask.to(logits.device) & (per_token >= 0)  # sequences without a domain give no mode loss
            if bool(keep.any()):
                mode_ce = F.cross_entropy(logits[keep].float(), per_token[keep])
                loss = loss + mode_weight * mode_ce.to(loss.device)
                metrics["mode_ce"] = mode_ce.detach()
        return loss, metrics

    result = fit(
        scar,
        Zipped(train, targets),
        loss_fn,
        parameters=parameters,
        steps=steps,
        lr=lr,
        weight_decay=weight_decay,
        seed=seed,
        log=log,
        stage=name,
    )
    metrics: dict[str, Any] = {
        "quantile": quantile,
        "entropy_threshold": threshold,
        "positive_rate": positive_rate,
        "train_tokens": pooled.numel(),
        **result.summary(),
        "bce_first": result.first("bce"),
        "bce_tail": result.tail("bce"),
        "heldout": len(held) > 0,
        **_evaluate(scar, runner, held if len(held) else train, score, threshold, chunk, fraction),
    }
    if log is not None:
        log.log(f"{name}/summary", **metrics)
    return metrics


def _split(
    batches: Iterable[Batch], eval_batches: Iterable[Batch] | None, holdout: float, seed: int
) -> tuple[Sequence[Batch], Sequence[Batch]]:
    if eval_batches is None:
        return split_holdout(batches, holdout, seed)
    return as_batches(batches), as_batches(eval_batches)


def pretrain_gate(
    scar: ScarMoE,
    runner: Runner,
    batches: Iterable[Batch],
    quantile: float = 0.5,
    steps: int = 600,
    lr: float = 2e-3,
    domain_labels: bool = True,
    *,
    eval_batches: Iterable[Batch] | None = None,
    holdout: float = 0.2,
    mode_weight: float = 1.0,
    init_bias: bool = True,
    weight_decay: float = 0.01,
    seed: int = 0,
    log: TrainLog | None = None,
    chunk: int = DEFAULT_CHUNK,
) -> dict[str, Any]:
    """Fit the entry gate to the base model's uncertainty and the mode classifier to the domain labels.

    The target of a token is `base entropy > threshold`, the threshold being the `quantile` of the entropies of
    the training batches; it is stored on the adapter config as the gate's calibration record
    (`config.calibration["gate"]`). The entry gate (`gate.*`) is trained with binary cross-entropy on its output
    (`last_outputs.u0_all`, see `gate_outputs`) over every non-padding token and, when `domain_labels` is set and
    the batches carry a `domain`, the mode classifier with cross-entropy on `last_outputs.mode_logits`.
    `init_bias` starts the gate bias at the logit of the positive rate.

    One batch is one step, so a batch should hold a few thousand tokens (a 16 x 256 trunk shard does). Metrics are
    measured on `eval_batches`, or on a seeded random `holdout` fraction of `batches` that is kept out of training
    (`"heldout": False` flags the fallback to the training batches when nothing could be held out).
    """
    check_runner(scar, runner)
    train, held = _split(batches, eval_batches, holdout, seed)
    use_domains = domain_labels and len(train) > 0 and train[0].get("domain") is not None

    def score(batch: Batch, grad: bool) -> tuple[Tensor, Tensor | None, Tensor]:
        u, logits, mask = gate_outputs(scar, runner, batch, grad=grad)
        return u, (logits if use_domains else None), mask

    metrics = _pretrain(
        scar,
        runner,
        train,
        held,
        score,
        name="gate",
        probe=scar.gate,
        parameters=("gate.*", "mode_classifier.*") if use_domains else ("gate.*",),
        fraction="gated_fraction",
        quantile=quantile,
        threshold=None,
        steps=steps,
        lr=lr,
        mode_weight=mode_weight,
        init_bias=init_bias,
        weight_decay=weight_decay,
        seed=seed,
        log=log,
        chunk=chunk,
    )
    metrics.setdefault("mode_accuracy", None)
    return metrics


def pretrain_exit_probe(
    scar: ScarMoE,
    runner: Runner,
    batches: Iterable[Batch],
    quantile: float = 0.5,
    steps: int = 600,
    lr: float = 2e-3,
    *,
    entropy_threshold: float | None = None,
    eval_batches: Iterable[Batch] | None = None,
    holdout: float = 0.2,
    init_bias: bool = True,
    weight_decay: float = 0.01,
    seed: int = 0,
    log: TrainLog | None = None,
    chunk: int = DEFAULT_CHUNK,
) -> dict[str, Any]:
    """Fit the exit probe to the same entropy target as the entry gate, from the state leaving the relay zone.

    The features are the base model's state after layer `l_end` (mode `off`): one zone-only forward per training
    batch, computed once and kept on the CPU in the backbone dtype. The target is `base entropy > threshold`; the
    threshold is `entropy_threshold`, else the one `pretrain_gate` recorded (so that both probes share a target),
    else the `quantile` of the entropies of the training batches. Only `exit_probe.*` is trained; the record goes
    to `config.calibration["exit_probe"]`. Splitting and metrics work as in `pretrain_gate`.
    """
    check_runner(scar, runner)
    train, held = _split(batches, eval_batches, holdout, seed)
    if entropy_threshold is None:
        entropy_threshold = (getattr(scar.config, "calibration", None) or {}).get("gate", {}).get("entropy_threshold")
    with inference(scar):
        features = [zone_end_state(scar, runner, batch).cpu() for batch in train]

    def score(batch: Batch, grad: bool) -> tuple[Tensor, None, Tensor]:
        return exit_probe_outputs(scar, runner, batch, grad=grad)

    return _pretrain(
        scar,
        runner,
        Augmented(train, ZONE_END, features),
        held,
        score,
        name="exit_probe",
        probe=scar.exit_probe,
        parameters=("exit_probe.*",),
        fraction="uncertain_fraction",
        quantile=quantile,
        threshold=entropy_threshold,
        steps=steps,
        lr=lr,
        mode_weight=0.0,
        init_bias=init_bias,
        weight_decay=weight_decay,
        seed=seed,
        log=log,
        chunk=chunk,
    )


# ---------------------------------------------------------------------------------------------- mode classifier
def mode_shares(scar: ScarMoE, runner: Runner, batches: Iterable[Batch]) -> dict[str, Any]:
    """Where the mode classifier sends the tokens of `batches`: the share of every domain as the arg-max.

    With `config.hard_mode_routing` a domain organ acts in mode `auto` on exactly the tokens whose arg-max domain
    is its own, so `tokens[domain]` is how often it would fire there. Also reported per domain: `sequences_any`,
    the share of sequences with at least one such token (the sequences the organ would touch at all), and
    `last_token`, the share of sequences whose last token - where an answer starts - falls to the domain.
    Nothing but the entry heads runs on batches that carry their trunk state.
    """
    check_runner(scar, runner)
    domains = list(scar.config.domains)
    tokens = torch.zeros(len(domains), dtype=torch.float64)
    touched = torch.zeros(len(domains), dtype=torch.float64)
    last = torch.zeros(len(domains), dtype=torch.float64)
    total = sequences = 0
    with inference(scar):
        for batch in as_batches(batches):
            _, logits, valid = gate_outputs(scar, runner, batch)
            choice, valid = logits.argmax(dim=-1).cpu(), valid.cpu()
            onehot = F.one_hot(choice, len(domains)).double() * valid[..., None]
            tokens += onehot.sum(dim=(0, 1))
            touched += (onehot.sum(dim=1) > 0).double().sum(dim=0)
            width = valid.shape[1]
            final = (valid.long() * torch.arange(1, width + 1)).amax(dim=-1) - 1  # last non-padding position
            rows = (final >= 0).nonzero().flatten()
            last += F.one_hot(choice[rows, final[rows]], len(domains)).double().sum(dim=0)
            total += int(valid.sum())
            sequences += int(rows.numel())
    return {
        "tokens_total": total,
        "sequences_total": sequences,
        "tokens": {name: float(tokens[i] / max(total, 1)) for i, name in enumerate(domains)},
        "sequences_any": {name: float(touched[i] / max(sequences, 1)) for i, name in enumerate(domains)},
        "last_token": {name: float(last[i] / max(sequences, 1)) for i, name in enumerate(domains)},
    }


# ---------------------------------------------------------------------------------------------- budget controller
def calibrate_tau_loop(
    scar: ScarMoE, runner: Runner, batches: Iterable[Batch], target_fraction: float
) -> dict[str, Any]:
    """Compute-budget controller: set `tau_loop` so that `target_fraction` of the calibration tokens are gated.

    The threshold is the gate output of the last token that should loop (the gate fires on `u >= tau_loop`), so
    the fraction is met exactly unless gate outputs tie. Returns the new and the previous threshold with the
    fraction achieved; explicit-domain (`core`) sessions scale the threshold by `core_loop_scale`.
    """
    check_runner(scar, runner)
    if not 0.0 <= target_fraction <= 1.0:
        raise ValueError(f"target_fraction must lie in [0, 1], got {target_fraction}")

    def score(batch: Batch, grad: bool) -> tuple[Tensor, Tensor | None, Tensor]:
        return gate_outputs(scar, runner, batch, grad=grad)

    u = _scores(scar, runner, as_batches(batches), score, DEFAULT_CHUNK, with_entropy=False)["u"]
    ordered = u.sort(descending=True).values
    wanted = round(target_fraction * ordered.numel())
    if wanted <= 0:  # just above the largest gate output: nothing loops
        tau = min(1.0, float(torch.nextafter(ordered[0], torch.ones_like(ordered[0]))))
    elif wanted >= ordered.numel():
        tau = 0.0
    else:
        tau = float(ordered[wanted - 1])
    previous = scar.config.tau_loop
    scar.config.tau_loop = tau
    result = {
        "tau_loop": tau,
        "previous_tau_loop": previous,
        "target_fraction": target_fraction,
        "gated_fraction": float((u >= tau).float().mean()),
        "tokens": u.numel(),
    }
    record_calibration(scar, "tau_loop", result)
    return result
