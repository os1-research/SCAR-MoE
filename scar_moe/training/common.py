"""Shared pieces of the training stages: optimiser, the one training loop, logging, statistics and LM evaluation."""

from __future__ import annotations

import inspect
import json
import math
import random
import time
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import asdict, dataclass, field, is_dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

from .batches import Batch, BatchCycle, as_batches, labelled_rows, lm_targets, sample_rows
from .chunked import DEFAULT_CHUNK, IGNORE_INDEX, Logits, label_nll, lm_loss, token_entropy, token_nll

if TYPE_CHECKING:
    from ..model import ScarMoE, ScarOutputs
    from .runner import Runner

LossPart = Any  # the scalar loss, or `(loss, metrics)`
LossFn = Callable[[Any], Any]  # batch -> a `LossPart`, or a generator of them (see `Phase`)
Selectors = Iterable[str] | str
Schedule = Callable[[int, int], float]  # (step index, total steps) -> learning-rate multiplier
ALL_PARAMETERS = "*"  # selector of every parameter of the trained module

# What fits in one training step on a 40 GB card that already holds 33 GB of bfloat16 weights (measured on the real
# model with the relay zone and the layers above it resident, cached trunk states and the reference DeltaNet
# kernels, `USE_HUB_KERNELS=NO`). The stages use these as defaults; scale them with the memory that is free.
RELAY_ROWS = 320  # relayed rows of a step that also runs the upper layers and the LM head (`config.relay_max_rows`)
ZONE_ROWS = 448  # relayed rows of a step that stops at the end of the relay zone
LOSS_ROWS = 256  # positions whose logits a step computes (256-384 rows through the LM head fit)


# ---------------------------------------------------------------------------------------------- seeding
def seed_everything(seed: int) -> torch.Generator:
    """Seed Python, NumPy and torch; returns a dedicated CPU generator for the caller's own draws."""
    random.seed(seed)
    try:
        import numpy

        numpy.random.seed(seed % 2**32)
    except ImportError:  # numpy is optional here
        pass
    torch.manual_seed(seed)
    return torch.Generator().manual_seed(seed)


def seed_adapter(scar: Any, seed: int) -> None:
    """Restart the adapter's own random stream (exploration, sampled halting) so that a stage is reproducible.

    A module without such a stream (a plain LoRA) is left alone.
    """
    reseed = getattr(scar, "seed", None)
    if callable(reseed):
        reseed(seed)
        return
    generator = getattr(scar, "_generator", None)  # adapters older than `ScarMoE.seed`
    if isinstance(generator, torch.Generator):
        generator.manual_seed(seed)


# ---------------------------------------------------------------------------------------------- control sessions
def session_parameters(scar: Any) -> frozenset[str]:
    """Names of the options `scar.session(...)` accepts."""
    try:
        return frozenset(inspect.signature(scar.session).parameters)
    except (AttributeError, TypeError, ValueError):
        return frozenset()


def supports_session(scar: Any, *options: str) -> bool:
    """Whether the runtime's control session takes all of these options (`decision_mask`, `brake_force`, ...)."""
    return set(options) <= session_parameters(scar)


def session_options(scar: Any, **options: Any) -> dict[str, Any]:
    """The given session options that this runtime knows; the others are dropped.

    The decision window, the explicit decision mask and the forced brake arrived with addendum C. Code that asks
    for them through this function also runs on a runtime without them, where the relay is merely forced on the
    same rows (pass `force_relay_mask` yourself) and the brake keeps its own weight.
    """
    accepted = session_parameters(scar)
    return {name: value for name, value in options.items() if name in accepted}


def clash_session(scar: Any, rows: Tensor, mode: str = "auto", **options: Any) -> AbstractContextManager[Any]:
    """A control session in which `D_clash` is defined on exactly `rows (B, T)`.

    The relay is forced on these rows. Where the critic runs on decision rows only (`critic_scope="decision"`,
    architecture) every other relayed row reports `NaN`, so the rows are also named as the decision rows of the
    forward unless the caller names its own: a loss or a metric that reads `D_clash` goes through here.
    """
    scoped = getattr(getattr(scar, "config", None), "critic_scope", "all") == "decision"
    if scoped and "decision_mask" not in options and supports_session(scar, "decision_mask"):
        options["decision_mask"] = rows
    return scar.session(mode, force_relay_mask=rows, **options)


def organ_lock(scar: Any, names: Iterable[str] | str | None = None) -> dict[str, Any]:
    """Session options that lock mounted domain organs out, so that they contribute exactly nothing.

    `names` are the organs to lock (default: every mounted one); names that are not mounted are ignored, and with
    nothing to lock the result is empty. The runtime's `session(organs_off=[names])` is used where it exists;
    before it, `ablate="organs"` switches off every domain organ, which locks the named ones too.
    """
    mounted = list(getattr(scar, "organs", {}))
    wanted = mounted if names is None else [names] if isinstance(names, str) else list(names)
    locked = [name for name in wanted if name in mounted]
    if not locked:
        return {}
    if supports_session(scar, "organs_off"):
        return {"organs_off": locked}
    return {"ablate": ("organs",)}


# ---------------------------------------------------------------------------------------------- adapter outputs
def sequence_mean(outputs: ScarOutputs, values: Tensor) -> tuple[Tensor, Tensor]:
    """Mean of a per-relayed-row tensor `(G,)` over the relayed rows of each sequence: `(mean (B,), count (B,))`."""
    dense = outputs.to_dense(values)
    count = outputs.to_dense(torch.ones_like(values)).sum(dim=-1)
    return dense.sum(dim=-1) / count.clamp_min(1.0), count


def last_cycle(outputs: ScarOutputs, values: Tensor) -> Tensor:
    """A per-cycle tensor `(T_max, G)` at the last cycle each relayed row ran, `(G,)`."""
    index = (outputs.cycles.clamp_min(1) - 1).to(values.device)
    return values.gather(0, index.unsqueeze(0)).squeeze(0)


def sampled_nll(
    logits: Logits,
    targets: Tensor,
    limit: int | None = LOSS_ROWS,
    generator: torch.Generator | None = None,
    chunk: int = DEFAULT_CHUNK,
    first: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """`(nll, rows)` of at most `limit` labelled positions drawn at random (`batches.sample_rows`).

    The training form of `label_nll`: only the drawn rows pass through the LM head, so the cost of a step does not
    grow with the number of tokens in the batch.
    """
    rows = sample_rows(labelled_rows(targets), limit, generator, first)
    return label_nll(logits, targets, chunk, rows)


# ---------------------------------------------------------------------------------------------- statistics
def binary_auc(scores: Tensor, labels: Tensor) -> float:
    """Area under the ROC curve: the probability that a positive outranks a negative (ties count one half)."""
    scores = scores.detach().double().flatten().cpu()
    positive = labels.detach().flatten().bool().cpu()
    n_pos = int(positive.sum())
    n_neg = positive.numel() - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    _, inverse, counts = torch.unique(scores, return_inverse=True, return_counts=True)
    ranks = counts.cumsum(0).double() - (counts.double() - 1.0) / 2.0  # mean 1-based rank of each distinct score
    rank_sum = float(ranks[inverse][positive].sum())
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def tensor_quantile(values: Tensor, q: float) -> float:
    """Linear-interpolation quantile of a tensor of any size (`torch.quantile` is limited to 16M elements)."""
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"quantile must lie in [0, 1], got {q}")
    ordered = values.detach().double().flatten().cpu().sort().values
    if ordered.numel() == 0:
        raise ValueError("cannot take a quantile of an empty tensor")
    position = q * (ordered.numel() - 1)
    low = math.floor(position)
    high = min(low + 1, ordered.numel() - 1)
    return float(ordered[low] + (ordered[high] - ordered[low]) * (position - low))


def to_jsonable(value: Any) -> Any:
    """Plain JSON data: tensors become numbers or lists, non-finite floats `None`, records dictionaries."""
    if isinstance(value, Tensor):
        value = value.detach().cpu()
        value = value.item() if value.numel() == 1 else value.tolist()
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [to_jsonable(item) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return to_jsonable(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):  # numpy scalars
        return to_jsonable(value.item())
    return str(value)


def write_json(path: str | Path, value: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(to_jsonable(value), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


# ---------------------------------------------------------------------------------------------- logging
class TrainLog:
    """Append-only training log: every record is kept in memory and, with a path, also written as a JSON line."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = None if path is None else Path(path)
        self.history: list[dict[str, Any]] = []
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, stage: str, step: int | None = None, **values: Any) -> dict[str, Any]:
        record: dict[str, Any] = {"stage": stage}
        if step is not None:
            record["step"] = int(step)
        record.update(to_jsonable(values))
        self.history.append(record)
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
        return record

    def records(self, stage: str | None = None) -> list[dict[str, Any]]:
        return [record for record in self.history if stage is None or record["stage"] == stage]

    def series(self, stage: str, key: str) -> list[Any]:
        return [record[key] for record in self.records(stage) if key in record]

    def stages(self) -> list[str]:
        return list(dict.fromkeys(record["stage"] for record in self.history))


# ---------------------------------------------------------------------------------------------- parameters / optimiser
def named_parameters(module: Any) -> dict[str, nn.Parameter]:
    """Parameters of the trained module by name (positional names for an object that only has `parameters()`)."""
    named = getattr(module, "named_parameters", None)
    if callable(named):
        return dict(named())
    return {f"parameters.{index}": parameter for index, parameter in enumerate(module.parameters())}


def resolve_parameters(scar: Any, selectors: Selectors) -> dict[str, list[nn.Parameter]]:
    """Parameters of the trained module per selector, each parameter under the first selector that names it.

    A selector is a group of `scar.parameters_by_group()` (`"falsifier"`, `"commit"`, `"organ:<name>"`, ...) or a
    shell-style pattern over the names of `scar.named_parameters()` (`"verdict.P"`, `"verdict.refine.*"`,
    `"mode_classifier.*"`), for the selections the groups are too coarse for. A module without parameter groups
    (a plain LoRA) is addressed by patterns alone; `"*"` selects everything.
    """
    grouped = getattr(scar, "parameters_by_group", None)
    groups = grouped() if callable(grouped) else {}
    named = named_parameters(scar)
    names = [selectors] if isinstance(selectors, str) else list(selectors)
    chosen: dict[str, list[nn.Parameter]] = {}
    seen: set[int] = set()
    unknown: list[str] = []
    for name in dict.fromkeys(names):
        if name in groups:
            found = list(groups[name])
        else:
            found = [parameter for key, parameter in named.items() if fnmatchcase(key, name)]
            if not found:
                unknown.append(name)
        chosen[name] = [parameter for parameter in found if id(parameter) not in seen]
        seen.update(id(parameter) for parameter in found)
    if unknown:
        raise KeyError(
            f"{unknown} are neither parameter groups ({sorted(groups)}) nor patterns matching a parameter name"
        )
    return chosen


def count_parameters(parameters: Iterable[nn.Parameter]) -> int:
    """Number of scalar values in the given parameters, each parameter counted once."""
    return sum(parameter.numel() for parameter in {id(p): p for p in parameters}.values())


def _enable_only(scar: Any, parameters: Iterable[nn.Parameter]) -> None:
    wanted = {id(parameter) for parameter in parameters}
    for parameter in scar.parameters():
        parameter.requires_grad_(id(parameter) in wanted)


def select_parameters(scar: Any, selectors: Selectors) -> dict[str, list[nn.Parameter]]:
    """Enable gradients for exactly the selected parameters of the module; returns `resolve_parameters(...)`."""
    chosen = resolve_parameters(scar, selectors)
    _enable_only(scar, (parameter for parameters in chosen.values() for parameter in parameters))
    return chosen


def build_optimizer(
    scar: Any,
    selectors: Selectors,
    lr: float,
    *,
    lrs: Mapping[str, float] | None = None,
    weight_decay: float = 0.0,
    betas: tuple[float, float] = (0.9, 0.999),
) -> torch.optim.AdamW:
    """AdamW over the selected parameters (see `resolve_parameters`), which become the only trainable ones.

    Every selector gets its own learning rate (`lrs[selector]`, default `lr`). Weight decay applies to matrices
    only: gains, biases, scalar gates and steering vectors are never decayed.
    """
    chosen = select_parameters(scar, selectors)
    unknown = sorted(set(lrs or {}) - set(chosen))
    if unknown:
        raise KeyError(f"learning rates given for selectors that are not optimised: {unknown}")
    param_groups: list[dict[str, Any]] = []
    for name, parameters in chosen.items():
        rate = float((lrs or {}).get(name, lr))
        matrices = [parameter for parameter in parameters if parameter.ndim >= 2]
        others = [parameter for parameter in parameters if parameter.ndim < 2]
        if matrices:
            param_groups.append({"params": matrices, "lr": rate, "weight_decay": weight_decay, "name": name})
        if others:
            param_groups.append({"params": others, "lr": rate, "weight_decay": 0.0, "name": f"{name}:no_decay"})
    if not param_groups:
        raise ValueError("no parameters to optimise")
    return torch.optim.AdamW(param_groups, lr=lr, betas=betas)


def warmup_cosine(warmup: float = 0.05, floor: float = 0.1) -> Schedule:
    """Learning-rate schedule: linear warm-up, then a cosine decay to `floor` times the base rate.

    `warmup` is a number of steps, or a fraction of the run when it is below 1. The schedule is a function of the
    step index within the whole run, so a run that is trained in segments (`start_step`, `total_steps`) follows
    the same curve as an uninterrupted one.
    """
    if warmup < 0.0 or not 0.0 <= floor <= 1.0:
        raise ValueError(f"need warmup >= 0 and 0 <= floor <= 1, got warmup={warmup}, floor={floor}")

    def schedule(step: int, total: int) -> float:
        ramp = round(warmup * total) if warmup < 1.0 else round(warmup)
        if step < ramp:
            return (step + 1) / ramp
        progress = min(max((step - ramp) / max(total - ramp, 1), 0.0), 1.0)
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return schedule


def optimizer_state_to(state: Mapping[str, Any] | None, device: torch.device | str = "cpu") -> dict[str, Any] | None:
    """Copy of an optimiser `state_dict()` with its tensors on `device` (what a checkpoint stores)."""

    def moved(value: Any) -> Any:
        if isinstance(value, Tensor):
            return value.detach().to(device).clone()
        if isinstance(value, Mapping):
            return {key: moved(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(moved(item) for item in value)
        return value

    return None if state is None else moved(state)


@contextmanager
def preserved(scar: Any, **config: Any) -> Iterator[None]:
    """Restore the module's train / eval mode, `requires_grad` flags and the given config overrides on exit."""
    settings = getattr(scar, "config", None)
    if config and settings is None:
        raise ValueError(f"{type(scar).__name__} has no config to override: {sorted(config)}")
    flags = [(parameter, parameter.requires_grad) for parameter in scar.parameters()]
    was_training = getattr(scar, "training", None)
    previous = {name: getattr(settings, name) for name in config}
    try:
        for name, value in config.items():
            setattr(settings, name, value)
        if callable(getattr(settings, "validate", None)):
            settings.validate()
        yield
    finally:
        for name, value in previous.items():
            setattr(settings, name, value)
        for parameter, flag in flags:
            parameter.requires_grad_(flag)
        if was_training is not None and callable(getattr(scar, "train", None)):
            scar.train(was_training)


@contextmanager
def frozen(model: nn.Module, keep: Iterable[nn.Parameter] = ()) -> Iterator[None]:
    """The backbone with gradients switched off for its parameters (except `keep`); the flags return on exit.

    Attaching the adapter freezes the backbone, but a model without one (the LoRA baseline) may still carry
    `requires_grad=True` on every weight, and a backward pass would then compute gradients for all of them.
    """
    kept = {id(parameter) for parameter in keep}
    flagged = [parameter for parameter in model.parameters() if parameter.requires_grad and id(parameter) not in kept]
    for parameter in flagged:
        parameter.requires_grad_(False)
    try:
        yield
    finally:
        for parameter in flagged:
            parameter.requires_grad_(True)


@contextmanager
def inference(scar: Any) -> Iterator[None]:
    """Module in eval mode (hard halting, no exploration) with gradients off; the previous mode is restored.

    `None` (no adapter attached) only switches the gradients off.
    """
    was_training = getattr(scar, "training", None)
    switch = getattr(scar, "train", None)
    if was_training is not None and callable(switch):
        switch(False)
    try:
        with torch.no_grad():
            yield
    finally:
        if was_training is not None and callable(switch):
            switch(was_training)


def check_runner(scar: ScarMoE, runner: Runner) -> None:
    if runner.adapter is not scar:
        raise ValueError("`runner` drives a model this adapter is not attached to")


def release(scar: Any) -> None:
    """Drop the gradients and what the adapter keeps of its last forward (its outputs, and with them their
    autograd graph), and return the freed blocks to the CUDA allocator.

    The training loop does this when it ends; call it yourself between phases that each nearly fill the card.
    """
    for parameter in scar.parameters():
        parameter.grad = None
    if callable(getattr(scar, "session", None)) and callable(getattr(scar, "begin_forward", None)):
        with scar.session("off"):  # in mode `off` the reset only clears: no state is built for a next forward
            scar.begin_forward()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def record_calibration(scar: ScarMoE, name: str, record: Mapping[str, Any]) -> None:
    """Keep a calibration record on the adapter config as `config.calibration[name]`.

    `ScarConfig` has no field for free-form records, so the dictionary is attached to the config object and is not
    written by `save_pretrained`; `run_pipeline` persists it next to the adapter package.
    """
    store = getattr(scar.config, "calibration", None)
    if not isinstance(store, dict):
        store = {}
        setattr(scar.config, "calibration", store)
    store[name] = to_jsonable(dict(record))


# ---------------------------------------------------------------------------------------------- the training loop
@dataclass
class FitResult:
    """What a training phase did: one record per optimiser step (`loss` plus the metrics of the loss closure).

    `optimizer_state` is the AdamW state after the last step (CPU tensors): hand it to the next segment of the same
    phase (`Phase.optimizer_state`, `fit(optimizer_state=...)`) to continue a run that is trained in pieces.
    """

    history: list[dict[str, float]] = field(default_factory=list)
    skipped: int = 0
    seconds: float = 0.0
    optimizer_state: dict[str, Any] | None = field(default=None, repr=False)

    @property
    def steps(self) -> int:
        return len(self.history)

    def mean(self, key: str, last: int | None = None) -> float:
        values = [record[key] for record in self.history if key in record]
        values = values if last is None else values[-last:]
        return sum(values) / len(values) if values else float("nan")

    def first(self, key: str) -> float | None:
        """The value of a metric at the first step that reported it, i.e. before any update that could move it."""
        return next((record[key] for record in self.history if key in record), None)

    def tail(self, key: str) -> float:
        """Mean of a metric over the last tenth of the run."""
        return self.mean(key, max(1, self.steps // 10))

    def summary(self) -> dict[str, float | int]:
        """`loss_first` is the loss before any update, `loss_tail` the mean over the last tenth of the run."""
        return {
            "steps": self.steps,
            "skipped": self.skipped,
            "seconds": self.seconds,
            "loss_first": self.history[0]["loss"] if self.history else float("nan"),
            "loss_last": self.history[-1]["loss"] if self.history else float("nan"),
            "loss_tail": self.tail("loss"),
        }


@dataclass
class Phase:
    """One sub-step of a training step: its own batches, loss, parameters and optimiser.

    `loss_fn(batch)` returns the scalar loss, or `(loss, metrics)`; it runs the model itself, so the loop knows
    nothing about runners or control modes. A loss that is a sum of terms from separate forwards can be given as
    a generator of such parts: each part is backpropagated before the next one is built, so the step holds one
    graph at a time, the gradients add up and one optimiser step follows (the recorded `loss` is the sum).
    `parameters` are selectors (see `resolve_parameters`); `name` is the stage the steps are logged under.
    `schedule(step, total)` scales every learning rate of the phase (see `warmup_cosine`); `optimizer_state`
    continues the optimiser of an earlier segment of the same phase.
    """

    name: str
    batches: Iterable[Any]
    loss_fn: LossFn
    parameters: Selectors
    lr: float
    lrs: Mapping[str, float] | None = None
    weight_decay: float = 0.0
    grad_clip: float | None = 1.0
    shuffle: bool = True
    schedule: Schedule | None = None
    optimizer_state: Mapping[str, Any] | None = None


class _PhaseState:
    """A phase at run time: optimiser, the parameters it owns and the seeded order of its batches."""

    def __init__(self, scar: Any, phase: Phase, seed: int, start_step: int = 0, total_steps: int = 0) -> None:
        self.phase = phase
        items = as_batches(phase.batches)
        if len(items) == 0:
            raise ValueError(f"{phase.name}: no batches to train on")
        self.batches = BatchCycle(items, seed, phase.shuffle)
        self.batches.skip(start_step)  # a later segment of a run continues the walk where the earlier one stopped
        self.optimizer = build_optimizer(
            scar, phase.parameters, phase.lr, lrs=phase.lrs, weight_decay=phase.weight_decay
        )
        self.rates = [group["lr"] for group in self.optimizer.param_groups]
        if phase.optimizer_state is not None:
            try:
                self.optimizer.load_state_dict(dict(phase.optimizer_state))
            except (KeyError, ValueError) as error:
                raise ValueError(
                    f"{phase.name}: the optimiser state does not belong to this selection of parameters ({error})"
                ) from error
        self.total_steps = total_steps
        self.parameters = [parameter for group in self.optimizer.param_groups for parameter in group["params"]]
        self.result = FitResult()

    def step(self, step: int, log: TrainLog | None) -> None:
        started = time.perf_counter()
        try:
            record = self._update(step)
        finally:
            self.result.seconds += time.perf_counter() - started
        if record is None:
            self.result.skipped += 1
            return
        self.result.history.append(record)
        if log is not None:
            log.log(self.phase.name, step, **record)

    def _update(self, step: int) -> dict[str, float] | None:
        """One optimiser step on the next batch; `None` when its loss carries no graph."""
        phase = self.phase
        scale = 1.0 if phase.schedule is None else float(phase.schedule(step, self.total_steps))
        for group, rate in zip(self.optimizer.param_groups, self.rates):
            group["lr"] = rate * scale
        self.optimizer.zero_grad(set_to_none=True)
        output = phase.loss_fn(self.batches.next())
        total, metrics, graph = 0.0, {}, False
        for part in output if isinstance(output, Iterator) else (output,):  # a generator: one graph at a time
            loss, found = part if isinstance(part, tuple) else (part, {})
            if loss.requires_grad:
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f"{phase.name}: non-finite loss at step {step}")
                loss.backward()
                graph = True
                total += float(loss.detach())
            metrics.update({key: float(value) for key, value in found.items()})
        if not graph:
            return None
        norm = None
        if phase.grad_clip is not None:
            norm = torch.nn.utils.clip_grad_norm_(self.parameters, phase.grad_clip)
        self.optimizer.step()
        record = {"loss": total, **metrics}
        if norm is not None:
            record["grad_norm"] = float(norm)
        if phase.schedule is not None:
            record["lr_scale"] = scale
        return record


def run_phases(
    scar: Any,
    phases: Sequence[Phase],
    steps: int,
    *,
    seed: int = 0,
    log: TrainLog | None = None,
    start_step: int = 0,
    total_steps: int | None = None,
    **config: Any,
) -> dict[str, FitResult]:
    """The training loop of every stage: `steps` rounds in which each phase takes one AdamW step, in order.

    A phase updates its own parameters with its own optimiser on its own batches. Before each sub-step exactly
    the parameters of that phase have `requires_grad` set, so its backward pass builds no graph for (and leaves no
    gradient on) the parameters of the other phases, and the forward of one phase sees the updates the previous
    one just made. With one phase this is plain training.

    `scar` is the module being trained: the adapter, or anything else with `parameters()` (a plain LoRA runs
    through this same loop; it needs no config, mode or random stream). The adapter is put in training mode with
    the `config` overrides applied (e.g. `explore_prob=0.1`, `relay_max_rows=320`); mode, overrides and
    `requires_grad` flags are restored afterwards. Batches are visited in seeded random order (`Phase.shuffle`) or
    cyclically. A batch whose loss carries no graph (e.g. nothing relayed) is skipped without an update.

    A run can be trained in segments, e.g. to checkpoint between them: `start_step` is the number of steps already
    done and `total_steps` the length of the whole run (default: this segment ends it). Steps are logged, and the
    learning-rate schedules evaluated, at their index in the whole run; the batch walk continues where the earlier
    segments stopped, and `FitResult.optimizer_state` carries the optimiser over. Returns `{phase name: FitResult}`.
    """
    names = [phase.name for phase in phases]
    if not phases or len(set(names)) != len(names):
        raise ValueError(f"phases need distinct names, got {names}")
    if start_step < 0 or steps < 0:
        raise ValueError(f"start_step and steps must not be negative, got {start_step} and {steps}")
    total = start_step + steps if total_steps is None else int(total_steps)
    seed_adapter(scar, seed + start_step)
    with preserved(scar, **config):
        states = [_PhaseState(scar, phase, seed + index, start_step, total) for index, phase in enumerate(phases)]
        if callable(getattr(scar, "train", None)):
            scar.train()
        active: _PhaseState | None = None
        try:
            for step in range(start_step, start_step + steps):
                for state in states:
                    if state is not active:
                        _enable_only(scar, state.parameters)
                        active = state
                    state.step(step, log)
        finally:
            release(scar)  # no gradient and no graph outlives the stage
    for state in states:
        state.result.optimizer_state = optimizer_state_to(state.optimizer.state_dict())
        if steps > 0 and state.result.steps == 0:
            warnings.warn(
                f"{state.phase.name}: no batch produced a differentiable loss; nothing was trained", stacklevel=2
            )
    return {state.phase.name: state.result for state in states}


def fit(
    scar: Any,
    batches: Iterable[Any],
    loss_fn: LossFn,
    *,
    parameters: Selectors,
    steps: int,
    lr: float,
    lrs: Mapping[str, float] | None = None,
    weight_decay: float = 0.0,
    grad_clip: float | None = 1.0,
    shuffle: bool = True,
    schedule: Schedule | None = None,
    optimizer_state: Mapping[str, Any] | None = None,
    start_step: int = 0,
    total_steps: int | None = None,
    seed: int = 0,
    log: TrainLog | None = None,
    stage: str = "train",
    **config: Any,
) -> FitResult:
    """Single-phase training: `steps` AdamW updates of the selected `parameters` on `loss_fn(batch)`.

    See `run_phases` for the loop (and for `start_step` / `total_steps`) and `Phase` for the other arguments.
    """
    phase = Phase(
        stage, batches, loss_fn, parameters, lr, lrs, weight_decay, grad_clip, shuffle, schedule, optimizer_state
    )
    return run_phases(
        scar, [phase], steps, seed=seed, log=log, start_step=start_step, total_steps=total_steps, **config
    )[stage]


# ---------------------------------------------------------------------------------------------- evaluation
@dataclass
class RelayUsage:
    """Relay accounting accumulated over forwards, from the adapter's telemetry."""

    tokens: int = 0
    gated: int = 0
    relayed: int = 0
    cycles: int = 0
    extra_expert_evals: int = 0
    multiple_sum: float = 0.0  # active-parameter multiple, weighted by tokens

    def add(self, scar: ScarMoE) -> None:
        telemetry = scar.last_telemetry
        if telemetry is None:
            return
        tokens = int(telemetry.valid.sum())
        self.tokens += tokens
        self.gated += int(telemetry.gated.sum())
        self.relayed += int(telemetry.relayed.sum())
        self.cycles += int(telemetry.cycles.sum())
        self.extra_expert_evals += int(telemetry.extra_expert_evals)
        self.multiple_sum += float(telemetry.active_param_multiple) * tokens

    def summary(self) -> dict[str, float | int]:
        tokens = max(self.tokens, 1)
        return {
            "gated_fraction": self.gated / tokens,
            "relay_fraction": self.relayed / tokens,
            "mean_cycles": self.cycles / max(self.relayed, 1),
            "extra_expert_evals": self.extra_expert_evals,
            "extra_expert_evals_per_token": self.extra_expert_evals / tokens,
            "active_param_multiple": self.multiple_sum / tokens if self.tokens else 1.0,
        }


def evaluate_lm(
    runner: Runner,
    scar: ScarMoE,
    batches: Iterable[Batch],
    *,
    mode: str | None = None,
    chunk: int = DEFAULT_CHUNK,
    use_cached: bool = True,
    **session: Any,
) -> dict[str, float | int]:
    """Next-token loss of the adapter against the frozen base model on the same tokens.

    The base pass runs in mode `off` (or is read from a cached per-token `nll` when `use_cached` and the batch has
    one), the adapter pass under `scar.session(mode, **session)` in eval mode. Reports both cross-entropies, the
    mean paired difference `delta = adapter - base` with its standard error and z-score, the same difference on
    the relayed tokens alone, and the relay usage from the telemetry (gated fraction, mean cycles, extra expert
    evaluations, active-parameter multiple). The LM head is applied `chunk` rows at a time; full logits never exist.
    """
    check_runner(scar, runner)
    count, base_sum, adapter_sum, diff_sum, diff_squares = 0, 0.0, 0.0, 0.0, 0.0
    relayed_count, relayed_sum = 0, 0.0
    usage = RelayUsage()
    with inference(scar):
        for batch in as_batches(batches):
            targets = lm_targets(batch)
            cached = batch.get("nll") if use_cached and batch.get("labels") is None else None
            if cached is not None:
                base = cached[targets != IGNORE_INDEX].double().cpu()
            else:
                with scar.session("off"):
                    base = label_nll(runner.lazy_logits(batch, grad=False), targets, chunk)[0].double().cpu()
            with scar.session(mode, **session):
                adapted, rows = label_nll(runner.lazy_logits(batch, grad=False), targets, chunk)
            adapted = adapted.double().cpu()
            usage.add(scar)
            diff = adapted - base
            count += diff.numel()
            base_sum += float(base.sum())
            adapter_sum += float(adapted.sum())
            diff_sum += float(diff.sum())
            diff_squares += float(diff.pow(2).sum())
            telemetry = scar.last_telemetry
            if telemetry is not None:
                relayed = telemetry.relayed.reshape(-1).cpu()[rows.cpu()]
                relayed_count += int(relayed.sum())
                relayed_sum += float(diff[relayed].sum())
    size = max(count, 1)
    delta = diff_sum / size
    variance = max(diff_squares - count * delta * delta, 0.0) / (count - 1) if count > 1 else 0.0
    error = math.sqrt(variance / size)
    return {
        "tokens": count,
        "base_ce": base_sum / size,
        "adapter_ce": adapter_sum / size,
        "delta": delta,
        "delta_se": error,
        "z": delta / error if error > 0.0 else 0.0,
        "relayed_tokens": relayed_count,
        "relayed_delta": relayed_sum / relayed_count if relayed_count else 0.0,
        **usage.summary(),
    }


__all__ = [
    "ALL_PARAMETERS",
    "LOSS_ROWS",
    "RELAY_ROWS",
    "ZONE_ROWS",
    "FitResult",
    "Phase",
    "RelayUsage",
    "Schedule",
    "TrainLog",
    "binary_auc",
    "build_optimizer",
    "check_runner",
    "count_parameters",
    "evaluate_lm",
    "fit",
    "frozen",
    "inference",
    "last_cycle",
    "lm_loss",
    "named_parameters",
    "optimizer_state_to",
    "organ_lock",
    "preserved",
    "record_calibration",
    "release",
    "resolve_parameters",
    "run_phases",
    "sampled_nll",
    "seed_adapter",
    "seed_everything",
    "select_parameters",
    "sequence_mean",
    "session_options",
    "session_parameters",
    "supports_session",
    "tensor_quantile",
    "to_jsonable",
    "token_entropy",
    "token_nll",
    "warmup_cosine",
    "write_json",
]
