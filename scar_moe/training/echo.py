"""Relay echo : a training-free detector of ill-posed prompts, read from the relay itself.

It is the adapter-native form of the Neural Seismology probe (`scar_moe.eval.detectors.seismic_probe`). The probe
perturbs the residual state at a quarter of the depth and measures how far the perturbation carries; the echo
perturbs the *computation*: on the decision rows of a prompt (the last tokens before the answer) the relay zone is
computed once more with the anti-repeat term switched on, so that the router is pushed away from the experts pass 0
used - the same tokens, computed by other experts - and nothing else: no hint, no bridge, no falsifier, no relay
organ, no brake, no domain mask, no aim, one cycle. Where the model's state is well supported the second opinion
agrees with the first; where it hangs on few experts it moves. Three signals per prompt, all in float32:

    echo_angle  geodesic angle (chord form) between the zone output of pass 0 (`h_end0`) and the proposal of the
                cycle, mean over the decision rows
    echo_fresh  share of the expert slots of the cycle, over the zone layers, filled by an expert that pass 0 did
                not use at that layer and row, mean over the decision rows
    echo_fr     Fisher-Rao distance (Hellinger chord) between the next-token distributions at the last prompt
                position with the cycle committed at gain 1 and at gain 0

The first two are pooled exactly like the brake score of the runtime (mean over the decision rows of a sequence,
`NaN` for a sequence without one); the third is read where the answer starts. The formulas are the ones of
`scar_moe.eval.detectors` (`geodesic_angle`, `fisher_rao_distance`), so the echo and the seismic probe are
measured with the same ruler.

Nothing here is trained and nothing trained is used: `echo_session` runs any attached adapter - a fresh one, or a
trained package - as the mechanism above by overriding three configuration fields for the block and ablating
every learned path, and puts everything back. With `mode="off"` the same code measures the identity relay
(`bridge_init="zero"`): the cycle recomputes pass 0 and all three signals are zero up to rounding, which is the
unit test of the measurement. `mode="exclusive"` bars the experts of pass 0 instead of penalising them (every
slot is then fresh by construction, so only the angle and the distance say something).

Two ways to run it:

    relay_echo(scar, runner, batches)          from cached brake shards (head layout, `CachedTrunkRunner`)
    relay_echo_prompts(system, scar, prompts)  from prompts, through the first forward of a generation
                                               (`HFSystem.prefill` of the plain model: the full layout)

Both run two forwards per batch (gain 1, gain 0) and cost a relay over `window` rows per prompt.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from .batches import DECISION_WINDOW, Batch, as_batches, decision_rows
from .common import check_runner, inference, preserved
from .runner import Runner

if TYPE_CHECKING:
    from ..model import ScarMoE

ECHO_SIGNALS = ("echo_angle", "echo_fresh", "echo_fr")
ECHO_MODES = ("penalty", "exclusive", "off")  # `anti_repeat_mode` of the cycle; `off` is the identity relay
#: Configuration of the adapter while the echo runs: one cycle, on the decision rows and nowhere else.
ECHO_CONFIG = {"relay_scope": "decision", "t_max": 1}
#: Everything an adapter has learned, or would learn, is switched off: what is left is pass 0 and one recomputed
#: cycle whose router carries the anti-repeat term.
ECHO_ABLATE = ("masks", "organs", "hint", "bridge", "falsifier", "relay_organ", "aim", "brake")


def echo_names(mode: str = "penalty") -> tuple[str, ...]:
    """Names of the three signals under an anti-repeat mode: `ECHO_SIGNALS` for `penalty`, the mode of the work
    order, and `echo_<mode>_angle` ... for another one, so that two modes can stand in one table."""
    if mode == "penalty":
        return ECHO_SIGNALS
    return tuple(name.replace("echo_", f"echo_{mode}_", 1) for name in ECHO_SIGNALS)


@contextmanager
def echo_session(scar: ScarMoE, *, gain: float = 1.0, mode: str = "penalty", **rows: Any) -> Iterator[ScarMoE]:
    """The adapter as the relay echo runs it, for the forwards inside the block.

    gain: commit gain of the cycle (`rho`): 1 commits the proposal of the cycle on the decision rows, 0 commits
          pass 0, i.e. the base model.
    mode: `anti_repeat_mode` of the cycle (`ECHO_MODES`).
    rows: how the decision rows are named, as for `ScarMoE.session`: `decision_mask=(B, T) bool` for a harness
          that drives the layers (cached shards), or `decision_window=K` for a forward that starts a generation;
          `attention_mask` where the mask does not reach the adapter.

    Eval mode, hard decisions, no gradients; a `RelayTrace` of the forward is kept (`scar.last_trace`). The gain,
    the configuration and the mode of the module are put back on exit.
    """
    if mode not in ECHO_MODES:
        raise ValueError(f"mode must be one of {ECHO_MODES}, got {mode!r}")
    if "decision_mask" not in rows and not rows.get("decision_window"):
        raise ValueError("the echo is read on decision rows: pass decision_mask or decision_window")
    previous = scar.rho.detach().clone()
    with inference(scar), preserved(scar, **ECHO_CONFIG, anti_repeat_mode=mode):
        try:
            scar.rho.fill_(float(gain))
            with scar.session("auto", ablate=ECHO_ABLATE, debug=True, soft=False, **rows):
                yield scar
        finally:
            scar.rho.copy_(previous)


def echo_rows(scar: ScarMoE) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """`(angle (G,), fresh (G,), sequence (G,), decision (G,))` of the relayed rows of the forward that has just
    run under `echo_session`, float32 on the CPU: the angle between `h_end0` and the proposal of the cycle, the
    share of its expert slots that pass 0 did not use, the sequence of every row and whether it is a decision row.
    """
    from ..eval.detectors import geodesic_angle

    trace, outputs = scar.last_trace, scar.last_outputs
    if trace is None or outputs is None:
        raise RuntimeError("the adapter kept no trace of the forward: run it inside `echo_session`")
    if len(trace.cycles) != 1:
        raise RuntimeError(f"the echo is one relay cycle; the trace holds {len(trace.cycles)}")
    cycle = trace.cycles[0]
    count = trace.rows.numel()
    local = cycle.active.long().cpu()
    if local.numel() != count:
        raise RuntimeError(f"the cycle ran on {local.numel()} of the {count} relayed rows")
    angle = torch.full((count,), float("nan"))
    angle[local] = geodesic_angle(trace.h_end0.float().cpu().index_select(0, local), cycle.proposal.float().cpu())
    new = torch.zeros(count)
    slots = 0
    for layer, used in cycle.indices.items():
        used = used.long().cpu()  # (n, slots): the experts of the cycle at this layer
        before = trace.pass0_indices[layer].long().cpu().index_select(0, local)  # (n, top_k): those of pass 0
        new[local] += (used.unsqueeze(-1) != before.unsqueeze(-2)).all(dim=-1).sum(dim=-1).float()
        slots += used.shape[-1]
    fresh = new / max(slots, 1)
    sequence = (trace.rows.long().cpu() // int(outputs.seq_len)).long()
    decision = getattr(outputs, "decision", None)
    decision = torch.ones(count, dtype=torch.bool) if decision is None else decision.bool().cpu()
    return angle, fresh, sequence, decision


def echo_pooled(scar: ScarMoE) -> tuple[Tensor, Tensor]:
    """`(echo_angle (B,), echo_fresh (B,))` of the forward that has just run under `echo_session`: the mean over
    the decision rows of every sequence, as the runtime pools its brake score; `NaN` for a sequence without one."""
    angle, fresh, sequence, decision = echo_rows(scar)
    size = int(scar.last_outputs.batch_size)
    sequence = sequence[decision]
    count = torch.zeros(size).index_add_(0, sequence, torch.ones(sequence.numel()))
    pooled = []
    for values in (angle, fresh):
        total = torch.zeros(size).index_add_(0, sequence, values[decision].float())
        pooled.append(torch.where(count > 0, total / count.clamp_min(1.0), torch.full((size,), float("nan"))))
    return pooled[0], pooled[1]


def _last_prompt(mask: Tensor) -> Tensor:
    """Index of the last decision row of every sequence `(B,)`, -1 where a sequence has none."""
    mask = mask.long().cpu()
    return (mask * torch.arange(1, mask.shape[1] + 1)).amax(dim=-1) - 1


def relay_echo(
    scar: ScarMoE,
    runner: Runner,
    batches: Iterable[Batch],
    *,
    window: int = DECISION_WINDOW,
    mode: str = "penalty",
) -> dict[str, Tensor]:
    """The relay echo of every prompt of brake batches (cached shards): `{echo_angle, echo_fresh, echo_fr}`, each
    `(N,)` float32 on the CPU in the order of the prompts, `NaN` for a prompt without decision rows.

    The decision rows are those of the batch (`decision_mask`, or the `window` prompt tokens before the target),
    as for `critic.collect_prompt_scores`, whose order this follows. Two forwards per batch: the cycle committed
    at gain 1, where the trace is read, and at gain 0; the next-token distributions at the last prompt token of
    the two give `echo_fr`. Names: `echo_names(mode)`.
    """
    from ..eval.detectors import fisher_rao_distance

    check_runner(scar, runner)
    parts: dict[str, list[Tensor]] = {name: [] for name in ECHO_SIGNALS}
    for batch in as_batches(batches):
        mask = decision_rows(batch, window)
        last = _last_prompt(mask)
        where = last.clamp_min(0)
        logits = []
        for gain in (1.0, 0.0):
            with echo_session(scar, gain=gain, mode=mode, decision_mask=mask):
                lazy = runner.lazy_logits(batch, grad=False)
                hidden = lazy.hidden
                picked = hidden[torch.arange(hidden.shape[0], device=hidden.device), where.to(hidden.device)]
                logits.append(lazy.head(picked).float().cpu())
                if gain:
                    angle, fresh = echo_pooled(scar)
        distance = fisher_rao_distance(logits[0], logits[1]).float()
        parts["echo_angle"].append(angle)
        parts["echo_fresh"].append(fresh)
        parts["echo_fr"].append(torch.where(last >= 0, distance, torch.full_like(distance, float("nan"))))
    if not parts["echo_angle"]:
        raise ValueError("no brake batches to read the relay echo of")
    return {new: torch.cat(parts[name]) for name, new in zip(ECHO_SIGNALS, echo_names(mode))}


def relay_echo_prompts(
    system: Any,
    scar: ScarMoE,
    prompts: Sequence[Sequence[int]],
    *,
    window: int = DECISION_WINDOW,
    mode: str = "penalty",
    chunk: int = 64,
) -> dict[str, list[float]]:
    """The relay echo of prompts given as token ids, through the first forward of a generation.

    system: an `scar_moe.eval.system.HFSystem` over the model the adapter is attached to, *without* an `activate`
            of its own (the session is opened here): its `prefill` batches and pads the prompts as a generation
            does, so the adapter sees what it sees when the prompt is answered.
    chunk:  prompts per pair of passes; the next-token logits of one pass over a chunk are held in memory
            (64 prompts of a 248,320-token vocabulary: 64 MB).

    Returns `{echo_angle: [...], echo_fresh: [...], echo_fr: [...]}` in the order of `prompts` (names:
    `echo_names(mode)`); the decision rows are the last `window` tokens of every prompt.
    """
    from ..eval.detectors import fisher_rao_distance

    if getattr(system, "activate", None) is not None:
        raise ValueError("relay_echo_prompts opens the adapter's session itself: pass the plain model's system")
    if chunk < 1:
        raise ValueError("chunk must be positive")
    prompts = [[int(token) for token in prompt] for prompt in prompts]
    found: dict[str, list[float]] = {name: [float("nan")] * len(prompts) for name in ECHO_SIGNALS}
    order = sorted(range(len(prompts)), key=lambda index: (-len(prompts[index]), index))

    def read_cycle(context: Any, logits: Tensor) -> list[tuple[float, float, Tensor]]:
        angle, fresh = echo_pooled(scar)
        return [(float(angle[row]), float(fresh[row]), logits[row].float().cpu()) for row in range(logits.shape[0])]

    def read_base(context: Any, logits: Tensor) -> list[Tensor]:
        return [logits[row].float().cpu() for row in range(logits.shape[0])]

    for start in range(0, len(order), chunk):
        part = order[start : start + chunk]
        texts = [prompts[index] for index in part]
        with echo_session(scar, gain=1.0, mode=mode, decision_window=window):
            cycle = system.prefill(texts, read_cycle)
        with echo_session(scar, gain=0.0, mode=mode, decision_window=window):
            base = system.prefill(texts, read_base)
        distance = fisher_rao_distance(torch.stack([row[2] for row in cycle]), torch.stack(base)).tolist()
        for index, (angle, fresh, _), value in zip(part, cycle, distance):
            found["echo_angle"][index], found["echo_fresh"][index], found["echo_fr"][index] = angle, fresh, value
    return {new: found[name] for name, new in zip(ECHO_SIGNALS, echo_names(mode))}


__all__ = [
    "ECHO_ABLATE",
    "ECHO_CONFIG",
    "ECHO_MODES",
    "ECHO_SIGNALS",
    "echo_names",
    "echo_pooled",
    "echo_rows",
    "echo_session",
    "relay_echo",
    "relay_echo_prompts",
]
