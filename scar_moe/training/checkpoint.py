"""Checkpoints of a stage that is trained in segments, so that a restarted kernel continues instead of starting over.

A checkpoint is a directory with the adapter package (`adapter/`, written by `ScarMoE.save_pretrained`) and / or
a plain LoRA (`lora/`), and `state.pt`: the step reached, the optimiser state of the segment that ended there and
whatever else the caller needs to pick the run up again (the settings it was started with, running summaries).
It is replaced as a whole: a reader finds either the previous checkpoint or the new one, never half of each.

`train_in_segments` drives any of the stage functions that take `start_step` / `total_steps` /
`optimizer_state` (`train_answer_path`, `train_lora`, `train_distill_organ`, `train_critic`) through a run in
pieces and calls back after every piece, which is where a driver saves the checkpoint.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

STATE_FILE = "state.pt"
ADAPTER_DIR = "adapter"
LORA_DIR = "lora"
OPTIMIZER_STATE = "optimizer_state"  # key of the stage dictionaries and of the checkpoint state

SegmentFn = Callable[..., dict[str, Any]]  # (start_step=, steps=, total_steps=, optimizer_state=) -> stage metrics
AfterFn = Callable[[int, dict[str, Any], Any], Any]  # (steps done, metrics of the segment, optimiser state)


def _beside(path: Path, suffix: str) -> Path:
    return path.with_name(path.name + suffix)


def save_checkpoint(path: str | Path, state: Mapping[str, Any], *, scar: Any = None, lora: Any = None) -> Path:
    """Write a checkpoint directory: `state` (tensors and plain data) with the adapter and / or the LoRA.

    The directory is built next to `path` and swapped in, the previous checkpoint being kept until the new one is
    in place, so that an interruption at any moment leaves one complete checkpoint behind. The `"path"` entry a
    loaded state carries is not stored.
    """
    target = Path(path)
    fresh, old = _beside(target, ".new"), _beside(target, ".old")
    shutil.rmtree(fresh, ignore_errors=True)
    fresh.mkdir(parents=True)
    if scar is not None:
        scar.save_pretrained(fresh / ADAPTER_DIR)
    if lora is not None:
        lora.save(fresh / LORA_DIR)
    torch.save({key: value for key, value in state.items() if key != "path"}, fresh / STATE_FILE)
    shutil.rmtree(old, ignore_errors=True)
    if target.exists():
        os.replace(target, old)
    os.replace(fresh, target)
    shutil.rmtree(old, ignore_errors=True)
    return target


def find_checkpoint(path: str | Path) -> Path | None:
    """The complete checkpoint at `path`: the directory itself, or the previous one if the swap was interrupted."""
    target = Path(path)
    for candidate in (target, _beside(target, ".old")):
        if (candidate / STATE_FILE).is_file():
            return candidate
    return None


def load_checkpoint(path: str | Path) -> dict[str, Any] | None:
    """The state of the checkpoint at `path` (CPU tensors), with its directory under `"path"`; `None` if there is
    none. The adapter is at `state["path"] / "adapter"` (`ScarMoE.from_pretrained`), a LoRA at `/ "lora"`."""
    found = find_checkpoint(path)
    if found is None:
        return None
    state = torch.load(found / STATE_FILE, map_location="cpu")
    return {**state, "path": found}


def clear_checkpoint(path: str | Path) -> None:
    """Remove the checkpoint at `path` with everything a save may have left next to it."""
    target = Path(path)
    for candidate in (target, _beside(target, ".old"), _beside(target, ".new")):
        shutil.rmtree(candidate, ignore_errors=True)


def segment_ends(total_steps: int, segment: int | Sequence[int] | None, start_step: int = 0) -> list[int]:
    """The steps at which the pieces of a run from `start_step` end; the last one is `total_steps`.

    `segment` is the length of a piece (counted from `start_step`), `None` for one piece, or the ends themselves:
    an increasing list of steps, of which those after `start_step` and up to `total_steps` are used. Giving the
    ends makes two runs share their pieces whatever step each one is resumed from.
    """
    if total_steps < start_step or start_step < 0:
        raise ValueError(f"cannot train from step {start_step} to step {total_steps}")
    if segment is None:
        ends: list[int] = []
    elif isinstance(segment, int):
        if segment < 1:
            raise ValueError(f"segment must be at least 1 step, got {segment}")
        ends = list(range(start_step + segment, total_steps, segment))
    else:
        ends = [int(end) for end in segment]
        if any(later <= earlier for earlier, later in zip(ends, ends[1:])):
            raise ValueError(f"segment ends must increase, got {ends}")
        ends = [end for end in ends if start_step < end < total_steps]
    return [*ends, total_steps] if total_steps > start_step else []


def train_in_segments(
    train: SegmentFn,
    total_steps: int,
    segment: int | Sequence[int] | None = None,
    *,
    start_step: int = 0,
    optimizer_state: Any = None,
    after: AfterFn | None = None,
) -> list[dict[str, Any]]:
    """Run `train` from `start_step` to `total_steps` in pieces: of at most `segment` steps, or ending at the
    steps `segment` lists (`segment_ends`); `None` is one piece.

    Every piece is `train(start_step=..., steps=..., total_steps=total_steps, optimizer_state=...)`, a stage
    function with its other arguments bound. Its `"optimizer_state"` is taken out of the returned dictionary and
    handed to the next piece, so the pieces add up to the run an uninterrupted call would have made (same batch
    walk, same learning-rate curve, same optimiser). `after(steps done, metrics, optimiser state)` is called when
    a piece has ended: the place to save a checkpoint. If it returns `True` the run stops there (a time budget
    ran out; a later call with the saved step and optimiser state continues it). Returns the metrics of the
    pieces, in order.
    """
    step, state, pieces = int(start_step), optimizer_state, []
    for end in segment_ends(total_steps, segment, start_step):
        metrics = dict(train(start_step=step, steps=end - step, total_steps=total_steps, optimizer_state=state))
        state = metrics.pop(OPTIMIZER_STATE, None)
        step = end
        pieces.append(metrics)
        if after is not None and after(step, metrics, state) is True:
            break
    return pieces


__all__ = [
    "ADAPTER_DIR",
    "LORA_DIR",
    "OPTIMIZER_STATE",
    "STATE_FILE",
    "clear_checkpoint",
    "find_checkpoint",
    "load_checkpoint",
    "save_checkpoint",
    "segment_ends",
    "train_in_segments",
]
