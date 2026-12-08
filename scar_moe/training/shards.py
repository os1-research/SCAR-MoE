"""Trunk shards for legacy: batches stored with their state at `l_start` *and* the layer arguments, cut into steps.

A shard is one `torch.save` file holding a batch of right-padded sequences (at most 16 of them, a trunk state costs
16 KB per token in bfloat16), or a `(positive, negative)` pair of row-aligned batches. Compared with
`runner.TrunkCache` it differs in what training on the real model needs:

- the decoder-layer arguments captured with the state (`layer_kwargs`: position embeddings, padding masks) are
  stored too. In the head-only layout the embedding table is not resident, so they cannot be rebuilt from the ids;
- a shard is written atomically and named by the caller, so that an interrupted build resumes by skipping the
  files that exist;
- a shard is cut into training steps by a *token* budget (`StepBatches`): sequences of very different length give
  steps of about the same cost, and whatever is aligned with the answer tokens instead of the sequences (the
  cached teacher distribution) is cut along.

Batches read back from a shard are ordinary batches for `CachedTrunkRunner`.
"""

from __future__ import annotations

import json
import os
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from ..backbone import attached_adapter
from ..data.batching import TripletBatch
from .batches import Batch, lm_targets, valid_mask
from .chunked import DEFAULT_CHUNK, token_entropy, token_nll
from .runner import CachedTrunkRunner, TrunkState, capture_trunk, default_l_start

SHARD_FORMAT = "scar-moe-shard"
MANIFEST = "manifest.json"
MAX_SEQUENCES = 16  # sequences per shard and per step
PAIR_KEYS = ("positive", "negative")
ANSWER_OFFSETS = "answer_offsets"  # (B + 1,) rows of `teacher_targets` that belong to each sequence
TEACHER_TARGETS = "teacher_targets"
_NOT_STORED = frozenset({"trunk", "layer_kwargs", "hidden", "l_start"})

Rows = slice | Sequence[int] | Tensor


# ---------------------------------------------------------------------------------------------- building
def _cpu(value: Any) -> Any:
    """CPU copy of tensors inside nested dictionaries / tuples; everything else is kept as it is."""
    if isinstance(value, Tensor):
        return value.detach().cpu()
    if isinstance(value, Mapping):
        return {key: _cpu(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_cpu(item) for item in value)
    return value


def trunk_shard(
    model: nn.Module,
    batch: Batch,
    l_start: int | None = None,
    *,
    annotate: bool = False,
    chunk: int = DEFAULT_CHUNK,
) -> dict[str, Any]:
    """The batch as a storable dictionary of CPU tensors with its trunk state.

    `hidden (B, T, hc*d)` is the state entering layer `l_start` in the backbone dtype and `layer_kwargs` the
    arguments the decoder layers were called with; `ids` and `attention_mask` are the tokens; every other entry of
    the batch is carried along. With `annotate`, the frozen base model's next-token `entropy` and `nll` at every
    position are added (the targets of the gate and the exit probe). The base model is what runs: an attached
    adapter is switched off for the capture.
    """
    l_start = default_l_start(model) if l_start is None else int(l_start)
    scar = attached_adapter(model)
    with scar.session("off") if scar is not None else nullcontext():
        trunk = capture_trunk(model, batch["input_ids"], batch.get("attention_mask"), l_start)
        shard = {("ids" if key == "input_ids" else key): _cpu(value) for key, value in batch.items()}
        shard = {key: value for key, value in shard.items() if key not in _NOT_STORED and value is not None}
        shard["attention_mask"] = valid_mask(batch).long().cpu()
        shard["hidden"] = trunk.hidden.cpu()
        shard["layer_kwargs"] = _cpu(trunk.layer_kwargs)
        shard["l_start"] = l_start
        if annotate:
            with torch.no_grad():  # the backbone may not be frozen here: nothing stored may carry a graph
                logits = CachedTrunkRunner(model, l_start).lazy_logits({**batch, "trunk": trunk}, grad=False)
                shard["entropy"] = token_entropy(logits, chunk).cpu()
                shard["nll"] = token_nll(logits, lm_targets(batch, full=True), chunk).cpu()
    shard["format"] = SHARD_FORMAT
    return shard


def pair_shard(positive: Mapping[str, Any], negative: Mapping[str, Any], **extra: Any) -> dict[str, Any]:
    """Two row-aligned shards (the same prompts with the valid and with the flawed completion) as one file."""
    return {"format": SHARD_FORMAT, "positive": dict(positive), "negative": dict(negative), **extra}


def save_shard(path: str | Path, shard: Mapping[str, Any]) -> Path:
    """Write a shard atomically: the file either exists completely or not at all."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f"{target.name}.{os.getpid()}.partial")  # per process: builders may share a directory
    torch.save(dict(shard), partial)
    os.replace(partial, target)
    return target


def _as_batch(shard: Mapping[str, Any]) -> dict[str, Any]:
    batch = {("input_ids" if key == "ids" else key): value for key, value in shard.items() if key != "format"}
    batch.setdefault("attention_mask", torch.ones_like(batch["input_ids"]))
    return batch


def as_batch(shard: Mapping[str, Any]) -> dict[str, Any] | TripletBatch:
    """The batch (or the `(positive, negative)` pair of batches) a shard dictionary stands for."""
    if all(key in shard for key in PAIR_KEYS):
        shared = {key: value for key, value in shard.items() if key not in (*PAIR_KEYS, "format")}
        return TripletBatch(*({**_as_batch(shard[key]), **shared} for key in PAIR_KEYS))
    return _as_batch(shard)


def load_shard(path: str | Path) -> dict[str, Any] | TripletBatch:
    """Read a shard file as a batch for `CachedTrunkRunner` (`ids` comes back as `input_ids`)."""
    return as_batch(torch.load(Path(path), map_location="cpu"))


# ---------------------------------------------------------------------------------------------- slicing
def _first(batch: Any) -> Mapping[str, Any]:
    return batch[0] if isinstance(batch, tuple) else batch


def batch_size(batch: Any) -> int:
    """Number of sequences in a batch (or in each batch of a pair)."""
    return int(_first(batch)["input_ids"].shape[0])


def sequence_lengths(batch: Any) -> list[int]:
    """Non-padding tokens of every sequence; for a pair of batches, the longer of the two rows."""
    if isinstance(batch, tuple):
        return [max(lengths) for lengths in zip(*(sequence_lengths(part) for part in batch))]
    return valid_mask(batch).sum(dim=-1).tolist()


def _indices(rows: Rows, count: int) -> tuple[slice | Tensor, list[int]]:
    """The row selection as something a tensor can be indexed with, and as a list of indices."""
    if isinstance(rows, slice):
        return rows, list(range(count))[rows]
    index = torch.as_tensor(rows, dtype=torch.long).reshape(-1)
    chosen = index.tolist()
    if any(not 0 <= row < count for row in chosen):
        raise IndexError(f"rows {chosen} are outside the {count} sequences of the batch")
    return index, chosen


def slice_batch(batch: Any, rows: Rows) -> Any:
    """The selected sequences of a batch (a slice, or a list / tensor of row indices), ready for a runner.

    Everything with one entry per sequence is cut: tensors, lists, nested batches, the trunk state and the layer
    arguments stored with it (they are batch-first). `teacher_targets`, which holds one row per *answer token*, is
    cut along through `answer_offsets`. A pair of batches is cut row by row. The padded width is kept.
    """
    if isinstance(batch, tuple):
        parts = [slice_batch(part, rows) for part in batch]
        return type(batch)(*parts) if hasattr(batch, "_fields") else tuple(parts)  # a named pair stays one
    count = batch_size(batch)
    index, chosen = _indices(rows, count)

    def cut(value: Any) -> Any:
        if isinstance(value, Tensor):
            return value[index] if value.ndim > 0 and value.shape[0] == count else value
        if isinstance(value, Mapping):
            return {name: cut(item) for name, item in value.items()}
        if isinstance(value, tuple):
            return tuple(cut(item) for item in value)
        if isinstance(value, list):
            return [value[row] for row in chosen] if len(value) == count else value
        return value

    source = {key: value for key, value in batch.items() if key not in ("trunk", TEACHER_TARGETS, ANSWER_OFFSETS)}
    trunk = batch.get("trunk")
    if isinstance(trunk, TrunkState):
        source.update(hidden=trunk.hidden, layer_kwargs=trunk.layer_kwargs, l_start=trunk.l_start)
    result = {key: cut(value) for key, value in source.items()}
    teacher = batch.get(TEACHER_TARGETS)
    if teacher is not None:
        offsets = batch.get(ANSWER_OFFSETS)
        if offsets is None:
            raise ValueError(f'a batch with "{TEACHER_TARGETS}" can only be cut when it carries "{ANSWER_OFFSETS}"')
        bounds = offsets.tolist()
        spans = [(bounds[row], bounds[row + 1]) for row in chosen]
        keep = torch.cat([torch.arange(start, stop) for start, stop in spans]) if spans else torch.zeros(0).long()
        total = int(offsets[-1])
        result[TEACHER_TARGETS] = {
            name: value[keep.to(value.device)] if isinstance(value, Tensor) and value.shape[:1] == (total,) else value
            for name, value in teacher.items()
        }
        sizes = torch.tensor([stop - start for start, stop in spans], dtype=torch.long)
        result[ANSWER_OFFSETS] = torch.cat([torch.zeros(1, dtype=torch.long), sizes.cumsum(0)])
    return result


def step_slices(lengths: Sequence[int], max_tokens: int, max_sequences: int = MAX_SEQUENCES) -> list[slice]:
    """Consecutive runs of sequences that fit a step: `count * longest <= max_tokens`, at most `max_sequences`.

    A sequence longer than the budget still gets a step of its own.
    """
    if max_tokens < 1 or max_sequences < 1:
        raise ValueError(f"max_tokens and max_sequences must be at least 1, got {max_tokens} and {max_sequences}")
    slices, start, longest = [], 0, 0
    for index, length in enumerate(lengths):
        widest = max(longest, int(length))
        if index > start and ((index - start + 1) * widest > max_tokens or index - start >= max_sequences):
            slices.append(slice(start, index))
            start, widest = index, int(length)
        longest = widest
    if len(lengths) > start:
        slices.append(slice(start, len(lengths)))
    return slices


def plan_shards(lengths: Sequence[int], max_tokens: int, max_sequences: int = MAX_SEQUENCES) -> list[list[int]]:
    """Indices of sequences grouped into shards: sorted by length (ties by index), then cut by `step_slices`.

    Sorting keeps the padding of a shard small and makes the plan a function of the lengths alone, which is what
    lets an interrupted build recognise the shards it has already written.
    """
    order = sorted(range(len(lengths)), key=lambda index: (lengths[index], index))
    slices = step_slices([lengths[index] for index in order], max_tokens, max_sequences)
    return [order[rows] for rows in slices]


# ---------------------------------------------------------------------------------------------- reading
class ShardFiles(Sequence[Any]):
    """Shard files read lazily as batches; the `keep` most recently used ones stay in memory.

    `lengths[i]` (the sequence lengths of shard `i`, e.g. from the manifest) lets `StepBatches` plan the steps
    without opening a single file.
    """

    def __init__(
        self,
        paths: Iterable[str | Path],
        *,
        lengths: Sequence[Sequence[int]] | None = None,
        keep: int = 4,
        loader: Callable[[Path], Any] = load_shard,
    ) -> None:
        self.paths = [Path(path) for path in paths]
        if lengths is not None and len(lengths) != len(self.paths):
            raise ValueError(f"{len(lengths)} length records for {len(self.paths)} shards")
        self._lengths = None if lengths is None else [list(item) for item in lengths]
        self._keep, self._loader = max(int(keep), 1), loader
        self._held: OrderedDict[int, Any] = OrderedDict()

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> Any:  # type: ignore[override]
        index = range(len(self.paths))[index]
        if index in self._held:
            self._held.move_to_end(index)
            return self._held[index]
        batch = self._loader(self.paths[index])
        self._held[index] = batch
        while len(self._held) > self._keep:
            self._held.popitem(last=False)
        return batch

    def lengths(self, index: int) -> list[int]:
        if self._lengths is not None:
            return self._lengths[index]
        return sequence_lengths(self[index])

    def subset(self, count: int | None) -> ShardFiles:
        """The first `count` shards (all of them for `None`), with their own small memory."""
        if count is None or count >= len(self.paths):
            return self
        lengths = None if self._lengths is None else self._lengths[:count]
        return ShardFiles(self.paths[:count], lengths=lengths, keep=self._keep, loader=self._loader)


class StepBatches(Sequence[Any]):
    """Shards cut into training steps under a token budget (`step_slices`), read lazily.

    `shards` is a `ShardFiles` or any sequence of batches / pairs of batches; with a `ShardFiles` that knows the
    sequence lengths (from the manifest) no file is opened before its first step is asked for.
    """

    def __init__(self, shards: Sequence[Any], max_tokens: int, max_sequences: int = MAX_SEQUENCES) -> None:
        self._shards = shards
        self.max_tokens, self.max_sequences = int(max_tokens), int(max_sequences)
        lengths_of = getattr(shards, "lengths", None)
        self._index = [
            (shard, rows)
            for shard in range(len(shards))
            for rows in step_slices(
                lengths_of(shard) if callable(lengths_of) else sequence_lengths(shards[shard]),
                self.max_tokens,
                self.max_sequences,
            )
        ]

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, index: int) -> Any:  # type: ignore[override]
        shard, rows = self._index[index]
        return slice_batch(self._shards[shard], rows)

    def heaviest(self) -> int:
        """Index of the step with the most padded tokens: the one to probe the memory of a stage with."""
        lengths_of = getattr(self._shards, "lengths", None)

        def tokens(item: tuple[int, slice]) -> int:
            shard, rows = item
            lengths = lengths_of(shard) if callable(lengths_of) else sequence_lengths(self._shards[shard])
            chosen = lengths[rows]
            return len(chosen) * max(chosen, default=0)

        return max(range(len(self._index)), key=lambda index: tokens(self._index[index]))


# ---------------------------------------------------------------------------------------------- manifest
def write_manifest(root: str | Path, shards: Sequence[Mapping[str, Any]], **meta: Any) -> Path:
    """Write `manifest.json`: one record per shard (`file`, `split`, `lengths`, ...) plus build settings."""
    target = Path(root) / MANIFEST
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f"{target.name}.{os.getpid()}.partial")
    partial.write_text(json.dumps({"format": SHARD_FORMAT, **meta, "shards": list(shards)}, indent=1) + "\n")
    os.replace(partial, target)
    return target


def read_manifest(root: str | Path) -> dict[str, Any] | None:
    path = Path(root) / MANIFEST
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def shard_files(root: str | Path, split: str | None = None, *, keep: int = 4) -> ShardFiles:
    """The shards of a directory, in manifest order (file-name order without a manifest), optionally one split.

    Only complete files are returned: a shard the manifest lists but the build has not written yet is left out.
    """
    root = Path(root)
    manifest = read_manifest(root)
    if manifest is None:
        pattern = "*.pt" if split is None else f"{split}_*.pt"
        return ShardFiles(sorted(root.glob(pattern)), keep=keep)
    records = [
        record
        for record in manifest["shards"]
        if (split is None or record.get("split") == split) and (root / record["file"]).is_file()
    ]
    lengths = [record["lengths"] for record in records] if all("lengths" in record for record in records) else None
    return ShardFiles([root / record["file"] for record in records], lengths=lengths, keep=keep)


__all__ = [
    "ANSWER_OFFSETS",
    "MANIFEST",
    "MAX_SEQUENCES",
    "SHARD_FORMAT",
    "TEACHER_TARGETS",
    "ShardFiles",
    "StepBatches",
    "as_batch",
    "batch_size",
    "load_shard",
    "pair_shard",
    "plan_shards",
    "read_manifest",
    "save_shard",
    "sequence_lengths",
    "shard_files",
    "slice_batch",
    "step_slices",
    "trunk_shard",
    "write_manifest",
]
