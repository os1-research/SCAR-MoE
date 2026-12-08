"""Token batches for the training stages: builders on top of the data layer, targets, splits.

A batch is a dictionary of CPU tensors padded on the right (see `scar_moe.data.batching`): `input_ids`,
`attention_mask` and, depending on its use, `completion_mask` (prompt / completion data), `labels`, `domain`
(index into the adapter's domains), `ill_posed`, a nested `teacher` batch, cached base-model `entropy` / `nll`, and
the trunk state (`hidden`, or a `TrunkState` under `trunk`) when it comes from a trunk cache.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Generic, TypeVar

import torch
from torch import Tensor

from ..data.batching import Encode, encode_prompt_completion, encode_texts
from .chunked import IGNORE_INDEX

T = TypeVar("T")
Batch = Mapping[str, Any]

ILL_POSED = "ill_posed"  # batch key and data-layer label of an unanswerable prompt
DECISION_MASK = "decision_mask"  # batch key of an explicit (B, T) mask of the rows the brake decision is read on
DECISION_WINDOW = 8  # prompt tokens before the answer on which the brake decision is read 


# ---------------------------------------------------------------------------------------------- sequences of batches
class _Subset(Sequence[T]):
    """Lazy index view (keeps disk-backed batch sequences lazy)."""

    def __init__(self, items: Sequence[T], indices: Sequence[int]) -> None:
        self._items, self._indices = items, list(indices)

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, index: int) -> T:  # type: ignore[override]
        return self._items[self._indices[index]]


class Zipped(Sequence[tuple]):
    """Row-aligned sequences of batches read together, item by item (pairs of batches, batches with targets)."""

    def __init__(self, *sequences: Sequence[Any]) -> None:
        lengths = {len(sequence) for sequence in sequences}
        if len(lengths) != 1:
            raise ValueError(f"sequences of different lengths cannot be zipped: {sorted(lengths)}")
        self._sequences = sequences

    def __len__(self) -> int:
        return len(self._sequences[0])

    def __getitem__(self, index: int) -> tuple:  # type: ignore[override]
        return tuple(sequence[index] for sequence in self._sequences)


class Augmented(Sequence[dict]):
    """Batches with one more entry each, `key -> values[i]`, merged on access (disk-backed batches stay lazy)."""

    def __init__(self, batches: Sequence[Batch], key: str, values: Sequence[Any]) -> None:
        if len(batches) != len(values):
            raise ValueError(f"{len(values)} values for {len(batches)} batches")
        self._batches, self._key, self._values = batches, key, values

    def __len__(self) -> int:
        return len(self._batches)

    def __getitem__(self, index: int) -> dict:  # type: ignore[override]
        return {**self._batches[index], self._key: self._values[index]}


class Joined(Sequence[T]):
    """Several sequences of batches read as one, in the given order (disk-backed batches stay lazy)."""

    def __init__(self, *sequences: Sequence[T]) -> None:
        self._sequences = [sequence for sequence in sequences if len(sequence)]
        self._starts = [0]
        for sequence in self._sequences:
            self._starts.append(self._starts[-1] + len(sequence))

    def __len__(self) -> int:
        return self._starts[-1]

    def __getitem__(self, index: int) -> T:  # type: ignore[override]
        index = range(len(self))[index]
        part = next(i for i, start in enumerate(self._starts[1:]) if index < start)
        return self._sequences[part][index - self._starts[part]]


def as_batches(batches: Iterable[T]) -> Sequence[T]:
    """An indexable, re-iterable view of `batches`; one-shot iterators are materialised, sequences pass through."""
    return batches if isinstance(batches, Sequence) else list(batches)


def take_batches(batches: Iterable[T], count: int | None, seed: int | None = None) -> Sequence[T]:
    """At most `count` of the batches as a lazy view that keeps their order (`None`: all of them).

    Without a `seed` the chosen batches are spread evenly over the sequence, the first one included, which is a
    function of the two lengths alone; with a seed they are a seeded random choice. Nothing is read here, so a
    sequence of disk-backed batches (`shards.StepBatches`) is only opened when one of the chosen batches is used.
    """
    items = as_batches(batches)
    if count is None or count >= len(items):
        return items
    if count < 0:
        raise ValueError(f"count must not be negative, got {count}")
    if seed is None:
        chosen = sorted({(index * len(items)) // count for index in range(count)})
    else:
        order = torch.randperm(len(items), generator=torch.Generator().manual_seed(seed)).tolist()
        chosen = sorted(order[:count])
    return _Subset(items, chosen)


class BatchCycle(Generic[T]):
    """Endless walk over batches: a fresh seeded random order on every pass, or the given order when not shuffled."""

    def __init__(self, batches: Iterable[T], seed: int = 0, shuffle: bool = True) -> None:
        self.items = as_batches(batches)
        if len(self.items) == 0:
            raise ValueError("no batches to cycle through")
        self.shuffle = shuffle
        self._generator = torch.Generator().manual_seed(seed)
        self._order: list[int] = []

    def __len__(self) -> int:
        return len(self.items)

    def _advance(self) -> int:
        if not self._order:
            count = len(self.items)
            shuffled = torch.randperm(count, generator=self._generator).tolist()
            self._order = shuffled if self.shuffle else list(range(count))
        return self._order.pop(0)

    def next(self) -> T:
        return self.items[self._advance()]

    def skip(self, count: int) -> None:
        """Advance the walk by `count` batches without reading them (resuming a run that is trained in segments)."""
        for _ in range(count):
            self._advance()


def split_holdout(batches: Iterable[T], fraction: float = 0.2, seed: int = 0) -> tuple[Sequence[T], Sequence[T]]:
    """Seeded random `(train, held-out)` split holding out `fraction` of the batches (at least one).

    With fewer than two batches nothing can be held out and the second sequence is empty. Both sides keep the
    original order of the batches.
    """
    items = as_batches(batches)
    if not 0.0 < fraction < 1.0 or len(items) < 2:
        return items, _Subset(items, [])
    count = min(max(1, round(fraction * len(items))), len(items) - 1)
    order = torch.randperm(len(items), generator=torch.Generator().manual_seed(seed)).tolist()
    return _Subset(items, sorted(order[count:])), _Subset(items, sorted(order[:count]))


# ---------------------------------------------------------------------------------------------- masks and targets
def valid_mask(batch: Batch) -> Tensor:
    """Boolean `(B, T)` mask of the non-padding tokens."""
    mask = batch.get("attention_mask")
    if mask is None:
        return torch.ones_like(batch["input_ids"], dtype=torch.bool)
    return mask.bool()


def label_mask(batch: Batch, *, full: bool = False) -> Tensor:
    """Boolean `(B, T)` mask of the tokens that are prediction targets.

    Those are the tokens with a label in `batch["labels"]` (Hugging Face convention: same shape as the ids, `-100`
    to ignore) when present, else the completion span (`completion_mask`), else every non-padding token;
    `full=True` always takes every non-padding token.
    """
    labels = None if full else batch.get("labels")
    if labels is not None:
        return labels != IGNORE_INDEX
    keep = valid_mask(batch)
    span = None if full else batch.get("completion_mask")
    return keep if span is None else keep & span.bool().to(keep.device)


def lm_targets(batch: Batch, *, full: bool = False) -> Tensor:
    """Next-token targets aligned with the predicting position, `(B, T)` long with `IGNORE_INDEX` where unlabelled.

    `targets[b, t]` is the token at `t + 1` when that token is a prediction target (see `label_mask`).
    """
    ids = batch["input_ids"]
    labels = None if full else batch.get("labels")
    if labels is None:
        labels = torch.where(label_mask(batch, full=full), ids, torch.full_like(ids, IGNORE_INDEX))
    targets = torch.full_like(ids, IGNORE_INDEX)
    targets[:, :-1] = labels[:, 1:]
    return targets


def prediction_mask(batch: Batch) -> Tensor:
    """Boolean `(B, T)` mask of the positions whose logits are scored: those that predict a labelled token.

    For a prompt / completion batch this is the completion span shifted one step to the left: it starts on the last
    prompt token, the position that decides the first token of the answer.
    """
    return lm_targets(batch) != IGNORE_INDEX


def decision_mask(batch: Batch, window: int = DECISION_WINDOW) -> Tensor:
    """Boolean `(B, T)` mask of the `window` prompt tokens immediately before the answer of each sequence.

    The last of them is the last prompt token, which decides how the answer starts; none of them has read anything
    of the answer. At generation time this is where an answer (or an abstention) begins. A sequence whose answer
    starts at its first token has no such position.
    """
    if window < 1:
        raise ValueError(f"window must be at least 1, got {window}")
    scored = prediction_mask(batch)
    prompt = valid_mask(batch).to(scored.device) & ~label_mask(batch).to(scored.device)
    last = scored & (scored.long().cumsum(dim=-1) == 1) & prompt
    mask = last.clone()
    for shift in range(1, min(window, last.shape[1])):
        mask[:, :-shift] |= last[:, shift:]
    return mask & prompt


def decision_rows(batch: Batch, window: int = DECISION_WINDOW) -> Tensor:
    """The decision rows of a batch, `(B, T)` bool: its stored `decision_mask` when it carries one (legacy brake
    shards do), else the `window` prompt tokens before the answer (`decision_mask`)."""
    stored = batch.get(DECISION_MASK)
    return decision_mask(batch, window) if stored is None else stored.bool()


def first_targets(targets: Tensor, limit: int | None) -> Tensor:
    """`lm_targets`-style targets restricted to the first `limit` labelled positions of every sequence."""
    if limit is None:
        return targets
    if limit < 1:
        raise ValueError(f"limit must be at least 1, got {limit}")
    labelled = targets != IGNORE_INDEX
    keep = labelled & (labelled.long().cumsum(dim=-1) <= limit)
    return torch.where(keep, targets, torch.full_like(targets, IGNORE_INDEX))


def random_token_mask(batch: Batch, count: int, generator: torch.Generator | None = None) -> Tensor:
    """Boolean `(B, T)` mask of `count` non-padding tokens of the batch drawn uniformly at random (all if fewer)."""
    valid = valid_mask(batch)
    rows = valid.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
    if rows.numel() > count:
        rows = rows[torch.randperm(rows.numel(), generator=generator)[:count].to(rows.device)]
    mask = torch.zeros(valid.numel(), dtype=torch.bool, device=valid.device)
    return mask.index_fill_(0, rows, True).view(valid.shape)


def labelled_rows(targets: Tensor) -> Tensor:
    """Flat indices (ascending) of the labelled positions of `lm_targets`-style targets."""
    return (targets.reshape(-1) != IGNORE_INDEX).nonzero(as_tuple=False).squeeze(-1)


def sample_rows(
    rows: Tensor, limit: int | None, generator: torch.Generator | None = None, first: Tensor | None = None
) -> Tensor:
    """At most `limit` of the given flat row indices, ascending: the positions a loss is computed on.

    The choice is uniformly random, which keeps the subsampled mean an unbiased estimate of the mean over all rows.
    Rows that also occur in `first` are taken before any other (e.g. the relayed rows, to concentrate the loss on
    them when few tokens are relayed), uniformly within each group. `limit=None` keeps every row.
    """
    if limit is None or rows.numel() <= limit:
        return rows

    def draw(pool: Tensor, count: int) -> Tensor:
        return pool[torch.randperm(pool.numel(), generator=generator)[:count].to(pool.device)]

    if first is None:
        chosen = draw(rows, limit)
    else:
        preferred = torch.isin(rows, first.to(rows.device))
        head, tail = rows[preferred], rows[~preferred]
        chosen = draw(head, limit) if head.numel() >= limit else torch.cat([head, draw(tail, limit - head.numel())])
    return chosen.sort().values


def sub_batches(batch: Batch, size: int) -> list[dict[str, Any]]:
    """Split one batch into batches of at most `size` sequences (e.g. a 16-sequence trunk shard into training steps).

    Every tensor with one entry per sequence is sliced, nested batches included; a `TrunkState` is replaced by its
    sliced `hidden` (the runner rebuilds the layer arguments from the sliced ids). Records that are not aligned
    with the sequences, such as cached teacher targets (one row per answer token), cannot be split and are rejected.
    """
    if size < 1:
        raise ValueError(f"size must be at least 1, got {size}")
    if batch.get("teacher_targets") is not None:
        raise ValueError('batch entry "teacher_targets" is not aligned with the sequences and cannot be split')
    count = batch["input_ids"].shape[0]

    def cut(value: Any, rows: slice, key: str) -> Any:
        if isinstance(value, Tensor) and value.ndim > 0:
            if value.shape[0] != count:
                raise ValueError(f"batch entry {key!r} is not aligned with the {count} sequences and cannot be split")
            return value[rows]
        if isinstance(value, Mapping):
            return {name: cut(item, rows, f"{key}.{name}") for name, item in value.items()}
        return value

    source = {key: value for key, value in batch.items() if key not in ("trunk", "layer_kwargs")}
    trunk = batch.get("trunk")
    if trunk is not None:
        source.update(hidden=trunk.hidden, l_start=trunk.l_start)
    return [
        {key: cut(value, slice(start, start + size), key) for key, value in source.items()}
        for start in range(0, count, size)
    ]


class SplitBatches(Sequence[dict]):
    """Batches cut into training steps of at most `size` sequences each (`sub_batches`), read lazily.

    Disk-backed batches stay on disk: one parent batch is held at a time.
    """

    def __init__(self, batches: Sequence[Batch], size: int) -> None:
        if size < 1:
            raise ValueError(f"size must be at least 1, got {size}")
        self._batches, self._size = batches, size
        self._index = [
            (parent, part)
            for parent in range(len(batches))
            for part in range(-(-batches[parent]["input_ids"].shape[0] // size))
        ]
        self._held: tuple[int, list[dict[str, Any]]] | None = None

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, index: int) -> dict:  # type: ignore[override]
        parent, part = self._index[index]
        if self._held is None or self._held[0] != parent:
            self._held = (parent, sub_batches(self._batches[parent], self._size))
        return self._held[1][part]


def domain_targets(batch: Batch, domains: Sequence[str]) -> Tensor | None:
    """Per-sequence domain index `(B,)` from `batch["domain"]`, or `None` when the batch names no domain.

    `batch["domain"]` is one index or name for the whole batch, a tensor of indices, or a list with one name,
    index or `None` per sequence (what legacy shards store, so that a cache does not depend on the order of the
    adapter's domains). A sequence without a domain - `None`, a negative index, a name the adapter does not know -
    gets `IGNORE_INDEX` and takes no part in the mode-classifier loss.
    """
    domain = batch.get("domain")
    if domain is None:
        return None
    size = batch["input_ids"].shape[0]
    names = list(domains)

    def index_of(value: Any) -> int:
        if value is None:
            return IGNORE_INDEX
        if isinstance(value, str):
            return names.index(value) if value in names else IGNORE_INDEX
        return int(value)

    if isinstance(domain, str):
        if domain not in names:
            raise ValueError(f"unknown domain {domain!r}; known domains: {names}")
        domain = names.index(domain)
    if isinstance(domain, (list, tuple)):
        if len(domain) != size:
            raise ValueError(f"{len(domain)} domain labels for {size} sequences")
        labels = torch.tensor([index_of(value) for value in domain], dtype=torch.long)
    elif isinstance(domain, Tensor):
        labels = domain.reshape(-1).long().expand(size) if domain.numel() == 1 else domain.reshape(size).long()
    else:
        labels = torch.full((size,), int(domain), dtype=torch.long)
    labels = torch.where(labels < 0, torch.full_like(labels, IGNORE_INDEX), labels)
    if labels.numel() and int(labels.max()) >= len(names):
        raise ValueError(f"domain labels must index the {len(names)} domains {names}")
    return labels


# ---------------------------------------------------------------------------------------------- builders
def _groups(records: Iterable[T], size: int) -> list[list[T]]:
    items = list(records)
    return [items[start : start + size] for start in range(0, len(items), size)]


def lm_batches(
    domain_texts: Mapping[str, Sequence[str]],
    encode: Encode,
    batch_size: int,
    max_len: int,
    pad_id: int,
    domains: Sequence[str] | None = None,
) -> list[dict[str, Tensor]]:
    """Plain-text token batches with a per-sequence `domain` index into `domains` (default: the mapping's keys).

    Texts are dealt round-robin across the domains, so every batch mixes them: the mode classifier then sees
    balanced labels at each step.
    """
    names = list(domain_texts) if domains is None else list(domains)
    unknown = sorted(set(domain_texts) - set(names))
    if unknown:
        raise ValueError(f"texts for unknown domains {unknown}; known domains: {names}")
    longest = max((len(texts) for texts in domain_texts.values()), default=0)
    dealt = [
        (names.index(name), texts[index])
        for index in range(longest)
        for name, texts in domain_texts.items()
        if index < len(texts)
    ]
    batches = []
    for group in _groups(dealt, batch_size):
        batch = encode_texts([text for _, text in group], encode, max_len, pad_id)
        batch["domain"] = torch.tensor([label for label, _ in group], dtype=torch.long)
        batches.append(batch)
    return batches


def brake_batches(
    examples: Iterable[Any],
    encode: Encode,
    batch_size: int,
    max_len: int,
    pad_id: int,
    *,
    separator: str = "\n",
    min_prompt: int = DECISION_WINDOW,
) -> list[dict[str, Tensor]]:
    """Prompt / target batches from records with `prompt`, `target` and `label` (`"ill_posed"` / `"well_posed"`).

    The target (the answer of a well-posed prompt, the abstention of an ill-posed one) is the completion span;
    `ill_posed (B,)` marks the unanswerable prompts. The brake decision is read on the last prompt tokens, so up
    to `min_prompt` of them always survive: a target that leaves less room is cut at its end, where the data layer
    alone would keep a long target whole and drop the prompt.
    """
    if min_prompt < 0 or max_len - min_prompt < 1:
        raise ValueError(f"max_len={max_len} leaves no room for a target next to min_prompt={min_prompt} tokens")

    def tokens(text: str) -> list[int]:
        return [int(token) for token in encode(text)]

    batches = []
    for group in _groups(examples, batch_size):
        prompts = [example.prompt + separator for example in group]
        targets = [example.target for example in group]
        # The data layer encodes prompts and targets with one callable: it is handed one that cuts the targets.
        limits: dict[str, int] = {}
        for prompt, target in zip(prompts, targets):
            room = max_len - min(min_prompt, len(tokens(prompt)))
            limits[target] = min(limits.get(target, room), room)
        for prompt in prompts:
            limits.pop(prompt, None)  # a text that is also a prompt is never cut

        def limited(text: str, limits: dict[str, int] = limits) -> list[int]:
            ids = tokens(text)
            return ids[: limits.get(text, len(ids))]

        batch = encode_prompt_completion(
            [example.prompt for example in group], targets, limited, max_len, pad_id, separator=separator
        )
        batch[ILL_POSED] = torch.tensor([example.label == ILL_POSED for example in group], dtype=torch.bool)
        batches.append(batch)
    return batches


def trace_batches(
    examples: Iterable[Any],
    encode: Encode,
    batch_size: int,
    max_len: int,
    pad_id: int,
    *,
    teacher_max_len: int | None = None,
    separator: str = "\n",
) -> list[dict[str, Any]]:
    """Distillation batches from records with `question`, `trace` and `answer`.

    Each batch is the student's input (`question + answer`, the answer marked by `completion_mask`) and carries
    the teacher's input (`question + trace + answer`) as a nested batch under `"teacher"`. Both end with the same
    answer tokens; `teacher_max_len` (default `2 * max_len`) leaves room for the trace.
    """
    teacher_max_len = 2 * max_len if teacher_max_len is None else teacher_max_len
    batches = []
    for group in _groups(examples, batch_size):
        answers = [example.answer for example in group]
        batch: dict[str, Any] = encode_prompt_completion(
            [example.question for example in group], answers, encode, max_len, pad_id, separator=separator
        )
        batch["teacher"] = encode_prompt_completion(
            [f"{example.question}{separator}{example.trace}" for example in group],
            answers,
            encode,
            teacher_max_len,
            pad_id,
            separator=separator,
        )
        batches.append(batch)
    return batches
