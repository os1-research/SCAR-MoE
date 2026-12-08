"""Tokenizer-agnostic batching.

Every function takes a plain callable `encode(text) -> token ids`, so nothing here depends on the
tokenizer class of the backbone. The callable should not add special tokens of its own, because
prompts and completions are encoded separately and then joined.

Batches are dicts of CPU tensors padded on the right: `input_ids` (long), `attention_mask` (long,
1 on tokens and 0 on padding) and, for prompt/completion batches, `completion_mask` (bool, True on
the completion tokens: the label span and the span on which the relay is forced).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

from ._common import chunked

if TYPE_CHECKING:
    import torch

Encode = Callable[[str], Iterable[int]]
Batch = dict[str, "torch.Tensor"]
Ids = list[int]


class TripletBatch(NamedTuple):
    """Two batches aligned row by row: the same prompt followed by the valid or the flawed completion."""

    positive: Batch
    negative: Batch


def _ids(encode: Encode, text: str) -> Ids:
    return [int(token) for token in encode(text)]


def _check_max_len(max_len: int) -> None:
    if max_len < 1:
        raise ValueError(f"max_len must be at least 1, got {max_len}")


def _check_sizes(batch_size: int, max_len: int) -> None:
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    _check_max_len(max_len)


def _padded(rows: Sequence[Ids], pad_id: int, width: int | None = None) -> Batch:
    import torch

    width = max((len(row) for row in rows), default=0) if width is None else width
    input_ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(rows), width), dtype=torch.long)
    for index, row in enumerate(rows):
        input_ids[index, : len(row)] = torch.tensor(row, dtype=torch.long)
        attention_mask[index, : len(row)] = 1
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def _prompt_tail(prompt: Ids, room: int) -> Ids:
    """The last `room` prompt tokens: prompts are truncated from the left."""
    return prompt[max(len(prompt) - room, 0) :] if room > 0 else []


def _completion_batch(rows: Sequence[tuple[Ids, Ids]], pad_id: int, width: int | None = None) -> Batch:
    """Batch from `(prompt ids, completion ids)` rows that already respect the length limit."""
    import torch

    batch = _padded([prompt + completion for prompt, completion in rows], pad_id, width)
    completion_mask = torch.zeros_like(batch["attention_mask"], dtype=torch.bool)
    for index, (prompt, completion) in enumerate(rows):
        completion_mask[index, len(prompt) : len(prompt) + len(completion)] = True
    batch["completion_mask"] = completion_mask
    return batch


def encode_texts(texts: Iterable[str], encode: Encode, max_len: int, pad_id: int) -> Batch:
    """Encode texts into one batch; each is truncated to its first `max_len` tokens."""
    _check_max_len(max_len)
    return _padded([_ids(encode, text)[:max_len] for text in texts], pad_id)


def encode_prompt_completion(
    prompts: Sequence[str],
    completions: Sequence[str],
    encode: Encode,
    max_len: int,
    pad_id: int,
    *,
    separator: str = "",
) -> Batch:
    """Encode `prompt + separator` followed by `completion`, marking the completion tokens.

    A row longer than `max_len` loses prompt tokens from the left. The completion is cut (at its
    end) only when it alone exceeds `max_len`, in which case no prompt token is kept.
    """
    _check_max_len(max_len)
    if len(prompts) != len(completions):
        raise ValueError(f"got {len(prompts)} prompts for {len(completions)} completions")
    rows = []
    for prompt, completion in zip(prompts, completions):
        completion_ids = _ids(encode, completion)[:max_len]
        rows.append((_prompt_tail(_ids(encode, prompt + separator), max_len - len(completion_ids)), completion_ids))
    return _completion_batch(rows, pad_id)


def _triplet_batch(triplets: Sequence[Any], encode: Encode, max_len: int, pad_id: int, separator: str) -> TripletBatch:
    positives, negatives = [], []
    for triplet in triplets:
        positive = _ids(encode, triplet.positive)[:max_len]
        negative = _ids(encode, triplet.negative)[:max_len]
        # One prompt window for both rows, sized for the longer completion.
        prompt = _prompt_tail(_ids(encode, triplet.prompt + separator), max_len - max(len(positive), len(negative)))
        positives.append((prompt, positive))
        negatives.append((prompt, negative))
    width = max((len(prompt) + len(completion) for prompt, completion in positives + negatives), default=0)
    return TripletBatch(_completion_batch(positives, pad_id, width), _completion_batch(negatives, pad_id, width))


def triplet_batches(
    triplets: Iterable[Any],
    encode: Encode,
    batch_size: int,
    max_len: int,
    pad_id: int,
    *,
    separator: str = "\n",
) -> Iterator[TripletBatch]:
    """Yield `(positive, negative)` batches for objects with `prompt`, `positive` and `negative`.

    Row `i` of both batches comes from the same triplet and starts with exactly the same prompt
    tokens; both batches are padded to the same width, so they can be concatenated for one forward
    pass. The last pair of batches may hold fewer than `batch_size` rows.
    """
    _check_sizes(batch_size, max_len)
    return (_triplet_batch(chunk, encode, max_len, pad_id, separator) for chunk in chunked(triplets, batch_size))


def iter_batches(
    texts: Iterable[str],
    encode: Encode,
    batch_size: int,
    max_len: int,
    pad_id: int,
) -> Iterator[Batch]:
    """Yield `encode_texts` batches of up to `batch_size` texts from any iterable of texts."""
    _check_sizes(batch_size, max_len)
    return (encode_texts(chunk, encode, max_len, pad_id) for chunk in chunked(texts, batch_size))
