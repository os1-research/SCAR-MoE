"""Row-chunked float32 math on vocabulary logits.

The real vocabulary has 248,320 entries and the backbone runs in bfloat16: `(B*T, V)` logits take about 2 GB for
16 x 256 tokens, a float32 copy (or its log-softmax) twice that, and autograd would keep several of them alive
beside 33 GB of weights on a 40 GB card. Two rules follow, and everything here obeys them:

- at most `chunk` rows are cast to float32 at a time, in the forward pass and (see `rowwise`) in the backward pass,
  which re-evaluates each chunk instead of storing float32 intermediates;
- with `LazyLogits` the logits themselves are never materialised either: the LM head is applied to `chunk` rows of
  the final hidden state at a time, so the largest tensor autograd needs is the `(B*T, d)` gradient of that state.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.autograd.function import once_differentiable

DEFAULT_CHUNK = 256
IGNORE_INDEX = -100

Head = Callable[[Tensor], Tensor]
RowFn = Callable[..., Any]  # (float32 logits rows, *aux rows) -> per-row tensor, or a tuple of them


@dataclass(frozen=True)
class LazyLogits:
    """Vocabulary logits defined as `head(hidden)` and only ever evaluated row chunk by row chunk.

    `hidden` is the final hidden state `(..., d)` and `head` the frozen LM head. The functions of this module accept
    it wherever they accept a logits tensor.
    """

    hidden: Tensor
    head: Head

    def materialize(self) -> Tensor:
        """The full logits tensor `(..., V)`; only for small inputs."""
        return self.head(self.hidden)


Logits = Tensor | LazyLogits


def _rows_of(logits: Logits) -> tuple[Tensor, Head | None, torch.Size]:
    """`(source rows (N, d or V), head or None, leading shape)` of a logits tensor or a lazy one."""
    if isinstance(logits, LazyLogits):
        hidden = logits.hidden
        return hidden.reshape(-1, hidden.shape[-1]), logits.head, hidden.shape[:-1]
    return logits.reshape(-1, logits.shape[-1]), None, logits.shape[:-1]


def _block(source: Tensor, rows: Tensor | None, start: int, chunk: int) -> Tensor:
    if rows is None:
        return source[start : start + chunk]
    return source.index_select(0, rows[start : start + chunk])


def _apply(fn: RowFn, block: Tensor, head: Head | None, aux: tuple[Tensor, ...], start: int, chunk: int) -> Any:
    """`fn` on one chunk: float32 logits of the block and the matching rows of every aux tensor."""
    logits = block if head is None else head(block)  # a head on another device moves the block there itself
    return fn(logits.float(), *(a[start : start + chunk].to(logits.device) for a in aux))


def map_rows(
    source: Tensor,
    fn: RowFn,
    *aux: Tensor,
    rows: Tensor | None = None,
    chunk: int = DEFAULT_CHUNK,
    head: Head | None = None,
) -> Any:
    """Apply `fn(logits_rows.float(), *aux_rows)` to `chunk` rows at a time and concatenate the results.

    `source` is `(N, V)` logits, or `(N, d)` hidden states that `head` turns into logits chunk by chunk. `rows`
    optionally selects (and orders) the rows to visit; every `aux` tensor is aligned with the visited rows. `fn`
    may return one tensor or a tuple of tensors, each with one entry per row.
    """
    count = source.shape[0] if rows is None else rows.numel()
    pieces = []
    for start in range(0, max(count, 1), chunk):  # an empty input is still evaluated once, for the output shape
        pieces.append(_apply(fn, _block(source, rows, start, chunk), head, aux, start, chunk))
    if isinstance(pieces[0], tuple):
        return tuple(torch.cat(part) for part in zip(*pieces))
    return torch.cat(pieces)


class _Rowwise(torch.autograd.Function):
    """`map_rows` with a backward pass that recomputes each chunk, so no float32 intermediate outlives its chunk."""

    @staticmethod
    def forward(
        ctx: Any, source: Tensor, fn: RowFn, chunk: int, head: Head | None, rows: Tensor | None, *aux: Tensor
    ) -> Tensor:
        ctx.fn, ctx.chunk, ctx.head = fn, chunk, head
        ctx.save_for_backward(source, rows, *aux)
        return map_rows(source, fn, *aux, rows=rows, chunk=chunk, head=head)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor | None, ...]:
        source, rows, *aux = ctx.saved_tensors
        chunk, head = ctx.chunk, ctx.head
        grad = torch.zeros_like(source)
        count = source.shape[0] if rows is None else rows.numel()
        for start in range(0, count, chunk):
            with torch.enable_grad():
                leaf = _block(source, rows, start, chunk).detach().requires_grad_(True)
                values = _apply(ctx.fn, leaf, head, tuple(aux), start, chunk)
                weights = grad_output[start : start + chunk].to(values.device)
                (piece,) = torch.autograd.grad(values, leaf, weights, allow_unused=True)
            if piece is None:
                continue
            if rows is None:
                grad[start : start + chunk] = piece.to(grad)
            else:
                grad.index_add_(0, rows[start : start + chunk], piece.to(grad))
        return (grad, None, None, None, None, *(None for _ in aux))


def rowwise(
    source: Tensor,
    fn: RowFn,
    *aux: Tensor,
    rows: Tensor | None = None,
    chunk: int = DEFAULT_CHUNK,
    head: Head | None = None,
) -> Tensor:
    """Per-row float32 values `fn(logits_rows.float(), *aux_rows)`, differentiable in `source`.

    `source` is `(N, V)` logits, or `(N, d)` hidden states with the frozen `head` that maps them to logits. Float32
    (and, with a head, the logits) exist for `chunk` rows at a time in the forward and in the backward pass. `fn`
    must be a pure function returning one tensor with a leading row dimension; `aux` tensors are constants aligned
    with the visited rows, and no gradient reaches the parameters of `head`.
    """
    if source.ndim != 2:
        raise ValueError(f"expected (rows, features) logits or hidden states, got shape {tuple(source.shape)}")
    if chunk < 1:
        raise ValueError(f"chunk must be at least 1, got {chunk}")
    if source.requires_grad and torch.is_grad_enabled():
        return _Rowwise.apply(source, fn, chunk, head, rows, *aux)
    # Nothing to differentiate: no graph may be built either. A head whose weight still has `requires_grad` set (a
    # backbone nobody froze) would otherwise keep the float32 logits of every chunk alive behind the result.
    with torch.no_grad():
        return map_rows(source, fn, *aux, rows=rows, chunk=chunk, head=head)


# ---------------------------------------------------------------------------------------------- entropy / likelihood
def _entropy(logits: Tensor) -> Tensor:
    log_p = F.log_softmax(logits, dim=-1)
    return -(log_p.exp() * log_p).sum(dim=-1)


def _nll(logits: Tensor, targets: Tensor) -> Tensor:
    return F.cross_entropy(logits, targets, reduction="none")


def token_entropy(logits: Logits, chunk: int = DEFAULT_CHUNK) -> Tensor:
    """Entropy in nats of the next-token distribution at every position: `(..., V)` logits -> float32 `(...)`."""
    source, head, shape = _rows_of(logits)
    return rowwise(source, _entropy, chunk=chunk, head=head).view(shape)


def _labelled(source: Tensor, targets: Tensor, rows: Tensor | None) -> tuple[Tensor, Tensor]:
    """`(rows, their targets)` on the device of `source`; `rows` defaults to every labelled position."""
    flat = targets.reshape(-1).to(source.device)
    if flat.numel() != source.shape[0]:
        raise ValueError(f"targets {tuple(targets.shape)} do not match the {source.shape[0]} logits rows")
    if rows is None:
        rows = (flat != IGNORE_INDEX).nonzero(as_tuple=False).squeeze(-1)
    else:
        rows = rows.to(source.device)
        if bool((flat.index_select(0, rows) == IGNORE_INDEX).any()):
            raise ValueError("some of the selected rows have no label")
    return rows, flat.index_select(0, rows)


def label_nll(
    logits: Logits, targets: Tensor, chunk: int = DEFAULT_CHUNK, rows: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """`(nll, rows)`: float32 negative log-likelihood of labelled positions and their flat indices into `B * T`.

    `targets` has the shape of `logits` without the vocabulary dimension; `IGNORE_INDEX` marks unlabelled positions.
    `rows` restricts the computation to a subset of the labelled positions (see `batches.sample_rows`): only those
    rows pass through the LM head.
    """
    source, head, _ = _rows_of(logits)
    rows, labels = _labelled(source, targets, rows)
    return rowwise(source, _nll, labels, rows=rows, chunk=chunk, head=head), rows


def token_nll(logits: Logits, targets: Tensor, chunk: int = DEFAULT_CHUNK) -> Tensor:
    """Float32 negative log-likelihood per position in the shape of `targets` (0 where there is no label)."""
    nll, rows = label_nll(logits, targets, chunk)
    dense = torch.zeros(targets.numel(), dtype=nll.dtype, device=nll.device)
    return dense.index_copy(0, rows, nll).view(targets.shape)


def mean_or_zero(values: Tensor) -> Tensor:
    """Mean of a tensor, or a zero that still carries its graph when the tensor is empty."""
    return values.mean() if values.numel() else values.sum()


def lm_loss(logits: Logits, targets: Tensor, chunk: int = DEFAULT_CHUNK, rows: Tensor | None = None) -> Tensor:
    """Mean cross-entropy over the labelled positions (or the selected `rows` of them)."""
    return mean_or_zero(label_nll(logits, targets, chunk, rows)[0])


# ---------------------------------------------------------------------------------------------- top-k distillation
def _topk(logits: Tensor, k: int, temperature: float) -> tuple[Tensor, Tensor, Tensor]:
    log_p = F.log_softmax(logits / temperature, dim=-1)
    k = min(k, log_p.shape[-1])
    top, ids = log_p.topk(k, dim=-1)
    if k == log_p.shape[-1]:
        rest = torch.zeros(log_p.shape[0], dtype=log_p.dtype, device=log_p.device)
    else:
        rest = torch.logsumexp(log_p.scatter(1, ids, float("-inf")), dim=-1).exp()
    return ids, top, rest


def _topk_kl(logits: Tensor, ids: Tensor, log_p: Tensor, rest: Tensor, temperature: float) -> Tensor:
    log_s = F.log_softmax(logits / temperature, dim=-1)
    kl = (log_p.exp() * (log_p - log_s.gather(1, ids))).sum(dim=-1)
    if ids.shape[1] < log_s.shape[1]:  # one more bucket: everything outside the teacher's top-k
        log_s_rest = torch.logsumexp(log_s.scatter(1, ids, float("-inf")), dim=-1)
        kl = kl + rest * (rest.clamp_min(torch.finfo(rest.dtype).tiny).log() - log_s_rest)
    return kl * temperature**2


def _nll_and_kl(
    logits: Tensor, targets: Tensor, ids: Tensor, log_p: Tensor, rest: Tensor, temperature: float
) -> Tensor:
    return torch.stack([_nll(logits, targets), _topk_kl(logits, ids, log_p, rest, temperature)], dim=-1)


def _topk_and_nll(logits: Tensor, targets: Tensor, k: int, temperature: float) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    return (*_topk(logits, k, temperature), _nll(logits, targets))


def topk_targets(
    logits: Logits,
    *,
    rows: Tensor | None = None,
    k: int = 64,
    temperature: float = 1.0,
    chunk: int = DEFAULT_CHUNK,
    targets: Tensor | None = None,
) -> dict[str, Any]:
    """Compact teacher distribution of the (selected) rows of the logits, small enough to cache.

    Returns `ids (N, k)`, `logp (N, k)` (float32 log-probabilities at `temperature`), `rest (N,)` (probability mass
    outside the top-k) and the `temperature` they were computed at; `rows` are flat indices into `B * T`. With
    `targets` (one token per visited row), the record also holds `nll (N,)`, the teacher's own negative
    log-likelihood of those tokens at temperature 1, from the same pass through the LM head.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    source, head, _ = _rows_of(logits)
    rows = None if rows is None else rows.to(source.device)
    with torch.no_grad():
        if targets is None:
            fn = partial(_topk, k=k, temperature=temperature)
            ids, log_p, rest = map_rows(source, fn, rows=rows, chunk=chunk, head=head)
            return {"ids": ids, "logp": log_p, "rest": rest, "temperature": float(temperature)}
        count = source.shape[0] if rows is None else rows.numel()
        labels = targets.reshape(-1).to(source.device)
        if labels.numel() != count:
            raise ValueError(f"{labels.numel()} target tokens for {count} rows")
        fn = partial(_topk_and_nll, k=k, temperature=temperature)
        ids, log_p, rest, nll = map_rows(source, fn, labels, rows=rows, chunk=chunk, head=head)
    return {"ids": ids, "logp": log_p, "rest": rest, "nll": nll, "temperature": float(temperature)}


def _teacher(source: Tensor, teacher: dict[str, Any], rows: Tensor | None) -> tuple[Tensor, Tensor, Tensor]:
    ids, log_p, rest = (teacher[name].to(source.device) for name in ("ids", "logp", "rest"))
    count = source.shape[0] if rows is None else rows.numel()
    if ids.shape[0] != count:
        raise ValueError(f"{ids.shape[0]} teacher rows for {count} student rows")
    return ids, log_p, rest


def topk_kl(
    logits: Logits, teacher: dict[str, Any], *, rows: Tensor | None = None, chunk: int = DEFAULT_CHUNK
) -> Tensor:
    """`KL(teacher || student)` per (selected) row of the student logits, float32 `(N,)`, times `temperature^2`.

    The teacher is a `topk_targets` record aligned with the visited rows; both distributions are compared on its
    top-k tokens plus one bucket holding all the others, which lower-bounds the full-vocabulary divergence and
    equals it when `k = V`.
    """
    source, head, _ = _rows_of(logits)
    rows = None if rows is None else rows.to(source.device)
    fn = partial(_topk_kl, temperature=float(teacher["temperature"]))
    return rowwise(source, fn, *_teacher(source, teacher, rows), rows=rows, chunk=chunk, head=head)


def label_nll_and_kl(
    logits: Logits,
    targets: Tensor,
    teacher: dict[str, Any],
    chunk: int = DEFAULT_CHUNK,
    rows: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """`(nll, kl, rows)` of labelled positions: `label_nll` and `topk_kl` against a teacher record in one pass.

    The teacher record holds one row per labelled position, in order; `rows` selects a subset of them for both
    terms. One pass means one backward sweep (and one gradient buffer) for the two loss terms.
    """
    source, head, _ = _rows_of(logits)
    every, labels = _labelled(source, targets, None)
    record = _teacher(source, teacher, every)
    if rows is None:
        rows = every
    else:
        rows, labels = _labelled(source, targets, rows)
        index = torch.searchsorted(every, rows)  # position of each selected row among the labelled ones
        record = tuple(part.index_select(0, index) for part in record)
    fn = partial(_nll_and_kl, temperature=float(teacher["temperature"]))
    both = rowwise(source, fn, labels, *record, rows=rows, chunk=chunk, head=head)
    return both[:, 0], both[:, 1], rows


def _nll_kl_top1(
    logits: Tensor, targets: Tensor, ids: Tensor, log_p: Tensor, rest: Tensor, temperature: float
) -> tuple[Tensor, Tensor, Tensor]:
    return _nll(logits, targets), _topk_kl(logits, ids, log_p, rest, temperature), logits.argmax(dim=-1)


def _nll_top1(logits: Tensor, targets: Tensor) -> tuple[Tensor, Tensor]:
    return _nll(logits, targets), logits.argmax(dim=-1)


def label_statistics(
    logits: Logits, targets: Tensor, teacher: dict[str, Any] | None, chunk: int = DEFAULT_CHUNK
) -> dict[str, Tensor]:
    """Evaluation counterpart of `label_nll_and_kl`: per labelled position and without a graph, the `nll` of the
    label, the `kl` to the teacher record, the arg-max token `top1` of the logits, the `label` itself and the flat
    `rows`. One pass through the LM head, `chunk` rows at a time. Without a teacher record (gold labels) `kl` is 0.
    """
    source, head, _ = _rows_of(logits)
    rows, labels = _labelled(source, targets, None)
    with torch.no_grad():
        if teacher is None:
            nll, top1 = map_rows(source, _nll_top1, labels, rows=rows, chunk=chunk, head=head)
            kl = torch.zeros_like(nll)
        else:
            record = _teacher(source, teacher, rows)
            fn = partial(_nll_kl_top1, temperature=float(teacher["temperature"]))
            nll, kl, top1 = map_rows(source, fn, labels, *record, rows=rows, chunk=chunk, head=head)
    return {"nll": nll, "kl": kl, "top1": top1, "label": labels, "rows": rows}
