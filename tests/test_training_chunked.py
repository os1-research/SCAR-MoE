"""Row-chunked logits math: values and gradients equal the plain float32 computation, in bounded memory."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from scar_moe.losses import distill_kl
from scar_moe.training.chunked import (
    IGNORE_INDEX,
    LazyLogits,
    label_nll,
    label_nll_and_kl,
    lm_loss,
    map_rows,
    rowwise,
    token_entropy,
    token_nll,
    topk_kl,
    topk_targets,
)
from scar_moe.training.common import token_entropy as exported_entropy

VOCAB = 50


def make_logits(dtype, seed=0, shape=(3, 7)):
    """Non-leaf logits in `dtype`, as an LM head produces them, with the leaf they depend on."""
    generator = torch.Generator().manual_seed(seed)
    hidden = torch.randn(*shape, 16, generator=generator).to(dtype).requires_grad_(True)
    head = (torch.randn(VOCAB, 16, generator=generator) * 0.5).to(dtype)
    return hidden, head


def make_targets(seed=0, shape=(3, 7)):
    targets = torch.randint(0, VOCAB, shape, generator=torch.Generator().manual_seed(seed))
    targets[0, :3] = IGNORE_INDEX
    targets[2, -1] = IGNORE_INDEX
    return targets


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("chunk", [1, 4, 256])
def test_chunked_cross_entropy_equals_the_plain_one_in_value_and_gradient(dtype, chunk):
    targets = make_targets()
    hidden, head = make_logits(dtype)
    loss = lm_loss(hidden @ head.T, targets, chunk=chunk)
    loss.backward()
    reference_hidden, _ = make_logits(dtype)
    reference = F.cross_entropy(
        (reference_hidden @ head.T).float().view(-1, VOCAB), targets.view(-1), ignore_index=IGNORE_INDEX
    )
    reference.backward()
    assert loss.dtype == torch.float32 and loss.item() == pytest.approx(reference.item(), rel=1e-6)
    assert hidden.grad.dtype == dtype  # the gradient of the logits stays in the backbone dtype
    tolerance = 1e-6 if dtype == torch.float32 else 2e-3  # bf16: per-chunk rounding of the logits gradient
    assert (hidden.grad.float() - reference_hidden.grad.float()).abs().max() <= tolerance
    assert not bool(hidden.grad[0, :3].any())  # unlabelled positions receive exactly zero


def test_float32_exists_for_one_chunk_at_a_time_in_forward_and_backward():
    seen = []

    def spy(block, targets):
        seen.append((tuple(block.shape), block.dtype, torch.is_grad_enabled()))
        return F.cross_entropy(block, targets, reduction="none")

    hidden, head = make_logits(torch.bfloat16, shape=(4, 9))
    logits = (hidden @ head.T).view(-1, VOCAB)
    targets = torch.randint(0, VOCAB, (36,), generator=torch.Generator().manual_seed(1))
    values = rowwise(logits, spy, targets, chunk=8)
    assert values.shape == (36,) and values.grad_fn is not None
    forward = list(seen)
    assert [shape[0] for shape, _, _ in forward] == [8, 8, 8, 8, 4]
    assert all(dtype == torch.float32 and not grad for _, dtype, grad in forward)  # nothing is kept for autograd
    values.sum().backward()
    backward = seen[len(forward) :]
    assert [shape[0] for shape, _, _ in backward] == [8, 8, 8, 8, 4]  # recomputed chunk by chunk
    assert all(dtype == torch.float32 and grad for _, dtype, grad in backward)
    with pytest.raises(RuntimeError):  # the backward pass itself is not differentiable
        torch.autograd.grad(rowwise(logits, spy, targets, chunk=8).sum(), hidden, create_graph=True)[0].sum().backward()


def test_token_entropy_and_nll_per_position():
    hidden, head = make_logits(torch.bfloat16)
    logits = (hidden @ head.T).detach()
    targets = make_targets()
    log_p = F.log_softmax(logits.float(), dim=-1)
    entropy = token_entropy(logits, chunk=5)
    assert entropy.shape == (3, 7) and entropy.dtype == torch.float32
    assert torch.allclose(entropy, -(log_p.exp() * log_p).sum(-1), atol=1e-6)
    assert exported_entropy is token_entropy  # `common.token_entropy` is this function
    nll = token_nll(logits, targets, chunk=5)
    labelled = targets != IGNORE_INDEX
    expected = -log_p.gather(-1, targets.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    assert nll.shape == (3, 7) and torch.allclose(nll[labelled], expected[labelled], atol=1e-6)
    assert not bool(nll[~labelled].any())
    values, rows = label_nll(logits, targets, chunk=5)
    assert torch.equal(rows, labelled.flatten().nonzero().flatten()) and torch.equal(values, nll.flatten()[rows])
    assert token_entropy(torch.zeros(2, 0, VOCAB)).shape == (2, 0)
    uniform = token_entropy(torch.zeros(1, 2, VOCAB))
    assert torch.allclose(uniform, torch.full((1, 2), float(torch.tensor(float(VOCAB)).log())))


def test_nothing_to_differentiate_builds_no_graph_through_the_head():
    """Hidden states without a graph and a head nobody froze: the result must not hold on to the chunks' logits."""
    torch.manual_seed(0)
    head = torch.nn.Linear(8, 20, bias=False)  # its weight has requires_grad=True, like an unfrozen LM head
    hidden = torch.randn(2, 5, 8)
    targets = torch.randint(0, 20, (2, 5))
    lazy = LazyLogits(hidden, head)
    for values in (token_entropy(lazy, chunk=3), token_nll(lazy, targets, chunk=3), label_nll(lazy, targets, 3)[0]):
        assert not values.requires_grad and values.grad_fn is None
    assert torch.allclose(token_entropy(lazy, chunk=3), token_entropy(head(hidden).detach()), atol=1e-6)
    live = token_entropy(LazyLogits(hidden.clone().requires_grad_(True), head), chunk=3)
    assert live.requires_grad  # a state that does carry a graph is still differentiated


def test_entropy_is_differentiable_and_rows_can_be_selected():
    generator = torch.Generator().manual_seed(2)
    leaf = torch.randn(9, 20, generator=generator, requires_grad=True)
    token_entropy(leaf * 1.0, chunk=4).sum().backward()
    reference = leaf.detach().clone().requires_grad_(True)
    log_p = F.log_softmax(reference, dim=-1)
    (-(log_p.exp() * log_p).sum(-1)).sum().backward()
    assert torch.allclose(leaf.grad, reference.grad, atol=1e-6)

    rows = torch.tensor([7, 2, 2, 5])  # any order, repeats allowed: gradients accumulate
    leaf.grad = None
    picked = rowwise(leaf * 1.0, lambda block: block.pow(2).sum(-1), rows=rows, chunk=3)
    assert torch.allclose(picked, leaf.detach()[rows].pow(2).sum(-1))
    picked.sum().backward()
    expected = torch.zeros_like(leaf).index_add_(0, rows, 2 * leaf.detach()[rows])
    assert torch.allclose(leaf.grad, expected)
    assert map_rows(leaf.detach(), lambda block: (block.sum(-1), block.argmax(-1)), chunk=4)[1].shape == (9,)


def test_no_labelled_position_gives_a_zero_loss_that_still_backpropagates():
    leaf = torch.randn(4, VOCAB, requires_grad=True)
    loss = lm_loss(leaf * 1.0, torch.full((4,), IGNORE_INDEX))
    assert loss.item() == 0.0
    loss.backward()
    assert not bool(leaf.grad.any())


@pytest.mark.parametrize("temperature", [1.0, 2.0])
def test_topk_targets_and_divergence(temperature):
    generator = torch.Generator().manual_seed(3)
    teacher = torch.randn(6, 40, generator=generator) * 2.0
    student = torch.randn(6, 40, generator=generator, requires_grad=True)
    full = distill_kl(student, teacher, None, temperature)  # the core loss over the whole vocabulary

    exact = topk_targets(teacher, k=64, temperature=temperature, chunk=4)  # k is capped at the vocabulary size
    assert tuple(exact["ids"].shape) == (6, 40) and not bool(exact["rest"].any())
    assert topk_kl(student * 1.0, exact, chunk=4).mean().item() == pytest.approx(full.item(), rel=1e-5)

    compact = topk_targets(teacher, k=8, temperature=temperature, chunk=4)
    probabilities = F.softmax(teacher / temperature, dim=-1)
    assert compact["temperature"] == temperature and tuple(compact["logp"].shape) == (6, 8)
    assert torch.equal(compact["ids"], probabilities.topk(8, dim=-1).indices)
    assert torch.allclose(compact["logp"].exp().sum(-1) + compact["rest"], torch.ones(6), atol=1e-5)
    bucketed = topk_kl(student * 1.0, compact, chunk=4)
    assert bucketed.shape == (6,) and bool((bucketed >= -1e-6).all())
    assert bucketed.mean().item() < full.item()  # merging the tail into one bucket can only lose divergence

    bucketed.mean().backward()
    reference = student.detach().clone().requires_grad_(True)
    log_s = F.log_softmax(reference / temperature, dim=-1)
    tail = torch.logsumexp(log_s.scatter(1, compact["ids"], float("-inf")), dim=-1)
    by_hand = (compact["logp"].exp() * (compact["logp"] - log_s.gather(1, compact["ids"]))).sum(-1)
    by_hand = (by_hand + compact["rest"] * (compact["rest"].log() - tail)) * temperature**2
    by_hand.mean().backward()
    assert torch.allclose(bucketed, by_hand, atol=1e-5) and torch.allclose(student.grad, reference.grad, atol=1e-6)

    rows = torch.tensor([4, 1, 5])
    subset = topk_targets(teacher, rows=rows, k=8, temperature=temperature, chunk=2)
    assert torch.equal(subset["ids"], compact["ids"][rows])
    assert torch.allclose(topk_kl(student.detach(), subset, rows=rows, chunk=2), bucketed.detach()[rows], atol=1e-6)


def test_single_pass_likelihood_and_divergence():
    hidden, head = make_logits(torch.float32)
    targets = make_targets()
    rows = (targets.flatten() != IGNORE_INDEX).nonzero().flatten()
    teacher_logits = torch.randn(rows.numel(), VOCAB, generator=torch.Generator().manual_seed(4))
    teacher = topk_targets(teacher_logits, k=8, temperature=2.0)
    logits = hidden @ head.T
    nll, divergence, found = label_nll_and_kl(logits, targets, teacher, chunk=4)
    assert torch.equal(found, rows)
    assert torch.allclose(nll, label_nll(logits, targets)[0], atol=1e-6)
    assert torch.allclose(divergence, topk_kl(logits.view(-1, VOCAB), teacher, rows=rows), atol=1e-6)
    (nll.mean() + 0.5 * divergence.mean()).backward()
    reference_hidden, _ = make_logits(torch.float32)
    reference = reference_hidden @ head.T
    divergence = topk_kl(reference.view(-1, VOCAB), teacher, rows=rows)
    (label_nll(reference, targets)[0].mean() + 0.5 * divergence.mean()).backward()
    assert torch.allclose(hidden.grad, reference_hidden.grad, atol=1e-6)


class CountingHead(torch.nn.Module):
    """A frozen-style LM head that records how many rows each call receives."""

    def __init__(self, weight):
        super().__init__()
        self.weight = torch.nn.Parameter(weight.clone())
        self.rows = []

    def forward(self, hidden):
        self.rows.append(hidden.shape[0])
        return hidden @ self.weight.T


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_lazy_logits_equal_dense_logits_in_value_and_gradient(dtype):
    targets = make_targets()
    hidden, weight = make_logits(dtype)
    head = CountingHead(weight)
    lazy = LazyLogits(hidden, head)
    assert torch.equal(lazy.materialize(), hidden @ weight.T)
    head.rows.clear()
    loss = lm_loss(lazy, targets, chunk=4) + 0.1 * token_entropy(lazy, chunk=4).mean()
    labelled = int((targets != IGNORE_INDEX).sum())
    assert max(head.rows) <= 4 and sum(head.rows) == labelled + targets.numel()  # nll rows, then every row
    head.rows.clear()
    loss.backward()
    assert max(head.rows) <= 4 and sum(head.rows) == labelled + targets.numel()  # recomputed chunk by chunk
    assert head.weight.grad is None  # the head is a constant of the loss

    reference_hidden, _ = make_logits(dtype)
    dense = reference_hidden @ weight.T
    reference = lm_loss(dense, targets, chunk=4) + 0.1 * token_entropy(dense, chunk=4).mean()
    reference.backward()
    assert loss.item() == pytest.approx(reference.item(), rel=1e-6)
    assert hidden.grad.dtype == dtype
    tolerance = 1e-6 if dtype == torch.float32 else 5e-3  # bf16: the dense path rounds the logits gradient first
    assert (hidden.grad.float() - reference_hidden.grad.float()).abs().max() <= tolerance


def test_only_the_selected_rows_pass_through_the_head():
    targets = make_targets()
    hidden, weight = make_logits(torch.float32)
    head = CountingHead(weight)
    lazy, dense = LazyLogits(hidden, head), (hidden @ weight.T).detach()
    every = (targets.flatten() != IGNORE_INDEX).nonzero().flatten()
    rows = every[torch.tensor([1, 4, 5, 9, 12])]
    nll, found = label_nll(lazy, targets, chunk=2, rows=rows)
    assert head.rows == [2, 2, 1] and torch.equal(found, rows)
    assert torch.allclose(nll, label_nll(dense, targets)[0][torch.tensor([1, 4, 5, 9, 12])], atol=1e-6)
    assert lm_loss(lazy, targets, 2, rows).item() == pytest.approx(nll.mean().item())
    nll.sum().backward()
    untouched = torch.ones(targets.numel(), dtype=torch.bool).index_fill_(0, rows, False)
    assert not bool(hidden.grad.view(-1, 16)[untouched].any()) and bool(hidden.grad.view(-1, 16)[rows].any())
    with pytest.raises(ValueError, match="no label"):
        label_nll(lazy, targets, rows=torch.tensor([0, 5]))  # row 0 is unlabelled

    # Teacher records hold one row per labelled position; a subsample of rows picks the matching teacher rows.
    teacher = topk_targets(torch.randn(every.numel(), VOCAB, generator=torch.Generator().manual_seed(4)), k=8)
    full_nll, full_kl, _ = label_nll_and_kl(dense, targets, teacher)
    part_nll, part_kl, part_rows = label_nll_and_kl(lazy, targets, teacher, chunk=2, rows=rows)
    picked = torch.tensor([1, 4, 5, 9, 12])
    assert torch.equal(part_rows, rows)
    assert torch.allclose(part_nll, full_nll[picked], atol=1e-6) and torch.allclose(part_kl, full_kl[picked], atol=1e-6)
    record = topk_targets(lazy, rows=rows, k=8, chunk=2)
    assert torch.equal(record["ids"], topk_targets(dense, rows=rows, k=8)["ids"])
    assert torch.allclose(topk_kl(lazy, record, rows=rows, chunk=2), topk_kl(dense, record, rows=rows), atol=1e-6)


def test_invalid_inputs_are_rejected():
    logits = torch.randn(4, VOCAB)
    with pytest.raises(ValueError, match="rows, features"):
        rowwise(torch.randn(2, 2, VOCAB), lambda block: block.sum(-1))
    with pytest.raises(ValueError, match="chunk"):
        rowwise(logits, lambda block: block.sum(-1), chunk=0)
    with pytest.raises(ValueError, match="do not match"):
        label_nll(logits, torch.zeros(5, dtype=torch.long))
    with pytest.raises(ValueError, match="temperature"):
        topk_targets(logits, temperature=0.0)
    with pytest.raises(ValueError, match="teacher rows"):
        topk_kl(logits, topk_targets(torch.randn(3, VOCAB), k=4))
