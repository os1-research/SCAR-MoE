"""Router interceptor : the pass-0 hook on `layer.mlp.gate`."""

from __future__ import annotations

import pytest
import torch
from conftest import logits_of

from scar_moe.interceptor import RouterContext, RouterInterceptor, route


def routers(model):
    return [layer.mlp.gate for layer in model.model.layers]


def test_route_reproduces_the_base_router_bit_for_bit(model):
    router = model.model.layers[2].mlp.gate
    hidden = torch.randn(11, 64, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        logits, scores, indices = router(hidden)
        for bias in (None, torch.zeros(16), torch.zeros(11, 16)):
            new_logits, new_scores, new_indices = route(logits, router.top_k, router.norm_topk_prob, bias)
            assert torch.equal(new_indices, indices) and torch.equal(new_scores, scores)
            assert torch.equal(new_logits, logits)


def test_hook_with_zero_bias_reproduces_base_selection(model, ids):
    base = logits_of(model, ids)
    recorded = {}

    def record(layer_idx, indices, scores, logits):
        recorded[layer_idx] = (indices.clone(), scores.clone())

    plain = RouterInterceptor(routers(model))
    plain.context = RouterContext(record=record)
    plain.install()
    assert torch.equal(logits_of(model, ids), base)
    plain.remove()
    reference = dict(recorded)
    recorded.clear()

    biased = RouterInterceptor(routers(model))
    biased.context = RouterContext(bias=torch.zeros(16), record=record)  # recompute path, zero bias
    biased.install()
    assert torch.equal(logits_of(model, ids), base)
    biased.remove()
    assert sorted(recorded) == list(range(8))
    for layer_idx, (indices, scores) in recorded.items():
        assert indices.shape == (ids.numel(), 4)
        assert torch.equal(indices, reference[layer_idx][0]) and torch.equal(scores, reference[layer_idx][1])


def test_bias_steers_selection_and_minus_inf_excludes(model, ids):
    banned = [0, 3, 7, 11]
    bias = torch.zeros(16)
    bias[banned] = float("-inf")
    bias[5] = 50.0
    seen = []
    interceptor = RouterInterceptor(routers(model))
    interceptor.context = RouterContext(bias=bias, record=lambda layer, idx, sc, lg: seen.append((idx, sc)))
    interceptor.install()
    out = logits_of(model, ids)
    interceptor.remove()
    assert torch.isfinite(out).all() and len(seen) == 8
    for indices, scores in seen:
        assert not torch.isin(indices, torch.tensor(banned)).any()
        assert (indices[:, 0] == 5).all()  # the boosted expert always ranks first
        assert torch.allclose(scores.sum(-1), torch.ones(ids.numel()), atol=1e-5)
        assert int(indices.min()) >= 0 and int(indices.max()) < 16


def test_resolver_context_and_passthrough(model, ids):
    base = logits_of(model, ids)
    calls = []

    def resolver(layer_idx, logits):
        calls.append((layer_idx, tuple(logits.shape)))
        return RouterContext(bias=torch.full((16,), 3.0)) if layer_idx == 4 else None

    interceptor = RouterInterceptor(routers(model))
    interceptor.context = resolver
    interceptor.install()
    # A constant bias shifts every logit equally: softmax and top-k are unchanged up to rounding.
    assert torch.allclose(logits_of(model, ids), base, atol=1e-6)
    interceptor.context = None
    assert torch.equal(logits_of(model, ids), base)
    interceptor.remove()
    assert calls == [(index, (ids.numel(), 16)) for index in range(8)]
    assert not interceptor.installed


def test_route_with_fewer_slots_renormalises_in_float32():
    logits = torch.randn(6, 16, generator=torch.Generator().manual_seed(0)).to(torch.bfloat16)
    full_logits, full_scores, full_indices = route(logits, 4)
    _, scores, indices = route(logits, 2)
    assert indices.shape == (6, 2) and torch.equal(indices, full_indices[:, :2])
    assert scores.dtype == torch.bfloat16 and full_logits.dtype == torch.bfloat16
    assert torch.allclose(scores.float().sum(-1), torch.ones(6), atol=2e-2)


def test_install_twice_raises_and_remove_is_clean(model):
    interceptor = RouterInterceptor(routers(model))
    interceptor.install()
    with pytest.raises(RuntimeError, match="already installed"):
        interceptor.install()
    interceptor.remove()
    assert all(len(router._forward_hooks) == 0 for router in routers(model))
