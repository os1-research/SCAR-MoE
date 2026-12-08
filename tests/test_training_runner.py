"""Runners and the trunk cache: a cached trunk state reproduces the full forward exactly, with or without adapter."""

from __future__ import annotations

import pytest
import torch
from conftest import attach, balance_gate, build_model, logits_of, randomize
from test_training_support import HeadSpy, completion_batch, text_batch

from scar_moe.backbone import count_hooks
from scar_moe.training import (
    CachedTrunkRunner,
    FullRunner,
    LazyLogits,
    TrunkCache,
    TrunkState,
    cache_trunk,
    capture_trunk,
    label_nll,
    lm_targets,
    token_entropy,
    token_nll,
)

L_START = 3  # of the test zone (3, 5, 6)


def layer_calls(model, counter: dict) -> list:
    """Count the forwards of every decoder layer and of the LM head."""
    handles = [
        layer.register_forward_hook(lambda m, a, o, index=index: counter.__setitem__(index, counter.get(index, 0) + 1))
        for index, layer in enumerate(model.model.layers)
    ]
    handles.append(model.lm_head.register_forward_hook(lambda m, a, o: counter.__setitem__("head", 1)))
    return handles


# ---------------------------------------------------------------------------------------------- capture_trunk
def test_capture_trunk_stops_at_l_start_and_leaves_no_hook(model):
    batch = text_batch(padded=True)
    seen = {}
    handle = model.model.layers[L_START].register_forward_pre_hook(
        lambda m, a, k: seen.update(hidden=a[0], kwargs=dict(k)), with_kwargs=True
    )
    logits_of(model, batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False)
    handle.remove()

    calls: dict = {}
    handles = layer_calls(model, calls)
    trunk = capture_trunk(model, batch["input_ids"], batch["attention_mask"], L_START)
    for handle in handles:
        handle.remove()
    assert calls == {0: 1, 1: 1, 2: 1}  # the forward ended before layer l_start
    assert count_hooks(model) == 0
    assert isinstance(trunk, TrunkState) and trunk.l_start == L_START
    assert tuple(trunk.hidden.shape) == (3, 12, 4 * 64) and not trunk.hidden.requires_grad
    assert torch.equal(trunk.hidden, seen["hidden"])
    assert "cache" not in trunk.layer_kwargs and set(trunk.layer_kwargs) == set(seen["kwargs"]) - {"cache"}
    assert {"position_embeddings", "attention_mask", "conv_mask", "ple_input_ids"} <= set(trunk.layer_kwargs)
    assert trunk.to("cpu").hidden is trunk.hidden  # already there: nothing is copied

    with pytest.raises(IndexError):  # a forward that fails before l_start: the hook is removed all the same
        capture_trunk(model, torch.full((1, 4), 10_000), None, L_START)
    assert count_hooks(model) == 0
    with pytest.raises(ValueError, match="outside"):
        capture_trunk(model, batch["input_ids"], None, 8)
    assert capture_trunk(model, batch["input_ids"]).l_start == 4  # default zone of an 8-layer backbone


def test_capture_trunk_with_an_attached_adapter_does_not_run_its_zone(model):
    batch = text_batch()
    plain = capture_trunk(model, batch["input_ids"], batch["attention_mask"], L_START)
    scar = attach(model)
    randomize(scar, gates=True)
    installed = count_hooks(model)
    gate_calls = []
    handle = scar.gate.register_forward_hook(lambda module, args, output: gate_calls.append(1))
    scar.train()  # in training mode the zone-start hook would also draw exploration samples
    trunk = capture_trunk(model, batch["input_ids"], batch["attention_mask"])
    handle.remove()
    assert trunk.l_start == scar.config.l_start == L_START  # default: the adapter's l_start
    assert torch.equal(trunk.hidden, plain.hidden)  # nothing in the adapter acts below l_start
    assert not gate_calls and scar.last_outputs is None  # the state was taken before the adapter's own hook
    assert count_hooks(model) == installed
    with scar.session("auto", force_relay_mask=True):  # and the adapter works normally afterwards
        logits_of(model, batch["input_ids"])
    assert scar.last_outputs.num_rows == batch["input_ids"].numel()


# ---------------------------------------------------------------------------------------------- equivalence
def test_runners_agree_without_an_adapter(model):
    batch = text_batch(padded=True)
    full, cached = FullRunner(model), CachedTrunkRunner(model, L_START)
    reference = full(batch)
    assert torch.equal(reference, logits_of(model, batch["input_ids"], attention_mask=batch["attention_mask"]))
    assert not reference.requires_grad
    trunk = capture_trunk(model, batch["input_ids"], batch["attention_mask"], L_START)
    variants = {
        "trunk state": {**batch, "trunk": trunk},
        "hidden and layer kwargs": {**batch, "hidden": trunk.hidden, "layer_kwargs": trunk.layer_kwargs},
        "hidden only": {**batch, "hidden": trunk.hidden},  # layer arguments rebuilt from the token ids
        "nothing cached": batch,  # the trunk is captured on the spot
    }
    for name, variant in variants.items():
        assert torch.equal(cached(variant), reference), name
    unpadded = text_batch(2, 9, seed=5)
    del unpadded["attention_mask"]
    assert torch.equal(CachedTrunkRunner(model, 1)(cache_trunk(model, [unpadded], 1)[0]), full(unpadded))
    assert count_hooks(model) == 0


@pytest.mark.parametrize(
    "mode, force",
    [("auto", None), ("auto", True), ("core=logic", None), ("strict_causal", None), ("fast", None), ("off", None)],
)
def test_runners_agree_with_an_adapter_attached(model, mode, force):
    batch = text_batch(padded=True)
    base = FullRunner(model)(batch)
    scar = attach(model)
    randomize(scar, gates=True)
    balance_gate(scar, model, batch["input_ids"])
    full, cached = FullRunner(model), CachedTrunkRunner(model)
    assert cached.l_start == L_START and cached.adapter is scar and full.adapter is scar
    item = cache_trunk(model, [batch])[0]
    with scar.session(mode, force_relay_mask=force):
        expected = full(batch)
        telemetry = scar.last_telemetry
        produced = cached(item)
    assert torch.equal(produced, expected)
    if mode == "off":
        assert torch.equal(expected, base) and scar.last_telemetry is None
        return
    assert not torch.equal(expected, base)  # the adapter is really acting
    assert scar.last_telemetry.summary() == telemetry.summary()
    assert torch.equal(scar.last_telemetry.valid, batch["attention_mask"].bool())  # padding is known to both
    assert not scar.last_telemetry.gated[~batch["attention_mask"].bool()].any()


def test_runners_agree_in_training_mode_and_build_the_same_gradients(model):
    batch = text_batch()
    scar = attach(model)
    randomize(scar, gates=True)
    scar.train()
    item = cache_trunk(model, [batch])[0]
    gradients = []
    for runner, data in ((FullRunner(model), batch), (CachedTrunkRunner(model), item)):
        with scar.session("auto", force_relay_mask=True):
            assert not runner(data).requires_grad  # default: no graph
            logits = runner(data, grad=True)
        assert logits.requires_grad
        scar.zero_grad(set_to_none=True)
        logits.float().pow(2).mean().backward()
        gradients.append({name: p.grad.clone() for name, p in scar.named_parameters() if p.grad is not None})
        assert all(p.grad is None for p in model.parameters())
    assert gradients[0].keys() == gradients[1].keys() and "rho" in gradients[0]
    assert all(torch.equal(gradients[0][name], gradients[1][name]) for name in gradients[0])
    always = CachedTrunkRunner(model, grad=True)  # constructor default, overridable per call
    with scar.session("auto", force_relay_mask=True):
        assert always(item).requires_grad and not always(item, grad=False).requires_grad


def test_adapter_outputs_end_the_forward_after_the_zone(model):
    batch = text_batch(padded=True)
    scar = attach(model)
    randomize(scar, gates=True)
    item = cache_trunk(model, [batch])[0]
    with scar.session("auto", force_relay_mask=True):
        FullRunner(model)(batch)
        reference = scar.last_outputs
        for runner, data, ran in ((FullRunner(model), batch, range(7)), (CachedTrunkRunner(model), item, range(3, 7))):
            calls: dict = {}
            handles = layer_calls(model, calls)
            outputs = runner.adapter_outputs(data)
            for handle in handles:
                handle.remove()
            assert calls == {index: 1 for index in ran}  # layer 7 and the LM head never ran
            assert outputs is scar.last_outputs and outputs.num_rows == int(batch["attention_mask"].sum())
            for name in ("u0_all", "mode_logits", "rows", "d_clash", "u_end", "halt_weights", "cycles"):
                assert torch.equal(getattr(outputs, name), getattr(reference, name)), name
            assert not outputs.d_clash.requires_grad
        scar.train()
        assert CachedTrunkRunner(model).adapter_outputs(item, grad=True).d_clash.requires_grad
    installed = count_hooks(model)
    with scar.session("off"), pytest.raises(RuntimeError, match="published no outputs"):
        FullRunner(model).adapter_outputs(batch)
    assert count_hooks(model) == installed  # the stop hook is removed
    scar.detach()
    with pytest.raises(RuntimeError, match="no SCAR-MoE adapter"):
        FullRunner(model).adapter_outputs(batch)


@pytest.mark.parametrize("adapter", [False, True])
def test_zone_only_and_lazy_logits_stop_where_they_say(model, adapter):
    batch = text_batch(padded=True)
    item = cache_trunk(model, [batch], L_START)[0]
    scar = None
    if adapter:
        scar = attach(model)
        randomize(scar, gates=True)
        item = cache_trunk(model, [batch])[0]
    full, cached = FullRunner(model), CachedTrunkRunner(model, L_START)
    installed = count_hooks(model)
    assert full.l_end == cached.l_end == 6  # the adapter's zone end, which is also the default one of 8 layers
    seen = {}
    handle = model.model.layers[7].register_forward_pre_hook(lambda module, args: seen.update(state=args[0]))
    with scar.session("auto", force_relay_mask=True) if adapter else torch.no_grad():
        logits = full(batch)
        handle.remove()
        for runner, data, ran in ((full, batch, range(7)), (cached, item, range(3, 7))):
            calls: dict = {}
            handles = layer_calls(model, calls)
            state = runner(data, zone_only=True)
            for handle in handles:
                handle.remove()
            assert calls == {index: 1 for index in ran}  # layer 7 and the LM head never ran
            assert tuple(state.shape) == (3, 12, 4 * 64) and not state.requires_grad
            assert torch.equal(state, seen["state"])  # what layer l_end + 1 receives: the committed state
            with HeadSpy(model) as spy:
                lazy = runner.lazy_logits(data)
                assert isinstance(lazy, LazyLogits) and tuple(lazy.hidden.shape) == (3, 12, 64) and not spy.rows
                assert torch.equal(lazy.materialize(), logits)
                assert torch.equal(token_entropy(lazy, chunk=5), token_entropy(logits))
                assert max(spy.rows[1:]) <= 5  # after `materialize`, the head only ever sees one chunk of rows
            rows = torch.tensor([1, 4, 30])
            assert torch.equal(
                label_nll(lazy, lm_targets(batch), rows=rows)[0], label_nll(logits, lm_targets(batch), rows=rows)[0]
            )
    assert count_hooks(model) == installed  # every stop hook was removed
    if adapter:
        scar.train()
        with scar.session("auto", force_relay_mask=True):
            assert cached.lazy_logits(item, grad=True).hidden.requires_grad
            assert cached(item, grad=True, zone_only=True).requires_grad
        with scar.session("off"):  # mode off: the zone-end state of the base model
            base_state = cached(item, zone_only=True)
        scar.detach()
        assert torch.equal(base_state, CachedTrunkRunner(model, L_START)(item, zone_only=True))


def test_cached_runner_rejects_inconsistent_trunks(model):
    batch = text_batch()
    runner = CachedTrunkRunner(model, L_START)
    with pytest.raises(ValueError, match="enters layer 2"):
        runner({**batch, "trunk": capture_trunk(model, batch["input_ids"], None, 2)})
    with pytest.raises(ValueError, match="outside"):
        CachedTrunkRunner(model, 8)
    headless = CachedTrunkRunner(model.model, L_START)  # the bare decoder serves zone-only forwards
    assert torch.equal(headless(batch, zone_only=True), runner(batch, zone_only=True))
    with pytest.raises(TypeError, match="no LM head"):
        headless(batch)
    attach(model)
    late = CachedTrunkRunner(model, 5)  # would skip the adapter's zone start
    with pytest.raises(ValueError, match="above the adapter's l_start"):
        late(batch)
    early = CachedTrunkRunner(model, 2)  # a trunk cut below the zone is fine
    assert torch.equal(early(batch), FullRunner(model)(batch))


def test_lower_zone_masks_tie_a_cached_trunk_to_its_control_session(model):
    batch = text_batch()
    scar = attach(model)
    randomize(scar, gates=True)
    full, cached = FullRunner(model), CachedTrunkRunner(model)
    neutral = cache_trunk(model, [batch])[0]
    generator = torch.Generator().manual_seed(0)
    scar.atlas.set_lower_masks(delta=torch.randn(scar.atlas.delta_lower.shape, generator=generator))
    with scar.session("core=logic"):
        expected = full(batch)
        with pytest.warns(UserWarning, match="only valid under the control session it was captured in"):
            stale = cached(neutral)  # captured before the masks existed: the trunk has since changed
        captured = cache_trunk(model, [batch])[0]  # captured under this very session
        with pytest.warns(UserWarning):
            fresh = cached(captured)
    assert torch.equal(fresh, expected) and not torch.equal(stale, expected)
    assert not torch.equal(captured["trunk"].hidden, neutral["trunk"].hidden)
    with scar.session("auto"), pytest.warns(UserWarning):  # auto mode never applies masks below l_start
        assert torch.equal(cached(neutral), full(batch))


# ---------------------------------------------------------------------------------------------- trunk cache
def test_trunk_cache_round_trip(model, tmp_path):
    first = {**completion_batch(3, 12, prompt=5, seed=1), "domain": torch.tensor([0, 3, 4])}
    second = text_batch(2, 9, seed=2, padded=True)
    second["labels"] = second["input_ids"].masked_fill(second["attention_mask"] == 0, -100)
    scar = attach(model)
    randomize(scar, gates=True)  # an active adapter must not leak into the cached base statistics
    with scar.session("strict_causal"):
        cache = TrunkCache.build(tmp_path / "cache", model, [first, second])
    assert len(cache) == 2 and cache.l_start == L_START
    assert cache.meta["tokens"] == 36 + int(second["attention_mask"].sum()) and cache.meta["sequences"] == 5
    assert cache.meta["hidden_dtype"] == "float32" and cache.meta["annotated"]

    shard = torch.load(tmp_path / "cache" / "shard_00000.pt")  # plain torch.load, default arguments
    assert set(shard) == {"hidden", "ids", "attention_mask", "completion_mask", "domain", "entropy", "nll"}
    assert tuple(shard["hidden"].shape) == (3, 12, 256) and shard["ids"].dtype == torch.long
    assert shard["completion_mask"].dtype == torch.bool and shard["entropy"].dtype == torch.float32
    assert set(torch.load(tmp_path / "cache" / "shard_00001.pt")) == {
        "hidden", "ids", "attention_mask", "labels", "entropy", "nll",
    }

    item = cache[0]
    assert item["l_start"] == L_START and torch.equal(item["input_ids"], first["input_ids"])
    assert torch.equal(item["domain"], first["domain"])
    assert torch.equal(item["completion_mask"], first["completion_mask"])
    assert torch.equal(item["hidden"], capture_trunk(model, first["input_ids"], first["attention_mask"]).hidden)
    full, cached = FullRunner(model), CachedTrunkRunner(model)
    with scar.session("off"):
        logits = full(first)
    assert torch.equal(item["entropy"], token_entropy(logits))  # base model, although the adapter was active
    assert torch.equal(item["nll"], token_nll(logits, lm_targets(first, full=True)))
    assert not bool(item["nll"][:, -1].any()) and bool((item["nll"][:, :-1] > 0).all())
    for index, source in enumerate((first, second)):
        with scar.session("auto", force_relay_mask=True):
            assert torch.equal(cached(cache[index]), full(source))

    assert [len(b["input_ids"]) for b in cache] == [3, 2] and len(cache[-1]["input_ids"]) == 2
    order = [len(b["input_ids"]) for b in cache.batches(shuffle=True, seed=3)]
    assert sorted(order) == [2, 3] and order == [len(b["input_ids"]) for b in cache.batches(shuffle=True, seed=3)]
    with pytest.raises(IndexError):
        cache[2]

    reopened = TrunkCache(tmp_path / "cache")
    assert len(reopened) == 2 and reopened.meta == cache.meta
    with pytest.raises(FileExistsError, match="overwrite=True"):
        TrunkCache.build(tmp_path / "cache", model, [first])
    rebuilt = TrunkCache.build(tmp_path / "cache", model, [second], annotate=False, overwrite=True)
    assert len(rebuilt) == 1 and "entropy" not in rebuilt[0] and not rebuilt.meta["annotated"]
    with pytest.raises(FileNotFoundError, match="not a trunk cache"):
        TrunkCache(tmp_path / "missing")


def test_trunk_cache_keeps_the_backbone_dtype(tmp_path):
    model = build_model().to(torch.bfloat16)
    batch = text_batch(2, 8)
    scar = attach(model)
    randomize(scar, gates=True)
    with HeadSpy(model) as spy:
        cache = TrunkCache.build(tmp_path / "bf16", model, [batch], chunk=5)
    assert max(spy.rows) <= 5 and sum(spy.rows) == 16 + 14  # entropy of every row, nll of the labelled ones
    item = cache[0]
    assert cache.meta["hidden_dtype"] == "bfloat16" and item["hidden"].dtype == torch.bfloat16
    assert item["entropy"].dtype == torch.float32 and bool(torch.isfinite(item["entropy"]).all())
    with scar.session("auto", force_relay_mask=True):
        produced, expected = CachedTrunkRunner(model)(item), FullRunner(model)(batch)
    assert produced.dtype == torch.bfloat16 and torch.equal(produced, expected)
