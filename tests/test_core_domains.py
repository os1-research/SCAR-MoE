"""ROW_BRAKE_LEGACY "Other": locking mounted organs (`organs_off`) and domains without atlas statistics (e.g. `"causal"`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from conftest import ZONE, attach_p2, build_model, logits_of, make_ids, randomize, step_decode

from scar_moe import ExpertAtlas, ScarConfig, ScarMoE

MEASURED = ["logic", "code", "science", "chat", "general", "arabic"]  # the domains of the measured atlas
DOMAINS = [*MEASURED, "causal"]  # the adapter knows one more, without statistics
SHIPPED_ATLAS = Path(__file__).resolve().parents[1] / "results" / "real_a100" / "expert_atlas.safetensors"


# ---------------------------------------------------------------------------------------------- organ locking
def two_organs(model, **overrides):
    """Organs `keeper` (code) and `spare` (logic) with random weights and non-zero gains, relay organ and aim live."""
    scar = attach_p2(model, relay_organ_experts=4, aim_rank=4, **overrides)
    scar.add_organ("keeper", "code", experts_per_layer=3, layers=[3, 5, 7])
    scar.add_organ("spare", "logic", layers=[4, 5, 6, 7])  # inside the zone and above it (pass 0 only)
    randomize(scar, gates=True)
    assert all(bool(layer.gain) for organ in scar.organs.values() for layer in organ.layers.values())
    return scar


def count_bank_calls(organ) -> list[int]:
    calls: list[int] = []
    for layer in organ.layers.values():
        layer.bank.register_forward_hook(lambda m, args, out: calls.append(args[1].shape[0]))
    return calls


def relay_all(scar, model, ids, mode="auto", **session):
    with scar.session(mode, force_relay_mask=True, **session):
        logits = logits_of(model, ids)
    return logits, scar.last_telemetry


MODES = ["auto", "core=logic", "core=code", "strict_causal"]  # `core=logic` is the domain of the locked organ


@pytest.mark.parametrize("how", ["session", "persistent"])
def test_locked_organ_equals_the_adapter_without_it(model32, how):
    """X and Y mounted, X locked == only Y mounted: `torch.equal`, relay forced on, random weights, non-zero gains."""
    ids = make_ids(2, 10)
    scar = two_organs(model32)
    spare_calls, keeper_calls = count_bank_calls(scar.organs["spare"]), count_bank_calls(scar.organs["keeper"])
    unlocked = {mode: relay_all(scar, model32, ids, mode) for mode in MODES}
    assert spare_calls and keeper_calls

    if how == "persistent":
        scar.set_organ_locked("spare")
        assert scar.locked_organs == {"spare"} and scar.config.organs_off == ["spare"]
        session = {}
    else:
        session = {"organs_off": ["spare"]}
    spare_calls.clear()
    locked = {mode: relay_all(scar, model32, ids, mode, **session) for mode in MODES}
    assert not spare_calls  # never evaluated: not in pass 0, not in a relay cycle
    full, cached = None, None
    with scar.session("strict_causal", **session):
        full = logits_of(model32, ids)
        cached, _ = step_decode(model32, ids)
    assert (full - cached).abs().max() <= 1e-5 and not spare_calls

    # The same adapter with the organ unmounted ...
    state = {key: value.clone() for key, value in scar.state_dict().items() if not key.startswith("organs.spare.")}
    scar.remove_organ("spare")
    assert scar.config.organs_off == [] and list(scar.organs) == ["keeper"]  # the lock goes with the organ
    removed = {mode: relay_all(scar, model32, ids, mode) for mode in MODES}
    # ... and another adapter, on another copy of the backbone, that only ever had Y.
    twin = build_model(num_experts=32)
    other = attach_p2(twin, relay_organ_experts=4, aim_rank=4)
    other.add_organ("keeper", "code", experts_per_layer=3, layers=[3, 5, 7])
    other.load_state_dict(state)  # strict: exactly the tensors of the first adapter minus the locked organ
    alone = {mode: relay_all(other, twin, ids, mode) for mode in MODES}

    for mode in MODES:
        logits, telemetry = locked[mode]
        assert torch.equal(logits, removed[mode][0]), f"{mode}: a locked organ is not the same as no organ"
        assert torch.equal(logits, alone[mode][0]), f"{mode}: differs from the adapter with only the other organ"
        assert telemetry.gated.all() and int(telemetry.cycles.min()) >= 1  # the relay did run
        # Telemetry does not count a locked organ.
        assert telemetry.extra_expert_evals == removed[mode][1].extra_expert_evals == alone[mode][1].extra_expert_evals
        assert telemetry.active_param_multiple == removed[mode][1].active_param_multiple
        assert telemetry.summary() == removed[mode][1].summary()
    # The lock is what made the difference: with the organ live the output and the cost are other ones.
    for mode in ("auto", "core=logic", "strict_causal"):
        assert not torch.equal(unlocked[mode][0], locked[mode][0]), mode
        assert unlocked[mode][1].extra_expert_evals > locked[mode][1].extra_expert_evals, mode
    assert torch.equal(unlocked["core=code"][0], locked["core=code"][0])  # there X has weight 0 anyway (I5)
    assert keeper_calls  # the second organ stayed active throughout


def test_locking_is_per_organ_reversible_and_validated(model32):
    ids = make_ids(2, 10)
    scar = two_organs(model32)
    base, _ = relay_all(scar, model32, ids, "auto", ablate="organs")
    live, _ = relay_all(scar, model32, ids)
    both, _ = relay_all(scar, model32, ids, organs_off=["spare", "keeper"])
    one, _ = relay_all(scar, model32, ids, organs_off="keeper")  # a single name
    assert torch.equal(both, base)  # every organ locked == the `organs` ablation
    assert not torch.equal(one, live) and not torch.equal(one, both)

    scar.set_organ_locked("keeper")
    assert torch.equal(relay_all(scar, model32, ids)[0], one)
    assert torch.equal(relay_all(scar, model32, ids, organs_off=["spare"])[0], both)  # session locks add to it
    scar.set_organ_locked("keeper", False)
    assert scar.locked_organs == frozenset() and torch.equal(relay_all(scar, model32, ids)[0], live)
    scar.set_organ_locked("spare", True)
    scar.set_organ_locked("spare", True)  # idempotent
    assert scar.config.organs_off == ["spare"]

    with pytest.raises(ValueError, match="organs_off names organs that are not mounted"):
        with scar.session("auto", organs_off=["spare", "nope"]):
            pass
    with pytest.raises(KeyError, match="no organ named 'nope'"):
        scar.set_organ_locked("nope")
    with pytest.raises(ValueError, match="organs_off"):
        ScarConfig.for_model(model32, organs_off=["ghost"])
    assert ScarConfig.for_model(model32).organs_off == []

    # A locked organ is not trained by a forward it takes no part in.
    scar.train()
    with scar.session("auto", force_relay_mask=True):
        model32(input_ids=ids, labels=ids).loss.backward()
    assert all(p.grad is None for p in scar.organs["spare"].parameters())
    assert any(p.grad is not None and bool(p.grad.any()) for p in scar.organs["keeper"].parameters())


def test_organ_lock_is_saved_with_the_package(model32, tmp_path):
    ids = make_ids(2, 10)
    scar = two_organs(model32)
    scar.set_organ_locked("spare")
    reference, _ = relay_all(scar, model32, ids)
    scar.save_pretrained(tmp_path)
    assert json.loads((tmp_path / "adapter_config.json").read_text())["organs_off"] == ["spare"]
    assert (tmp_path / "organs" / "organ_spare.safetensors").is_file()  # locked, not removed: the weights are kept
    scar.detach()
    loaded = ScarMoE.from_pretrained(model32, tmp_path)
    assert loaded.config == scar.config and loaded.locked_organs == {"spare"}
    assert torch.equal(relay_all(loaded, model32, ids)[0], reference)
    loaded.set_organ_locked("spare", False)
    assert not torch.equal(relay_all(loaded, model32, ids)[0], reference)  # unlocked: the organ is live again


# ---------------------------------------------------------------------------------------------- domains by name
def measured_atlas(domains=MEASURED, seed: int = 0, experts: int = 32) -> ExpertAtlas:
    """A Stage-I atlas of the tiny backbone with random statistics and non-zero masks."""
    generator = torch.Generator().manual_seed(seed)
    atlas = ExpertAtlas(domains, 8, experts, 4, ZONE["l_start"])
    freq = torch.rand(atlas.freq.shape, generator=generator) * 0.25
    tokens = torch.arange(1, len(domains) + 1) * 100
    entropy, gini = torch.rand(8, generator=generator), torch.rand(8, generator=generator)
    atlas.set_statistics(freq, tokens, delta=1e-3, eps_dormant=0.5, router_entropy=entropy, usage_gini=gini)
    with torch.no_grad():
        atlas.redundancy.copy_(torch.rand(atlas.redundancy.shape, generator=generator))
        for name in ("alpha", "delta_mask", "alpha_lower", "delta_lower"):
            getattr(atlas, name).copy_(torch.randn(getattr(atlas, name).shape, generator=generator) * 0.2)
    return atlas


def test_atlas_statistics_are_mapped_by_domain_name():
    source = measured_atlas()
    target = ExpertAtlas(["causal", "general", "arabic", "chat", "science", "code", "logic"], 8, 32, 4, 3)  # shuffled
    with torch.no_grad():
        target.delta_mask.fill_(0.5)  # values of the receiving atlas for its extra domain are not overwritten
    target.copy_from(source)
    for name in ("freq", "log_ratio", "token_count", "alpha", "delta_mask", "alpha_lower", "delta_lower"):
        for row, domain in enumerate(target.domains[1:], start=1):
            assert torch.equal(getattr(target, name)[row], getattr(source, name)[source.domains.index(domain)]), name
    for name in ("dormant", "router_entropy", "usage_gini", "redundancy"):  # no domain dimension
        assert torch.equal(getattr(target, name), getattr(source, name)), name
    # The domain without a row: no tokens, zero log-ratio, neutral usage (the mean of the measured domains).
    assert int(target.token_count[0]) == 0 and not bool(target.log_ratio[0].any())
    assert torch.allclose(target.freq[0], source.freq.mean(dim=0)) and target.has_statistics
    assert bool((target.delta_mask[0] == 0.5).all()) and not bool(target.alpha[0].any())
    assert all(target.usage_order(layer) == source.usage_order(layer) for layer in range(8))  # allocation unchanged

    # Exactly what atlas cartography gives when the extra domain simply has no tokens.
    same = ExpertAtlas([*MEASURED, "causal"], 8, 32, 4, 3)
    same.copy_from(source, masks=False)
    direct = ExpertAtlas([*MEASURED, "causal"], 8, 32, 4, 3)
    generator = torch.Generator().manual_seed(0)
    freq = torch.cat([torch.rand(source.freq.shape, generator=generator) * 0.25, torch.full((1, 8, 32), 9.0)])
    tokens = torch.cat([torch.arange(1, 7) * 100, torch.zeros(1, dtype=torch.long)])
    direct.set_statistics(freq, tokens, delta=1e-3, eps_dormant=0.5)
    for name in ("freq", "log_ratio", "token_count", "dormant"):
        assert torch.allclose(getattr(same, name).float(), getattr(direct, name).float(), atol=1e-6), name
    assert not bool(same.alpha.any()) and not bool(same.delta_mask.any())  # masks=False: statistics only

    # Same domains, same order: the plain copy it always was. A different l_start: statistics only.
    twin = ExpertAtlas(MEASURED, 8, 32, 4, 3)
    twin.copy_from(source)
    assert all(torch.equal(value, source.state_dict()[key]) for key, value in twin.state_dict().items())
    moved = ExpertAtlas(DOMAINS, 8, 32, 4, 4)
    moved.copy_from(source)
    assert torch.equal(moved.freq[:6], source.freq) and not bool(moved.alpha.any())
    # An atlas without any statistics maps to "no statistics".
    blank = ExpertAtlas(DOMAINS, 8, 32, 4, 3)
    blank.copy_from(ExpertAtlas(MEASURED, 8, 32, 4, 3))
    assert not blank.has_statistics and torch.equal(blank.freq, torch.full((7, 8, 32), 4 / 32))
    # Statistics the receiver held for a domain the new atlas does not know are dropped, not mixed with the new ones.
    reused = ExpertAtlas(DOMAINS, 8, 32, 4, 3)
    reused.copy_from(measured_atlas(DOMAINS, seed=1), masks=False)
    assert int(reused.token_count[6]) == 700 and bool(reused.log_ratio[6].any())
    reused.copy_from(source, masks=False)
    assert int(reused.token_count[6]) == 0 and not bool(reused.log_ratio[6].any())
    assert torch.allclose(reused.freq[6], source.freq.mean(dim=0)) and torch.equal(reused.freq[:6], source.freq)

    with pytest.raises(ValueError, match="only domains this atlas knows"):
        ExpertAtlas(MEASURED, 8, 32, 4, 3).copy_from(measured_atlas(DOMAINS))  # a domain the receiver lacks
    with pytest.raises(ValueError, match="same layers and experts"):
        ExpertAtlas(DOMAINS, 8, 16, 4, 3).copy_from(source)


@pytest.mark.parametrize("via", ["attach", "set_atlas"])
def test_adapter_with_a_domain_that_has_no_atlas_statistics(model32, tmp_path, via):
    ids = make_ids(2, 10)
    base = logits_of(model32, ids)
    atlas = measured_atlas()
    config = ScarConfig.for_model(model32, domains=DOMAINS, **ZONE)
    if via == "attach":
        scar = ScarMoE.attach(model32, config, atlas)
    else:
        scar = ScarMoE.attach(model32, config)
        scar.set_atlas(atlas, masks=True)
    causal = config.domain_index("causal")
    assert scar.atlas.domains == DOMAINS and causal == 6 and scar.atlas.has_statistics
    for name in ("freq", "log_ratio", "token_count", "alpha", "delta_mask"):
        assert torch.equal(getattr(scar.atlas, name)[:6], getattr(atlas, name)), name  # mapped by name
    assert int(scar.atlas.token_count[causal]) == 0 and not bool(scar.atlas.log_ratio[causal].any())
    for layer in range(8):  # the missing domain's masks are zero at every layer, whatever its alpha is
        assert not bool(scar.atlas.mask(layer)[causal].any()) and bool(scar.atlas.mask(layer)[:6].any())
    with torch.no_grad():
        scar.atlas.alpha[causal].fill_(3.0)
    assert not any(bool(scar.atlas.mask(layer)[causal].any()) for layer in range(8))
    # The mode classifier covers every configured domain, measured or not.
    assert scar.mode_classifier.head.shape[0] == 7
    with scar.session("auto"):
        logits_of(model32, ids)
    assert scar.last_outputs.mode_logits.shape == (2, 10, 7)
    # Organ experts still come from the measured usage ranking (the extra domain does not disturb it).
    if via == "attach":
        for layer in (5, 6):
            assert scar.falsifier.expert_index(layer).tolist() == sorted(atlas.usage_order(layer)[:8])

    # An explicit session in the new domain: its mask is zero, so routing and output are the base model's.
    with scar.session("core=causal"):
        assert torch.equal(logits_of(model32, ids), base)
    assert (scar.last_telemetry.domain == causal).all() and scar.last_telemetry.mode == "core"
    with scar.session("core=logic"):
        assert not torch.equal(logits_of(model32, ids), base)  # a measured domain has a live mask

    # An organ bound to the new domain.
    organ = scar.add_organ("causal", domain="causal", layers=[4, 5, 7])
    assert organ.domain_index == causal and scar.config.organs[0].domain == "causal"
    for layer in (4, 5, 7):  # allocated from the measured ranking, after the falsifier
        taken = set(scar.falsifier.expert_index(layer).tolist()) if layer in (5, 6) else set()
        rest = [expert for expert in scar.atlas.usage_order(layer) if expert not in taken]
        assert organ.layer(layer).expert_index.tolist() == sorted(rest[:4])
    randomize(scar, gates=True)
    scar.config.t_min = 2
    calls: dict[int, list[int]] = {4: [], 5: [], 7: []}
    for layer, rows in calls.items():
        organ.layer(layer).bank.register_forward_hook(lambda m, args, out, rows=rows: rows.append(args[1].shape[0]))
    n = ids.numel()
    mask = torch.zeros(ids.shape, dtype=torch.bool)
    mask[0, 2:7] = True  # 5 relayed rows
    with scar.session("core=causal", force_relay_mask=mask):
        active = logits_of(model32, ids)
    # Domain weight 1 on every token: all rows in pass 0, the relayed rows in each of the two relay cycles.
    assert calls == {4: [n, 5, 5], 5: [n, 5, 5], 7: [n]}
    assert (scar.last_telemetry.domain == causal).all()
    for rows in calls.values():
        rows.clear()
    with scar.session("core=causal", force_relay_mask=mask, organs_off=["causal"]):
        locked = logits_of(model32, ids)
    with scar.session("core=logic", force_relay_mask=mask):
        elsewhere = logits_of(model32, ids)
    assert calls == {4: [], 5: [], 7: []}  # locked, or another explicit domain: never evaluated
    assert (active - locked).abs().max() > 1e-4

    # Save / load round trip with the extra domain.
    state = {key: value.clone() for key, value in scar.state_dict().items()}
    scar.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "adapter_config.json").read_text())
    assert saved["domains"] == DOMAINS and saved["organs"][0]["domain"] == "causal"
    scar.detach()
    loaded = ScarMoE.from_pretrained(model32, tmp_path)
    assert loaded.config == scar.config and loaded.atlas.domains == DOMAINS
    assert set(loaded.state_dict()) == set(state)
    assert all(torch.equal(value, state[key]) for key, value in loaded.state_dict().items())
    assert loaded.state_dict()["atlas.freq"].shape[0] == 7 and loaded.mode_classifier.head.shape[0] == 7
    with loaded.session("core=causal", force_relay_mask=mask):
        assert torch.equal(logits_of(model32, ids), active)
    with loaded.session("core=logic", force_relay_mask=mask):
        assert torch.equal(logits_of(model32, ids), elsewhere)
    loaded.remove_organ("causal")
    with loaded.session("core=logic", force_relay_mask=mask):
        assert torch.equal(logits_of(model32, ids), elsewhere)  # isolation: as if the organ were not mounted


def test_atlas_with_a_domain_the_adapter_lacks_is_refused(model32):
    with pytest.raises(ValueError, match="only domains this atlas knows"):
        ScarMoE.attach(model32, ScarConfig.for_model(model32, **ZONE), measured_atlas())  # "arabic" is unknown
    scar = ScarMoE.attach(model32, ScarConfig.for_model(model32, domains=DOMAINS, **ZONE))
    with pytest.raises(ValueError, match="same layers and experts"):
        scar.set_atlas(measured_atlas(experts=16))
    scar.set_atlas(measured_atlas())  # statistics only: the adapter's own masks are kept
    assert scar.atlas.has_statistics and not bool(scar.atlas.alpha.any())


@pytest.mark.skipif(not SHIPPED_ATLAS.is_file(), reason="the measured real-model atlas is not in this checkout")
def test_measured_real_atlas_maps_into_an_adapter_atlas_with_a_causal_domain():
    measured = ExpertAtlas.from_file(SHIPPED_ATLAS)
    assert measured.domains == MEASURED and tuple(measured.freq.shape) == (6, 40, 256) and measured.has_statistics
    target = ExpertAtlas(DOMAINS, 40, 256, measured.top_k, measured.l_start)
    target.copy_from(measured)
    assert torch.equal(target.freq[:6], measured.freq) and torch.equal(target.log_ratio[:6], measured.log_ratio)
    assert torch.equal(target.dormant, measured.dormant) and int(target.token_count[6]) == 0
    assert not bool(target.log_ratio[6].any()) and not any(bool(target.mask(layer)[6].any()) for layer in range(40))
    assert all(target.usage_order(layer) == measured.usage_order(layer) for layer in (20, 28, 35))
