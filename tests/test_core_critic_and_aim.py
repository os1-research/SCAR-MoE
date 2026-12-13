"""Invariants I1-I7 under the legacy defaults with every component of Addendum C mounted (docs/ROW_BRAKE_LEGACY.md)."""

from __future__ import annotations

import json

import pytest
import torch
from conftest import (
    ROW_BRAKE_LEGACY,
    attach_p2,
    balance_gate,
    build_model,
    cache_tensors,
    logits_of,
    make_ids,
    randomize,
    step_decode,
    zero_init_names,
)

from scar_moe import ScarConfig, ScarMoE
from scar_moe.backbone import count_hooks

MODES = ["auto", "core=logic", "strict_causal"]


def everything(model, **overrides):
    """Critic falsifier, hinge brake, relay organ, aim organ and two domain organs."""
    scar = attach_p2(model, **{"relay_organ_experts": 4, "aim_rank": 4, **overrides})
    scar.add_organ("logic_plus", "logic")
    scar.add_organ("coder", "code", experts_per_layer=3, layers=[4, 6, 7])
    return scar


# ---------------------------------------------------------------------------------------------- I1
def test_i1_frozen_backbone_and_exact_detach(model32, ids):
    base = logits_of(model32, ids)
    flags = {name: p.requires_grad for name, p in model32.named_parameters()}
    weights = {name: value.clone() for name, value in model32.state_dict().items()}
    scar = everything(model32)
    assert all(not p.requires_grad for p in model32.parameters())
    assert {id(p) for p in scar.parameters()}.isdisjoint(id(p) for p in model32.parameters())
    assert set(model32.state_dict()) == set(weights)  # nothing was registered on the backbone
    randomize(scar, gates=True)
    scar.train()
    optimizer = torch.optim.SGD(scar.parameters(), lr=0.05)
    marks = torch.zeros(ids.shape, dtype=torch.bool)
    marks[:, -2:] = True
    for _ in range(2):
        with scar.session("auto", force_relay_mask=True, decision_mask=marks, brake_force=True):
            loss = model32(input_ids=ids, labels=ids).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    assert all(p.grad is None for p in model32.parameters())
    for name, value in model32.state_dict().items():
        assert torch.equal(value, weights[name]), f"base tensor {name} was modified"
    scar.export_aim_deltas()  # reading the deltas does not touch the base weights either
    assert all(torch.equal(value, weights[name]) for name, value in model32.state_dict().items())
    scar.detach()
    assert {name: p.requires_grad for name, p in model32.named_parameters()} == flags
    assert count_hooks(model32) == 0 and torch.equal(logits_of(model32, ids), base)


# ---------------------------------------------------------------------------------------------- I2
def test_zero_init_parameters_are_exactly_the_write_gates(model32):
    scar = everything(model32)
    zero = zero_init_names(scar)
    names = [name for name, _ in scar.named_parameters()]
    gates = {"rho", "brake.v_brake", "atlas.alpha", "atlas.delta_mask", "relay_organ.gain"}
    gates |= {name for name in names if name.endswith((".B_gu", ".B_d"))}  # LoRA B: falsifier, relay organ, organs
    gates |= {name for name in names if name.startswith("organs.") and name.endswith(".gain")}
    gates |= {name for name in names if name.startswith("aim.") and name.endswith(".B")}  # the aim's LoRA B
    gates |= {"verdict.refine.up", "verdict.feedback.up"}
    assert gates <= zero
    assert (zero - gates) == {name for name in names if name.endswith(".router_delta")}  # dR may stay zero
    head_gates = [name for name in names if name.endswith(".head_gate")]
    assert len(head_gates) == 2 and not set(head_gates) & zero  # per-head gates start at 1


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("grad", [False, True])
def test_i2_identity_at_init(model32, ids, mode, grad):
    base = logits_of(model32, ids)
    scar = everything(model32, aim_scope="all" if grad else "gated")
    randomize(scar, gates=False)  # every non-zero-init parameter random, every write gate still zero
    marks = torch.ones(ids.shape, dtype=torch.bool)
    with scar.session(mode, force_relay_mask=True, decision_mask=marks, brake_force=True):
        with torch.set_grad_enabled(grad):
            out = model32(input_ids=ids).logits
    assert torch.equal(out.detach(), base) and out.requires_grad == grad
    telemetry = scar.last_telemetry
    assert telemetry.gated.all() and (telemetry.cycles >= 1).all() and telemetry.decision.all()
    assert telemetry.summary()["brake_rows"] == ids.numel()  # the brake is forced open: v_brake = 0 adds nothing
    scar.train()
    with scar.session(mode, force_relay_mask=True, decision_mask=marks, brake_force=True), torch.no_grad():
        assert torch.equal(model32(input_ids=ids).logits, base)
    scar.eval()
    for quiet in ("fast", "off"):
        with scar.session(quiet):
            assert torch.equal(logits_of(model32, ids), base)
    assert torch.equal(step_decode(model32, ids)[0], step_decode(build_model(num_experts=32), ids)[0])


def test_i2_every_row_brake_legacy_write_gate_is_live(model32, ids):
    base = logits_of(model32, ids)
    scar = everything(model32)
    zero = randomize(scar, gates=False)
    marks = torch.ones(ids.shape, dtype=torch.bool)

    def run(**session):
        with scar.session("auto", force_relay_mask=True, **session):
            return logits_of(model32, ids)

    def opened(*names, value=0.4, **session):
        parameters = dict(scar.named_parameters())
        with torch.no_grad():
            for name in names:
                parameters[name].fill_(value)
            out = run(**session)
            for name in names:
                parameters[name].zero_()
        return out

    assert torch.equal(run(), base)
    assert not torch.equal(opened("aim.layers.4.B", value=0.05), base)  # pass 0: not behind the commit gain
    assert not torch.equal(opened("aim.layers.7.B", value=0.05), base)  # a layer above the zone
    assert torch.equal(opened("relay_organ.gain"), base)  # behind the commit gain ...
    assert not torch.equal(opened("relay_organ.gain", "rho"), base)
    assert torch.equal(opened("brake.v_brake"), base)  # ... and the brake needs decision rows with an open gate
    scar.config.tau_danger = 1.0  # D_clash <= 1: the hinge is closed on every row
    assert torch.equal(opened("brake.v_brake", decision_mask=marks), base)
    assert not bool(scar.last_outputs.brake_gate.any()) and scar.last_outputs.decision.all()
    assert not torch.equal(opened("brake.v_brake", decision_mask=marks, brake_force=True), base)
    scar.config.tau_danger = 0.0  # D_clash > 0: open without being forced
    assert not torch.equal(opened("brake.v_brake", decision_mask=marks), base)
    scar.config.tau_danger = 0.65
    assert torch.equal(run(), base)  # all gates closed again
    randomize(scar, gates=True)
    assert zero == zero_init_names(scar) and (run() - base).abs().max() > 1e-3


# ---------------------------------------------------------------------------------------------- I3 / I4
@pytest.mark.parametrize("scope", ["gated", "all"])
def test_i3_cache_equivalence_with_everything_live(scope):
    model = build_model(num_experts=32)
    ids = make_ids(2, 12)
    scar = everything(model, aim_scope=scope, brake_scope="all", audit_fraction=0.25, t_max=3)
    randomize(scar, gates=True)
    gate = balance_gate(scar, model, ids)
    scar.config.tau_safe = scar.config.tau_danger = 0.3  # an open, per-token brake on part of the relayed rows
    assert not scar.training
    full = logits_of(model, ids)
    outputs = scar.last_outputs
    assert torch.equal(scar.last_telemetry.gated, gate) and bool(scar.last_telemetry.audited.any())
    assert bool((outputs.brake_gate > 0).any())
    assert (full - logits_of(build_model(num_experts=32), ids)).abs().max() > 1e-3
    stepped, _ = step_decode(model, ids)
    assert (full - stepped).abs().max() <= 1e-5
    with scar.session("strict_causal"), torch.no_grad():  # prefix through the cache, the rest in one chunk
        prefix = model(input_ids=ids[:, :5], use_cache=True)
        rest = model(input_ids=ids[:, 5:], cache=prefix.cache, use_cache=True)
        whole = model(input_ids=ids).logits
    assert (torch.cat([prefix.logits, rest.logits], dim=1) - whole).abs().max() <= 1e-5
    with scar.session("core=code"):
        assert (logits_of(model, ids) - step_decode(model, ids)[0]).abs().max() <= 1e-5


def test_i4_zero_cache_growth_without_the_aim_organ(model32, ids):
    """The relay, the relay organ and the critic never touch the cache: zone layers hold the pass-0 entries."""
    scar = attach_p2(model32, relay_organ_experts=4)
    scar.add_organ("logic_plus", "logic")
    randomize(scar, gates=True)
    l_end = scar.config.l_end
    marks = torch.zeros(ids.shape, dtype=torch.bool)
    marks[:, -2:] = True

    def caches(force, **session):
        with scar.session("auto", force_relay_mask=force, **session), torch.no_grad():
            return cache_tensors(model32(input_ids=ids, use_cache=True).cache)

    with_relay, without = caches(True, decision_mask=marks, brake_force=True), caches(False)
    changed_above = False
    for layer, (on, off) in enumerate(zip(with_relay, without)):
        assert [t.shape for t in on] == [t.shape for t in off], f"cache entry of layer {layer} grew"
        if layer <= l_end:
            assert all(torch.equal(a, b) for a, b in zip(on, off)), f"cache of zone layer {layer} changed"
        else:
            changed_above |= any(not torch.equal(a, b) for a, b in zip(on, off))
    assert changed_above  # layers above the zone legitimately see the committed state
    with torch.no_grad():
        base = cache_tensors(build_model(num_experts=32)(input_ids=ids, use_cache=True).cache)
    assert [[t.shape for t in layer] for layer in with_relay] == [[t.shape for t in layer] for layer in base]


# ---------------------------------------------------------------------------------------------- I5 / I6
def test_i5_isolation_with_the_row_brake_legacy_components(model32, ids):
    scar = everything(model32)
    randomize(scar, gates=True)

    def run(mode):
        with scar.session(mode, force_relay_mask=True):
            return logits_of(model32, ids)

    chat_all, logic_all = run("core=chat"), run("core=logic")
    scar.remove_organ("coder")
    logic_only = run("core=logic")
    scar.remove_organ("logic_plus")
    assert torch.equal(run("core=chat"), chat_all)  # weight 0 on every token: as if no organ were mounted
    assert torch.equal(logic_all, logic_only) and not torch.equal(run("core=logic"), logic_only)


def test_i6_extra_work_is_proportional_to_the_relayed_rows(model32, ids):
    scar = everything(model32)
    randomize(scar, gates=True)
    scar.config.t_min = 2
    log = []
    for index, layer in enumerate(model32.model.layers):
        experts = layer.mlp.experts
        original = experts.forward

        def wrapped(x, top_k_index, top_k_weights, _original=original, _index=index):
            log.append((_index, x.shape[0], top_k_index.shape[1]))
            return _original(x, top_k_index, top_k_weights)

        experts.forward = wrapped
    mask = torch.zeros(ids.shape, dtype=torch.bool)
    mask[0, [2, 3]] = True
    mask[1, [4, 8, 9]] = True
    n, g = ids.numel(), 5
    try:
        with scar.session("core=chat", force_relay_mask=mask):
            logits_of(model32, ids)
        relayed = list(log)
        log.clear()
        with scar.session("core=chat", force_relay_mask=False):
            logits_of(model32, ids)
    finally:
        for layer in model32.model.layers:
            del layer.mlp.experts.forward
    for layer in range(8):
        calls = [(rows, slots) for index, rows, slots in relayed if index == layer]
        assert calls == ([(n, 4), (g, 4), (g, 4)] if 3 <= layer <= 6 else [(n, 4)]), f"layer {layer}"
    assert [(rows, slots) for _, rows, slots in log] == [(n, 4)] * 8  # un-relayed tokens cost nothing extra
    assert scar.last_telemetry.extra_expert_evals == 0 and scar.last_telemetry.active_param_multiple == 1.0
    with scar.session("core=chat", force_relay_mask=mask):
        logits_of(model32, ids)
    # Per relayed row and cycle: K routed experts on 4 zone layers, K_fal falsifier experts on 2 fork layers and
    # top_k relay-organ experts on 4 zone layers (the domain organs belong to other domains here).
    assert scar.last_telemetry.extra_expert_evals == 2 * g * (4 * 4 + 2 * 4 + 4 * 2)


# ---------------------------------------------------------------------------------------------- I7
def test_i7_round_trip_with_every_row_brake_legacy_component(model32, tmp_path):
    ids = make_ids(2, 12)
    scar = everything(model32, t_max=3, audit_fraction=0.25)
    randomize(scar, gates=True)
    balance_gate(scar, model32, ids)
    scar.config.tau_safe, scar.config.tau_danger, scar.config.brake_width = 0.3, 0.4, 0.2
    scar.set_organ_locked("coder")
    scar.config.calibration["tau_danger"] = {"tau_danger": 0.4, "auc": 0.875}
    marks = torch.zeros(ids.shape, dtype=torch.bool)
    marks[:, -3:] = True

    def outputs(adapter):
        results = []
        sessions = (
            dict(mode="auto"),
            dict(mode="auto", force_relay_mask=True, decision_mask=marks),
            dict(mode="auto", decision_window=4),
            dict(mode="core=logic", force_relay_mask=True, decision_mask=marks, brake_force=True),
            dict(mode="strict_causal", organs_off=["logic_plus"]),
            dict(mode="fast"),
        )
        for session in sessions:
            with adapter.session(**session):
                results.append(logits_of(model32, ids))
                results.append(adapter.last_outputs.brake_gate)
                results.append(adapter.last_outputs.d_clash)
        return results

    reference = outputs(scar)
    logits, brake_gate, d_clash = reference[3:6]  # the forced session with decision rows
    assert bool(brake_gate.any()) and not bool(brake_gate.all()) and bool(d_clash.any())  # a live, selective brake
    state = {key: value.clone() for key, value in scar.state_dict().items()}
    scar.save_pretrained(tmp_path / "pkg")
    files = sorted(p.relative_to(tmp_path / "pkg").as_posix() for p in (tmp_path / "pkg").rglob("*") if p.is_file())
    assert files == [
        "adapter_config.json",
        "expert_atlas.safetensors",
        "latent_relay_bridge.safetensors",
        "modeling_scar_hook.py",
        "organ_aim.safetensors",
        "organ_falsifier.safetensors",
        "organ_relay.safetensors",
        "organs/organ_coder.safetensors",
        "organs/organ_logic_plus.safetensors",
    ]
    config = json.loads((tmp_path / "pkg" / "adapter_config.json").read_text())
    for name, value in (
        ("falsifier_role", "critic"), ("brake_gate", "hinge"), ("brake_scope", "decision"), ("brake_width", 0.2),
        ("relay_organ_experts", 4), ("aim_rank", 4), ("aim_scope", "gated"), ("organs_off", ["coder"]),
    ):
        assert config[name] == value, name
    scar.detach()
    loaded = ScarMoE.from_pretrained(model32, tmp_path / "pkg")
    assert loaded.is_attached and not loaded.training and loaded.config == scar.config
    assert set(loaded.state_dict()) == set(state)
    for key, value in loaded.state_dict().items():
        assert torch.equal(value, state[key]), key
    for got, expected in zip(outputs(loaded), reference):
        assert torch.equal(got, expected)  # identical outputs after the round trip
    loaded.detach()
    twin = build_model(num_experts=32)  # ... also on a fresh copy of the backbone
    other = ScarMoE.from_pretrained(twin, tmp_path / "pkg")
    with other.session("auto", force_relay_mask=True, decision_mask=marks):
        assert torch.equal(logits_of(twin, ids), reference[3])


# ---------------------------------------------------------------------------------------------- real layout
def test_row_brake_legacy_defaults_end_to_end_on_the_40_layer_layout():
    model = build_model(
        num_hidden_layers=40,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 10,
        num_experts=64,
        num_experts_per_tok=8,
    )
    ids = make_ids(2, 6)
    base = logits_of(model, ids)
    # `for_model` plus the legacy values of the later fields (`ROW_BRAKE_LEGACY`: anti-repeat penalty, legacy bridge, ...).
    scar = ScarMoE.attach(model, ScarConfig.for_model(model, relay_organ_experts=8, aim_rank=4, **ROW_BRAKE_LEGACY))
    cfg = scar.config
    assert (cfg.l_start, cfg.l_fork, cfg.l_end, cfg.falsifier_role) == (20, 28, 35, "critic")
    assert (cfg.anti_repeat_mode, cfg.bridge_init, cfg.brake_pool) == ("penalty", "legacy", "row")
    assert scar.relay_organ.layer_indices() == list(range(20, 36)) and scar.relay_organ.gain.shape == (2, 16)
    assert scar.aim.layer_indices() == list(range(20, 40))
    assert sum(layer.head_gate is not None for layer in scar.aim.layers.values()) == 5  # layers 23, 27, ..., 39
    scar.check_expert_sets()
    randomize(scar, gates=False)
    with scar.session("strict_causal", decision_window=2):
        assert torch.equal(logits_of(model, ids), base)
    randomize(scar, gates=True)
    with scar.session("strict_causal"):
        full = logits_of(model, ids)
        stepped, _ = step_decode(model, ids)
    assert not torch.equal(full, base) and (full - stepped).abs().max() <= 1e-5
    with scar.session("strict_causal", ablate={"falsifier"}):
        assert torch.equal(logits_of(model, ids), full)  # I8: no decision rows, so the brake is closed
    scar.detach()
    assert torch.equal(logits_of(model, ids), base) and count_hooks(model) == 0


# ---------------------------------------------------------------------------------------------- gradients
def test_every_parameter_is_trained_by_its_own_loss_in_the_critic_role(model32, ids):
    """A9 for legacy: with the write gates open, the language-model loss reaches every answer-path parameter and
    a loss on `D_clash` every critic parameter; no parameter is dead, none is shared between the two."""
    scar = everything(model32)
    freq = torch.rand(scar.atlas.freq.shape, generator=torch.Generator().manual_seed(0)) * 0.25
    scar.atlas.set_statistics(freq, torch.full((5,), 100), delta=1e-3, eps_dormant=0.1)  # log_ratio != 0
    randomize(scar, gates=True)
    scar.config.tau_danger, scar.config.brake_width = 0.3, 0.5  # decision rows inside the ramp of the hinge
    scar.train()
    marks = torch.ones(ids.shape, dtype=torch.bool)
    groups = scar.parameters_by_group()
    assert set(groups) == {
        "masks", "gate", "bridge", "anti_repeat", "commit", "falsifier", "verdict", "brake", "relay_organ", "aim",
        "organ:logic_plus", "organ:coder",
    }

    def received(loss) -> set[str]:
        scar.zero_grad()
        loss.backward()
        return {name for name, p in scar.named_parameters() if p.grad is not None and bool(p.grad.any())}

    with scar.session("auto", force_relay_mask=True, decision_mask=marks):
        answer = received(model32(input_ids=ids, labels=ids).loss)
    with scar.session("auto", force_relay_mask=True, decision_mask=marks):
        model32(input_ids=ids)
    critic = received(scar.last_outputs.final_d_clash().mean() + scar.last_outputs.brake_gate.mean())
    names = {name for name, _ in scar.named_parameters()}
    inert = {name for name in names if name.startswith(("verdict.refine.", "verdict.feedback."))}  # coupled role only
    calibrated = {"anti_repeat.g_rep"}  # only moves the discrete selection: gradient is not guaranteed (A11)
    assert critic == {name for name in names if name.startswith("falsifier.")} | {"verdict.P", "verdict.Q"}
    assert answer | calibrated == names - critic - inert
    assert not answer & critic and "brake.v_brake" in answer and "rho" in answer
    assert all(p.grad is None for p in model32.parameters())


# ---------------------------------------------------------------------------------------------- dtypes
def test_bfloat16_backbone_with_every_row_brake_legacy_component():
    """Float32 adapter on a bfloat16 backbone: exact identity, exact I8, a live brake and float32 gradients."""
    model = build_model(num_experts=32).to(torch.bfloat16)
    ids = make_ids(2, 10)
    base = logits_of(model, ids)
    scar = everything(model)
    assert all(p.dtype == torch.float32 for p in scar.parameters())
    marks = torch.zeros(ids.shape, dtype=torch.bool)
    marks[:, -3:] = True
    randomize(scar, gates=False)
    for mode in MODES:
        with scar.session(mode, force_relay_mask=True, decision_mask=marks, brake_force=True):
            assert torch.equal(logits_of(model, ids), base), mode  # identity is exact in bf16 as well

    randomize(scar, gates=True)
    with torch.no_grad():
        scar.brake.v_brake.zero_()
    with scar.session("auto", force_relay_mask=True, ablate={"falsifier"}):
        reference = logits_of(model, ids)
    assert reference.dtype == torch.bfloat16 and not torch.equal(reference, base)
    generator = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for name, parameter in scar.named_parameters():
            if name.startswith(("falsifier.", "verdict.")):
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.4)
    with scar.session("auto", force_relay_mask=True, decision_mask=marks):
        assert torch.equal(logits_of(model, ids), reference)  # I8, bit for bit, on the bf16 stream

    with torch.no_grad():
        scar.brake.v_brake.normal_(std=0.3, generator=generator)
    scar.config.tau_danger = 0.0
    with scar.session("auto", force_relay_mask=True, decision_mask=marks, debug=True):
        braked = logits_of(model, ids)
    outputs, trace = scar.last_outputs, scar.last_trace
    assert not torch.equal(braked, reference) and torch.isfinite(braked.float()).all()
    assert outputs.brake_gate.dtype == torch.float32 and outputs.d_clash.dtype == torch.float32
    assert trace.committed.dtype == torch.bfloat16 and scar.last_telemetry.summary()["brake_rows"] == 6
    flat = marks.flatten()
    with scar.session("auto", force_relay_mask=True, decision_mask=marks, ablate="brake", debug=True):
        logits_of(model, ids)
    assert torch.equal(trace.committed[~flat], scar.last_trace.committed[~flat])  # closed rows: exactly unchanged
    assert not torch.equal(trace.committed[flat], scar.last_trace.committed[flat])

    scar.train()
    with scar.session("auto", force_relay_mask=True, decision_mask=marks, brake_force=True):
        model(input_ids=ids).logits.float().pow(2).mean().backward()
    for name in ("rho", "relay_organ.gain", "aim.layers.4.B", "aim.layers.7.head_gate", "brake.v_brake", "bridge.U"):
        grad = dict(scar.named_parameters())[name].grad
        assert grad is not None and grad.dtype == torch.float32 and bool(grad.any()), name
    assert all(p.grad is None and p.dtype == torch.bfloat16 for p in model.parameters())
    scar.eval()
    with scar.session("auto", decision_window=3):
        generated = model.generate(ids, max_new_tokens=3, do_sample=False)
    assert generated.shape == (2, 13)
    scar.config.aim_scope = "all"
    assert {delta.dtype for delta in scar.export_aim_deltas().values()} == {torch.float32}
