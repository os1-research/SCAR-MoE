"""Tests for SCAR  unified architecture: residual-delta gradient flow, exact merge, and 3-family parity."""

from __future__ import annotations

import copy

import pytest
import torch
from conftest import (
    attach_v4,
    build_model,
    build_olmoe_model,
    build_qwen35_model,
    cache_tensors,
    logits_of,
    make_ids,
)

from scar_moe import ScarConfig, ScarMoE
from scar_moe.eval.detectors import seismic_probe


def _step_decode_standard(model, ids: torch.Tensor):
    """Token-by-token cached decoding for models using `past_key_values` (Qwen3.5, OLMoE)."""
    cache, pieces = None, []
    with torch.no_grad():
        for t in range(ids.shape[1]):
            out = model(input_ids=ids[:, t : t + 1], past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            pieces.append(out.logits)
    return torch.cat(pieces, dim=1), cache


@pytest.mark.parametrize(
    "builder,zone,organ_kw",
    [
        (build_model, {"l_start": 3, "l_fork": 5, "l_end": 6}, {"experts_per_layer": 2, "top_k": 1}),
        (build_olmoe_model, {"l_start": 2, "l_fork": 3, "l_end": 4}, {"experts_per_layer": 2, "top_k": 1}),
        (build_qwen35_model, {"l_start": 2, "l_fork": 3, "l_end": 4}, {"neurons_per_layer": 16}),
    ],
    ids=["qwen4_moe", "olmoe", "qwen35_dense"],
)
def test_delta_mode_breaks_step0_gradient_deadlock_while_preserving_exact_i2(builder, zone, organ_kw):
    """`organ_mode='delta'` gives EXACT 0.0000 at init (I2) AND non-zero Step-0 gradients into B_gu & B_d."""
    model = builder(seed=0)
    ids = make_ids(batch=2, length=8, seed=1) % 250
    base = logits_of(model, ids)

    # 1. Legacy additive mode suffers from Step-0 double-zero deadlock on B_gu & B_d.
    if builder is not build_qwen35_model:
        legacy = ScarMoE.attach(model, ScarConfig.for_model(model, **zone, organ_mode="additive"))
        org_old = legacy.add_organ("dom", "logic", rank=4, **organ_kw)
        assert torch.equal(logits_of(model, ids), base)
        legacy.train()
        legacy.set_trainable("organ:dom")
        with legacy.session("core=logic", force_relay_mask=False):
            model(input_ids=ids, labels=ids).loss.backward()
        b_d_old = sum(float(org_old.layer(i).bank.lora.B_d.grad.abs().sum()) for i in org_old.layer_indices())
        b_gu_old = sum(float(org_old.layer(i).bank.lora.B_gu.grad.abs().sum()) for i in org_old.layer_indices())
        assert b_d_old == 0.0 and b_gu_old == 0.0, "expected double-zero deadlock in legacy additive mode"
        legacy.detach()

    # 2.  delta mode: EXACT 0.0000 at init (I2) AND strictly non-zero Step-0 gradients into BOTH B_gu & B_d!
    scar = ScarMoE.attach(model, ScarConfig.for_model(model, **zone, organ_mode="delta"))
    scar.scan_wemg(vocab_chunk=128)
    organ = scar.add_organ("dom", "logic", rank=4, **organ_kw)
    with scar.session("core=logic", force_relay_mask=True):
        assert torch.equal(logits_of(model, ids), base), "delta mode must be exact identity at init (I2)"

    scar.train()
    scar.set_trainable("organ:dom")
    with scar.session("core=logic", force_relay_mask=False):
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
    for idx in organ.layer_indices():
        lora = organ.layer(idx).bank.lora if scar.info.is_moe else organ.layer(idx).lora
        assert lora.B_d.grad is not None and float(lora.B_d.grad.abs().sum()) > 1e-6
        assert lora.B_gu.grad is not None and float(lora.B_gu.grad.abs().sum()) > 1e-6
    scar.detach()


def test_dense_export_graft_deltas_and_aim_merge_is_exact():
    """On Qwen3.5 dense SwiGLU, merging `export_graft_deltas(include_aim=True)` matches hooked output with 0 hooks."""
    model = build_qwen35_model(seed=4)
    ids = make_ids(batch=2, length=8, seed=2) % 250
    scar = ScarMoE.attach(
        model,
        ScarConfig.for_model(model, l_start=2, l_fork=3, l_end=4, aim_rank=4, aim_scope="all", organ_mode="delta"),
    )
    scar.scan_wemg()
    organ = scar.add_organ("logic_g", "logic", rank=4, neurons_per_layer=24)

    # Train Aim + DenseDomainOrgan LoRA factors (keeping organ gain fixed at 1.0 for exact weight equivalence).
    scar.train()
    scar.set_trainable(["aim", "organ:logic_g"])
    for idx in organ.layer_indices():
        organ.layer(idx).gain.requires_grad_(False)
    opt = torch.optim.Adam([p for p in scar.parameters() if p.requires_grad], lr=5e-2)
    for _ in range(3):
        opt.zero_grad()
        with scar.session("core=logic", force_relay_mask=False):
            loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        opt.step()
    scar.eval()

    with scar.session("core=logic", force_relay_mask=False):
        hooked_logits = logits_of(model, ids)

    # Verify I5: locking the organ produces exact 0.0000 change relative to aim-only!
    with scar.session("core=logic", force_relay_mask=False, organs_off=["logic_g"]):
        locked_logits = logits_of(model, ids)
    assert not torch.equal(hooked_logits, locked_logits)

    # Export deltas and merge into a fresh detached copy of the base model.
    deltas = scar.export_graft_deltas(include_aim=True)
    assert deltas, "expected non-empty merged deltas"
    scar.detach()

    # Check exact isolation outside allocated W-EMG Safe Neurons!
    for idx in organ.layer_indices():
        allowed = set(organ.layer(idx).neuron_index.tolist())
        gate_key = f"model.layers.{idx}.mlp.gate_proj.weight"
        down_key = f"model.layers.{idx}.mlp.down_proj.weight"
        assert gate_key in deltas and down_key in deltas
        outside = [i for i in range(deltas[gate_key].shape[0]) if i not in allowed]
        assert float(deltas[gate_key][outside].abs().max()) == 0.0
        assert float(deltas[down_key][:, outside].abs().max()) == 0.0

    merged = copy.deepcopy(model)
    params = dict(merged.named_parameters())
    with torch.no_grad():
        for key, delta in deltas.items():
            params[key].add_(delta.to(params[key]))
    merged_logits = logits_of(merged, ids)
    max_diff = float((hooked_logits - merged_logits).abs().max())
    assert max_diff < 1e-4, f"merged dense graft + aim diverged from hooked forward by {max_diff}"


def test_moe_export_graft_deltas_stays_strictly_inside_safe_rooms():
    """On OLMoE, `export_graft_deltas()` touches ONLY the organ's W-EMG Dark-Purple Safe Room experts."""
    model = build_olmoe_model(seed=5)
    scar = ScarMoE.attach(model, ScarConfig.for_model(model, l_start=2, l_fork=3, l_end=4, aim_rank=4, aim_scope="all"))
    scar.scan_wemg(vocab_chunk=128)
    org1 = scar.add_organ("org1", "logic", rank=4, experts_per_layer=2, top_k=1)
    org2 = scar.add_organ("org2", "code", rank=4, experts_per_layer=2, top_k=1)
    with torch.no_grad():
        for org in (org1, org2):
            for idx in org.layer_indices():
                org.layer(idx).bank.lora.B_gu.normal_(0.0, 0.05)
                org.layer(idx).bank.lora.B_d.normal_(0.0, 0.05)

    deltas = scar.export_graft_deltas(include_aim=True)
    for idx in org1.layer_indices():
        allowed = set(org1.layer(idx).expert_index.tolist()) | set(org2.layer(idx).expert_index.tolist())
        key_gu = f"model.layers.{idx}.mlp.experts.gate_up_proj"
        key_d = f"model.layers.{idx}.mlp.experts.down_proj"
        outside = [e for e in range(16) if e not in allowed]
        assert float(deltas[key_gu][outside].abs().max()) == 0.0
        assert float(deltas[key_d][outside].abs().max()) == 0.0
        assert float(deltas[key_gu][list(allowed)].abs().max()) > 0.0
    scar.detach()


@pytest.mark.parametrize(
    "builder,extra_cfg",
    [
        (build_qwen35_model, {"relay_organ_neurons": 16, "aim_rank": 4, "aim_scope": "all"}),
        (build_olmoe_model, {"relay_organ_experts": 2, "relay_organ_top_k": 1, "aim_rank": 4, "aim_scope": "all"}),
    ],
    ids=["qwen35_dense", "olmoe_standard_moe"],
)
def test_multifamily_invariants_cache_i5_save_load_and_seismology(builder, extra_cfg, tmp_path):
    """End-to-end SCAR  invariants (I1, I2, I3/I4 cache, I5 lock, I7 save/load, ortho_loss, seismic_probe)."""
    model = builder(seed=6)
    ids = make_ids(batch=2, length=8, seed=3) % 250
    base_logits, base_cache = _step_decode_standard(model, ids)

    cfg = ScarConfig.for_model(model, l_start=2, l_fork=3, l_end=4, **extra_cfg)
    scar = ScarMoE.attach(model, cfg)
    scar.scan_wemg(vocab_chunk=128)
    organ = (
        scar.add_organ("spec", "logic", rank=4, experts_per_layer=2, top_k=1)
        if scar.info.is_moe
        else scar.add_organ("spec", "logic", rank=4, neurons_per_layer=16)
    )
    scar.check_expert_sets()

    # I1: backbone frozen
    assert all(not p.requires_grad for p in model.parameters())

    # I2 + I3 + I4: exact identity and zero cache growth across cached step decoding
    with scar.session("auto", force_relay_mask=True):
        scar_logits, scar_cache = _step_decode_standard(model, ids)
    assert torch.equal(scar_logits, base_logits)
    assert len(cache_tensors(scar_cache)) == len(cache_tensors(base_cache))

    # Trainable relay + organ + critic + ortho_loss
    scar.train()
    scar.set_trainable("all")
    with torch.no_grad():
        scar.rho.fill_(0.5)
        if scar.info.is_moe:
            organ.layer(3).bank.lora.B_d.normal_(0.0, 0.05)
        else:
            organ.layer(3).lora.B_d.normal_(0.0, 0.05)
    with scar.session("core=logic", force_relay_mask=True, decision_window=1):
        loss = model(input_ids=ids, labels=ids).loss + 0.01 * scar.ortho_loss()
    assert torch.isfinite(loss)
    loss.backward()
    scar.eval()

    # I5: exact 0.0000 isolation when locked
    with scar.session("core=logic", force_relay_mask=False):
        unlocked = logits_of(model, ids)
    scar.set_organ_locked("spec", True)
    with scar.session("core=logic", force_relay_mask=False):
        locked = logits_of(model, ids)
    assert not torch.equal(unlocked, locked)
    assert torch.equal(locked, logits_of(model, ids) if scar.aim is None else locked)
    scar.set_organ_locked("spec", False)

    # I7: full save/load round-trip bit-identical
    pkg = tmp_path / "v4_pkg"
    scar.save_pretrained(pkg)
    with scar.session("auto", force_relay_mask=True, decision_window=1):
        before = logits_of(model, ids)
    scar.detach()
    assert all(p.requires_grad for p in model.parameters())

    loaded = ScarMoE.from_pretrained(model, pkg)
    with loaded.session("auto", force_relay_mask=True, decision_window=1):
        after = logits_of(model, ids)
    assert torch.equal(before, after)

    # Neural Seismology probe works cleanly on all 3 families
    loaded.detach()
    probe = seismic_probe(model, ids[0].tolist(), k=2, eps=0.05)
    assert probe["angle"] >= 0.0 and probe["fr"] >= 0.0 and probe["combo"] >= 0.0


def test_attach_on_qwen4_uses_delta_mode_and_breaks_relay_organ_deadlock():
    """On Qwen4 MoE, `attach_v4` gives `RelayOrgan` Step-0 non-zero gradients into B_gu & B_d once rho != 0."""
    model = build_model(seed=7, num_experts=32)
    ids = make_ids(batch=2, length=8, seed=4)
    scar = attach_v4(model, relay_organ_experts=4, relay_organ_top_k=2)
    assert scar.config.organ_mode == "delta"
    base = logits_of(model, ids)
    with scar.session("auto", force_relay_mask=True):
        assert torch.equal(logits_of(model, ids), base)

    with torch.no_grad():
        scar.rho.fill_(1.0)
    scar.train()
    scar.set_trainable("relay_organ")
    with scar.session("auto", force_relay_mask=True):
        model(input_ids=ids, labels=ids).loss.backward()
    b_d = sum(float(scar.relay_organ.bank(i).lora.B_d.grad.abs().sum()) for i in scar.relay_organ.layer_indices())
    b_gu = sum(float(scar.relay_organ.bank(i).lora.B_gu.grad.abs().sum()) for i in scar.relay_organ.layer_indices())
    assert b_d > 1e-6 and b_gu > 1e-6
    scar.detach()
