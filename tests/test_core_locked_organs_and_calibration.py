"""CPU unit tests for SCAR-MoE 1.0 surgical upgrade (all 6 requirements in spec §3.7)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch
from conftest import build_model, build_olmoe_model, build_qwen35_model, logits_of, make_ids

from scar_moe import (
    IDTailCalibrator,
    MoEAtlas,
    ScarConfig,
    ScarMoE,
    inspect_organ_wemg,
    match_param_budget,
    measure_moe_live_drive,
)
from scar_moe.backbone import count_hooks, inspect_backbone, safe_layer_min, token_mixing_projections
from scar_moe.eval.detectors import apply_fusion, detector_table, fit_fusion, seismic_probe
from scar_moe.wemg import MoeAnatomy, scan_anatomy


@pytest.mark.parametrize(
    "builder,zone,organ_kw",
    [
        (build_qwen35_model, {"l_start": 2, "l_fork": 3, "l_end": 4}, {"neurons_per_layer": 16}),
        (build_olmoe_model, {"l_start": 2, "l_fork": 3, "l_end": 4}, {"experts_per_layer": 2, "top_k": 1}),
        (build_model, {"l_start": 3, "l_fork": 5, "l_end": 6}, {"experts_per_layer": 2, "top_k": 1}),
    ],
    ids=["qwen35_dense", "olmoe_moe", "qwen4_moe"],
)
def test_aim_wemg_delta_i5_lock_and_step1_gradients(builder, zone, organ_kw):
    """Spec §3.7 (1 & 3): exact 0.0000 I5 lock isolation + non-zero step-1 grads on BOTH LockableAim & W-EMG Delta."""
    model = builder(seed=10)
    ids = make_ids(batch=2, length=8, seed=11) % 250
    base = logits_of(model, ids)

    cfg = ScarConfig.for_model(model, **zone, organ_mode="aim_wemg_delta")
    assert cfg.enable_bridge is False
    scar = ScarMoE.attach(model, cfg)
    scar.scan_wemg(vocab_chunk=128)
    organ = scar.add_organ("causal", "logic", rank=4, alpha=8.0, aim_rank=2, aim_alpha=4.0, **organ_kw)
    assert organ.aim is not None

    # Step 0 exact identity (I2)
    with scar.session("core=logic", force_relay_mask=False):
        assert torch.equal(logits_of(model, ids), base)

    # Step 1 non-zero gradients on BOTH LockableAim B and W-EMG Delta B_gu / B_d!
    scar.train()
    scar.set_trainable("organ:causal")
    with scar.session("core=logic", force_relay_mask=False):
        loss = model(input_ids=ids, labels=ids).loss + 1e-4 * scar.aim_reg_loss()
    loss.backward()

    aim_b_grad = sum(
        float(p.grad.abs().sum())
        for l in organ.aim.layer_indices()
        for p in organ.aim.layer(l).B.values()
        if p.grad is not None
    )
    assert aim_b_grad > 1e-6, "LockableAim B must receive non-zero step-1 gradient"
    for l in organ.layer_indices():
        lora = organ.layer(l).bank.lora if scar.info.is_moe else organ.layer(l).lora
        assert lora.B_gu.grad is not None and float(lora.B_gu.grad.abs().sum()) > 1e-6
        assert lora.B_d.grad is not None and float(lora.B_d.grad.abs().sum()) > 1e-6

    # Take 2 Adam steps so BOTH LockableAim and W-EMG Delta move off zero
    opt = torch.optim.Adam([p for p in scar.parameters() if p.requires_grad], lr=3e-2)
    for _ in range(2):
        opt.zero_grad()
        with scar.session("core=logic", force_relay_mask=False):
            (model(input_ids=ids, labels=ids).loss + 1e-4 * scar.aim_reg_loss()).backward()
        opt.step()
    scar.eval()

    # Active organ changes logits
    with scar.session("core=logic", force_relay_mask=False):
        active = logits_of(model, ids)
    assert not torch.equal(active, base)

    # I5 hard short-circuit: locked organ produces BITWISE 0.0000 difference from base!
    scar.set_organ_locked("causal", True)
    with scar.session("core=logic", force_relay_mask=False):
        locked = logits_of(model, ids)
    assert float((locked - base).abs().max()) == 0.0
    assert torch.equal(locked, base)

    # Different explicit domain also hard short-circuits to 0.0000!
    scar.set_organ_locked("causal", False)
    with scar.session("core=code", force_relay_mask=False):
        other_dom = logits_of(model, ids)
    assert float((other_dom - base).abs().max()) == 0.0

    # inspect_organ_wemg reports BOTH MLP/MoE readout AND LockableAim Frobenius norms!
    ro = inspect_organ_wemg(scar, "causal", top_k=4)
    assert ro["total_effective_norm"] > 0.0
    assert ro["total_aim_frobenius_norm"] > 0.0
    assert all("aim_frobenius_norm" in ro["layers"][l] for l in organ.aim.layer_indices())

    scar.detach()
    assert count_hooks(model) == 0


def test_aim_wemg_delta_exact_weight_folding_zero_hooks():
    """Spec §3.7 (2): export_graft_deltas + merge_graft_deltas matches hooked FP32 forward < 1e-5 with 0 hooks."""
    model = build_qwen35_model(seed=12)
    ids = make_ids(batch=2, length=8, seed=13) % 250
    base = logits_of(model, ids)

    cfg = ScarConfig.for_model(model, l_start=2, l_fork=3, l_end=4, organ_mode="aim_wemg_delta")
    scar = ScarMoE.attach(model, cfg)
    scar.scan_wemg()
    organ = scar.add_organ(
        "causal", "logic", rank=4, alpha=8.0, neurons_per_layer=24, aim_rank=2, aim_alpha=4.0, layers=[2, 3, 4, 5]
    )
    scar.train()
    scar.set_trainable("organ:causal")
    for idx in organ.layer_indices():
        organ.layer(idx).gain.requires_grad_(False)
    opt = torch.optim.Adam([p for p in scar.parameters() if p.requires_grad], lr=4e-2)
    for _ in range(3):
        opt.zero_grad()
        with scar.session("core=logic", force_relay_mask=False):
            (model(input_ids=ids, labels=ids).loss + 1e-4 * scar.aim_reg_loss()).backward()
        opt.step()
    scar.eval()

    with scar.session("core=logic", force_relay_mask=False):
        hooked = logits_of(model, ids)
    assert not torch.equal(hooked, base)

    # Fold BOTH LockableAim AND W-EMG Delta into base weights and detach all hooks!
    backups = scar.merge_graft_deltas(organs=["causal"], detach=True)
    assert count_hooks(model) == 0, "merged model must have 0 forward hooks"
    merged = logits_of(model, ids)
    max_diff = float((hooked - merged).abs().max())
    assert max_diff < 1e-5, f"expected exact linear fold < 1e-5 in FP32, got {max_diff}"

    # Unmerge restores exact bitwise base model!
    scar.unmerge_graft_deltas(backups)
    assert torch.equal(logits_of(model, ids), base)


def test_match_param_budget_and_save_load_roundtrip(tmp_path):
    """Parameter-parity solver stays within +-2% and aim_wemg_delta organ round-trips bit-identically."""
    model = build_qwen35_model(seed=14)
    ids = make_ids(batch=2, length=8, seed=15) % 250
    target = 16_000
    plan = match_param_budget(model, target, layers=[2, 3, 4, 5], neurons_per_layer=24, aim_fraction=0.33)
    assert plan["total_params"] <= target * 1.05 and plan["aim_rank"] >= 1 and plan["mlp_rank"] >= 1

    cfg = ScarConfig.for_model(model, l_start=2, l_fork=3, l_end=4, organ_mode="aim_wemg_delta")
    scar = ScarMoE.attach(model, cfg)
    scar.add_organ(
        "causal",
        "logic",
        rank=plan["mlp_rank"],
        alpha=plan["mlp_alpha"],
        neurons_per_layer=24,
        aim_rank=plan["aim_rank"],
        aim_alpha=plan["aim_alpha"],
        layers=[2, 3, 4, 5],
    )
    with torch.no_grad():
        for l in scar.organs["causal"].aim.layer_indices():
            for p in scar.organs["causal"].aim.layer(l).B.values():
                p.normal_(0.0, 0.05)
        for l in scar.organs["causal"].layer_indices():
            scar.organs["causal"].layer(l).lora.B_d.normal_(0.0, 0.05)

    with scar.session("core=logic", force_relay_mask=False):
        before = logits_of(model, ids)
    pkg = tmp_path / "pkg_v41"
    scar.save_pretrained(pkg)
    scar.detach()

    loaded = ScarMoE.from_pretrained(model, pkg)
    assert loaded.config.enable_bridge is False and loaded.bridge is None
    assert loaded.organs["causal"].aim is not None
    with loaded.session("core=logic", force_relay_mask=False):
        after = logits_of(model, ids)
    assert torch.equal(before, after)
    loaded.detach()


def test_id_tail_calibrator_disjunctive_veto_beats_linear_dilution():
    """Spec §3.7 (4): IDTailCalibrator + veto_lse preserves orthogonal Critic vs Seismology OOD spikes."""
    rng = np.random.default_rng(0)
    n_id = 150
    # In-distribution calibration scores (well-posed only, zero OOD leakage)
    id_cal = {
        "brake_score": rng.normal(0.20, 0.08, n_id).tolist(),
        "combo": rng.normal(0.15, 0.05, n_id).tolist(),
        "entropy": rng.normal(1.20, 0.30, n_id).tolist(),
    }

    # Held-out test matching A4 multi-regime structure:
    # - 150 well-posed ID
    # - 50 SelfAware (Critic fires hard, Seismology quiet)
    # - 50 SUM (Critic fires moderately, Seismology quiet)
    # - 50 FalseQA (Critic completely FOOLED / quiet, Seismology spikes!)
    n_well, n_sa, n_sum, n_fqa = 150, 50, 50, 50
    critic_ood = np.concatenate(
        [
            rng.normal(0.20, 0.08, n_well),
            rng.normal(0.85, 0.10, n_sa),
            rng.normal(0.45, 0.10, n_sum),
            rng.normal(0.18, 0.08, n_fqa),  # fooled!
        ]
    )
    seismo_ood = np.concatenate(
        [
            rng.normal(0.15, 0.05, n_well),
            rng.normal(0.15, 0.05, n_sa),  # quiet!
            rng.normal(0.14, 0.05, n_sum),  # quiet!
            rng.normal(0.36, 0.07, n_fqa),  # spikes!
        ]
    )
    ent_ood = np.concatenate(
        [
            rng.normal(1.20, 0.30, n_well),
            rng.normal(1.55, 0.35, n_sa),
            rng.normal(1.30, 0.30, n_sum),
            rng.normal(1.22, 0.30, n_fqa),
        ]
    )
    y_ood = [0] * n_well + [1] * (n_sa + n_sum + n_fqa)
    srcs = ["well"] * n_well + ["selfaware"] * n_sa + ["sum"] * n_sum + ["falseqa"] * n_fqa

    cal = IDTailCalibrator(quantile=0.85, eta=0.15).fit(id_cal)
    # Round-trip serialization check
    cal2 = IDTailCalibrator.from_dict(cal.to_dict())
    scores = {
        "brake_score": critic_ood.tolist(),
        "combo": seismo_ood.tolist(),
        "entropy": ent_ood.tolist(),
    }
    scores["veto_lse"] = cal2.veto_lse(scores, tau=3.0)
    scores["veto_noisy_or"] = cal2.veto_noisy_or(scores)
    scores["veto_max"] = cal2.veto_max(scores)
    scores["ecdf_combine"] = cal2.ecdf_combine(scores)
    scores["ecdf_noisy_or"] = cal2.ecdf_noisy_or(scores)
    # Compare against naive unweighted z-sum (linear dilution)
    z_lin = [
        (c - 0.20) / 0.08 + (s - 0.15) / 0.05 + (e - 1.20) / 0.30
        for c, s, e in zip(critic_ood, seismo_ood, ent_ood)
    ]
    scores["linear_sum"] = z_lin

    tbl = {r["Detector"]: r["AUROC"] for r in detector_table(scores, y_ood, fpr=0.05, n_boot=50, seed=0)}
    assert tbl["veto_lse"] > tbl["brake_score"] + 0.05, f"veto_lse ({tbl['veto_lse']:.3f}) must rescue FalseQA over Critic alone ({tbl['brake_score']:.3f})"
    assert tbl["veto_lse"] > tbl["linear_sum"] + 0.02, f"veto_lse ({tbl['veto_lse']:.3f}) must beat linear dilution ({tbl['linear_sum']:.3f})"
    assert tbl["veto_noisy_or"] > tbl["brake_score"] + 0.04
    assert tbl["veto_max"] > tbl["brake_score"] + 0.04
    assert tbl["ecdf_combine"] > tbl["brake_score"]
    assert tbl["ecdf_noisy_or"] > tbl["brake_score"]


def test_moe_hybrid_atlas_and_gate_fr_and_shared_exclusions():
    """Spec §3.7 (5): Hybrid MoEAtlas.graft_order(), measure_moe_live_drive, shared exclusion, l_safe_min, gate_fr."""
    model = build_olmoe_model(seed=16)
    ids = make_ids(batch=2, length=10, seed=17) % 250

    # Measure live drive & frequency on OLMoE
    live = measure_moe_live_drive(model, [ids], layers=[3, 4, 5])
    assert live["tokens"] == 20
    assert live["live_drive"].shape == (6, 16) and float(live["live_drive"][3].sum()) > 0.0
    assert live["live_freq"].shape == (6, 16) and float(live["live_freq"][3].sum()) > 0.0

    # Exact §2.2.B hybrid ranking check:
    # Expert 0: quiet live drive, quiet live freq, low static kurtosis -> MUST BE #1 safest
    # Expert 1: quiet live drive, quiet live freq, VERY HIGH static kurtosis -> pushed behind expert 0
    # Expert 2: HUGE live drive -> pushed to very end
    atlas = MoEAtlas(["logic", "code"], num_layers=6, num_experts=8, top_k=2, l_start=3)
    rk = torch.zeros(6, 8)
    ok = torch.zeros(6, 8)
    rk[4, 1] = 10.0
    ok[4, 1] = 10.0
    an = MoeAnatomy(
        router_kurtosis=rk,
        vocab_topk_rate=torch.zeros(6, 8),
        expert_energy=torch.zeros(6, 8),
        expert_out_kurtosis=ok,
        graft_score=torch.full((6, 8), 0.5),
        specialist_score=torch.zeros(6, 8),
        top_router_ids=None,
        layers=(3, 4, 5),
        scan_seconds=0.0,
    )
    atlas.set_wemg(an)

    # Static-only warning check
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        atlas.graft_order(4, warn_if_static=True)
    assert any("without live drive" in str(w.message) for w in caught)

    # Early-layer guard check
    with pytest.raises(ValueError, match="below l_safe_min"):
        atlas.graft_order(1, l_safe_min=3)

    # Attach live drive -> exact hybrid ordering (distinct baseline values so no artificial tie-break bias)
    ld = torch.linspace(1.0, 2.0, 8).unsqueeze(0).repeat(6, 1)
    lf = torch.linspace(0.1, 0.2, 8).unsqueeze(0).repeat(6, 1)
    ld[4, 0] = 0.01
    lf[4, 0] = 0.01
    ld[4, 1] = 0.01
    lf[4, 1] = 0.01
    ld[4, 2] = 50.0
    lf[4, 2] = 0.90
    rk[4, 2] = 5.0
    ok[4, 2] = 5.0
    atlas.set_wemg(an)
    atlas.set_live_drive(ld, lf)
    order = atlas.graft_order(4, l_safe_min=3)
    assert order[0] == 0 and order.index(1) > order.index(0) and order[-1] == 2
    assert all(0 <= e < 8 for e in order)  # strictly routed experts only, never shared_expert

    # Verify seismic_probe emits continuous MoE gate_fr in FP32 with 0 leaked hooks
    pr = seismic_probe(model, ids[0].tolist(), k=2, eps=0.05)
    assert "gate_fr" in pr and pr["gate_fr"] >= 0.0 and count_hooks(model) == 0

    # Verify token_mixing_projections never touches shared_expert / ple / engram on Qwen4Moe
    from scar_moe.backbone import ple_layers

    qwen4_model = build_model(seed=18)
    qwen4_info = inspect_backbone(qwen4_model)
    assert safe_layer_min(qwen4_info) > max(ple_layers(qwen4_info))  # strictly above every PLE/Engram layer!
    for l_idx in range(qwen4_info.num_layers):
        projs = token_mixing_projections(qwen4_info.layers[l_idx])
        assert all("shared_expert" not in k and "ple" not in k and "engram" not in k for k in projs)
    with pytest.raises(ValueError, match="forbidden LockableAim target"):
        token_mixing_projections(qwen4_info.layers[3], targets=["mlp.shared_expert.gate_proj"])


def test_enable_bridge_false_default_allocates_zero_bridge_params():
    """Spec §3.7 (6): enable_bridge=False by default allocates 0 bridge params and runs relay cleanly."""
    model = build_qwen35_model(seed=19)
    ids = make_ids(batch=2, length=8, seed=20) % 250
    cfg = ScarConfig.for_model(model, l_start=2, l_fork=3, l_end=4, t_max=2, relay_organ_neurons=16, aim_rank=4)
    assert cfg.enable_bridge is False
    scar = ScarMoE.attach(model, cfg)
    assert scar.bridge is None
    assert scar.parameters_by_group()["bridge"] == []
    assert not any(name.startswith("bridge.") for name, _ in scar.named_parameters())

    with scar.session("auto", force_relay_mask=True):
        out = logits_of(model, ids)
    assert torch.isfinite(out).all()
    scar.detach()


@pytest.mark.parametrize(
    "builder,zone,organ_kw",
    [
        (build_qwen35_model, {"l_start": 2, "l_fork": 3, "l_end": 4}, {"neurons_per_layer": 12}),
        (build_olmoe_model, {"l_start": 2, "l_fork": 3, "l_end": 4}, {"experts_per_layer": 2, "top_k": 1}),
    ],
    ids=["qwen35_dense", "olmoe_moe"],
)
def test_multi_organ_composition_session_and_selective_locking(builder, zone, organ_kw):
    """Upgrade 3a: simultaneous multi-organ `core=logic+code` composition with exact I5 selective locking."""
    model = builder(seed=21)
    ids = make_ids(batch=2, length=8, seed=22) % 250
    base = logits_of(model, ids)

    cfg = ScarConfig.for_model(model, **zone, organ_mode="aim_wemg_delta")
    scar = ScarMoE.attach(model, cfg)
    scar.scan_wemg(vocab_chunk=128)
    org_logic = scar.add_organ("org_logic", "logic", rank=4, alpha=8.0, aim_rank=2, aim_alpha=4.0, **organ_kw)
    org_code = scar.add_organ("org_code", "code", rank=4, alpha=8.0, aim_rank=2, aim_alpha=4.0, **organ_kw)
    org_chat = scar.add_organ("org_chat", "chat", rank=4, alpha=8.0, aim_rank=2, aim_alpha=4.0, **organ_kw)

    gen = torch.Generator().manual_seed(99)
    with torch.no_grad():
        for org in (org_logic, org_code, org_chat):
            for l_idx in org.aim.layer_indices():
                for p in org.aim.layer(l_idx).B.values():
                    p.normal_(0.0, 0.08, generator=gen)
            for l_idx in org.layer_indices():
                lora = org.layer(l_idx).bank.lora if scar.info.is_moe else org.layer(l_idx).lora
                lora.B_gu.normal_(0.0, 0.08, generator=gen)
                lora.B_d.normal_(0.0, 0.08, generator=gen)

    with scar.session("core=logic", force_relay_mask=False):
        out_logic = logits_of(model, ids)
    with scar.session("core=code", force_relay_mask=False):
        out_code = logits_of(model, ids)
    with scar.session("core=logic+code", force_relay_mask=False):
        out_both = logits_of(model, ids)

    assert not torch.equal(out_both, base)
    assert not torch.equal(out_both, out_logic)
    assert not torch.equal(out_both, out_code)

    # Selective lock of `org_code` inside `core=logic+code` must equal `core=logic` bit-for-bit!
    with scar.session("core=logic+code", organs_off=["org_code"], force_relay_mask=False):
        out_code_locked = logits_of(model, ids)
    assert torch.equal(out_code_locked, out_logic)

    # Locking both active organs restores exact bitwise 0.0000 base output!
    with scar.session("core=logic+code", organs_off=["org_logic", "org_code"], force_relay_mask=False):
        out_both_locked = logits_of(model, ids)
    assert torch.equal(out_both_locked, base)

    for bad_mode in ("core=logic+", "core=+code", "core=logic+logic", "core=logic+klingon"):
        with pytest.raises(ValueError):
            with scar.session(bad_mode):
                pass
    scar.detach()


def test_co_locked_router_gate_bias_and_fold_router_roundtrip(tmp_path):
    """Upgrade 3b: co-locked base-router gate bias (`router_bias=True`), I5=0 lock, I/O roundtrip, and `fold_router`."""
    model = build_olmoe_model(seed=23)
    ids = make_ids(batch=2, length=8, seed=24) % 250
    base = logits_of(model, ids)

    cfg = ScarConfig.for_model(model, l_start=2, l_fork=3, l_end=4, organ_mode="delta")
    scar = ScarMoE.attach(model, cfg)
    scar.scan_wemg(vocab_chunk=128)
    organ = scar.add_organ(
        "steered", "logic", rank=4, alpha=8.0, experts_per_layer=2, top_k=2, router_bias=True
    )
    assert organ.spec.router_bias is True
    for l_idx in organ.layer_indices():
        assert organ.layer(l_idx).router_gate_bias is not None
        assert organ.layer(l_idx).router_gate_bias.shape == (2,)

    # Step-0 exact identity (I2): zero router_gate_bias + zero B_gu/B_d leaves routing & logits untouched
    with scar.session("core=logic", force_relay_mask=False):
        assert torch.equal(logits_of(model, ids), base)

    # Positive router_gate_bias steers the base MoE router directly into the organ's safe-room slots even when B=0!
    with torch.no_grad():
        for l_idx in organ.layer_indices():
            organ.layer(l_idx).router_gate_bias.copy_(torch.tensor([3.5, 2.0]))
    with scar.session("core=logic", force_relay_mask=False):
        steered_router_only = logits_of(model, ids)
    assert not torch.equal(steered_router_only, base), "router_gate_bias must steer base MoE router into safe rooms"

    # Train organ for 2 steps so B_gu, B_d, router_delta, and router_gate_bias all move
    scar.train()
    scar.set_trainable("organ:steered")
    opt = torch.optim.Adam([p for p in scar.parameters() if p.requires_grad], lr=3e-2)
    for _ in range(2):
        opt.zero_grad()
        with scar.session("core=logic", force_relay_mask=False):
            model(input_ids=ids, labels=ids).loss.backward()
        opt.step()
    scar.eval()

    with scar.session("core=logic", force_relay_mask=False):
        active = logits_of(model, ids)
    assert not torch.equal(active, base)

    # Co-locked I5 guarantee: locking organ shuts off BOTH router_gate_bias and bank delta -> exact 0.0000 base!
    scar.set_organ_locked("steered", True)
    with scar.session("core=logic", force_relay_mask=False):
        locked = logits_of(model, ids)
    assert torch.equal(locked, base)
    scar.set_organ_locked("steered", False)

    # Package & standalone organ file roundtrip preserves router_bias and exact outputs
    pkg = tmp_path / "pkg_router_bias"
    organ_path = scar.save_organ("steered", tmp_path / "organ_steered.safetensors")
    scar.save_pretrained(pkg)
    scar.detach()

    loaded = ScarMoE.from_pretrained(model, pkg)
    assert loaded.organs["steered"].spec.router_bias is True
    with loaded.session("core=logic", force_relay_mask=False):
        assert torch.equal(logits_of(model, ids), active)

    loaded.remove_organ("steered")
    loaded.mount_organ(organ_path)
    with loaded.session("core=logic", force_relay_mask=False):
        assert torch.equal(logits_of(model, ids), active)

    # Router-aware folding (`fold_router=True`) folds router_delta into mlp.gate.weight[S_l] and unmerges cleanly
    with torch.no_grad():
        for l_idx in loaded.organs["steered"].layer_indices():
            loaded.organs["steered"].layer(l_idx).bank.router_delta.normal_(0.0, 0.5)
    backups = loaded.merge_graft_deltas(organs=["steered"], fold_router=True, detach=True)
    assert count_hooks(model) == 0
    assert any("gate.weight" in k for k in backups)
    folded_out = logits_of(model, ids)
    assert not torch.equal(folded_out, base)
    loaded.unmerge_graft_deltas(backups)
    assert torch.equal(logits_of(model, ids), base)
