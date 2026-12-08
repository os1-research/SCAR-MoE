"""Focused unit tests for SCAR-MoE 1.0 EpistemicGovernor, Adaptive Relay Gating, and MoE Merge Guardrails."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch
from conftest import build_model, build_qwen35_model, logits_of, make_ids

from scar_moe import (
    EpistemicGovernor,
    GovernorDecision,
    ScarConfig,
    ScarMoE,
    match_param_budget,
    recommended_aim_fraction,
    truncate_prompt_preserving_tail,
)


def test_truncate_prompt_preserving_tail_never_chops_question_or_header():
    short = list(range(100))
    assert truncate_prompt_preserving_tail(short, max_tokens=2048) == short

    # Long 533-token prompt (e.g. Corr2Cause) keeps head AND the full tail (question + assistant header)
    long_ids = list(range(533))
    kept = truncate_prompt_preserving_tail(long_ids, max_tokens=320)
    assert len(kept) == 320
    assert kept[:80] == long_ids[:80]
    assert kept[-240:] == long_ids[-240:]  # last 75% preserved verbatim, including final assistant turn header

    with pytest.raises(ValueError):
        truncate_prompt_preserving_tail(short, max_tokens=0)


def test_epistemic_governor_auto_aggregator_routing_and_roundtrip(tmp_path):
    rng = np.random.default_rng(7)
    id_scores = {
        "brake_score": rng.uniform(0.05, 0.45, size=100).tolist(),
        "combo": rng.uniform(0.1, 0.4, size=100).tolist(),
        "gate_fr": rng.uniform(0.01, 0.08, size=100).tolist(),
        "entropy": rng.uniform(0.2, 1.2, size=100).tolist(),
    }
    gov_moe = EpistemicGovernor.from_calibration(id_scores, is_moe=True, num_experts=256, aggregator="auto")
    assert gov_moe.aggregator == "ecdf_noisy_or"
    assert gov_moe.tau_escalate <= gov_moe.tau_halt

    gov_dense = EpistemicGovernor.from_calibration(
        {k: id_scores[k] for k in ("brake_score", "combo", "entropy")},
        is_moe=False,
        num_experts=0,
        aggregator="auto",
    )
    assert gov_dense.aggregator == "ecdf_combine"

    # Three-way routing without label leakage
    probe_batch = {
        "brake_score": [0.06, 0.32, 0.99],
        "combo": [0.11, 0.30, 0.85],
        "gate_fr": [0.01, 0.05, 0.25],
        "entropy": [0.22, 0.80, 2.50],
    }
    decs = gov_moe.decide(probe_batch)
    assert [d.route for d in decs] == ["DIRECT_OFF", "ESCALATE_COT", "HALT_TOKEN_0"]
    assert decs[0].relay_cycles == 0 and not decs[0].abstain and not decs[0].force_relay_mask
    assert decs[1].relay_cycles == 2 and not decs[1].abstain and decs[1].force_relay_mask
    assert decs[2].relay_cycles == 0 and decs[2].abstain

    # Save / load JSON roundtrip preserves exact routing
    path = tmp_path / "governor.json"
    gov_moe.save(path)
    loaded = EpistemicGovernor.load(path)
    assert [d.to_dict() for d in loaded.decide(probe_batch)] == [d.to_dict() for d in decs]


def test_governed_session_prevents_depth1_relay_overshoot_and_evaluates_prompt():
    model = build_model(seed=13)
    cfg = ScarConfig.for_model(model, l_start=3, l_fork=5, l_end=6, t_max=2, enable_bridge=False)
    scar = ScarMoE.attach(model, cfg)
    scar.eval()
    ids = make_ids(batch=1, length=10, seed=14) % 250

    dec_direct = GovernorDecision("DIRECT_OFF", 0.2, False, "off", 0, False, "fast", "ecdf_noisy_or")
    dec_escalate = GovernorDecision("ESCALATE_COT", 0.7, False, "low", 2, True, "auto", "ecdf_noisy_or")
    dec_halt = GovernorDecision("HALT_TOKEN_0", 0.95, True, "off", 0, False, "off", "ecdf_noisy_or")

    # DIRECT_OFF runs 0 relay cycles (no Depth-1 Relay Overshoot), preserving base logits
    base_logits = logits_of(model, ids)
    with torch.no_grad(), scar.governed_session(dec_direct):
        out_direct = model(input_ids=ids).logits
    assert scar.last_telemetry.summary()["relay_fraction"] == 0.0
    assert int(scar.last_telemetry.cycles.max()) == 0
    assert float((out_direct - base_logits).abs().max()) == 0.0

    # ESCALATE_COT activates full Latent Relay and restores config.t_max afterward
    with torch.no_grad(), scar.governed_session(dec_escalate):
        _ = model(input_ids=ids).logits
    assert scar.last_telemetry.summary()["relay_fraction"] == 1.0
    assert int(scar.last_telemetry.cycles.max()) >= 1
    assert scar.config.t_max == 2

    # HALT_TOKEN_0 uses mode="off"
    with torch.no_grad(), scar.governed_session(dec_halt):
        out_halt = model(input_ids=ids).logits
    assert float((out_halt - base_logits).abs().max()) == 0.0

    # End-to-end evaluate_prompt on real toy Qwen4 backbone
    rng = np.random.default_rng(19)
    gov = EpistemicGovernor.from_calibration(
        {
            "brake_score": rng.uniform(0.1, 0.5, 40).tolist(),
            "combo": rng.uniform(0.05, 0.3, 40).tolist(),
            "gate_fr": rng.uniform(0.01, 0.1, 40).tolist(),
            "entropy": rng.uniform(1.0, 5.0, 40).tolist(),
        },
        is_moe=True,
        num_experts=16,
        seismic_k=2,
        max_prompt_tokens=64,
    )
    dec, sigs = gov.evaluate_prompt(model, ids[0].tolist(), adapter=scar, run_seismic=True, seismic_layer=1)
    assert dec.route in ("DIRECT_OFF", "ESCALATE_COT", "HALT_TOKEN_0")
    assert {"brake_score", "combo", "gate_fr", "entropy"}.issubset(sigs)
    scar.detach()


def test_merge_graft_deltas_moe_aim_only_and_routing_warning():
    model = build_model(seed=21)
    cfg = ScarConfig.for_model(
        model, l_start=3, l_fork=5, l_end=6, organ_mode="aim_wemg_delta", aim_rank=0, relay_organ_experts=0
    )
    scar = ScarMoE.attach(model, cfg)
    scar.add_organ("causal", "logic", rank=2, alpha=4.0, experts_per_layer=2, top_k=1, aim_rank=2, aim_alpha=4.0, layers=[3, 4])
    with torch.no_grad():
        for p in scar.organs["causal"].parameters():
            p.normal_(0, 0.02)

    orig_gu = model.model.layers[3].mlp.experts.gate_up_proj.detach().clone()

    # 1. merge_scope="aim_only" folds LockableAim cleanly with ZERO warning and leaves MoE experts untouched
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bk_aim = scar.merge_graft_deltas(organs=["causal"], detach=False, merge_scope="aim_only")
    assert not caught
    assert torch.equal(model.model.layers[3].mlp.experts.gate_up_proj, orig_gu)
    scar.unmerge_graft_deltas(bk_aim)

    # 2. merge_scope="all" on MoE emits actionable routing warning by default and restores cleanly
    with pytest.warns(UserWarning, match="Hooked Side-Bank"):
        bk_all = scar.merge_graft_deltas(organs=["causal"], detach=True, merge_scope="all")
    assert not torch.equal(model.model.layers[3].mlp.experts.gate_up_proj, orig_gu)
    scar.unmerge_graft_deltas(bk_all)
    assert torch.equal(model.model.layers[3].mlp.experts.gate_up_proj, orig_gu)


def test_recommended_aim_fraction_and_auto_budget_matching():
    dense = build_qwen35_model(seed=3)
    moe_small = build_model(seed=4)
    moe_large = build_model(seed=5, num_experts=128)
    assert recommended_aim_fraction(dense) == pytest.approx(0.35)
    assert recommended_aim_fraction(moe_small) == pytest.approx(0.35)
    assert recommended_aim_fraction(moe_large) == pytest.approx(0.60)
    plan = match_param_budget(
        dense, target_params=50_000, layers=[2, 3, 4], aim_fraction="auto", neurons_per_layer=16
    )
    assert plan["aim_rank"] >= 1 and plan["mlp_rank"] >= 1
