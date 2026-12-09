"""Deterministic unit tests for cross-domain safe-room selection and blind ProofWriter governor schema."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

BENCH_DIR = Path(__file__).resolve().parents[1] / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from evaluate_cross_domain_safe_rooms import compute_wipe_masks  # noqa: E402
from evaluate_proofwriter_blind_governor import _summarize_by_depth  # noqa: E402
from scar_moe import EpistemicGovernor, MoEAtlas  # noqa: E402


def test_cross_domain_wipe_masks_parameter_matched_and_wemg_rescues_dormant_specialists():
    """W-EMG veto must rescue high-kurtosis specialists that appear dormant under single-language live drive."""
    num_layers, num_experts, wipe_k = 6, 32, 4
    atlas = MoEAtlas(["logic", "code", "science", "chat", "general"], num_layers, num_experts, top_k=4, l_start=3)

    # Synthetic W-EMG anatomy where experts 0 and 1 are sharp OOD specialists (high router & output kurtosis)
    rk = torch.full((num_layers, num_experts), 0.1)
    ok = torch.full((num_layers, num_experts), 0.1)
    gs = torch.linspace(0.1, 0.9, num_experts).unsqueeze(0).repeat(num_layers, 1)
    rk[:, 0] = 25.0
    rk[:, 1] = 20.0
    ok[:, 0] = 30.0
    ok[:, 1] = 22.0
    gs[:, 0] = 0.99
    gs[:, 1] = 0.95
    atlas.wemg_router_kurtosis.copy_(rk)
    atlas.wemg_out_kurtosis.copy_(ok)
    atlas.wemg_graft_score.copy_(gs)
    atlas.wemg_scanned.fill_(True)

    # Synthetic English-only live drive where OOD specialists 0 and 1 have near-zero activation
    live_drive = torch.linspace(0.05, 1.0, num_experts).unsqueeze(0).repeat(num_layers, 1)
    live_freq = torch.linspace(0.05, 1.0, num_experts).unsqueeze(0).repeat(num_layers, 1)
    live_drive[:, 0] = 0.0
    live_drive[:, 1] = 0.001
    live_freq[:, 0] = 0.0
    live_freq[:, 1] = 0.001
    atlas.set_live_drive(live_drive, live_freq)

    masks = compute_wipe_masks(atlas, live_drive, live_freq, layers=range(3, 6), wipe_k=wipe_k, random_seeds=(0, 1, 2))
    assert set(masks) == {"live_only", "wemg_only", "scar_hybrid", "random_seed_0", "random_seed_1", "random_seed_2"}
    for m_name, by_layer in masks.items():
        assert sorted(by_layer) == [3, 4, 5]
        for l, idxs in by_layer.items():
            assert len(idxs) == wipe_k and len(set(idxs)) == wipe_k, f"{m_name} L{l} mismatch"

    # Live-Only misclassifies dormant OOD specialists 0 & 1 as safe to wipe; SCAR Hybrid rescues them via W-EMG veto
    for l in range(3, 6):
        assert 0 in masks["live_only"][l] and 1 in masks["live_only"][l]
        assert 0 not in masks["wemg_only"][l] and 1 not in masks["wemg_only"][l]
        assert 0 not in masks["scar_hybrid"][l] or 1 not in masks["scar_hybrid"][l]

    # Deterministic across repeated calls
    masks2 = compute_wipe_masks(atlas, live_drive, live_freq, layers=range(3, 6), wipe_k=wipe_k, random_seeds=(0, 1, 2))
    assert masks == masks2


def test_blind_proofwriter_evaluation_schema_and_depth_aggregation():
    """Verify blind governor routing uses zero depth metadata and per-depth summary computes exact rates."""
    rng = np.random.default_rng(42)
    gov = EpistemicGovernor.from_calibration(
        {
            "brake_score": rng.uniform(0.05, 0.4, 80).tolist(),
            "combo": rng.uniform(0.1, 0.4, 80).tolist(),
            "gate_fr": rng.uniform(0.01, 0.08, 80).tolist(),
            "entropy": rng.uniform(0.2, 1.0, 80).tolist(),
        },
        is_moe=True,
        num_experts=256,
    )
    # Blind decision takes only Token-Zero signals (no depth field accepted or read)
    decs = gov.decide(
        {
            "brake_score": [0.06, 0.30, 0.99],
            "combo": [0.10, 0.35, 0.95],
            "gate_fr": [0.01, 0.06, 0.30],
            "entropy": [0.22, 0.85, 2.50],
        }
    )
    assert [d.route for d in decs] == ["DIRECT_OFF", "ESCALATE_COT", "HALT_TOKEN_0"]

    sample_rows = [
        {"item_id": "pw-1", "true_depth": 1, "governor_decision": "DIRECT_OFF", "is_correct": True},
        {"item_id": "pw-2", "true_depth": 1, "governor_decision": "ESCALATE_COT", "is_correct": False},
        {"item_id": "pw-3", "true_depth": 5, "governor_decision": "ESCALATE_COT", "is_correct": True},
        {"item_id": "pw-4", "true_depth": 5, "governor_decision": "ABSTAIN", "is_correct": False},
    ]
    summary = _summarize_by_depth(sample_rows, "governor_decision", "is_correct")
    assert summary["n"] == 4
    assert summary["overall_accuracy"] == 0.5
    assert summary["by_depth"]["1"]["direct_pct"] == 50.0
    assert summary["by_depth"]["1"]["escalated_pct"] == 50.0
    assert summary["by_depth"]["5"]["escalated_pct"] == 50.0
    assert summary["by_depth"]["5"]["abstain_pct"] == 50.0
