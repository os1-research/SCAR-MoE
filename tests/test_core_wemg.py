"""Tests for W-EMG zero-inference weight-space anatomy and its SCAR  integration."""

from __future__ import annotations

import math

import pytest
import torch
from conftest import build_model, build_olmoe_model, build_qwen35_model, make_ids

from scar_moe import DenseAtlas, ExpertAtlas, ScarConfig, ScarMoE
from scar_moe.eval.detectors import prefill_signals
from scar_moe.wemg import (
    DenseAnatomy,
    MoeAnatomy,
    excess_kurtosis,
    inspect_organ_wemg,
    normalized_rank,
    scan_anatomy,
    scan_dense_anatomy,
    scan_moe_anatomy,
    swiglu_sphere_ceiling,
    verify_safe_rooms_live,
)


def test_swiglu_sphere_ceiling_matches_dense_sphere_search():
    """Exact 2D closed-form SwiGLU ceiling matches brute-force optimisation on the RMSNorm sphere."""
    gen = torch.Generator().manual_seed(42)
    d = 64
    g = torch.randn(32, d, generator=gen) * 0.2
    u = torch.randn(32, d, generator=gen) * 0.2
    gamma = torch.ones(d)
    u[0] = g[0] * 1.7
    u[1] = -g[1] * 1.3
    u[2].zero_()

    exact = swiglu_sphere_ceiling(g, u, gamma, d, n_angles=256)
    assert torch.isfinite(exact).all() and (exact >= 0).all()
    assert float(exact[2]) == 0.0

    # Verify against fine angular sweep on the radius-sqrt(d) sphere in span(g, u).
    theta = torch.linspace(0.0, 2.0 * math.pi, 4096)
    cos_t, sin_t = theta.cos(), theta.sin()
    rad = math.sqrt(d)
    for i in range(10):
        gn = g[i].norm()
        if gn < 1e-8:
            continue
        e1 = g[i] / gn
        u_par = (u[i] @ e1) * e1
        u_perp = u[i] - u_par
        upn = u_perp.norm()
        e2 = u_perp / upn if upn > 1e-5 else torch.zeros_like(e1)
        xs = rad * (cos_t[:, None] * e1[None, :] + sin_t[:, None] * e2[None, :])
        vals = (torch.nn.functional.silu(xs @ g[i]) * (xs @ u[i])).abs().max().item()
        assert math.isclose(float(exact[i]), vals, rel_tol=2e-3, abs_tol=1e-4)


def test_excess_kurtosis_and_normalized_rank_edge_cases():
    flat = torch.ones(4, 16)
    assert torch.allclose(excess_kurtosis(flat), torch.full((4,), -3.0))
    spike = torch.zeros(1, 64)
    spike[0, 0] = 10.0
    assert float(excess_kurtosis(spike)[0]) > 20.0

    r = normalized_rank(torch.tensor([3.0, 1.0, 2.0, 4.0]))
    assert torch.allclose(r, torch.tensor([2 / 3, 0.0, 1 / 3, 1.0]))
    assert torch.equal(normalized_rank(torch.tensor([5.0])), torch.tensor([0.0]))


@pytest.mark.parametrize(
    "builder,expected_cls",
    [
        (build_model, MoeAnatomy),
        (build_olmoe_model, MoeAnatomy),
        (build_qwen35_model, DenseAnatomy),
    ],
    ids=["qwen4_moe", "olmoe", "qwen35_dense"],
)
def test_zero_inference_wemg_scan_runs_zero_forward_passes(builder, expected_cls):
    model = builder(seed=0)
    calls = 0

    def bump(*_args, **_kwargs):
        nonlocal calls
        calls += 1

    handle = model.register_forward_pre_hook(bump)
    try:
        anatomy = scan_anatomy(model, vocab_chunk=128)
    finally:
        handle.remove()

    assert calls == 0, "W-EMG scan must be strictly zero-inference (0 forward passes)"
    assert isinstance(anatomy, expected_cls)
    assert torch.isfinite(anatomy.graft_score).all()
    assert float(anatomy.graft_score.min()) >= 0.0 and float(anatomy.graft_score.max()) <= 1.0
    first_layer = anatomy.layers[0]
    if isinstance(anatomy, MoeAnatomy):
        assert len(anatomy.safe_rooms(first_layer, 4)) == 4
        assert len(anatomy.protected_specialists(first_layer, 4)) == 4
    else:
        assert len(anatomy.safe_neurons(first_layer, 8)) == 8


def test_graft_order_fuses_empirical_and_wemg_to_protect_rare_specialists():
    """A rare high-kurtosis specialist missed by small-sample frequency is pushed away from Safe Rooms."""
    atlas = ExpertAtlas(["logic", "code"], num_layers=6, num_experts=8, top_k=2, l_start=3)
    freq = torch.tensor([[[0.01, 0.02, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]] * 6] * 2)
    atlas.set_statistics(freq, torch.tensor([1000, 1000]), delta=1e-3, eps_dormant=0.1)
    assert atlas.graft_order(3)[:2] == [0, 1]
    assert atlas.graft_order(3) == atlas.usage_order(3)

    scores = torch.full((6, 8), 0.5)
    scores[3, 0] = 1.0  # rare specialist -> MUST BE PROTECTED
    scores[3, 1] = 0.0  # dark room -> safest
    anatomy = MoeAnatomy(
        router_kurtosis=torch.zeros(6, 8),
        vocab_topk_rate=torch.zeros(6, 8),
        expert_energy=torch.zeros(6, 8),
        expert_out_kurtosis=torch.zeros(6, 8),
        graft_score=scores,
        specialist_score=scores,
        top_router_ids=None,
        layers=(3, 4, 5),
        scan_seconds=0.0,
    )
    atlas.set_wemg(anatomy)
    fused = atlas.graft_order(3)
    assert fused[0] == 1  # dark room wins first slot
    assert fused.index(0) > fused.index(1)  # rare specialist pushed back!


def test_wemg_routing_signals_and_prefill_integration_on_olmoe():
    """MoE adapter with W-EMG publishes zero-extra-pass specialist_mass & dark_room_share on outputs & prefill."""
    model = build_olmoe_model(seed=1)
    scar = ScarMoE.attach(model, ScarConfig.for_model(model, l_start=2, l_fork=3, l_end=4))
    anatomy = scar.scan_wemg(vocab_chunk=128)
    assert isinstance(anatomy, MoeAnatomy)
    assert scar.atlas.has_wemg

    ids = make_ids(batch=2, length=8, seed=7) % 250
    with scar.session("auto", decision_window=1):
        model(input_ids=ids)
    out = scar.last_outputs
    assert out.wemg_specialist_mass is not None and out.wemg_dark_room_share is not None
    assert out.wemg_specialist_mass.shape == (2,) and torch.isfinite(out.wemg_specialist_mass).all()
    assert out.wemg_dark_room_share.shape == (2,) and torch.isfinite(out.wemg_dark_room_share).all()
    assert (out.wemg_dark_room_share >= 0.0).all() and (out.wemg_dark_room_share <= 1.0).all()
    assert scar.last_telemetry.wemg_specialist_mass is not None

    prompts = [ids[0].tolist(), ids[1].tolist()]
    sigs = prefill_signals(
        model,
        prompts,
        adapter=scar,
        activate=lambda: scar.session("auto", decision_window=1),
        pad_token_id=0,
    )
    assert "wemg_specialist_mass" in sigs and "wemg_dark_room_share" in sigs
    assert all(math.isfinite(v) for v in sigs["wemg_specialist_mass"])
    scar.detach()


def test_wemg_save_load_roundtrip_and_inspect_organ(tmp_path):
    """W-EMG anatomy persists across save/load (both atlas file & package) and inspect_organ reads out deltas."""
    model = build_olmoe_model(seed=2)
    scar = ScarMoE.attach(model, ScarConfig.for_model(model, l_start=2, l_fork=3, l_end=4))
    scar.scan_wemg(vocab_chunk=128)
    organ = scar.add_organ("causal", "logic", experts_per_layer=2, top_k=1)
    with torch.no_grad():
        for idx in organ.layer_indices():
            organ.layer(idx).bank.lora.B_d.normal_(0.0, 0.05)

    report = scar.inspect_organ("causal", top_k=4)
    assert report["organ"] == "causal" and report["total_effective_norm"] > 0.0
    assert len(report["layers"]) == len(organ.layer_indices())
    assert all(entry["effective_norm"] > 0.0 and len(entry["promoted_ids"]) == 4 for entry in report["layers"].values())

    atlas_path = tmp_path / "atlas.safetensors"
    scar.atlas.save_file(atlas_path)
    reloaded_atlas = ExpertAtlas.from_file(atlas_path)
    assert reloaded_atlas.has_wemg
    assert torch.equal(reloaded_atlas.wemg_graft_score, scar.atlas.wemg_graft_score)

    pkg = tmp_path / "pkg"
    scar.save_pretrained(pkg)
    assert (pkg / "wemg_anatomy.safetensors").is_file()
    scar.detach()
    loaded = ScarMoE.from_pretrained(model, pkg)
    assert loaded.atlas.has_wemg
    assert torch.equal(loaded.atlas.wemg_graft_score, reloaded_atlas.wemg_graft_score)
    loaded.detach()


def test_verify_safe_rooms_live_and_dense_inspect_organ():
    model = build_qwen35_model(seed=3)
    anatomy = scan_dense_anatomy(model, layers=[3, 4, 5])
    ids = make_ids(batch=2, length=8, seed=9) % 250
    live = verify_safe_rooms_live(model, anatomy, ids, sample_count=8)
    assert live["kind"] == "dense"
    assert live["mean_safe_neuron_drive"] >= 0.0 and live["mean_specialist_neuron_drive"] >= 0.0

    scar = ScarMoE.attach(model, ScarConfig.for_model(model, l_start=2, l_fork=3, l_end=4))
    scar.scan_wemg()
    assert isinstance(scar.atlas, DenseAtlas) and scar.atlas.has_wemg
    organ = scar.add_organ("logic_organ", "logic", rank=4, neurons_per_layer=16)
    with torch.no_grad():
        for idx in organ.layer_indices():
            organ.layer(idx).lora.B_d.normal_(0.0, 0.05)
    report = inspect_organ_wemg(scar, "logic_organ", top_k=5)
    assert report["organ"] == "logic_organ" and report["total_effective_norm"] > 0.0
    assert all(entry["effective_norm"] > 0.0 and len(entry["promoted_ids"]) == 5 for entry in report["layers"].values())
    scar.detach()
