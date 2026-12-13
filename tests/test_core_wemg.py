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


def test_graft_order_hard_kurtosis_veto_rescues_zero_live_drive_code_specialist():
    """Dormant OOD specialist (0.0 English live drive, sharp single-axis out_kurtosis) is vetoed out of safe rooms."""
    atlas = ExpertAtlas(["logic", "code"], num_layers=6, num_experts=16, top_k=2, l_start=3)
    rk = torch.linspace(0.1, 0.8, 16).unsqueeze(0).repeat(6, 1)
    ok = torch.linspace(0.1, 0.8, 16).unsqueeze(0).repeat(6, 1)
    graft = torch.linspace(0.1, 0.7, 16).unsqueeze(0).repeat(6, 1)

    # Expert 3: completely dormant during English calibration (live_drive=0, live_freq=0),
    # low router_kurtosis, but extreme single-axis output vocabulary pole (e.g. `.toFloat` code specialist).
    rk[4, 3] = 0.05
    ok[4, 3] = 35.0
    graft[4, 3] = 0.25

    anatomy = MoeAnatomy(
        router_kurtosis=rk,
        vocab_topk_rate=torch.full((6, 16), 0.1),
        expert_energy=torch.ones(6, 16),
        expert_out_kurtosis=ok,
        graft_score=graft,
        specialist_score=graft,
        top_router_ids=None,
        layers=(3, 4, 5),
        scan_seconds=0.0,
    )
    atlas.set_wemg(anatomy)

    live_drive = torch.linspace(0.30, 1.50, 16).unsqueeze(0).repeat(6, 1)
    live_freq = torch.linspace(0.10, 0.50, 16).unsqueeze(0).repeat(6, 1)
    live_drive[4, 3] = 0.0
    live_freq[4, 3] = 0.0
    atlas.set_live_drive(live_drive, live_freq)

    # Without hard veto (`veto_quantile=None`), linear dilution mistakenly places dormant specialist 3 in top-4 wipe slots
    linear_order = atlas.graft_order(4, l_safe_min=3, veto_quantile=None)
    assert 3 in linear_order[:4], "expected linear rank dilution to expose dormant single-axis specialist"

    # Default hard specialist veto (`veto_quantile=0.75`) strictly rescues specialist 3 past all non-vetoed rooms
    vetoed_order = atlas.graft_order(4, l_safe_min=3)
    assert 3 not in vetoed_order[:10], f"hard veto failed to rescue dormant specialist 3: {vetoed_order}"

    # DenseAtlas similarly vetoes dormant high-kurtosis specialist neurons
    dense_atlas = DenseAtlas(num_layers=4, intermediate_size=16, l_start=2)
    d_ok = torch.linspace(0.1, 0.8, 16).unsqueeze(0).repeat(4, 1)
    d_ok[3, 2] = 40.0
    d_an = DenseAnatomy(
        two_gate=torch.linspace(0.1, 0.8, 16).unsqueeze(0).repeat(4, 1),
        sphere_gate=torch.linspace(0.1, 0.8, 16).unsqueeze(0).repeat(4, 1),
        out_kurtosis=d_ok,
        graft_score=torch.linspace(0.1, 0.7, 16).unsqueeze(0).repeat(4, 1),
        specialist_score=torch.zeros(4, 16),
        layers=(2, 3),
        scan_seconds=0.0,
    )
    dense_atlas.set_wemg(d_an)
    d_ld = torch.linspace(0.4, 2.0, 16).unsqueeze(0).repeat(4, 1)
    d_ld[3, 2] = 0.0
    dense_atlas.set_live_drive(d_ld)
    assert 2 in dense_atlas.graft_order(3, veto_quantile=None)[:4]
    assert 2 not in dense_atlas.graft_order(3)[:10]


def test_build_multidomain_calibration_slate_balances_token_budget():
    """Multi-domain micro-slate splits total calibration budget evenly across domains into fixed-length chunks."""
    from scar_moe.wemg import build_multidomain_calibration_slate

    corpora = {
        "english": list(range(10, 1100)),
        "arabic": list(range(2000, 3100)),
        "code": list(range(4000, 5100)),
        "math": list(range(6000, 7100)),
    }
    chunks = build_multidomain_calibration_slate(corpora, total_tokens=1024, chunk_len=128)
    assert len(chunks) == 8
    assert all(tuple(c.shape) == (1, 128) and c.dtype == torch.long for c in chunks)
    all_ids = torch.cat(chunks, dim=1).reshape(-1).tolist()
    assert sum(10 <= t < 1100 for t in all_ids) == 256
    assert sum(2000 <= t < 3100 for t in all_ids) == 256
    assert sum(4000 <= t < 5100 for t in all_ids) == 256
    assert sum(6000 <= t < 7100 for t in all_ids) == 256


def test_live_drive_attention_mask_padding_invariance():
    """Upgrade 4a: left-padded calibration batches with `attention_masks` match unpadded `batch=1` live drive/freq."""
    from scar_moe.wemg import measure_dense_live_drive, measure_moe_live_drive

    olmoe = build_olmoe_model(seed=31)
    qwen_attn = build_qwen35_model(seed=32, layer_types=["full_attention"] * 6)

    seq0 = torch.tensor([[11, 24, 37, 48, 59]], dtype=torch.long)
    seq1 = torch.tensor([[15, 28, 33, 41, 52, 63, 74, 85, 96]], dtype=torch.long)
    padded = torch.tensor(
        [
            [0, 0, 0, 0, 11, 24, 37, 48, 59],
            [15, 28, 33, 41, 52, 63, 74, 85, 96],
        ],
        dtype=torch.long,
    )
    mask = torch.tensor(
        [
            [0, 0, 0, 0, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.long,
    )

    ref_moe = measure_moe_live_drive(olmoe, [seq0, seq1], layers=[3, 4, 5])
    unmasked_moe = measure_moe_live_drive(olmoe, [padded], layers=[3, 4, 5])
    masked_moe = measure_moe_live_drive(olmoe, [padded], attention_masks=[mask], layers=[3, 4, 5])

    assert ref_moe["tokens"] == 14 and unmasked_moe["tokens"] == 18 and masked_moe["tokens"] == 14
    assert torch.allclose(masked_moe["live_freq"], ref_moe["live_freq"], atol=1e-6)
    assert torch.allclose(masked_moe["live_drive"], ref_moe["live_drive"], atol=1e-6)
    assert float((unmasked_moe["live_freq"] - ref_moe["live_freq"]).abs().max()) > 1e-2
    assert float((unmasked_moe["live_drive"] - ref_moe["live_drive"]).abs().max()) > 1e-4

    ref_dense = measure_dense_live_drive(qwen_attn, [seq0, seq1], layers=[3, 4, 5])
    unmasked_dense = measure_dense_live_drive(qwen_attn, [padded], layers=[3, 4, 5])
    masked_dense = measure_dense_live_drive(qwen_attn, [padded], attention_masks=[mask], layers=[3, 4, 5])
    assert torch.allclose(masked_dense, ref_dense, atol=1e-6)
    assert float((unmasked_dense - ref_dense).abs().max()) > 1e-4


def _pack_linear_4bit_nf4_cpu(linear: torch.nn.Linear, block_size: int = 32) -> None:
    """Pack a CPU `nn.Linear` in-place into `(numel // 2, 1)` `uint8` 4-bit NF4 format (matching `Params4bit` shape)."""
    import torch.nn.functional as F

    nf4_codebook = torch.tensor(
        [
            -1.0, -0.6961928, -0.52507305, -0.39491749,
            -0.28444138, -0.18477343, -0.09105004, 0.0,
            0.0795803, 0.1609302, 0.2461123, 0.33791524,
            0.44070983, 0.562617, 0.72295684, 1.0,
        ],
        dtype=torch.float32,
    )
    w = linear.weight.detach().float()
    orig_shape = tuple(w.shape)
    flat = w.reshape(-1)
    assert flat.numel() % (2 * block_size) == 0
    blocks = flat.view(-1, block_size)
    absmax = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    normed = blocks / absmax
    q_idx = (normed.unsqueeze(-1) - nf4_codebook).abs().argmin(dim=-1).to(torch.uint8).reshape(-1)
    packed = ((q_idx[0::2] << 4) | q_idx[1::2]).unsqueeze(-1)  # exact (numel // 2, 1) uint8 shape of Params4bit!
    param = torch.nn.Parameter(packed, requires_grad=False)
    param._packed_4bit_meta = {
        "shape": orig_shape,
        "absmax": absmax.squeeze(-1),
        "block_size": block_size,
        "codebook": nf4_codebook,
    }
    linear.weight = param

    def _fwd(x: torch.Tensor, _lin: torch.nn.Linear = linear) -> torch.Tensor:
        from scar_moe.backbone import dequantize_weight

        dq = dequantize_weight(_lin, device=x.device, dtype=x.dtype)
        bias = _lin.bias.to(device=x.device, dtype=x.dtype) if _lin.bias is not None else None
        return F.linear(x, dq, bias)

    linear.forward = _fwd


def test_quantized_dense_4bit_packed_and_moe_fp8_wemg_and_scar_organ():
    """Upgrade 5: W-EMG zero-inference tomography and SCAR surgical organs over packed 4-bit NF4 & FP8 MoE models."""
    from conftest import logits_of
    from scar_moe import ScarConfig, ScarMoE
    from scar_moe.backbone import dequantize_weight, quantize_moe_experts_fp8
    from scar_moe.wemg import measure_moe_live_drive, normalized_rank, scan_anatomy

    # --- Part A: Packed 4-bit NF4 dense SwiGLU backbone (`(numel // 2, 1)` uint8 weights) ---
    dense_ref = build_qwen35_model(seed=51)
    an_dense_ref = scan_anatomy(dense_ref, layers=[3, 4, 5])
    dense_q4 = build_qwen35_model(seed=51)
    ref_gp = dense_q4.model.layers[3].mlp.gate_proj.weight.detach().clone()
    for layer in dense_q4.model.layers:
        _pack_linear_4bit_nf4_cpu(layer.mlp.gate_proj)
        _pack_linear_4bit_nf4_cpu(layer.mlp.up_proj)
        _pack_linear_4bit_nf4_cpu(layer.mlp.down_proj)
    assert dense_q4.model.layers[3].mlp.gate_proj.weight.dtype == torch.uint8
    assert dense_q4.model.layers[3].mlp.gate_proj.weight.shape[1] == 1

    recon_gp = dequantize_weight(dense_q4.model.layers[3].mlp.gate_proj)
    assert recon_gp.shape == ref_gp.shape and recon_gp.dtype == torch.float32
    rel_err = float((recon_gp - ref_gp).norm() / ref_gp.norm())
    assert rel_err < 0.12, f"4-bit NF4 reconstruction error too large: {rel_err:.4f}"

    an_dense_q4 = scan_anatomy(dense_q4, layers=[3, 4, 5])
    # Rank correlation between FP32 and 4-bit NF4 W-EMG graft scores must stay very high (> 0.94)
    r_ref = normalized_rank(an_dense_ref.graft_score[4])
    r_q4 = normalized_rank(an_dense_q4.graft_score[4])
    corr_dense = float(torch.corrcoef(torch.stack([r_ref, r_q4]))[0, 1])
    assert corr_dense > 0.94, f"expected high W-EMG rank fidelity on 4-bit NF4, got {corr_dense:.4f}"

    ids = make_ids(batch=2, length=8, seed=53) % 250
    base_q4 = logits_of(dense_q4, ids)
    cfg_d = ScarConfig.for_model(dense_q4, l_start=2, l_fork=3, l_end=4, organ_mode="aim_wemg_delta")
    scar_d = ScarMoE.attach(dense_q4, cfg_d)
    scar_d.atlas.set_wemg(an_dense_q4)
    scar_d.add_organ("q4_logic", "logic", rank=4, alpha=8.0, neurons_per_layer=16, aim_rank=2, aim_alpha=4.0)
    assert scar_d.ortho_loss().item() < 1.0

    scar_d.train()
    scar_d.set_trainable("organ:q4_logic")
    opt_d = torch.optim.Adam([p for p in scar_d.parameters() if p.requires_grad], lr=3e-2)
    for _ in range(2):
        opt_d.zero_grad()
        with scar_d.session("core=logic", force_relay_mask=False):
            (dense_q4(input_ids=ids, labels=ids).loss + 1e-4 * scar_d.aim_reg_loss()).backward()
        opt_d.step()
    scar_d.eval()

    with scar_d.session("core=logic", force_relay_mask=False):
        active_q4 = logits_of(dense_q4, ids)
    assert not torch.equal(active_q4, base_q4)
    scar_d.set_organ_locked("q4_logic", True)
    with scar_d.session("core=logic", force_relay_mask=False):
        locked_q4 = logits_of(dense_q4, ids)
    assert torch.equal(locked_q4, base_q4)
    scar_d.detach()

    # --- Part B: FP8 (`float8_e4m3fn`) 3D Sparse-MoE backbone (`quantize_moe_experts_fp8`) ---
    moe_ref = build_olmoe_model(seed=52)
    an_moe_ref = scan_anatomy(moe_ref, layers=[3, 4, 5])
    bytes_before = sum(
        layer.mlp.experts.gate_up_proj.numel() * layer.mlp.experts.gate_up_proj.element_size()
        + layer.mlp.experts.down_proj.numel() * layer.mlp.experts.down_proj.element_size()
        for layer in moe_ref.model.layers
    )

    moe_fp8 = build_olmoe_model(seed=52)
    quantize_moe_experts_fp8(moe_fp8)
    assert moe_fp8.model.layers[0].mlp.experts.gate_up_proj.dtype == torch.float8_e4m3fn
    bytes_after = sum(
        layer.mlp.experts.gate_up_proj.numel() * layer.mlp.experts.gate_up_proj.element_size()
        + layer.mlp.experts.down_proj.numel() * layer.mlp.experts.down_proj.element_size()
        for layer in moe_fp8.model.layers
    )
    assert bytes_after <= bytes_before // 3

    an_moe_fp8 = scan_anatomy(moe_fp8, layers=[3, 4, 5])
    corr_moe = float(
        torch.corrcoef(
            torch.stack([normalized_rank(an_moe_ref.graft_score[4]), normalized_rank(an_moe_fp8.graft_score[4])])
        )[0, 1]
    )
    assert corr_moe > 0.97, f"expected >0.97 W-EMG rank correlation on FP8 MoE, got {corr_moe:.4f}"

    live_fp8 = measure_moe_live_drive(moe_fp8, [ids], layers=[3, 4, 5])
    assert live_fp8["tokens"] == 16 and float(live_fp8["live_drive"][3].sum()) > 0.0

    base_fp8 = logits_of(moe_fp8, ids)
    cfg_m = ScarConfig.for_model(moe_fp8, l_start=2, l_fork=3, l_end=4, organ_mode="aim_wemg_delta")
    scar_m = ScarMoE.attach(moe_fp8, cfg_m)
    scar_m.atlas.set_wemg(an_moe_fp8)
    scar_m.atlas.set_live_drive(live_fp8["live_drive"], live_fp8["live_freq"])
    scar_m.add_organ("fp8_logic", "logic", rank=4, alpha=8.0, experts_per_layer=2, top_k=1, router_bias=True)

    scar_m.train()
    scar_m.set_trainable("organ:fp8_logic")
    opt_m = torch.optim.Adam([p for p in scar_m.parameters() if p.requires_grad], lr=3e-2)
    for _ in range(2):
        opt_m.zero_grad()
        with scar_m.session("core=logic", force_relay_mask=False):
            moe_fp8(input_ids=ids, labels=ids).loss.backward()
        opt_m.step()
    scar_m.eval()

    with scar_m.session("core=logic", force_relay_mask=False):
        active_fp8 = logits_of(moe_fp8, ids)
    assert not torch.equal(active_fp8, base_fp8)
    scar_m.set_organ_locked("fp8_logic", True)
    with scar_m.session("core=logic", force_relay_mask=False):
        locked_fp8 = logits_of(moe_fp8, ids)
    assert torch.equal(locked_fp8, base_fp8)
    scar_m.detach()
