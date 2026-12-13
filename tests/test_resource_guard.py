"""CPU unit tests for UnifiedMemoryGuard (5%-of-available RAM & disk invariant), DiskShardNGramEmbedding,
MoE I5 bitwise lock isolation, and micro-batched FP32 seismic_probe parity."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from conftest import build_model, build_olmoe_model, logits_of, make_ids
from safetensors.torch import save_file

from scar_moe import CleanAbort, DiskShardNGramEmbedding, UnifiedMemoryGuard, ScarConfig, ScarMoE
from scar_moe.eval.detectors import seismic_probe
from scar_moe.resource_guard import GIB


def test_gb10_guard_enforces_5pct_of_available_memory_and_disk(tmp_path):
    """Spec §0.1: reserves are strictly 5% of CURRENTLY AVAILABLE (never total), and reject over-budget requests."""
    guard = UnifiedMemoryGuard(
        tmp_path,
        reserve_frac=0.05,
        apply_process_limits=False,
        apply_cuda_cap=False,
        start_thermal_thread=False,
    )
    try:
        rep = guard.preflight_report()
        assert rep["mem_avail_0_gib"] > 0 and rep["disk_avail_0_gib"] > 0
        expected_mem_res = max(0.05 * guard.mem_avail_0_bytes, 2.0 * GIB)
        assert math.isclose(guard.mem_reserve_bytes, expected_mem_res, rel_tol=1e-4)
        assert math.isclose(guard.disk_reserve_bytes, 0.05 * guard.disk_avail_0_bytes, rel_tol=1e-4)
        assert guard.mem_budget_0_bytes <= 0.95 * guard.mem_avail_0_bytes + 1
        assert guard.disk_budget_0_bytes <= 0.95 * guard.disk_avail_0_bytes + 1

        # Small allocations pass cleanly; >95% of available raises CleanAbort!
        guard.check_mem_for(1024 * 1024, tag="small_mem")
        guard.check_disk_for(1024 * 1024, tag="small_disk")
        with pytest.raises(CleanAbort):
            guard.check_mem_for(int(0.96 * guard.mem_avail_0_bytes), tag="too_big_mem")
        with pytest.raises(CleanAbort):
            guard.check_disk_for(int(0.96 * guard.disk_avail_0_bytes), tag="too_big_disk")

        # Rootless posix_fadvise page-cache eviction works cleanly without sudo (0 on platforms without posix_fadvise)
        import os

        dummy = tmp_path / "dummy.bin"
        dummy.write_bytes(b"\x00" * 4096)
        expected_evicted = 1 if hasattr(os, "posix_fadvise") else 0
        assert guard.evict_file_page_cache([dummy]) == expected_evicted

        hb = guard.step_heartbeat("unit_test")
        assert hb["mem_avail_gib"] > 0 and hb["disk_avail_gib"] > 0
        audit = guard.audit_summary()
        assert audit["g0_passed"] is True
        assert audit["min_mem_avail_gib"] >= audit["mem_reserve_5pct_gib"]
        assert audit["min_disk_avail_gib"] >= audit["disk_reserve_5pct_gib"]
    finally:
        guard.stop()


def test_disk_shard_ngram_embedding_is_bit_exact(tmp_path):
    """DiskShardNGramEmbedding reads exact BF16 rows via os.pread() matching concatenated nn.Embedding bit-for-bit."""
    torch.manual_seed(0)
    s0 = torch.randn(32, 16, dtype=torch.bfloat16)
    s1 = torch.randn(32, 16, dtype=torch.bfloat16)
    s2 = torch.randn(32, 16, dtype=torch.bfloat16)
    save_file({"prefix.shard_0.weight": s0, "prefix.shard_1.weight": s1}, str(tmp_path / "a.safetensors"))
    save_file({"prefix.shard_2.weight": s2}, str(tmp_path / "b.safetensors"))
    wm = {
        "prefix.shard_0.weight": "a.safetensors",
        "prefix.shard_1.weight": "a.safetensors",
        "prefix.shard_2.weight": "b.safetensors",
    }
    disk_emb = DiskShardNGramEmbedding(tmp_path, wm, shard_prefix="prefix.shard_")
    try:
        full = torch.cat([s0, s1, s2], dim=0)
        ids = torch.tensor([[0, 31, 32, 63, 64, 95, 32, 0]], dtype=torch.long)
        got = disk_emb(ids)
        exp = full[ids]
        assert got.dtype == torch.bfloat16 and torch.equal(got, exp)
    finally:
        disk_emb.close()


def test_moe_aim_wemg_delta_i5_lock_is_bitwise_zero_and_seismic_microbatch_matches():
    """Spec §1.1 & §3.3: locked MoE aim_wemg_delta has exact 0.0 logit diff; micro-batched seismic matches full."""
    model = build_olmoe_model(seed=31)
    ids = make_ids(batch=2, length=10, seed=32) % 250
    base = logits_of(model, ids)

    cfg = ScarConfig.for_model(model, l_start=2, l_fork=3, l_end=4, organ_mode="aim_wemg_delta")
    scar = ScarMoE.attach(model, cfg)
    organ = scar.add_organ("causal", "logic", rank=4, alpha=8.0, experts_per_layer=2, top_k=1, aim_rank=2, aim_alpha=4.0)
    with torch.no_grad():
        for l in organ.aim.layer_indices():
            for p in organ.aim.layer(l).B.values():
                p.normal_(0.0, 0.1)
        for l in organ.layer_indices():
            organ.layer(l).bank.lora.B_gu.normal_(0.0, 0.1)
            organ.layer(l).bank.lora.B_d.normal_(0.0, 0.1)

    with scar.session("core=logic", force_relay_mask=False):
        active = logits_of(model, ids)
    assert float((active - base).abs().max()) > 1e-4

    # Locked -> exact bitwise 0.0 difference on MoE!
    scar.set_organ_locked("causal", True)
    with scar.session("core=logic", force_relay_mask=False):
        locked = logits_of(model, ids)
    assert float((locked - base).abs().max()) == 0.0
    assert torch.equal(locked, base)
    scar.detach()

    # Micro-batched seismic_probe (max_batch=2) matches single-pass (Batch=1+4) to < 1e-5 in FP32!
    prompt = ids[0].tolist()
    full = seismic_probe(model, prompt, k=4, eps=0.05, seed=0)
    split = seismic_probe(model, prompt, k=4, eps=0.05, seed=0, max_batch=2)
    assert math.isclose(full["angle"], split["angle"], rel_tol=1e-5, abs_tol=1e-6)
    assert math.isclose(full["fr"], split["fr"], rel_tol=1e-5, abs_tol=1e-6)
    assert math.isclose(full["combo"], split["combo"], rel_tol=1e-5, abs_tol=1e-6)
    assert math.isclose(full["gate_fr"], split["gate_fr"], rel_tol=1e-5, abs_tol=1e-6)

    # Also test exact micro-batched parity on Qwen4Moe!
    qwen4_model = build_model(seed=33)
    p4 = make_ids(batch=1, length=10, seed=34)[0].tolist()
    f4 = seismic_probe(qwen4_model, p4, k=4, eps=0.05, seed=0)
    s4 = seismic_probe(qwen4_model, p4, k=4, eps=0.05, seed=0, max_batch=2)
    assert math.isclose(f4["combo"], s4["combo"], rel_tol=1e-5, abs_tol=1e-6)
    assert math.isclose(f4["gate_fr"], s4["gate_fr"], rel_tol=1e-5, abs_tol=1e-6)
