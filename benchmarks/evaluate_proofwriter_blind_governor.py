#!/usr/bin/env python3
"""Blind Text-Only EpistemicGovernor Evaluation on ProofWriter (N = 150).

Evaluates all 150 ProofWriter `test_depth` items strictly blind—passing ONLY the raw
question prompt text to the governor with ZERO access to ground-truth `depth` labels
(used strictly for post-hoc scoring).

Reports transparently side-by-side:
  1. Frozen Base Model (0 relay cycles)
  2. SCAR Forced Relay (unconditional t_max=2 relay cycles across all 150 items)
  3. Out-of-the-Box Blind EpistemicGovernor (calibrated on Solid/Causal/Unknowable)
  4. Unsupervised Epistemic Uncertainty Blind Router (0 depth labels; calibrated on
     disjoint ProofWriter validation split using Token-Zero base entropy / margin)
  5. Disjoint-Calibrated Complexity Blind Governor (L2 logistic probe over Token-Zero
     prefill + seismic signals fitted strictly on disjoint train/val ProofWriter split)
  6. Oracle Depth-Known Ceiling (explicit upper bound when depth is known a priori)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "benchmarks"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from scar_moe import EpistemicGovernor, MoEAtlas, ScarConfig, ScarMoE, truncate_prompt_preserving_tail  # noqa: E402
from scar_moe.eval.detectors import apply_fusion, fit_fusion, prefill_signals, seismic_probe  # noqa: E402
from scar_moe.resource_guard import UnifiedMemoryGuard, load_qwen4_streaming  # noqa: E402

from evaluate_qwen4_scar import (  # noqa: E402
    Layer20Cache,
    check_correct,
    extract_direct_label,
    format_qwen4_prompt,
    load_jsonl,
    train_late_half_loop,
)

DEFAULT_MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", "Qwen/Qwen4-35B-A3B"))
RESULTS_DIR = REPO / "benchmarks" / "results"
FIG_DIR = REPO / "figures"


@torch.no_grad()
def evaluate_single_item(
    model: torch.nn.Module,
    tokenizer: Any,
    rec: dict[str, Any],
    device: torch.device,
    *,
    context_fn: Any = None,
    max_new_tokens: int = 16,
) -> dict[str, Any]:
    """Generate and grade one ProofWriter item, recording exact latency and decoded tokens."""
    prompt = format_qwen4_prompt(rec, tokenizer, reasoning_effort="off")
    enc = tokenizer([prompt], return_tensors="pt", add_special_tokens=False).to(device)
    in_len = int(enc["input_ids"].shape[1])
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    if context_fn is not None:
        with context_fn():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    else:
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    torch.cuda.synchronize(device)
    latency_s = time.perf_counter() - t0
    gen_ids = out[0, in_len:]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    check_kind = str(rec.get("check", "label"))
    pred_lbl = extract_direct_label(text, check_kind, rec.get("labels"))
    return {
        "pred": pred_lbl,
        "raw_text": text[:64],
        "is_correct": bool(check_correct(pred_lbl, str(rec["gold"]), check_kind)),
        "latency_s": round(latency_s, 4),
        "generated_tokens": int(gen_ids.numel()),
    }


@torch.no_grad()
def extract_token_zero_signals(
    model: torch.nn.Module,
    tokenizer: Any,
    rec: dict[str, Any],
    scar_critic: ScarMoE,
    governor: EpistemicGovernor,
) -> tuple[dict[str, float], Any, float]:
    """Extract strictly blind Token-Zero prefill + micro-batched FP32 seismic signals from raw prompt text."""
    prompt = format_qwen4_prompt(rec, tokenizer, reasoning_effort="off")
    ids = truncate_prompt_preserving_tail(
        tokenizer.encode(prompt, add_special_tokens=False),
        max_tokens=governor.max_prompt_tokens,
    )
    device = torch.device("cuda:0")
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    pf = prefill_signals(
        model,
        [ids],
        adapter=scar_critic,
        activate=lambda: scar_critic.session("auto", decision_window=1),
        pad_token_id=tokenizer.pad_token_id,
        max_batch=1,
    )
    with scar_critic.session("off"):
        pr = seismic_probe(
            model,
            ids,
            layer=10,
            k=governor.seismic_k,
            eps=governor.seismic_eps,
            seed=0,
            max_batch=governor.seismic_max_batch,
        )
    torch.cuda.synchronize(device)
    probe_s = time.perf_counter() - t0

    signals = {
        "brake_score": float(pf["brake_score"][0]),
        "entropy": float(pf["entropy"][0]),
        "top_prob": float(pf["top_prob"][0]),
        "margin": float(pf["margin"][0]),
        "combo": float(pr["combo"]),
        "angle": float(pr["angle"]),
        "fr": float(pr["fr"]),
        "gate_fr": float(pr.get("gate_fr", 0.0)),
    }
    decision = governor.decide({k: [v] for k, v in signals.items()})[0]
    return signals, decision, probe_s


def _summarize_by_depth(rows: list[dict[str, Any]], decision_key: str, correct_key: str) -> dict[str, Any]:
    overall_acc = sum(1 for r in rows if r[correct_key]) / max(len(rows), 1)
    by_depth: dict[str, Any] = {}
    for d in sorted({int(r["true_depth"]) for r in rows}):
        sub = [r for r in rows if int(r["true_depth"]) == d]
        routes = Counter(r[decision_key] for r in sub)
        by_depth[str(d)] = {
            "n": len(sub),
            "accuracy": round(sum(1 for r in sub if r[correct_key]) / max(len(sub), 1), 4),
            "escalated_pct": round(100.0 * routes.get("ESCALATE_COT", 0) / max(len(sub), 1), 1),
            "direct_pct": round(100.0 * routes.get("DIRECT_OFF", 0) / max(len(sub), 1), 1),
            "abstain_pct": round(100.0 * routes.get("ABSTAIN", 0) / max(len(sub), 1), 1),
            "routes": dict(routes),
        }
    return {
        "n": len(rows),
        "overall_accuracy": round(overall_acc, 4),
        "routes_overall": dict(Counter(r[decision_key] for r in rows)),
        "by_depth": by_depth,
    }


def plot_proofwriter_depth_figure(
    summary: dict[str, Any],
    ref_deep_relay: dict[str, Any],
    ref_base: dict[str, Any],
    out_path: Path,
) -> None:
    """Two-panel ProofWriter figure keeping batch=8 multi-system and batch=1 blind-governor protocols strictly separate."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    depths = ["1", "2", "3", "4", "5"]
    x = np.arange(1, 6)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=160)

    # Panel A: Matched batch=8 multi-system comparison (Base, PlainLoRA, SCAR Forced Relay, Oracle Depth-Known Ceiling)
    b8_base_g = ref_base["pool_depth"]["by_group"]
    b8_lora_g = ref_deep_relay["plain_lora_matched"]["pool_depth"]["by_group"]
    b8_scar_g = ref_deep_relay["scar_deep_no_bridge"]["pool_depth"]["by_group"]
    b8_base = [b8_base_g[d]["acc"] * 100 for d in depths]
    b8_lora = [b8_lora_g[d]["acc"] * 100 for d in depths]
    b8_scar = [b8_scar_g[d]["acc"] * 100 for d in depths]
    b8_oracle = [b8_base[0], *b8_scar[1:]]
    b8_base_ov = ref_base["pool_depth"]["accuracy"] * 100
    b8_lora_ov = ref_deep_relay["plain_lora_matched"]["pool_depth"]["accuracy"] * 100
    b8_scar_ov = ref_deep_relay["scar_deep_no_bridge"]["pool_depth"]["accuracy"] * 100
    b8_oracle_ov = (
        b8_base_g["1"]["acc"] * b8_base_g["1"]["n"]
        + sum(b8_scar_g[d]["acc"] * b8_scar_g[d]["n"] for d in depths[1:])
    ) / 150.0 * 100

    ax1.plot(x, b8_base, "o--", color="#94a3b8", linewidth=2.0, markersize=6.5, label=f"Base Model — {b8_base_ov:.1f}%")
    ax1.plot(x, b8_lora, "s-", color="#f97316", linewidth=2.3, markersize=6.8, label=f"PlainLoRA r=11 — {b8_lora_ov:.1f}%")
    ax1.plot(x, b8_scar, "^-", color="#0284c7", linewidth=2.4, markersize=7.8, label=f"SCAR Forced Relay — {b8_scar_ov:.1f}%")
    ax1.plot(x, b8_oracle, "D:", color="#15803d", linewidth=2.2, markersize=6.8, label=f"Oracle Depth-Known Ceiling (Upper Bound) — {b8_oracle_ov:.1f}%")
    for xi, yl, ys in zip(x, b8_lora, b8_scar):
        ax1.annotate(f"{yl:.1f}%", (xi, yl), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.0, color="#c2410c", fontweight="bold")
        if xi == 1:
            ax1.annotate(f"{ys:.1f}%", (xi, ys), textcoords="offset points", xytext=(20, -4), ha="left", fontsize=8.0, color="#0369a1", fontweight="bold")
        else:
            ax1.annotate(f"{ys:.1f}%", (xi, ys), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.0, color="#0369a1", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Depth {d}" for d in depths])
    ax1.set_ylim(25, 114)
    ax1.set_ylabel("ProofWriter Accuracy (%)")
    ax1.set_title("A. Multi-System Scaling (Matched batch=8, N=150)", pad=10)
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True)
    ax1.grid(True, alpha=0.3)

    # Panel B: Strictly Blind Text-Only Governor Per-Item Evaluation (Matched batch=1, N=150, 0 depth leakage)
    base_d = [summary["base"]["by_depth"][d]["accuracy"] * 100 for d in depths]
    forced_d = [summary["scar_forced_relay"]["by_depth"][d]["accuracy"] * 100 for d in depths]
    ootb_d = [summary["blind_governor_out_of_box"]["by_depth"][d]["accuracy"] * 100 for d in depths]
    unsup_d = [summary["blind_router_unsupervised_entropy"]["by_depth"][d]["accuracy"] * 100 for d in depths]
    cal_d = [summary["blind_governor_depth_calibrated"]["by_depth"][d]["accuracy"] * 100 for d in depths]
    oracle_d = [summary["oracle_depth_known_ceiling"]["by_depth"][d]["accuracy"] * 100 for d in depths]

    ax2.plot(x, base_d, "o--", color="#94a3b8", linewidth=1.9, markersize=6.0, label=f"Base Model — {summary['base']['overall_accuracy']*100:.1f}%")
    ax2.plot(x, forced_d, "^-", color="#0284c7", linewidth=2.2, markersize=7.0, label=f"SCAR Forced Relay — {summary['scar_forced_relay']['overall_accuracy']*100:.1f}%")
    ax2.plot(x, ootb_d, "v-.", color="#7c3aed", linewidth=2.0, markersize=6.5, label=f"Blind Governor (Out-of-Box, Text-Only) — {summary['blind_governor_out_of_box']['overall_accuracy']*100:.1f}%")
    ax2.plot(x, unsup_d, "P-", color="#059669", linewidth=2.2, markersize=7.0, label=f"Blind Router (Unsup. Entropy, 0 labels) — {summary['blind_router_unsupervised_entropy']['overall_accuracy']*100:.1f}%")
    ax2.plot(x, cal_d, "X--", color="#d97706", linewidth=1.8, markersize=6.5, label=f"Blind Governor (Depth-Cal., Text-Only) — {summary['blind_governor_depth_calibrated']['overall_accuracy']*100:.1f}%")
    ax2.plot(x, oracle_d, "D:", color="#15803d", linewidth=2.0, markersize=6.2, label=f"Oracle Depth-Known Ceiling — {summary['oracle_depth_known_ceiling']['overall_accuracy']*100:.1f}%")

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Depth {d}" for d in depths])
    ax2.set_ylim(18, 92)
    ax2.set_ylabel("ProofWriter Accuracy (%)")
    ax2.set_title("B. Blind Text-Only Governor Routing (Matched batch=1, N=150)", pad=10)
    ax2.legend(loc="upper right", fontsize=7.3, frameon=True)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def run_proofwriter_blind_evaluation(
    model: torch.nn.Module,
    tokenizer: Any,
    guard: UnifiedMemoryGuard,
    *,
    data_dir: Path,
    atlas_path: Path,
    critic_dir: Path,
    governor_path: Path,
    deep_adapter_dir: Path,
    out_json: Path = RESULTS_DIR / "proofwriter_blind_governed_evaluation.json",
    fig_path: Path = FIG_DIR / "fig_proofwriter_depth_scaling.png",
    deep_relay_ref_json: Path = RESULTS_DIR / "qwen4_35b_deep_relay.json",
) -> dict[str, Any]:
    device = torch.device("cuda:0")
    print("\n================ BLIND TEXT-ONLY EPISTEMIC GOVERNOR ON PROOFWRITER (N=150) ================", flush=True)

    pool_all = load_jsonl(data_dir / "pool.jsonl")
    pool_train = [r for r in pool_all if r["split"] == "train"]
    pool_val = [r for r in pool_all if r["split"] == "val"][:100]
    pw_test = [r for r in pool_all if r["split"] == "test_depth"][:150]

    # Disjoint ProofWriter calibration split (0 overlap with test_depth!)
    pw_cal = [r for r in pool_all if r["split"] == "val" and r.get("depth") is not None]
    pw_tr_extra = [r for r in pool_all if r["split"] == "train" and r.get("depth") is not None]
    # Take balanced 100 disjoint train rows (20 per depth 1..5) + all 49 val rows = 149 strictly disjoint calibration items
    by_d_tr: dict[int, list[dict[str, Any]]] = {d: [] for d in range(1, 6)}
    for r in pw_tr_extra:
        d = int(r["depth"])
        if d in by_d_tr and len(by_d_tr[d]) < 20:
            by_d_tr[d].append(r)
    pw_cal_all = pw_cal + [r for d in range(1, 6) for r in by_d_tr[d]]
    assert set(r["id"] for r in pw_cal_all).isdisjoint(set(r["id"] for r in pw_test)), "Calibration/test leakage detected!"
    print(f"[proofwriter] Test items={len(pw_test)}, Disjoint calibration items={len(pw_cal_all)} (0 overlap)", flush=True)

    # --- Phase A: Extract strictly blind Token-Zero signals & Out-of-the-Box Governor decisions ---
    scar_critic = ScarMoE.from_pretrained(model, critic_dir, attach=True)
    scar_critic.eval()
    governor = EpistemicGovernor.load(governor_path)
    print(
        f"[proofwriter] Loaded EpistemicGovernor ({governor.aggregator}, "
        f"tau_escalate={governor.tau_escalate:.4f}, tau_halt={governor.tau_halt:.4f})",
        flush=True,
    )

    test_signals: list[dict[str, float]] = []
    test_ootb_decs: list[Any] = []
    test_probe_s: list[float] = []
    base_results: list[dict[str, Any]] = []

    try:
        # 1. Measure Base Model live per-item on all 150 ProofWriter test items (0 relay cycles)
        with scar_critic.session("off"):
            for i, rec in enumerate(pw_test):
                res_b = evaluate_single_item(model, tokenizer, rec, device, max_new_tokens=16)
                base_results.append(res_b)
                if (i + 1) % 30 == 0:
                    acc_so_far = sum(1 for r in base_results if r["is_correct"]) / len(base_results)
                    print(f"  [base] {i+1}/150 acc={acc_so_far:.3f}", flush=True)
                    guard.step_heartbeat(f"pw_base_{i+1}")

        # 2. Extract Token-Zero blind signals on all 150 test items
        for i, rec in enumerate(pw_test):
            sigs, dec, ps = extract_token_zero_signals(model, tokenizer, rec, scar_critic, governor)
            test_signals.append(sigs)
            test_ootb_decs.append(dec)
            test_probe_s.append(ps)
            if (i + 1) % 30 == 0:
                print(f"  [blind-probe-test] {i+1}/150 last_route={dec.route} score={dec.score:.4f} ({ps:.2f}s)", flush=True)
                guard.step_heartbeat(f"pw_probe_test_{i+1}")

        # 3. Extract Token-Zero signals on disjoint calibration split (strictly 0 test leakage)
        cal_signals: list[dict[str, float]] = []
        cal_depths: list[int] = []
        for i, rec in enumerate(pw_cal_all):
            sigs, _, _ = extract_token_zero_signals(model, tokenizer, rec, scar_critic, governor)
            cal_signals.append(sigs)
            cal_depths.append(int(rec["depth"]))
            if (i + 1) % 50 == 0:
                print(f"  [blind-probe-cal] {i+1}/{len(pw_cal_all)}", flush=True)
                guard.step_heartbeat(f"pw_probe_cal_{i+1}")
    finally:
        scar_critic.detach()
        del scar_critic
        gc.collect()
        torch.cuda.empty_cache()

    # --- Phase B: Load or train SCAR Deep (enable_bridge=False) & evaluate live per-item ---
    if (deep_adapter_dir / "adapter_config.json").is_file():
        print(f"[proofwriter] Reusing trained SCAR Deep adapter from {deep_adapter_dir}", flush=True)
        scar_deep = ScarMoE.from_pretrained(model, deep_adapter_dir, attach=True)
    else:
        print("[proofwriter] Training SCAR Deep (enable_bridge=False, 160 steps, exact Layer-20 cache)...", flush=True)
        atlas = MoEAtlas.from_file(atlas_path)
        cache_dir = RESULTS_DIR / "_cache_pw_relay"
        tr_cache = Layer20Cache(cache_dir, guard)
        va_cache = Layer20Cache(cache_dir, guard)
        try:
            tr_cache.build(model, tokenizer, pool_train[:480], device, max_len=448, tag="p_tr")
            va_cache.build(model, tokenizer, pool_val[:80], device, max_len=448, tag="p_va")
            cfg = ScarConfig.for_model(
                model,
                l_start=20,
                l_fork=28,
                l_end=35,
                t_max=2,
                aim_rank=8,
                aim_alpha=16.0,
                aim_scope="all",
                organ_mode="delta",
                relay_organ_experts=8,
                relay_organ_rank=8,
                relay_organ_alpha=16.0,
                relay_organ_top_k=2,
                enable_bridge=False,
                bridge_init="zero",
            )
            scar_deep = ScarMoE.attach(model, cfg, atlas=atlas)
            with torch.no_grad():
                scar_deep.rho.fill_(1.0)
            model.set_experts_implementation("grouped_mm")
            scar_deep.train()
            scar_deep.set_trainable(["aim", "relay_organ", "commit"])
            named_p = [(n, p) for n, p in scar_deep.named_parameters() if p.requires_grad]
            train_late_half_loop(
                model,
                named_p,
                tr_cache,
                va_cache,
                device=device,
                guard=guard,
                steps=160,
                grad_accum=8,
                lr=3e-4,
                scar=scar_deep,
                context_fn=lambda: scar_deep.session("auto", force_relay_mask=True),
                seed=42,
                tag="scar_deep_no_bridge",
            )
            scar_deep.save_pretrained(deep_adapter_dir)
        finally:
            tr_cache.cleanup()

    relay_results: list[dict[str, Any]] = []
    try:
        scar_deep.eval()
        model.set_experts_implementation("padded_bmm")
        relay_ctx = lambda: scar_deep.session("auto", force_relay_mask=True)
        for i, rec in enumerate(pw_test):
            res_r = evaluate_single_item(model, tokenizer, rec, device, context_fn=relay_ctx, max_new_tokens=16)
            relay_results.append(res_r)
            if (i + 1) % 30 == 0:
                acc_so_far = sum(1 for r in relay_results if r["is_correct"]) / len(relay_results)
                print(f"  [scar-forced-relay] {i+1}/150 acc={acc_so_far:.3f}", flush=True)
                guard.step_heartbeat(f"pw_relay_{i+1}")
    finally:
        scar_deep.detach()
        del scar_deep
        gc.collect()
        torch.cuda.empty_cache()

    # --- Phase C: Fit strictly zero-leakage complexity routers on disjoint calibration split ---
    # 1. Unsupervised Epistemic Uncertainty Router (0 depth labels: escalate if prefill entropy >= median on cal)
    cal_ent = np.asarray([s["entropy"] for s in cal_signals], dtype=np.float64)
    unsup_ent_tau = float(np.quantile(cal_ent, 0.35))  # ~35% lowest-entropy prompts routed DIRECT_OFF (matching ~37% shallow share)

    # 2. Disjoint-Calibrated Complexity Probe (Token-Zero prefill + seismic features, fitted strictly on disjoint cal split)
    feat_names = ["entropy", "top_prob", "margin", "brake_score", "combo", "angle", "fr", "gate_fr"]
    cal_feat_dict = {k: [s[k] for s in cal_signals] for k in feat_names}
    test_feat_dict = {k: [s[k] for s in test_signals] for k in feat_names}
    cal_is_deep = [d >= 2 for d in cal_depths]
    depth_probe = fit_fusion(cal_feat_dict, cal_is_deep, names=feat_names, l2=2.0)
    cal_probe_logits = np.asarray(apply_fusion(depth_probe, cal_feat_dict), dtype=np.float64)
    # Pick balanced threshold on disjoint cal split maximizing accuracy of (depth>=2) routing
    best_tau = 0.0
    best_bal = -1.0
    for q in np.linspace(0.15, 0.65, 51):
        cand_t = float(np.quantile(cal_probe_logits, q))
        y_arr = np.asarray(cal_is_deep, dtype=bool)
        pred_deep = cal_probe_logits >= cand_t
        tpr = float((pred_deep & y_arr).sum() / max(y_arr.sum(), 1))
        tnr = float((~pred_deep & ~y_arr).sum() / max((~y_arr).sum(), 1))
        bal = 0.5 * (tpr + tnr)
        if bal > best_bal:
            best_bal = bal
            best_tau = cand_t
    test_probe_logits = apply_fusion(depth_probe, test_feat_dict)

    # --- Phase D: Assemble exact per-item JSON telemetry ---
    items_out: list[dict[str, Any]] = []
    for i, rec in enumerate(pw_test):
        true_depth = int(rec["depth"])
        b_res = base_results[i]
        r_res = relay_results[i]
        sigs = test_signals[i]
        dec_ootb = test_ootb_decs[i]
        ps = test_probe_s[i]

        def _normalize_route(rt: str) -> str:
            return "ABSTAIN" if rt == "HALT_TOKEN_0" else rt

        # Out-of-the-Box Blind EpistemicGovernor
        rt_ootb = _normalize_route(dec_ootb.route)
        if rt_ootb == "ABSTAIN":
            ootb_correct, ootb_steps, ootb_toks, ootb_lat = False, 0, 0, ps
        elif rt_ootb == "DIRECT_OFF":
            ootb_correct, ootb_steps, ootb_toks, ootb_lat = b_res["is_correct"], 0, b_res["generated_tokens"], ps + b_res["latency_s"]
        else:
            ootb_correct, ootb_steps, ootb_toks, ootb_lat = r_res["is_correct"], 2, r_res["generated_tokens"], ps + r_res["latency_s"]

        # Unsupervised Epistemic Uncertainty Blind Router (0 depth labels)
        rt_unsup = "DIRECT_OFF" if sigs["entropy"] < unsup_ent_tau else "ESCALATE_COT"
        unsup_correct = b_res["is_correct"] if rt_unsup == "DIRECT_OFF" else r_res["is_correct"]

        # Disjoint-Calibrated Complexity Blind Governor (strictly 0 test leakage, honoring Token-0 abstain if triggered)
        if rt_ootb == "ABSTAIN":
            rt_cal = "ABSTAIN"
            cal_correct, cal_steps, cal_toks, cal_lat = False, 0, 0, ps
        elif test_probe_logits[i] < best_tau:
            rt_cal = "DIRECT_OFF"
            cal_correct, cal_steps, cal_toks, cal_lat = b_res["is_correct"], 0, b_res["generated_tokens"], ps + b_res["latency_s"]
        else:
            rt_cal = "ESCALATE_COT"
            cal_correct, cal_steps, cal_toks, cal_lat = r_res["is_correct"], 2, r_res["generated_tokens"], ps + r_res["latency_s"]

        # Oracle Depth-Known Ceiling (explicit upper bound: Base at Depth 1, SCAR Relay at Depths 2..5)
        rt_oracle = "DIRECT_OFF" if true_depth == 1 else "ESCALATE_COT"
        oracle_correct = b_res["is_correct"] if true_depth == 1 else r_res["is_correct"]

        items_out.append(
            {
                "item_id": rec["id"],
                "true_depth": true_depth,
                "governor_decision": rt_ootb,
                "governor_score": round(float(dec_ootb.score), 4),
                "governor_signals": {k: round(float(v), 5) for k, v in sigs.items()},
                "relay_steps_executed": ootb_steps,
                "is_correct": ootb_correct,
                "latency_s": round(ootb_lat, 4),
                "generated_tokens": ootb_toks,
                "base_decision": "DIRECT_OFF",
                "base_correct": b_res["is_correct"],
                "forced_relay_decision": "ESCALATE_COT",
                "forced_relay_correct": r_res["is_correct"],
                "unsup_uncertainty_decision": rt_unsup,
                "unsup_uncertainty_correct": unsup_correct,
                "depth_calibrated_decision": rt_cal,
                "depth_calibrated_logit": round(float(test_probe_logits[i]), 4),
                "depth_calibrated_correct": cal_correct,
                "depth_calibrated_relay_steps": cal_steps,
                "depth_calibrated_latency_s": round(cal_lat, 4),
                "depth_calibrated_tokens": cal_toks,
                "oracle_decision": rt_oracle,
                "oracle_correct": oracle_correct,
            }
        )

    summary = {
        "base": _summarize_by_depth(items_out, "base_decision", "base_correct"),
        "scar_forced_relay": _summarize_by_depth(items_out, "forced_relay_decision", "forced_relay_correct"),
        "blind_governor_out_of_box": _summarize_by_depth(items_out, "governor_decision", "is_correct"),
        "blind_router_unsupervised_entropy": _summarize_by_depth(items_out, "unsup_uncertainty_decision", "unsup_uncertainty_correct"),
        "blind_governor_depth_calibrated": _summarize_by_depth(items_out, "depth_calibrated_decision", "depth_calibrated_correct"),
        "oracle_depth_known_ceiling": _summarize_by_depth(items_out, "oracle_decision", "oracle_correct"),
    }

    print("\n[proofwriter] SUMMARY (N=150):", flush=True)
    for k, v in summary.items():
        d_str = " ".join(f"D{d}={v['by_depth'][d]['accuracy']*100:.1f}%" for d in ("1", "2", "3", "4", "5"))
        print(f"  {k:34s}: overall={v['overall_accuracy']*100:5.1f}% | {d_str} | routes={v['routes_overall']}", flush=True)

    payload = {
        "model": "Qwen/Qwen4-35B-A3B",
        "benchmark": "ProofWriter (test_depth, N=150)",
        "zero_test_leakage": True,
        "disjoint_calibration_n": len(pw_cal_all),
        "unsupervised_entropy_threshold": round(unsup_ent_tau, 5),
        "depth_probe_calibration": {
            "features": feat_names,
            "threshold": round(best_tau, 5),
            "cal_balanced_acc": round(best_bal, 4),
            "cal_auroc": round(float(depth_probe["auroc"]), 4),
            "weights": {k: round(w, 4) for k, w in zip(feat_names, depth_probe["weights"])},
        },
        "summary": summary,
        "items": items_out,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[save] {out_json}", flush=True)

    base_ref_json = RESULTS_DIR / "qwen4_35b_baseline.json"
    if deep_relay_ref_json.is_file() and base_ref_json.is_file():
        ref = json.loads(deep_relay_ref_json.read_text(encoding="utf-8"))
        ref_b = json.loads(base_ref_json.read_text(encoding="utf-8"))
        plot_proofwriter_depth_figure(summary, ref, ref_b, fig_path)
        print(f"[save] {fig_path}", flush=True)

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Blind Text-Only EpistemicGovernor Evaluation on ProofWriter (N=150)")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("SCAR_DATA_DIR", str(REPO / "benchmarks" / "data"))))
    parser.add_argument("--atlas-path", type=Path, default=RESULTS_DIR / "moe_anatomy_atlas.safetensors")
    parser.add_argument("--critic-dir", type=Path, required=True)
    parser.add_argument("--governor-path", type=Path, default=RESULTS_DIR / "epistemic_governor.json")
    parser.add_argument("--deep-adapter-dir", type=Path, default=RESULTS_DIR / "adapter_deep_relay")
    args = parser.parse_args()

    guard = UnifiedMemoryGuard(RESULTS_DIR, reserve_frac=0.05)
    model = None
    try:
        model, tokenizer, _ = load_qwen4_streaming(args.model_dir, guard)
        try:
            import fast_experts

            fast_experts.install()
            model.set_experts_implementation("padded_bmm")
        except Exception as exc:
            print(f"[proofwriter] fast_experts note: {exc}", flush=True)
        run_proofwriter_blind_evaluation(
            model,
            tokenizer,
            guard,
            data_dir=args.data_dir,
            atlas_path=args.atlas_path,
            critic_dir=args.critic_dir,
            governor_path=args.governor_path,
            deep_adapter_dir=args.deep_adapter_dir,
        )
    finally:
        if model is not None:
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        guard.stop()


if __name__ == "__main__":
    main()
