#!/usr/bin/env python3
"""Cross-Domain Safe-Room Wipe Ablation for Qwen/Qwen4-35B-A3B.

Tests the core scientific hypothesis behind Hybrid Live + W-EMG anatomy selection:
When live expert routing frequencies are calibrated strictly on English prose, how much
out-of-domain protection does zero-inference W-EMG weight-space tomography provide over
Live-Only selection when evaluated on Modern Standard Arabic and multi-language Source Code?

Evaluates 4 parameter-matched wipe masks (32/256 experts across layers 20..39 = 640 experts):
  1. live_only   : 100% English live lowest-drive/frequency selection
  2. wemg_only   : 100% zero-inference W-EMG safe-room score
  3. scar_hybrid : 75% English live + 25% static W-EMG (default MoEAtlas.graft_order)
  4. random      : 3 deterministic seeds (mean +/- std)
across 3 contiguous, non-overlapping evaluation corpora (>= 4,096 tokens each):
  - In-Domain English Prose (wikimedia/wikipedia 20231101.en, disjoint from calibration)
  - Out-of-Domain Arabic Prose (wikimedia/wikipedia 20231101.ar)
  - Out-of-Domain Source Code (bigcode/commitpackft: Python + C++ + TypeScript)

Also logs Specialist Rescue Telemetry: experts selected for deletion by `live_only` that are
rescued by `scar_hybrid` (W-EMG veto) along with their decoded static weight-space token poles.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "benchmarks"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from scar_moe import MoEAtlas, measure_moe_live_drive, scan_anatomy  # noqa: E402
from scar_moe.backbone import embedding_tables, final_norm_gain, inspect_backbone  # noqa: E402
from scar_moe.resource_guard import UnifiedMemoryGuard, load_qwen4_streaming  # noqa: E402
from scar_moe.wemg import normalized_rank  # noqa: E402

DEFAULT_MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", "Qwen/Qwen4-35B-A3B"))
RESULTS_DIR = REPO / "benchmarks" / "results"
FIG_DIR = REPO / "figures"

_ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
_CJK_RE = re.compile(r"[\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF]")
_CODE_RE = re.compile(r"(def |class |return|import|const |struct |std::|->|::|==|!=|\{|\}|\[|\]|;|//|#include|async|func|void |int |float |uint|nullptr|=>)")


def _make_chunks(token_ids: list[int], *, chunk_len: int = 256, n_chunks: int = 16) -> list[torch.Tensor]:
    usable = min(len(token_ids) - chunk_len, chunk_len * n_chunks)
    if usable < chunk_len:
        raise ValueError(f"need at least {chunk_len} tokens, got {len(token_ids)}")
    return [torch.tensor([token_ids[i : i + chunk_len]], dtype=torch.long) for i in range(0, usable, chunk_len)]


def build_cross_domain_corpora(tokenizer: Any, *, chunk_len: int = 256, n_chunks: int = 16) -> dict[str, Any]:
    """Stream deterministic, strictly non-overlapping English calibration + EN/AR/Code eval corpora."""
    from datasets import load_dataset

    # 1. English Wikipedia: articles 0..9 -> calibration ONLY; articles 20..35 -> held-out English eval ONLY
    en_cal_docs: list[str] = []
    en_eval_docs: list[str] = []
    ds_en = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
    seen_en = 0
    for row in ds_en:
        txt = str(row.get("text", "")).strip()
        if len(txt) < 1800:
            continue
        if seen_en < 12:
            en_cal_docs.append(txt[:3200])
        elif 20 <= seen_en < 36:
            en_eval_docs.append(txt[:3200])
        seen_en += 1
        if seen_en >= 36:
            break

    # 2. Modern Standard Arabic Wikipedia: clean encyclopedic Arabic prose
    ar_docs: list[str] = []
    ds_ar = load_dataset("wikimedia/wikipedia", "20231101.ar", split="train", streaming=True)
    for row in ds_ar:
        txt = str(row.get("text", "")).strip()
        if len(txt) < 1500:
            continue
        ar_docs.append(txt[:3200])
        if len(ar_docs) >= 14:
            break

    # 3. Multi-language Source Code (Python + C++ + TypeScript balanced equally from commitpackft)
    code_docs: list[str] = []
    for lang in ("python", "c++", "typescript"):
        ds_c = load_dataset(
            "json",
            data_files=f"hf://datasets/bigcode/commitpackft/data/{lang}/data.jsonl",
            split="train",
            streaming=True,
        )
        lang_docs: list[str] = []
        for row in ds_c:
            src = str(row.get("new_contents", "")).strip()
            if 600 <= len(src) <= 4000:
                lang_docs.append(src)
            if len(lang_docs) >= 10:
                break
        code_docs.extend(lang_docs)

    cal_ids = tokenizer.encode("\n\n".join(en_cal_docs), add_special_tokens=False)
    en_ids = tokenizer.encode("\n\n".join(en_eval_docs), add_special_tokens=False)
    ar_ids = tokenizer.encode("\n\n".join(ar_docs), add_special_tokens=False)
    code_ids = tokenizer.encode("\n\n".join(code_docs), add_special_tokens=False)

    cal_chunks = _make_chunks(cal_ids, chunk_len=chunk_len, n_chunks=n_chunks)
    eval_chunks = {
        "english": _make_chunks(en_ids, chunk_len=chunk_len, n_chunks=n_chunks),
        "arabic": _make_chunks(ar_ids, chunk_len=chunk_len, n_chunks=n_chunks),
        "code": _make_chunks(code_ids, chunk_len=chunk_len, n_chunks=n_chunks),
    }
    return {
        "cal_chunks": cal_chunks,
        "eval_chunks": eval_chunks,
        "meta": {
            "english_cal_tokens": len(cal_chunks) * chunk_len,
            "english_eval_tokens": len(eval_chunks["english"]) * chunk_len,
            "arabic_eval_tokens": len(eval_chunks["arabic"]) * chunk_len,
            "code_eval_tokens": len(eval_chunks["code"]) * chunk_len,
            "sources": {
                "english_cal": "wikimedia/wikipedia (20231101.en, docs 0..11)",
                "english_eval": "wikimedia/wikipedia (20231101.en, docs 20..35, disjoint)",
                "arabic_eval": "wikimedia/wikipedia (20231101.ar, docs 0..13)",
                "code_eval": "bigcode/commitpackft (python + c++ + typescript, balanced)",
            },
        },
    }


def compute_wipe_masks(
    atlas: MoEAtlas,
    live_drive: torch.Tensor,
    live_freq: torch.Tensor,
    *,
    layers: range = range(20, 40),
    wipe_k: int = 32,
    random_seeds: tuple[int, ...] = (0, 1, 2),
    l_safe_min: int | None = None,
) -> dict[str, dict[int, list[int]]]:
    """Construct the 4 parameter-matched safe-room wipe masks (32/256 experts x 20 layers = 640 experts)."""
    masks: dict[str, dict[int, list[int]]] = {
        "live_only": {},
        "wemg_only": {},
        "scar_hybrid": {},
    }
    for s in random_seeds:
        masks[f"random_seed_{s}"] = {}

    num_experts = int(atlas.num_experts)
    min_safe = atlas.l_start if l_safe_min is None else int(l_safe_min)
    for l in layers:
        r_drive = normalized_rank(live_drive[l].float())
        r_freq = normalized_rank(live_freq[l].float())
        live_score = 0.80 * r_drive + 0.20 * r_freq
        masks["live_only"][l] = torch.argsort(live_score, stable=True)[:wipe_k].tolist()
        masks["wemg_only"][l] = torch.argsort(atlas.wemg_graft_score[l].float(), stable=True)[:wipe_k].tolist()
        masks["scar_hybrid"][l] = atlas.graft_order(l, l_safe_min=min_safe)[:wipe_k]
        for s in random_seeds:
            rng = random.Random(1000 * wipe_k + 31 * s + l)
            masks[f"random_seed_{s}"][l] = sorted(rng.sample(range(num_experts), wipe_k))
    return masks


@torch.no_grad()
def eval_teacher_forced_ppl(
    model: torch.nn.Module,
    chunks: list[torch.Tensor],
    device: torch.device,
    *,
    guard: UnifiedMemoryGuard | None = None,
    tag: str = "ppl",
) -> float:
    nll = 0.0
    toks = 0
    for idx, ch in enumerate(chunks):
        inp = ch.to(device)
        logits = model(input_ids=inp, use_cache=False).logits
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(), inp[:, 1:].reshape(-1), reduction="sum")
        nll += float(loss.item())
        toks += int(inp.shape[1] - 1)
        if guard is not None and idx % 4 == 0:
            guard.step_heartbeat(f"{tag}_{idx}")
    return float(math.exp(nll / max(toks, 1)))


@torch.no_grad()
def analyze_rescued_specialists(
    model: torch.nn.Module,
    tokenizer: Any,
    atlas: MoEAtlas,
    live_mask: dict[int, list[int]],
    hybrid_mask: dict[int, list[int]],
    *,
    layers: range = range(20, 40),
    top_k_tokens: int = 8,
    max_examples: int = 20,
) -> dict[str, Any]:
    """Decode static W-EMG vocabulary poles of experts deleted by `live_only` but rescued by `scar_hybrid`."""
    info = inspect_backbone(model)
    w_emb, w_u = embedding_tables(model)
    gamma_f = final_norm_gain(info).to(device=w_u.device, dtype=torch.float32)
    e_norm = F.normalize(w_emb.detach().float(), p=2, dim=-1)  # (V, d) on w_emb device

    rescued_pairs: list[tuple[float, int, int]] = []
    total_live = 0
    total_overlap = 0
    for l in layers:
        s_live = set(live_mask[l])
        s_hyb = set(hybrid_mask[l])
        total_live += len(s_live)
        total_overlap += len(s_live & s_hyb)
        for e in sorted(s_live - s_hyb):
            score = float(atlas.wemg_router_kurtosis[l, e].item() + atlas.wemg_out_kurtosis[l, e].item())
            rescued_pairs.append((score, l, e))

    rescued_pairs.sort(reverse=True)
    category_counts = {"arabic_script": 0, "cjk_script": 0, "code_syntax": 0, "other_specialist": 0}
    examples: list[dict[str, Any]] = []

    # Group rescued experts by layer so we project router & down_proj weights cleanly per layer
    by_layer: dict[int, list[int]] = {}
    for _, l, e in rescued_pairs:
        by_layer.setdefault(l, []).append(e)

    expert_poles: dict[tuple[int, int], dict[str, Any]] = {}
    for l, exps in sorted(by_layer.items()):
        gate_w = info.layers[l].mlp.gate.weight.detach().float().to(e_norm.device)  # (E, d)
        dp_all = info.layers[l].mlp.experts.down_proj.detach()  # (E, d, I)
        # Router trigger poles: E_norm @ gate_w[exps].T -> (V, len(exps))
        r_logits = e_norm @ gate_w[exps].T
        top_r_ids = torch.topk(r_logits, k=top_k_tokens, dim=0).indices.T.cpu().tolist()

        # Output write poles: top column of down_proj per rescued expert projected onto W_U
        for idx_in, e in enumerate(exps):
            dp_e = dp_all[e].float().to(w_u.device)  # (d, I)
            col_norms = dp_e.norm(dim=0)
            best_col = int(torch.argmax(col_norms).item())
            v_out = gamma_f * dp_e[:, best_col]  # (d,)
            out_scores = w_u.float() @ v_out  # (V,)
            top_o_ids = torch.topk(out_scores, k=top_k_tokens).indices.cpu().tolist()

            r_toks = [tokenizer.decode([tid]) for tid in top_r_ids[idx_in]]
            o_toks = [tokenizer.decode([tid]) for tid in top_o_ids]
            joined = " ".join(r_toks + o_toks)
            has_ar = bool(_ARABIC_RE.search(joined))
            has_cjk = bool(_CJK_RE.search(joined))
            has_code = bool(_CODE_RE.search(joined))
            if has_ar:
                category_counts["arabic_script"] += 1
            if has_cjk:
                category_counts["cjk_script"] += 1
            if has_code:
                category_counts["code_syntax"] += 1
            if not (has_ar or has_cjk or has_code):
                category_counts["other_specialist"] += 1

            expert_poles[(l, e)] = {
                "layer": l,
                "expert": e,
                "router_kurtosis": round(float(atlas.wemg_router_kurtosis[l, e].item()), 3),
                "out_kurtosis": round(float(atlas.wemg_out_kurtosis[l, e].item()), 3),
                "wemg_graft_score": round(float(atlas.wemg_graft_score[l, e].item()), 4),
                "english_live_drive": round(float(atlas.wemg_live_drive[l, e].item()), 6),
                "router_top_tokens": r_toks,
                "output_top_tokens": o_toks,
                "flags": {"arabic": has_ar, "cjk": has_cjk, "code": has_code},
            }

    for _, l, e in rescued_pairs[:max_examples]:
        examples.append(expert_poles[(l, e)])

    # Also capture top Arabic-flagged and Code-flagged rescued specialists explicitly
    arabic_examples = [v for v in expert_poles.values() if v["flags"]["arabic"]][:8]
    code_examples = [v for v in expert_poles.values() if v["flags"]["code"]][:8]

    return {
        "total_experts_wiped_per_mask": total_live,
        "live_vs_hybrid_overlap_count": total_overlap,
        "live_vs_hybrid_overlap_pct": round(100.0 * total_overlap / max(total_live, 1), 2),
        "experts_rescued_by_wemg_veto": len(rescued_pairs),
        "rescued_pct_of_mask": round(100.0 * len(rescued_pairs) / max(total_live, 1), 2),
        "rescued_pole_categories": category_counts,
        "top_rescued_by_kurtosis": examples,
        "sample_rescued_arabic_specialists": arabic_examples,
        "sample_rescued_code_specialists": code_examples,
    }


def plot_two_panel_safe_room_figure(
    english_sweep: dict[str, Any],
    cross_domain: dict[str, Any],
    out_path: Path,
) -> None:
    """Generate two-panel publication figure: Panel A (EN sweep 16/256 & 32/256), Panel B (EN/AR/Code cross-domain)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=160)

    # Panel A: English calibration safe-room wipe scaling (16/256 & 32/256)
    w = english_sweep["wipe_late_half"]
    labels_a = ["16 / 256\n(6.25%)", "32 / 256\n(12.5%)"]
    xa = np.arange(len(labels_a))
    wa = 0.24
    hyb_a = [w["wipe_16of256"]["hybrid_live_wemg_delta_pct"], w["wipe_32of256"]["hybrid_live_wemg_delta_pct"]]
    sta_a = [w["wipe_16of256"]["static_wemg_only_delta_pct"], w["wipe_32of256"]["static_wemg_only_delta_pct"]]
    rnd_a = [w["wipe_16of256"]["random_delta_pct"], w["wipe_32of256"]["random_delta_pct"]]
    ax1.bar(xa - wa, hyb_a, wa, label="SCAR Hybrid (75% Live + 25% W-EMG)", color="#16a34a")
    ax1.bar(xa, sta_a, wa, label="W-EMG-Only (Static)", color="#0284c7")
    ax1.bar(xa + wa, rnd_a, wa, label="Random Routed (3 seeds)", color="#f59e0b")
    for off, vals in [(-wa, hyb_a), (0, sta_a), (wa, rnd_a)]:
        for xi, v in zip(xa, vals):
            ax1.text(xi + off, max(v, 0.0) + 0.22, f"{v:+.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold" if off == -wa else "normal")
    ax1.set_ylim(-0.6, max(9.6, max(sta_a + rnd_a) * 1.24))
    ax1.axhline(0.0, color="#64748b", linewidth=0.8)
    ax1.set_xticks(xa)
    ax1.set_xticklabels(labels_a)
    ax1.set_ylabel("Held-Out General PPL Drift (%) — Lower is Safer")
    ax1.set_title("A. English Late-Half Wipe Scaling (Layers 20–39)", pad=10)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True)
    ax1.grid(axis="y", alpha=0.3)

    # Panel B: Cross-Domain English-Calibrated Wipe (640 experts: English vs Arabic vs Source Code)
    doms = ["english", "arabic", "code"]
    dom_labels = ["English Prose\n(In-Domain)", "Arabic Prose\n(Out-of-Domain)", "Source Code\n(Out-of-Domain)"]
    xb = np.arange(len(doms))
    wb = 0.19
    cd = cross_domain["domains"]
    live_v = [cd[d]["live_only"]["delta_pct"] for d in doms]
    hyb_v = [cd[d]["scar_hybrid"]["delta_pct"] for d in doms]
    wemg_v = [cd[d]["wemg_only"]["delta_pct"] for d in doms]
    rand_v = [cd[d]["random"]["mean_delta_pct"] for d in doms]
    rand_std = [cd[d]["random"]["std_delta_pct"] for d in doms]

    ax2.bar(xb - 1.5 * wb, hyb_v, wb, label="SCAR Hybrid (75% EN Live + 25% W-EMG)", color="#16a34a")
    ax2.bar(xb - 0.5 * wb, live_v, wb, label="Live-Only (100% EN Live)", color="#dc2626")
    ax2.bar(xb + 0.5 * wb, wemg_v, wb, label="W-EMG-Only (100% Static)", color="#0284c7")
    ax2.bar(xb + 1.5 * wb, rand_v, wb, yerr=rand_std, capsize=3, label="Random (3 seeds, mean±std)", color="#f59e0b")

    top_b = max(max(live_v), max(hyb_v), max(wemg_v), max(r + s for r, s in zip(rand_v, rand_std)))
    pad_y = max(0.35, top_b * 0.025)
    for off, vals, errs, bold in [
        (-1.5 * wb, hyb_v, [0.0] * 3, True),
        (-0.5 * wb, live_v, [0.0] * 3, False),
        (0.5 * wb, wemg_v, [0.0] * 3, False),
        (1.5 * wb, rand_v, rand_std, False),
    ]:
        for xi, v, e in zip(xb, vals, errs):
            y_pos = max(v, 0.0) + e + pad_y
            ax2.text(xi + off, y_pos, f"{v:+.2f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold" if bold else "normal")

    ax2.set_ylim(min(-0.8, min(hyb_v + live_v + wemg_v) - 0.5), top_b * 1.18 + 3.0)
    ax2.axhline(0.0, color="#64748b", linewidth=0.8)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(dom_labels)
    ax2.set_ylabel("Perplexity Drift vs. Base (%) — Lower is Safer")
    ax2.set_title("B. English-Calibrated Wipe Evaluated Cross-Domain (640 Experts)", pad=10)
    ax2.legend(loc="upper left", fontsize=7.6, frameon=True)
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def run_cross_domain_ablation(
    model: torch.nn.Module,
    tokenizer: Any,
    guard: UnifiedMemoryGuard,
    *,
    atlas_path: Path,
    out_json: Path = RESULTS_DIR / "cross_domain_safe_room_ablation.json",
    fig_path: Path = FIG_DIR / "fig_safe_room_wipe_ablation.png",
    english_sweep_json: Path = RESULTS_DIR / "qwen4_35b_atlas_wipe.json",
    layers: range = range(20, 40),
    wipe_k: int = 32,
) -> dict[str, Any]:
    device = torch.device("cuda:0")
    print("\n================ CROSS-DOMAIN SAFE-ROOM WIPE ABLATION (EN -> EN / AR / CODE) ================", flush=True)

    # Load existing zero-inference W-EMG anatomy (or run streaming scan if missing)
    if atlas_path.is_file():
        print(f"[cross-domain] Reusing zero-inference W-EMG anatomy from {atlas_path}", flush=True)
        atlas = MoEAtlas.from_file(atlas_path)
    else:
        anatomy = scan_anatomy(
            model,
            layers=range(0, 40),
            vocab_chunk=8192,
            top_cols=16,
            expert_batch=16,
            heartbeat_fn=lambda l: guard.step_heartbeat(f"wemg_scan_L{l}"),
        )
        atlas = MoEAtlas(["logic", "code", "science", "chat", "general"], 40, 256, 8, l_start=20)
        atlas.set_wemg(anatomy)

    corpora = build_cross_domain_corpora(tokenizer, chunk_len=256, n_chunks=16)
    print(f"[cross-domain] Corpora ready: {json.dumps(corpora['meta'], indent=2)}", flush=True)

    # Strictly English-only live calibration pass (4,096 contiguous English Wikipedia tokens)
    t_cal = time.perf_counter()
    live_info = measure_moe_live_drive(model, corpora["cal_chunks"], layers=layers)
    cal_s = time.perf_counter() - t_cal
    atlas.set_live_drive(live_info["live_drive"], live_info["live_freq"])
    print(f"[cross-domain] English-only live calibration completed on {live_info['tokens']} tokens in {cal_s:.1f}s", flush=True)

    masks = compute_wipe_masks(atlas, live_info["live_drive"], live_info["live_freq"], layers=layers, wipe_k=wipe_k)

    # 1. Measure unmodified base PPL across all 3 domains
    base_ppls: dict[str, float] = {}
    for dom, chunks in corpora["eval_chunks"].items():
        base_ppls[dom] = eval_teacher_forced_ppl(model, chunks, device, guard=guard, tag=f"base_{dom}")
        print(f"[cross-domain] Base PPL [{dom:7s}] = {base_ppls[dom]:.5f}", flush=True)

    # 2. Measure each wipe mask across all 3 domains (restoring exact weights after every mask)
    mask_ppls: dict[str, dict[str, float]] = {m: {} for m in masks}
    for m_name, m_idx in masks.items():
        saved = {}
        with torch.no_grad():
            for l, idx in m_idx.items():
                dp = model.model.layers[l].mlp.experts.down_proj
                saved[l] = (idx, dp[idx].clone())
                dp[idx] = 0
        try:
            for dom, chunks in corpora["eval_chunks"].items():
                ppl = eval_teacher_forced_ppl(model, chunks, device, guard=guard, tag=f"{m_name}_{dom}")
                mask_ppls[m_name][dom] = ppl
                delta = 100.0 * (ppl - base_ppls[dom]) / base_ppls[dom]
                print(f"[cross-domain] Mask={m_name:14s} | {dom:7s} PPL={ppl:.5f} ({delta:+.3f}%)", flush=True)
        finally:
            with torch.no_grad():
                for l, (idx, orig) in saved.items():
                    model.model.layers[l].mlp.experts.down_proj[idx] = orig
        guard.step_heartbeat(f"cross_domain_mask_{m_name}")

    # 3. Summarize per domain
    domains_out: dict[str, Any] = {}
    for dom in ("english", "arabic", "code"):
        bp = base_ppls[dom]
        r_ppls = [mask_ppls[f"random_seed_{s}"][dom] for s in (0, 1, 2)]
        r_deltas = [100.0 * (p - bp) / bp for p in r_ppls]
        entry: dict[str, Any] = {"base_ppl": round(bp, 5)}
        for m_name in ("live_only", "wemg_only", "scar_hybrid"):
            p = mask_ppls[m_name][dom]
            entry[m_name] = {
                "ppl": round(p, 5),
                "delta_pct": round(100.0 * (p - bp) / bp, 3),
            }
        entry["random"] = {
            "seed_ppls": [round(p, 5) for p in r_ppls],
            "seed_delta_pcts": [round(d, 3) for d in r_deltas],
            "mean_ppl": round(float(np.mean(r_ppls)), 5),
            "std_ppl": round(float(np.std(r_ppls, ddof=0)), 5),
            "mean_delta_pct": round(float(np.mean(r_deltas)), 3),
            "std_delta_pct": round(float(np.std(r_deltas, ddof=0)), 3),
        }
        domains_out[dom] = entry

    # 4. Specialist Rescue Telemetry (experts marked for deletion by live_only but rescued by W-EMG veto)
    rescue = analyze_rescued_specialists(
        model,
        tokenizer,
        atlas,
        masks["live_only"],
        masks["scar_hybrid"],
        layers=layers,
    )
    print(
        f"[cross-domain] Rescued specialists by W-EMG veto: {rescue['experts_rescued_by_wemg_veto']}/"
        f"{rescue['total_experts_wiped_per_mask']} ({rescue['rescued_pct_of_mask']}%) | "
        f"categories={rescue['rescued_pole_categories']}",
        flush=True,
    )

    result = {
        "model": "Qwen/Qwen4-35B-A3B",
        "layers": [layers.start, layers.stop - 1],
        "wipe_experts_per_layer": wipe_k,
        "total_experts_wiped": wipe_k * len(layers),
        "english_calibration_seconds": round(cal_s, 2),
        "corpora": corpora["meta"],
        "domains": domains_out,
        "specialist_rescue_telemetry": rescue,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[save] {out_json}", flush=True)

    if english_sweep_json.is_file():
        en_sweep = json.loads(english_sweep_json.read_text(encoding="utf-8"))
        plot_two_panel_safe_room_figure(en_sweep, result, fig_path)
        print(f"[save] {fig_path}", flush=True)

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-domain English-calibrated safe-room wipe ablation")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--atlas-path", type=Path, default=RESULTS_DIR / "moe_anatomy_atlas.safetensors")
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
            print(f"[cross-domain] fast_experts note: {exc}", flush=True)
        run_cross_domain_ablation(model, tokenizer, guard, atlas_path=args.atlas_path)
    finally:
        if model is not None:
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        guard.stop()


if __name__ == "__main__":
    main()
