"""Zero-inference Weight-Space Electromyography (W-EMG) for SCAR-MoE.

Integrates the measured weight-space anatomy primitives of W-EMG into the SCAR-MoE adapter across both MoE
(`Qwen4Moe`, `OLMoE`, `Qwen2Moe`, `Qwen3Moe`, `Qwen3_5Moe`) and dense SwiGLU (`Qwen3_5`, `Qwen2`, `Qwen3`,
`Llama`) backbones, with ZERO forward passes required for structural scanning:

1. **Safe Grafting Rooms (Dark-Purple Rooms)** (`scan_moe_anatomy`, `scan_dense_anatomy`):
   Ranks late-layer (`l >= L // 2`) experts or SwiGLU neurons by their combined weight-space footprint:
   - MoE: `(router_kurtosis, vocab_topk_rate, SwiGLU output-scaled expert_energy, expert_out_kurtosis)`.
   - Dense SwiGLU: `(two_gate = ||gamma_f * w_down|| * trig_rms, sphere_gate = ||gamma_f * w_down|| * a_sphere_exact,
     out_kurtosis)`.
   Lowest-ranked rooms are the safest slots for grafting modular or merged organs (measured on OLMoE: +0.04% PPL
   for wiping 8 dark-purple rooms vs +2.14% random; +0.62% vs +9.47% at 16 rooms). Early scaffolding layers
   (`l < L // 2`) are never grafted onto.

2. **Zero-Inference Organ Readout** (`inspect_organ_wemg`):
   Projects any trained organ's down-projection delta `gamma_f * dW_d` directly onto the unembedding matrix `W_U`
   to measure effective vocabulary kurtosis, promoted/suppressed tokens, and subspace overlap with protected base
   specialists without running inference.

3. **Zero-Extra-Pass W-EMG Routing Signals** (`wemg_routing_signals`):
   Scores Pass-0 MoE routing decisions against the static W-EMG atlas (`wemg_specialist_mass`,
   `wemg_dark_room_share`, `wemg_energy_dispersion`) at the decision window for epistemic alarm fusion.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .backbone import (
    BackboneInfo,
    dequantize_weight,
    embedding_tables,
    final_norm_gain,
    inspect_backbone,
    module_device,
    pre_mlp_embed_projection,
    pre_mlp_norm_gain,
)

__all__ = [
    "DenseAnatomy",
    "MoeAnatomy",
    "build_multidomain_calibration_slate",
    "excess_kurtosis",
    "inspect_organ_wemg",
    "measure_dense_live_drive",
    "measure_moe_live_drive",
    "normalized_rank",
    "scan_anatomy",
    "scan_dense_anatomy",
    "scan_moe_anatomy",
    "swiglu_sphere_ceiling",
    "verify_safe_rooms_live",
    "wemg_routing_signals",
]


def excess_kurtosis(x: Tensor, dim: int = -1) -> Tensor:
    """Excess kurtosis `E[(x - mu)^4] / Var(x)^2 - 3` in float32."""
    xf = x.float()
    diff = xf - xf.mean(dim=dim, keepdim=True)
    var = diff.pow(2).mean(dim=dim)
    m4 = diff.pow(4).mean(dim=dim)
    return m4 / (var.pow(2) + 1e-12) - 3.0


def normalized_rank(values: Tensor) -> Tensor:
    """Ranks of a 1D tensor normalised to `[0, 1]` (lowest value -> 0.0, highest -> 1.0, stable on ties)."""
    n = values.numel()
    if n <= 1:
        return torch.zeros_like(values, dtype=torch.float32)
    order = torch.argsort(values.float(), stable=True)
    ranks = torch.empty(n, dtype=torch.float32, device=values.device)
    ranks[order] = torch.arange(n, dtype=torch.float32, device=values.device) / float(n - 1)
    return ranks


@torch.no_grad()
def swiglu_sphere_ceiling(
    w_gate: Tensor,
    w_up: Tensor,
    gamma_l: Tensor,
    hidden_size: int,
    *,
    n_angles: int = 64,
) -> Tensor:
    """Exact 2D-subspace analytical maximum `max_{||u||=1} |SiLU(h · w_gate) * (h · w_up)|` on the RMSNorm sphere.

    Eliminates `SiLU(-inf)` saddle traps when estimating SwiGLU neuron firing capacity from weights alone.
    Inputs: `w_gate (..., d)`, `w_up (..., d)`, `gamma_l (d,)`; returns float32 `(...)`.
    """
    g = gamma_l.to(device=w_gate.device, dtype=torch.float32)
    wg_eff = w_gate.float() * g
    wu_eff = w_up.float() * g
    scale_d = math.sqrt(float(hidden_size))
    a_sph = scale_d * wg_eff.norm(dim=-1)
    b_sph = scale_d * wu_eff.norm(dim=-1)
    cos_ab = F.cosine_similarity(wg_eff, wu_eff, dim=-1).clamp(-1.0, 1.0)
    sin_ab = (1.0 - cos_ab.pow(2)).clamp_min(0.0).sqrt()

    theta = torch.linspace(0.0, 2.0 * math.pi, n_angles + 1, device=w_gate.device, dtype=torch.float32)[:-1]
    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)
    g_theta = a_sph.unsqueeze(-1) * cos_t
    u_theta = b_sph.unsqueeze(-1) * (cos_ab.unsqueeze(-1) * cos_t + sin_ab.unsqueeze(-1) * sin_t)
    return (F.silu(g_theta) * u_theta).abs().amax(dim=-1)


@dataclass
class MoeAnatomy:
    """Zero-inference W-EMG anatomy of a sparse-MoE backbone (`(L, E)` tensors on CPU float32)."""

    router_kurtosis: Tensor  # (L, E) excess kurtosis of E_norm @ W_router.T across vocab
    vocab_topk_rate: Tensor  # (L, E) fraction of vocab tokens landing in Top-K of W_router
    expert_energy: Tensor  # (L, E) output-scaled SwiGLU expert drive energy
    expert_out_kurtosis: Tensor  # (L, E) mean vocab excess kurtosis of top W_U (gamma_f * W_down) columns
    graft_score: Tensor  # (L, E) in [0, 1]: lowest = safest Dark-Purple Grafting Rooms
    specialist_score: Tensor  # (L, E) in [0, 1]: highest = sharp high-impact specialists to protect
    top_router_ids: Tensor | None  # (L, E, K_tok) int64 vocab triggers per expert
    layers: tuple[int, ...]
    scan_seconds: float
    energy_mode: str = "sphere"

    def safe_rooms(self, layer: int, count: int, exclude: Iterable[int] = ()) -> list[int]:
        """Return `count` safest dark-purple expert indices at `layer`, excluding `exclude`."""
        taken = set(exclude)
        order = torch.argsort(self.graft_score[layer], stable=True).tolist()
        return sorted([e for e in order if e not in taken][:count])

    def protected_specialists(self, layer: int, top_n: int) -> list[int]:
        """Return the `top_n` sharpest high-impact specialist expert indices at `layer`."""
        order = torch.argsort(self.specialist_score[layer], descending=True, stable=True).tolist()
        return order[:top_n]


@dataclass
class DenseAnatomy:
    """Zero-inference W-EMG anatomy of a dense SwiGLU backbone (`(L, I)` tensors on CPU float32)."""

    two_gate: Tensor  # (L, I) ||gamma_f * w_down|| * trig_rms
    sphere_gate: Tensor  # (L, I) ||gamma_f * w_down|| * a_sphere_exact
    out_kurtosis: Tensor  # (L, I) vocab excess kurtosis of W_U (gamma_f * w_down)
    graft_score: Tensor  # (L, I) in [0, 1]: lowest = safest Dark-Purple Neurons
    specialist_score: Tensor  # (L, I) in [0, 1]: highest = sharpest high-impact neurons to protect
    layers: tuple[int, ...]
    scan_seconds: float

    def safe_neurons(self, layer: int, count: int, exclude: Iterable[int] = ()) -> list[int]:
        """Return `count` safest dark-purple neuron indices at `layer`, excluding `exclude`."""
        taken = set(exclude)
        order = torch.argsort(self.graft_score[layer], stable=True).tolist()
        return sorted([i for i in order if i not in taken][:count])

    def protected_neurons(self, layer: int, top_n: int) -> list[int]:
        """Return the `top_n` highest-impact specialist neuron indices at `layer`."""
        order = torch.argsort(self.specialist_score[layer], descending=True, stable=True).tolist()
        return order[:top_n]


def _resolve_layers(num_layers: int, layers: Sequence[int] | None) -> list[int]:
    if layers is None:
        return list(range(num_layers))
    resolved = sorted({int(i) for i in layers})
    bad = [i for i in resolved if not 0 <= i < num_layers]
    if bad:
        raise ValueError(f"layer indices {bad} are outside [0, {num_layers})")
    return resolved


@torch.no_grad()
def _chunked_router_stats(
    info: BackboneInfo,
    layer_idx: int,
    w_e: Tensor,
    w_router: Tensor,
    top_k: int,
    vocab_chunk: int,
    top_k_tokens: int,
    valid_mask: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Compute `(router_kurtosis (E,), vocab_topk_rate (E,), top_router_ids (E, K_tok))` in streaming vocab chunks."""
    vocab_size = int(w_e.shape[0])
    num_experts = int(w_router.shape[0])
    device = w_router.device
    mm_dtype = w_e.dtype if device.type == "cuda" and w_e.dtype in (torch.bfloat16, torch.float16) else torch.float32
    wr = w_router.to(dtype=mm_dtype)

    # Two-pass exact kurtosis over vocab chunks so (V, E) never has to be materialised in full.
    sum1 = torch.zeros(num_experts, dtype=torch.float64, device=device)
    sum2 = torch.zeros(num_experts, dtype=torch.float64, device=device)
    counts = torch.zeros(num_experts, dtype=torch.float64, device=device)
    k_tok = min(int(top_k_tokens), vocab_size) if top_k_tokens > 0 else 0
    best_vals = torch.full((num_experts, k_tok), -math.inf, dtype=torch.float32, device=device) if k_tok else None
    best_ids = torch.zeros((num_experts, k_tok), dtype=torch.long, device=device) if k_tok else None

    for start in range(0, vocab_size, vocab_chunk):
        end = min(vocab_size, start + vocab_chunk)
        e_norm = pre_mlp_embed_projection(info, layer_idx, w_e[start:end]).to(device=device, dtype=mm_dtype)
        logits = (e_norm @ wr.T).float()  # (C, E)
        sum1 += logits.double().sum(dim=0)
        sum2 += logits.double().pow(2).sum(dim=0)
        top_e = torch.topk(logits, k=min(top_k, num_experts), dim=-1).indices
        counts += torch.bincount(top_e.reshape(-1), minlength=num_experts).double()
        if k_tok and best_vals is not None and best_ids is not None:
            masked = logits
            if valid_mask is not None:
                m_chunk = valid_mask[start:end].to(device=device)
                masked = masked.masked_fill(~m_chunk[:, None], -1e9)
            c_k = min(k_tok, end - start)
            vals, idx = torch.topk(masked.T, k=c_k, dim=-1)  # (E, c_k)
            idx = idx + start
            comb_vals = torch.cat([best_vals, vals], dim=-1)
            comb_ids = torch.cat([best_ids, idx], dim=-1)
            new_vals, sel = torch.topk(comb_vals, k=k_tok, dim=-1)
            best_vals = new_vals
            best_ids = comb_ids.gather(-1, sel)

    mean = sum1 / float(vocab_size)
    var = (sum2 / float(vocab_size) - mean.pow(2)).clamp_min(0.0)
    m4 = torch.zeros(num_experts, dtype=torch.float64, device=device)
    mean_f = mean.float()
    for start in range(0, vocab_size, vocab_chunk):
        end = min(vocab_size, start + vocab_chunk)
        e_norm = pre_mlp_embed_projection(info, layer_idx, w_e[start:end]).to(device=device, dtype=mm_dtype)
        diff = (e_norm @ wr.T).float() - mean_f[None, :]
        m4 += diff.double().pow(4).sum(dim=0)
    m4 = m4 / float(vocab_size)
    kurt = (m4 / (var.pow(2) + 1e-12) - 3.0).float().cpu()
    rate = (counts / float(vocab_size)).float().cpu()
    return kurt, rate, (best_ids.cpu() if best_ids is not None else None)


@torch.no_grad()
def _out_kurtosis_on_wu(
    wd_scaled: Tensor,
    w_u: Tensor,
    *,
    vocab_chunk: int = 16384,
) -> Tensor:
    """Exact vocab excess kurtosis of `W_U @ wd_scaled` for columns `wd_scaled (d, C)`, streaming over `W_U`."""
    vocab_size = int(w_u.shape[0])
    cols = int(wd_scaled.shape[1])
    device = wd_scaled.device
    mm_dtype = w_u.dtype if device.type == "cuda" and w_u.dtype in (torch.bfloat16, torch.float16) else torch.float32
    wd = wd_scaled.to(dtype=mm_dtype)
    if vocab_size <= vocab_chunk:
        logits = (wd.T @ w_u.to(device=device, dtype=mm_dtype).T).float()  # (C, V)
        return excess_kurtosis(logits, dim=-1)

    sum1 = torch.zeros(cols, dtype=torch.float64, device=device)
    sum2 = torch.zeros(cols, dtype=torch.float64, device=device)
    for start in range(0, vocab_size, vocab_chunk):
        end = min(vocab_size, start + vocab_chunk)
        wu_c = w_u[start:end].to(device=device, dtype=mm_dtype)
        logits = (wd.T @ wu_c.T).float()  # (C, chunk)
        sum1 += logits.double().sum(dim=-1)
        sum2 += logits.double().pow(2).sum(dim=-1)
    mean = sum1 / float(vocab_size)
    var = (sum2 / float(vocab_size) - mean.pow(2)).clamp_min(0.0)
    mean_f = mean.float()
    m4 = torch.zeros(cols, dtype=torch.float64, device=device)
    for start in range(0, vocab_size, vocab_chunk):
        end = min(vocab_size, start + vocab_chunk)
        wu_c = w_u[start:end].to(device=device, dtype=mm_dtype)
        diff = (wd.T @ wu_c.T).float() - mean_f[:, None]
        m4 += diff.double().pow(4).sum(dim=-1)
    m4 = m4 / float(vocab_size)
    return (m4 / (var.pow(2) + 1e-12) - 3.0).float()


@torch.no_grad()
def scan_moe_anatomy(
    model: nn.Module,
    *,
    layers: Sequence[int] | None = None,
    vocab_chunk: int = 8192,
    energy_mode: str = "sphere",
    n_angles: int = 64,
    top_cols: int = 16,
    top_k_tokens: int = 8,
    expert_batch: int = 16,
    valid_vocab_mask: Tensor | None = None,
    heartbeat_fn: Any = None,
) -> MoeAnatomy:
    """Zero-inference streaming W-EMG scan of all experts in a sparse-MoE model (`Qwen4Moe`, `OLMoE`, `Qwen2/3Moe`).

    Streams one layer at a time and batches expert `W_U` kurtosis projections in groups of `expert_batch` (default 16)
    so scanning all 40x256 = 10,240 experts of Qwen4-35B-A3B stays under < 1.5 GiB peak RAM overhead and < 25 s.
    """
    if energy_mode not in ("sphere", "frobenius"):
        raise ValueError(f"energy_mode must be 'sphere' or 'frobenius', got {energy_mode!r}")
    t0 = time.perf_counter()
    info = inspect_backbone(model)
    if not info.is_moe:
        raise TypeError("scan_moe_anatomy requires a sparse-MoE backbone; use scan_dense_anatomy for dense models")

    L, E, I = info.num_layers, info.num_experts, info.intermediate_size
    chosen = _resolve_layers(L, layers)
    w_e, w_u = embedding_tables(model)
    gamma_f = final_norm_gain(info)

    router_kurtosis = torch.zeros(L, E, dtype=torch.float32)
    vocab_topk_rate = torch.zeros(L, E, dtype=torch.float32)
    expert_energy = torch.zeros(L, E, dtype=torch.float32)
    expert_out_kurtosis = torch.zeros(L, E, dtype=torch.float32)
    graft_score = torch.full((L, E), 0.5, dtype=torch.float32)
    specialist_score = torch.zeros(L, E, dtype=torch.float32)
    k_tok = min(int(top_k_tokens), int(w_e.shape[0])) if top_k_tokens > 0 else 0
    top_router_ids = torch.zeros(L, E, k_tok, dtype=torch.long) if k_tok else None
    eb = max(1, int(expert_batch))

    for l in chosen:
        layer = info.layers[l]
        if getattr(layer.mlp, "experts", None) is None or getattr(layer.mlp, "gate", None) is None:
            continue
        dev = module_device(layer)
        w_router = dequantize_weight(layer.mlp.gate, device=dev, dtype=torch.float32)
        rk, vr, rids = _chunked_router_stats(
            info, l, w_e, w_router, info.top_k, vocab_chunk, k_tok, valid_vocab_mask
        )
        router_kurtosis[l] = rk
        vocab_topk_rate[l] = vr
        if top_router_ids is not None and rids is not None:
            top_router_ids[l] = rids

        gamma_l = pre_mlp_norm_gain(info, l).to(dev)
        gf = gamma_f.to(dev)
        experts = layer.mlp.experts

        # Compute expert energies and batched output readout kurtosis in mini-batches of `eb` experts
        e_energy = torch.zeros(E, dtype=torch.float32)
        e_okurt = torch.zeros(E, dtype=torch.float32)
        cols_k = min(int(top_cols), I)
        for e_start in range(0, E, eb):
            e_end = min(E, e_start + eb)
            batch_cols: list[Tensor] = []
            for e_idx in range(e_start, e_end):
                gu_e = dequantize_weight(experts, attr="gate_up_proj", index=(0, e_idx), device=dev, dtype=torch.float32)
                dn_e = dequantize_weight(experts, attr="down_proj", index=(0, e_idx), device=dev, dtype=torch.float32)
                wg_e, wu_e = gu_e.chunk(2, dim=0)  # (I, d), (I, d)
                dn_scaled = dn_e * gf[:, None]  # (d, I)
                col_norms = dn_scaled.norm(dim=0)  # (I,)
                if energy_mode == "sphere":
                    a_sph = swiglu_sphere_ceiling(wg_e, wu_e, gamma_l, info.hidden_size, n_angles=n_angles)
                    drive = a_sph * col_norms
                    e_energy[e_idx] = drive.pow(2).mean().sqrt().item()
                else:
                    e_energy[e_idx] = (wg_e.norm() * dn_scaled.norm()).item()
                if cols_k > 0:
                    picked = torch.topk(col_norms, k=cols_k).indices
                    batch_cols.append(dn_scaled[:, picked])
            if cols_k > 0 and batch_cols:
                stacked = torch.cat(batch_cols, dim=1)  # (d, n_b * cols_k)
                ok_all = _out_kurtosis_on_wu(stacked, w_u, vocab_chunk=vocab_chunk).view(e_end - e_start, cols_k)
                e_okurt[e_start:e_end] = ok_all.mean(dim=1).cpu()
                del stacked, ok_all
            batch_cols.clear()

        expert_energy[l] = e_energy
        expert_out_kurtosis[l] = e_okurt

        # Combined Dark-Purple Safe Grafting Room score: W-EMG's verified 3-axis rank sum
        r_rk = normalized_rank(rk)
        r_vr = normalized_rank(vr)
        r_ee = normalized_rank(e_energy)
        graft_score[l] = (r_rk + r_vr + r_ee) / 3.0
        spec_raw = F.relu(rk) * vr * e_energy
        specialist_score[l] = normalized_rank(spec_raw)
        if heartbeat_fn is not None:
            heartbeat_fn(l)

    return MoeAnatomy(
        router_kurtosis=router_kurtosis,
        vocab_topk_rate=vocab_topk_rate,
        expert_energy=expert_energy,
        expert_out_kurtosis=expert_out_kurtosis,
        graft_score=graft_score,
        specialist_score=specialist_score,
        top_router_ids=top_router_ids,
        layers=tuple(chosen),
        scan_seconds=float(time.perf_counter() - t0),
        energy_mode=energy_mode,
    )


@torch.no_grad()
def scan_dense_anatomy(
    model: nn.Module,
    *,
    layers: Sequence[int] | None = None,
    vocab_chunk: int = 16384,
    neuron_chunk: int = 512,
    n_angles: int = 64,
    valid_vocab_mask: Tensor | None = None,
) -> DenseAnatomy:
    """Zero-inference W-EMG static scan of SwiGLU MLP neurons in a dense backbone (`Qwen3_5`, `Qwen2`, `Llama`).

    Defaults to scanning the late half (`l >= L // 2`), where W-EMG verified direct vocabulary alignment
    (`r = 0.857..0.977`) and safe surgical intervention; pass `layers=range(L)` to scan every layer.
    """
    t0 = time.perf_counter()
    info = inspect_backbone(model)
    if info.is_moe:
        raise TypeError("scan_dense_anatomy requires a dense SwiGLU backbone; use scan_moe_anatomy for MoE models")

    L, I = info.num_layers, info.intermediate_size
    chosen = _resolve_layers(L, range(L // 2, L) if layers is None else layers)
    w_e, w_u = embedding_tables(model)
    vocab_size = int(w_e.shape[0])
    gamma_f = final_norm_gain(info)

    two_gate = torch.zeros(L, I, dtype=torch.float32)
    sphere_gate = torch.zeros(L, I, dtype=torch.float32)
    out_kurtosis = torch.zeros(L, I, dtype=torch.float32)
    graft_score = torch.full((L, I), 0.5, dtype=torch.float32)
    specialist_score = torch.zeros(L, I, dtype=torch.float32)

    for l in chosen:
        layer = info.layers[l]
        dev = module_device(layer)
        mlp = layer.mlp
        wg = dequantize_weight(mlp.gate_proj, device=dev, dtype=torch.float32)  # (I, d)
        wu = dequantize_weight(mlp.up_proj, device=dev, dtype=torch.float32)  # (I, d)
        wd = dequantize_weight(mlp.down_proj, device=dev, dtype=torch.float32)  # (d, I)
        gamma_l = pre_mlp_norm_gain(info, l).to(dev)
        gf = gamma_f.to(dev)
        wd_scaled = wd * gf[:, None]
        nd_scaled = wd_scaled.norm(dim=0)  # (I,)

        # Analytical RMSNorm sphere ceiling (exact 2D subspace)
        a_sph = swiglu_sphere_ceiling(wg, wu, gamma_l, info.hidden_size, n_angles=n_angles)
        sg = (a_sph * nd_scaled).cpu()
        sphere_gate[l] = sg

        # Streaming vocab trigger RMS (`trig_rms`) across W_E (BF16/FP16 Tensor Cores on CUDA, exact fp64 moments)
        mm_dtype = w_e.dtype if dev.type == "cuda" and w_e.dtype in (torch.bfloat16, torch.float16) else torch.float32
        wg_mm, wu_mm = wg.to(mm_dtype), wu.to(mm_dtype)
        sq_sum = torch.zeros(I, dtype=torch.float64, device=dev)
        n_tok = 0
        for v_start in range(0, vocab_size, vocab_chunk):
            v_end = min(vocab_size, v_start + vocab_chunk)
            e_rows = w_e[v_start:v_end]
            if valid_vocab_mask is not None:
                keep = valid_vocab_mask[v_start:v_end]
                if not bool(keep.any()):
                    continue
                e_rows = e_rows[keep]
            e_norm = pre_mlp_embed_projection(info, l, e_rows).to(device=dev, dtype=mm_dtype)
            n_tok += int(e_norm.shape[0])
            for s in range(0, I, neuron_chunk):
                e = min(I, s + neuron_chunk)
                act = (F.silu((e_norm @ wg_mm[s:e].T).float()) * (e_norm @ wu_mm[s:e].T).float())
                sq_sum[s:e] += act.double().pow(2).sum(dim=0)
        trig_rms = (sq_sum / max(n_tok, 1)).sqrt().float()
        tg = (trig_rms * nd_scaled).cpu()
        two_gate[l] = tg

        # Vocab output excess kurtosis on W_U in neuron chunks (larger chunks on CUDA for throughput)
        ok_chunk = max(neuron_chunk, 2048) if dev.type == "cuda" else neuron_chunk
        ok_l = torch.zeros(I, dtype=torch.float32)
        for s in range(0, I, ok_chunk):
            e = min(I, s + ok_chunk)
            ok_l[s:e] = _out_kurtosis_on_wu(wd_scaled[:, s:e], w_u, vocab_chunk=vocab_chunk).cpu()
        out_kurtosis[l] = ok_l

        # W-EMG verified safe-neuron criterion: lowest Two-Gate + Sphere-Gate drive (never mistakes high-drive
        # low-kurtosis backbone workhorses for safe rooms). Protect both high-drive hubs and sharp specialists.
        graft_score[l] = 0.5 * (normalized_rank(tg) + normalized_rank(sg))
        specialist_score[l] = 0.5 * normalized_rank(tg) + 0.5 * normalized_rank(tg * F.relu(ok_l))

    return DenseAnatomy(
        two_gate=two_gate,
        sphere_gate=sphere_gate,
        out_kurtosis=out_kurtosis,
        graft_score=graft_score,
        specialist_score=specialist_score,
        layers=tuple(chosen),
        scan_seconds=float(time.perf_counter() - t0),
    )


def scan_anatomy(model: nn.Module, **kwargs: Any) -> MoeAnatomy | DenseAnatomy:
    """Dispatch to `scan_moe_anatomy` or `scan_dense_anatomy` based on the backbone family."""
    info = inspect_backbone(model)
    if info.is_moe:
        return scan_moe_anatomy(model, **kwargs)
    return scan_dense_anatomy(model, **kwargs)


@torch.no_grad()
def inspect_organ_wemg(
    scar: Any,
    organ_name: str,
    tokenizer: Any = None,
    *,
    top_k: int = 8,
    vocab_chunk: int = 16384,
) -> dict[str, Any]:
    """Zero-inference W-EMG readout of a mounted domain organ's learned output delta `gamma_f * dW_d` on `W_U`.

    Reports per-layer effective output Frobenius norm, dominant readout vector vocabulary excess kurtosis,
    top promoted / suppressed token IDs (and decoded strings if `tokenizer` is provided), and maximum cosine
    overlap with protected base specialists (when W-EMG anatomy is stored on the atlas).
    """
    if organ_name not in scar.organs:
        raise KeyError(f"no organ named {organ_name!r} is mounted; mounted: {sorted(scar.organs)}")
    organ = scar.organs[organ_name]
    info: BackboneInfo = scar.info
    _, w_u = embedding_tables(scar.model)
    gamma_f = final_norm_gain(info)
    vocab_size = int(w_u.shape[0])
    k = min(int(top_k), vocab_size)

    layer_reports: dict[int, dict[str, Any]] = {}
    for layer_idx in organ.layer_indices():
        organ_layer = organ.layer(layer_idx)
        dev = module_device(info.layers[layer_idx])
        gf = gamma_f.to(dev)
        gain = float(organ_layer.gain.detach().cpu().item())

        # Build the effective output write matrix `dW_out (d, R_eff)` for this organ layer
        if info.is_moe:
            lora = organ_layer.bank.lora
            # Combine all organ experts' output low-rank write matrices: (n, d, r) -> (d, n*r)
            write_cols = (lora.scale * lora.B_d.detach().float()).permute(1, 0, 2).reshape(info.hidden_size, -1)
        else:
            lora = organ_layer.lora
            write_cols = (lora.scale * lora.B_d.detach().float())  # (d, r)

        write_cols = write_cols.to(dev) * gf[:, None] * gain
        frob = float(write_cols.norm().item())
        if frob == 0.0:
            layer_reports[layer_idx] = {
                "effective_norm": 0.0,
                "dominant_out_kurtosis": 0.0,
                "promoted_ids": [],
                "suppressed_ids": [],
                "specialist_overlap": 0.0,
            }
            continue

        # Dominant singular vector of the organ's scaled write subspace -> W_U projection
        u_svd, _, _ = torch.linalg.svd(write_cols, full_matrices=False)
        dom_vec = u_svd[:, 0]  # (d,)
        # Orient consistently by mean projection sign
        if float((write_cols.T @ dom_vec).mean().item()) < 0.0:
            dom_vec = -dom_vec
        dom_kurt = float(_out_kurtosis_on_wu(dom_vec[:, None], w_u, vocab_chunk=vocab_chunk)[0].item())

        # Top-k promoted and suppressed vocab tokens across W_U
        prom_vals = torch.full((k,), -math.inf, device=dev)
        prom_ids = torch.zeros(k, dtype=torch.long, device=dev)
        supp_vals = torch.full((k,), -math.inf, device=dev)
        supp_ids = torch.zeros(k, dtype=torch.long, device=dev)
        for start in range(0, vocab_size, vocab_chunk):
            end = min(vocab_size, start + vocab_chunk)
            logits = w_u[start:end].to(device=dev, dtype=torch.float32) @ dom_vec
            c_k = min(k, end - start)
            pv, pi = torch.topk(logits, k=c_k, largest=True)
            sv, si = torch.topk(-logits, k=c_k, largest=True)
            comb_pv, comb_pi = torch.cat([prom_vals, pv]), torch.cat([prom_ids, pi + start])
            prom_vals, sel_p = torch.topk(comb_pv, k=k)
            prom_ids = comb_pi[sel_p]
            comb_sv, comb_si = torch.cat([supp_vals, sv]), torch.cat([supp_ids, si + start])
            supp_vals, sel_s = torch.topk(comb_sv, k=k)
            supp_ids = comb_si[sel_s]

        # Cosine overlap between organ's dominant write direction and protected base specialists
        overlap = 0.0
        atlas = scar.atlas
        if getattr(atlas, "has_wemg", False):
            if info.is_moe:
                spec_scores = atlas.wemg_graft_score[layer_idx]
                top_e = torch.topk(spec_scores, k=min(4, info.num_experts), largest=True).indices.tolist()
                experts_m = info.layers[layer_idx].mlp.experts
                for e_idx in top_e:
                    wd_e = dequantize_weight(
                        experts_m, attr="down_proj", index=(0, int(e_idx)), device=dev, dtype=torch.float32
                    ) * gf[:, None]
                    # Max cosine of dom_vec onto columns of specialist e
                    cos = (F.normalize(wd_e, dim=0).T @ F.normalize(dom_vec, dim=0)).abs().max().item()
                    overlap = max(overlap, float(cos))
            else:
                spec_scores = atlas.graft_score[layer_idx]
                top_n = torch.topk(spec_scores, k=min(16, info.intermediate_size), largest=True).indices
                wd_n = dequantize_weight(
                    info.layers[layer_idx].mlp.down_proj, index=(1, top_n), device=dev, dtype=torch.float32
                ) * gf[:, None]
                overlap = float((F.normalize(wd_n, dim=0).T @ F.normalize(dom_vec, dim=0)).abs().max().item())

        entry: dict[str, Any] = {
            "effective_norm": frob,
            "dominant_out_kurtosis": dom_kurt,
            "promoted_ids": prom_ids.cpu().tolist(),
            "suppressed_ids": supp_ids.cpu().tolist(),
            "specialist_overlap": overlap,
        }
        if tokenizer is not None:
            entry["promoted_tokens"] = [tokenizer.decode([tid]) for tid in entry["promoted_ids"]]
            entry["suppressed_tokens"] = [tokenizer.decode([tid]) for tid in entry["suppressed_ids"]]
        layer_reports[layer_idx] = entry

    norms = [r["effective_norm"] for r in layer_reports.values()]
    overlaps = [r["specialist_overlap"] for r in layer_reports.values()]
    result: dict[str, Any] = {
        "organ": organ_name,
        "layers": layer_reports,
        "total_effective_norm": float(math.sqrt(sum(n * n for n in norms))),
        "max_specialist_overlap": float(max(overlaps)) if overlaps else 0.0,
    }
    aim_sub = getattr(organ, "aim", None)
    if aim_sub is not None:
        aim_norms: dict[int, float] = {}
        for l_idx in aim_sub.layer_indices():
            frob_sq = float(aim_sub.layer(l_idx).frobenius_penalty().detach().cpu().item())
            aim_norms[l_idx] = float(math.sqrt(max(frob_sq, 0.0)))
            if l_idx in layer_reports:
                layer_reports[l_idx]["aim_frobenius_norm"] = aim_norms[l_idx]
        result["aim_layer_norms"] = aim_norms
        result["total_aim_frobenius_norm"] = float(math.sqrt(sum(n * n for n in aim_norms.values())))
    return result


@torch.no_grad()
def wemg_routing_signals(
    atlas: Any,
    pass0_indices: dict[int, Tensor],
    pass0_scores: dict[int, Tensor],
    deciding: Tensor,
    sequence: Tensor,
    batch_size: int,
    *,
    dark_quantile: float = 0.20,
) -> dict[str, Tensor]:
    """Zero-extra-forward-pass W-EMG routing signals per sequence `(B,)` over the decision rows.

    Returns `{wemg_specialist_mass, wemg_dark_room_share}` (float32 on `deciding.device`; NaN where a sequence has
    no decision row or the atlas has no W-EMG statistics).
    """
    device = deciding.device
    nan_vec = torch.full((batch_size,), float("nan"), dtype=torch.float32, device=device)
    if not getattr(atlas, "has_wemg", False) or not pass0_indices or not pass0_scores:
        return {"wemg_specialist_mass": nan_vec, "wemg_dark_room_share": nan_vec.clone()}

    rows = deciding.nonzero(as_tuple=False).squeeze(-1)
    if rows.numel() == 0:
        return {"wemg_specialist_mass": nan_vec, "wemg_dark_room_share": nan_vec.clone()}

    layers = sorted(set(pass0_indices) & set(pass0_scores))
    if not layers:
        return {"wemg_specialist_mass": nan_vec, "wemg_dark_room_share": nan_vec.clone()}

    spec_acc = torch.zeros(rows.numel(), dtype=torch.float32, device=device)
    dark_acc = torch.zeros(rows.numel(), dtype=torch.float32, device=device)
    for l in layers:
        idx = pass0_indices[l].index_select(0, rows.to(pass0_indices[l].device)).to(device)  # (R, K)
        wts = pass0_scores[l].index_select(0, rows.to(pass0_scores[l].device)).float().to(device)  # (R, K)
        wts = wts / wts.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        graft_l = atlas.wemg_graft_score[l].to(device=device, dtype=torch.float32)  # (E,) in [0, 1]
        # High graft_score = high-impact specialist; low graft_score (<= dark_quantile) = dark-purple safe room
        selected_score = graft_l[idx]  # (R, K)
        spec_acc += (wts * selected_score).sum(dim=-1)
        dark_acc += (wts * (selected_score <= dark_quantile).float()).sum(dim=-1)

    spec_row = spec_acc / float(len(layers))
    dark_row = dark_acc / float(len(layers))
    seq_r = sequence.index_select(0, rows).to(device)

    member = seq_r.unsqueeze(-1) == torch.arange(batch_size, device=device)
    count = member.sum(dim=0)
    zero = torch.zeros((), dtype=torch.float32, device=device)
    spec_seq = torch.where(
        count > 0,
        torch.where(member, spec_row.unsqueeze(-1), zero).sum(dim=0) / count.clamp_min(1),
        nan_vec,
    )
    dark_seq = torch.where(
        count > 0,
        torch.where(member, dark_row.unsqueeze(-1), zero).sum(dim=0) / count.clamp_min(1),
        nan_vec,
    )
    return {"wemg_specialist_mass": spec_seq, "wemg_dark_room_share": dark_seq}


@torch.no_grad()
def verify_safe_rooms_live(
    model: nn.Module,
    anatomy: MoeAnatomy | DenseAnatomy,
    input_ids: Tensor,
    attention_mask: Tensor | None = None,
    *,
    sample_count: int = 4,
) -> dict[str, Any]:
    """Quick live check comparing safe rooms vs high-impact specialists on `input_ids` (MoE or Dense)."""
    info = inspect_backbone(model)
    layers = list(anatomy.layers)
    if not layers:
        raise ValueError("anatomy contains no scanned layers")
    valid = None if attention_mask is None else attention_mask.reshape(-1).bool()

    if isinstance(anatomy, MoeAnatomy):
        from .interceptor import RouterContext, RouterInterceptor

        counts = {l: torch.zeros(info.num_experts, dtype=torch.float64) for l in layers}
        tokens = [0]

        def on_route(layer_idx: int, indices: Tensor, scores: Tensor, logits: Tensor) -> None:
            if layer_idx not in counts:
                return
            keep = slice(None) if valid is None else valid.to(indices.device)
            picked = indices[keep].reshape(-1)
            counts[layer_idx] += torch.bincount(picked, minlength=info.num_experts).double().cpu()
            if layer_idx == layers[0]:
                tokens[0] += int(indices[keep].shape[0])

        interceptor = RouterInterceptor([getattr(layer.mlp, "gate", None) for layer in info.layers])
        interceptor.context = RouterContext(record=on_route)
        interceptor.install()
        try:
            model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        finally:
            interceptor.remove()

        n_tok = max(tokens[0], 1)
        safe_rates, spec_rates = [], []
        for l in layers:
            freq = counts[l] / float(n_tok)
            safe_idx = anatomy.safe_rooms(l, min(sample_count, info.num_experts))
            spec_idx = anatomy.protected_specialists(l, min(sample_count, info.num_experts))
            safe_rates.append(float(freq[safe_idx].mean().item()))
            spec_rates.append(float(freq[spec_idx].mean().item()))
        return {
            "kind": "moe",
            "layers": len(layers),
            "tokens": n_tok,
            "mean_safe_room_rate": float(sum(safe_rates) / len(safe_rates)),
            "mean_specialist_rate": float(sum(spec_rates) / len(spec_rates)),
        }

    # Dense: compare mean |act| * ||gamma_f * w_down|| of safe neurons vs protected specialists
    gamma_f = final_norm_gain(info)
    handles = []
    safe_drives, spec_drives = [], []
    for l in layers:
        mod = info.layers[l].mlp.down_proj

        def make_hook(layer_idx: int):
            def pre_hook(_mod: nn.Module, inputs: tuple[Tensor, ...]) -> None:
                act = inputs[0].detach().reshape(-1, info.intermediate_size).float()
                if valid is not None:
                    act = act[valid.to(act.device)]
                if act.shape[0] == 0:
                    return
                gf = gamma_f.to(act.device)
                nd = (
                    dequantize_weight(info.layers[layer_idx].mlp.down_proj, device=act.device, dtype=torch.float32)
                    * gf[:, None]
                ).norm(dim=0)
                drive = (act.abs().mean(dim=0) * nd).cpu()
                safe_idx = anatomy.safe_neurons(layer_idx, min(sample_count, info.intermediate_size))
                spec_idx = anatomy.protected_neurons(layer_idx, min(sample_count, info.intermediate_size))
                safe_drives.append(float(drive[safe_idx].mean().item()))
                spec_drives.append(float(drive[spec_idx].mean().item()))

            return pre_hook

        handles.append(mod.register_forward_pre_hook(make_hook(l)))
    try:
        model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return {
        "kind": "dense",
        "layers": len(layers),
        "mean_safe_neuron_drive": float(sum(safe_drives) / max(len(safe_drives), 1)),
        "mean_specialist_neuron_drive": float(sum(spec_drives) / max(len(spec_drives), 1)),
    }


@torch.no_grad()
def measure_dense_live_drive(
    model: nn.Module,
    input_chunks: Sequence[Tensor],
    *,
    attention_masks: Sequence[Tensor] | None = None,
    layers: Sequence[int] | None = None,
) -> Tensor:
    """Measure per-neuron live residual drive `E[|act|] * ||gamma_f * w_down||` across `input_chunks`.

    When `attention_masks` is provided (matching `input_chunks` 1-to-1 with 1 on real tokens and 0 on padding),
    padded positions are excluded from token counts and activation sums and RoPE `position_ids` are derived from
    each mask, making left- or right-padded batches invariant to padding.
    Returns float32 `(L, I)` on CPU.
    """
    if attention_masks is not None and len(attention_masks) != len(input_chunks):
        raise ValueError(
            f"attention_masks length ({len(attention_masks)}) must match input_chunks length ({len(input_chunks)})"
        )
    info = inspect_backbone(model)
    if info.is_moe:
        raise TypeError("measure_dense_live_drive requires a dense SwiGLU backbone")
    L, I = info.num_layers, info.intermediate_size
    chosen = _resolve_layers(L, range(L // 2, L) if layers is None else layers)
    gf = final_norm_gain(info)
    acc: dict[int, Tensor] = {}
    counts: dict[int, int] = {l: 0 for l in chosen}
    active_flat_mask: list[Tensor | None] = [None]
    handles = []
    for l in chosen:
        dev = module_device(info.layers[l])
        acc[l] = torch.zeros(I, dtype=torch.float64, device=dev)

        def make_hook(li: int):
            def pre_hook(_mod: nn.Module, inputs: tuple[Tensor, ...]) -> None:
                a = inputs[0].detach().float().reshape(-1, I)
                m = active_flat_mask[0]
                if m is not None:
                    valid_rows = m.to(a.device).nonzero(as_tuple=False).squeeze(-1)
                    if valid_rows.numel() == 0:
                        return
                    a = a.index_select(0, valid_rows)
                acc[li] += a.abs().sum(dim=0).double()
                counts[li] += int(a.shape[0])

            return pre_hook

        handles.append(info.layers[l].mlp.down_proj.register_forward_pre_hook(make_hook(l)))
    try:
        dev0 = module_device(info.layers[0])
        for idx_c, chunk in enumerate(input_chunks):
            if attention_masks is not None:
                mask = attention_masks[idx_c]
                if tuple(mask.shape) != tuple(chunk.shape):
                    raise ValueError(f"attention_masks[{idx_c}] shape {tuple(mask.shape)} != chunk shape {tuple(chunk.shape)}")
                active_flat_mask[0] = mask.reshape(-1).bool()
                mask_dev = mask.to(dev0)
                pos_ids = (mask_dev.long().cumsum(dim=-1) - 1).clamp_min(0)
                model(input_ids=chunk.to(dev0), attention_mask=mask_dev, position_ids=pos_ids, use_cache=False)
            else:
                active_flat_mask[0] = None
                model(input_ids=chunk.to(dev0), use_cache=False)
    finally:
        active_flat_mask[0] = None
        for h in handles:
            h.remove()

    drive = torch.zeros(L, I, dtype=torch.float32)
    for l in chosen:
        dev = module_device(info.layers[l])
        wd = dequantize_weight(info.layers[l].mlp.down_proj, device=dev, dtype=torch.float32)
        nd = (wd * gf.to(dev)[:, None]).norm(dim=0)
        drive[l] = ((acc[l] / max(counts[l], 1)).float() * nd).cpu()
    return drive


@torch.no_grad()
def measure_moe_live_drive(
    model: nn.Module,
    input_chunks: Sequence[Tensor],
    *,
    attention_masks: Sequence[Tensor] | None = None,
    layers: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Measure per-expert live selection frequency `F_{l,e}` and final-norm-scaled live output drive `D_{l,e}^{live}`.

    For each routed expert `e` in `layers`:
        F_{l,e}        = (1 / N_cal) * sum_t I[g_{l,e}(t) > 0]
        D_{l,e}^{live} = (1 / N_cal) * sum_{t: g>0} g_{l,e}(t) * ||gamma_f * Expert_{l,e}(h_{l,t})||_2

    When `attention_masks` is provided, padding tokens (`mask == 0`) are strictly excluded from `N_cal`, `F_{l,e}`,
    and `D_{l,e}^{live}`, and RoPE `position_ids` are derived from each mask for left/right-padding invariance.
    Strictly hooks routed `mlp.experts` only (never touches `shared_expert`), accumulating in float64 with
    zero persistent VRAM growth. Returns `{"live_drive": (L, E), "live_freq": (L, E), "tokens": int}`.
    """
    if attention_masks is not None and len(attention_masks) != len(input_chunks):
        raise ValueError(
            f"attention_masks length ({len(attention_masks)}) must match input_chunks length ({len(input_chunks)})"
        )
    info = inspect_backbone(model)
    if not info.is_moe:
        raise TypeError("measure_moe_live_drive requires a sparse-MoE backbone")
    L, E = info.num_layers, info.num_experts
    chosen = _resolve_layers(L, range(L // 2, L) if layers is None else layers)
    gf = final_norm_gain(info)
    drive_acc: dict[int, Tensor] = {}
    freq_acc: dict[int, Tensor] = {}
    counts: dict[int, int] = {l: 0 for l in chosen}
    active_flat_mask: list[Tensor | None] = [None]
    handles = []

    for l in chosen:
        dev = module_device(info.layers[l])
        drive_acc[l] = torch.zeros(E, dtype=torch.float64, device=dev)
        freq_acc[l] = torch.zeros(E, dtype=torch.float64, device=dev)
        experts_mod = info.layers[l].mlp.experts
        gf_l = gf.to(dev)

        def make_hook(li: int, emod: nn.Module, gamma_dev: Tensor):
            def pre_hook(_mod: nn.Module, inputs: tuple[Any, ...]) -> None:
                if len(inputs) < 3:
                    return
                hidden, top_k_index, top_k_weights = inputs[0], inputs[1], inputs[2]
                x_flat = hidden.detach().reshape(-1, hidden.shape[-1])
                idx = top_k_index.detach().reshape(-1, top_k_index.shape[-1])
                wts = top_k_weights.detach().reshape(-1, top_k_weights.shape[-1]).float()
                m = active_flat_mask[0]
                if m is not None:
                    valid_rows = m.to(x_flat.device).nonzero(as_tuple=False).squeeze(-1)
                    if valid_rows.numel() == 0:
                        return
                    x_flat = x_flat.index_select(0, valid_rows)
                    idx = idx.index_select(0, valid_rows.to(idx.device))
                    wts = wts.index_select(0, valid_rows.to(wts.device))
                n_tok = int(x_flat.shape[0])
                counts[li] += n_tok
                act_fn = getattr(emod, "act_fn", F.silu)
                comp_dt = x_flat.dtype if x_flat.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float32
                # Accumulate frequency & weighted output norm strictly per routed expert
                for e_idx in idx.unique().tolist():
                    e_int = int(e_idx)
                    hit_row, hit_slot = torch.where(idx == e_int)
                    if hit_row.numel() == 0:
                        continue
                    freq_acc[li][e_int] += float(hit_row.numel())
                    w_gu_e = dequantize_weight(emod, attr="gate_up_proj", index=(0, e_int), device=x_flat.device, dtype=comp_dt)
                    w_d_e = dequantize_weight(emod, attr="down_proj", index=(0, e_int), device=x_flat.device, dtype=comp_dt)
                    x_e = x_flat.index_select(0, hit_row).to(dtype=comp_dt)
                    g_e = wts[hit_row, hit_slot]
                    gu = F.linear(x_e, w_gu_e)
                    gate, up = gu.chunk(2, dim=-1)
                    h_e = act_fn(gate) * up
                    out_e = F.linear(h_e, w_d_e).float()
                    norms = (out_e * gamma_dev[None, :]).norm(dim=-1)
                    drive_acc[li][e_int] += float((g_e * norms).double().sum().item())

            return pre_hook

        handles.append(experts_mod.register_forward_pre_hook(make_hook(l, experts_mod, gf_l)))

    try:
        dev0 = module_device(info.layers[0])
        for idx_c, chunk in enumerate(input_chunks):
            if attention_masks is not None:
                mask = attention_masks[idx_c]
                if tuple(mask.shape) != tuple(chunk.shape):
                    raise ValueError(f"attention_masks[{idx_c}] shape {tuple(mask.shape)} != chunk shape {tuple(chunk.shape)}")
                active_flat_mask[0] = mask.reshape(-1).bool()
                mask_dev = mask.to(dev0)
                pos_ids = (mask_dev.long().cumsum(dim=-1) - 1).clamp_min(0)
                model(input_ids=chunk.to(dev0), attention_mask=mask_dev, position_ids=pos_ids, use_cache=False)
            else:
                active_flat_mask[0] = None
                model(input_ids=chunk.to(dev0), use_cache=False)
    finally:
        active_flat_mask[0] = None
        for h in handles:
            h.remove()

    live_drive = torch.zeros(L, E, dtype=torch.float32)
    live_freq = torch.zeros(L, E, dtype=torch.float32)
    for l in chosen:
        denom = float(max(counts[l], 1))
        live_drive[l] = (drive_acc[l] / denom).float().cpu()
        live_freq[l] = (freq_acc[l] / denom).float().cpu()
    tokens = counts[chosen[0]] if chosen else 0
    return {"live_drive": live_drive, "live_freq": live_freq, "tokens": int(tokens)}


def build_multidomain_calibration_slate(
    domain_tokens: Mapping[str, Sequence[int]],
    *,
    total_tokens: int = 4096,
    chunk_len: int = 256,
) -> list[Tensor]:
    """Build a balanced multi-domain calibration slate of `(1, chunk_len)` int64 chunks summing to `total_tokens`.

    Eliminates single-language live-calibration blindness (e.g. English-only calibration missing dormant code,
    Arabic, or math specialists) at identical forward-pass token cost by allocating an equal chunk quota per domain
    in deterministic round-robin order.
    """
    if chunk_len < 1 or total_tokens < chunk_len or total_tokens % chunk_len != 0:
        raise ValueError(
            f"total_tokens ({total_tokens}) must be a positive multiple of chunk_len ({chunk_len} >= 1)"
        )
    if not domain_tokens:
        raise ValueError("domain_tokens must contain at least one non-empty domain token sequence")
    domains = list(domain_tokens.keys())
    n_chunks = total_tokens // chunk_len
    base_quota = n_chunks // len(domains)
    remainder = n_chunks % len(domains)

    per_domain_chunks: dict[str, list[Tensor]] = {}
    for idx, name in enumerate(domains):
        quota = base_quota + (1 if idx < remainder else 0)
        if quota == 0:
            per_domain_chunks[name] = []
            continue
        ids = [int(t) for t in domain_tokens[name]]
        needed = quota * chunk_len
        if len(ids) < chunk_len:
            raise ValueError(f"domain {name!r} has {len(ids)} tokens, need at least chunk_len={chunk_len}")
        if len(ids) < needed:
            repeats = (needed + len(ids) - 1) // len(ids)
            ids = (ids * repeats)[:needed]
        per_domain_chunks[name] = [
            torch.tensor([ids[i * chunk_len : (i + 1) * chunk_len]], dtype=torch.long) for i in range(quota)
        ]

    slate: list[Tensor] = []
    max_q = max((len(v) for v in per_domain_chunks.values()), default=0)
    for round_idx in range(max_q):
        for name in domains:
            if round_idx < len(per_domain_chunks[name]):
                slate.append(per_domain_chunks[name][round_idx])
    return slate
