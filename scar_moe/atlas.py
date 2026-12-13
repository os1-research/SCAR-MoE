"""Expert atlas: Stage-I routing statistics, W-EMG zero-inference anatomy, and domain core-carving masks."""

from __future__ import annotations

import json
import warnings
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

from .backbone import attached_adapter, inspect_backbone
from .config import default_zone
from .interceptor import RouterContext, RouterInterceptor
from .wemg import DenseAnatomy, MoeAnatomy, normalized_rank

ATLAS_PREFIX = "atlas."
_WEMG_BUFFERS = (
    "wemg_router_kurtosis",
    "wemg_vocab_topk_rate",
    "wemg_expert_energy",
    "wemg_out_kurtosis",
    "wemg_graft_score",
    "wemg_scanned",
    "wemg_live_drive",
    "wemg_live_freq",
    "wemg_live_scanned",
)
_STATISTICS = (
    "freq",
    "log_ratio",
    "dormant",
    "token_count",
    "router_entropy",
    "usage_gini",
    "redundancy",
    *_WEMG_BUFFERS,
)
_SHARED_STATISTICS = ("dormant", "router_entropy", "usage_gini", "redundancy", *_WEMG_BUFFERS)  # no domain dim
_MASKS = ("alpha_lower", "delta_lower", "alpha", "delta_mask")  # one row per domain


class ExpertAtlas(nn.Module):
    """Routing statistics, optional W-EMG weight-space anatomy, and per-domain logit masks.

    Buffers: `freq (C, L, E)`, `log_ratio (C, L, E)`, `dormant (L, E)`, diagnostics, and optional W-EMG buffers
    (`wemg_*`). The mask of domain `c` at layer `l` is `alpha[c, l] * log_ratio[c, l] + delta[c, l]` (zero at
    init). Only the rows of layers `>= l_start` are parameters (`alpha (C, L - l_start)`,
    `delta_mask (C, L - l_start, E)`); the rows below the zone are calibration buffers (`alpha_lower`,
    `delta_lower`) so that nothing trainable acts on the trunk (A5).
    """

    def __init__(self, domains: Sequence[str], num_layers: int, num_experts: int, top_k: int, l_start: int) -> None:
        super().__init__()
        if not 0 <= l_start <= num_layers:
            raise ValueError(f"l_start={l_start} is outside [0, {num_layers}]")
        self.domains = list(domains)
        self.num_layers, self.num_experts, self.top_k, self.l_start = num_layers, num_experts, top_k, l_start
        c, upper = len(self.domains), num_layers - l_start
        self.register_buffer("freq", torch.full((c, num_layers, num_experts), top_k / num_experts))
        self.register_buffer("log_ratio", torch.zeros(c, num_layers, num_experts))
        self.register_buffer("dormant", torch.zeros(num_layers, num_experts, dtype=torch.bool))
        self.register_buffer("token_count", torch.zeros(c, dtype=torch.int64))
        self.register_buffer("router_entropy", torch.zeros(num_layers))
        self.register_buffer("usage_gini", torch.zeros(num_layers))
        self.register_buffer("redundancy", torch.zeros(num_layers, num_experts))
        self.register_buffer("wemg_router_kurtosis", torch.zeros(num_layers, num_experts), persistent=False)
        self.register_buffer("wemg_vocab_topk_rate", torch.zeros(num_layers, num_experts), persistent=False)
        self.register_buffer("wemg_expert_energy", torch.zeros(num_layers, num_experts), persistent=False)
        self.register_buffer("wemg_out_kurtosis", torch.zeros(num_layers, num_experts), persistent=False)
        self.register_buffer("wemg_graft_score", torch.full((num_layers, num_experts), 0.5), persistent=False)
        self.register_buffer("wemg_scanned", torch.tensor(False, dtype=torch.bool), persistent=False)
        self.register_buffer("wemg_live_drive", torch.zeros(num_layers, num_experts), persistent=False)
        self.register_buffer("wemg_live_freq", torch.zeros(num_layers, num_experts), persistent=False)
        self.register_buffer("wemg_live_scanned", torch.tensor(False, dtype=torch.bool), persistent=False)
        self.register_buffer("alpha_lower", torch.zeros(c, l_start))
        self.register_buffer("delta_lower", torch.zeros(c, l_start, num_experts))
        self.alpha = nn.Parameter(torch.zeros(c, upper))
        self.delta_mask = nn.Parameter(torch.zeros(c, upper, num_experts))

    @property
    def has_statistics(self) -> bool:
        return bool(self.token_count.sum() > 0)

    @property
    def has_wemg(self) -> bool:
        return bool(self.wemg_scanned.item())

    @property
    def has_live_drive(self) -> bool:
        return bool(self.wemg_live_scanned.item())

    def mask(self, layer: int) -> Tensor:
        """Per-domain logit masks of one layer, `(C, E)` float32 (trainable only for `layer >= l_start`)."""
        if layer < self.l_start:
            return self.alpha_lower[:, layer, None] * self.log_ratio[:, layer] + self.delta_lower[:, layer]
        upper = layer - self.l_start
        return self.alpha[:, upper, None] * self.log_ratio[:, layer] + self.delta_mask[:, upper]

    @torch.no_grad()
    def set_lower_masks(self, alpha: float | Tensor | None = None, delta: Tensor | None = None) -> None:
        """Calibrate the (non-trainable) masks of the layers below the zone, used in explicit-domain modes."""
        if alpha is not None:
            self.alpha_lower.copy_(torch.as_tensor(alpha, dtype=self.alpha_lower.dtype).expand_as(self.alpha_lower))
        if delta is not None:
            self.delta_lower.copy_(delta.to(self.delta_lower))

    @torch.no_grad()
    def set_wemg(self, anatomy: MoeAnatomy) -> None:
        """Store zero-inference W-EMG expert anatomy on this atlas (safe dark-purple grafting scores)."""
        expected = (self.num_layers, self.num_experts)
        if tuple(anatomy.graft_score.shape) != expected:
            raise ValueError(f"W-EMG anatomy has shape {tuple(anatomy.graft_score.shape)}, expected {expected}")
        self.wemg_router_kurtosis.copy_(anatomy.router_kurtosis.to(self.wemg_router_kurtosis))
        self.wemg_vocab_topk_rate.copy_(anatomy.vocab_topk_rate.to(self.wemg_vocab_topk_rate))
        self.wemg_expert_energy.copy_(anatomy.expert_energy.to(self.wemg_expert_energy))
        self.wemg_out_kurtosis.copy_(anatomy.expert_out_kurtosis.to(self.wemg_out_kurtosis))
        self.wemg_graft_score.copy_(anatomy.graft_score.to(self.wemg_graft_score))
        self.wemg_scanned.fill_(True)
        if not self.has_statistics:
            # Without live corpus statistics, mark the bottom 10% safest rooms per layer as dormant.
            self.dormant.copy_(self.wemg_graft_score <= 0.10)

    @torch.no_grad()
    def set_live_drive(self, live_drive: Tensor, live_freq: Tensor | None = None) -> None:
        """Store 3-second MoE live output drive `D_{l,e}^{live}` and selection frequency `F_{l,e}` ."""
        expected = (self.num_layers, self.num_experts)
        if tuple(live_drive.shape) != expected:
            raise ValueError(f"live_drive has shape {tuple(live_drive.shape)}, expected {expected}")
        self.wemg_live_drive.copy_(live_drive.to(self.wemg_live_drive))
        if live_freq is not None:
            if tuple(live_freq.shape) != expected:
                raise ValueError(f"live_freq has shape {tuple(live_freq.shape)}, expected {expected}")
            self.wemg_live_freq.copy_(live_freq.to(self.wemg_live_freq))
        else:
            self.wemg_live_freq.copy_(live_drive.to(self.wemg_live_freq))
        self.wemg_live_scanned.fill_(True)

    def usage_order(self, layer: int) -> list[int]:
        """Experts of `layer` from least to most used (`max_c F`, ties broken by index)."""
        usage = self.freq[:, layer].max(dim=0).values
        return torch.sort(usage, stable=True).indices.tolist()

    def graft_order(
        self,
        layer: int,
        *,
        l_safe_min: int | None = None,
        warn_if_static: bool = False,
        veto_quantile: float | None = 0.75,
    ) -> list[int]:
        """Routed experts `0..E-1` of `layer` ordered from safest grafting room to sharpest specialist.

        Never includes `shared_expert` (only indexes routed experts `0..E-1`).
        - Hybrid Live + W-EMG with Hard Specialist Veto (`has_live_drive` & `has_wemg`):
            With `veto_quantile` in `(0, 1]` (default `0.75`), uses disjunctive Noisy-OR static sharpness
            `K_or = rank(1 - (1 - r_rk) * (1 - r_ok))` and elevates any room whose static specialist peak
            `max(r_rk, r_ok, r_graft)` or live drive rank reaches `veto_quantile` into a protected barrier tier
            so single-domain calibration never overwrites dormant code/multilingual specialists.
            Pass `veto_quantile=None` for legacy linear rank fusion (`0.60*r_drive + 0.15*r_freq + 0.25*K_static`).
        - Live drive only (`has_live_drive`): `0.80 * rank(D_live) + 0.20 * rank(F_live)`
        - Empirical Stage-I `freq` + W-EMG (`has_statistics` & `has_wemg`): fused `rank(max_c F) + rank(graft_score)`
        - W-EMG static only (`has_wemg`): `wemg_graft_score` ascending (emits warning if `warn_if_static=True`)
        - Empirical only: exact `usage_order(layer)` (legacy compatibility).
        """
        if l_safe_min is not None and layer < l_safe_min:
            raise ValueError(
                f"layer {layer} is below l_safe_min={l_safe_min}: early lexical/scaffolding layers must not be grafted"
            )
        if veto_quantile is not None and not 0.0 < float(veto_quantile) <= 1.0:
            raise ValueError(f"veto_quantile must be None or in (0, 1], got {veto_quantile!r}")
        if self.has_live_drive:
            dev = self.wemg_live_drive.device
            r_drive = normalized_rank(self.wemg_live_drive[layer].float())
            r_freq = normalized_rank(self.wemg_live_freq[layer].float().to(dev))
            if self.has_wemg:
                r_rk = normalized_rank(self.wemg_router_kurtosis[layer].float().to(dev))
                r_ok = normalized_rank(self.wemg_out_kurtosis[layer].float().to(dev))
                if veto_quantile is None:
                    k_static = normalized_rank(0.5 * r_rk + 0.5 * r_ok)
                    s_moe = 0.60 * r_drive + 0.15 * r_freq + 0.25 * k_static
                else:
                    r_gs = normalized_rank(self.wemg_graft_score[layer].float().to(dev))
                    k_or = normalized_rank(1.0 - (1.0 - r_rk) * (1.0 - r_ok))
                    k_peak = torch.maximum(torch.maximum(r_rk, r_ok), r_gs)
                    s_base = 0.60 * r_drive + 0.15 * r_freq + 0.25 * k_or
                    protected = (torch.maximum(r_drive, k_peak) >= float(veto_quantile)).float()
                    s_moe = s_base + protected * (1.0 + s_base)
                return torch.sort(s_moe, stable=True).indices.tolist()
            return torch.sort(0.80 * r_drive + 0.20 * r_freq, stable=True).indices.tolist()
        if self.has_wemg and self.has_statistics:
            emp = normalized_rank(self.freq[:, layer].max(dim=0).values.float())
            static = normalized_rank(self.wemg_graft_score[layer].float().to(emp.device))
            return torch.sort(emp + static, stable=True).indices.tolist()
        if self.has_wemg:
            if warn_if_static:
                warnings.warn(
                    f"MoEAtlas.graft_order(layer={layer}) called without live drive statistics; "
                    "run measure_moe_live_drive() and atlas.set_live_drive() for 1.0 hybrid safety.",
                    UserWarning,
                    stacklevel=2,
                )
            return torch.sort(self.wemg_graft_score[layer], stable=True).indices.tolist()
        return self.usage_order(layer)

    @staticmethod
    def compute_log_ratio(freq: Tensor, delta: float, observed: Tensor | None = None) -> Tensor:
        """`log((F[c] + delta) / (mean_{c' != c} F[c'] + delta))` over the observed domains; 0 elsewhere."""
        c = freq.shape[0]
        observed = torch.ones(c, dtype=torch.bool) if observed is None else observed.bool().cpu()
        out = torch.zeros_like(freq)
        index = observed.nonzero().squeeze(-1).to(freq.device)
        if index.numel() < 2:
            return out
        seen = freq.index_select(0, index)
        others = (seen.sum(dim=0, keepdim=True) - seen) / (index.numel() - 1)
        return out.index_copy(0, index, torch.log((seen + delta) / (others + delta)))

    @torch.no_grad()
    def set_statistics(
        self,
        freq: Tensor,
        token_count: Tensor,
        *,
        delta: float,
        eps_dormant: float,
        router_entropy: Tensor | None = None,
        usage_gini: Tensor | None = None,
    ) -> None:
        if freq.shape != self.freq.shape:
            raise ValueError(f"freq has shape {tuple(freq.shape)}, expected {tuple(self.freq.shape)}")
        freq = freq.to(self.freq)
        observed = (token_count > 0).to(freq.device)
        if observed.any() and not observed.all():
            # Domains without calibration data stay neutral instead of looking "unused".
            freq = torch.where(observed[:, None, None], freq, freq[observed].mean(dim=0))
        self.freq.copy_(freq)
        self.token_count.copy_(token_count.to(self.token_count))
        self.log_ratio.copy_(self.compute_log_ratio(freq, delta, observed))
        self.dormant.copy_(freq.max(dim=0).values < eps_dormant * self.top_k / self.num_experts)
        if router_entropy is not None:
            self.router_entropy.copy_(router_entropy.to(self.router_entropy))
        if usage_gini is not None:
            self.usage_gini.copy_(usage_gini.to(self.usage_gini))

    def wemg_state_dict(self) -> dict[str, Tensor]:
        """Non-persistent W-EMG / live-drive anatomy tensors (empty when neither has been scanned)."""
        if not (self.has_wemg or self.has_live_drive):
            return {}
        return {name: getattr(self, name).detach().cpu().contiguous() for name in _WEMG_BUFFERS}

    @torch.no_grad()
    def load_wemg_state_dict(self, tensors: dict[str, Tensor]) -> None:
        """Restore W-EMG anatomy tensors saved alongside an atlas or adapter package."""
        for name in _WEMG_BUFFERS:
            if name in tensors:
                getattr(self, name).copy_(tensors[name].to(getattr(self, name)))

    @torch.no_grad()
    def copy_from(self, other: ExpertAtlas, masks: bool = True) -> None:
        """Adopt the statistics of `other`; with `masks`, also its mask values if both share the same `l_start`.

        Domains are matched by name: `other` may know only some of this atlas's domains, in any order (a measured
        atlas attached to an adapter that has a further domain such as `"causal"`). A domain `other` has no row
        for ends up without statistics, exactly as `set_statistics` leaves a domain without tokens: neutral usage
        (the mean of the measured domains), a zero log-ratio, zero tokens. Its mask values are not touched, so its
        effective mask `alpha * log_ratio + delta` stays zero unless a delta was set for it.
        """
        unknown = [domain for domain in other.domains if domain not in self.domains]
        if tuple(other.freq.shape[1:]) != tuple(self.freq.shape[1:]) or unknown:
            raise ValueError(
                f"atlas (domains={other.domains}, shape={tuple(other.freq.shape)}) does not match "
                f"(domains={self.domains}, shape={tuple(self.freq.shape)}): its statistics need the same layers "
                "and experts, and only domains this atlas knows"
            )
        with_masks = masks and other.l_start == self.l_start
        if list(other.domains) == self.domains:
            names = (*tuple(self.state_dict()), *_WEMG_BUFFERS) if with_masks else _STATISTICS
            for name in names:
                getattr(self, name).copy_(getattr(other, name).to(getattr(self, name)))
            return
        rows = torch.tensor([self.domains.index(domain) for domain in other.domains], device=self.freq.device)
        measured = (other.token_count > 0).to(other.freq.device)
        neutral = other.freq[measured].mean(dim=0) if bool(measured.any()) else other.freq.mean(dim=0)
        self.freq.copy_(neutral.to(self.freq).expand_as(self.freq))
        self.freq.index_copy_(0, rows, other.freq.to(self.freq))
        self.log_ratio.zero_().index_copy_(0, rows, other.log_ratio.to(self.log_ratio))
        self.token_count.zero_().index_copy_(0, rows, other.token_count.to(self.token_count))
        for name in _SHARED_STATISTICS:
            getattr(self, name).copy_(getattr(other, name).to(getattr(self, name)))
        if with_masks:
            for name in _MASKS:
                getattr(self, name).index_copy_(0, rows, getattr(other, name).to(getattr(self, name)))

    # ------------------------------------------------------------------ standalone Stage-I export
    def save_file(self, path: str | Path) -> None:
        tensors = {ATLAS_PREFIX + k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        for k, v in self.wemg_state_dict().items():
            tensors[ATLAS_PREFIX + k] = v
        metadata = {
            "format": "scar-moe",
            "component": "expert_atlas",
            "domains": json.dumps(self.domains),
            "top_k": str(self.top_k),
        }
        save_file(tensors, str(path), metadata=metadata)

    @classmethod
    def from_file(cls, path: str | Path, domains: Sequence[str] | None = None, top_k: int | None = None) -> ExpertAtlas:
        with safe_open(str(path), framework="pt") as handle:
            metadata = handle.metadata() or {}
        tensors = {k[len(ATLAS_PREFIX) :]: v for k, v in load_file(str(path)).items() if k.startswith(ATLAS_PREFIX)}
        if "freq" not in tensors or "alpha_lower" not in tensors:
            raise ValueError(f"{path} does not contain an expert atlas")
        domains = list(domains) if domains is not None else json.loads(metadata.get("domains", "null"))
        top_k = top_k if top_k is not None else int(metadata.get("top_k", 0))
        c, num_layers, num_experts = tensors["freq"].shape
        if not domains or len(domains) != c or top_k < 1:
            raise ValueError(f"{path}: domain names / top_k are missing or inconsistent; pass them explicitly")
        atlas = cls(domains, num_layers, num_experts, top_k, l_start=tensors["alpha_lower"].shape[1])
        wemg = {key: tensors.pop(key) for key in _WEMG_BUFFERS if key in tensors}
        atlas.load_state_dict(tensors, strict=True)
        if wemg:
            atlas.load_wemg_state_dict(wemg)
        return atlas


OPTIONAL_ATLAS_BUFFERS: tuple[str, ...] = tuple(ATLAS_PREFIX + key for key in _WEMG_BUFFERS)
MoEAtlas = ExpertAtlas


class DenseAtlas(nn.Module):
    """W-EMG weight-space neuron anatomy for dense SwiGLU backbones (`Qwen3_5`, `Qwen2`, `Llama`).

    Stores per-neuron `(L, I)` importance metrics (`two_gate`, `sphere_gate`, `out_kurtosis`, `graft_score`) and
    ranks late-layer neurons from safest Dark-Purple Grafting Room (`0.0`) to sharpest specialist (`1.0`).
    """

    def __init__(self, num_layers: int, intermediate_size: int, l_start: int) -> None:
        super().__init__()
        if not 0 <= l_start <= num_layers:
            raise ValueError(f"l_start={l_start} is outside [0, {num_layers}]")
        self.num_layers, self.intermediate_size, self.l_start = num_layers, intermediate_size, l_start
        self.register_buffer("two_gate", torch.zeros(num_layers, intermediate_size))
        self.register_buffer("sphere_gate", torch.zeros(num_layers, intermediate_size))
        self.register_buffer("out_kurtosis", torch.zeros(num_layers, intermediate_size))
        self.register_buffer("live_drive", torch.zeros(num_layers, intermediate_size))
        self.register_buffer("graft_score", torch.full((num_layers, intermediate_size), 0.5))
        self.register_buffer("wemg_scanned", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("live_scanned", torch.tensor(False, dtype=torch.bool))

    @property
    def has_statistics(self) -> bool:
        return bool(self.live_scanned.item())

    @property
    def has_wemg(self) -> bool:
        return bool(self.wemg_scanned.item()) or bool(self.live_scanned.item())

    @torch.no_grad()
    def set_wemg(self, anatomy: DenseAnatomy) -> None:
        expected = (self.num_layers, self.intermediate_size)
        if tuple(anatomy.graft_score.shape) != expected:
            raise ValueError(f"W-EMG dense anatomy has shape {tuple(anatomy.graft_score.shape)}, expected {expected}")
        self.two_gate.copy_(anatomy.two_gate.to(self.two_gate))
        self.sphere_gate.copy_(anatomy.sphere_gate.to(self.sphere_gate))
        self.out_kurtosis.copy_(anatomy.out_kurtosis.to(self.out_kurtosis))
        self.graft_score.copy_(anatomy.graft_score.to(self.graft_score))
        self.wemg_scanned.fill_(True)

    @torch.no_grad()
    def set_live_drive(self, live_drive: Tensor) -> None:
        """Store 1-second calibration `live_drive (L, I) = E[|act|] * ||gamma_f * w_down||` to fuse with W-EMG."""
        expected = (self.num_layers, self.intermediate_size)
        if tuple(live_drive.shape) != expected:
            raise ValueError(f"live_drive has shape {tuple(live_drive.shape)}, expected {expected}")
        self.live_drive.copy_(live_drive.to(self.live_drive))
        self.live_scanned.fill_(True)

    @torch.no_grad()
    def copy_from(self, other: DenseAtlas, masks: bool = True) -> None:
        if tuple(other.graft_score.shape) != tuple(self.graft_score.shape):
            raise ValueError(
                f"dense atlas shape {tuple(other.graft_score.shape)} does not match {tuple(self.graft_score.shape)}"
            )
        for name in self.state_dict():
            getattr(self, name).copy_(getattr(other, name).to(getattr(self, name)))

    def graft_order(self, layer: int, *, veto_quantile: float | None = 0.80) -> list[int]:
        """Neurons of `layer` ordered from safest grafting room to sharpest specialist.

        Fuses live residual drive (75%, catching massive-activation backbone/sink neurons) with W-EMG output
        kurtosis (25%, protecting rare vocabulary specialists), plus an optional hard specialist veto barrier
        (`veto_quantile=0.80`; pass `None` for legacy linear rank fusion).
        """
        if veto_quantile is not None and not 0.0 < float(veto_quantile) <= 1.0:
            raise ValueError(f"veto_quantile must be None or in (0, 1], got {veto_quantile!r}")
        if bool(self.live_scanned.item()) and bool(self.wemg_scanned.item()):
            r_ld = normalized_rank(self.live_drive[layer].float())
            r_ok = normalized_rank(self.out_kurtosis[layer].float())
            s_base = 0.75 * r_ld + 0.25 * r_ok
            if veto_quantile is None:
                fused = s_base
            else:
                r_gs = normalized_rank(self.graft_score[layer].float())
                k_peak = torch.maximum(r_ok, r_gs)
                protected = (torch.maximum(r_ld, k_peak) >= float(veto_quantile)).float()
                fused = s_base + protected * (1.0 + s_base)
            return torch.sort(fused, stable=True).indices.tolist()
        if bool(self.live_scanned.item()):
            return torch.sort(self.live_drive[layer], stable=True).indices.tolist()
        return torch.sort(self.graft_score[layer], stable=True).indices.tolist()

    def save_file(self, path: str | Path) -> None:
        tensors = {ATLAS_PREFIX + k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        metadata = {
            "format": "scar-moe",
            "component": "dense_atlas",
            "l_start": str(self.l_start),
        }
        save_file(tensors, str(path), metadata=metadata)

    @classmethod
    def from_file(cls, path: str | Path) -> DenseAtlas:
        with safe_open(str(path), framework="pt") as handle:
            metadata = handle.metadata() or {}
        tensors = {k[len(ATLAS_PREFIX) :]: v for k, v in load_file(str(path)).items() if k.startswith(ATLAS_PREFIX)}
        if "graft_score" not in tensors or "two_gate" not in tensors:
            raise ValueError(f"{path} does not contain a dense W-EMG atlas")
        num_layers, intermediate_size = tensors["graft_score"].shape
        l_start = int(metadata.get("l_start", default_zone(num_layers)[0]))
        atlas = cls(num_layers, intermediate_size, l_start=l_start)
        atlas.load_state_dict(tensors, strict=True)
        return atlas


def _gini(usage: Tensor) -> Tensor:
    """Gini coefficient along the last dimension (0 = perfectly balanced usage)."""
    ordered = torch.sort(usage.double(), dim=-1).values
    n = ordered.shape[-1]
    total = ordered.sum(dim=-1).clamp_min(1e-12)
    rank = torch.arange(1, n + 1, dtype=torch.float64)
    return ((2.0 * (ordered * rank).sum(dim=-1)) / (n * total) - (n + 1.0) / n).float()


class AtlasBuilder:
    """atlas cartography: forward-only routing cartography over domain shards.

    `record(domain, input_ids, attention_mask)` runs the frozen model and counts top-k expert selections per layer;
    `finalize()` returns an `ExpertAtlas`. If a SCAR-MoE adapter is attached, recording runs in `off` mode so the
    statistics always describe the base routing.
    """

    def __init__(
        self,
        model: nn.Module,
        domains: Sequence[str],
        *,
        l_start: int | None = None,
        delta: float = 1e-3,
        eps_dormant: float = 0.1,
    ) -> None:
        self.model = model
        self.info = inspect_backbone(model)
        if not self.info.is_moe:
            raise TypeError("AtlasBuilder records MoE router selections; use `scar_moe.wemg.scan_dense_anatomy` on dense models")
        self.domains = list(domains)
        if not self.domains or len(set(self.domains)) != len(self.domains):
            raise ValueError(f"domains must be a non-empty list of distinct names, got {self.domains}")
        self.l_start = default_zone(self.info.num_layers)[0] if l_start is None else l_start
        self.delta, self.eps_dormant = delta, eps_dormant
        c, layers, experts = len(self.domains), self.info.num_layers, self.info.num_experts
        self.counts = torch.zeros(c, layers, experts, dtype=torch.float64)
        self.tokens = torch.zeros(c, dtype=torch.int64)
        self.entropy_sum = torch.zeros(layers, dtype=torch.float64)
        self.redundancy = torch.zeros(layers, experts)

    def _base_routing(self):
        adapter = attached_adapter(self.model)
        return adapter.session(mode="off") if adapter is not None else nullcontext()

    @torch.no_grad()
    def record(self, domain: str, input_ids: Tensor, attention_mask: Tensor | None = None, **forward_kwargs) -> None:
        """Accumulate routing statistics of one batch of `domain` text (padding excluded via `attention_mask`)."""
        c = self.domains.index(domain)
        valid = None if attention_mask is None else attention_mask.reshape(-1).bool()
        num_experts = self.info.num_experts

        def on_route(layer_idx: int, indices: Tensor, scores: Tensor, logits: Tensor) -> None:
            keep = slice(None) if valid is None else valid.to(indices.device)
            picked = indices[keep].reshape(-1)
            self.counts[c, layer_idx] += torch.bincount(picked, minlength=num_experts).double().cpu()
            log_p = F.log_softmax(logits[keep].float(), dim=-1)
            self.entropy_sum[layer_idx] += -(log_p.exp() * log_p).sum().double().cpu()

        interceptor = RouterInterceptor([layer.mlp.gate for layer in self.info.layers])
        interceptor.context = RouterContext(record=on_route)
        interceptor.install()
        try:
            with self._base_routing():
                self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, **forward_kwargs)
        finally:
            interceptor.remove()
        self.tokens[c] += input_ids.numel() if valid is None else int(valid.sum())

    @torch.no_grad()
    def probe_redundancy(
        self, input_ids: Tensor, attention_mask: Tensor | None = None, max_tokens: int = 64
    ) -> dict[int, Tensor]:
        """Optional functional-redundancy probe: per layer, the `(E, E)` mean cosine similarity of expert outputs.

        The largest off-diagonal similarity of every expert is kept and stored in the atlas (`redundancy (L, E)`).
        """
        inputs: dict[int, Tensor] = {}
        handles = []
        for index, layer in enumerate(self.info.layers):

            def capture(module, args, output, index=index):
                rows = args[0].detach()
                if attention_mask is not None:
                    rows = rows[attention_mask.reshape(-1).bool().to(rows.device)]
                inputs[index] = rows[:max_tokens]

            handles.append(layer.mlp.experts.register_forward_hook(capture))
        try:
            with self._base_routing():
                self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        matrices: dict[int, Tensor] = {}
        for index, layer in enumerate(self.info.layers):
            rows = inputs[index]
            if rows.shape[0] == 0:
                continue
            ones = torch.ones(rows.shape[0], 1, dtype=rows.dtype, device=rows.device)
            outputs = []
            for expert in range(self.info.num_experts):
                choice = torch.full((rows.shape[0], 1), expert, dtype=torch.long, device=rows.device)
                outputs.append(layer.mlp.experts.forward(rows, choice, ones).float())
            unit = F.normalize(torch.stack(outputs, dim=1), dim=-1)  # (n, E, d)
            similarity = torch.einsum("ned,nfd->ef", unit, unit) / rows.shape[0]
            matrices[index] = similarity.cpu()
            off_diagonal = similarity - 2.0 * torch.eye(similarity.shape[0], device=similarity.device)
            self.redundancy[index] = off_diagonal.max(dim=-1).values.cpu()
        return matrices

    def finalize(self, eps_red: float | None = None) -> ExpertAtlas:
        """Build the atlas. With `eps_red`, experts whose probed redundancy exceeds `1 - eps_red` are also dormant."""
        if int(self.tokens.sum()) == 0:
            raise RuntimeError("no routing statistics recorded; call `record()` first")
        tokens = self.tokens.clamp_min(1).double()
        freq = (self.counts / tokens[:, None, None]).float()
        entropy = (self.entropy_sum / float(self.tokens.sum())).float()
        atlas = ExpertAtlas(self.domains, self.info.num_layers, self.info.num_experts, self.info.top_k, self.l_start)
        atlas.set_statistics(
            freq,
            self.tokens,
            delta=self.delta,
            eps_dormant=self.eps_dormant,
            router_entropy=entropy,
            usage_gini=_gini(self.counts.sum(dim=0)),
        )
        atlas.redundancy.copy_(self.redundancy)
        if eps_red is not None:
            atlas.dormant |= self.redundancy > 1.0 - eps_red
        return atlas
