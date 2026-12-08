"""atlas cartography: zero-training cartography of expert usage .

Routing statistics need every layer, so this stage always runs the full forward: the core `AtlasBuilder` drives
the model itself, in mode `off`, and a cached trunk state cannot replace it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from ..atlas import ExpertAtlas
from ..data.batching import Encode, iter_batches
from .common import write_json
from .runner import input_device

if TYPE_CHECKING:
    from ..model import ScarMoE

ATLAS_FILE = "expert_atlas.safetensors"
REPORT_FILE = "atlas_report.json"


def build_atlas(
    scar: ScarMoE,
    encode: Encode,
    domain_texts: Mapping[str, Sequence[str]],
    max_len: int = 256,
    batch_size: int = 8,
    device: torch.device | str | None = None,
    *,
    pad_id: int | None = None,
    redundancy_tokens: int = 0,
    eps_red: float | None = None,
) -> ExpertAtlas:
    """Record base routing over calibration texts per domain and derive the expert atlas.

    `domain_texts` maps domain names of `scar.config.domains` to texts; domains without texts stay neutral.
    `redundancy_tokens > 0` also runs the functional-redundancy probe on that many tokens of the first batch (it
    evaluates every expert of every layer once), and `eps_red` then marks experts as dormant whose output is
    within `1 - eps_red` cosine similarity of another expert's. The atlas is returned, not installed: call
    `scar.set_atlas(atlas)`, or attach a new adapter with it so that organ experts are allocated from its ranking.
    """
    builder = scar.atlas_builder()
    unknown = sorted(set(domain_texts) - set(builder.domains))
    if unknown:
        raise ValueError(f"texts for unknown domains {unknown}; the adapter knows {builder.domains}")
    device = input_device(scar.model) if device is None else torch.device(device)
    if pad_id is None:
        pad_id = getattr(getattr(scar.model, "config", None), "pad_token_id", None) or 0
    probed = redundancy_tokens <= 0
    for domain, texts in domain_texts.items():
        for batch in iter_batches(texts, encode, batch_size, max_len, pad_id):
            ids, mask = batch["input_ids"].to(device), batch["attention_mask"].to(device)
            builder.record(domain, ids, mask)
            if not probed:
                builder.probe_redundancy(ids, mask, max_tokens=redundancy_tokens)
                probed = True
    return builder.finalize(eps_red)


def _js_divergence(p: Tensor, q: Tensor) -> Tensor:
    """Jensen-Shannon divergence in nats along the last dimension."""
    tiny = torch.finfo(p.dtype).tiny
    mid = 0.5 * (p + q)

    def kl(a: Tensor) -> Tensor:
        return (a * (a.clamp_min(tiny).log() - mid.clamp_min(tiny).log())).sum(dim=-1)

    return 0.5 * kl(p) + 0.5 * kl(q)


def atlas_report(atlas: ExpertAtlas, specialised_ratio: float = 4.0) -> dict[str, Any]:
    """Summary of an atlas, with the quantities measured on the real model in `docs/BENCHMARKS_QWEN4_35B.md` §2.

    Per layer: experts every domain uses less than 0.1x / 0.25x the uniform rate `K / E`, experts never selected,
    the usage Gini coefficient and the router entropy (when recorded). Per domain: the Jensen-Shannon divergence
    between its expert usage and the pooled usage (per layer, mean, mean inside the adapted layers), and the
    experts it uses at least `specialised_ratio` times more than the other domains and above the uniform rate.
    """
    if not atlas.has_statistics:
        raise ValueError("the atlas holds no routing statistics; build it with `build_atlas` first")
    tokens = atlas.token_count.double().cpu()
    observed = tokens > 0
    names = [name for name, seen in zip(atlas.domains, observed.tolist()) if seen]
    freq = atlas.freq.double().cpu()[observed]  # (C, L, E)
    uniform = atlas.top_k / atlas.num_experts
    share = tokens[observed] / tokens[observed].sum()
    pooled = (freq * share[:, None, None]).sum(dim=0)  # (L, E)
    most = freq.max(dim=0).values
    report: dict[str, Any] = {
        "domains": names,
        "tokens": {name: int(count) for name, count in zip(names, tokens[observed].tolist())},
        "uniform_freq": uniform,
        "max_pooled_freq_over_uniform": float(pooled.max() / uniform),
        "dormant_lt_0.10x_uniform_per_layer": (most < 0.10 * uniform).sum(dim=-1).tolist(),
        "dormant_lt_0.25x_uniform_per_layer": (most < 0.25 * uniform).sum(dim=-1).tolist(),
        "never_selected_per_layer": (pooled == 0).sum(dim=-1).tolist(),
        "gini_per_layer": atlas.usage_gini.double().cpu().tolist(),
        "router_entropy_nats_per_layer": atlas.router_entropy.double().cpu().tolist()
        if bool(atlas.router_entropy.any())
        else None,
        "max_entropy_nats": math.log(atlas.num_experts),
    }
    usage = freq / freq.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    pooled_usage = pooled / pooled.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    divergence = _js_divergence(usage, pooled_usage.expand_as(usage))  # (C, L)
    others = (freq.sum(dim=0, keepdim=True) - freq) / max(len(names) - 1, 1)
    special = (freq >= specialised_ratio * others) & (freq > uniform)
    if len(names) < 2:
        special = torch.zeros_like(special)
    counts = special.sum(dim=-1).double()  # (C, L)
    zone = slice(atlas.l_start, atlas.num_layers)
    report["js_divergence_domain_vs_pooled"] = {name: divergence[c].tolist() for c, name in enumerate(names)}
    report["js_divergence_mean"] = {name: float(divergence[c].mean()) for c, name in enumerate(names)}
    report["js_divergence_zone_mean"] = {name: float(divergence[c, zone].mean()) for c, name in enumerate(names)}
    report["specialised_ratio"] = specialised_ratio
    report["specialised_experts_per_layer"] = {name: float(counts[c].mean()) for c, name in enumerate(names)}
    report["specialised_experts_total"] = {name: int(counts[c].sum()) for c, name in enumerate(names)}
    return report


def allocation_overlap(scar: ScarMoE, atlas: ExpertAtlas) -> float:
    """Fraction of the falsifier's experts that are among the least-used experts of their layer in `atlas`.

    1.0 when the adapter was attached with this atlas. An adapter attached before atlas cartography holds a seeded random
    allocation instead (`set_atlas` does not re-allocate), so a low value says: re-attach with the atlas.
    """
    hits = total = 0
    for layer in scar.config.fork_layers:
        chosen = set(scar.falsifier.expert_index(layer).tolist())
        hits += len(chosen & set(atlas.usage_order(layer)[: len(chosen)]))
        total += len(chosen)
    return hits / max(total, 1)


def save_atlas(atlas: ExpertAtlas, directory: str | Path, report: Mapping[str, Any] | None = None) -> dict[str, Path]:
    """Write the standalone Stage-I export (`expert_atlas.safetensors`) and its report next to it."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    atlas.save_file(root / ATLAS_FILE)
    report_path = write_json(root / REPORT_FILE, atlas_report(atlas) if report is None else report)
    return {"atlas": root / ATLAS_FILE, "report": report_path}


def load_atlas(directory: str | Path) -> ExpertAtlas:
    """Read an atlas written by `save_atlas` (a directory or the `.safetensors` file itself)."""
    path = Path(directory)
    return ExpertAtlas.from_file(path / ATLAS_FILE if path.is_dir() else path)
