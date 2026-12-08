"""SCAR-MoE 1.0 forward-hook wrapper entry point.

Usage:
    from modeling_scar_hook import load_scar
    scar = load_scar(model)                    # frozen MoE / dense backbone + adapter package next to this file
    with scar.session(mode="auto"):
        out = model(input_ids=ids)             # telemetry in scar.last_telemetry
"""

from pathlib import Path

from scar_moe import (
    AtlasBuilder,
    DenseAtlas,
    EpistemicGovernor,
    ExpertAtlas,
    GovernorDecision,
    IDTailCalibrator,
    MoEAtlas,
    ScarConfig,
    ScarMoE,
    scan_anatomy,
)

__all__ = [
    "AtlasBuilder",
    "DenseAtlas",
    "EpistemicGovernor",
    "ExpertAtlas",
    "GovernorDecision",
    "IDTailCalibrator",
    "MoEAtlas",
    "ScarConfig",
    "ScarMoE",
    "load_scar",
    "scan_anatomy",
]


def load_scar(model, path=None, attach=True):
    """Load the adapter package next to this file (or at `path`) onto `model`."""
    return ScarMoE.from_pretrained(model, Path(__file__).parent if path is None else path, attach=attach)
