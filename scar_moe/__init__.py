"""SCAR-MoE 1.0: Surgical Counterfactual & Adaptive Relay adapter for sparse-MoE and dense SwiGLU backbones."""

from importlib import import_module

__version__ = "1.0.0"

# Lazy exports: importing `scar_moe.data` must not pull in torch-heavy runtime modules.
_LAZY = {
    "ScarConfig": "scar_moe.config",
    "OrganSpec": "scar_moe.config",
    "ScarMoE": "scar_moe.model",
    "ScarOutputs": "scar_moe.model",
    "ScarTelemetry": "scar_moe.telemetry",
    "ExpertAtlas": "scar_moe.atlas",
    "MoEAtlas": "scar_moe.atlas",
    "DenseAtlas": "scar_moe.atlas",
    "AtlasBuilder": "scar_moe.atlas",
    "MoeAnatomy": "scar_moe.wemg",
    "DenseAnatomy": "scar_moe.wemg",
    "scan_anatomy": "scar_moe.wemg",
    "scan_moe_anatomy": "scar_moe.wemg",
    "scan_dense_anatomy": "scar_moe.wemg",
    "inspect_organ_wemg": "scar_moe.wemg",
    "measure_dense_live_drive": "scar_moe.wemg",
    "measure_moe_live_drive": "scar_moe.wemg",
    "build_multidomain_calibration_slate": "scar_moe.wemg",
    "verify_safe_rooms_live": "scar_moe.wemg",
    "match_param_budget": "scar_moe.organs",
    "recommended_aim_fraction": "scar_moe.organs",
    "IDTailCalibrator": "scar_moe.eval.detectors",
    "EpistemicGovernor": "scar_moe.governor",
    "GovernorDecision": "scar_moe.governor",
    "truncate_prompt_preserving_tail": "scar_moe.governor",
    "UnifiedMemoryGuard": "scar_moe.resource_guard",
    "CleanAbort": "scar_moe.resource_guard",
    "DiskShardNGramEmbedding": "scar_moe.resource_guard",
    "load_qwen4_streaming": "scar_moe.resource_guard",
    "depth1_anchor_kl_loss": "scar_moe.losses",
    "dequantize_weight": "scar_moe.backbone",
    "quantize_moe_experts_fp8": "scar_moe.backbone",
}


def __getattr__(name: str):
    if name in _LAZY:
        return getattr(import_module(_LAZY[name]), name)
    raise AttributeError(f"module 'scar_moe' has no attribute {name!r}")


__all__ = ["__version__", *_LAZY]
