"""Adapter package I/O following the layout of spec §7 .

    adapter_config.json              ScarConfig (zone, thresholds, ranks, organ specs)
    expert_atlas.safetensors         atlas statistics, masks, mode classifier
    latent_relay_bridge.safetensors  gate probe, exit probe, bridge, anti-repeat scalars, rho
    organ_falsifier.safetensors      falsifier bank + conditioners, verdict head, brake
    organ_relay.safetensors          relay organ: banks with their expert index sets, gains   (only if mounted)
    organ_aim.safetensors            aim organ: query-only low-rank factors, head gates       (only if mounted)
    organs/organ_<name>.safetensors  one hot-swappable file per domain organ
    modeling_scar_hook.py            thin entry point re-exporting the public API

The two optional files exist exactly when the config enables their component (`relay_organ_experts > 0`,
`aim_rank > 0`), so the layout of a package without them is the one of spec §7 and older packages load unchanged.

The bridge is stored in the parametrisation the config names (`bridge_init`, docs/ARCHITECTURE.md A5): `bridge.beta` for
`"zero"`, `bridge.beta_logit` for `"legacy"`, which is also what a config without the field means, so every package
saved before legacy loads as the bridge it was trained with.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

from .atlas import ExpertAtlas
from .config import CONFIG_NAME, FORMAT_VERSION, OrganSpec, ScarConfig

if TYPE_CHECKING:
    from .model import ScarMoE
    from .organs import DenseDomainOrgan, DomainOrgan

ATLAS_FILE = "expert_atlas.safetensors"
WEMG_FILE = "wemg_anatomy.safetensors"
BRIDGE_FILE = "latent_relay_bridge.safetensors"
FALSIFIER_FILE = "organ_falsifier.safetensors"
RELAY_ORGAN_FILE = "organ_relay.safetensors"
AIM_FILE = "organ_aim.safetensors"
ORGANS_DIR = "organs"
HOOK_FILE = "modeling_scar_hook.py"

# State-dict prefixes stored in each core file ("rho" is the bare commit gain).
_CORE_FILES: dict[str, tuple[str, ...]] = {
    ATLAS_FILE: ("atlas.", "mode_classifier."),
    BRIDGE_FILE: ("gate.", "exit_probe.", "bridge.", "anti_repeat.", "rho"),
    FALSIFIER_FILE: ("falsifier.", "verdict.", "brake."),
}
# Optional components: file -> (state-dict prefix, config fields where any non-zero value enables it).
_OPTIONAL_FILES: dict[str, tuple[str, tuple[str, ...]]] = {
    RELAY_ORGAN_FILE: ("relay_organ.", ("relay_organ_experts", "relay_organ_neurons")),
    AIM_FILE: ("aim.", ("aim_rank",)),
}
# The per-cycle scalar of the bridge, by parametrisation: one entry per relay cycle the adapter was built for.
_CYCLE_KEYS = {"zero": "bridge.beta", "legacy": "bridge.beta_logit"}

HOOK_SOURCE = '''"""SCAR-MoE 1.0 forward-hook wrapper entry point.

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
'''


def organ_file(name: str) -> str:
    return f"organ_{name}.safetensors"


def _metadata(component: str, **extra: str) -> dict[str, str]:
    return {"format": "scar-moe", "version": FORMAT_VERSION, "component": component, **extra}


def _cpu_state(module: nn.Module) -> dict[str, Tensor]:
    return {key: value.detach().cpu().contiguous() for key, value in module.state_dict().items()}


def _write_organ(organ: DomainOrgan, path: Path) -> None:
    save_file(_cpu_state(organ), str(path), metadata=_metadata("organ", spec=json.dumps(asdict(organ.spec))))


def save_adapter(scar: ScarMoE, path: str | Path) -> None:
    """Write the full adapter package to directory `path` (created if needed; stale organ files are removed)."""
    root = Path(path)
    if scar.bridge is not None and scar.config.bridge_init != scar.bridge.init:
        raise ValueError(
            f"config.bridge_init={scar.config.bridge_init!r}, but this adapter holds the {scar.bridge.init!r} "
            "bridge: the parametrisation is fixed when the adapter is built and cannot be changed on the config"
        )
    root.mkdir(parents=True, exist_ok=True)
    scar.config.save(root)
    state = _cpu_state(scar)
    stored: set[str] = set()
    for name, prefixes in _CORE_FILES.items():
        tensors = {key: value for key, value in state.items() if key.startswith(prefixes)}
        save_file(tensors, str(root / name), metadata=_metadata(name.removesuffix(".safetensors")))
        stored.update(tensors)
    for name, (prefix, _) in _OPTIONAL_FILES.items():
        tensors = {key: value for key, value in state.items() if key.startswith(prefix)}
        if tensors:
            save_file(tensors, str(root / name), metadata=_metadata(name.removesuffix(".safetensors")))
            stored.update(tensors)
        else:
            (root / name).unlink(missing_ok=True)  # left behind by an earlier save with the component mounted
    wemg_path = root / WEMG_FILE
    if isinstance(scar.atlas, ExpertAtlas) and (scar.atlas.has_wemg or scar.atlas.has_live_drive):
        save_file(scar.atlas.wemg_state_dict(), str(wemg_path), metadata=_metadata("wemg_anatomy"))
    else:
        wemg_path.unlink(missing_ok=True)
    organs_dir = root / ORGANS_DIR
    organs_dir.mkdir(exist_ok=True)
    wanted = {organ_file(name) for name in scar.organs}
    for stale in organs_dir.glob("organ_*.safetensors"):
        if stale.name not in wanted:
            stale.unlink()
    for name, organ in scar.organs.items():
        _write_organ(organ, organs_dir / organ_file(name))
        stored.update(key for key in state if key.startswith(f"organs.{name}."))
    missing = sorted(set(state) - stored)
    if missing:
        raise RuntimeError(f"adapter tensors without a package file: {missing}")
    (root / HOOK_FILE).write_text(HOOK_SOURCE, encoding="utf-8")


def load_adapter(model: nn.Module, path: str | Path, *, attach: bool = True) -> ScarMoE:
    """Rebuild the adapter saved at `path` for `model`; identical outputs to the saved one (I7)."""
    from .model import ScarMoE

    root = Path(path)
    config = ScarConfig.load(root)
    state: dict[str, Tensor] = {}
    for name in _CORE_FILES:
        state.update(load_file(str(root / name)))
    for name, (_, enabled_fields) in _OPTIONAL_FILES.items():
        if not any(getattr(config, field) for field in enabled_fields):
            continue
        if not (root / name).is_file():
            active_field = next(field for field in enabled_fields if getattr(config, field))
            raise FileNotFoundError(
                f"{root / CONFIG_NAME} sets {active_field}={getattr(config, active_field)}, "
                f"but {root / name} is missing"
            )
        state.update(load_file(str(root / name)))
    for spec in config.organs:
        tensors = load_file(str(root / ORGANS_DIR / organ_file(spec.name)))
        state.update({f"organs.{spec.name}.{key}": value for key, value in tensors.items()})
    # The bridge is stored under the parameter names of its parametrisation when `enable_bridge=True`.
    if config.enable_bridge:
        cycle_key = _CYCLE_KEYS[config.bridge_init]
        other = next(key for name, key in _CYCLE_KEYS.items() if name != config.bridge_init)
        if cycle_key not in state and other in state:
            raise ValueError(
                f"{root / CONFIG_NAME} sets bridge_init={config.bridge_init!r} (a missing field means 'legacy'), but "
                f"{root / BRIDGE_FILE} holds the other bridge parametrisation ({other!r} instead of {cycle_key!r})"
            )
        if cycle_key in state:
            cycles = state[cycle_key].shape[0]
            if config.t_max > cycles:
                raise ValueError(
                    f"{root / CONFIG_NAME} sets t_max={config.t_max}, but the package holds relay parameters for "
                    f"{cycles} cycle(s) only; lower t_max to at most {cycles}"
                )
            config.built_t_max = cycles
    # Every tensor is overwritten below, so the null-space SVDs are skipped for what the constructor builds.
    scar = ScarMoE(model, config, null_space_init=False)
    scar.load_state_dict(state, strict=True)
    wemg_path = root / WEMG_FILE
    if isinstance(scar.atlas, ExpertAtlas) and wemg_path.is_file():
        scar.atlas.load_wemg_state_dict(load_file(str(wemg_path)))
    scar.check_expert_sets()
    if attach:
        scar.reattach()
    return scar


def save_organ(scar: ScarMoE, name: str, path: str | Path) -> Path:
    """Export organ `name` to `path` (a `.safetensors` file, or a directory receiving `organ_<name>.safetensors`)."""
    if name not in scar.organs:
        raise KeyError(f"no organ named {name!r} is mounted")
    target = Path(path)
    if target.suffix != ".safetensors":
        target.mkdir(parents=True, exist_ok=True)
        target = target / organ_file(name)
    _write_organ(scar.organs[name], target)
    return target


def load_organ(scar: ScarMoE, path: str | Path, name: str | None = None) -> DomainOrgan | DenseDomainOrgan:
    """Mount the organ stored in `path` on `scar`, keeping the room indices it was trained on."""
    with safe_open(str(path), framework="pt") as handle:
        metadata = handle.metadata() or {}
    if metadata.get("component") != "organ" or "spec" not in metadata:
        raise ValueError(f"{path} is not a SCAR-MoE organ file")
    spec = OrganSpec(**json.loads(metadata["spec"]))
    spec.name = spec.name if name is None else name
    organ = scar.add_organ(
        spec.name,
        spec.domain,
        rank=spec.rank,
        alpha=spec.alpha,
        experts_per_layer=spec.experts_per_layer,
        top_k=spec.top_k,
        layers=spec.layers,
        neurons_per_layer=spec.neurons_per_layer,
        aim_rank=spec.aim_rank,
        aim_alpha=spec.aim_alpha,
        aim_layers=spec.aim_layers,
        aim_targets=spec.aim_targets,
        router_bias=spec.router_bias,
        null_space_init=False,
    )
    try:
        organ.load_state_dict(load_file(str(path)), strict=True)
        scar.check_expert_sets()
    except Exception:
        scar.remove_organ(spec.name)
        raise
    scar.to_backbone_devices()
    return organ
