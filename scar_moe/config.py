"""Configuration of the SCAR-MoE adapter (kept free of torch imports at module level)."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

FORMAT_VERSION = "1.0"
CONFIG_NAME = "adapter_config.json"

CONTROL_MODES = ("auto", "core", "strict_causal", "fast", "off")
DEFAULT_DOMAINS = ("logic", "code", "science", "chat", "general")
ABLATIONS = frozenset(
    {"masks", "organs", "hint", "bridge", "anti_repeat", "falsifier", "relay_organ", "aim", "brake"}
)
ANTI_REPEAT_MODES = ("penalty", "exclusive", "off")
FORK_MODES = ("additive", "split")
RELAY_MODES = ("context_replay", "full")
HALT_TRAIN_MODES = ("mixture", "sample")
COMMIT_WEIGHTINGS = ("straight_through", "soft", "hard", "adaptive_uncertainty")
EXPERT_BACKENDS = ("eager", "grouped_mm")
FALSIFIER_ROLES = ("critic", "coupled")
AIM_SCOPES = ("gated", "all")
BRAKE_GATES = ("hinge", "sigmoid")
BRAKE_SCOPES = ("decision", "all")
BRAKE_POOLS = ("sequence", "row")
CRITIC_SCOPES = ("decision", "all")
BRAKE_ACTIONS = ("steer", "signal")
RELAY_SCOPES = ("gate", "decision")
BRIDGE_INITS = ("zero", "legacy")
ORGAN_MODES = ("delta", "additive", "aim_wemg_delta")
MLP_KINDS = ("moe", "dense")

# What a saved config that lacks a field means: a package keeps the behaviour it was trained and evaluated with.
# The first three fields were added by Addendum C of docs/ARCHITECTURE.md (a legacy package has none of them), the
# next six by section A of docs/ARCHITECTURE.md (a legacy package has the first three only; `anti_repeat_mode` is as old
# as the config, and its entry is what the field was before legacy changed its default), and the last three by the
# W-EMG /  / 1.0 revisions (`organ_mode`, `mlp_kind`, `enable_bridge`). New configs get the dataclass defaults.
LEGACY_DEFAULTS: dict[str, Any] = {
    "falsifier_role": "coupled",
    "brake_gate": "sigmoid",
    "brake_scope": "all",
    "brake_pool": "row",
    "critic_scope": "all",
    "brake_action": "steer",
    "relay_scope": "gate",
    "bridge_init": "legacy",
    "anti_repeat_mode": "penalty",
    "organ_mode": "additive",
    "mlp_kind": "moe",
    "enable_bridge": True,
}

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]*$")


def default_zone(num_layers: int) -> tuple[int, int, int]:
    """Default `(l_start, l_fork, l_end)` for a backbone of `num_layers` layers .

    `L=40` gives `(20, 28, 35)`. The published formula `l_end = L - L//10 - 1` lands on the last layer for
    `L < 10`, so at least one layer is always kept above the zone (see docs/ARCHITECTURE.md).
    """
    if num_layers < 3:
        raise ValueError(f"SCAR-MoE needs at least 3 decoder layers to place a relay zone, got {num_layers}.")
    l_start = num_layers // 2
    l_end = max(l_start, num_layers - max(1, num_layers // 10) - 1)
    l_fork = min(l_end, l_end - (l_end - l_start + 1) // 2 + 1)
    return l_start, l_fork, l_end


def parse_mode(mode: str) -> tuple[str, str | None]:
    """Split a control mode string (`"auto"`, `"core=logic"`, ...) into `(name, domain)`; syntax check only."""
    if not isinstance(mode, str):
        raise TypeError(f"control mode must be a string, got {type(mode).__name__}")
    name, sep, arg = mode.strip().partition("=")
    name, arg = name.strip(), arg.strip()
    if name not in CONTROL_MODES:
        raise ValueError(
            f"unknown SCAR control mode {mode!r}; expected one of {CONTROL_MODES} (core takes '=<domain>')"
        )
    if name == "core":
        if sep and not arg:
            raise ValueError("control mode 'core=' needs a domain name, e.g. 'core=logic'")
        return name, arg or None
    if sep:
        raise ValueError(f"control mode {name!r} does not take an argument (got {mode!r})")
    return name, None


@dataclass
class OrganSpec:
    """A plug-and-play domain organ on W-EMG safe rooms .

    On MoE backbones (`mlp_kind == "moe"`): `experts_per_layer` reserved experts per listed layer carry LoRA
    deltas, top-`top_k` routed via `(W_r[S] + dR) x`.
    On dense SwiGLU backbones (`mlp_kind == "dense"`): `neurons_per_layer` reserved W-EMG safe neurons per listed
    layer carry a surgical subspace LoRA delta (`f_{W+dW} - f_W`).
    """

    name: str
    domain: str
    rank: int = 8
    alpha: float = 16.0
    experts_per_layer: int = 4
    top_k: int = 2
    layers: list[int] | None = None  # None -> every layer of the relay zone; only layers >= l_start are allowed
    neurons_per_layer: int = 0  # used on dense SwiGLU backbones (0 -> default chosen at add_organ)
    # Optional co-locked `LockableAim` token-mixing sub-circuit (`organ_mode == "aim_wemg_delta"`, 1.0 §2.1):
    aim_rank: int = 0
    aim_alpha: float = 0.0
    aim_layers: list[int] | None = None
    aim_targets: list[str] | None = None
    # Optional co-locked additive logit bias on the base MoE router's safe-room slots `S_l` (MoE backbones only):
    router_bias: bool = False

    def validate(self, config: ScarConfig) -> None:
        if not _NAME.match(self.name):
            raise ValueError(f"organ name {self.name!r} must match {_NAME.pattern} (it is used as a file name)")
        if self.domain not in config.domains:
            raise ValueError(f"organ {self.name!r}: unknown domain {self.domain!r}; known domains: {config.domains}")
        if self.router_bias and config.mlp_kind != "moe":
            raise ValueError(f"organ {self.name!r}: router_bias=True is only supported on MoE backbones")
        if self.rank < 1:
            raise ValueError(f"organ {self.name!r}: need rank >= 1")
        if self.aim_rank < 0:
            raise ValueError(f"organ {self.name!r}: aim_rank must be >= 0")
        if self.aim_rank > 0 and self.aim_alpha <= 0.0:
            self.aim_alpha = float(2 * self.aim_rank)
        if config.mlp_kind == "moe":
            if self.experts_per_layer < 1 or not 1 <= self.top_k <= self.experts_per_layer:
                raise ValueError(f"organ {self.name!r}: need rank >= 1 and 1 <= top_k <= experts_per_layer")
        else:
            if self.neurons_per_layer < 1:
                raise ValueError(f"organ {self.name!r}: dense SwiGLU organ needs neurons_per_layer >= 1")
        if self.layers is not None:
            if not self.layers or len(set(self.layers)) != len(self.layers):
                raise ValueError(f"organ {self.name!r}: layers must be a non-empty list of distinct indices")
            bad = [layer for layer in self.layers if not config.l_start <= layer < config.num_layers]
            if bad:
                raise ValueError(
                    f"organ {self.name!r}: layers {bad} are outside [l_start={config.l_start}, {config.num_layers}); "
                    "nothing trainable may act below the relay zone "
                )
        if self.aim_layers is not None:
            if not self.aim_layers or len(set(self.aim_layers)) != len(self.aim_layers):
                raise ValueError(f"organ {self.name!r}: aim_layers must be a non-empty list of distinct indices")
            bad_a = [layer for layer in self.aim_layers if not config.l_start <= layer < config.num_layers]
            if bad_a:
                raise ValueError(
                    f"organ {self.name!r}: aim_layers {bad_a} are outside [l_start={config.l_start}, {config.num_layers})"
                )

    def resolved_layers(self, config: ScarConfig) -> list[int]:
        return sorted(self.layers) if self.layers is not None else list(config.zone_layers)

    def resolved_aim_layers(self, config: ScarConfig) -> list[int]:
        if self.aim_layers is not None:
            return sorted(self.aim_layers)
        return self.resolved_layers(config)


@dataclass
class ScarConfig:
    """All hyper-parameters of the adapter. Thresholds are read at every forward and may be changed at runtime."""

    # --- backbone geometry (must match the model the adapter is attached to)
    num_layers: int
    hidden_size: int
    num_experts: int
    top_k: int
    hc_count: int = 4
    mlp_kind: str = "moe"  # "moe" (Qwen4 / OLMoE / Qwen2Moe / Qwen3Moe) or "dense" (Qwen3.5 / Qwen2 / Llama)
    backbone: str | None = None
    # --- relay zone, 0-indexed and inclusive (None -> `default_zone`)
    l_start: int | None = None
    l_fork: int | None = None
    l_end: int | None = None
    # --- domains and core-carving masks
    domains: list[str] = field(default_factory=lambda: list(DEFAULT_DOMAINS))
    mask_max: float = 4.0  # clamp of the effective mask bias sum_c pi(c) m[c, l]
    hard_mode_routing: bool = False  # organs fire for the arg-max domain only instead of the soft posterior
    log_ratio_delta: float = 1e-3
    eps_dormant: float = 0.1
    # --- entropy gate
    probe_rank: int = 32
    mode_bottleneck: int = 128
    gate_init_prob: float = 0.05
    tau_loop: float = 0.5
    explore_prob: float = 0.05  # training: Bernoulli exploration on top of {u >= tau_loop}
    relay_max_rows: int | None = None  # training: memory valve, uniform subsample of the relayed rows
    audit_fraction: float = 0.0  # inference: fraction of fast-path tokens relayed anyway (hash of position, seed)
    audit_seed: int = 0
    # "gate": the entry gate (plus exploration / audit sampling) selects the relayed rows; "decision": it selects
    # none, so only decision rows, an explicit `force_relay_mask` and `strict_causal` are relayed.
    relay_scope: str = "gate"
    # --- latent relay
    relay_mode: str = "context_replay"
    t_max: int = 2  # cycle budget of a forward; may be lowered at runtime and raised again up to `built_t_max`
    t_min: int = 1
    built_t_max: int | None = None  # cycles the adapter holds parameters for: max(t_max, this) when it is built
    bridge_rank: int = 64
    # "zero": `hint_t = beta[t] * x + (unflat(x) @ V) @ U.T + step_emb[t]` with `beta`, `U` and `step_emb` at 0, so
    # an untrained relay recomputes pass 0; "legacy": `sigmoid(beta_logit[t]) * Bridge(x) + step_emb[t]` with the
    # gate at `beta_init` and small random `U` / `step_emb` (what a package saved before legacy holds).
    bridge_init: str = "zero"
    beta_init: float = 0.1  # `bridge_init == "legacy"` only
    # "off" (new adapters): no anti-repeat term at all, the `anti_repeat` ablation as a setting, so an untrained
    # relay is the identity. "penalty" / "exclusive" push every cycle onto other experts: a fixed perturbation of
    # the routing with no useful gradient (A11), kept as settings; "penalty" is what older packages were made with.
    anti_repeat_mode: str = "off"
    anti_repeat_gamma: float = 1.0
    anti_repeat_decay: float = 0.5
    # --- counterfactual fork / falsifier organ
    fork_mode: str = "additive"
    falsifier_experts: int = 12
    falsifier_neurons: int = 128  # dense SwiGLU backbones: W-EMG safe neurons per fork layer
    falsifier_rank: int = 16
    falsifier_alpha: float = 32.0
    falsifier_top_k: int = 4
    falsifier_cond_rank: int = 32
    lora_null_space_init: bool = True
    # "critic": the falsifier only reads (detached) and drives the brake; "coupled": legacy behaviour, where it
    # also writes through refine / feedback and takes part in halting. A saved config without it is "coupled".
    falsifier_role: str = "critic"
    # Critic role only: "decision" runs the falsifier stream on the decision rows alone (the only rows on which a
    # decision-scoped brake can act); every other row then reports `d_clash = NaN`. "all": on every relayed row.
    critic_scope: str = "decision"
    # --- relay organ: virtual experts (MoE) or safe neurons (dense) added in relay cycles only (0 = off)
    relay_organ_experts: int = 0
    relay_organ_neurons: int = 0  # dense SwiGLU backbones: 0 disables
    relay_organ_rank: int = 16
    relay_organ_alpha: float = 32.0
    relay_organ_top_k: int = 2
    # "delta" ( default): DomainOrgan and RelayOrgan compute exact residual delta `f_{W+dW} - f_W` with
    # `gain = 1.0`, `B = 0` -> exact 0.0000 at init, full Step-0 gradients, zero frozen-expert leak.
    # "aim_wemg_delta" : co-locked `LockableAim` token-mixing + safe-slot `W-EMG Delta` MLP/MoE.
    # "additive" (legacy legacy): `gain * f_{W+dW}` with `gain = 0`.
    organ_mode: str = "delta"
    # Dead `bridge_beta` circuit pruned by default in 1.0 (A3b showed bridge_beta ~ [0.001, -0.0005]).
    # Set `enable_bridge=True` only for legacy legacy compatibility.
    enable_bridge: bool = False
    # --- aim organ: low-rank delta on the query projections of the mixers of layers >= l_start (rank 0 = off)
    aim_rank: int = 0
    aim_alpha: float = 16.0
    aim_scope: str = "gated"  # "gated": relayed rows only; "all": every row (a mergeable weight delta)
    # --- verdict head
    clash_dim: int = 64
    refine_rank: int = 64
    tau_safe: float = 0.35
    tau_danger: float = 0.65
    eta: float = 1.0
    kappa: float = 1.0
    alpha_b: float = 10.0
    brake_gate: str = "hinge"  # "hinge": clamp((D - tau_danger) / brake_width, 0, 1); "sigmoid": slope alpha_b
    brake_width: float = 0.05
    brake_scope: str = "decision"  # rows the brake may act on: decision rows only, or every relayed row
    # "sequence": one gate per sequence, from the mean `D_clash` of its decision rows (needs the critic role, the
    # decision scope and the hinge gate); "row": one gate per row.
    brake_pool: str = "sequence"
    brake_action: str = "steer"  # "signal": score, gate and verdict as for "steer", but no brake term is committed
    halt_temperature: float = 0.1
    halt_train: str = "mixture"  # training: commit the p_t mixture of the cycles, or one sampled cycle per row
    commit_weighting: str = "straight_through"  # commit gain: rho (straight_through / hard), rho*u (soft), or adaptive_uncertainty
    convergence_tol: float = 0.0  # > 0 halts multi-cycle relay early when relative L2 state drift <= convergence_tol
    strict_danger_scale: float = 0.85
    core_loop_scale: float = 0.8
    # --- organs and runtime
    organs: list[OrganSpec] = field(default_factory=list)
    organs_off: list[str] = field(default_factory=list)  # mounted organs locked in every forward (names)
    default_mode: str = "auto"
    ablate: list[str] = field(default_factory=list)  # ablations applied to every forward (see ABLATIONS)
    telemetry: bool = True
    seed: int = 0
    calibration: dict[str, Any] = field(default_factory=dict)  # free-form JSON records kept with the package
    version: str = FORMAT_VERSION

    def __post_init__(self) -> None:
        self.domains = list(self.domains)
        self.ablate = sorted(set(self.ablate))
        self.organs_off = sorted(set(self.organs_off))
        if self.calibration is None:
            self.calibration = {}
        elif isinstance(self.calibration, Mapping):
            self.calibration = dict(self.calibration)
        self.organs = [spec if isinstance(spec, OrganSpec) else OrganSpec(**spec) for spec in self.organs]
        if self.l_start is None or self.l_fork is None or self.l_end is None:
            start, fork, end = default_zone(self.num_layers)
            self.l_start = start if self.l_start is None else self.l_start
            self.l_end = end if self.l_end is None else self.l_end
            if self.l_fork is None:
                span = self.l_end - self.l_start + 1
                self.l_fork = min(self.l_end, self.l_end - span // 2 + 1) if span > 0 else fork
        self.validate()

    # ------------------------------------------------------------------ derived values
    @property
    def zone_layers(self) -> range:
        return range(self.l_start, self.l_end + 1)

    @property
    def fork_layers(self) -> range:
        return range(self.l_fork, self.l_end + 1)

    @property
    def state_size(self) -> int:
        return self.hc_count * self.hidden_size

    @property
    def num_domains(self) -> int:
        return len(self.domains)

    def domain_index(self, domain: str) -> int:
        try:
            return self.domains.index(domain)
        except ValueError:
            raise ValueError(f"unknown domain {domain!r}; known domains: {self.domains}") from None

    # ------------------------------------------------------------------ validation
    def validate(self) -> None:
        if self.mlp_kind not in MLP_KINDS:
            raise ValueError(f"mlp_kind must be one of {MLP_KINDS}, got {self.mlp_kind!r}")
        for name in ("num_layers", "hidden_size", "hc_count"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be a positive integer, got {getattr(self, name)!r}")
        if self.mlp_kind == "moe":
            for name in ("num_experts", "top_k"):
                if int(getattr(self, name)) < 1:
                    raise ValueError(f"{name} must be a positive integer, got {getattr(self, name)!r}")
            if self.top_k > self.num_experts:
                raise ValueError(f"top_k ({self.top_k}) cannot exceed num_experts ({self.num_experts})")
        else:
            if int(self.num_experts) != 0 or int(self.top_k) != 0:
                raise ValueError(
                    f"mlp_kind='dense' requires num_experts=0 and top_k=0, got {self.num_experts}, {self.top_k}"
                )
        if not 0 < self.l_start <= self.l_fork <= self.l_end < self.num_layers - 1:
            raise ValueError(
                "relay zone must satisfy 0 < l_start <= l_fork <= l_end < num_layers - 1, got "
                f"l_start={self.l_start}, l_fork={self.l_fork}, l_end={self.l_end}, num_layers={self.num_layers}"
            )
        if not self.domains or len(set(self.domains)) != len(self.domains):
            raise ValueError(f"domains must be a non-empty list of distinct names, got {self.domains}")
        for domain in self.domains:
            if not _NAME.match(domain):
                raise ValueError(f"domain name {domain!r} must match {_NAME.pattern}")
        for name, choices in (
            ("relay_mode", RELAY_MODES),
            ("anti_repeat_mode", ANTI_REPEAT_MODES),
            ("fork_mode", FORK_MODES),
            ("halt_train", HALT_TRAIN_MODES),
            ("commit_weighting", COMMIT_WEIGHTINGS),
            ("falsifier_role", FALSIFIER_ROLES),
            ("aim_scope", AIM_SCOPES),
            ("brake_gate", BRAKE_GATES),
            ("brake_scope", BRAKE_SCOPES),
            ("brake_pool", BRAKE_POOLS),
            ("critic_scope", CRITIC_SCOPES),
            ("brake_action", BRAKE_ACTIONS),
            ("relay_scope", RELAY_SCOPES),
            ("bridge_init", BRIDGE_INITS),
            ("organ_mode", ORGAN_MODES),
        ):
            if getattr(self, name) not in choices:
                raise ValueError(f"{name} must be one of {choices}, got {getattr(self, name)!r}")
        self.validate_brake()
        for name in ("tau_loop", "tau_safe", "tau_danger", "gate_init_prob", "explore_prob", "audit_fraction"):
            if not 0.0 <= float(getattr(self, name)) <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1], got {getattr(self, name)!r}")
        if not 0.0 < self.gate_init_prob < 1.0 or not 0.0 < self.beta_init < 1.0:
            raise ValueError("gate_init_prob and beta_init must lie strictly inside (0, 1)")
        if self.tau_safe > self.tau_danger:
            raise ValueError(f"tau_safe ({self.tau_safe}) must not exceed tau_danger ({self.tau_danger})")
        if self.relay_max_rows is not None and self.relay_max_rows < 1:
            raise ValueError(f"relay_max_rows must be None or >= 1, got {self.relay_max_rows}")
        if self.built_t_max is not None and int(self.built_t_max) < 1:
            raise ValueError(f"built_t_max must be None or >= 1, got {self.built_t_max!r}")
        # A budget lowered at runtime may fall below t_min (the relay clamps t_min to it), never the built count.
        if self.t_max < 1 or not 1 <= self.t_min <= max(self.t_max, self.built_t_max or 0):
            raise ValueError(
                "cycles must satisfy t_max >= 1 and 1 <= t_min <= max(t_max, built_t_max), got "
                f"t_min={self.t_min}, t_max={self.t_max}, built_t_max={self.built_t_max}"
            )
        if not isinstance(self.calibration, dict):
            raise ValueError(f"calibration must be a dictionary of JSON records, got {type(self.calibration).__name__}")
        for name in (
            "mask_max",
            "halt_temperature",
            "anti_repeat_gamma",
            "strict_danger_scale",
            "core_loop_scale",
            "brake_width",
            "relay_organ_alpha",
            "aim_alpha",
        ):
            if float(getattr(self, name)) <= 0.0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)!r}")
        if not 0.0 < self.anti_repeat_decay <= 1.0:
            raise ValueError(f"anti_repeat_decay must lie in (0, 1], got {self.anti_repeat_decay}")
        if float(self.convergence_tol) < 0.0:
            raise ValueError(f"convergence_tol must be >= 0.0 (0 disables), got {self.convergence_tol!r}")
        for name in (
            "probe_rank",
            "mode_bottleneck",
            "bridge_rank",
            "falsifier_rank",
            "falsifier_cond_rank",
            "clash_dim",
            "refine_rank",
        ):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)!r}")
        if int(self.aim_rank) < 0:
            raise ValueError(f"aim_rank must be >= 0 (0 disables), got {self.aim_rank!r}")
        if self.mlp_kind == "moe":
            for name in ("falsifier_experts", "falsifier_top_k"):
                if int(getattr(self, name)) < 1:
                    raise ValueError(f"{name} must be >= 1, got {getattr(self, name)!r}")
            if self.falsifier_top_k > self.falsifier_experts:
                raise ValueError("falsifier_top_k cannot exceed falsifier_experts")
            if self.num_experts - self.falsifier_experts < self.top_k:
                raise ValueError(
                    f"falsifier_experts={self.falsifier_experts} leaves fewer than top_k={self.top_k} of the "
                    f"{self.num_experts} experts for the hypothesis router"
                )
            if int(self.relay_organ_experts) < 0:
                raise ValueError(
                    f"relay_organ_experts must be >= 0 (0 disables), got {self.relay_organ_experts!r}"
                )
            if self.relay_organ_experts:
                if self.relay_organ_rank < 1 or not 1 <= self.relay_organ_top_k <= self.relay_organ_experts:
                    raise ValueError(
                        "the relay organ needs relay_organ_rank >= 1 and 1 <= relay_organ_top_k <= relay_organ_experts, "
                        f"got rank={self.relay_organ_rank}, top_k={self.relay_organ_top_k}, "
                        f"experts={self.relay_organ_experts}"
                    )
                if self.num_experts - self.falsifier_experts - self.relay_organ_experts < self.top_k:
                    raise ValueError(
                        f"relay_organ_experts={self.relay_organ_experts} plus falsifier_experts="
                        f"{self.falsifier_experts} leave fewer than top_k={self.top_k} of the {self.num_experts} "
                        "experts outside every organ"
                    )
        else:
            if int(self.falsifier_neurons) < 1:
                raise ValueError(f"falsifier_neurons must be >= 1, got {self.falsifier_neurons!r}")
            if int(self.relay_organ_neurons) < 0:
                raise ValueError(
                    f"relay_organ_neurons must be >= 0 (0 disables), got {self.relay_organ_neurons!r}"
                )
            if self.relay_organ_neurons and self.relay_organ_rank < 1:
                raise ValueError(f"relay_organ_rank must be >= 1, got {self.relay_organ_rank!r}")
        parse_mode(self.default_mode)
        unknown = sorted(set(self.ablate) - ABLATIONS)
        if unknown:
            raise ValueError(f"unknown ablations {unknown}; choose from {sorted(ABLATIONS)}")
        names = [spec.name for spec in self.organs]
        if len(set(names)) != len(names):
            raise ValueError(f"organ names must be unique, got {names}")
        for spec in self.organs:
            spec.validate(self)
        unmounted = sorted(set(self.organs_off) - set(names))
        if unmounted:
            raise ValueError(f"organs_off names organs that are not mounted: {unmounted}; mounted organs: {names}")

    def validate_brake(self) -> None:
        """Combinations of the critic / brake fields that have no meaning .

        A pooled brake needs a critic, a decision-scoped brake and the hinge gate: a sigmoid is never exactly
        closed, so every scored sequence would carry an alarm and the critic's door could not be shut (I8).

        Part of `validate()`; the adapter runs it again at every forward, since these fields may be changed on a
        live config.
        """
        critic, decision = self.falsifier_role == "critic", self.brake_scope == "decision"
        if self.brake_pool == "sequence" and not (critic and decision):
            raise ValueError(
                "brake_pool='sequence' pools the critic's D_clash over the decision rows of a sequence: it needs "
                f"falsifier_role='critic' and brake_scope='decision', got falsifier_role={self.falsifier_role!r}, "
                f"brake_scope={self.brake_scope!r}; set brake_pool='row' for a per-row gate"
            )
        if self.brake_pool == "sequence" and self.brake_gate != "hinge":
            raise ValueError(
                "brake_pool='sequence' needs brake_gate='hinge': a sigmoid gate is never exactly closed, so every "
                f"scored sequence would carry an alarm; got brake_gate={self.brake_gate!r} (set brake_pool='row' "
                "to keep it)"
            )
        if critic and self.critic_scope == "decision" and not decision:
            raise ValueError(
                "critic_scope='decision' runs the critic on the decision rows only: it needs brake_scope='decision', "
                f"got brake_scope={self.brake_scope!r}; set critic_scope='all' to score every relayed row"
            )

    # ------------------------------------------------------------------ construction / serialisation
    @classmethod
    def for_model(cls, model: Any, **overrides: Any) -> ScarConfig:
        """Derive geometry and size-aware defaults from a supported MoE or dense SwiGLU model; `overrides` win."""
        from .backbone import inspect_backbone

        info = inspect_backbone(model)
        values: dict[str, Any] = {
            "num_layers": info.num_layers,
            "hidden_size": info.hidden_size,
            "num_experts": info.num_experts,
            "top_k": info.top_k,
            "hc_count": info.hc_count,
            "mlp_kind": info.mlp_kind,
            "backbone": getattr(getattr(model, "config", None), "_name_or_path", None) or type(model).__name__,
            "falsifier_rank": min(16, info.hidden_size, info.intermediate_size),
            "falsifier_cond_rank": min(32, info.hidden_size),
            "bridge_rank": min(64, info.hidden_size),
            "refine_rank": min(64, info.hidden_size),
            "relay_organ_rank": min(16, info.hidden_size, info.intermediate_size),
        }
        if info.is_moe:
            falsifier_experts = max(1, min(12, info.num_experts // 4))
            values["falsifier_experts"] = falsifier_experts
            values["falsifier_top_k"] = min(4, falsifier_experts)
        else:
            values["falsifier_neurons"] = max(1, min(256, info.intermediate_size // 8))
            values["falsifier_experts"] = 0
            values["falsifier_top_k"] = 0
        values.update(overrides)
        if info.is_moe and values.get("relay_organ_experts") and "relay_organ_top_k" not in overrides:
            values["relay_organ_top_k"] = min(2, int(values["relay_organ_experts"]))
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScarConfig:
        """Rebuild a saved config. Fields that legacy or legacy added and the record does not have take their
        `LEGACY_DEFAULTS`, not the dataclass defaults: an older package keeps the behaviour it was trained with.
        """
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown ScarConfig fields: {unknown}")
        legacy = {name: value for name, value in LEGACY_DEFAULTS.items() if name not in data}
        return cls(**legacy, **data)

    def to_json_string(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

    def save(self, directory: str | Path) -> Path:
        path = Path(directory) / CONFIG_NAME
        path.write_text(self.to_json_string(), encoding="utf-8")
        return path

    @classmethod
    def load(cls, directory: str | Path) -> ScarConfig:
        path = Path(directory)
        path = path / CONFIG_NAME if path.is_dir() else path
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
