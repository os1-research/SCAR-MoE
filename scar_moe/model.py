"""ScarMoE: the non-destructive wrapper that installs the hooks and owns every adapter parameter (DESIGN §4.7, A;
docs/ARCHITECTURE.md Addendum C; docs/ARCHITECTURE.md section A)."""

from __future__ import annotations

import re
import warnings
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from functools import partial
from numbers import Integral
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from .atlas import AtlasBuilder, DenseAtlas, ExpertAtlas
from .backbone import (
    BackboneInfo,
    experts_backend,
    gradient_checkpointing_enabled,
    inspect_backbone,
    module_device,
    ple_layers,
    query_projection,
    register_adapter,
    sequence_mixer,
    token_mixing_projections,
    unregister_adapter,
)
from .config import ABLATIONS, EXPERT_BACKENDS, OrganSpec, ScarConfig, parse_mode
from .gate import (
    GateDecision,
    ModeClassifier,
    UncertaintyProbe,
    audit_mask,
    decision_window_rows,
    select_relay_rows,
    valid_rows,
)
from .interceptor import RouterContext, RouterInterceptor
from .organs import (
    AimLayer,
    AimOrgan,
    DenseDomainOrgan,
    DenseFalsifierOrgan,
    DenseRelayOrgan,
    DomainOrgan,
    ExpertAllocator,
    ExpertLoRA,
    FalsifierOrgan,
    LockableAim,
    LockableAimLayer,
    NeuronAllocator,
    RelayOrgan,
    ortho_loss,
)
from .relay import (
    AntiRepeat,
    LatentBridge,
    LatentRelay,
    RelayOptions,
    RelayResult,
    RelayTrace,
    ZoneCapture,
    group_mean,
)
from .telemetry import ActiveParamCost, ScarTelemetry, build_telemetry
from .verdict import VERDICT_BRAKE, EpistemicBrake, VerdictHead
from .wemg import DenseAnatomy, MoeAnatomy, inspect_organ_wemg, scan_anatomy, wemg_routing_signals

_CONTROL_TAG = re.compile(r"<\|scar:([^|>]*)\|>")
# Seed offsets of the optional components: each draws its initial values from its own stream, so that mounting one
# leaves the initial values of every other component of the adapter unchanged.
_RELAY_ORGAN_SEED = 104_729
_AIM_SEED = 130_003


@dataclass(frozen=True, eq=False)
class _Session:
    """Resolved control mode for the forwards run inside `ScarMoE.session(...)` (compared by identity)."""

    mode: str
    domain: int | None = None
    domains: tuple[int, ...] | None = None
    force: bool | Tensor | None = None
    soft: bool | None = None
    ablate: frozenset[str] = frozenset()
    debug: bool = False
    attention_mask: Tensor | None = None
    decision_window: int = 0
    decision_mask: Tensor | None = None
    brake_force: bool = False
    organs_off: frozenset[str] = frozenset()
    decision_once: bool = False  # `decision_mask` names the rows of the forward that starts a sequence only


@dataclass
class _DomainWeights:
    """Domain weights of the rows of one router / MoE-block call."""

    probs: Tensor  # (C,) one-hot / mixture in explicit mode, (n, C) posterior otherwise: drives the masks
    organ: Tensor | None  # (n, C) per-row organ weights; None in explicit mode (0 / 1 by domain index)
    explicit: int | None
    explicit_domains: tuple[int, ...] | None = None


@dataclass
class _ForwardState:
    """Everything the hooks share during one forward; rebuilt by `begin_forward()`."""

    session: _Session
    training: bool
    soft: bool
    tau_loop: float
    ablate: frozenset[str] = frozenset()  # session ablations plus config.ablate
    locked: frozenset[str] = frozenset()  # domain organs switched off: session organs_off plus config.organs_off
    past_length: int = 0
    position_ids: Tensor | None = None
    attention_mask: Tensor | None = None
    entered: bool = False  # layer l_start has consumed this state
    finished: bool = False  # layer l_end has published outputs / telemetry
    batch_size: int = 0
    seq_len: int = 0
    valid: Tensor | None = None
    u0: Tensor | None = None
    mode_logits: Tensor | None = None
    probs: Tensor | None = None  # (N, C) mode posterior on the anchor device (auto domain only)
    organ_probs: Tensor | None = None  # (N, C) organ weights: the posterior or its one-hot arg-max
    gated_probs: Tensor | None = None  # the same two tensors restricted to the relayed rows
    gated_organ_probs: Tensor | None = None
    explicit: Tensor | None = None  # (C,) one-hot of the explicit domain
    decision: GateDecision | None = None
    capture: ZoneCapture | None = None
    result: RelayResult | None = None
    masks: dict[int, Tensor | None] = field(default_factory=dict)
    aim_layers: set[int] = field(default_factory=set)  # layers whose query projection passed through the aim hook
    organ_evals: int = 0  # domain-organ virtual experts evaluated in pass 0 (counted for the telemetry only)
    telemetry: ScarTelemetry | None = None  # published at l_end; organ layers above the zone still add to it
    wemg_specialist_mass: Tensor | None = None  # (B,) float32 zero-extra-pass W-EMG routing signal
    wemg_dark_room_share: Tensor | None = None  # (B,) float32 zero-extra-pass W-EMG routing signal


@dataclass
class ScarOutputs:
    """Differentiable per-forward outputs for building losses (`scar.last_outputs`).

    The `G` relayed rows are addressed by `rows`, flat indices into `B * T` (`row = b * T + t`). Per-cycle tensors
    are `(T_max, G)` and hold 0 where a row was not active in that cycle (see `active`).

    In the critic role (`falsifier_role == "critic"`) `d_clash`, `brake_gate` and `brake_score` carry a graph to
    the falsifier and `verdict.P / Q` only, never to the answer path; `u_end` and `halt_weights` belong to the
    answer path, `u0`, `u0_all` and `decision_u0` to the entry gate.

    Rows without a critic value (`critic_scope == "decision"`, docs/ARCHITECTURE.md A2): the falsifier stream then runs
    on the decision rows only. For every other row `d_clash` is NaN - never 0 - in each cycle the row was active
    in, and so is its `final_d_clash()`. Code that wants `D_clash` on a row marks it as a decision row
    (`session(decision_mask=...)`).

    Per sequence, `(B,)` on the anchor device - the only quantities calibration, evaluation and escalation read:
    `brake_score`, `brake_alarm` and `decision_u0`. They describe this forward: a forward without decision rows
    (every cached decoding step of `generate()`) reports NaN / False.
    """

    batch_size: int
    seq_len: int
    u0_all: Tensor  # (B, T) entry-gate uncertainty of every token
    mode_logits: Tensor  # (B, T, C) mode-classifier logits
    valid: Tensor | None  # (B, T) non-padding mask (None when no mask reached layer l_start)
    rows: Tensor  # (G,)
    audited: Tensor  # (G,) bool, True for rows relayed by audit sampling only
    u0: Tensor  # (G,)
    u_end: Tensor  # (T_max, G)
    d_clash: Tensor  # (T_max, G)
    active: Tensor  # (T_max, G) bool
    halt_weights: Tensor  # (T_max, G) stopping probabilities p_t (training) / one-hot at the halting cycle
    brake_weight: Tensor  # (G,) what multiplies `kappa * v_brake` in the commit
    cycles: Tensor  # (G,)
    verdict: Tensor  # (G,)
    decision: Tensor | None = None  # (G,) bool: decision rows among the relayed rows
    brake_gate: Tensor | None = None  # (G,) gate value in [0, 1]: 0 outside the brake scope, 1 where forced
    falsifier_role: str = "coupled"
    # (B,) float32: mean over the decision rows of the sequence of the `D_clash` their brake reads (the one of
    # `final_d_clash()`; with `halt_train == "sample"` the one of the sampled cycle, the cycle that is committed).
    # With `brake_pool == "sequence"` the gate of the sequence is the hinge of this score. NaN: no decision row,
    # or no critic value.
    brake_score: Tensor | None = None
    # (B,) bool: the brake gate is open on the sequence (`brake_pool == "row"`: on any of its decision rows), i.e.
    # a decision row carries the verdict `brake`. Under `brake_action == "steer"` the brake term is committed on
    # exactly the sequences with an alarm; under "signal" on none.
    brake_alarm: Tensor | None = None
    decision_u0: Tensor | None = None  # (B,) float32: mean entry-gate `u0` over the decision rows; NaN without
    # Zero-extra-pass W-EMG routing signals over the decision rows (MoE + W-EMG scanned; NaN otherwise):
    wemg_specialist_mass: Tensor | None = None  # (B,) float32
    wemg_dark_room_share: Tensor | None = None  # (B,) float32

    @property
    def num_rows(self) -> int:
        return self.rows.numel()

    def final_d_clash(self) -> Tensor:
        """`D_clash` per relayed row at its halting cycle (hard) or in expectation over `p_t` (training), `(G,)`.

        In the critic role the halting weights are constants here: they belong to the answer path, which a loss on
        `D_clash` must not move. NaN for a row the critic was not run on (see the class docstring).
        """
        weights = self.halt_weights.detach() if self.falsifier_role == "critic" else self.halt_weights
        return (weights * self.d_clash).sum(dim=0)

    def expected_cycles(self) -> Tensor:
        steps = torch.arange(1, self.halt_weights.shape[0] + 1, device=self.halt_weights.device)
        return (self.halt_weights * steps.unsqueeze(-1)).sum(dim=0)

    def to_dense(self, values: Tensor, fill: float = 0.0) -> Tensor:
        """Scatter a `(G,)` tensor to `(B, T)` (differentiable w.r.t. `values`)."""
        flat = torch.full((self.batch_size * self.seq_len,), fill, dtype=values.dtype, device=values.device)
        return flat.index_copy(0, self.rows.to(values.device), values).view(self.batch_size, self.seq_len)


class ScarMoE(nn.Module):
    """SCAR-MoE adapter for a frozen Qwen4 MoE backbone.

    The backbone is never registered as a sub-module: `parameters()` / `state_dict()` only cover the adapter.
    Not thread-safe: the control session and the per-forward state live on the instance.
    `null_space_init` overrides `config.lora_null_space_init` for what the constructor itself builds.

    Optional components (`None` unless the config enables them): `relay_organ` (`relay_organ_experts > 0`), virtual
    experts of the hypothesis stream inside relay cycles, and `aim` (`aim_rank > 0`), a query-only low-rank delta
    on the sequence mixers from `l_start` on. `config.falsifier_role` decides whether the falsifier is a pure
    critic (it reads detached copies and acts through the brake gate only) or coupled to the answer path as in
    legacy, which is what a package saved before legacy loads as.
    """

    # ------------------------------------------------------------------ construction
    def __init__(
        self,
        model: nn.Module,
        config: ScarConfig | None = None,
        atlas: ExpertAtlas | DenseAtlas | None = None,
        *,
        null_space_init: bool | None = None,
    ) -> None:
        super().__init__()
        info = inspect_backbone(model)
        config = ScarConfig.for_model(model) if config is None else config
        config.validate()
        self._check_geometry(info, config)
        if config.relay_mode != "context_replay":
            raise NotImplementedError(
                "relay_mode='full' (re-running the sequence mixers) is an optional cache-free ablation that is not "
                "implemented; use relay_mode='context_replay'."
            )
        self.__dict__["_model"] = model  # bypass nn.Module registration: the backbone is not ours
        self._info = info
        self.config = config
        d, hc, inter = config.hidden_size, config.hc_count, info.intermediate_size
        cycles = max(config.t_max, config.built_t_max or 0)  # per-cycle parameters; `t_max` is only the budget
        null_space = config.lora_null_space_init if null_space_init is None else null_space_init
        self._anchor = torch.device("cpu")

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            if info.is_moe:
                self.atlas: ExpertAtlas | DenseAtlas = ExpertAtlas(
                    config.domains, config.num_layers, config.num_experts, config.top_k, config.l_start
                )
            else:
                self.atlas = DenseAtlas(config.num_layers, inter, config.l_start)
            if atlas is not None:
                self.atlas.copy_from(atlas)
            self.mode_classifier = ModeClassifier(d, hc, config.mode_bottleneck, config.num_domains)
            self.gate = UncertaintyProbe(d, hc, config.probe_rank, config.gate_init_prob)
            self.exit_probe = UncertaintyProbe(d, hc, config.probe_rank, config.gate_init_prob)
            self.bridge: LatentBridge | None = (
                LatentBridge(d, hc, config.bridge_rank, cycles, config.beta_init, config.bridge_init)
                if config.enable_bridge
                else None
            )
            self.anti_repeat = AntiRepeat(config.anti_repeat_gamma, config.anti_repeat_decay)
            self.rho = nn.Parameter(torch.zeros(()))
            if info.is_moe:
                self._allocator: ExpertAllocator | NeuronAllocator = ExpertAllocator(
                    config.num_experts, config.top_k, self.atlas, config.seed
                )
                fork_sets = {
                    layer: self._allocator.allocate(layer, config.falsifier_experts) for layer in config.fork_layers
                }
                self.falsifier: FalsifierOrgan | DenseFalsifierOrgan = FalsifierOrgan(
                    fork_sets,
                    d,
                    inter,
                    config.falsifier_rank,
                    config.falsifier_alpha,
                    config.falsifier_top_k,
                    config.falsifier_cond_rank,
                )
            else:
                self._allocator = NeuronAllocator(inter, self.atlas, config.seed)
                fork_sets = {
                    layer: self._allocator.allocate(layer, config.falsifier_neurons) for layer in config.fork_layers
                }
                self.falsifier = DenseFalsifierOrgan(
                    fork_sets,
                    d,
                    config.falsifier_rank,
                    config.falsifier_alpha,
                    config.falsifier_cond_rank,
                )
            # The relay organ takes the rooms next in line after the falsifier, before any domain organ.
            self.relay_organ: RelayOrgan | DenseRelayOrgan | None = self._build_relay_organ(
                fork_sets, cycles, null_space
            )
            self.verdict = VerdictHead(d, hc, config.clash_dim, config.refine_rank)
            self.brake = EpistemicBrake(config.state_size)
            self.organs = nn.ModuleDict()
            self._organ_layers: dict[int, list[DomainOrgan | DenseDomainOrgan]] = {}
            generator = torch.Generator().manual_seed(config.seed)
            if null_space:
                for layer in config.fork_layers:
                    if info.is_moe:
                        bank = self.falsifier.layer(layer).bank
                        bank.lora.init_read_null_space(info.layers[layer].mlp.experts, generator)
                    else:
                        self.falsifier.layer(layer).lora.init_read_null_space(info.layers[layer].mlp, generator)
            for spec in config.organs:
                self._build_organ(spec, generator, null_space)
            self.aim: AimOrgan | None = self._build_aim()

        self._interceptor = (
            RouterInterceptor([getattr(layer.mlp, "gate", None) for layer in info.layers]) if info.is_moe else None
        )
        self._relay = LatentRelay(
            info.layers,
            (config.l_start, config.l_fork, config.l_end),
            config.num_experts,
            config.top_k,
            info.norm_topk_prob,
            bridge=self.bridge,
            anti_repeat=self.anti_repeat,
            falsifier=self.falsifier,
            verdict=self.verdict,
            brake=self.brake,
            exit_probe=self.exit_probe,
            relay_organ=self.relay_organ,
            has_hyper_connections=info.has_hyper_connections,
            is_moe=info.is_moe,
        )
        self._generator = torch.Generator().manual_seed(config.seed)
        self._handles: list[RemovableHandle] = []
        self._organ_aim_handles: dict[str, list[RemovableHandle]] = {}
        self._frozen: list[tuple[nn.Parameter, bool]] = []
        self._session = self._make_session(config.default_mode)
        self._state: _ForwardState | None = None
        self._cost = self._active_param_cost()
        self.last_outputs: ScarOutputs | None = None
        self.last_telemetry: ScarTelemetry | None = None
        self.last_trace: RelayTrace | None = None
        config.built_t_max = cycles  # persisted: a package saved after `t_max` was lowered must rebuild this bridge
        self.eval()

    @staticmethod
    def _check_geometry(info: BackboneInfo, config: ScarConfig) -> None:
        expected = (info.num_layers, info.hidden_size, info.num_experts, info.top_k, info.hc_count, info.mlp_kind)
        got = (config.num_layers, config.hidden_size, config.num_experts, config.top_k, config.hc_count, config.mlp_kind)
        if expected != got:
            raise ValueError(
                "ScarConfig does not match the backbone: "
                f"(num_layers, hidden_size, num_experts, top_k, hc_count, mlp_kind) is {got} in the config "
                f"but {expected} in the model. Use ScarConfig.for_model(model)."
            )
        limit = min(info.hidden_size, info.intermediate_size)
        ranks = [("falsifier", config.falsifier_rank), *((s.name, s.rank) for s in config.organs)]
        if (info.is_moe and config.relay_organ_experts) or (not info.is_moe and config.relay_organ_neurons):
            ranks.append(("relay_organ", config.relay_organ_rank))
        for name, rank in ranks:
            if rank > limit:
                raise ValueError(f"LoRA rank of {name!r} ({rank}) exceeds the MLP dimensions ({limit})")
        in_zone = sorted(set(ple_layers(info)) & set(config.zone_layers))
        if in_zone:
            raise ValueError(
                f"the relay zone [{config.l_start}, {config.l_end}] contains PLE layers {in_zone}; the per-layer "
                "embedding injection cannot be replayed exactly, so the zone must start above them "
            )

    @classmethod
    def attach(cls, model: nn.Module, config: ScarConfig | None = None, atlas: ExpertAtlas | None = None) -> ScarMoE:
        """Build an adapter for `model`, freeze the backbone and install the hooks (identity at init)."""
        scar = cls(model, config, atlas)
        scar.reattach()
        return scar

    @property
    def model(self) -> nn.Module:
        return self.__dict__["_model"]

    @property
    def info(self) -> BackboneInfo:
        return self._info

    @property
    def is_attached(self) -> bool:
        return bool(self._handles)

    # ------------------------------------------------------------------ hook lifecycle
    def reattach(self) -> ScarMoE:
        """Install the hooks of this adapter (after `detach()` or manual construction)."""
        if self.is_attached:
            raise RuntimeError("this SCAR-MoE adapter is already attached")
        register_adapter(self._info.decoder, self)
        try:
            self._frozen = [(parameter, parameter.requires_grad) for parameter in self.model.parameters()]
            for parameter, _ in self._frozen:
                parameter.requires_grad_(False)
            self.to_backbone_devices()
            self._install_hooks()
        except Exception:
            self.detach()
            raise
        return self

    def _install_hooks(self) -> None:
        info, cfg, handles = self._info, self.config, self._handles
        layers = info.layers
        handles.append(info.decoder.register_forward_pre_hook(self._on_decoder_pre, with_kwargs=True))
        handles.append(info.decoder.register_forward_hook(self._on_decoder_post, always_call=True))
        handles.append(layers[0].register_forward_pre_hook(self._on_first_layer))
        for index in range(cfg.l_start, cfg.num_layers):
            handles.append(layers[index].mlp.register_forward_hook(partial(self._on_mlp, index), with_kwargs=True))
        for index in cfg.zone_layers:
            layer = layers[index]
            if info.has_hyper_connections:
                handles.append(layer.attn_hyper_connection.register_forward_hook(partial(self._on_attn_gate, index)))
                handles.append(layer.mlp_hyper_connection.register_forward_hook(partial(self._on_mlp_gate, index)))
            handles.append(sequence_mixer(layer).register_forward_hook(partial(self._on_mixer, index)))
        if self.aim is not None:
            for index in self.aim.layer_indices():
                projection = query_projection(layers[index]).module
                handles.append(projection.register_forward_hook(partial(self._on_query_projection, index)))
        for organ in self.organs.values():
            if organ.aim is not None:
                self._install_organ_aim_hooks(organ)
        handles.append(layers[cfg.l_start].register_forward_pre_hook(self._on_zone_start, with_kwargs=True))
        handles.append(layers[cfg.l_end].register_forward_hook(self._on_zone_end))
        if self._interceptor is not None:
            self._interceptor.context = self._route_context
            self._interceptor.install()

    def _install_organ_aim_hooks(self, organ: DomainOrgan | DenseDomainOrgan) -> None:
        if organ.aim is None:
            return
        self._remove_organ_aim_hooks(organ.name)
        handles: list[RemovableHandle] = []
        for layer_idx in organ.aim.layer_indices():
            projs = token_mixing_projections(self._info.layers[layer_idx], organ.spec.aim_targets)
            aim_layer = organ.aim.layer(layer_idx)
            assert aim_layer is not None
            for proj_name in aim_layer.proj_names:
                mod = projs[proj_name]
                handles.append(mod.register_forward_hook(partial(self._on_organ_aim, organ.name, layer_idx, proj_name)))
        self._organ_aim_handles[organ.name] = handles

    def _remove_organ_aim_hooks(self, organ_name: str) -> None:
        for h in self._organ_aim_handles.pop(organ_name, []):
            h.remove()

    def detach(self) -> None:
        """Remove every hook and restore the backbone's `requires_grad` flags; the model is the original again."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        for name in list(self._organ_aim_handles):
            self._remove_organ_aim_hooks(name)
        if self._interceptor is not None:
            self._interceptor.remove()
            self._interceptor.context = None
        for parameter, flag in self._frozen:
            parameter.requires_grad_(flag)
        self._frozen = []
        self._state = None
        unregister_adapter(self._info.decoder, self)

    def to_backbone_devices(self) -> ScarMoE:
        """Move every adapter component to the device of the layer it acts on (parameters stay float32).

        Relay state and the heads that read it live on the anchor device, the device of layer `l_end` (A12).
        """
        layers, cfg = self._info.layers, self.config
        devices = {index: module_device(layer) for index, layer in enumerate(layers)}
        start, anchor = devices[cfg.l_start], devices[cfg.l_end]
        self._anchor = anchor
        self._relay.devices = {index: devices[index] for index in cfg.zone_layers}
        for module in (self.gate, self.mode_classifier):
            module.to(start)
        for module in (self.atlas, self.bridge, self.anti_repeat, self.exit_probe, self.verdict, self.brake):
            if module is not None:
                module.to(anchor)
        self.rho.data = self.rho.data.to(anchor)
        for index in self.falsifier.layer_indices():
            self.falsifier.layer(index).to(devices[index])
        for organ in self.organs.values():
            for index in organ.layer_indices():
                organ.layer(index).to(devices[index])
            if organ.aim is not None:
                for index in organ.aim.layer_indices():
                    organ.aim.layer(index).to(devices[index])
        if self.relay_organ is not None:
            for index in self.relay_organ.layer_indices():
                self.relay_organ.layers[str(index)].to(devices[index])
            self.relay_organ.gain.data = self.relay_organ.gain.data.to(anchor)
        if self.aim is not None:
            for index in self.aim.layer_indices():
                self.aim.layer(index).to(devices[index])
        return self

    # ------------------------------------------------------------------ control modes
    def _make_session(
        self,
        mode: str,
        *,
        domain: str | None = None,
        force_relay_mask: bool | Tensor | None = None,
        attention_mask: Tensor | None = None,
        soft: bool | None = None,
        ablate: Iterable[str] | str = (),
        debug: bool = False,
        decision_window: int | None = None,
        decision_mask: Tensor | None = None,
        brake_force: bool = False,
        organs_off: Iterable[str] | str = (),
        decision_once: bool = False,
    ) -> _Session:
        name, tagged = parse_mode(mode)
        if tagged is not None and domain is not None and tagged != domain:
            raise ValueError(f"conflicting domains: mode {mode!r} versus domain={domain!r}")
        domain = tagged if tagged is not None else domain
        if name == "core" and domain is None:
            raise ValueError("control mode 'core' needs a domain, e.g. session(mode='core=logic')")
        if domain is not None:
            if "+" in domain:
                parts = [part.strip() for part in domain.split("+")]
                if any(not part for part in parts) or len(set(parts)) != len(parts):
                    raise ValueError(
                        f"invalid multi-domain specification {domain!r}; expected distinct '+'-joined domains"
                    )
                domain_indices: tuple[int, ...] | None = tuple(self.config.domain_index(part) for part in parts)
                index: int | None = domain_indices[0]
            else:
                index = self.config.domain_index(domain)
                domain_indices = (index,)
        else:
            index = None
            domain_indices = None
        ablations = frozenset([ablate] if isinstance(ablate, str) else ablate)
        if ablations - ABLATIONS:
            raise ValueError(f"unknown ablations {sorted(ablations - ABLATIONS)}; choose from {sorted(ABLATIONS)}")
        if force_relay_mask is not None:
            if name == "fast":
                raise ValueError("mode 'fast' never runs the relay; force_relay_mask cannot be combined with it")
            if isinstance(force_relay_mask, Tensor):
                if force_relay_mask.ndim != 2:
                    raise ValueError("force_relay_mask must be a boolean (B, T) tensor, True or False")
            elif not isinstance(force_relay_mask, bool):
                raise TypeError("force_relay_mask must be a boolean (B, T) tensor, True or False")
        if attention_mask is not None and (not isinstance(attention_mask, Tensor) or attention_mask.ndim != 2):
            raise ValueError("attention_mask must be a (B, T) tensor")
        window = 0 if decision_window is None else decision_window
        if isinstance(window, bool) or not isinstance(window, Integral) or window < 0:
            raise ValueError(f"decision_window must be a non-negative integer or None, got {decision_window!r}")
        window = int(window)
        if decision_mask is not None and (not isinstance(decision_mask, Tensor) or decision_mask.ndim != 2):
            raise ValueError("decision_mask must be a boolean (B, T) tensor")
        if window and decision_mask is not None:
            raise ValueError("decision_window and decision_mask both name the decision rows; pass one of them")
        if not isinstance(decision_once, bool):
            raise TypeError(f"decision_once must be True or False, got {decision_once!r}")
        if decision_once and decision_mask is None:
            raise ValueError(
                "decision_once says that `decision_mask` names the rows of the forward that starts a sequence: pass "
                "the mask with it (decision_window marks that forward only by itself)"
            )
        deciding = bool(window) or decision_mask is not None
        if deciding and name == "fast":
            raise ValueError("mode 'fast' never runs the relay; decision rows cannot be combined with it")
        if brake_force and not deciding:
            raise ValueError(
                "brake_force opens the brake gate on decision rows only: pass decision_window or decision_mask too"
            )
        locked = frozenset([organs_off] if isinstance(organs_off, str) else organs_off)
        unmounted = sorted(locked - set(self.organs))
        if unmounted:
            raise ValueError(f"organs_off names organs that are not mounted: {unmounted}; mounted: {list(self.organs)}")
        return _Session(
            name, index, domain_indices, force_relay_mask, soft, ablations, debug, attention_mask, window,
            decision_mask, bool(brake_force), locked, decision_once,
        )

    @contextmanager
    def session(
        self,
        mode: str | None = None,
        *,
        domain: str | None = None,
        force_relay_mask: bool | Tensor | None = None,
        attention_mask: Tensor | None = None,
        soft: bool | None = None,
        ablate: Iterable[str] | str = (),
        debug: bool = False,
        decision_window: int | None = None,
        decision_mask: Tensor | None = None,
        brake_force: bool = False,
        organs_off: Iterable[str] | str = (),
        decision_once: bool = False,
    ) -> Iterator[ScarMoE]:
        """Run the forwards inside the block under a control mode.

        mode:             `"auto"`, `"core=<domain>"`, `"strict_causal"`, `"fast"` or `"off"` (default: config).
        domain:           explicit domain for the masks / organs (implied by `core=<domain>`).
        force_relay_mask: `(B, T)` bool tensor forcing the relay on exactly those tokens (it must match the shape
                          of every forward in the block), `True` for all tokens, `False` for none.
        attention_mask:   `(B, >= T)` padding mask; padded tokens are never relayed. Only needed when the mask does
                          not reach layer `l_start` (e.g. when the decoder layers are driven directly).
        soft:             override soft (training) versus hard (inference) halting; default follows `self.training`.
        ablate:           subset of {"masks", "organs", "hint", "bridge", "anti_repeat", "falsifier",
                          "relay_organ", "aim", "brake"}, added to `config.ablate`.
        debug:            keep a detached `RelayTrace` of the relay in `self.last_trace`.
        decision_window:  `K`: the last `K` non-padding positions of every forward that starts a sequence (no
                          tokens in the cache yet, more than one token) are decision rows. Later decoding steps of
                          `generate()` have none.
        decision_mask:    `(B, T)` bool tensor naming the decision rows explicitly (it must match the shape of
                          every forward in the block); for harnesses that drive the layers directly and for
                          training. Mutually exclusive with `decision_window`.
        decision_once:    with `decision_mask`: the mask names the decision rows of the forward that starts a
                          sequence (nothing processed before it; its shape must match that forward), and a
                          forward that continues from the cache has no decision rows instead of a shape error.
                          This is the explicit form of `decision_window` for a whole `generate()` call, e.g.
                          for a generation continued from prompt + the tokens written so far, whose decision
                          rows are still the last tokens of the prompt.
        brake_force:      open the brake gate fully on the decision rows, whatever their `D_clash` (used to train
                          `v_brake`).
        organs_off:       names of mounted domain organs to lock for these forwards, added to `config.organs_off`
                          (see `set_organ_locked`). A locked organ contributes exactly nothing and is not evaluated,
                          in pass 0 and in the relay: the output is the one of an adapter without it.

        Decision rows are always relayed, and with `config.brake_scope == "decision"` they are the only rows the
        brake acts on. With `config.critic_scope == "decision"` they are also the only rows that get a `D_clash`,
        and with `config.brake_pool == "sequence"` the brake takes one decision per sequence from their mean.
        """
        new = self._make_session(
            self.config.default_mode if mode is None else mode,
            domain=domain,
            force_relay_mask=force_relay_mask,
            attention_mask=attention_mask,
            soft=soft,
            ablate=ablate,
            debug=debug,
            decision_window=decision_window,
            decision_mask=decision_mask,
            brake_force=brake_force,
            organs_off=organs_off,
            decision_once=decision_once,
        )
        previous, self._session = self._session, new
        try:
            yield self
        finally:
            self._session = previous

    @contextmanager
    def governed_session(
        self,
        decision: Any,
        *,
        organ_domain: str | None = None,
        **extra: Any,
    ) -> Iterator[ScarMoE]:
        """Run forwards under a `GovernorDecision` from `EpistemicGovernor`, preventing Depth-1 Relay Overshoot.

        - `HALT_TOKEN_0` -> `mode="off"`
        - `DIRECT_OFF` -> `relay_cycles=0` (`mode="fast"`, or `core=<organ_domain>` with `force_relay_mask=False`)
        - `ESCALATE_COT` -> activates Latent Relay with `t_max = min(decision.relay_cycles, built_t_max)`
        """
        route = getattr(decision, "route", "ESCALATE_COT")
        prev_t_max = self.config.t_max
        kwargs: dict[str, Any] = dict(extra)
        if getattr(decision, "abstain", False) or route == "HALT_TOKEN_0":
            kwargs.setdefault("mode", "off")
        elif route == "DIRECT_OFF":
            if organ_domain:
                kwargs.setdefault("mode", f"core={organ_domain}")
                kwargs.setdefault("force_relay_mask", False)
            else:
                kwargs.setdefault("mode", "fast")
        else:
            mode = f"core={organ_domain}" if organ_domain else getattr(decision, "session_mode", "auto")
            kwargs.setdefault("mode", mode)
            cycles = int(getattr(decision, "relay_cycles", prev_t_max))
            if cycles > 0:
                cap = self.config.built_t_max if self.config.built_t_max is not None else prev_t_max
                self.config.t_max = max(1, min(cycles, int(cap)))
                kwargs.setdefault("force_relay_mask", bool(getattr(decision, "force_relay_mask", True)))
            else:
                kwargs.setdefault("force_relay_mask", False)
        try:
            with self.session(**kwargs):
                yield self
        finally:
            self.config.t_max = prev_t_max

    def set_mode(self, mode: str, *, domain: str | None = None) -> None:
        """Persistently change the control mode used outside `session(...)` blocks."""
        self._session = self._make_session(mode, domain=domain)

    def seed(self, seed: int) -> None:
        """Restart the adapter's random stream: training exploration, `relay_max_rows` subsampling, sampled halting.

        Parameter initialisation and expert allocation keep following `config.seed`; audit sampling is a hash of
        the token position and `config.audit_seed` and draws nothing from this stream.
        """
        self._generator.manual_seed(int(seed))

    @staticmethod
    def parse_control(text: str) -> tuple[str, str | None]:
        """Strip `<|scar:...|>` tags from `text`; return `(clean_text, mode)` (the last tag wins, `None` if absent)."""
        mode: str | None = None
        for raw in _CONTROL_TAG.findall(text):
            name, domain = parse_mode(raw)
            if name == "core" and domain is None:
                raise ValueError("control tag <|scar:core=...|> needs a domain")
            mode = f"{name}={domain}" if domain is not None else name
        return _CONTROL_TAG.sub("", text), mode

    # ------------------------------------------------------------------ parameters
    def parameters_by_group(self) -> dict[str, list[nn.Parameter]]:
        """Named parameter groups for staged training."""
        mask_params: list[nn.Parameter] = (
            [self.atlas.alpha, self.atlas.delta_mask, *self.mode_classifier.parameters()]
            if isinstance(self.atlas, ExpertAtlas)
            else list(self.mode_classifier.parameters())
        )
        groups: dict[str, list[nn.Parameter]] = {
            "masks": mask_params,
            "gate": [*self.gate.parameters(), *self.exit_probe.parameters()],
            "bridge": [] if self.bridge is None else list(self.bridge.parameters()),
            "anti_repeat": list(self.anti_repeat.parameters()),
            "commit": [self.rho],
            "falsifier": list(self.falsifier.parameters()),
            "verdict": list(self.verdict.parameters()),
            "brake": list(self.brake.parameters()),
        }
        if self.relay_organ is not None:
            groups["relay_organ"] = list(self.relay_organ.parameters())
        if self.aim is not None:
            groups["aim"] = list(self.aim.parameters())
        for name, organ in self.organs.items():
            groups[f"organ:{name}"] = list(organ.parameters())
        return groups

    def parameters_named(self, *patterns: str) -> list[nn.Parameter]:
        """Adapter parameters whose name matches one of the shell-style `patterns` (`fnmatch`, case-sensitive).

        Names are those of `named_parameters()`: `"rho"`, `"bridge.*"`, `"verdict.[PQ]"`, `"relay_organ.gain"`,
        `"aim.layers.*.B"`, `"falsifier.layers.3?.bank.lora.*"`, ... Each parameter is returned once, in
        declaration order; a pattern that matches nothing raises `KeyError`.
        """
        named = list(self.named_parameters())
        unmatched = [pattern for pattern in patterns if not any(fnmatchcase(name, pattern) for name, _ in named)]
        if unmatched:
            raise KeyError(f"no adapter parameter matches {unmatched}; see `named_parameters()` for the names")
        return [
            parameter for name, parameter in named if any(fnmatchcase(name, pattern) for pattern in patterns)
        ]

    def set_trainable(self, groups: Iterable[str] | str | None) -> list[nn.Parameter]:
        """Enable gradients for exactly the named groups (`"all"` for everything, `None` / empty for nothing)."""
        available = self.parameters_by_group()
        if groups is None:
            wanted: set[str] = set()
        elif isinstance(groups, str):
            wanted = set(available) if groups == "all" else {groups}
        else:
            wanted = set(groups)
        unknown = wanted - set(available)
        if unknown:
            raise KeyError(f"unknown parameter groups {sorted(unknown)}; available: {sorted(available)}")
        trainable: list[nn.Parameter] = []
        for name, parameters in available.items():
            for parameter in parameters:
                parameter.requires_grad_(name in wanted)
            if name in wanted:
                trainable.extend(parameters)
        return trainable

    def ortho_loss(self) -> Tensor:
        """Orthogonality regulariser over the falsifier, the relay organ and every mounted organ ."""
        if self._info.is_moe:
            layers: dict[int, list[Any]] = {}
            for index in self.falsifier.layer_indices():
                layers.setdefault(index, []).append(self.falsifier.layer(index).bank.lora)
            if self.relay_organ is not None:
                for index in self.relay_organ.layer_indices():
                    layers.setdefault(index, []).append(self.relay_organ.bank(index).lora)
            for organ in self.organs.values():
                for index in organ.layer_indices():
                    layers.setdefault(index, []).append(organ.layer(index).bank.lora)
            return ortho_loss(layers, {index: self._info.layers[index].mlp.experts for index in layers})
        dense_layers: dict[int, list[Any]] = {}
        for index in self.falsifier.layer_indices():
            dense_layers.setdefault(index, []).append(self.falsifier.layer(index).lora)
        if self.relay_organ is not None:
            for index in self.relay_organ.layer_indices():
                dense_layers.setdefault(index, []).append(self.relay_organ.bank(index))
        for organ in self.organs.values():
            for index in organ.layer_indices():
                dense_layers.setdefault(index, []).append(organ.layer(index).lora)
        return ortho_loss(dense_layers, {index: self._info.layers[index].mlp for index in dense_layers})

    # ------------------------------------------------------------------ atlas, W-EMG and organs
    def atlas_builder(self, domains: Sequence[str] | None = None) -> AtlasBuilder:
        """Stage-I cartographer bound to the backbone (records base routing even while attached)."""
        cfg = self.config
        return AtlasBuilder(
            self.model,
            cfg.domains if domains is None else domains,
            l_start=cfg.l_start,
            delta=cfg.log_ratio_delta,
            eps_dormant=cfg.eps_dormant,
        )

    def set_atlas(self, atlas: ExpertAtlas | DenseAtlas, masks: bool = False) -> None:
        """Adopt the statistics of an atlas (and, with `masks`, its mask values on MoE).

        Mounted organs keep their experts / neurons; organs added afterwards are allocated from the new ranking.
        """
        if isinstance(self.atlas, ExpertAtlas) and isinstance(atlas, ExpertAtlas):
            self.atlas.copy_from(atlas, masks=masks)
        elif isinstance(self.atlas, DenseAtlas) and isinstance(atlas, DenseAtlas):
            self.atlas.copy_from(atlas)
        else:
            raise TypeError(f"cannot copy {type(atlas).__name__} into {type(self.atlas).__name__}")

    def scan_wemg(
        self,
        *,
        layers: Sequence[int] | None = None,
        vocab_chunk: int = 16384,
        reallocate_untrained: bool = False,
    ) -> MoeAnatomy | DenseAnatomy:
        """Run a zero-inference W-EMG static weight scan and populate `self.atlas` (0 forward passes, 0 tokens).

        Populates the W-EMG safety ranking (`graft_order`) so all organs added afterwards automatically land in
        Dark-Purple Safe Rooms (MoE) or safe late-half neurons (dense SwiGLU), and enables zero-extra-pass
        `wemg_specialist_mass` / `wemg_dark_room_share` routing signals on MoE backbones.
        """
        chosen = list(range(self.config.l_start, self.config.num_layers)) if layers is None else list(layers)
        anatomy = scan_anatomy(self.model, layers=chosen, vocab_chunk=vocab_chunk)
        self.atlas.set_wemg(anatomy)
        if reallocate_untrained and not self.organs:
            # Refresh falsifier / relay_organ allocations before training if requested.
            info, cfg = self._info, self.config
            if info.is_moe:
                for layer in self.falsifier.layer_indices():
                    chosen = self._allocator.allocate(layer, cfg.falsifier_experts)
                    self.falsifier.layer(layer).bank.expert_index.copy_(
                        torch.tensor(chosen, dtype=torch.long, device=self.falsifier.layer(layer).bank.expert_index.device)
                    )
                if self.relay_organ is not None:
                    for layer in self.relay_organ.layer_indices():
                        taken = set(self.falsifier.expert_index(layer).tolist()) if str(layer) in self.falsifier.layers else set()
                        chosen = self._allocator.allocate(layer, cfg.relay_organ_experts, taken)
                        self.relay_organ.bank(layer).expert_index.copy_(
                            torch.tensor(chosen, dtype=torch.long, device=self.relay_organ.bank(layer).expert_index.device)
                        )
            else:
                for layer in self.falsifier.layer_indices():
                    chosen = self._allocator.allocate(layer, cfg.falsifier_neurons)
                    self.falsifier.layer(layer).lora.neuron_index.copy_(
                        torch.tensor(chosen, dtype=torch.long, device=self.falsifier.layer(layer).lora.neuron_index.device)
                    )
                if self.relay_organ is not None:
                    for layer in self.relay_organ.layer_indices():
                        taken = set(self.falsifier.neuron_index(layer).tolist()) if str(layer) in self.falsifier.layers else set()
                        chosen = self._allocator.allocate(layer, cfg.relay_organ_neurons, taken)
                        self.relay_organ.bank(layer).neuron_index.copy_(
                            torch.tensor(chosen, dtype=torch.long, device=self.relay_organ.bank(layer).neuron_index.device)
                        )
        return anatomy

    def inspect_organ(self, name: str, *, tokenizer: Any = None, top_k: int = 8) -> dict[str, Any]:
        """Zero-inference W-EMG readout of a mounted domain organ (`gamma_f * dW_down` onto `W_U`)."""
        if name not in self.organs:
            raise KeyError(f"no organ named {name!r} is mounted")
        return inspect_organ_wemg(self, name, tokenizer=tokenizer, top_k=top_k)

    def _reserved(self, layer: int) -> set[int]:
        taken: set[int] = set()
        if str(layer) in self.falsifier.layers:
            idx = self.falsifier.expert_index(layer) if self._info.is_moe else self.falsifier.neuron_index(layer)
            taken.update(idx.tolist())
        if self.relay_organ is not None and str(layer) in self.relay_organ.layers:
            idx = self.relay_organ.expert_index(layer) if self._info.is_moe else self.relay_organ.neuron_index(layer)
            taken.update(idx.tolist())
        for organ in self.organs.values():
            organ_layer = organ.layer(layer)
            if organ_layer is not None:
                idx = organ_layer.expert_index if self._info.is_moe else organ_layer.neuron_index
                taken.update(idx.tolist())
        return taken

    def _build_relay_organ(
        self, fork_sets: dict[int, list[int]], cycles: int, null_space: bool
    ) -> RelayOrgan | DenseRelayOrgan | None:
        """The relay organ on the safest rooms the falsifier left free, initialised from its own stream."""
        cfg, info = self.config, self._info
        relay_mode = "delta" if cfg.organ_mode == "aim_wemg_delta" else cfg.organ_mode
        if info.is_moe:
            if not cfg.relay_organ_experts:
                return None
            sets = {
                layer: self._allocator.allocate(layer, cfg.relay_organ_experts, fork_sets.get(layer, ()))
                for layer in cfg.zone_layers
            }
            seed = cfg.seed + _RELAY_ORGAN_SEED
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                organ: RelayOrgan | DenseRelayOrgan = RelayOrgan(
                    sets,
                    cfg.hidden_size,
                    info.intermediate_size,
                    cfg.relay_organ_rank,
                    cfg.relay_organ_alpha,
                    cfg.relay_organ_top_k,
                    cycles,
                    mode=relay_mode,
                )
                if null_space:
                    generator = torch.Generator().manual_seed(seed)
                    for layer in sets:
                        organ.bank(layer).lora.init_read_null_space(info.layers[layer].mlp.experts, generator)
            return organ
        if not cfg.relay_organ_neurons:
            return None
        sets = {
            layer: self._allocator.allocate(layer, cfg.relay_organ_neurons, fork_sets.get(layer, ()))
            for layer in cfg.zone_layers
        }
        seed = cfg.seed + _RELAY_ORGAN_SEED
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            organ = DenseRelayOrgan(
                sets,
                cfg.hidden_size,
                cfg.relay_organ_rank,
                cfg.relay_organ_alpha,
                cycles,
                mode=relay_mode,
            )
            if null_space:
                generator = torch.Generator().manual_seed(seed)
                for layer in sets:
                    organ.bank(layer).init_read_null_space(info.layers[layer].mlp, generator)
        return organ

    def _build_aim(self) -> AimOrgan | None:
        """One query-only aim layer per decoder layer from `l_start` on, initialised from its own stream."""
        cfg, info = self.config, self._info
        if not cfg.aim_rank:
            return None
        layers: dict[int, AimLayer] = {}
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg.seed + _AIM_SEED)
            for index in range(cfg.l_start, cfg.num_layers):
                projection = query_projection(info.layers[index])
                layers[index] = AimLayer(
                    projection.in_features,
                    projection.num_heads,
                    projection.block,
                    projection.head_dim,
                    cfg.aim_rank,
                    cfg.aim_alpha,
                    head_gate=projection.kind == "attention",
                )
        return AimOrgan(layers)

    def _build_organ_aim(self, spec: OrganSpec) -> LockableAim | None:
        if spec.aim_rank <= 0:
            return None
        info, cfg = self._info, self.config
        aim_layers = spec.resolved_aim_layers(cfg)
        spec.aim_layers = list(aim_layers)
        alpha = spec.aim_alpha if spec.aim_alpha > 0.0 else float(2 * spec.aim_rank)
        spec.aim_alpha = alpha
        built: dict[int, LockableAimLayer] = {}
        for l_idx in aim_layers:
            projs = token_mixing_projections(info.layers[l_idx], spec.aim_targets)
            if not projs:
                continue
            shapes = {p_name: (int(mod.out_features), int(mod.in_features)) for p_name, mod in projs.items()}
            built[l_idx] = LockableAimLayer(shapes, spec.aim_rank, alpha)
        return LockableAim(built) if built else None

    def _build_organ(
        self, spec: OrganSpec, generator: torch.Generator, null_space: bool
    ) -> DomainOrgan | DenseDomainOrgan:
        cfg, info = self.config, self._info
        if cfg.organ_mode == "aim_wemg_delta" and spec.aim_rank <= 0:
            spec.aim_rank = 4
            spec.aim_alpha = 8.0
        organ_aim = self._build_organ_aim(spec)
        if info.is_moe:
            sets = {
                layer: self._allocator.allocate(layer, spec.experts_per_layer, self._reserved(layer))
                for layer in spec.resolved_layers(cfg)
            }
            spec.layers = sorted(sets)  # make the spec self-contained (organ files outlive the zone they came from)
            organ: DomainOrgan | DenseDomainOrgan = DomainOrgan(
                spec,
                cfg.domain_index(spec.domain),
                sets,
                cfg.hidden_size,
                info.intermediate_size,
                mode=cfg.organ_mode,
                aim=organ_aim,
            )
            if null_space:
                for layer in sets:
                    organ.layer(layer).bank.lora.init_read_null_space(info.layers[layer].mlp.experts, generator)
        else:
            count = spec.neurons_per_layer if spec.neurons_per_layer > 0 else max(1, min(128, info.intermediate_size // 4))
            spec.neurons_per_layer = count
            sets = {
                layer: self._allocator.allocate(layer, count, self._reserved(layer))
                for layer in spec.resolved_layers(cfg)
            }
            spec.layers = sorted(sets)
            organ = DenseDomainOrgan(
                spec,
                cfg.domain_index(spec.domain),
                sets,
                cfg.hidden_size,
                mode=cfg.organ_mode,
                aim=organ_aim,
            )
            if null_space:
                for layer in sets:
                    organ.layer(layer).lora.init_read_null_space(info.layers[layer].mlp, generator)
        self.organs[spec.name] = organ
        self._index_organs()
        return organ

    def _index_organs(self) -> None:
        index: dict[int, list[DomainOrgan | DenseDomainOrgan]] = {}
        for organ in self.organs.values():
            for layer in organ.layer_indices():
                index.setdefault(layer, []).append(organ)
        self._organ_layers = index

    def check_expert_sets(self) -> None:
        """Raise if two organs (or an organ and the falsifier or the relay organ) share a room at some layer."""
        limit = self.config.num_experts if self._info.is_moe else self._info.intermediate_size
        for layer in range(self.config.num_layers):
            seen: set[int] = set()
            if self._info.is_moe:
                sets = [self.falsifier.expert_index(layer).tolist()] if str(layer) in self.falsifier.layers else []
                if self.relay_organ is not None and str(layer) in self.relay_organ.layers:
                    sets.append(self.relay_organ.expert_index(layer).tolist())
                sets += [organ.layer(layer).expert_index.tolist() for organ in self._organ_layers.get(layer, [])]
            else:
                sets = [self.falsifier.neuron_index(layer).tolist()] if str(layer) in self.falsifier.layers else []
                if self.relay_organ is not None and str(layer) in self.relay_organ.layers:
                    sets.append(self.relay_organ.neuron_index(layer).tolist())
                sets += [organ.layer(layer).neuron_index.tolist() for organ in self._organ_layers.get(layer, [])]
            for indices in sets:
                if not indices:
                    continue
                if seen & set(indices) or max(indices) >= limit or min(indices) < 0:
                    kind = "expert" if self._info.is_moe else "neuron"
                    raise ValueError(f"layer {layer}: organ {kind} sets overlap or are out of range")
                seen.update(indices)

    def add_organ(
        self,
        name: str,
        domain: str,
        *,
        rank: int = 8,
        alpha: float = 16.0,
        experts_per_layer: int = 4,
        top_k: int = 2,
        layers: Sequence[int] | None = None,
        neurons_per_layer: int = 0,
        aim_rank: int = 0,
        aim_alpha: float = 0.0,
        aim_layers: Sequence[int] | None = None,
        aim_targets: Sequence[str] | None = None,
        router_bias: bool = False,
        null_space_init: bool | None = None,
    ) -> DomainOrgan | DenseDomainOrgan:
        """Mount a new domain organ (identity at init) on rooms disjoint from every other organ.

        On MoE backbones, rooms are the safest free experts (`atlas.graft_order`); on dense SwiGLU backbones,
        rooms are the safest free neurons (`DenseAtlas.graft_order`, `neurons_per_layer` per layer).
        When `config.organ_mode == "aim_wemg_delta"` (or `aim_rank > 0`), also mounts a co-locked `LockableAim`
        token-mixing sub-circuit sharing the exact same binary gate `g_o` (hard short-circuit I5).
        """
        if name in self.organs:
            raise ValueError(f"an organ named {name!r} is already mounted")
        if not self._info.is_moe and neurons_per_layer == 0:
            neurons_per_layer = max(1, min(128, self._info.intermediate_size // 4))
        if self.config.organ_mode == "aim_wemg_delta" and aim_rank == 0:
            aim_rank = 4
            aim_alpha = 8.0
        elif aim_rank > 0 and aim_alpha <= 0.0:
            aim_alpha = float(2 * aim_rank)
        spec = OrganSpec(
            name=name,
            domain=domain,
            rank=rank,
            alpha=alpha,
            experts_per_layer=experts_per_layer,
            top_k=top_k,
            layers=None if layers is None else list(layers),
            neurons_per_layer=neurons_per_layer,
            aim_rank=aim_rank,
            aim_alpha=aim_alpha,
            aim_layers=None if aim_layers is None else list(aim_layers),
            aim_targets=None if aim_targets is None else list(aim_targets),
            router_bias=bool(router_bias),
        )
        spec.validate(self.config)
        if rank > min(self._info.hidden_size, self._info.intermediate_size):
            raise ValueError(f"LoRA rank of {name!r} ({rank}) exceeds the MLP dimensions of the backbone")
        seed = self.config.seed + 7919 * (len(self.organs) + 1)
        null_space = self.config.lora_null_space_init if null_space_init is None else null_space_init
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            organ = self._build_organ(spec, torch.Generator().manual_seed(seed), null_space)
        self.config.organs.append(spec)
        if self.is_attached:
            self.to_backbone_devices()
            if organ.aim is not None:
                self._install_organ_aim_hooks(organ)
        return organ

    def remove_organ(self, name: str) -> None:
        """Unmount an organ; its experts / neurons become available again and its Aim hooks are removed."""
        if name not in self.organs:
            raise KeyError(f"no organ named {name!r} is mounted")
        self._remove_organ_aim_hooks(name)
        del self.organs[name]
        self.config.organs = [spec for spec in self.config.organs if spec.name != name]
        self.config.organs_off = [locked for locked in self.config.organs_off if locked != name]
        self._index_organs()

    def aim_reg_loss(self, organs: Iterable[str] | None = None) -> Tensor:
        """Collateral PPL guard regulariser `sum_o sum_{l,p} ||(alpha/r) B_{o,p}^{(l)} A_{o,p}^{(l)}||_F^2` ."""
        selected = list(self.organs.keys()) if organs is None else list(organs)
        total: Tensor | None = None
        for name in selected:
            organ = self.organs[name]
            if organ.aim is not None:
                term = organ.aim.frobenius_penalty()
                total = term if total is None else total + term.to(total.device)
        return torch.zeros((), device=self._anchor) if total is None else total

    def set_organ_locked(self, name: str, locked: bool = True) -> None:
        """Lock (or unlock) a mounted domain organ for every forward from now on; kept in `config.organs_off`.

        A locked organ contributes exactly nothing and is not evaluated, in pass 0 and in the relay, so the output
        is bit-identical to the adapter without it. Its weights stay mounted and are saved with the package, and
        so is the lock. `session(organs_off=[...])` locks organs for the forwards of one block only.
        """
        if name not in self.organs:
            raise KeyError(f"no organ named {name!r} is mounted")
        names = set(self.config.organs_off) - {name}
        self.config.organs_off = sorted(names | {name} if locked else names)

    @property
    def locked_organs(self) -> frozenset[str]:
        """Names of the organs locked persistently (`config.organs_off`)."""
        return frozenset(self.config.organs_off)

    def _active_param_cost(self) -> ActiveParamCost:
        info, layers, top_k = self._info, self._info.layers, self.config.top_k
        if info.is_moe:
            moe_ref = next(layer for layer in layers if getattr(layer.mlp, "experts", None) is not None)
            experts = moe_ref.mlp.experts
            expert = float(experts.gate_up_proj[0].numel() + experts.down_proj[0].numel())
            base = 0.0
            for layer in layers:
                if getattr(layer.mlp, "experts", None) is None:
                    base += sum(p.numel() for n, p in layer.named_parameters() if "ple_embedding" not in n)
                    continue
                fixed = sum(
                    p.numel()
                    for n, p in layer.named_parameters()
                    if not n.startswith("mlp.experts.") and "ple_embedding" not in n
                )
                base += fixed + top_k * expert
            zone_layer = layers[self.config.l_start]
            sublayer = sum(p.numel() for n, p in zone_layer.mlp.named_parameters() if not n.startswith("experts."))
            if info.has_hyper_connections:
                sublayer += sum(p.numel() for p in zone_layer.mlp_hyper_connection.parameters())
            else:
                sublayer += sum(p.numel() for p in zone_layer.post_attention_layernorm.parameters())
            return ActiveParamCost(base_per_token=base, expert=expert, sublayer=float(sublayer))
        base = float(
            sum(
                p.numel()
                for layer in layers
                for n, p in layer.named_parameters()
                if "ple_embedding" not in n
            )
        )
        zone_layer = layers[self.config.l_start]
        sublayer = sum(p.numel() for p in zone_layer.mlp.parameters()) + sum(
            p.numel() for p in zone_layer.post_attention_layernorm.parameters()
        )
        return ActiveParamCost(base_per_token=base, expert=0.0, sublayer=float(sublayer))

    # ------------------------------------------------------------------ per-forward lifecycle
    def begin_forward(
        self,
        *,
        position_ids: Tensor | None = None,
        past_length: int = 0,
        attention_mask: Tensor | None = None,
    ) -> None:
        """Reset the per-forward state (idempotent).

        Runs automatically when the text model or its first layer is called, and from the hook on layer `l_start`
        when no reset happened for the current forward (decoder layers driven directly from a cached trunk state).
        Call it explicitly to pass what such a harness knows: the absolute token positions (`position_ids (B, T)`,
        or `past_length`, the number of tokens already processed), which only audit sampling uses, and the padding
        mask `(B, >= T)`.
        """
        self._state = None
        self.last_outputs = self.last_telemetry = self.last_trace = None
        session = self._session
        if session.mode == "off" or not self.is_attached:
            return
        if self.training:
            self._check_training_support()
        cfg = self.config
        self._state = _ForwardState(
            session=session,
            training=self.training,
            soft=self.training if session.soft is None else session.soft,
            tau_loop=cfg.tau_loop * (cfg.core_loop_scale if session.mode == "core" else 1.0),
            ablate=session.ablate | frozenset(cfg.ablate),
            locked=session.organs_off | frozenset(cfg.organs_off),
            past_length=int(past_length),
            position_ids=position_ids,
            attention_mask=session.attention_mask if attention_mask is None else attention_mask,
        )

    def _check_training_support(self) -> None:
        if gradient_checkpointing_enabled(self._info):
            raise RuntimeError(
                "SCAR-MoE cannot train with gradient checkpointing enabled on the backbone: the checkpointed layer "
                "replay would re-run the adapter hooks without their per-forward state. Disable it with "
                "`model.activation_checkpointing_disable()` (`gradient_checkpointing_disable()` on older versions)."
            )
        if not self._info.is_moe:
            return
        backend = experts_backend(self._info)
        if backend not in EXPERT_BACKENDS:
            raise RuntimeError(
                f"experts implementation {backend!r} is not supported while the adapter is in training mode; use "
                f"one of {EXPERT_BACKENDS} (e.g. `model.set_experts_implementation('grouped_mm')`)."
            )

    def _on_decoder_pre(self, module: nn.Module, args: tuple, kwargs: dict[str, Any]) -> None:
        def argument(name: str, position: int) -> Any:
            return kwargs[name] if name in kwargs else (args[position] if len(args) > position else None)

        cache = argument("cache", 3)
        cache = kwargs.get("past_key_values") if cache is None else cache
        past = 0
        if cache is not None and hasattr(cache, "get_seq_length"):
            try:
                past = int(cache.get_seq_length())
            except Exception:  # an empty or exotic cache: positions then start at 0
                past = 0
        attn_mask = None
        if self._session.attention_mask is None:
            raw_mask = argument("attention_mask", 1)
            if isinstance(raw_mask, Tensor) and raw_mask.ndim == 2 and not raw_mask.is_floating_point():
                attn_mask = raw_mask
        self.begin_forward(position_ids=argument("position_ids", 2), past_length=past, attention_mask=attn_mask)

    def _on_decoder_post(self, module: nn.Module, args: tuple, output: Any) -> None:
        # Registered with always_call=True: also runs when the forward raised, so no state outlives a forward.
        self._state = None

    def _live_state(self) -> _ForwardState | None:
        """The per-forward state, unless it was left behind by a forward run under another control session."""
        state = self._state
        if state is not None and state.session is not self._session:
            self._state = state = None
        return state

    def _on_first_layer(self, module: nn.Module, args: tuple) -> None:
        state = self._live_state()
        if state is None or state.entered:
            self.begin_forward()

    def _on_zone_start(self, module: nn.Module, args: tuple, kwargs: dict[str, Any]) -> None:
        state = self._live_state()
        if state is None or state.entered:
            # No reset happened for this forward (layers driven directly): start a fresh state here.
            self.begin_forward()
            state = self._state
        if state is None:
            return
        hidden = args[0] if args else kwargs["hidden_states"]
        self._enter_zone(state, hidden, kwargs)

    def _enter_zone(self, state: _ForwardState, hidden: Tensor, kwargs: dict[str, Any]) -> None:
        cfg = self.config
        if hidden.ndim != 3 or hidden.shape[-1] != cfg.state_size:
            raise ValueError(
                f"layer {cfg.l_start} received a state of shape {tuple(hidden.shape)}; "
                f"expected (B, T, {cfg.state_size})"
            )
        batch_size, seq_len, width = hidden.shape
        state.entered = True
        state.batch_size, state.seq_len = batch_size, seq_len
        flat = hidden.detach().reshape(-1, width)
        state.u0 = self.gate(flat)
        state.mode_logits = self.mode_classifier(flat)
        if state.session.domain is None:
            probs = F.softmax(state.mode_logits, dim=-1).to(self._anchor)
            state.probs = probs
            state.organ_probs = probs
            if cfg.hard_mode_routing:
                state.organ_probs = F.one_hot(probs.argmax(dim=-1), cfg.num_domains).to(probs.dtype)
        state.valid = self._valid_rows(state, kwargs)
        state.decision = self._decide_rows(state)
        if state.decision.rows.numel():
            capture = ZoneCapture(rows=state.decision.rows.to(self._anchor), anchor=self._anchor)
            capture.h_start = capture.take(flat)
            state.capture = capture

    def _valid_rows(self, state: _ForwardState, kwargs: dict[str, Any]) -> Tensor | None:
        batch_size, seq_len = state.batch_size, state.seq_len
        mask = state.attention_mask
        if mask is None:
            valid = valid_rows(kwargs, batch_size, seq_len)
        else:
            if mask.ndim != 2 or mask.shape[0] != batch_size or mask.shape[1] < seq_len:
                raise ValueError(
                    f"attention_mask has shape {tuple(mask.shape)} but this forward has (B, T) = "
                    f"({batch_size}, {seq_len})"
                )
            valid = mask[:, -seq_len:].reshape(-1).bool()
        return None if valid is None else valid.to(state.u0.device)

    def _positions(self, state: _ForwardState, device: torch.device) -> Tensor:
        """Absolute position of every flat row, for the audit hash."""
        batch_size, seq_len = state.batch_size, state.seq_len
        ids = state.position_ids
        if isinstance(ids, Tensor):
            ids = ids[0] if ids.ndim == 3 else ids
            if ids.ndim == 2 and ids.shape[-1] == seq_len and ids.shape[0] in (1, batch_size):
                return ids.expand(batch_size, seq_len).reshape(-1).to(device)
        return (state.past_length + torch.arange(seq_len, device=device)).repeat(batch_size)

    def _decide_rows(self, state: _ForwardState) -> GateDecision:
        cfg, session = self.config, state.session
        u0 = state.u0.detach()
        shape = (state.batch_size, state.seq_len)
        force: bool | Tensor | None = None
        if session.mode == "fast":
            force = False
        elif session.force is not None:
            force = session.force
            if isinstance(force, Tensor):
                if tuple(force.shape) != shape:
                    raise ValueError(
                        f"force_relay_mask has shape {tuple(force.shape)} but this forward has (B, T) = {shape}"
                    )
                force = force.reshape(-1)
        elif session.mode == "strict_causal":
            force = True
        elif cfg.relay_scope == "decision":
            force = False  # the entry gate, exploration and audit sampling select no row; decision rows remain
        audit = None
        if force is None and not state.training and cfg.audit_fraction > 0.0:
            audit = audit_mask(self._positions(state, u0.device), cfg.audit_seed, cfg.audit_fraction)
        return select_relay_rows(
            u0,
            state.tau_loop,
            valid=state.valid,
            force=force,
            training=state.training,
            explore_prob=cfg.explore_prob,
            max_rows=cfg.relay_max_rows,
            audit=audit,
            generator=self._generator,
            decision=self._decision_rows(state),
        )

    def _decision_rows(self, state: _ForwardState) -> Tensor | None:
        """Flat `(B*T,)` mask of the decision rows of this forward , or `None` when it has none.

        An explicit `decision_mask` names them: for every forward, or with `decision_once` for the forward that
        starts a sequence, after which the forwards that continue it from the cache have none. A `decision_window`
        of `K` marks the last `K` non-padding positions of a forward that starts a sequence: nothing processed
        before it and more than one token, i.e. the prompt pass of `generate()` but none of its single-token
        decoding steps.
        """
        session = state.session
        shape = (state.batch_size, state.seq_len)
        if session.decision_mask is not None:
            continued = state.past_length != 0  # tokens were processed before this forward: it has a cache
            if session.decision_once and continued:
                return None  # the rows the mask names lie behind this forward, whatever its shape
            if tuple(session.decision_mask.shape) != shape:
                hint = ""
                if continued:
                    hint = (
                        f"; this forward continues a sequence of {state.past_length} cached tokens: pass "
                        "decision_once=True if the mask names the rows of the forward that started it"
                    )
                raise ValueError(
                    f"decision_mask has shape {tuple(session.decision_mask.shape)} but this forward has (B, T) = "
                    f"{shape}{hint}"
                )
            return session.decision_mask.reshape(-1).bool()
        if not session.decision_window or state.past_length != 0 or state.seq_len <= 1:
            return None
        return decision_window_rows(state.batch_size, state.seq_len, session.decision_window, state.valid)

    # ------------------------------------------------------------------ domain weights, masks, organs
    def _weights(
        self, state: _ForwardState, layer_idx: int, rows: int | None = None, local_rows: Tensor | None = None,
        relay: bool = False,
    ) -> _DomainWeights | None:
        """Domain weights for the rows of a call at `layer_idx` (`None` when the layer is not adapted)."""
        explicit_domains = state.session.domains
        if explicit_domains is not None:
            if state.explicit is None:
                vec = torch.zeros(self.config.num_domains, dtype=torch.float32, device=self._anchor)
                share = 1.0 / float(len(explicit_domains))
                for d_idx in explicit_domains:
                    vec[d_idx] = share
                state.explicit = vec
            return _DomainWeights(state.explicit, None, state.session.domain, explicit_domains)
        if layer_idx < self.config.l_start or state.probs is None:
            return None  # auto mode: the posterior only exists from l_start on
        if relay:
            probs, organ = state.gated_probs, state.gated_organ_probs
            if local_rows is not None:
                probs, organ = probs.index_select(0, local_rows), organ.index_select(0, local_rows)
            return _DomainWeights(probs, organ, None, None)
        if rows is not None and rows != state.probs.shape[0]:
            return None  # not a call of the forward this state belongs to
        return _DomainWeights(state.probs, state.organ_probs, None, None)

    def _layer_mask(self, state: _ForwardState, layer_idx: int) -> Tensor | None:
        if layer_idx not in state.masks:
            mask = self.atlas.mask(layer_idx)
            # An all-zero mask that needs no gradient is skipped so that base routing is left untouched.
            state.masks[layer_idx] = mask if mask.requires_grad or bool(mask.any()) else None
        return state.masks[layer_idx]

    def _mask_bias(self, state: _ForwardState, layer_idx: int, weights: _DomainWeights | None) -> Tensor | None:
        """`clamp(sum_c pi(c) m[c, l], -mask_max, mask_max)` as float32 `(E,)` or `(n, E)`."""
        if weights is None or "masks" in state.ablate:
            return None
        mask = self._layer_mask(state, layer_idx)
        if mask is None:
            return None
        limit = self.config.mask_max
        return torch.clamp(weights.probs.to(mask) @ mask, -limit, limit)

    def _organ_router_bias(
        self, state: _ForwardState, layer_idx: int, weights: _DomainWeights | None
    ) -> Tensor | None:
        """Co-locked additive logit bias on base MoE router safe-room slots `S_l` (exact 0.0 when locked)."""
        if not self._info.is_moe or weights is None or "organs" in state.ablate or state.session.mode == "fast":
            return None
        organs = self._organ_layers.get(layer_idx)
        if not organs:
            return None
        limit = self.config.mask_max
        grad_on = torch.is_grad_enabled()
        num_experts = self.config.num_experts
        total: Tensor | None = None
        for organ in organs:
            if organ.name in state.locked:
                continue
            ol = organ.layer(layer_idx)
            if ol is None or ol.router_gate_bias is None:
                continue
            rb = ol.router_gate_bias
            if not (rb.requires_grad and grad_on) and not bool(rb.any()):
                continue
            clamped = torch.clamp(rb.float(), -limit, limit)
            idx = ol.expert_index.to(clamped.device)
            if weights.explicit_domains is not None:
                if organ.domain_index not in weights.explicit_domains:
                    continue
                vec = torch.zeros(num_experts, dtype=torch.float32, device=clamped.device)
                vec = vec.index_add(0, idx, clamped)
                total = vec if total is None else total + vec.to(total.device)
            elif weights.explicit is not None:
                if weights.explicit != organ.domain_index:
                    continue
                vec = torch.zeros(num_experts, dtype=torch.float32, device=clamped.device)
                vec = vec.index_add(0, idx, clamped)
                total = vec if total is None else total + vec.to(total.device)
            else:
                w = weights.organ[:, organ.domain_index].to(clamped.device).float()
                if not (rb.requires_grad and grad_on) and not bool((w > 0).any()):
                    continue
                mat = torch.zeros((w.shape[0], num_experts), dtype=torch.float32, device=clamped.device)
                mat = mat.index_add(1, idx, w.unsqueeze(-1) * clamped.unsqueeze(0))
                total = mat if total is None else total + mat.to(total.device)
        return total

    def _effective_router_bias(
        self, state: _ForwardState, layer_idx: int, weights: _DomainWeights | None
    ) -> Tensor | None:
        m_bias = self._mask_bias(state, layer_idx, weights)
        o_bias = self._organ_router_bias(state, layer_idx, weights)
        if m_bias is None:
            return o_bias
        if o_bias is None:
            return m_bias
        return m_bias + o_bias.to(m_bias.device)

    def _organ_delta(
        self, state: _ForwardState, layer_idx: int, mlp: nn.Module, x: Tensor, weights: _DomainWeights | None
    ) -> tuple[Tensor | None, int]:
        """Sum of the domain-organ contributions for flat rows `x`, and the virtual experts evaluated for it."""
        organs = self._organ_layers.get(layer_idx)
        # `fast` is the single-pass, masks-only mode: no virtual experts are evaluated there.
        if not organs or weights is None or "organs" in state.ablate or state.session.mode == "fast":
            return None, 0
        total: Tensor | None = None
        evals = 0
        for organ in organs:
            if organ.name in state.locked:
                continue  # locked: neither evaluated nor counted, as if it were not mounted
            if weights.explicit_domains is not None:
                weight: float | Tensor = 1.0 if organ.domain_index in weights.explicit_domains else 0.0
            elif weights.explicit is not None:
                weight = 1.0 if weights.explicit == organ.domain_index else 0.0
            else:
                weight = weights.organ[:, organ.domain_index]
            part = organ.contribution(layer_idx, mlp, x, weight)
            if part is None:
                continue
            if self.config.telemetry:
                active = x.shape[0] if not isinstance(weight, Tensor) else int((weight > 0).sum())
                if self._info.is_moe:
                    evals += active * organ.layer(layer_idx).bank.top_k
                else:
                    evals += active
            total = part if total is None else total + part
        return total, evals

    # RelayHost interface ------------------------------------------------
    def relay_bias(self, layer_idx: int, local_rows: Tensor | None) -> Tensor | None:
        if not self._info.is_moe:
            return None
        state = self._state
        return self._effective_router_bias(
            state, layer_idx, self._weights(state, layer_idx, local_rows=local_rows, relay=True)
        )

    def relay_organs(
        self, layer_idx: int, mlp: nn.Module, mixed: Tensor, local_rows: Tensor | None
    ) -> tuple[Tensor | None, int]:
        state = self._state
        weights = self._weights(state, layer_idx, local_rows=local_rows, relay=True)
        return self._organ_delta(state, layer_idx, mlp, mixed, weights)

    # ------------------------------------------------------------------ pass-0 hooks
    def _route_context(self, layer_idx: int, logits: Tensor) -> RouterContext | None:
        state = self._live_state()
        if state is None:
            return None
        bias = self._effective_router_bias(state, layer_idx, self._weights(state, layer_idx, rows=logits.shape[0]))
        capture = state.capture
        record = None
        in_zone = self.config.l_start <= layer_idx <= self.config.l_end
        if capture is not None and capture.open and in_zone and logits.shape[0] == state.batch_size * state.seq_len:
            record = self._record_pass0
        if bias is None and record is None:
            return None
        return RouterContext(bias=bias, record=record)

    def _record_pass0(self, layer_idx: int, indices: Tensor, scores: Tensor, logits: Tensor) -> None:
        capture = self._state.capture
        capture.pass0_indices[layer_idx] = capture.take(indices)
        if getattr(self.atlas, "has_wemg", False):
            capture.pass0_scores[layer_idx] = capture.take(scores)

    def _open_capture(self) -> ZoneCapture | None:
        state = self._live_state()
        if state is None or state.capture is None or not state.capture.open:
            return None
        return state.capture

    def _on_attn_gate(self, layer_idx: int, module: nn.Module, args: tuple, output: tuple) -> None:
        capture = self._open_capture()
        if capture is not None:
            capture.mixer_gain[layer_idx] = capture.take(output[2])

    def _on_mixer(self, layer_idx: int, module: nn.Module, args: tuple, output: Any) -> None:
        capture = self._open_capture()
        if capture is not None:
            capture.mixer_out[layer_idx] = capture.take(output[0] if isinstance(output, tuple) else output)

    def _on_mlp_gate(self, layer_idx: int, module: nn.Module, args: tuple, output: tuple) -> None:
        capture = self._open_capture()
        if capture is not None:
            capture.moe_gain[layer_idx] = capture.take(output[2])

    def _aim_active(self, state: _ForwardState) -> bool:
        return self.aim is not None and "aim" not in state.ablate and state.session.mode != "fast"

    def _on_query_projection(self, layer_idx: int, module: nn.Module, args: tuple, output: Tensor) -> Tensor | None:
        """Pass 0: add the aim delta to the query channels of a mixer's projection output .

        `aim_scope == "gated"`: only on the rows the `l_start` hook selected for the relay; every other row, and
        every channel that is not a query channel, is passed on bit for bit.
        """
        state = self._live_state()
        if state is None or not state.entered or not self._aim_active(state) or not args:
            return None
        hidden = args[0]
        if not isinstance(output, Tensor) or hidden.ndim != 3 or hidden.shape[:2] != output.shape[:2]:
            return None
        if tuple(hidden.shape[:2]) != (state.batch_size, state.seq_len):
            return None  # not a call of the forward this state belongs to
        state.aim_layers.add(layer_idx)
        aim = self.aim.layer(layer_idx)
        if aim.is_silent:
            return None
        flat_in = hidden.reshape(-1, hidden.shape[-1])
        flat_out = output.reshape(-1, output.shape[-1])
        if self.config.aim_scope == "all":
            return aim.add(flat_out, flat_in).view_as(output)
        rows = state.decision.rows
        if rows.numel() == 0:
            return None
        rows_out = rows.to(flat_out.device)
        aimed = aim.add(flat_out.index_select(0, rows_out), flat_in.index_select(0, rows.to(flat_in.device)))
        return flat_out.index_copy(0, rows_out, aimed).view_as(output)

    def _check_aim_hooks(self, state: _ForwardState) -> None:
        """The aim acts through hooks on the projection modules: fail loudly if a mixer did not call them."""
        if not self._aim_active(state):
            return
        missing = sorted(set(self.config.zone_layers) - state.aim_layers)
        if missing:
            raise RuntimeError(
                f"the aim organ saw no query projection at layers {missing}: the sequence mixers must call "
                "`self_attn.q_proj` / `linear_attn.in_proj_qkv` as modules (a replaced or kernelised mixer forward "
                "bypasses the hooks); disable the aim (`ablate='aim'`) or restore the reference mixers"
            )

    def export_aim_deltas(self, layers: Iterable[int] | None = None) -> dict[str, Tensor]:
        """The aim organ as weight deltas of the query projections, for merging into a copy of the base weights.

        Returns `{parameter name: dW}` for `self_attn.q_proj.weight` / `linear_attn.in_proj_qkv.weight` of the aimed
        layers (all of them, or `layers`). Names are those of `self.model.named_parameters()`; every `dW` is
        float32 on the CPU with the shape of its weight and is zero outside the query rows, so
        `weight + dW.to(weight)` is the merged weight. Exact for `aim_scope == "all"`, where the hooks add
        `x @ dW.T` on every row; a gated aim acts on the relayed rows only and has no weight equivalent.
        """
        if self.aim is None:
            return {}
        wanted = self.aim.layer_indices() if layers is None else sorted(set(layers))
        unknown = sorted(set(wanted) - set(self.aim.layer_indices()))
        if unknown:
            raise KeyError(f"no aim layer at {unknown}; aimed layers: {self.aim.layer_indices()}")
        names = {id(module): name for name, module in self.model.named_modules()}
        deltas: dict[str, Tensor] = {}
        with torch.no_grad():
            for index in wanted:
                module = query_projection(self._info.layers[index]).module
                delta = self.aim.layer(index).weight_delta().float().cpu()
                if tuple(delta.shape) != tuple(module.weight.shape):
                    raise RuntimeError(f"aim layer {index} does not match the projection weight of the backbone")
                deltas[f"{names[id(module)]}.weight"] = delta
        return deltas

    def export_graft_deltas(
        self,
        organs: Iterable[str] | None = None,
        *,
        include_aim: bool = False,
        fold_router: bool = False,
    ) -> dict[str, Tensor]:
        """Export mounted domain organs (in W-EMG Safe Rooms) as mergeable base weight deltas (zero hook overhead).

        Returns `{parameter_name: dW}` in float32 on CPU matching `self.model.named_parameters()`, non-zero ONLY
        on each organ's allocated disjoint rooms:
        - Dense SwiGLU: `gate_proj.weight`, `up_proj.weight`, `down_proj.weight` (exact bit-for-bit merge when
          `organ_mode == "delta"` and `gain == 1.0`).
        - MoE: `mlp.experts.gate_up_proj`, `mlp.experts.down_proj` (non-zero exclusively on the organ's W-EMG
          Dark-Purple Safe Room expert slices `S_l`).
        When `include_aim=True`, merges `export_aim_deltas()` into the same dictionary for a single-pass merged export.
        """
        names = {id(module): name for name, module in self.model.named_modules()}
        selected = list(self.organs.keys()) if organs is None else list(organs)
        unknown = [name for name in selected if name not in self.organs]
        if unknown:
            raise KeyError(f"unknown organ(s) {unknown}; mounted: {sorted(self.organs)}")
        deltas: dict[str, Tensor] = self.export_aim_deltas() if include_aim else {}

        def accum_full(key: str, delta: Tensor) -> None:
            if key not in deltas:
                deltas[key] = delta.float().cpu()
            else:
                deltas[key] = deltas[key] + delta.float().cpu()

        with torch.no_grad():
            for name in selected:
                organ = self.organs[name]
                for layer_idx in organ.layer_indices():
                    mlp = self._info.layers[layer_idx].mlp
                    if self._info.is_moe:
                        ol = organ.layer(layer_idx)
                        experts_mod = mlp.experts
                        prefix = names[id(experts_mod)]
                        per_expert = ol.bank.lora.weight_deltas()
                        gain = float(ol.gain.detach().item())
                        scale_d = gain if not bool(ol.bank.lora.B_gu.any()) else 1.0
                        key_gu = f"{prefix}.gate_up_proj"
                        key_d = f"{prefix}.down_proj"
                        if key_gu not in deltas:
                            deltas[key_gu] = torch.zeros(tuple(experts_mod.gate_up_proj.shape), dtype=torch.float32)
                        if key_d not in deltas:
                            deltas[key_d] = torch.zeros(tuple(experts_mod.down_proj.shape), dtype=torch.float32)
                        for expert_idx, (dw_gu, dw_d) in per_expert.items():
                            deltas[key_gu][expert_idx].add_(dw_gu.float().cpu())
                            deltas[key_d][expert_idx].add_(dw_d.float().cpu() * scale_d)
                        if fold_router and bool(ol.bank.router_delta.any()):
                            key_gate = f"{names[id(mlp.gate)]}.weight"
                            if key_gate not in deltas:
                                deltas[key_gate] = torch.zeros(tuple(mlp.gate.weight.shape), dtype=torch.float32)
                            deltas[key_gate].index_add_(
                                0, ol.expert_index.detach().cpu().long(), ol.bank.router_delta.detach().float().cpu()
                            )
                    else:
                        ol = organ.layer(layer_idx)
                        dw_g, dw_u, dw_d = ol.lora.weight_deltas(self._info.intermediate_size)
                        gain = float(ol.gain.detach().item())
                        if not bool(ol.lora.B_gu.any()):
                            dw_d = dw_d * gain
                        accum_full(f"{names[id(mlp.gate_proj)]}.weight", dw_g)
                        accum_full(f"{names[id(mlp.up_proj)]}.weight", dw_u)
                        accum_full(f"{names[id(mlp.down_proj)]}.weight", dw_d)
                # Fold co-locked LockableAim sub-circuit analytically into token-mixing weights 
                if organ.aim is not None:
                    for layer_idx in organ.aim.layer_indices():
                        projs = token_mixing_projections(self._info.layers[layer_idx], organ.spec.aim_targets)
                        aim_layer = organ.aim.layer(layer_idx)
                        assert aim_layer is not None
                        for proj_name, dw_aim in aim_layer.weight_deltas().items():
                            accum_full(f"{names[id(projs[proj_name])]}.weight", dw_aim)
        return deltas

    def merge_graft_deltas(
        self,
        organs: Iterable[str] | None = None,
        *,
        include_aim: bool = False,
        detach: bool = True,
        merge_scope: str = "all",
        fold_router: bool = False,
        warn_moe_routing: bool = True,
    ) -> dict[str, Any]:
        """Fold mounted domain organs (and optional global Aim) directly into base weights in-place (0 hooks).

        Uses slice-sparse updates & CPU backups on MoE experts and dense MLP neurons so folding 8/256 experts
        across 20 layers of a 35B MoE backbone takes < 1.5 GiB instead of ~90 GiB.

        merge_scope:
            - `"all"` (default): fold both `LockableAim` and safe-room MLP/MoE expert deltas. Exact on dense
              SwiGLU backbones; on sparse MoE backbones, folding side-bank expert deltas into dormant router slots
              without modifying `router.gate` converts always-on `core=<domain>` routing into base-router-gated
              routing (emits a `UserWarning` unless `warn_moe_routing=False`).
            - `"aim_only"`: fold ONLY `LockableAim` (and optional global `aim`) — exact on both dense and MoE.

        Returns a snapshot dict accepted by `unmerge_graft_deltas(backups)` to restore exact base weights.
        """
        if merge_scope not in ("all", "aim_only"):
            raise ValueError(f"merge_scope must be 'all' or 'aim_only', got {merge_scope!r}")
        names = {id(module): name for name, module in self.model.named_modules()}
        selected = list(self.organs.keys()) if organs is None else list(organs)
        unknown = [name for name in selected if name not in self.organs]
        if unknown:
            raise KeyError(f"unknown organ(s) {unknown}; mounted: {sorted(self.organs)}")

        if self._info.is_moe and merge_scope == "all" and selected and warn_moe_routing and not fold_router:
            warnings.warn(
                "Folding MoE side-bank organ deltas directly into dormant expert slots without modifying "
                "base router weights converts active `core=<domain>` routing into base-router-gated routing. "
                "Keep organs in Hooked Side-Bank mode for exact `core=<domain>` parity and dynamic I5=0 locking, "
                "or pass merge_scope='aim_only' to fold only LockableAim exactly.",
                UserWarning,
                stacklevel=2,
            )

        params = dict(self.model.named_parameters())
        backups: dict[str, Any] = {}

        def backup_full(key: str) -> None:
            if key not in backups:
                backups[key] = params[key].data.detach().cpu().clone()

        def backup_slice(key: str, dim: int, indices: Tensor) -> None:
            idx_cpu = indices.detach().cpu().long()
            p = params[key].data
            if key not in backups:
                sl = p.index_select(dim, idx_cpu.to(p.device)).detach().cpu().clone()
                backups[key] = {"kind": "slice", "dim": dim, "indices": idx_cpu, "data": sl}
            elif isinstance(backups[key], dict):
                seen = set(backups[key]["indices"].tolist())
                fresh = [i for i in idx_cpu.tolist() if i not in seen]
                if fresh:
                    f_idx = torch.tensor(fresh, dtype=torch.long)
                    f_sl = p.index_select(dim, f_idx.to(p.device)).detach().cpu().clone()
                    backups[key]["indices"] = torch.cat([backups[key]["indices"], f_idx], dim=0)
                    backups[key]["data"] = torch.cat([backups[key]["data"], f_sl], dim=dim)

        with torch.no_grad():
            if include_aim and self.aim is not None:
                for key, dw in self.export_aim_deltas().items():
                    backup_full(key)
                    params[key].data.add_(dw.to(params[key].data))

            for name in selected:
                organ = self.organs[name]
                if merge_scope == "all":
                    for layer_idx in organ.layer_indices():
                        mlp = self._info.layers[layer_idx].mlp
                        if self._info.is_moe:
                            ol = organ.layer(layer_idx)
                            experts_mod = mlp.experts
                            prefix = names[id(experts_mod)]
                            key_gu = f"{prefix}.gate_up_proj"
                            key_d = f"{prefix}.down_proj"
                            backup_slice(key_gu, 0, ol.expert_index)
                            backup_slice(key_d, 0, ol.expert_index)
                            per_expert = ol.bank.lora.weight_deltas()
                            gain = float(ol.gain.detach().item())
                            scale_d = gain if not bool(ol.bank.lora.B_gu.any()) else 1.0
                            p_gu, p_d = params[key_gu].data, params[key_d].data
                            for expert_idx, (dw_gu, dw_d) in per_expert.items():
                                p_gu[expert_idx].add_(dw_gu.to(p_gu))
                                p_d[expert_idx].add_((dw_d * scale_d).to(p_d))
                            if fold_router and bool(ol.bank.router_delta.any()):
                                key_gate = f"{names[id(mlp.gate)]}.weight"
                                backup_slice(key_gate, 0, ol.expert_index)
                                p_gate = params[key_gate].data
                                idx_gate = ol.expert_index.to(p_gate.device)
                                p_gate.index_add_(0, idx_gate, ol.bank.router_delta.detach().to(p_gate))
                        else:
                            ol = organ.layer(layer_idx)
                            idx = ol.neuron_index
                            k_g = f"{names[id(mlp.gate_proj)]}.weight"
                            k_u = f"{names[id(mlp.up_proj)]}.weight"
                            k_d = f"{names[id(mlp.down_proj)]}.weight"
                            backup_slice(k_g, 0, idx)
                            backup_slice(k_u, 0, idx)
                            backup_slice(k_d, 1, idx)
                            d_gu = ol.lora.scale * (ol.lora.B_gu.float() @ ol.lora.A_gu.float())
                            d_g_s, d_u_s = d_gu.chunk(2, dim=0)
                            d_d_s = ol.lora.scale * (ol.lora.B_d.float() @ ol.lora.A_d.float())
                            gain = float(ol.gain.detach().item())
                            if not bool(ol.lora.B_gu.any()):
                                d_d_s = d_d_s * gain
                            p_g, p_u, p_d = params[k_g].data, params[k_u].data, params[k_d].data
                            idx_g = idx.to(p_g.device)
                            p_g.index_add_(0, idx_g, d_g_s.to(p_g))
                            p_u.index_add_(0, idx_g, d_u_s.to(p_u))
                            p_d.index_add_(1, idx_g, d_d_s.to(p_d))

                if organ.aim is not None:
                    for layer_idx in organ.aim.layer_indices():
                        projs = token_mixing_projections(self._info.layers[layer_idx], organ.spec.aim_targets)
                        aim_layer = organ.aim.layer(layer_idx)
                        assert aim_layer is not None
                        for proj_name, dw_aim in aim_layer.weight_deltas().items():
                            key = f"{names[id(projs[proj_name])]}.weight"
                            backup_full(key)
                            params[key].data.add_(dw_aim.to(params[key].data))

        if detach and self.is_attached:
            self.detach()
        return backups

    def unmerge_graft_deltas(self, backups: Mapping[str, Any]) -> None:
        """Restore exact base model weights from the snapshot returned by `merge_graft_deltas()`."""
        params = dict(self.model.named_parameters())
        with torch.no_grad():
            for key, entry in backups.items():
                p = params[key].data
                if isinstance(entry, dict) and entry.get("kind") == "slice":
                    dim = int(entry["dim"])
                    idx = entry["indices"].to(p.device)
                    p.index_copy_(dim, idx, entry["data"].to(p))
                else:
                    p.copy_(entry.to(p))

    def _on_organ_aim(
        self, organ_name: str, layer_idx: int, proj_name: str, module: nn.Module, args: tuple, output: Tensor
    ) -> Tensor | None:
        """Co-locked `LockableAim` forward hook with hard Python boolean short-circuit for exact I5 (`0.0000`)."""
        state = self._live_state()
        if state is None or state.session.mode == "fast" or "organs" in state.ablate or organ_name in state.locked:
            return None
        organ = self.organs[organ_name] if organ_name in self.organs else None
        if organ is None or organ.aim is None:
            return None
        rows_total = output.shape[0] * output.shape[1] if output.ndim == 3 else output.shape[0]
        weights = self._weights(state, layer_idx, rows=rows_total)
        if weights is None:
            return None
        if weights.explicit_domains is not None:
            if organ.domain_index not in weights.explicit_domains:
                return None
            aim_layer = organ.aim.layer(layer_idx)
            if aim_layer is None or aim_layer.is_silent(proj_name):
                return None
            hidden = args[0]
            delta = aim_layer.delta(proj_name, hidden.reshape(-1, hidden.shape[-1]))
            return output + delta.to(output).view_as(output)
        if weights.explicit is not None:
            if weights.explicit != organ.domain_index:
                return None
            aim_layer = organ.aim.layer(layer_idx)
            if aim_layer is None or aim_layer.is_silent(proj_name):
                return None
            hidden = args[0]
            delta = aim_layer.delta(proj_name, hidden.reshape(-1, hidden.shape[-1]))
            return output + delta.to(output).view_as(output)
        # Auto posterior mode: evaluate ONLY rows where domain weight > 0
        w = weights.organ[:, organ.domain_index].to(output.device)
        active_rows = (w > 0).nonzero(as_tuple=False).squeeze(-1)
        if active_rows.numel() == 0:
            return None
        aim_layer = organ.aim.layer(layer_idx)
        if aim_layer is None or aim_layer.is_silent(proj_name):
            return None
        flat_in = args[0].reshape(-1, args[0].shape[-1])
        flat_out = output.reshape(-1, output.shape[-1])
        if active_rows.numel() == w.numel():
            delta = w.float().unsqueeze(-1) * aim_layer.delta(proj_name, flat_in)
            return (flat_out + delta.to(flat_out)).view_as(output)
        sub_delta = w.index_select(0, active_rows).float().unsqueeze(-1) * aim_layer.delta(
            proj_name, flat_in.index_select(0, active_rows)
        )
        return flat_out.index_add(0, active_rows, sub_delta.to(flat_out)).view_as(output)

    def _on_mlp(self, layer_idx: int, module: nn.Module, args: tuple, kwargs: dict[str, Any], output: Tensor) -> Any:
        """Pass 0: add the domain-organ virtual experts / neurons to the MLP output and capture its zone injection."""
        state = self._live_state()
        if state is None:
            return None
        new_output = output
        organs_here = self._organ_layers.get(layer_idx)
        if organs_here and state.session.mode != "fast" and "organs" not in state.ablate:
            if any(org.name not in state.locked for org in organs_here):
                hidden = args[0] if args else kwargs["hidden_states"]
                flat = hidden.reshape(-1, hidden.shape[-1])
                weights = self._weights(state, layer_idx, rows=flat.shape[0])
                delta, evals = self._organ_delta(state, layer_idx, module, flat, weights)
                if evals:
                    state.organ_evals += evals
                    if state.telemetry is not None:  # a layer above the zone: the telemetry is already published
                        state.telemetry.add_expert_evals(evals, self._cost)
                if delta is not None:
                    new_output = output + delta.to(output).view_as(output)
        capture = state.capture
        if capture is not None and capture.open:
            if self._info.has_hyper_connections:
                if layer_idx in capture.moe_gain:
                    capture.add_moe_output(layer_idx, capture.take(new_output))
            elif self.config.l_start <= layer_idx <= self.config.l_end:
                capture.add_moe_output(layer_idx, capture.take(new_output))
        return None if new_output is output else new_output

    def _on_zone_end(self, module: nn.Module, args: tuple, output: Tensor) -> Tensor | None:
        state = self._live_state()
        if state is None or not state.entered or state.finished:
            return None
        new_output = None
        capture = state.capture
        try:
            self._check_aim_hooks(state)
            if capture is not None and capture.open:
                if (
                    self._info.is_moe
                    and isinstance(self.atlas, ExpertAtlas)
                    and self.atlas.has_wemg
                    and capture.pass0_scores
                ):
                    deciding = state.decision.deciding
                    if deciding is not None:
                        deciding = deciding.index_select(0, capture.rows_on(deciding.device))
                    sigs = wemg_routing_signals(
                        self.atlas,
                        capture.pass0_indices,
                        capture.pass0_scores,
                        deciding,
                        capture.rows // state.seq_len,
                        state.batch_size,
                    )
                    state.wemg_specialist_mass = sigs["wemg_specialist_mass"].to(self._anchor)
                    state.wemg_dark_room_share = sigs["wemg_dark_room_share"].to(self._anchor)
                new_output = self._run_relay(state, capture, output)
        finally:
            if capture is not None:
                capture.close()
        self._finish(state)
        return new_output

    def _relay_options(self, state: _ForwardState) -> RelayOptions:
        cfg, session = self.config, state.session
        built = self.bridge.cycles if self.bridge is not None else max(cfg.t_max, cfg.built_t_max or 1)
        if cfg.t_max > built:
            raise ValueError(f"config.t_max={cfg.t_max} exceeds the {built} cycles the adapter was built for")
        cfg.validate_brake()  # the critic / brake fields may have been changed on the live config
        tau_danger = cfg.tau_danger
        if session.mode == "strict_causal":
            tau_danger = max(cfg.tau_safe, cfg.tau_danger * cfg.strict_danger_scale)
        ablate = state.ablate
        return RelayOptions(
            t_max=cfg.t_max,
            t_min=min(cfg.t_min, cfg.t_max),
            tau_loop=state.tau_loop,
            tau_safe=cfg.tau_safe,
            tau_danger=tau_danger,
            eta=cfg.eta,
            kappa=cfg.kappa,
            alpha_b=cfg.alpha_b,
            halt_temperature=cfg.halt_temperature,
            soft=state.soft,
            halt_train=cfg.halt_train,
            commit_weighting=cfg.commit_weighting,
            fork_mode=cfg.fork_mode,
            anti_repeat_mode=cfg.anti_repeat_mode,
            use_hint="hint" not in ablate,
            use_bridge="bridge" not in ablate,
            use_anti_repeat="anti_repeat" not in ablate and cfg.anti_repeat_mode != "off",
            use_falsifier="falsifier" not in ablate,
            use_relay_organ="relay_organ" not in ablate,
            use_brake="brake" not in ablate,
            falsifier_role=cfg.falsifier_role,
            brake_gate=cfg.brake_gate,
            brake_width=cfg.brake_width,
            brake_scope=cfg.brake_scope,
            brake_force=session.brake_force,
            brake_pool=cfg.brake_pool,
            brake_action=cfg.brake_action,
            critic_scope=cfg.critic_scope,
            convergence_tol=cfg.convergence_tol,
            telemetry=cfg.telemetry,
            trace=session.debug,
        )

    def _run_relay(self, state: _ForwardState, capture: ZoneCapture, output: Tensor) -> Tensor:
        if not isinstance(output, Tensor):
            raise TypeError(f"layer {self.config.l_end} returned {type(output).__name__}, expected a tensor")
        flat = output.reshape(-1, output.shape[-1])
        rows = capture.rows_on(flat.device)
        capture.h_end0 = flat.index_select(0, rows).to(capture.anchor)
        if state.probs is not None:
            state.gated_probs = state.probs.index_select(0, capture.rows)
            state.gated_organ_probs = state.organ_probs.index_select(0, capture.rows)
        u0 = state.u0.index_select(0, capture.rows_on(state.u0.device))
        deciding = state.decision.deciding
        if deciding is not None:
            deciding = deciding.index_select(0, capture.rows_on(deciding.device))
        result = self._relay.run(
            capture,
            u0,
            self.rho,
            self,
            self._relay_options(state),
            self._generator,
            deciding=deciding,
            sequence=capture.rows // state.seq_len,
        )
        state.result = result
        return flat.index_copy(0, rows, result.committed.to(flat)).reshape(output.shape)

    def _finish(self, state: _ForwardState) -> None:
        """Publish `last_outputs` / `last_telemetry` / `last_trace` once the zone has been processed."""
        state.finished = True
        cfg, decision, result = self.config, state.decision, state.result
        batch_size, seq_len = state.batch_size, state.seq_len
        rows = decision.rows
        deciding = decision.deciding
        if deciding is None:
            deciding = torch.zeros_like(decision.gated)
        if result is None:
            empty = torch.zeros(cfg.t_max, 0, device=self._anchor)
            none = torch.zeros(0, device=self._anchor)
            per_cycle = (empty, empty, empty.bool(), empty)
            per_row = (none, none.long(), none.long(), none)
        else:
            per_cycle = (result.u_end, result.d_clash, result.active, result.halt_weights)
            per_row = (result.brake_weight, result.cycles, result.verdict, result.brake_gate)
        brake_score, brake_alarm, decision_u0 = self._sequence_outputs(state, deciding, result)
        self.last_outputs = ScarOutputs(
            batch_size=batch_size,
            seq_len=seq_len,
            u0_all=state.u0.view(batch_size, seq_len),
            mode_logits=state.mode_logits.view(batch_size, seq_len, -1),
            valid=None if state.valid is None else state.valid.view(batch_size, seq_len),
            rows=rows,
            audited=decision.audited.index_select(0, rows),
            u0=state.u0.index_select(0, rows),
            u_end=per_cycle[0],
            d_clash=per_cycle[1],
            active=per_cycle[2],
            halt_weights=per_cycle[3],
            brake_weight=per_row[0],
            cycles=per_row[1],
            verdict=per_row[2],
            decision=deciding.index_select(0, rows),
            brake_gate=per_row[3],
            falsifier_role=cfg.falsifier_role,
            brake_score=brake_score,
            brake_alarm=brake_alarm,
            decision_u0=decision_u0,
            wemg_specialist_mass=state.wemg_specialist_mass,
            wemg_dark_room_share=state.wemg_dark_room_share,
        )
        if cfg.telemetry:
            if state.session.domain is not None:
                domain = torch.full((batch_size * seq_len,), state.session.domain, dtype=torch.long)
            else:
                domain = state.probs.argmax(dim=-1)
            self.last_telemetry = state.telemetry = build_telemetry(
                mode=state.session.mode,
                soft=state.soft,
                batch_size=batch_size,
                seq_len=seq_len,
                t_max=cfg.t_max,
                u0=state.u0,
                valid=state.valid,
                domain=domain,
                decision=decision,
                result=result,
                cost=self._cost,
                pass0_evals=state.organ_evals,
                brake_score=brake_score,
                brake_alarm=brake_alarm,
                decision_u0=decision_u0,
                wemg_specialist_mass=state.wemg_specialist_mass,
                wemg_dark_room_share=state.wemg_dark_room_share,
            )
        if result is not None and result.trace is not None:
            self.last_trace = result.trace

    def _sequence_outputs(
        self, state: _ForwardState, deciding: Tensor, result: RelayResult | None
    ) -> tuple[Tensor, Tensor, Tensor]:
        """`(brake_score, brake_alarm, decision_u0)` of every sequence, `(B,)` on the anchor device .

        `deciding (N,)` marks the decision rows of the forward. Decision rows are always relayed, so a forward
        without a relay result has none.
        """
        batch_size, anchor = state.batch_size, self._anchor
        blank = torch.full((batch_size,), float("nan"), dtype=torch.float32, device=anchor)
        score = blank
        alarm = torch.zeros(batch_size, dtype=torch.bool, device=anchor)
        marked = deciding.nonzero(as_tuple=False).squeeze(-1)
        if result is None or marked.numel() == 0:
            return score, alarm, blank.clone()
        sequence = (marked // state.seq_len).to(anchor)
        u0 = group_mean(state.u0.index_select(0, marked.to(state.u0.device)).to(anchor), sequence, batch_size)
        if result.pool_score is not None:
            score = blank.index_copy(0, result.pool_sequences, result.pool_score)
        rows = state.decision.rows.to(anchor)
        braked = (result.verdict == VERDICT_BRAKE) & deciding.to(anchor).index_select(0, rows)
        alarm = alarm.index_fill(0, rows[braked] // state.seq_len, True)
        return score, alarm, u0

    # ------------------------------------------------------------------ package I/O (see scar_moe.io)
    def save_pretrained(self, path: str | Path) -> None:
        """Write the modular adapter package (spec §7 layout) to `path`."""
        from .io import save_adapter

        save_adapter(self, path)

    @classmethod
    def from_pretrained(cls, model: nn.Module, path: str | Path, *, attach: bool = True) -> ScarMoE:
        """Load an adapter package for `model` and (by default) attach it."""
        from .io import load_adapter

        return load_adapter(model, path, attach=attach)

    def save_organ(self, name: str, path: str | Path) -> Path:
        """Export one mounted organ as a hot-swappable `organ_<name>.safetensors` file; returns the file path."""
        from .io import save_organ

        return save_organ(self, name, path)

    def mount_organ(self, path: str | Path, name: str | None = None) -> DomainOrgan:
        """Mount an organ file exported by `save_organ` / `save_pretrained` (optionally under a new name)."""
        from .io import load_organ

        return load_organ(self, path, name=name)
