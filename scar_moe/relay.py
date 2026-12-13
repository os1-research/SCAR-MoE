"""Latent relay in context-replay mode (DESIGN §4.4 with addendum A1, A2, A10, A11, A12; architecture;
architecture).

Pass 0 runs the unmodified model while hooks capture, for the gated rows only: the zone input, the mixer output and
injection weights of every zone layer (so the mixer injection `A_l` can be rebuilt exactly), the pass-0 MoE
injections and expert indices, and the zone output. `LatentRelay.run` then replays the MoE sub-layers of the zone
on those rows through `.forward` of the frozen sub-modules: no sequence mixer is re-entered, no module hook fires
and the cache is never touched.

Two roles of the falsifier (`RelayOptions.falsifier_role`):

- `coupled` (legacy): the falsifier stream writes into the hypothesis stream (refine, feedback), its experts are
  barred from the hypothesis router, and `D_clash` takes part in halting.
- `critic` : the falsifier only reads detached copies of the hypothesis stream. The hypothesis stream,
  its halting and therefore the committed state do not depend on it in any way; `D_clash` is reported and drives
  the brake gate, the single door through which the critic acts (invariant I8: brake closed => the output is
  identical for any falsifier parameters and with the falsifier ablated).

The critic's door : with `critic_scope == "decision"` the falsifier stream runs on the decision rows only,
and every other row reports `D_clash = NaN`, which nothing here reads. With `brake_pool == "sequence"` the gate is
one value per sequence, taken from the mean `D_clash` of its decision rows; `brake_action == "signal"` publishes
score, gate and verdict and commits no brake term.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .backbone import moe_block
from .gate import SMALL_INIT_STD, UncertaintyProbe
from .organs import DenseFalsifierOrgan, DenseRelayOrgan, FalsifierOrgan, RelayOrgan
from .verdict import VERDICT_BRAKE, VERDICT_CONSENSUS, VERDICT_FAST, VERDICT_UNRESOLVED, EpistemicBrake, VerdictHead, commit

EXCLUSIVE_FALLBACK = 30.0  # logit penalty per unit of usage for rows that cannot be served with fresh experts only


@dataclass
class ZoneCapture:
    """Pass-0 quantities of the gated rows, kept on the anchor device (the device of layer `l_end`)."""

    rows: Tensor  # (G,) sorted flat indices into B*T
    anchor: torch.device
    h_start: Tensor | None = None  # (G, hc*d) input of layer l_start (detached)
    mixer_out: dict[int, Tensor] = field(default_factory=dict)  # (G, d) sequence-mixer output per zone layer
    mixer_gain: dict[int, Tensor] = field(default_factory=dict)  # (G, hc) attention injection weights (HC backbones)
    moe_gain: dict[int, Tensor] = field(default_factory=dict)  # transient (G, hc) MoE injection weights (HC backbones)
    pass0_indices: dict[int, Tensor] = field(default_factory=dict)  # (G, K) pass-0 experts per zone layer (MoE only)
    pass0_scores: dict[int, Tensor] = field(default_factory=dict)  # (G, K) pass-0 routing weights (for W-EMG signals)
    d_m0: Tensor | None = None  # (G, hc*d) sum of the pass-0 MLP/MoE injections M_l
    h_end0: Tensor | None = None  # (G, hc*d) output of layer l_end
    open: bool = True
    _rows_by_device: dict[torch.device, Tensor] = field(default_factory=dict, repr=False)

    def rows_on(self, device: torch.device) -> Tensor:
        if device not in self._rows_by_device:
            self._rows_by_device[device] = self.rows.to(device)
        return self._rows_by_device[device]

    def take(self, tensor: Tensor) -> Tensor:
        """Gated rows of a `(B, T, x)` / `(B*T, x)` activation, moved to the anchor device."""
        flat = tensor.reshape(-1, tensor.shape[-1])
        return flat.index_select(0, self.rows_on(flat.device)).to(self.anchor)

    def add_moe_output(self, layer_idx: int, output_rows: Tensor) -> None:
        """Accumulate `M_l` (`(out[..., None, :] * inj[..., None]).flatten(-2)` for HC, or `out` for 1-stream)."""
        gain = self.moe_gain.pop(layer_idx, None)
        injection = output_rows if gain is None else (output_rows.unsqueeze(-2) * gain.unsqueeze(-1)).flatten(-2)
        self.d_m0 = injection if self.d_m0 is None else self.d_m0 + injection

    def close(self) -> None:
        """Drop the captured activations once the relay has consumed them."""
        self.open = False
        self.h_start = self.h_end0 = self.d_m0 = None
        for store in (self.mixer_out, self.mixer_gain, self.moe_gain, self.pass0_indices, self.pass0_scores):
            store.clear()


@dataclass(frozen=True)
class RelayOptions:
    """Per-forward relay settings resolved from the config and the control session."""

    t_max: int
    t_min: int
    tau_loop: float
    tau_safe: float
    tau_danger: float
    eta: float
    kappa: float
    alpha_b: float
    halt_temperature: float
    soft: bool
    halt_train: str = "mixture"
    commit_weighting: str = "straight_through"
    fork_mode: str = "additive"
    anti_repeat_mode: str = "penalty"
    use_hint: bool = True
    use_bridge: bool = True
    use_anti_repeat: bool = True
    use_falsifier: bool = True
    use_relay_organ: bool = True
    use_brake: bool = True
    falsifier_role: str = "coupled"  # "critic": the falsifier reads detached copies and drives the brake only
    brake_gate: str = "sigmoid"  # "hinge": clamp((D - tau_danger) / brake_width, 0, 1)
    brake_width: float = 0.05
    brake_scope: str = "all"  # "decision": the brake acts on decision rows only
    brake_force: bool = False  # open the gate fully on decision rows, whatever D_clash says
    brake_pool: str = "row"  # "sequence": one gate per sequence, from the mean D_clash of its decision rows
    brake_action: str = "steer"  # "signal": gate and verdict are published, no brake term is committed
    critic_scope: str = "all"  # "decision" (critic role): the falsifier stream runs on decision rows only
    convergence_tol: float = 0.0  # > 0 halts active rows early when relative L2 state drift <= convergence_tol
    telemetry: bool = False
    trace: bool = False


@dataclass
class CycleTrace:
    active: Tensor  # (n,) indices into the gated rows that ran this cycle
    hint: Tensor | None
    proposal: Tensor
    fused: Tensor
    d_clash: Tensor
    u_end: Tensor
    halted: Tensor
    indices: dict[int, Tensor] = field(default_factory=dict)  # hypothesis experts per zone layer
    falsifier_indices: dict[int, Tensor] = field(default_factory=dict)  # one row per row of `critic`
    critic: Tensor | None = None  # (m,) indices into the gated rows the falsifier stream ran on in this cycle
    relay_organ_indices: dict[int, Tensor] = field(default_factory=dict)  # relay-organ experts per zone layer


@dataclass
class RelayTrace:
    """Detached debugging record of one relay run (`session(debug=True)`)."""

    rows: Tensor
    h_start: Tensor
    h_end0: Tensor
    pass0_indices: dict[int, Tensor]
    cycles: list[CycleTrace] = field(default_factory=list)
    committed: Tensor | None = None


@dataclass
class RelayResult:
    committed: Tensor  # (G, hc*d) new rows for the output of layer l_end
    u_end: Tensor  # (T_max, G) exit-probe value per cycle (0 where the row was inactive)
    d_clash: Tensor  # (T_max, G): 0 where the row was inactive, NaN where the critic was not run on an active row
    active: Tensor  # (T_max, G) bool
    halt_weights: Tensor  # (T_max, G) stopping probabilities p_t (one-hot at the halting cycle in hard mode)
    brake_weight: Tensor  # (G,) what multiplies `kappa * v_brake` in the commit
    cycles: Tensor  # (G,) cycles executed per row
    verdict: Tensor  # (G,) verdict code of the hard decision table
    brake_gate: Tensor | None = None  # (G,) gate value in [0, 1]: 0 outside the brake scope, 1 where forced
    d_final: Tensor | None = None  # (G,) D_clash weighted like the row's commit; NaN without a critic value
    pool_sequences: Tensor | None = None  # (S,) sorted indices of the sequences that hold decision rows
    pool_score: Tensor | None = None  # (S,) float32 mean of `d_final` over the decision rows of each of them
    fresh: Tensor | None = None  # (T_max, G) experts not used before at the same layer (telemetry only)
    expert_evals: int = 0  # routed-expert evaluations spent by the relay
    virtual_evals: int = 0  # falsifier / relay-organ / domain-organ virtual-expert evaluations spent by the relay
    row_layers: int = 0  # (row, layer) MoE sub-layer re-entries
    slots_per_cycle: int = 0  # hypothesis expert slots one row uses in one cycle (all zone layers)
    trace: RelayTrace | None = None


class RelayHost(Protocol):
    """What the relay needs from the wrapper for the rows it is replaying."""

    def relay_bias(self, layer_idx: int, local_rows: Tensor | None) -> Tensor | None:
        """Clamped domain-mask router bias for the given gated rows (`None` = all of them)."""

    def relay_organs(
        self, layer_idx: int, mlp: nn.Module, mixed: Tensor, local_rows: Tensor | None
    ) -> tuple[Tensor | None, int]:
        """Domain-organ contribution to the MoE block output for those rows, and the virtual experts evaluated."""


class LatentBridge(nn.Module):
    """Hint of relay cycle `t` from the previous expert contribution `x = dM_prev`, in one of two parametrisations.

    `init == "zero"` : `hint_t = beta[t] * x + (unflat(x) @ V) @ U.T + step_emb[t]`, with the free
    scalars `beta`, `U` and `step_emb` initialised to zero: the hint of a fresh adapter is exactly zero, so a relay
    cycle recomputes pass 0, and `beta`, `U` and `step_emb` receive a gradient from the first step on (`V`, the
    read side of the low-rank pair, from the second: its gradient is proportional to `U`).

    `init == "legacy"`: `hint_t = sigmoid(beta_logit[t]) * (x + (unflat(x) @ V) @ U.T) + step_emb[t]`, the gate at
    `beta_init` and small random `U` / `step_emb`. This is what every package saved before legacy holds.

    The two differ in one parameter name (`beta` / `beta_logit`), so a state dict names its parametrisation.
    """

    def __init__(
        self, hidden_size: int, hc_count: int, rank: int, t_max: int, beta_init: float = 0.1, init: str = "legacy"
    ) -> None:
        super().__init__()
        if init not in ("zero", "legacy"):
            raise ValueError(f"unknown bridge_init {init!r}; expected 'zero' or 'legacy'")
        self.hidden_size, self.hc_count, self.init = hidden_size, hc_count, init
        self.V = nn.Parameter(torch.empty(hidden_size, rank))
        self.U = nn.Parameter(torch.empty(hidden_size, rank))
        if init == "zero":
            self.beta = nn.Parameter(torch.zeros(t_max))
        else:
            self.beta_logit = nn.Parameter(torch.full((t_max,), math.log(beta_init / (1.0 - beta_init))))
        self.step_emb = nn.Parameter(torch.empty(t_max, hidden_size))
        # Both parametrisations draw the same numbers, so every component built after the bridge starts from the
        # same values whichever one is chosen.
        nn.init.normal_(self.V, std=1.0 / math.sqrt(hidden_size))
        nn.init.normal_(self.U, std=SMALL_INIT_STD)
        nn.init.normal_(self.step_emb, std=SMALL_INIT_STD)
        if init == "zero":
            nn.init.zeros_(self.U)
            nn.init.zeros_(self.step_emb)

    @property
    def cycles(self) -> int:
        """Relay cycles this bridge holds parameters for."""
        return self.step_emb.shape[0]

    def forward(self, d_m: Tensor, cycle: int, low_rank: bool = True) -> Tensor:
        """Float32 hint `(n, hc * d)` for 1-based `cycle` from the previous expert contribution `d_m`."""
        x = d_m.to(device=self.V.device, dtype=torch.float32)
        step = self.step_emb[cycle - 1].repeat(self.hc_count)
        if self.init == "zero":
            hint = self.beta[cycle - 1] * x
            if low_rank:
                streams = x.unflatten(-1, (self.hc_count, self.hidden_size))
                hint = hint + ((streams @ self.V) @ self.U.T).flatten(-2)
            return hint + step
        bridged = x
        if low_rank:
            streams = x.unflatten(-1, (self.hc_count, self.hidden_size))
            bridged = x + ((streams @ self.V) @ self.U.T).flatten(-2)
        beta = torch.sigmoid(self.beta_logit[cycle - 1])
        return beta * bridged + step


class AntiRepeat(nn.Module):
    """Router bias `-gamma * sum_{k<t} lam^(t-1-k) a_l^(k)` (penalty) or `-inf` on used experts (exclusive).

    `gamma = softplus(g_rep)` is a calibrated scalar: it only moves the discrete selection, so no useful gradient
    is expected through it (A11). Exclusive mode ignores it.
    """

    def __init__(self, gamma_init: float, decay: float) -> None:
        super().__init__()
        self.g_rep = nn.Parameter(torch.tensor(math.log(math.expm1(gamma_init))))
        self.register_buffer("decay", torch.tensor(float(decay)))

    @property
    def gamma(self) -> Tensor:
        return F.softplus(self.g_rep)

    def forward(
        self,
        history: Sequence[Tensor],
        num_experts: int,
        slots: int,
        mode: str = "penalty",
        blocked: Tensor | None = None,
    ) -> Tensor:
        """Bias `(n, E)` for the cycle that follows `history` (`history[k]`: experts used in cycle `k`, 0 = pass 0).

        Exclusive mode bars every previously used expert for the rows that keep at least `slots` eligible experts
        once `blocked` (the falsifier set) is removed too; the other rows fall back to a fixed finite penalty so
        that fresh experts are still preferred and barred ones are never needed.
        """
        device = self.g_rep.device
        usage = torch.zeros(history[0].shape[0], num_experts, device=device)
        last = len(history) - 1
        for k, indices in enumerate(history):
            indices = indices.to(device)
            usage.scatter_add_(1, indices, (self.decay ** (last - k)).expand(indices.shape))
        if mode != "exclusive":
            return -self.gamma * usage
        used = usage > 0
        barred = used.clone()
        if blocked is not None:
            barred[:, blocked.to(device)] = True
        enough = (num_experts - barred.sum(dim=-1)) >= slots
        hard = torch.zeros_like(usage).masked_fill_(used, -math.inf)
        return torch.where(enough.unsqueeze(-1), hard, -EXCLUSIVE_FALLBACK * usage)


def _dense(values: Tensor, active: Tensor | None, size: int) -> Tensor:
    """Scatter per-active-row values into a `(size, ...)` tensor (zeros elsewhere), differentiably."""
    if active is None:
        return values
    out = torch.zeros((size, *values.shape[1:]), dtype=values.dtype, device=values.device)
    return out.index_copy(0, active.to(values.device), values)


def group_mean(values: Tensor, index: Tensor, size: int) -> Tensor:
    """Mean of `values (R,)` within each group `index (R,)` of `[0, size)`, float32 `(size,)`; NaN for an empty group.

    Written as a dense masked sum rather than `index_add`, which adds duplicate indices in no fixed order on some
    devices: the result is the same everywhere, and a non-finite value stays inside its own group.
    """
    member = index.unsqueeze(-1) == torch.arange(size, device=index.device)
    zero = torch.zeros((), dtype=torch.float32, device=values.device)
    total = torch.where(member, values.float().unsqueeze(-1), zero).sum(dim=0)
    count = member.sum(dim=0)
    return torch.where(count > 0, total / count.clamp_min(1), torch.full_like(total, math.nan))


def _count_fresh(used: Tensor, history: Sequence[Tensor]) -> Tensor:
    previous = torch.cat(list(history), dim=1)
    seen = (used.unsqueeze(-1) == previous.unsqueeze(1)).any(dim=-1)
    return (~seen).sum(dim=-1)


class LatentRelay:
    """Runs relay cycles on the flat list of gated rows and returns the committed zone output."""

    def __init__(
        self,
        layers: Sequence[nn.Module],
        zone: tuple[int, int, int],
        num_experts: int,
        top_k: int,
        norm_topk_prob: bool,
        *,
        bridge: LatentBridge | None,
        anti_repeat: AntiRepeat,
        falsifier: FalsifierOrgan | DenseFalsifierOrgan,
        verdict: VerdictHead,
        brake: EpistemicBrake,
        exit_probe: UncertaintyProbe,
        relay_organ: RelayOrgan | DenseRelayOrgan | None = None,
        has_hyper_connections: bool = True,
        is_moe: bool = True,
    ) -> None:
        self.layers = layers
        self.l_start, self.l_fork, self.l_end = zone
        self.num_experts, self.top_k, self.norm_topk_prob = num_experts, top_k, norm_topk_prob
        self.bridge, self.anti_repeat, self.falsifier = bridge, anti_repeat, falsifier
        self.verdict, self.brake, self.exit_probe = verdict, brake, exit_probe
        self.relay_organ = relay_organ
        self.has_hyper_connections = has_hyper_connections
        self.is_moe = is_moe
        self.devices: dict[int, torch.device] = {}

    @property
    def zone(self) -> range:
        return range(self.l_start, self.l_end + 1)

    # ------------------------------------------------------------------ pieces
    def _hint(self, d_m_prev: Tensor, q_prev: Tensor | None, cycle: int, opt: RelayOptions) -> Tensor | None:
        if not opt.use_hint:
            return None
        hint: Tensor | None = None
        if self.bridge is not None:
            hint = self.bridge(d_m_prev, cycle, low_rank=opt.use_bridge)
        if q_prev is not None:
            fb = self.verdict.feedback(q_prev)
            hint = fb.to(d_m_prev.device) if hint is None else hint + fb.to(hint.device)
        return hint

    def _router_bias(
        self,
        layer_idx: int,
        history: Sequence[Tensor],
        active: Tensor | None,
        host: RelayHost,
        opt: RelayOptions,
        fork: bool,
        slots: int,
    ) -> Tensor | None:
        """Clamped domain mask + anti-repeat term + `-inf` on the falsifier experts (the last two are not clamped)."""
        bias = host.relay_bias(layer_idx, active)
        blocked = self.falsifier.expert_index(layer_idx) if fork else None
        if opt.use_anti_repeat and opt.anti_repeat_mode != "off":
            repeat = self.anti_repeat(history, self.num_experts, slots, opt.anti_repeat_mode, blocked)
            bias = repeat if bias is None else bias.to(repeat.device) + repeat
        if blocked is not None:
            device = blocked.device if bias is None else bias.device
            barred = torch.zeros(self.num_experts, device=device).index_fill_(0, blocked.to(device), -math.inf)
            bias = barred if bias is None else bias + barred
        return bias

    @staticmethod
    def _brake_gate(d_clash: Tensor, deciding: Tensor, opt: RelayOptions, critic_ran: bool) -> Tensor:
        """Gate value per row from its `D_clash`, restricted to the brake scope (float32 `(n,)`).

        In the critic role the gate is the only way the falsifier reaches the output, so it fails closed: no
        falsifier stream, or a non-finite `D_clash`, give exactly 0.
        """
        critic = opt.falsifier_role == "critic"
        if not opt.use_brake or (critic and not critic_ran):
            return torch.zeros_like(d_clash)
        gate = EpistemicBrake.gate(
            d_clash, opt.tau_danger, kind=opt.brake_gate, alpha_b=opt.alpha_b, width=opt.brake_width
        )
        if critic:
            gate = torch.nan_to_num(gate, nan=0.0)
        if opt.brake_scope == "decision":
            gate = torch.where(deciding, gate, torch.zeros_like(gate))
        return gate

    @staticmethod
    def _sequence_gate(score: Tensor, opt: RelayOptions) -> Tensor:
        """Gate of every pooled sequence from its score (float32 `(S,)`); a non-finite score gives exactly 0."""
        finite = torch.isfinite(score)
        # The score is replaced before the gate reads it, so that a NaN cannot reach the gate's gradient either.
        gate = EpistemicBrake.gate(
            torch.where(finite, score, torch.zeros_like(score)),
            opt.tau_danger,
            kind=opt.brake_gate,
            alpha_b=opt.alpha_b,
            width=opt.brake_width,
        )
        return torch.where(finite, gate, torch.zeros_like(gate))

    @staticmethod
    def _pool(
        d_final: Tensor, deciding: Tensor, sequence: Tensor | None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor] | None:
        """Mean of `d_final` over the decision rows of every sequence that has some.

        Returns `(rows (R,), group (R,), sequences (S,), score (S,))`: the decision rows, the position of each
        row's sequence in `sequences` (sorted, distinct), and the float32 scores; `None` without decision rows or
        without `sequence`.
        """
        rows = deciding.nonzero(as_tuple=False).squeeze(-1)
        if sequence is None or rows.numel() == 0:
            return None
        sequences, group = torch.unique(sequence.index_select(0, rows), sorted=True, return_inverse=True)
        return rows, group, sequences, group_mean(d_final.index_select(0, rows), group, sequences.numel())

    # ------------------------------------------------------------------ main loop
    def run(
        self,
        cap: ZoneCapture,
        u0: Tensor,
        rho: Tensor,
        host: RelayHost,
        opt: RelayOptions,
        generator: torch.Generator | None = None,
        deciding: Tensor | None = None,
        sequence: Tensor | None = None,
    ) -> RelayResult:
        """Run the relay cycles on the captured rows.

        `deciding (G,)` marks the decision rows among them and `sequence (G,)` names the sequence every row belongs
        to (`row // seq_len`): the brake score of a sequence is the mean `D_clash` of its decision rows.
        """
        zone = self.zone
        if cap.h_start is None or cap.h_end0 is None or cap.d_m0 is None:
            raise RuntimeError("zone capture is incomplete: the relay must run from the hook on layer l_end")
        missing = [
            index
            for index in zone
            if index not in cap.mixer_out
            or (self.has_hyper_connections and index not in cap.mixer_gain)
            or (self.is_moe and index not in cap.pass0_indices)
        ]
        if missing:
            raise RuntimeError(f"zone capture is missing layers {missing}; were they run through their modules?")
        g, anchor = cap.rows.numel(), cap.anchor
        h_end0 = cap.h_end0
        dtype = h_end0.dtype
        t_max = opt.t_max
        split_k = math.ceil(self.top_k / 2) if self.is_moe else 0
        critic = opt.falsifier_role == "critic"
        narrow = critic and opt.critic_scope == "decision"  # the falsifier stream runs on decision rows only
        pooled = opt.brake_pool == "sequence"  # one gate per sequence instead of one per row
        if pooled and not (critic and opt.brake_scope == "decision" and opt.brake_gate == "hinge"):
            raise ValueError(
                "brake_pool='sequence' needs falsifier_role='critic', brake_scope='decision' and brake_gate='hinge'"
            )
        if deciding is None:
            deciding = torch.zeros(g, dtype=torch.bool, device=anchor)
        else:
            deciding = deciding.to(device=anchor, dtype=torch.bool)
        if sequence is not None:
            sequence = sequence.to(anchor)
        elif pooled and bool(deciding.any()):
            raise ValueError("brake_pool='sequence' needs `sequence`, the sequence index of every captured row")
        organ = self.relay_organ if opt.use_relay_organ else None
        organ_live = organ.live_cells() if organ is not None else None

        history: dict[int, list[Tensor]] = (
            {index: [cap.pass0_indices[index]] for index in zone} if self.is_moe else {}
        )
        active: Tensor | None = None  # None -> every gated row, in capture order
        d_m_prev: Tensor = cap.d_m0
        q_prev: Tensor | None = None

        zeros = torch.zeros(g, dtype=torch.float32, device=anchor)
        u_rec, d_rec, w_rec = [zeros] * t_max, [zeros] * t_max, [zeros] * t_max
        act_rec = [torch.zeros(g, dtype=torch.bool, device=anchor)] * t_max
        fresh_rec = [torch.zeros(g, dtype=torch.long, device=anchor)] * t_max if opt.telemetry else None
        cycles = torch.zeros(g, dtype=torch.long, device=anchor)
        verdict = torch.full((g,), VERDICT_FAST, dtype=torch.long, device=anchor)
        decided = torch.zeros(g, dtype=torch.bool, device=anchor)
        final = torch.zeros(g, h_end0.shape[-1], dtype=torch.float32, device=anchor)
        brake_weight = zeros
        brake_gate = zeros
        d_final = zeros  # D_clash of every row, weighted over the cycles exactly like the proposal it commits
        u_final = zeros  # exit-probe u_end weighted over the cycles like the committed proposal
        prev_proposal = h_end0.float()
        remain = torch.ones(g, dtype=torch.float32, device=anchor)  # prod_{s<t} (1 - lam_s)
        result = RelayResult(h_end0, zeros, zeros, act_rec[0], zeros, zeros, cycles, verdict)
        trace = None
        if opt.trace:
            trace = RelayTrace(
                rows=cap.rows.detach(),
                h_start=cap.h_start.detach(),
                h_end0=h_end0.detach(),
                pass0_indices=dict(cap.pass0_indices),
            )

        for t in range(1, t_max + 1):
            local = torch.arange(g, device=anchor) if active is None else active
            n = local.numel()

            def pick(x: Tensor, _active: Tensor | None = active) -> Tensor:
                return x if _active is None else x.index_select(0, _active)

            # Critic role: the falsifier never writes into the hypothesis stream, so the hint has no feedback term.
            hint = self._hint(d_m_prev, None if critic else q_prev, t, opt)
            state = pick(cap.h_start)
            if hint is not None:
                hint = hint.to(device=anchor, dtype=dtype)
                state = state + hint
            d_m: Tensor | None = None
            p_acc: Tensor | None = None
            q_acc: Tensor | None = None
            fresh = torch.zeros(n, dtype=torch.long, device=anchor) if opt.telemetry else None
            step = CycleTrace(local, hint, state, state, zeros, zeros, decided) if trace is not None else None
            deciding_t = pick(deciding)
            # Rows of this cycle the falsifier stream runs on (`None`: all of them). A critic scoped to the decision
            # rows reads those alone, and nothing when the cycle has none: the brake cannot act anywhere else.
            judged: Tensor | None = None
            use_falsifier = opt.use_falsifier
            if narrow and use_falsifier:
                marked = deciding_t.nonzero(as_tuple=False).squeeze(-1)
                use_falsifier = marked.numel() > 0
                judged = marked if 0 < marked.numel() < n else None
            if step is not None:
                step.critic = local[:0] if not use_falsifier else local if judged is None else local[judged]

            for index in zone:
                layer, device = self.layers[index], self.devices.get(index, anchor)
                # A_l rebuilt exactly as the layer does it; the sequence mixer itself is never re-run.
                if self.has_hyper_connections:
                    injection = (
                        pick(cap.mixer_out[index]).unsqueeze(-2) * pick(cap.mixer_gain[index]).unsqueeze(-1)
                    ).flatten(-2)
                    state = (state + injection).to(device)
                    mixed, hyper_in, inject_w = layer.mlp_hyper_connection.forward(state)
                else:
                    state = (state + pick(cap.mixer_out[index])).to(device)
                    mixed, hyper_in, inject_w = layer.post_attention_layernorm.forward(state), state, None
                reads = use_falsifier and index >= self.l_fork  # the falsifier stream runs at this layer
                # Only a coupled falsifier shapes the hypothesis router (its experts barred, split slots): the
                # hypothesis stream of the critic role is the one of an adapter without a falsifier.
                fork = reads and not critic
                if self.is_moe:
                    slots = split_k if fork and opt.fork_mode == "split" else self.top_k
                    bias = self._router_bias(index, history[index], active, host, opt, fork, slots)
                    out, used = moe_block(layer.mlp, mixed, slots, self.norm_topk_prob, bias)
                else:
                    slots = 0
                    out, used = layer.mlp.forward(mixed), None
                organs, organ_evals = host.relay_organs(index, layer.mlp, mixed, active)
                if organs is not None:
                    out = out + organs.to(out)
                if organ is not None and organ_live[t - 1][organ.column(index)]:
                    extra, picked = organ(t, index, layer.mlp, mixed)
                    out = out + extra.to(out)
                    result.virtual_evals += n * picked.shape[-1]
                    if step is not None:
                        step.relay_organ_indices[index] = picked.detach().to(anchor)
                if used is not None:
                    used = used.to(anchor)
                    if fresh is not None:
                        fresh = fresh + _count_fresh(used, history[index])
                    history[index].append(used)
                    result.expert_evals += n * slots
                    if t == 1:
                        result.slots_per_cycle += slots
                    if step is not None:
                        step.indices[index] = used
                result.virtual_evals += organ_evals
                result.row_layers += n
                if reads:
                    falsifier = self.falsifier.layer(index)
                    # Critic role: everything the falsifier reads from the hypothesis stream is detached.
                    seen, h_pro = (mixed.detach(), out.detach()) if critic else (mixed, out)
                    if judged is not None:
                        chosen_rows = judged.to(device)
                        seen, h_pro = seen.index_select(0, chosen_rows), h_pro.index_select(0, chosen_rows)
                    q_run = torch.zeros_like(h_pro) if q_acc is None else q_acc.to(device)
                    h_anti, chosen = falsifier(layer.mlp, seen, h_pro, q_run)
                    p_acc = h_pro.to(anchor) if p_acc is None else p_acc + h_pro.to(anchor)
                    q_acc = (q_run + h_anti).to(anchor)
                    result.virtual_evals += h_pro.shape[0] * falsifier.top_k
                    if step is not None:
                        step.falsifier_indices[index] = chosen.detach().to(anchor)
                if inject_w is None:
                    moe_injection = out
                    state = (hyper_in + moe_injection).to(anchor)
                else:
                    moe_injection = (out.unsqueeze(-2) * inject_w.unsqueeze(-1)).flatten(-2)
                    state = (hyper_in + moe_injection).to(anchor)
                d_m = moe_injection.to(anchor) if d_m is None else d_m + moe_injection.to(anchor)

            proposal = state if hint is None else state - hint
            # D_clash of the cycle, and the per-row gate it gives (unused when the gate is pooled per sequence).
            gate_t = torch.zeros(n, dtype=torch.float32, device=anchor)
            if p_acc is None or q_acc is None:
                # No critic value. A critic scoped to the decision rows says so (NaN); the older scopes report 0.
                d_t = torch.full((n,), math.nan if narrow else 0.0, dtype=torch.float32, device=anchor)
                if not pooled:
                    gate_t = self._brake_gate(d_t, deciding_t, opt, critic_ran=False)
            elif judged is None:
                d_t = self.verdict.clash(p_acc, q_acc).to(anchor)
                if not pooled:
                    gate_t = self._brake_gate(d_t, deciding_t, opt, critic_ran=True)
            else:
                d_run = self.verdict.clash(p_acc, q_acc).to(anchor)
                d_t = torch.full_like(gate_t, math.nan).index_copy(0, judged, d_run.float())
                if not pooled:  # taken from the judged rows alone: a NaN never enters a gate
                    gate_run = self._brake_gate(d_run, deciding_t.index_select(0, judged), opt, critic_ran=True)
                    gate_t = gate_t.index_copy(0, judged, gate_run.float())
            u_t = self.exit_probe(proposal).to(anchor)
            if critic:
                fused = self.verdict.fuse(proposal, d_t, None, opt.eta).to(anchor)  # fused = proposal
                halt, code = self.verdict.decide_exit(
                    u_t.detach(), t, t_min=opt.t_min, t_max=t_max, tau_loop=opt.tau_loop
                )
            else:
                fused = self.verdict.fuse(proposal, d_t, q_acc, opt.eta).to(anchor)
                halt, code = self.verdict.decide(
                    d_t.detach(),
                    u_t.detach(),
                    t,
                    t_min=opt.t_min,
                    t_max=t_max,
                    tau_safe=opt.tau_safe,
                    tau_loop=opt.tau_loop,
                    tau_danger=opt.tau_danger,
                )
                if t == t_max and (opt.brake_scope == "decision" or not opt.use_brake):
                    # No brake verdict where the brake cannot act: outside its scope, or when it is ablated.
                    allowed = deciding_t if opt.use_brake else torch.zeros_like(deciding_t)
                    code = torch.where((code == VERDICT_BRAKE) & ~allowed, VERDICT_UNRESOLVED, code)

            if opt.convergence_tol > 0.0:
                ref_prop = pick(prev_proposal)
                rel_drift = (proposal.detach().float() - ref_prop).norm(dim=-1) / (ref_prop.norm(dim=-1) + 1e-6)
                if t >= opt.t_min and t < t_max:
                    converged = rel_drift <= float(opt.convergence_tol)
                    halt = halt | converged
                    code = torch.where(converged, VERDICT_CONSENSUS, code)
                prev_proposal = prev_proposal.index_copy(0, local, proposal.detach().float())

            u_rec[t - 1], d_rec[t - 1] = _dense(u_t, active, g), _dense(d_t, active, g)
            act_rec[t - 1] = torch.zeros(g, dtype=torch.bool, device=anchor).index_fill_(0, local, True)
            if fresh_rec is not None and fresh is not None:
                fresh_rec[t - 1] = _dense(fresh, active, g)
            if step is not None and trace is not None:
                step.proposal, step.fused = proposal.detach(), fused.detach()
                step.d_clash, step.u_end, step.halted = d_t.detach(), u_t.detach(), halt
                step.hint = None if hint is None else hint.detach()
                trace.cycles.append(step)

            if opt.soft:
                # Training: every gated row runs all cycles. p_t = lam_t * prod_{s<t}(1 - lam_s), remainder at T_max.
                if t < t_max:
                    if critic:
                        lam = self.verdict.exit_probability(u_t, opt.tau_loop, opt.halt_temperature)
                    else:
                        lam = self.verdict.halting_probability(
                            d_t, u_t, opt.tau_safe, opt.tau_loop, opt.halt_temperature
                        )
                    if t < opt.t_min:
                        lam = torch.zeros_like(lam)
                    weight = remain * lam
                    remain = remain * (1.0 - lam)
                    draw = lam.detach()
                else:
                    weight = remain
                    if not critic:  # coupled: the gate of the last cycle, weighted by p_Tmax (A10)
                        brake_gate = gate_t
                        brake_weight = remain * gate_t
                    draw = torch.ones_like(remain)
                if opt.halt_train == "sample":
                    sampled = (torch.rand(n, generator=generator).to(anchor) < draw) & ~decided
                    final = torch.where(sampled.unsqueeze(-1), fused, final)
                    verdict = torch.where(sampled, code, verdict)
                    decided = decided | sampled
                    d_final = torch.where(sampled, d_t, d_final)
                    u_final = torch.where(sampled, u_t.float(), u_final)
                    if critic:  # the gate of the cycle that is committed
                        brake_gate = torch.where(sampled, gate_t, brake_gate)
                else:
                    final = final + weight.unsqueeze(-1) * fused
                    newly = halt & ~decided
                    verdict = torch.where(newly, code, verdict)
                    decided = decided | halt
                    # In the critic role p_t belongs to the answer path and is a constant for everything the
                    # critic produces: its score, and the expectation of the hard gate rule.
                    d_final = d_final + (weight.detach() if critic else weight) * d_t
                    u_final = u_final + weight * u_t.float()
                    if critic:
                        brake_gate = brake_gate + weight.detach() * gate_t
                w_rec[t - 1] = weight
                cycles = torch.full_like(cycles, t)
                d_m_prev, q_prev = d_m, q_acc
                continue

            halted = local[halt]
            final = final.index_copy(0, halted, fused[halt])
            verdict = verdict.index_copy(0, halted, code[halt])
            cycles = cycles.index_fill(0, halted, t)
            w_rec[t - 1] = torch.zeros(g, dtype=torch.float32, device=anchor).index_fill_(0, halted, 1.0)
            brake_gate = brake_gate.index_copy(0, halted, gate_t[halt])  # the gate of each row's last cycle
            d_final = d_final.index_copy(0, halted, d_t[halt].float())
            u_final = u_final.index_copy(0, halted, u_t[halt].float())
            if t == t_max:
                if not critic:  # coupled: the decision table brakes at T_max only
                    braked = (code == VERDICT_BRAKE).to(gate_t.dtype)
                    brake_weight = _dense(braked * gate_t, active, g)
                break
            keep = ~halt
            if not bool(keep.any()):
                break
            if bool(halt.any()):
                active = local[keep]
                d_m = d_m[keep]
                # Only a coupled falsifier carries its stream into the next cycle (the feedback term of the hint).
                q_acc = None if q_acc is None or critic else q_acc[keep]
                history = {index: [entry[keep] for entry in entries] for index, entries in history.items()}
            d_m_prev, q_prev = d_m, q_acc

        # Without a falsifier stream no row has a critic value: the score is NaN, whatever `d_clash` reports per
        # cycle (0 in the older scopes). A critic scoped to the decision rows already left NaN on every other row.
        if not opt.use_falsifier:
            d_final = torch.full_like(d_final, math.nan)
        pool = self._pool(d_final, deciding, sequence)
        if pooled:
            # One decision per sequence : the gate of the pooled score, on every decision row of the
            # sequence. It fails closed like the per-row gate: brake ablated, no critic value, non-finite score.
            brake_gate = zeros
            if pool is not None and opt.use_brake and opt.use_falsifier:
                rows, group, _, score = pool
                brake_gate = zeros.index_copy(0, rows, self._sequence_gate(score, opt).index_select(0, group))
        forced = deciding if opt.brake_force and opt.use_brake else None
        if forced is not None:
            brake_gate = torch.where(forced, torch.ones_like(brake_gate), brake_gate)
        if critic:
            # The brake is the critic's only door to the output: open gate <=> verdict `brake`. The commit sees the
            # gate as a constant, so no language-model loss reaches the critic through it.
            brake_weight = brake_gate
            verdict = torch.where(brake_gate > 0, VERDICT_BRAKE, verdict)
            applied = brake_weight.detach()
        else:
            if forced is not None:
                brake_weight = torch.where(forced, torch.ones_like(brake_weight), brake_weight)
                verdict = torch.where(forced, VERDICT_BRAKE, verdict)
            applied = brake_weight
        if opt.brake_action == "signal":
            # Gate and verdict stand as published; nothing multiplies the brake vector .
            brake_weight = applied = torch.zeros_like(brake_weight)
        brake_term = self.brake(applied, opt.kappa).to(anchor)
        result.committed = commit(
            h_end0, final, u0.to(anchor), rho.to(anchor), brake_term, opt.commit_weighting, u_final=u_final
        )
        result.u_end, result.d_clash = torch.stack(u_rec), torch.stack(d_rec)
        result.active, result.halt_weights = torch.stack(act_rec), torch.stack(w_rec)
        result.brake_weight, result.cycles, result.verdict = brake_weight, cycles, verdict
        result.brake_gate, result.d_final = brake_gate, d_final
        if pool is not None:
            result.pool_sequences, result.pool_score = pool[2], pool[3]
        result.fresh = torch.stack(fresh_rec) if fresh_rec is not None else None
        if trace is not None:
            trace.committed = result.committed.detach()
            result.trace = trace
        return result
