"""Organs as virtual experts: per-expert LoRA, routed banks, falsifier, domain and relay organs (DESIGN §4.5, A7,
architecture), and the query-only aim organ ."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .backbone import dequantize_weight, inspect_backbone, token_mixing_projections
from .config import OrganSpec
from .gate import SMALL_INIT_STD


class LockableAimLayer(nn.Module):
    """Co-locked low-rank delta on a layer's token-mixing linear projections (`1.0 §2.1.A`).

    For each targeted linear projection `p` (`q_proj`/`v_proj`/`o_proj` or `in_proj_qkv`/`out_proj`):
        y_p(x) = W_p x + g_o * (alpha / r) * B_p (A_p x)
    with `A_p ~ KaimingUniform(sqrt(5))` and `B_p = 0` at init (exact 0.0000 at step 0, non-zero step-1 grads).
    """

    def __init__(self, shapes: Mapping[str, tuple[int, int]], rank: int, alpha: float) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError(f"LockableAimLayer needs rank >= 1, got {rank}")
        self.rank, self.scale = int(rank), float(alpha) / float(rank)
        self.proj_names: tuple[str, ...] = tuple(sorted(shapes))
        self.A = nn.ParameterDict()
        self.B = nn.ParameterDict()
        self._key_map: dict[str, str] = {}
        for name in self.proj_names:
            out_f, in_f = shapes[name]
            key = name.replace(".", "__")
            self._key_map[name] = key
            a = nn.Parameter(torch.empty(rank, in_f))
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            self.A[key] = a
            self.B[key] = nn.Parameter(torch.zeros(out_f, rank))

    def is_silent(self, proj_name: str) -> bool:
        b = self.B[self._key_map[proj_name]]
        training_b = b.requires_grad and torch.is_grad_enabled()
        return not training_b and not bool(b.any())

    def delta(self, proj_name: str, x: Tensor) -> Tensor:
        """`(alpha / r) * B (A x)` as float32 on `B`'s device."""
        key = self._key_map[proj_name]
        return self.scale * _low_rank(x, self.A[key], self.B[key])

    def frobenius_penalty(self) -> Tensor:
        """Exact `sum_p ||(alpha / r) B_p A_p||_F^2 = sum_p s^2 * sum((B_p^T B_p) * (A_p A_p^T))` in O(r^2 d)."""
        total: Tensor | None = None
        s2 = self.scale * self.scale
        for name in self.proj_names:
            key = self._key_map[name]
            a, b = self.A[key].float(), self.B[key].float()
            gram_b = b.T @ b  # (r, r)
            gram_a = a @ a.T  # (r, r)
            term = s2 * (gram_b * gram_a).sum()
            total = term if total is None else total + term
        if total is None:
            return torch.zeros(())
        return total

    @torch.no_grad()
    def weight_deltas(self) -> dict[str, Tensor]:
        """Per-projection `(alpha / r) * B @ A` as float32 CPU tensors matching `module.weight.shape`."""
        out: dict[str, Tensor] = {}
        for name in self.proj_names:
            key = self._key_map[name]
            out[name] = (self.scale * (self.B[key].float() @ self.A[key].float())).cpu()
        return out


class LockableAim(nn.Module):
    """Per-layer collection of `LockableAimLayer`s owned by a `DomainOrgan` / `DenseDomainOrgan` (co-locked via g_o)."""

    def __init__(self, layers: Mapping[int, LockableAimLayer]) -> None:
        super().__init__()
        self.layers = nn.ModuleDict({str(k): v for k, v in sorted(layers.items())})

    def layer_indices(self) -> list[int]:
        return [int(k) for k in self.layers]

    def layer(self, index: int) -> LockableAimLayer | None:
        key = str(index)
        return self.layers[key] if key in self.layers else None

    def frobenius_penalty(self) -> Tensor:
        total: Tensor | None = None
        for mod in self.layers.values():
            term = mod.frobenius_penalty()
            total = term if total is None else total + term.to(total.device)
        return torch.zeros(()) if total is None else total


def recommended_aim_fraction(model: nn.Module) -> float:
    """Recommended `LockableAim` parameter share for `organ_mode='aim_wemg_delta'`.

    Ultra-sparse MoE backbones (`E >= 128`, e.g. 256-expert Qwen4) benefit from giving ~60% of the organ budget
    to every-token `LockableAim` projections while keeping 40% in W-EMG safe experts; dense SwiGLU and moderate
    MoE backbones (`E < 128`) work best at ~35%.
    """
    info = inspect_backbone(model)
    if info.is_moe and info.num_experts >= 128:
        return 0.60
    return 0.35


def match_param_budget(
    model: nn.Module,
    target_params: int,
    layers: Sequence[int],
    *,
    aim_fraction: float | str = 0.33,
    neurons_per_layer: int = 256,
    experts_per_layer: int = 4,
    aim_targets: Sequence[str] | None = None,
    tolerance: float = 0.02,
) -> dict[str, Any]:
    """Solve `(aim_rank, mlp_rank)` for `organ_mode='aim_wemg_delta'` matching `target_params` within `+-tolerance`.

    Allocates ~`aim_fraction` (pass `"auto"` to use `recommended_aim_fraction(model)`) to `LockableAim` and the
    rest to the W-EMG safe-room delta bank.
    """
    info = inspect_backbone(model)
    if aim_fraction == "auto":
        resolved_aim_frac = recommended_aim_fraction(model)
    else:
        resolved_aim_frac = float(aim_fraction)
    if not 0.0 < resolved_aim_frac < 1.0:
        raise ValueError(f"aim_fraction must lie in (0, 1) or be 'auto', got {aim_fraction!r}")
    layer_list = sorted(set(int(l) for l in layers))
    # Exact parameter count per rank-1 unit of LockableAim across `layer_list`
    aim_per_rank = 0
    for l in layer_list:
        projs = token_mixing_projections(info.layers[l], aim_targets)
        for mod in projs.values():
            aim_per_rank += int(mod.in_features) + int(mod.out_features)
    if aim_per_rank <= 0:
        raise ValueError(f"no token-mixing projections found on layers {layer_list} with targets={aim_targets}")

    # Exact parameter count per rank-1 unit of W-EMG Delta MLP/MoE across `layer_list`
    d = info.hidden_size
    if info.is_moe:
        inter = info.intermediate_size
        # Per layer: experts_per_layer * (r * (d + 2*inter + inter + d)) + router_delta (experts_per_layer * d)
        mlp_fixed = len(layer_list) * (experts_per_layer * d + 1)  # router_delta + gain
        mlp_per_rank = len(layer_list) * experts_per_layer * (2 * d + 3 * inter)
    else:
        # Per layer: r * (d + 2*k_safe + k_safe + d) (gain frozen/not counted if delta, +1 minor)
        mlp_fixed = 0
        mlp_per_rank = len(layer_list) * (2 * d + 3 * neurons_per_layer)

    best: dict[str, Any] | None = None
    best_err = float("inf")
    for r_aim in range(1, 33):
        p_aim = r_aim * aim_per_rank
        rem = target_params - p_aim - mlp_fixed
        if rem < mlp_per_rank:
            break
        for r_mlp in (max(1, rem // mlp_per_rank), max(1, (rem + mlp_per_rank - 1) // mlp_per_rank)):
            p_mlp = r_mlp * mlp_per_rank + mlp_fixed
            total = p_aim + p_mlp
            rel_err = abs(total - target_params) / max(target_params, 1)
            # Prefer solutions within tolerance AND close to desired aim_fraction
            frac_pen = abs((p_aim / max(total, 1)) - resolved_aim_frac)
            score = (0 if total <= target_params * (1.0 + tolerance) else 10.0) + rel_err + 0.15 * frac_pen
            if score < best_err:
                best_err = score
                best = {
                    "aim_rank": int(r_aim),
                    "aim_alpha": float(2 * r_aim),
                    "mlp_rank": int(r_mlp),
                    "mlp_alpha": float(2 * r_mlp),
                    "aim_params": int(p_aim),
                    "mlp_params": int(p_mlp),
                    "total_params": int(total),
                    "aim_share": float(p_aim / max(total, 1)),
                    "ratio_to_target": float(total / max(target_params, 1)),
                    "aim_targets": None if aim_targets is None else list(aim_targets),
                }
    if best is None:
        raise ValueError(f"cannot fit target_params={target_params} across {len(layer_list)} layers")
    return best


def _gate(experts: nn.Module, gate_up: Tensor) -> Tensor:
    """`act(gate) * up`, through the experts module's own gating function when it has one."""
    apply = getattr(experts, "_apply_gate", None)
    if apply is not None:
        return apply(gate_up)
    gate, up = gate_up.chunk(2, dim=-1)
    return experts.act_fn(gate) * up


def _low_rank(x: Tensor, a: Tensor, b: Tensor) -> Tensor:
    """`B (A x)` in float32 on the adapter's device."""
    return F.linear(F.linear(x.to(device=a.device, dtype=torch.float32), a), b)


def _unit_rms(x: Tensor) -> Tensor:
    """Scale every row to unit RMS (float32); zero rows stay zero."""
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)


def null_space_rows(weight: Tensor, rank: int, generator: torch.Generator | None = None) -> Tensor:
    """`(rank, in)` orthonormal rows lying in the null space of `weight (out, in)`.

    When the matrix has no null space of dimension `rank` (e.g. `out >= in`), the directions with the smallest
    singular values are used instead, which minimises `||A W^T||`.
    """
    w = weight.detach().float()
    out_dim, in_dim = w.shape
    if in_dim - out_dim >= rank:
        q, _ = torch.linalg.qr(w.T, mode="complete")
        basis = q[:, out_dim:].T
    else:
        _, _, vh = torch.linalg.svd(w, full_matrices=True)
        basis = vh[-min(rank, in_dim) :]
    if basis.shape[0] < rank:
        raise ValueError(f"cannot place a rank-{rank} read map in a {in_dim}-dimensional input space")
    mix = torch.randn(basis.shape[0], rank, generator=generator).to(basis.device)
    q_mix, _ = torch.linalg.qr(mix)
    return q_mix.T @ basis


class ExpertLoRA(nn.Module):
    """Low-rank deltas on both matrices of `n` experts of one layer.

    `gate_up' = W_gu[e] + s * B_gu A_gu` and `down' = W_d[e] + s * B_d A_d` with `s = alpha / rank`; `B` is
    zero-initialised. Base slices are read by indexing and never copied; the low-rank path runs in float32 and is
    cast back to the stream dtype.
    """

    def __init__(
        self, expert_index: Sequence[int] | Tensor, hidden_size: int, intermediate_size: int, rank: int, alpha: float
    ) -> None:
        super().__init__()
        index = torch.as_tensor(expert_index, dtype=torch.long).reshape(-1)
        if index.numel() == 0 or index.unique().numel() != index.numel():
            raise ValueError("an organ layer needs a non-empty set of distinct experts")
        n = index.numel()
        self.rank, self.scale = rank, alpha / rank
        self.register_buffer("expert_index", index)
        self.A_gu = nn.Parameter(torch.empty(n, rank, hidden_size))
        self.B_gu = nn.Parameter(torch.zeros(n, 2 * intermediate_size, rank))
        self.A_d = nn.Parameter(torch.empty(n, rank, intermediate_size))
        self.B_d = nn.Parameter(torch.zeros(n, hidden_size, rank))
        for j in range(n):
            nn.init.kaiming_uniform_(self.A_gu[j], a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.A_d[j], a=math.sqrt(5))

    @property
    def num_experts(self) -> int:
        return self.expert_index.numel()

    @property
    def is_silent(self) -> bool:
        """`B_gu = 0`, `B_d = 0` and neither is being trained: residual delta is exactly zero."""
        training_b = (self.B_gu.requires_grad or self.B_d.requires_grad) and torch.is_grad_enabled()
        return not training_b and not bool(self.B_gu.any()) and not bool(self.B_d.any())

    @torch.no_grad()
    def init_read_null_space(self, experts: nn.Module, generator: torch.Generator | None = None) -> None:
        """Re-initialise `A_gu` inside the null space of the frozen `W_gu[e]` (read-side orthogonality)."""
        for j, expert in enumerate(self.expert_index.tolist()):
            w_gu_e = dequantize_weight(experts, attr="gate_up_proj", index=(0, int(expert)), dtype=torch.float32)
            rows = null_space_rows(w_gu_e, self.rank, generator)
            self.A_gu[j].copy_(rows.to(self.A_gu) / math.sqrt(3.0))

    def expert_output(self, j: int, experts: nn.Module, x: Tensor, expert: int | None = None) -> Tensor:
        """`f_{W+dW}(x) = down'(act(g) * u)` for organ expert `j` (`expert`: its index in the layer)."""
        expert = int(self.expert_index[j]) if expert is None else expert
        comp_dtype = x.dtype if x.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float32
        w_gu = dequantize_weight(experts, attr="gate_up_proj", index=(0, expert), device=x.device, dtype=comp_dtype)
        w_d = dequantize_weight(experts, attr="down_proj", index=(0, expert), device=x.device, dtype=comp_dtype)
        x = x.to(w_gu.dtype)
        gate_up = F.linear(x, w_gu)
        gate_up = gate_up + (self.scale * _low_rank(x, self.A_gu[j], self.B_gu[j])).to(gate_up)
        hidden = _gate(experts, gate_up)
        out = F.linear(hidden, w_d)
        return out + (self.scale * _low_rank(hidden, self.A_d[j], self.B_d[j])).to(out)

    def expert_delta(self, j: int, experts: nn.Module, x: Tensor, expert: int | None = None) -> Tensor:
        """Exact residual delta `f_{W+dW}(x) - f_W(x)` with zero extra base matmuls.

        `= W_d (SwiGLU(W_gu x + d_gu) - SwiGLU(W_gu x)) + s B_d A_d SwiGLU(W_gu x + d_gu)`.
        Exactly 0.0 at init (`B_gu = B_d = 0`), with non-zero Step-0 gradients into both `B_gu` and `B_d`
        (eliminates the double-zero deadlock and frozen-expert leakage of `gain=0 * f_{W+dW}`).
        """
        expert = int(self.expert_index[j]) if expert is None else expert
        comp_dtype = x.dtype if x.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float32
        w_gu = dequantize_weight(experts, attr="gate_up_proj", index=(0, expert), device=x.device, dtype=comp_dtype)
        w_d = dequantize_weight(experts, attr="down_proj", index=(0, expert), device=x.device, dtype=comp_dtype)
        x = x.to(w_gu.dtype)
        base_gu = F.linear(x, w_gu)
        base_h = _gate(experts, base_gu)
        delta_gu = (self.scale * _low_rank(x, self.A_gu[j], self.B_gu[j])).to(base_gu)
        new_h = _gate(experts, base_gu + delta_gu)
        delta_h = new_h - base_h
        out = F.linear(delta_h, w_d)
        return out + (self.scale * _low_rank(new_h, self.A_d[j], self.B_d[j])).to(out)

    @torch.no_grad()
    def weight_deltas(self) -> dict[int, tuple[Tensor, Tensor]]:
        """Per-expert low-rank weight updates `{expert_idx: (dW_gu (2I, d), dW_d (d, I))}` in float32 CPU."""
        deltas: dict[int, tuple[Tensor, Tensor]] = {}
        for j, expert in enumerate(self.expert_index.tolist()):
            d_gu = (self.scale * (self.B_gu[j].float() @ self.A_gu[j].float())).cpu()
            d_d = (self.scale * (self.B_d[j].float() @ self.A_d[j].float())).cpu()
            deltas[int(expert)] = (d_gu, d_d)
        return deltas


class VirtualExpertBank(nn.Module):
    """A set of LoRA-adapted experts of one layer with its own router (shared by falsifier and domain organs).

    Routing: `z = (W_r[S] + dR) x` over the bank's experts `S`, top-`k`, softmax-renormalised. The bank never
    touches the base router, so base routing is unaffected by mounting it.
    `mode == "delta"` outputs `sum_e g_e (f_{W+dW,e}(x) - f_{W,e}(x))`; `"additive"` outputs `sum_e g_e f_{W+dW,e}(x)`.
    """

    def __init__(
        self,
        expert_index: Sequence[int] | Tensor,
        hidden_size: int,
        intermediate_size: int,
        rank: int,
        alpha: float,
        top_k: int,
        mode: str = "additive",
    ) -> None:
        super().__init__()
        if mode not in ("delta", "additive"):
            raise ValueError(f"VirtualExpertBank mode must be 'delta' or 'additive', got {mode!r}")
        self.mode = mode
        self.lora = ExpertLoRA(expert_index, hidden_size, intermediate_size, rank, alpha)
        self.top_k = min(top_k, self.lora.num_experts)
        self.router_delta = nn.Parameter(torch.zeros(self.lora.num_experts, hidden_size))

    @property
    def expert_index(self) -> Tensor:
        return self.lora.expert_index

    @property
    def is_silent(self) -> bool:
        return self.mode == "delta" and self.lora.is_silent

    def forward(self, mlp: nn.Module, x: Tensor, router_bias: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """`sum_e g_e f_e(x)` as float32 `(n, d)` and the selected expert indices `(n, k)`."""
        index = self.lora.expert_index
        base_rows = dequantize_weight(mlp.gate, index=(0, index), device=self.router_delta.device, dtype=self.router_delta.dtype)
        weight = base_rows + self.router_delta
        logits = F.linear(x.to(weight), weight)
        if router_bias is not None:
            logits = logits + router_bias.to(logits)
        top, slots = torch.topk(logits, self.top_k, dim=-1)
        weights = F.softmax(top, dim=-1)
        out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        compute = self.lora.expert_delta if self.mode == "delta" else self.lora.expert_output
        for j, expert in enumerate(index.tolist()):
            rows, position = (slots == j).nonzero(as_tuple=True)
            if rows.numel() == 0:
                continue
            rows_x = rows.to(x.device)
            value = compute(j, mlp.experts, x.index_select(0, rows_x), expert)
            scaled = weights[rows, position].unsqueeze(-1).to(value.device) * value.float()
            out = out.index_add(0, rows_x, scaled.to(out.device))
        return out, index[slots]


class OrganLayer(nn.Module):
    """One layer of a domain organ: a virtual-expert bank behind the write gate `s_m`.

    In `"delta"` mode ( default): `bank` computes `f_{W+dW} - f_W` (zero at init) and `gain` starts at `1.0`,
    giving immediate Step-0 gradients into `B_gu` and `B_d` with exact zero output at init.
    In `"additive"` mode (legacy): `bank` computes `f_{W+dW}` and `gain` starts at `0.0`.
    """

    def __init__(
        self,
        expert_index: Sequence[int] | Tensor,
        hidden_size: int,
        intermediate_size: int,
        rank: int,
        alpha: float,
        top_k: int,
        mode: str = "additive",
        router_bias: bool = False,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.bank = VirtualExpertBank(expert_index, hidden_size, intermediate_size, rank, alpha, top_k, mode=mode)
        self.gain = nn.Parameter(torch.ones(()) if mode == "delta" else torch.zeros(()))
        self.router_gate_bias: nn.Parameter | None = (
            nn.Parameter(torch.zeros(self.bank.lora.num_experts)) if router_bias else None
        )

    @property
    def expert_index(self) -> Tensor:
        return self.bank.expert_index

    @property
    def is_silent(self) -> bool:
        if self.mode != "delta":
            return False
        gain_training = self.gain.requires_grad and torch.is_grad_enabled()
        if not gain_training and not bool(self.gain.any()):
            return True
        return self.bank.is_silent

    def forward(self, mlp: nn.Module, x: Tensor) -> Tensor:
        """`s_m * sum_e g_e f_e(x)`, float32 `(n, d)`."""
        out, _ = self.bank(mlp, x, router_bias=self.router_gate_bias)
        return self.gain.to(out.device) * out


class DomainOrgan(nn.Module):
    """A plug-and-play organ: virtual experts that fire only for tokens of its domain (A7; W-EMG)."""

    def __init__(
        self,
        spec: OrganSpec,
        domain_index: int,
        expert_sets: Mapping[int, Sequence[int] | Tensor],
        hidden_size: int,
        intermediate_size: int,
        mode: str = "additive",
        aim: LockableAim | None = None,
    ) -> None:
        super().__init__()
        self.spec, self.domain_index, self.mode = spec, domain_index, mode
        bank_mode = "delta" if mode == "aim_wemg_delta" else mode
        self.layers = nn.ModuleDict(
            {
                str(layer): OrganLayer(
                    index,
                    hidden_size,
                    intermediate_size,
                    spec.rank,
                    spec.alpha,
                    spec.top_k,
                    mode=bank_mode,
                    router_bias=bool(spec.router_bias),
                )
                for layer, index in sorted(expert_sets.items())
            }
        )
        self.aim: LockableAim | None = aim

    @property
    def name(self) -> str:
        return self.spec.name

    def layer_indices(self) -> list[int]:
        return [int(key) for key in self.layers]

    def layer(self, index: int) -> OrganLayer | None:
        key = str(index)
        return self.layers[key] if key in self.layers else None

    def contribution(self, layer_idx: int, mlp: nn.Module, x: Tensor, weight: float | Tensor) -> Tensor | None:
        """`w_i * s_m * sum_e g_e f_e(x_i)` as float32 `(n, d)`, or `None` when no row has a positive weight.

        Rows whose domain weight is zero are neither evaluated nor touched (exact isolation, I5).
        """
        layer = self.layer(layer_idx)
        if layer is None or layer.is_silent:
            return None
        if not isinstance(weight, Tensor):
            return None if weight == 0.0 else weight * layer(mlp, x)
        weight = weight.to(x.device)
        rows = (weight > 0).nonzero(as_tuple=False).squeeze(-1)
        if rows.numel() == 0:
            return None
        if rows.numel() == weight.numel():
            return weight.float().unsqueeze(-1) * layer(mlp, x)
        part = weight.index_select(0, rows).float().unsqueeze(-1) * layer(mlp, x.index_select(0, rows))
        return torch.zeros(x.shape, dtype=torch.float32, device=x.device).index_add(0, rows, part)


class FalsifierLayer(nn.Module):
    """Falsifier organ of one fork layer: conditioned query, then a virtual-expert bank over `D_l`."""

    def __init__(
        self,
        expert_index: Sequence[int] | Tensor,
        hidden_size: int,
        intermediate_size: int,
        rank: int,
        alpha: float,
        top_k: int,
        cond_rank: int,
    ) -> None:
        super().__init__()
        self.bank = VirtualExpertBank(expert_index, hidden_size, intermediate_size, rank, alpha, top_k)
        self.cond_down = nn.Parameter(torch.empty(cond_rank, 2 * hidden_size))
        self.cond_up = nn.Parameter(torch.empty(hidden_size, cond_rank))
        nn.init.normal_(self.cond_down, std=1.0 / math.sqrt(2 * hidden_size))
        nn.init.normal_(self.cond_up, std=SMALL_INIT_STD)

    @property
    def expert_index(self) -> Tensor:
        return self.bank.expert_index

    @property
    def top_k(self) -> int:
        return self.bank.top_k

    def forward(self, mlp: nn.Module, mixed: Tensor, h_pro: Tensor, q_acc: Tensor) -> tuple[Tensor, Tensor]:
        """`h_anti (n, d)` in the stream dtype and the selected falsifier experts `(n, K_fal)`.

        `q = mixed + C([h_pro ; q_acc])`; both the routing over `D_l` and the experts read `q`. The conditioner
        reads RMS-normalised copies of `h_pro` and `q_acc`: experts are super-linear in their input, so feeding the
        raw, growing accumulator back into the query would let `q_acc` explode across the fork layers.
        """
        cond_in = torch.cat([_unit_rms(h_pro), _unit_rms(q_acc.to(h_pro.device))], dim=-1)
        cond = _low_rank(cond_in, self.cond_down, self.cond_up)
        out, chosen = self.bank(mlp, mixed + cond.to(mixed))
        return out.to(mixed.dtype), chosen


class FalsifierOrgan(nn.Module):
    """The falsification organ: one `FalsifierLayer` per fork layer (relay cycles only)."""

    def __init__(
        self,
        expert_sets: Mapping[int, Sequence[int] | Tensor],
        hidden_size: int,
        intermediate_size: int,
        rank: int,
        alpha: float,
        top_k: int,
        cond_rank: int,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleDict(
            {
                str(layer): FalsifierLayer(index, hidden_size, intermediate_size, rank, alpha, top_k, cond_rank)
                for layer, index in sorted(expert_sets.items())
            }
        )

    def layer_indices(self) -> list[int]:
        return [int(key) for key in self.layers]

    def layer(self, index: int) -> FalsifierLayer:
        return self.layers[str(index)]

    def expert_index(self, index: int) -> Tensor:
        return self.layers[str(index)].expert_index


class RelayOrgan(nn.Module):
    """Relay organ : one virtual-expert bank per zone layer behind the write gate `gain[t, l]`.

    Inside relay cycle `t` it adds `gain[t, l] * sum_e g_e f_e(x)` to the MoE output of the hypothesis stream at
    zone layer `l`, for the rows being relayed. Pass 0 and un-relayed rows never see it.
    - `mode == "delta"` ( default): `f_e` is the exact residual delta `f_{W+dW,e} - f_{W,e}` (zero at init), and
      `gain` starts at `1.0`, giving immediate Step-0 gradients into `B_gu` / `B_d` with zero frozen-expert leak.
    - `mode == "additive"` (legacy): `f_e = f_{W+dW,e}` and `gain` starts at `0.0`.
    """

    def __init__(
        self,
        expert_sets: Mapping[int, Sequence[int] | Tensor],
        hidden_size: int,
        intermediate_size: int,
        rank: int,
        alpha: float,
        top_k: int,
        cycles: int,
        mode: str = "additive",
    ) -> None:
        super().__init__()
        self.mode = mode
        self.layers = nn.ModuleDict(
            {
                str(layer): VirtualExpertBank(index, hidden_size, intermediate_size, rank, alpha, top_k, mode=mode)
                for layer, index in sorted(expert_sets.items())
            }
        )
        self._column = {int(key): column for column, key in enumerate(self.layers)}
        self.gain = nn.Parameter(
            torch.ones(cycles, len(self.layers)) if mode == "delta" else torch.zeros(cycles, len(self.layers))
        )

    def layer_indices(self) -> list[int]:
        return [int(key) for key in self.layers]

    def bank(self, index: int) -> VirtualExpertBank:
        return self.layers[str(index)]

    def expert_index(self, index: int) -> Tensor:
        return self.layers[str(index)].expert_index

    def live_cells(self) -> list[list[bool]]:
        """`[cycle][column]`: whether the bank must be evaluated (non-zero active contribution or being trained)."""
        grad_on = torch.is_grad_enabled()
        if self.mode == "additive":
            if self.gain.requires_grad and grad_on:
                return [[True] * self.gain.shape[1] for _ in range(self.gain.shape[0])]
            return (self.gain != 0).tolist()
        gain_live = (
            [[True] * self.gain.shape[1] for _ in range(self.gain.shape[0])]
            if (self.gain.requires_grad and grad_on)
            else (self.gain != 0).tolist()
        )
        ordered = [self.layers[key] for key in self.layers]
        bank_live = [not bank.is_silent for bank in ordered]
        return [[g and b for g, b in zip(row, bank_live)] for row in gain_live]

    def column(self, index: int) -> int:
        return self._column[index]

    def forward(self, cycle: int, layer_idx: int, mlp: nn.Module, x: Tensor) -> tuple[Tensor, Tensor]:
        """`gain[cycle - 1, l] * sum_e g_e f_e(x)` as float32 `(n, d)` and the chosen experts `(n, k)`."""
        out, chosen = self.layers[str(layer_idx)](mlp, x)
        gain = self.gain[cycle - 1, self._column[layer_idx]]
        return gain.to(out.device) * out, chosen


class AimLayer(nn.Module):
    """Query-only low-rank re-aiming of one sequence mixer .

    The projection output is `num_heads` blocks of `block` channels whose first `head_dim` channels are the query
    (see `backbone.QueryProjection`). `delta = (alpha / r) * (x A^T) B^T` (float32, `B` zero-init) is added to those
    query channels and to nothing else: every other channel of the returned rows is a copy of the input. With
    `head_gate` (sparse attention) a learnable gate per head, initialised to 1, scales the delta of that head.
    """

    def __init__(
        self, in_features: int, num_heads: int, block: int, head_dim: int, rank: int, alpha: float, head_gate: bool
    ) -> None:
        super().__init__()
        if rank < 1 or not 0 < head_dim <= block:
            raise ValueError("an aim layer needs rank >= 1 and 0 < head_dim <= block")
        self.num_heads, self.block, self.head_dim = num_heads, block, head_dim
        self.rank, self.scale = rank, alpha / rank
        self.A = nn.Parameter(torch.empty(rank, in_features))
        self.B = nn.Parameter(torch.zeros(num_heads * head_dim, rank))
        self.head_gate = nn.Parameter(torch.ones(num_heads)) if head_gate else None
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    @property
    def is_silent(self) -> bool:
        """`B = 0` and not being trained: the delta is exactly zero and no gradient is wanted, so nothing is added."""
        return not (self.B.requires_grad and torch.is_grad_enabled()) and not bool(self.B.any())

    def delta(self, x: Tensor) -> Tensor:
        """Float32 `(n, num_heads * head_dim)` query delta of flat rows `x (n, d)`."""
        delta = self.scale * _low_rank(x, self.A, self.B)
        if self.head_gate is not None:
            delta = (delta.unflatten(-1, (self.num_heads, self.head_dim)) * self.head_gate.unsqueeze(-1)).flatten(-2)
        return delta

    def add(self, output: Tensor, x: Tensor) -> Tensor:
        """Projection output rows `(n, num_heads * block)` with the query delta of their inputs `x (n, d)` added.

        The sum is formed in float32 and rounded once to the stream dtype.
        """
        blocks = output.unflatten(-1, (self.num_heads, self.block))
        query = blocks[..., : self.head_dim]
        delta = self.delta(x).unflatten(-1, (self.num_heads, self.head_dim))
        query = (query.float() + delta.to(query.device)).to(query.dtype)
        return torch.cat([query, blocks[..., self.head_dim :]], dim=-1).flatten(-2)

    def weight_delta(self) -> Tensor:
        """The same update as a weight delta `dW (num_heads * block, in_features)`: `add` adds `x @ dW.T`.

        Rows of channels that are not query channels are zero.
        """
        update = (self.scale * (self.B @ self.A)).unflatten(0, (self.num_heads, self.head_dim))
        if self.head_gate is not None:
            update = update * self.head_gate[:, None, None]
        full = update.new_zeros(self.num_heads, self.block, update.shape[-1])
        full[:, : self.head_dim] = update
        return full.flatten(0, 1)


class AimOrgan(nn.Module):
    """The aim organ: one `AimLayer` per decoder layer from `l_start` on (pass 0, through projection hooks)."""

    def __init__(self, layers: Mapping[int, AimLayer]) -> None:
        super().__init__()
        self.layers = nn.ModuleDict({str(index): layer for index, layer in sorted(layers.items())})

    def layer_indices(self) -> list[int]:
        return [int(key) for key in self.layers]

    def layer(self, index: int) -> AimLayer:
        return self.layers[str(index)]


class ExpertAllocator:
    """Hands out disjoint expert index sets, safest W-EMG / least-used rooms first.

    With W-EMG and/or empirical atlas statistics experts are ranked per layer by `atlas.graft_order(layer)`
    (fusing both when present; equal to `usage_order` when only empirical stats exist). Without either, a seeded
    random permutation per layer is used (tests / smoke runs).
    """

    def __init__(self, num_experts: int, top_k: int, atlas: nn.Module | None = None, seed: int = 0) -> None:
        self.num_experts, self.top_k, self.seed = num_experts, top_k, seed
        self.atlas = atlas

    def order(self, layer: int) -> list[int]:
        if self.atlas is not None and (
            getattr(self.atlas, "has_live_drive", False)
            or getattr(self.atlas, "has_wemg", False)
            or getattr(self.atlas, "has_statistics", False)
        ):
            return self.atlas.graft_order(layer)
        generator = torch.Generator().manual_seed(self.seed * 1_000_003 + layer)
        return torch.randperm(self.num_experts, generator=generator).tolist()

    def allocate(self, layer: int, count: int, reserved: Iterable[int] = ()) -> list[int]:
        taken = set(reserved)
        if len(taken) + count > self.num_experts - self.top_k:
            raise ValueError(
                f"layer {layer}: cannot reserve {count} more experts ({len(taken)} already reserved); at least "
                f"top_k={self.top_k} of the {self.num_experts} experts must stay outside every organ"
            )
        return sorted([expert for expert in self.order(layer) if expert not in taken][:count])


# ------------------------------------------------------------------ dense SwiGLU safe-neuron organs (W-EMG)
class NeuronAllocator:
    """Hands out disjoint neuron index sets per dense SwiGLU layer, safest W-EMG dark-purple neurons first."""

    def __init__(self, intermediate_size: int, atlas: nn.Module | None = None, seed: int = 0) -> None:
        self.intermediate_size, self.atlas, self.seed = intermediate_size, atlas, seed

    def order(self, layer: int) -> list[int]:
        if self.atlas is not None and getattr(self.atlas, "has_wemg", False):
            return self.atlas.graft_order(layer)
        generator = torch.Generator().manual_seed(self.seed * 1_000_003 + layer)
        return torch.randperm(self.intermediate_size, generator=generator).tolist()

    def allocate(self, layer: int, count: int, reserved: Iterable[int] = ()) -> list[int]:
        taken = set(reserved)
        if len(taken) + count > self.intermediate_size:
            raise ValueError(
                f"layer {layer}: cannot reserve {count} more neurons ({len(taken)} already reserved) out of "
                f"{self.intermediate_size}"
            )
        return sorted([n for n in self.order(layer) if n not in taken][:count])


class DenseSubspaceLoRA(nn.Module):
    """Low-rank surgical delta restricted to a disjoint subset `S` of W-EMG safe neurons of a dense SwiGLU MLP.

    On `S = neuron_index` (`M = |S|`):
        base_g = x @ W_gate[S].T,   base_u = x @ W_up[S].T
        (d_g, d_u) = s * (x @ A_gu.T) @ B_gu.T
        h_new = act(base_g + d_g) * (base_u + d_u),   h_base = act(base_g) * base_u
        subspace_delta(x)  = (h_new - h_base) @ W_down[:, S].T + s * (h_new @ A_d.T) @ B_d.T
        subspace_output(x) = h_new @ W_down[:, S].T + s * (h_new @ A_d.T) @ B_d.T

    `B_gu` and `B_d` are zero-initialised: `subspace_delta` is bit-exact 0.0 at init with immediate non-zero
    Step-0 gradients into both `B_gu` and `B_d`, and `weight_deltas` exports exact mergeable weight matrices
    non-zero ONLY on neuron indices `S`.
    """

    def __init__(self, neuron_index: Sequence[int] | Tensor, hidden_size: int, rank: int, alpha: float) -> None:
        super().__init__()
        index = torch.as_tensor(neuron_index, dtype=torch.long).reshape(-1)
        if index.numel() == 0 or index.unique().numel() != index.numel():
            raise ValueError("a dense subspace organ needs a non-empty set of distinct neuron indices")
        m = index.numel()
        self.rank, self.scale = rank, alpha / rank
        self.register_buffer("neuron_index", index)
        self.A_gu = nn.Parameter(torch.empty(rank, hidden_size))
        self.B_gu = nn.Parameter(torch.zeros(2 * m, rank))
        self.A_d = nn.Parameter(torch.empty(rank, m))
        self.B_d = nn.Parameter(torch.zeros(hidden_size, rank))
        nn.init.kaiming_uniform_(self.A_gu, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.A_d, a=math.sqrt(5))

    @property
    def num_neurons(self) -> int:
        return self.neuron_index.numel()

    @property
    def is_silent(self) -> bool:
        training_b = (self.B_gu.requires_grad or self.B_d.requires_grad) and torch.is_grad_enabled()
        return not training_b and not bool(self.B_gu.any()) and not bool(self.B_d.any())

    @torch.no_grad()
    def init_read_null_space(self, mlp: nn.Module, generator: torch.Generator | None = None) -> None:
        idx = self.neuron_index
        w_g = dequantize_weight(mlp.gate_proj, index=(0, idx), dtype=torch.float32)
        w_u = dequantize_weight(mlp.up_proj, index=(0, idx), dtype=torch.float32)
        w_gu = torch.cat([w_g, w_u], dim=0)
        rows = null_space_rows(w_gu, self.rank, generator)
        self.A_gu.copy_(rows.to(self.A_gu) / math.sqrt(3.0))

    def _base_slices(self, mlp: nn.Module, dtype: torch.dtype | None = None) -> tuple[Tensor, Tensor, Tensor]:
        dev = mlp.gate_proj.weight.device
        idx = self.neuron_index
        dt = (
            dtype
            if dtype in (torch.float16, torch.bfloat16, torch.float32)
            else (
                mlp.gate_proj.weight.dtype
                if mlp.gate_proj.weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
                else torch.float32
            )
        )
        return (
            dequantize_weight(mlp.gate_proj, index=(0, idx), device=dev, dtype=dt),
            dequantize_weight(mlp.up_proj, index=(0, idx), device=dev, dtype=dt),
            dequantize_weight(mlp.down_proj, index=(1, idx), device=dev, dtype=dt),
        )

    def subspace_delta(self, mlp: nn.Module, x: Tensor) -> Tensor:
        """Exact residual delta `f_{W+dW, S}(x) - f_{W, S}(x)`, float32 `(n, d)`."""
        w_g, w_u, w_d = self._base_slices(mlp, dtype=x.dtype)
        x_t = x.to(device=w_g.device, dtype=w_g.dtype)
        base_g = F.linear(x_t, w_g)
        base_u = F.linear(x_t, w_u)
        base_h = mlp.act_fn(base_g) * base_u
        d_gu = (self.scale * _low_rank(x_t, self.A_gu, self.B_gu)).to(base_g)
        d_g, d_u = d_gu.chunk(2, dim=-1)
        new_h = mlp.act_fn(base_g + d_g) * (base_u + d_u)
        delta_h = new_h - base_h
        out = F.linear(delta_h, w_d).float()
        return out + (self.scale * _low_rank(new_h, self.A_d, self.B_d)).to(out.device)

    def subspace_output(self, mlp: nn.Module, x: Tensor) -> Tensor:
        """Full output `f_{W+dW, S}(x)` over neurons `S` (used by `DenseFalsifierLayer`), float32 `(n, d)`."""
        w_g, w_u, w_d = self._base_slices(mlp, dtype=x.dtype)
        x_t = x.to(device=w_g.device, dtype=w_g.dtype)
        base_g = F.linear(x_t, w_g)
        base_u = F.linear(x_t, w_u)
        d_gu = (self.scale * _low_rank(x_t, self.A_gu, self.B_gu)).to(base_g)
        d_g, d_u = d_gu.chunk(2, dim=-1)
        new_h = mlp.act_fn(base_g + d_g) * (base_u + d_u)
        out = F.linear(new_h, w_d).float()
        return out + (self.scale * _low_rank(new_h, self.A_d, self.B_d)).to(out.device)

    @torch.no_grad()
    def weight_deltas(self, intermediate_size: int) -> tuple[Tensor, Tensor, Tensor]:
        """Full-shape `(dW_gate (I, d), dW_up (I, d), dW_down (d, I))` in float32 CPU, non-zero ONLY on `S`."""
        d = self.A_gu.shape[1]
        idx = self.neuron_index.cpu()
        d_gu = (self.scale * (self.B_gu.float() @ self.A_gu.float())).cpu()
        d_g_s, d_u_s = d_gu.chunk(2, dim=0)
        d_d_s = (self.scale * (self.B_d.float() @ self.A_d.float())).cpu()
        dw_g = torch.zeros(intermediate_size, d, dtype=torch.float32)
        dw_u = torch.zeros(intermediate_size, d, dtype=torch.float32)
        dw_d = torch.zeros(d, intermediate_size, dtype=torch.float32)
        dw_g.index_copy_(0, idx, d_g_s)
        dw_u.index_copy_(0, idx, d_u_s)
        dw_d.index_copy_(1, idx, d_d_s)
        return dw_g, dw_u, dw_d


class DenseOrganLayer(nn.Module):
    """One layer of a dense SwiGLU domain organ on W-EMG safe neurons `S`."""

    def __init__(
        self, neuron_index: Sequence[int] | Tensor, hidden_size: int, rank: int, alpha: float, mode: str = "delta"
    ) -> None:
        super().__init__()
        self.mode = mode
        self.lora = DenseSubspaceLoRA(neuron_index, hidden_size, rank, alpha)
        self.gain = nn.Parameter(torch.ones(()) if mode == "delta" else torch.zeros(()))

    @property
    def neuron_index(self) -> Tensor:
        return self.lora.neuron_index

    @property
    def is_silent(self) -> bool:
        if self.mode != "delta":
            return False
        gain_training = self.gain.requires_grad and torch.is_grad_enabled()
        if not gain_training and not bool(self.gain.any()):
            return True
        return self.lora.is_silent

    def forward(self, mlp: nn.Module, x: Tensor) -> Tensor:
        out = self.lora.subspace_delta(mlp, x) if self.mode == "delta" else self.lora.subspace_output(mlp, x)
        return self.gain.to(out.device) * out


class DenseDomainOrgan(nn.Module):
    """Plug-and-play domain organ on W-EMG safe neuron subspaces of a dense SwiGLU model (exact I5)."""

    def __init__(
        self,
        spec: OrganSpec,
        domain_index: int,
        neuron_sets: Mapping[int, Sequence[int] | Tensor],
        hidden_size: int,
        mode: str = "delta",
        aim: LockableAim | None = None,
    ) -> None:
        super().__init__()
        self.spec, self.domain_index, self.mode = spec, domain_index, mode
        bank_mode = "delta" if mode == "aim_wemg_delta" else mode
        self.layers = nn.ModuleDict(
            {
                str(layer): DenseOrganLayer(index, hidden_size, spec.rank, spec.alpha, mode=bank_mode)
                for layer, index in sorted(neuron_sets.items())
            }
        )
        self.aim: LockableAim | None = aim

    @property
    def name(self) -> str:
        return self.spec.name

    def layer_indices(self) -> list[int]:
        return [int(key) for key in self.layers]

    def layer(self, index: int) -> DenseOrganLayer | None:
        key = str(index)
        return self.layers[key] if key in self.layers else None

    def contribution(self, layer_idx: int, mlp: nn.Module, x: Tensor, weight: float | Tensor) -> Tensor | None:
        layer = self.layer(layer_idx)
        if layer is None or layer.is_silent:
            return None
        if not isinstance(weight, Tensor):
            return None if weight == 0.0 else weight * layer(mlp, x)
        weight = weight.to(x.device)
        rows = (weight > 0).nonzero(as_tuple=False).squeeze(-1)
        if rows.numel() == 0:
            return None
        if rows.numel() == weight.numel():
            return weight.float().unsqueeze(-1) * layer(mlp, x)
        part = weight.index_select(0, rows).float().unsqueeze(-1) * layer(mlp, x.index_select(0, rows))
        return torch.zeros(x.shape, dtype=torch.float32, device=x.device).index_add(0, rows, part)


class DenseRelayOrgan(nn.Module):
    """Relay organ for dense SwiGLU backbones: one W-EMG safe-neuron LoRA per zone layer behind `gain[t, l]`."""

    def __init__(
        self,
        neuron_sets: Mapping[int, Sequence[int] | Tensor],
        hidden_size: int,
        rank: int,
        alpha: float,
        cycles: int,
        mode: str = "delta",
    ) -> None:
        super().__init__()
        self.mode = mode
        self.layers = nn.ModuleDict(
            {str(layer): DenseSubspaceLoRA(index, hidden_size, rank, alpha) for layer, index in sorted(neuron_sets.items())}
        )
        self._column = {int(key): column for column, key in enumerate(self.layers)}
        self.gain = nn.Parameter(
            torch.ones(cycles, len(self.layers)) if mode == "delta" else torch.zeros(cycles, len(self.layers))
        )

    def layer_indices(self) -> list[int]:
        return [int(key) for key in self.layers]

    def bank(self, index: int) -> DenseSubspaceLoRA:
        return self.layers[str(index)]

    def neuron_index(self, index: int) -> Tensor:
        return self.layers[str(index)].neuron_index

    def live_cells(self) -> list[list[bool]]:
        grad_on = torch.is_grad_enabled()
        if self.mode == "additive":
            if self.gain.requires_grad and grad_on:
                return [[True] * self.gain.shape[1] for _ in range(self.gain.shape[0])]
            return (self.gain != 0).tolist()
        gain_live = (
            [[True] * self.gain.shape[1] for _ in range(self.gain.shape[0])]
            if (self.gain.requires_grad and grad_on)
            else (self.gain != 0).tolist()
        )
        ordered = [self.layers[key] for key in self.layers]
        bank_live = [not lora.is_silent for lora in ordered]
        return [[g and b for g, b in zip(row, bank_live)] for row in gain_live]

    def column(self, index: int) -> int:
        return self._column[index]

    def forward(self, cycle: int, layer_idx: int, mlp: nn.Module, x: Tensor) -> tuple[Tensor, Tensor]:
        lora = self.layers[str(layer_idx)]
        out = lora.subspace_delta(mlp, x) if self.mode == "delta" else lora.subspace_output(mlp, x)
        gain = self.gain[cycle - 1, self._column[layer_idx]]
        return gain.to(out.device) * out, lora.neuron_index.unsqueeze(0).expand(x.shape[0], -1)


class DenseFalsifierLayer(nn.Module):
    """Falsifier critic layer for dense SwiGLU backbones on W-EMG safe neurons `S_l`."""

    def __init__(
        self, neuron_index: Sequence[int] | Tensor, hidden_size: int, rank: int, alpha: float, cond_rank: int
    ) -> None:
        super().__init__()
        self.lora = DenseSubspaceLoRA(neuron_index, hidden_size, rank, alpha)
        self.cond_down = nn.Parameter(torch.empty(cond_rank, 2 * hidden_size))
        self.cond_up = nn.Parameter(torch.empty(hidden_size, cond_rank))
        nn.init.normal_(self.cond_down, std=1.0 / math.sqrt(2 * hidden_size))
        nn.init.normal_(self.cond_up, std=SMALL_INIT_STD)

    @property
    def neuron_index(self) -> Tensor:
        return self.lora.neuron_index

    @property
    def top_k(self) -> int:
        return 1

    def forward(self, mlp: nn.Module, mixed: Tensor, h_pro: Tensor, q_acc: Tensor) -> tuple[Tensor, Tensor]:
        cond_in = torch.cat([_unit_rms(h_pro), _unit_rms(q_acc.to(h_pro.device))], dim=-1)
        cond = _low_rank(cond_in, self.cond_down, self.cond_up)
        out = self.lora.subspace_output(mlp, mixed + cond.to(mixed))
        chosen = self.lora.neuron_index.new_zeros((mixed.shape[0], 1))
        return out.to(mixed.dtype), chosen


class DenseFalsifierOrgan(nn.Module):
    """Falsification critic across fork layers of a dense SwiGLU backbone."""

    def __init__(
        self,
        neuron_sets: Mapping[int, Sequence[int] | Tensor],
        hidden_size: int,
        rank: int,
        alpha: float,
        cond_rank: int,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleDict(
            {
                str(layer): DenseFalsifierLayer(index, hidden_size, rank, alpha, cond_rank)
                for layer, index in sorted(neuron_sets.items())
            }
        )

    def layer_indices(self) -> list[int]:
        return [int(key) for key in self.layers]

    def layer(self, index: int) -> DenseFalsifierLayer:
        return self.layers[str(index)]

    def neuron_index(self, index: int) -> Tensor:
        return self.layers[str(index)].neuron_index


def ortho_loss(organ_layers: Mapping[int, Sequence[Any]], modules: Mapping[int, nn.Module]) -> Tensor:
    """Orthogonality regulariser over the organs mounted on each layer ."""
    total: Tensor | None = None

    def add(term: Tensor) -> None:
        nonlocal total
        total = term if total is None else total + term.to(total.device)

    for layer, loras in organ_layers.items():
        writes = []
        for lora in loras:
            if isinstance(lora, ExpertLoRA):
                writes.append(lora.B_d.permute(1, 0, 2).reshape(lora.B_d.shape[1], -1))
            else:
                writes.append(lora.B_d)  # (d, r)
        for m in range(len(loras)):
            for n in range(m + 1, len(loras)):
                cross = writes[m].T @ writes[n].to(writes[m].device)
                add(2.0 * cross.pow(2).sum() / (loras[m].rank * loras[n].rank))
        base = modules[layer]
        for lora in loras:
            if isinstance(lora, ExpertLoRA):
                for j, expert in enumerate(lora.expert_index.tolist()):
                    w = dequantize_weight(
                        base, attr="gate_up_proj", index=(0, int(expert)), device=lora.A_gu.device, dtype=lora.A_gu.dtype
                    )
                    a = lora.A_gu[j]
                    overlap = (a @ w.T).pow(2).sum()
                    add(overlap / (a.pow(2).sum().clamp_min(1e-12) * w.pow(2).sum().clamp_min(1e-12)))
            else:
                idx = lora.neuron_index
                w_g = dequantize_weight(base.gate_proj, index=(0, idx), device=lora.A_gu.device, dtype=lora.A_gu.dtype)
                w_u = dequantize_weight(base.up_proj, index=(0, idx), device=lora.A_gu.device, dtype=lora.A_gu.dtype)
                w = torch.cat([w_g, w_u], dim=0)
                a = lora.A_gu
                overlap = (a @ w.T).pow(2).sum()
                add(overlap / (a.pow(2).sum().clamp_min(1e-12) * w.pow(2).sum().clamp_min(1e-12)))
    if total is None:
        return torch.zeros(())
    return total
