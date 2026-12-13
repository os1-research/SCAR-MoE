"""Locating and describing the text decoder the adapter hooks into (Qwen4 MoE, standard MoE, and dense SwiGLU)."""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .interceptor import route

_QWEN4_DECODER_CLASS = "Qwen4MoeTextModel"
_SUPPORTED = (
    "Qwen4Moe (ForCausalLM / ForConditionalGeneration / TextModel), standard MoE "
    "(Olmoe / Qwen2Moe / Qwen3Moe / Qwen3_5Moe), or dense SwiGLU (Qwen3_5 / Qwen2 / Qwen3 / Llama)"
)
_ZERO_CENTERED_NORMS = frozenset(
    {
        "Qwen4MoeTextRMSNorm",
        "Qwen3_5RMSNorm",
        "Qwen3_5MoeRMSNorm",
        "GemmaRMSNorm",
        "Gemma2RMSNorm",
        "Gemma3RMSNorm",
    }
)
_FP8_DTYPES = tuple(
    dt
    for _dt_name in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz")
    if (dt := getattr(torch, _dt_name, None)) is not None
)


def _apply_weight_scale(weight_f32: Tensor, scale_f32: Tensor) -> Tensor:
    """Broadcast or blockwise-expand `scale_f32` onto `weight_f32` (2D `(out, in)` or 3D `(E, out, in)`)."""
    if scale_f32.ndim == 0 or scale_f32.numel() == 1:
        return weight_f32 * scale_f32.reshape(())
    if scale_f32.ndim == weight_f32.ndim:
        ok = True
        for w_dim, s_dim in zip(weight_f32.shape, scale_f32.shape):
            if s_dim not in (1, w_dim):
                ok = False
                break
        if ok:
            return weight_f32 * scale_f32
        # Blockwise 2D scale `(out // bs_r, in // bs_c)` (e.g. DeepSeek-V3 / Qwen FP8 128x128 blocks)
        if weight_f32.ndim == 2 and scale_f32.ndim == 2:
            rep_r = math.ceil(weight_f32.shape[0] / scale_f32.shape[0])
            rep_c = math.ceil(weight_f32.shape[1] / scale_f32.shape[1])
            expanded = scale_f32.repeat_interleave(rep_r, dim=0).repeat_interleave(rep_c, dim=1)
            return weight_f32 * expanded[: weight_f32.shape[0], : weight_f32.shape[1]]
    if scale_f32.ndim == 1 and weight_f32.ndim == 2 and scale_f32.shape[0] == weight_f32.shape[0]:
        return weight_f32 * scale_f32[:, None]
    return weight_f32 * scale_f32


def _slice_tensor(t: Tensor, index: tuple[int, Tensor | int] | None) -> Tensor:
    if index is None:
        return t
    dim, idx = index
    if dim == 0 and isinstance(idx, int):
        return t[idx]
    if isinstance(idx, int):
        return t.select(dim, idx)
    return t.index_select(dim, idx.to(t.device))


def dequantize_weight(
    source: Any,
    *,
    module: nn.Module | None = None,
    attr: str = "weight",
    index: tuple[int, Tensor | int] | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Transparently reconstruct a weight tensor (or slice) from FP32/BF16/FP16, `bitsandbytes` 4-bit/8-bit, or FP8.

    Supports:
    - `bitsandbytes` 4-bit NF4/FP4 (`Params4bit` with `.quant_state`)
    - Portable/CPU packed 4-bit NF4 (`uint8` `(numel // 2, 1)` with `._packed_4bit_meta`)
    - `bitsandbytes` 8-bit (`Int8Params` with `.SCB` / `module.state.SCB`)
    - FP8 (`float8_e4m3fn` / `float8_e5m2`) and scaled INT8 2D/3D weights (`<attr>_scale` / `weight_scale`)
      with pre-dequantization `dim=0` slicing so 3D MoE expert scans never expand the full `(E, 2I, d)` tensor.
    """
    if isinstance(source, nn.Module):
        mod = source if module is None else module
        w: Tensor = getattr(source, attr)
    else:
        mod = module
        w = source

    target_dev = w.device if device is None else torch.device(device)

    # 1) bitsandbytes 4-bit NF4 / FP4 (`Params4bit`)
    qstate = getattr(w, "quant_state", None)
    if qstate is not None:
        import bitsandbytes.functional as bnb_f

        full = bnb_f.dequantize_4bit(w.data, qstate)
        if mod is not None and full.ndim != 2 and hasattr(mod, "out_features") and hasattr(mod, "in_features"):
            full = full.view(int(mod.out_features), int(mod.in_features))
        out = _slice_tensor(full, index)
        return out.to(device=target_dev, dtype=dtype)

    # 2) Portable / CPU packed 4-bit NF4 (`(numel // 2, 1)` uint8)
    meta4 = getattr(w, "_packed_4bit_meta", None)
    if meta4 is not None:
        packed = w.detach().reshape(-1)
        hi = (packed >> 4) & 0x0F
        lo = packed & 0x0F
        q_idx = torch.stack([hi, lo], dim=-1).reshape(-1).long()
        cb = meta4["codebook"].to(device=w.device, dtype=torch.float32)
        bs = int(meta4["block_size"])
        amax = meta4["absmax"].to(device=w.device, dtype=torch.float32).unsqueeze(-1)
        full = (cb[q_idx].view(-1, bs) * amax).reshape(meta4["shape"])
        out = _slice_tensor(full, index)
        return out.to(device=target_dev, dtype=dtype)

    # 3) bitsandbytes 8-bit (`Int8Params` with SCB per-row max scale)
    scb = getattr(w, "SCB", None)
    if scb is None and mod is not None:
        scb = getattr(getattr(mod, "state", None), "SCB", None)
    if w.dtype == torch.int8 and scb is not None:
        w_raw = w.detach()
        scb_t = scb.detach()
        if index is not None and index[0] == 0:
            w_raw = _slice_tensor(w_raw, index)
            scb_t = _slice_tensor(scb_t, (0, index[1]))
            out = w_raw.to(device=target_dev, dtype=torch.float32) * (
                scb_t.to(device=target_dev, dtype=torch.float32).unsqueeze(-1) / 127.0
            )
            return out.to(dtype=dtype)
        full = w_raw.to(device=target_dev, dtype=torch.float32) * (
            scb_t.to(device=target_dev, dtype=torch.float32).unsqueeze(-1) / 127.0
        )
        return _slice_tensor(full, index).to(dtype=dtype)

    # 4) FP8 (`float8_e4m3fn` / `float8_e5m2`) or scaled tensor (`<attr>_scale` / `weight_scale` / `_weight_scale`)
    scale = getattr(w, "_weight_scale", None)
    if scale is None and mod is not None:
        for s_name in (f"{attr}_scale", f"{attr}_scale_inv", "weight_scale", "weight_scale_inv"):
            cand = getattr(mod, s_name, None)
            if isinstance(cand, Tensor):
                scale = cand
                break
    if w.dtype in _FP8_DTYPES or scale is not None:
        w_raw = w.detach()
        s_raw = scale.detach() if isinstance(scale, Tensor) else None
        if index is not None and index[0] == 0 and isinstance(index[1], int):
            e_i = int(index[1])
            w_sub = w_raw[e_i]
            if s_raw is not None and s_raw.ndim == w_raw.ndim and s_raw.shape[0] == w_raw.shape[0]:
                s_sub: Tensor | None = s_raw[e_i]
            else:
                s_sub = s_raw
            out = w_sub.to(device=target_dev, dtype=torch.float32)
            if s_sub is not None:
                out = _apply_weight_scale(out, s_sub.to(device=target_dev, dtype=torch.float32))
            return out.to(dtype=dtype)
        out = w_raw.to(device=target_dev, dtype=torch.float32)
        if s_raw is not None:
            out = _apply_weight_scale(out, s_raw.to(device=target_dev, dtype=torch.float32))
        return _slice_tensor(out, index).to(dtype=dtype)

    # 5) Standard floating-point tensor (slice before device/dtype cast to minimise peak memory)
    out = _slice_tensor(w.detach(), index)
    return out.to(device=target_dev, dtype=dtype)


@torch.no_grad()
def quantize_moe_experts_fp8(model: nn.Module) -> nn.Module:
    """Compress fused 3D MoE expert weights (`gate_up_proj`, `down_proj`) in-place to per-row `float8_e4m3fn`.

    Cuts routed-expert memory by 50% vs BF16 (75% vs FP32) — fitting 7B 64-expert MoEs like `OLMoE-1B-7B`
    comfortably inside a 12 GB GPU — while preserving differentiable routing (`top_k_weights`) and full
    compatibility with zero-inference W-EMG scanning and SCAR surgical organs.
    """
    import math as _math  # noqa: F401

    fp8_dtype = getattr(torch, "float8_e4m3fn", None)
    if fp8_dtype is None:
        raise RuntimeError("torch.float8_e4m3fn is not available in this PyTorch build")
    info = inspect_backbone(model)
    if not info.is_moe:
        raise TypeError("quantize_moe_experts_fp8 requires a sparse-MoE backbone")

    for layer in info.layers:
        experts = getattr(layer.mlp, "experts", None)
        if experts is None:
            continue
        for p_name in ("gate_up_proj", "down_proj"):
            orig: Tensor = getattr(experts, p_name).detach()
            dev = orig.device
            wf = orig.float()
            row_scale = (wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 448.0).to(device=dev, dtype=torch.float32)
            q_w = (wf / row_scale).clamp(-448.0, 448.0).to(device=dev, dtype=fp8_dtype)
            setattr(experts, p_name, nn.Parameter(q_w, requires_grad=False))
            scale_attr = f"{p_name}_scale"
            if scale_attr in experts._buffers:
                experts._buffers[scale_attr] = row_scale
            else:
                experts.register_buffer(scale_attr, row_scale)

        def _make_fp8_forward(_emod: nn.Module):
            def _fp8_forward(hidden_states: Tensor, top_k_index: Tensor, top_k_weights: Tensor) -> Tensor:
                orig_shape = hidden_states.shape
                x_flat = hidden_states.reshape(-1, orig_shape[-1])
                comp_dtype = (
                    x_flat.dtype
                    if x_flat.dtype in (torch.float16, torch.bfloat16, torch.float32)
                    else torch.float32
                )
                out = torch.zeros_like(x_flat, dtype=comp_dtype)
                act_fn = getattr(_emod, "act_fn", F.silu)
                for e_raw in top_k_index.unique().tolist():
                    e_idx = int(e_raw)
                    if e_idx < 0:
                        continue
                    rows, slots = torch.where(top_k_index == e_idx)
                    if rows.numel() == 0:
                        continue
                    w_gu = dequantize_weight(
                        _emod, attr="gate_up_proj", index=(0, e_idx), device=x_flat.device, dtype=comp_dtype
                    )
                    w_d = dequantize_weight(
                        _emod, attr="down_proj", index=(0, e_idx), device=x_flat.device, dtype=comp_dtype
                    )
                    x_e = x_flat.index_select(0, rows).to(comp_dtype)
                    gate, up = F.linear(x_e, w_gu).chunk(2, dim=-1)
                    h_e = act_fn(gate) * up
                    y_e = F.linear(h_e, w_d)
                    g_e = top_k_weights[rows, slots].unsqueeze(-1).to(comp_dtype)
                    out = out.index_add(0, rows, y_e * g_e)
                return out.to(hidden_states.dtype).view(orig_shape)

            return _fp8_forward

        experts.forward = _make_fp8_forward(experts)
    return model


@dataclass(frozen=True)
class BackboneInfo:
    """Geometry of the text decoder and handles on its layers (never registered as sub-modules of the adapter)."""

    decoder: nn.Module
    layers: tuple[nn.Module, ...]
    num_layers: int
    hidden_size: int
    num_experts: int
    top_k: int
    hc_count: int
    intermediate_size: int
    norm_topk_prob: bool
    family: str = "qwen4_moe"  # "qwen4_moe" | "standard_moe" | "dense_swiglu"
    has_hyper_connections: bool = True
    has_shared_expert: bool = True
    zero_centered_norm: bool = True

    @property
    def state_size(self) -> int:
        return self.hc_count * self.hidden_size

    @property
    def is_moe(self) -> bool:
        return self.family != "dense_swiglu"

    @property
    def mlp_kind(self) -> str:
        return "moe" if self.is_moe else "dense"


def _looks_like_qwen4_decoder(module: nn.Module) -> bool:
    return isinstance(getattr(module, "layers", None), nn.ModuleList) and hasattr(module, "hyper_connection_mixer")


def _looks_like_standard_decoder(module: nn.Module) -> bool:
    return (
        isinstance(getattr(module, "layers", None), nn.ModuleList)
        and isinstance(getattr(module, "embed_tokens", None), nn.Embedding)
        and isinstance(getattr(module, "norm", None), nn.Module)
    )


def is_zero_centered_norm(norm: nn.Module) -> bool:
    """Whether `norm` multiplies normalised activations by `(1 + weight)` instead of `weight`."""
    return type(norm).__name__ in _ZERO_CENTERED_NORMS or bool(getattr(norm, "_zero_centered", False))


def norm_gain(norm: nn.Module) -> Tensor:
    """Effective float32 per-channel scaling vector of a norm module (`1 + weight` for zero-centered RMSNorms)."""
    w = norm.weight.detach().float()
    return (1.0 + w) if is_zero_centered_norm(norm) else w


def sequence_mixer(layer: nn.Module) -> nn.Module | None:
    """The sequence mixer of a decoder layer (recurrent `linear_attn` or attention `self_attn`)."""
    for name in ("linear_attn", "self_attn"):
        mixer = getattr(layer, name, None)
        if isinstance(mixer, nn.Module):
            return mixer
    return None


@dataclass(frozen=True)
class QueryProjection:
    """Where a sequence mixer produces its query: the projection module and the layout of its output channels.

    The output is `num_heads` blocks of `block` channels and the first `head_dim` channels of every block are the
    query. Sparse / gated attention: `self_attn.q_proj`, one block per head holding the query (and optional output
    gate: `view(..., n_heads, 2 * head_dim).chunk(2)`). Gated DeltaNet: `linear_attn.in_proj_qkv`, a single block
    `[query (key_dim) | key (key_dim) | value (value_dim)]`; the depthwise causal convolution that follows keeps
    the channels separate.
    """

    kind: str  # "attention" or "deltanet"
    module: nn.Module
    in_features: int
    num_heads: int
    block: int
    head_dim: int

    @property
    def query_dim(self) -> int:
        return self.num_heads * self.head_dim

    @property
    def out_features(self) -> int:
        return self.num_heads * self.block


def query_projection(layer: nn.Module) -> QueryProjection:
    """Describe the query projection of a decoder layer; raise `TypeError` when the layout is not the expected one."""
    mixer = getattr(layer, "linear_attn", None)
    if isinstance(mixer, nn.Module):
        module = getattr(mixer, "in_proj_qkv", None)
        key_dim, value_dim = getattr(mixer, "key_dim", None), getattr(mixer, "value_dim", None)
        ok = (
            isinstance(module, nn.Linear)
            and isinstance(key_dim, int)
            and isinstance(value_dim, int)
            and module.out_features == 2 * key_dim + value_dim
        )
        if not ok:
            raise TypeError(
                "unexpected Gated DeltaNet layout: `linear_attn.in_proj_qkv` must be a linear map onto "
                "`[query (key_dim) | key (key_dim) | value (value_dim)]`"
            )
        return QueryProjection("deltanet", module, module.in_features, 1, module.out_features, key_dim)
    mixer = getattr(layer, "self_attn", None)
    module, merge = getattr(mixer, "q_proj", None), getattr(mixer, "o_proj", None)
    head_dim = getattr(mixer, "head_dim", None)
    if isinstance(module, nn.Linear) and isinstance(merge, nn.Linear) and isinstance(head_dim, int) and head_dim > 0:
        num_heads = merge.in_features // head_dim
        if num_heads > 0 and module.out_features % num_heads == 0 and module.out_features // num_heads >= head_dim:
            return QueryProjection(
                "attention", module, module.in_features, num_heads, module.out_features // num_heads, head_dim
            )
    raise TypeError(
        "unexpected attention layout: `self_attn.q_proj` must map onto one block per head whose first "
        "`head_dim` channels are the query"
    )


_FORBIDDEN_AIM_SEGMENTS = frozenset({"shared_expert", "shared_experts", "ple", "engram", "indexer"})
_DEFAULT_ATTN_TARGETS = ("q_proj", "v_proj", "o_proj")
_DEFAULT_DELTANET_TARGETS = ("in_proj_qkv", "out_proj")


def token_mixing_projections(
    layer: nn.Module, targets: Sequence[str] | None = None
) -> dict[str, nn.Linear]:
    """Discover safe token-mixing `nn.Linear` projections on a decoder layer for co-locked `LockableAim`.

    Supports `Qwen3.5` (`self_attn` + `linear_attn`), `OLMoE` (`self_attn`), and `Qwen4` (`self_attn` + `linear_attn`),
    strictly skipping `shared_expert`, `ple`, `engram`, and `indexer` sub-modules.
    """
    found: dict[str, nn.Linear] = {}
    if targets is not None:
        for raw in targets:
            parts = raw.split(".")
            if any(seg in _FORBIDDEN_AIM_SEGMENTS for seg in parts):
                raise ValueError(f"forbidden LockableAim target {raw!r}: cannot modify shared_expert/ple/engram")
            # Accept either fully qualified (`self_attn.q_proj`) or short (`q_proj` / `in_proj_qkv`).
            if len(parts) > 1:
                cur: Any = layer
                for p in parts:
                    cur = getattr(cur, p, None)
                    if cur is None:
                        break
                if isinstance(cur, nn.Linear):
                    found[raw] = cur
            else:
                for prefix in ("self_attn", "linear_attn"):
                    mixer = getattr(layer, prefix, None)
                    mod = getattr(mixer, raw, None) if mixer is not None else None
                    if isinstance(mod, nn.Linear):
                        found[f"{prefix}.{raw}"] = mod
        return found

    if hasattr(layer, "linear_attn"):
        mixer = layer.linear_attn
        for name in _DEFAULT_DELTANET_TARGETS:
            mod = getattr(mixer, name, None)
            if isinstance(mod, nn.Linear):
                found[f"linear_attn.{name}"] = mod
    elif hasattr(layer, "self_attn"):
        mixer = layer.self_attn
        for name in _DEFAULT_ATTN_TARGETS:
            mod = getattr(mixer, name, None)
            if isinstance(mod, nn.Linear):
                found[f"self_attn.{name}"] = mod
    return found


def safe_layer_min(info: BackboneInfo) -> int:
    """Minimum safe layer index for grafting (excludes early lexical/scaffolding & PLE/Engram layers)."""
    ple = ple_layers(info)
    above_ple = (max(ple) + 1) if ple else 0
    if info.num_layers >= 36:
        return max(10, above_ple)
    if info.num_layers >= 12:
        return max(3, above_ple)
    return max(1, above_ple)


def find_decoder(model: nn.Module) -> nn.Module:
    """Return the text decoder inside `model` (or `model` itself); raise `TypeError` for unsupported architectures."""
    if not isinstance(model, nn.Module):
        raise TypeError(f"expected a torch module ({_SUPPORTED}), got {type(model).__name__}")
    q4_candidates = [module for module in model.modules() if _looks_like_qwen4_decoder(module)]
    q4_named = [module for module in q4_candidates if type(module).__name__ == _QWEN4_DECODER_CLASS]
    pool = q4_named or q4_candidates
    if not pool:
        pool = [module for module in model.modules() if _looks_like_standard_decoder(module)]
    if not pool:
        raise TypeError(
            f"{type(model).__name__} is not a supported backbone: no text decoder with `.layers` and "
            f"`.hyper_connection_mixer` or `.embed_tokens`/`.norm` was found. SCAR-MoE supports {_SUPPORTED}."
        )
    if len(pool) > 1:
        raise TypeError(
            f"{type(model).__name__} contains {len(pool)} candidate text decoders; pass the decoder itself."
        )
    return pool[0]


def _inspect_qwen4_moe(decoder: nn.Module, layers: tuple[nn.Module, ...]) -> BackboneInfo:
    for index, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        gate, experts = getattr(mlp, "gate", None), getattr(mlp, "experts", None)
        ok = (
            isinstance(getattr(layer, "mlp_hyper_connection", None), nn.Module)
            and isinstance(getattr(layer, "attn_hyper_connection", None), nn.Module)
            and sequence_mixer(layer) is not None
            and isinstance(getattr(mlp, "shared_expert", None), nn.Module)
            and isinstance(getattr(mlp, "shared_expert_gate", None), nn.Module)
            and isinstance(getattr(gate, "weight", None), torch.Tensor)
            and isinstance(getattr(gate, "top_k", None), int)
            and isinstance(getattr(experts, "gate_up_proj", None), torch.Tensor)
            and isinstance(getattr(experts, "down_proj", None), torch.Tensor)
        )
        if not ok:
            raise TypeError(
                f"decoder layer {index} ({type(layer).__name__}) does not expose the Qwen4 sparse-MoE layout "
                "(`attn_hyper_connection`, `linear_attn`/`self_attn`, `mlp_hyper_connection`, `mlp.gate`, "
                "`mlp.experts.gate_up_proj/down_proj`, `mlp.shared_expert`, `mlp.shared_expert_gate`)."
            )
    first = layers[0]
    gate, experts = first.mlp.gate, first.mlp.experts
    if getattr(experts, "is_transposed", False) or getattr(experts, "has_bias", False):
        raise TypeError("unsupported experts layout: transposed weights or expert biases are not handled")
    if not getattr(experts, "has_gate", True):
        raise TypeError("unsupported experts layout: experts without a gate/up projection are not handled")
    hidden = int(gate.weight.shape[1])
    two_i = int(experts.gate_up_proj.shape[1])
    hc_count = int(getattr(first.mlp_hyper_connection, "hc_count", 0))
    if hc_count < 1 or two_i % 2 or experts.gate_up_proj.shape[2] != hidden or experts.down_proj.shape[1] != hidden:
        raise TypeError("unexpected expert / hyper-connection tensor shapes in the decoder")
    return BackboneInfo(
        decoder=decoder,
        layers=layers,
        num_layers=len(layers),
        hidden_size=hidden,
        num_experts=int(gate.weight.shape[0]),
        top_k=int(gate.top_k),
        hc_count=hc_count,
        intermediate_size=two_i // 2,
        norm_topk_prob=bool(getattr(gate, "norm_topk_prob", True)),
        family="qwen4_moe",
        has_hyper_connections=True,
        has_shared_expert=True,
        zero_centered_norm=is_zero_centered_norm(first.mlp_hyper_connection.hc_norm)
        if hasattr(first.mlp_hyper_connection, "hc_norm")
        else True,
    )


def _inspect_standard_moe(decoder: nn.Module, layers: tuple[nn.Module, ...]) -> BackboneInfo:
    moe_layers: list[nn.Module] = []
    l_half = len(layers) // 2
    for index, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        gate, experts = getattr(mlp, "gate", None), getattr(mlp, "experts", None)
        is_moe_layer = (
            isinstance(getattr(gate, "weight", None), torch.Tensor)
            and isinstance(getattr(gate, "top_k", None), int)
            and isinstance(getattr(experts, "gate_up_proj", None), torch.Tensor)
            and isinstance(getattr(experts, "down_proj", None), torch.Tensor)
        )
        is_dense_prefix = (
            index < l_half
            and isinstance(getattr(mlp, "gate_proj", None), nn.Linear)
            and isinstance(getattr(mlp, "up_proj", None), nn.Linear)
            and isinstance(getattr(mlp, "down_proj", None), nn.Linear)
        )
        ok = (
            isinstance(getattr(layer, "post_attention_layernorm", None), nn.Module)
            and sequence_mixer(layer) is not None
            and (is_moe_layer or is_dense_prefix)
        )
        if not ok:
            raise TypeError(
                f"decoder layer {index} ({type(layer).__name__}) does not expose a supported standard MoE layout "
                "(`post_attention_layernorm`, `self_attn`/`linear_attn`, `mlp.gate`, "
                "`mlp.experts.gate_up_proj/down_proj`)."
            )
        if is_moe_layer:
            moe_layers.append(layer)
    if not moe_layers:
        raise TypeError("no Sparse-MoE layers found in decoder")
    first = moe_layers[0]
    gate, experts = first.mlp.gate, first.mlp.experts
    if getattr(experts, "is_transposed", False) or getattr(experts, "has_bias", False):
        raise TypeError("unsupported experts layout: transposed weights or expert biases are not handled")
    if not getattr(experts, "has_gate", True):
        raise TypeError("unsupported experts layout: experts without a gate/up projection are not handled")
    hidden = int(gate.weight.shape[1])
    two_i = int(experts.gate_up_proj.shape[1])
    if two_i % 2 or experts.gate_up_proj.shape[2] != hidden or experts.down_proj.shape[1] != hidden:
        raise TypeError("unexpected expert tensor shapes in the standard MoE decoder")
    has_shared = isinstance(getattr(first.mlp, "shared_expert", None), nn.Module) and isinstance(
        getattr(first.mlp, "shared_expert_gate", None), nn.Module
    )
    return BackboneInfo(
        decoder=decoder,
        layers=layers,
        num_layers=len(layers),
        hidden_size=hidden,
        num_experts=int(gate.weight.shape[0]),
        top_k=int(gate.top_k),
        hc_count=1,
        intermediate_size=two_i // 2,
        norm_topk_prob=bool(getattr(gate, "norm_topk_prob", True)),
        family="standard_moe",
        has_hyper_connections=False,
        has_shared_expert=has_shared,
        zero_centered_norm=is_zero_centered_norm(first.post_attention_layernorm),
    )


def _inspect_dense_swiglu(decoder: nn.Module, layers: tuple[nn.Module, ...]) -> BackboneInfo:
    for index, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        ok = (
            isinstance(getattr(layer, "post_attention_layernorm", None), nn.Module)
            and sequence_mixer(layer) is not None
            and isinstance(getattr(mlp, "gate_proj", None), nn.Linear)
            and isinstance(getattr(mlp, "up_proj", None), nn.Linear)
            and isinstance(getattr(mlp, "down_proj", None), nn.Linear)
            and callable(getattr(mlp, "act_fn", None))
        )
        if not ok:
            raise TypeError(
                f"decoder layer {index} ({type(layer).__name__}) does not expose a supported dense SwiGLU layout "
                "(`post_attention_layernorm`, `self_attn`/`linear_attn`, `mlp.gate_proj/up_proj/down_proj/act_fn`)."
            )
    first = layers[0]
    mlp = first.mlp
    hidden = int(mlp.down_proj.out_features)
    inter = int(mlp.down_proj.in_features)
    if (
        mlp.gate_proj.in_features != hidden
        or mlp.gate_proj.out_features != inter
        or mlp.up_proj.in_features != hidden
        or mlp.up_proj.out_features != inter
    ):
        raise TypeError("unexpected dense SwiGLU MLP shapes in the decoder")
    return BackboneInfo(
        decoder=decoder,
        layers=layers,
        num_layers=len(layers),
        hidden_size=hidden,
        num_experts=0,
        top_k=0,
        hc_count=1,
        intermediate_size=inter,
        norm_topk_prob=False,
        family="dense_swiglu",
        has_hyper_connections=False,
        has_shared_expert=False,
        zero_centered_norm=is_zero_centered_norm(first.post_attention_layernorm),
    )


def inspect_backbone(model: nn.Module) -> BackboneInfo:
    """Validate the decoder layout the adapter relies on and collect its geometry."""
    decoder = find_decoder(model)
    count = len(decoder.layers)
    configured = getattr(getattr(decoder, "config", None), "num_hidden_layers", None)
    if isinstance(configured, int):
        count = min(count, configured)
    layers = tuple(decoder.layers[:count])
    if not layers:
        raise TypeError("the text decoder has no layers")
    if _looks_like_qwen4_decoder(decoder):
        return _inspect_qwen4_moe(decoder, layers)
    if any(
        getattr(getattr(layer, "mlp", None), "experts", None) is not None
        and getattr(getattr(layer, "mlp", None), "gate", None) is not None
        for layer in layers
    ):
        return _inspect_standard_moe(decoder, layers)
    mlp0 = getattr(layers[0], "mlp", None)
    if getattr(mlp0, "gate_proj", None) is not None and getattr(mlp0, "down_proj", None) is not None:
        return _inspect_dense_swiglu(decoder, layers)
    raise TypeError(
        f"unsupported decoder layer MLP {type(mlp0).__name__} in {type(decoder).__name__}; "
        f"SCAR-MoE supports {_SUPPORTED}."
    )


def pre_mlp_state(info: BackboneInfo, layer_idx: int, state: Tensor) -> tuple[Tensor, Tensor, Tensor | None]:
    """Compute `(mixed, hyper_in, inject_w)` entering `layer.mlp` from the residual stream `state`.

    For Qwen4 MoE (`has_hyper_connections=True`) this runs `mlp_hyper_connection.forward(state)`.
    For standard 1-stream MoE / dense layers it runs `post_attention_layernorm.forward(state)` and returns
    `inject_w = None` (meaning unit residual injection `hyper_in + block_out`).
    """
    layer = info.layers[layer_idx]
    if info.has_hyper_connections:
        return layer.mlp_hyper_connection.forward(state)
    return layer.post_attention_layernorm.forward(state), state, None


def apply_residual(hyper_in: Tensor, block_out: Tensor, inject_w: Tensor | None) -> tuple[Tensor, Tensor]:
    """Apply residual injection, returning `(new_state, injection_delta)`."""
    if inject_w is None:
        return hyper_in + block_out, block_out
    injection = (block_out.unsqueeze(-2) * inject_w.unsqueeze(-1)).flatten(-2)
    return hyper_in + injection, injection


def module_device(module: nn.Module) -> torch.device:
    """Execution device of a (possibly accelerate-dispatched) module."""
    hook = getattr(module, "_hf_hook", None)
    device = getattr(hook, "execution_device", None)
    if device is not None:
        return torch.device(device)
    for parameter in module.parameters():
        if parameter.device.type != "meta":
            return parameter.device
    return torch.device("cpu")


def count_hooks(module: nn.Module) -> int:
    """Number of forward / backward hooks registered anywhere below `module`."""
    total = 0
    for sub in module.modules():
        total += len(sub._forward_hooks) + len(sub._forward_pre_hooks)
        total += len(sub._backward_hooks) + len(sub._backward_pre_hooks)
    return total


def moe_block(
    mlp: nn.Module, x: Tensor, top_k: int, norm_topk_prob: bool = True, bias: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """Body of a sparse-MoE block on flat rows `(n, d)`; returns `(output, expert indices)`.

    Sub-modules are entered through `.forward` , so neither the adapter's hooks nor transformers' output
    recorders see the call, while accelerate's device hooks (which wrap `forward`) still apply. `top_k` may be
    smaller than the router's own (split fork): the index / weight tensors are then genuinely shorter.
    Handles MoE blocks both with and without `shared_expert` / `shared_expert_gate`.
    """
    shared_mod = getattr(mlp, "shared_expert", None)
    shared = shared_mod.forward(x) if shared_mod is not None else None
    gate_w = dequantize_weight(mlp.gate, device=x.device, dtype=x.dtype)
    logits = F.linear(x, gate_w)
    _, weights, indices = route(logits, top_k, norm_topk_prob, bias)
    routed = mlp.experts.forward(x, indices, weights)
    if shared is not None:
        shared_gate = getattr(mlp, "shared_expert_gate", None)
        if shared_gate is not None:
            shared = torch.sigmoid(shared_gate.forward(x)) * shared
        return routed + shared, indices
    return routed, indices


def mlp_block(
    info: BackboneInfo,
    layer_idx: int,
    x: Tensor,
    top_k: int = 0,
    norm_topk_prob: bool = True,
    bias: Tensor | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Run the MLP / MoE sub-layer of `layer_idx` via `.forward` (bypassing hooks), returning `(out, indices)`."""
    mlp = info.layers[layer_idx].mlp
    if info.is_moe and getattr(mlp, "experts", None) is not None:
        return moe_block(mlp, x, top_k, norm_topk_prob, bias)
    return mlp.forward(x), None


def embedding_tables(model: nn.Module) -> tuple[Tensor, Tensor]:
    """Return `(W_E, W_U)` weight tensors `(V, d)` from `model` (handling CausalLM and VLM wrappers)."""
    embed = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    lm_head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if embed is None:
        decoder = find_decoder(model)
        embed = getattr(decoder, "embed_tokens", None)
    if lm_head is None:
        lm_head = getattr(model, "lm_head", None)
    if embed is None or lm_head is None:
        raise ValueError(f"cannot locate input embeddings and lm_head on {type(model).__name__}")
    w_e_raw, w_u_raw = embed.weight, lm_head.weight
    w_e = (
        dequantize_weight(embed, dtype=torch.float32)
        if (getattr(w_e_raw, "quant_state", None) is not None or not w_e_raw.is_floating_point() or w_e_raw.dtype in _FP8_DTYPES)
        else w_e_raw.detach()
    )
    w_u = (
        dequantize_weight(lm_head, dtype=torch.float32)
        if (getattr(w_u_raw, "quant_state", None) is not None or not w_u_raw.is_floating_point() or w_u_raw.dtype in _FP8_DTYPES)
        else w_u_raw.detach()
    )
    vocab = min(int(w_e.shape[0]), int(w_u.shape[0]))
    return w_e[:vocab], w_u[:vocab]


def pre_mlp_norm_gain(info: BackboneInfo, layer_idx: int) -> Tensor:
    """Effective float32 per-channel gain vector `gamma_l (d,)` entering `layer_idx.mlp`."""
    layer = info.layers[layer_idx]
    if info.has_hyper_connections:
        gain = norm_gain(layer.mlp_hyper_connection.hc_norm)
        return gain.unflatten(-1, (info.hc_count, info.hidden_size)).mean(dim=-2)
    return norm_gain(layer.post_attention_layernorm)


def final_norm_gain(info: BackboneInfo) -> Tensor:
    """Effective float32 per-channel readout gain `gamma_f (d,)` before `lm_head`."""
    if info.has_hyper_connections:
        gain = norm_gain(info.decoder.hyper_connection_mixer.hc_norm)
        return gain.unflatten(-1, (info.hc_count, info.hidden_size)).mean(dim=-2)
    return norm_gain(info.decoder.norm)


@torch.no_grad()
def pre_mlp_embed_projection(info: BackboneInfo, layer_idx: int, w_e_rows: Tensor) -> Tensor:
    """Project embedding rows `(N, d)` through the exact pre-MLP norm / hyper-connection of `layer_idx`."""
    layer = info.layers[layer_idx]
    if info.has_hyper_connections:
        hc_mod = layer.mlp_hyper_connection
        device = module_device(hc_mod)
        dtype = hc_mod.hc_norm.weight.dtype
        tiled = w_e_rows.to(device=device, dtype=dtype).repeat(1, info.hc_count)
        mixed, _, _ = hc_mod.forward(tiled)
        return mixed
    norm = layer.post_attention_layernorm
    device = module_device(norm)
    dtype = norm.weight.dtype
    return norm.forward(w_e_rows.to(device=device, dtype=dtype))


def gradient_checkpointing_enabled(info: BackboneInfo) -> bool:
    return any(getattr(layer, "gradient_checkpointing", False) for layer in info.layers)


def experts_backend(info: BackboneInfo) -> str:
    """Name of the experts implementation the backbone dispatches to (`eager` when unset or dense)."""
    if not info.is_moe:
        return "eager"
    moe_layer = next(layer for layer in info.layers if getattr(layer.mlp, "experts", None) is not None)
    experts = moe_layer.mlp.experts
    config = getattr(experts, "config", None) or getattr(info.decoder, "config", None)
    backend = getattr(config, "_experts_implementation", None) or "eager"
    if backend == "auto":
        return "grouped_mm"
    return backend


def ple_layers(info: BackboneInfo) -> list[int]:
    """Indices of the decoder layers that own a per-layer-embedding (PLE) module."""
    return [index for index, layer in enumerate(info.layers) if getattr(layer, "ple", None) is not None]


# One adapter per decoder. Keyed weakly so a discarded model never keeps an adapter alive (and vice versa).
_ATTACHED: weakref.WeakKeyDictionary[nn.Module, weakref.ReferenceType[Any]] = weakref.WeakKeyDictionary()


def attached_adapter(model: nn.Module) -> Any | None:
    """The adapter currently attached to `model`'s decoder, if any."""
    try:
        decoder = find_decoder(model)
    except TypeError:
        return None
    reference = _ATTACHED.get(decoder)
    return reference() if reference is not None else None


def register_adapter(decoder: nn.Module, adapter: Any) -> None:
    existing = _ATTACHED.get(decoder)
    if existing is not None and existing() is not None:
        raise RuntimeError("a SCAR-MoE adapter is already attached to this model; call `detach()` on it first")
    _ATTACHED[decoder] = weakref.ref(adapter)


def unregister_adapter(decoder: nn.Module, adapter: Any) -> None:
    existing = _ATTACHED.get(decoder)
    if existing is not None and existing() is adapter:
        del _ATTACHED[decoder]
