"""Locating and describing the text decoder the adapter hooks into (Qwen4 MoE, standard MoE, and dense SwiGLU)."""

from __future__ import annotations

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
    for index, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        gate, experts = getattr(mlp, "gate", None), getattr(mlp, "experts", None)
        ok = (
            isinstance(getattr(layer, "post_attention_layernorm", None), nn.Module)
            and sequence_mixer(layer) is not None
            and isinstance(getattr(gate, "weight", None), torch.Tensor)
            and isinstance(getattr(gate, "top_k", None), int)
            and isinstance(getattr(experts, "gate_up_proj", None), torch.Tensor)
            and isinstance(getattr(experts, "down_proj", None), torch.Tensor)
        )
        if not ok:
            raise TypeError(
                f"decoder layer {index} ({type(layer).__name__}) does not expose a supported standard MoE layout "
                "(`post_attention_layernorm`, `self_attn`/`linear_attn`, `mlp.gate`, "
                "`mlp.experts.gate_up_proj/down_proj`)."
            )
    first = layers[0]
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
    mlp0 = getattr(layers[0], "mlp", None)
    if getattr(mlp0, "experts", None) is not None and getattr(mlp0, "gate", None) is not None:
        return _inspect_standard_moe(decoder, layers)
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
    logits = F.linear(x, mlp.gate.weight)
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
    if info.is_moe:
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
    w_e, w_u = embed.weight.detach(), lm_head.weight.detach()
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
    experts = info.layers[0].mlp.experts
    config = getattr(experts, "config", None) or getattr(info.decoder, "config", None)
    return getattr(config, "_experts_implementation", None) or "eager"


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
