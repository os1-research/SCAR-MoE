"""Shared fixtures for the SCAR-MoE core tests: a tiny randomly initialised Qwen4 MoE backbone on CPU / fp32."""

from __future__ import annotations

import os

# Must happen before torch is imported: the tests are CPU-only by contract and the tiny model is far faster
# single-threaded (OpenMP thread contention dominates otherwise).
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import pytest  # noqa: E402
import torch  # noqa: E402
from transformers import (  # noqa: E402
    OlmoeConfig,
    OlmoeForCausalLM,
    Qwen3_5ForCausalLM,
    Qwen3_5TextConfig,
    Qwen4MoeForCausalLM,
    Qwen4MoeTextConfig,
)

from scar_moe import ScarConfig, ScarMoE  # noqa: E402

torch.set_num_threads(1)

ZONE = {"l_start": 3, "l_fork": 5, "l_end": 6}  # zone used with the 8-layer backbone
# Three generations of the runtime, each with a helper that builds it, so that the tests written for one keep
# testing it:
# - `attach()`: what a package saved before legacy loads as (docs/ROW_BRAKE_LEGACY.md, Addendum C): coupled falsifier,
#   sigmoid brake on every relayed row (`COUPLED_LEGACY`), and the legacy values of the legacy fields (`ROW_BRAKE_LEGACY`);
# - `attach_p2()`: what a package saved by legacy loads as: critic falsifier, hinge brake on decision rows, and
#   `ROW_BRAKE_LEGACY`: one gate per row, the critic on every relayed row, the gated legacy bridge;
# - `attach_p3()`: what `ScarConfig.for_model` gives new adapters (docs/ADDITIVE_LEGACY.md, section A): one gate per
#   sequence, the critic on decision rows only, the zero-init bridge and no anti-repeat term (an untrained relay
#   is the identity; ask for `anti_repeat_mode="penalty"` where a test needs the second opinion).
COUPLED_LEGACY = {"falsifier_role": "coupled", "brake_gate": "sigmoid", "brake_scope": "all"}
ROW_BRAKE_LEGACY = {
    "brake_pool": "row",
    "critic_scope": "all",
    "brake_action": "steer",
    "relay_scope": "gate",
    "bridge_init": "legacy",
    "anti_repeat_mode": "penalty",
}
ADDITIVE_BRIDGE_LEGACY = {"organ_mode": "additive", "mlp_kind": "moe", "enable_bridge": True}


def tiny_config(**overrides) -> Qwen4MoeTextConfig:
    values = dict(
        vocab_size=512,
        hidden_size=64,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_experts=16,
        num_experts_per_tok=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 2,
        hc_count=4,
        hc_lowrank=16,
        ple_layer_ids=[2],
        ple_embed_dim=64,
        ngram_vocab_size_base=2000,
        make_ngram_vocab_size_divisible_by=8,
        split_ngram_parts=4,
        heads_per_ngram=2,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=64,
        indexer_compress_ratio=4,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        max_position_embeddings=512,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": True,
        },
    )
    values.update(overrides)
    return Qwen4MoeTextConfig(**values)


def build_model(seed: int = 0, **overrides) -> Qwen4MoeForCausalLM:
    """A fresh ~1.4M-parameter Qwen4 MoE causal LM in eval mode."""
    torch.manual_seed(seed)
    return Qwen4MoeForCausalLM(tiny_config(**overrides)).eval()


def build_qwen35_model(seed: int = 0, **overrides) -> Qwen3_5ForCausalLM:
    """A fresh tiny Qwen3.5 dense SwiGLU + GatedDeltaNet + gated Attention causal LM in eval mode."""
    values = dict(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        layer_types=["linear_attention", "linear_attention", "full_attention"] * 2,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": True,
        },
    )
    values.update(overrides)
    torch.manual_seed(seed)
    return Qwen3_5ForCausalLM(Qwen3_5TextConfig(**values)).eval()


def build_olmoe_model(seed: int = 0, **overrides) -> OlmoeForCausalLM:
    """A fresh tiny OLMoE standard 1-stream MoE causal LM (no HC, no shared expert) in eval mode."""
    values = dict(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=32,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=16,
        num_experts_per_tok=4,
        norm_topk_prob=True,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    values.update(overrides)
    torch.manual_seed(seed)
    return OlmoeForCausalLM(OlmoeConfig(**values)).eval()


def make_ids(batch: int = 2, length: int = 10, seed: int = 1) -> torch.Tensor:
    return torch.randint(3, 512, (batch, length), generator=torch.Generator().manual_seed(seed))


def attach(model, **overrides) -> ScarMoE:
    """Attach a legacy adapter (`COUPLED_LEGACY`: coupled falsifier, sigmoid brake on all rows) with the test zone (3, 5, 6).

    Every keyword is a `ScarConfig` field and wins, so `attach(model, falsifier_role="critic")` switches one
    role; use `attach_p2` for a legacy adapter, `attach_p3` for legacy, and `attach_v4` for  defaults.
    """
    return ScarMoE.attach(
        model, ScarConfig.for_model(model, **{**ZONE, **ADDITIVE_BRIDGE_LEGACY, **ROW_BRAKE_LEGACY, **COUPLED_LEGACY, **overrides})
    )


def attach_p2(model, **overrides) -> ScarMoE:
    """Attach a legacy adapter (critic falsifier, hinge brake on decision rows, and `ROW_BRAKE_LEGACY`: per-row gate, critic
    on every relayed row, legacy bridge, additive organs) with the test zone (3, 5, 6) unless overridden."""
    return ScarMoE.attach(model, ScarConfig.for_model(model, **{**ZONE, **ADDITIVE_BRIDGE_LEGACY, **ROW_BRAKE_LEGACY, **overrides}))


def attach_p3(model, **overrides) -> ScarMoE:
    """Attach a legacy adapter (sequence-pooled brake, critic on decision rows, zero-init bridge, no anti-repeat,
    legacy additive organ mode) and the test zone (3, 5, 6) unless overridden."""
    return ScarMoE.attach(model, ScarConfig.for_model(model, **{**ZONE, **ADDITIVE_BRIDGE_LEGACY, **overrides}))


def attach_v4(model, **overrides) -> ScarMoE:
    """Attach an adapter with the full SCAR  defaults (`organ_mode='delta'`, W-EMG safe rooms, multi-family)."""
    return ScarMoE.attach(model, ScarConfig.for_model(model, **{**ZONE, **overrides}))


def zero_init_names(scar: ScarMoE) -> set[str]:
    """Parameters that are exactly zero in a freshly built adapter (the write gates of DESIGN A9)."""
    fresh = ScarMoE(scar.model, ScarConfig.from_dict(scar.config.to_dict()), null_space_init=False)
    return {name for name, parameter in fresh.named_parameters() if not bool(parameter.any())}


def randomize(scar: ScarMoE, *, gates: bool, seed: int = 0, scale: float = 0.1) -> set[str]:
    """Give every non-zero-init parameter a random non-zero value; zero-init ones only when `gates` is set.

    Returns the names of the zero-init parameters.
    """
    zero = zero_init_names(scar)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, parameter in scar.named_parameters():
            noise = torch.randn(parameter.shape, generator=generator) * scale
            if name in zero:
                if gates:
                    parameter.copy_(noise)
            else:
                parameter.copy_(noise)
        if gates:
            scar.rho.fill_(0.7)
    return zero


def logits_of(model, ids: torch.Tensor, **kwargs) -> torch.Tensor:
    with torch.no_grad():
        return model(input_ids=ids, **kwargs).logits


def balance_gate(scar: ScarMoE, model, ids: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """Make the entry gate split the tokens of `ids` around `tau_loop`; returns the resulting `(B, T)` gate mask."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        scar.gate.weight.copy_(torch.randn(scar.gate.weight.shape, generator=generator) * 2.0)
        scar.gate.bias.zero_()
        with scar.session("fast"):
            model(input_ids=ids)
        logit = torch.logit(scar.last_telemetry.u0.double()).flatten().sort().values
        middle = logit.numel() // 2
        scar.gate.bias.fill_(-float(logit[middle - 1] + logit[middle]) / 2.0)  # no token sits on the threshold
        with scar.session("fast"):
            model(input_ids=ids)
    gate = scar.last_telemetry.u0 >= scar.config.tau_loop
    assert gate.any() and (~gate).any(), "balance_gate failed to split the tokens"
    return gate


def step_decode(model, ids: torch.Tensor):
    """Token-by-token cached decoding; returns `(logits (B, T, V), final cache)`."""
    cache, pieces = None, []
    with torch.no_grad():
        for t in range(ids.shape[1]):
            out = model(input_ids=ids[:, t : t + 1], cache=cache, use_cache=True)
            cache = out.cache
            pieces.append(out.logits)
    return torch.cat(pieces, dim=1), cache


def cache_tensors(cache) -> list[list[torch.Tensor]]:
    """Every tensor stored in every cache layer, in a deterministic order."""

    def walk(obj, found):
        if isinstance(obj, torch.Tensor):
            found.append(obj)
        elif isinstance(obj, dict):
            for key in sorted(obj, key=str):
                walk(obj[key], found)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                walk(item, found)

    layers = []
    for layer in cache.layers:
        found: list[torch.Tensor] = []
        walk(vars(layer), found)
        layers.append(found)
    return layers


@pytest.fixture
def model():
    """Tiny backbone: 8 layers, d=64, E=16, K=4."""
    return build_model()


@pytest.fixture
def model32():
    """Same backbone with 32 experts (room for organs and exclusive anti-repeat)."""
    return build_model(num_experts=32)


@pytest.fixture
def ids():
    return make_ids()
