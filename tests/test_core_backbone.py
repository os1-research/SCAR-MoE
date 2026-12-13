"""Backbone discovery and the hook-free re-implementation of the MoE block ."""

from __future__ import annotations

import pytest
import torch
from conftest import ZONE, attach, build_model, logits_of, make_ids, randomize, tiny_config
from torch import nn
from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration

from scar_moe import ScarConfig, ScarMoE
from scar_moe.backbone import (
    attached_adapter,
    count_hooks,
    experts_backend,
    find_decoder,
    inspect_backbone,
    moe_block,
    ple_layers,
)


def build_multimodal() -> Qwen4MoeForConditionalGeneration:
    torch.manual_seed(0)
    vision = dict(
        depth=1, hidden_size=32, intermediate_size=64, num_heads=2, patch_size=4, out_hidden_size=64,
        num_position_embeddings=16,
    )
    config = Qwen4MoeConfig(
        text_config=tiny_config().to_dict(), vision_config=vision,
        image_token_id=5, video_token_id=6, vision_start_token_id=7, vision_end_token_id=8,
    )
    return Qwen4MoeForConditionalGeneration(config).eval()


def test_find_decoder_in_every_supported_wrapper(model):
    decoder = model.model
    assert find_decoder(model) is decoder
    assert find_decoder(decoder) is decoder  # bare Qwen4MoeTextModel
    multimodal = build_multimodal()
    assert find_decoder(multimodal) is multimodal.model.language_model  # Qwen4MoeForConditionalGeneration
    assert find_decoder(multimodal.model) is multimodal.model.language_model  # Qwen4MoeModel


@pytest.mark.parametrize("bad", [nn.Linear(4, 4), nn.Sequential(nn.Linear(4, 4), nn.ReLU()), "not a module"])
def test_unsupported_architectures_fail_clearly(bad):
    with pytest.raises(TypeError, match="Qwen4Moe"):
        find_decoder(bad)
    with pytest.raises(TypeError):
        ScarConfig.for_model(bad)


def test_inspect_backbone_geometry(model):
    info = inspect_backbone(model)
    assert (info.num_layers, info.hidden_size, info.num_experts, info.top_k) == (8, 64, 16, 4)
    assert (info.hc_count, info.intermediate_size, info.state_size, info.norm_topk_prob) == (4, 32, 256, True)
    assert ple_layers(info) == [1] and experts_backend(info) in ("grouped_mm", "eager")


def test_experts_backend_resolves_transformers_auto_dispatch(model):
    info = inspect_backbone(model)
    prev = getattr(model.model.config, "_experts_implementation", None)
    try:
        model.model.config._experts_implementation = "auto"
        assert experts_backend(info) == "grouped_mm"
    finally:
        model.model.config._experts_implementation = prev


def test_moe_block_reproduces_the_module_bit_for_bit(model):
    """The relay's direct path (sub-module `.forward`) is the same computation as `layer.mlp(x)`."""
    layer = model.model.layers[4]
    x = torch.randn(2, 9, 64, generator=torch.Generator().manual_seed(0))
    seen = {}
    handle = layer.mlp.gate.register_forward_hook(lambda m, a, out: seen.update(indices=out[2]))
    with torch.no_grad():
        expected = layer.mlp(x)
        handle.remove()
        before = count_hooks(model)
        calls = []
        probe = layer.mlp.experts.register_forward_hook(lambda m, a, o: calls.append(1))
        out, indices = moe_block(layer.mlp, x.reshape(-1, 64), 4, True)
        probe.remove()
    assert torch.equal(out, expected.reshape(-1, 64))
    assert torch.equal(indices, seen["indices"])
    assert not calls and count_hooks(model) == before  # `.forward` bypasses module hooks


def test_moe_block_with_fewer_slots_and_bias(model):
    layer = model.model.layers[4]
    x = torch.randn(7, 64, generator=torch.Generator().manual_seed(0))
    bias = torch.zeros(16)
    bias[[0, 1, 2, 3, 4, 5]] = float("-inf")
    with torch.no_grad():
        out, indices = moe_block(layer.mlp, x, 2, True, bias)
    assert indices.shape == (7, 2) and int(indices.min()) >= 6 and torch.isfinite(out).all()


def test_attach_to_bare_text_model():
    model = build_model()
    decoder = model.model
    ids = make_ids()
    with torch.no_grad():
        base = decoder(input_ids=ids).last_hidden_state
    scar = ScarMoE.attach(decoder, ScarConfig.for_model(decoder, **ZONE))
    assert attached_adapter(model) is scar and attached_adapter(decoder) is scar
    randomize(scar, gates=False)
    with scar.session("auto", force_relay_mask=True), torch.no_grad():
        assert torch.equal(decoder(input_ids=ids).last_hidden_state, base)
    assert scar.last_telemetry.summary()["relay_fraction"] == 1.0
    scar.detach()
    assert attached_adapter(model) is None


def test_attach_to_multimodal_wrapper():
    model = build_multimodal()
    ids = torch.randint(10, 512, (2, 9), generator=torch.Generator().manual_seed(3))
    base = logits_of(model, ids)
    scar = attach(model)
    assert scar.info.decoder is model.model.language_model
    randomize(scar, gates=False)
    with scar.session("strict_causal"):
        assert torch.equal(logits_of(model, ids), base)
    randomize(scar, gates=True)
    with scar.session("strict_causal"):
        changed = logits_of(model, ids)
    assert not torch.equal(changed, base) and torch.isfinite(changed).all()
    assert scar.last_telemetry.summary()["relay_fraction"] == 1.0
    scar.detach()
    assert torch.equal(logits_of(model, ids), base) and count_hooks(model) == 0


def test_qwen3_moe_with_dense_prefix_mlp_only_layers():
    """Real Qwen3Moe checkpoints often set `mlp_only_layers=[0]` (Layer 0 dense SwiGLU, Layers 1..L-1 Sparse-MoE)."""
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    from scar_moe import ScarConfig, ScarMoE, quantize_moe_experts_fp8, scan_anatomy
    from scar_moe.backbone import inspect_backbone

    torch.manual_seed(61)
    q3_cfg = Qwen3MoeConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=16,
        num_experts_per_tok=4,
        norm_topk_prob=True,
        mlp_only_layers=[0],
    )
    model = Qwen3MoeForCausalLM(q3_cfg).eval()
    info = inspect_backbone(model)
    assert info.family == "standard_moe" and info.num_experts == 16 and info.top_k == 4

    an = scan_anatomy(model)
    assert an.graft_score.shape == (6, 16)
    quantize_moe_experts_fp8(model)

    ids = make_ids(batch=2, length=8, seed=62) % 250
    base = logits_of(model, ids)
    scar = ScarMoE.attach(model, ScarConfig.for_model(model, l_start=2, l_fork=3, l_end=4, organ_mode="aim_wemg_delta"))
    scar.atlas.set_wemg(an)
    scar.add_organ("q3_logic", "logic", rank=4, alpha=8.0, experts_per_layer=2, top_k=1, router_bias=True)
    with scar.session("core=logic", force_relay_mask=True):
        assert torch.equal(logits_of(model, ids), base)
    scar.detach()
    assert count_hooks(model) == 0
