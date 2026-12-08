"""Expert atlas: Stage-I statistics, domain masks, where they apply, and the mask clamp."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from conftest import ZONE, attach, build_model, logits_of, make_ids, randomize

from scar_moe import AtlasBuilder, ExpertAtlas, ScarConfig, ScarMoE
from scar_moe.backbone import count_hooks
from scar_moe.organs import ExpertAllocator


def router_biases(model, run) -> dict[int, torch.Tensor]:
    """Effective router bias per layer during `run()`: biased logits minus the base logits of the same input."""
    biases: dict[int, torch.Tensor] = {}
    handles = []
    for index, layer in enumerate(model.model.layers):

        def hook(module, args, output, index=index):
            biases[index] = output[0].float() - F.linear(args[0], module.weight).float()

        handles.append(layer.mlp.gate.register_forward_hook(hook))
    try:
        with torch.no_grad():
            run()
    finally:
        for handle in handles:
            handle.remove()
    return biases


def test_mask_formula_and_parameter_split():
    atlas = ExpertAtlas(["a", "b", "c"], num_layers=6, num_experts=8, top_k=2, l_start=4)
    assert tuple(atlas.alpha.shape) == (3, 2) and tuple(atlas.delta_mask.shape) == (3, 2, 8)
    assert {name for name, _ in atlas.named_parameters()} == {"alpha", "delta_mask"}  # nothing trainable below l_start
    assert tuple(atlas.alpha_lower.shape) == (3, 4) and tuple(atlas.delta_lower.shape) == (3, 4, 8)
    assert not atlas.has_statistics and all(not bool(atlas.mask(layer).any()) for layer in range(6))
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        atlas.log_ratio.copy_(torch.randn(3, 6, 8, generator=generator))
        atlas.alpha.copy_(torch.randn(3, 2, generator=generator))
        atlas.delta_mask.copy_(torch.randn(3, 2, 8, generator=generator))
    atlas.set_lower_masks(alpha=0.5, delta=torch.randn(3, 4, 8, generator=generator))
    upper = atlas.alpha[:, 1, None] * atlas.log_ratio[:, 5] + atlas.delta_mask[:, 1]
    lower = 0.5 * atlas.log_ratio[:, 2] + atlas.delta_lower[:, 2]
    assert torch.allclose(atlas.mask(5), upper) and torch.allclose(atlas.mask(2), lower)
    assert atlas.mask(5).requires_grad and not atlas.mask(2).requires_grad


def test_log_ratio_formula():
    freq = torch.rand(4, 3, 8, generator=torch.Generator().manual_seed(0))
    out = ExpertAtlas.compute_log_ratio(freq, delta=1e-3)
    for c in range(4):
        others = torch.stack([freq[k] for k in range(4) if k != c]).mean(0)
        assert torch.allclose(out[c], torch.log((freq[c] + 1e-3) / (others + 1e-3)), atol=1e-5)
    # Unobserved domains are neutral and do not distort the others.
    observed = torch.tensor([True, True, False, True])
    partial = ExpertAtlas.compute_log_ratio(freq, 1e-3, observed)
    assert not bool(partial[2].any())
    assert torch.allclose(partial[0], torch.log((freq[0] + 1e-3) / ((freq[1] + freq[3]) / 2 + 1e-3)), atol=1e-5)
    assert not bool(ExpertAtlas.compute_log_ratio(freq[:1], 1e-3).any())


def test_builder_records_base_routing_statistics(model):
    ids_a, ids_b = make_ids(2, 12, seed=1), make_ids(2, 12, seed=2)
    attention = torch.ones(2, 12, dtype=torch.long)
    attention[1, 8:] = 0
    builder = AtlasBuilder(model, ["logic", "code", "chat"], l_start=3, delta=1e-3, eps_dormant=0.5)
    builder.record("logic", ids_a)
    builder.record("code", ids_b, attention)
    assert count_hooks(model) == 0  # recording hooks are temporary
    atlas = builder.finalize()
    assert atlas.token_count.tolist() == [24, 20, 0] and atlas.has_statistics and atlas.l_start == 3
    assert tuple(atlas.freq.shape) == (3, 8, 16)
    # Every recorded token selects exactly K experts per layer.
    assert torch.allclose(atlas.freq[:2].sum(-1), torch.full((2, 8), 4.0), atol=1e-5)
    assert torch.allclose(atlas.freq[2], atlas.freq[:2].mean(0))  # no data for "chat": neutral
    expected = ExpertAtlas.compute_log_ratio(atlas.freq, 1e-3, torch.tensor([True, True, False]))
    assert torch.allclose(atlas.log_ratio, expected, atol=1e-5) and not bool(atlas.log_ratio[2].any())
    assert torch.equal(atlas.dormant, atlas.freq.max(0).values < 0.5 * 4 / 16)
    assert ((atlas.router_entropy > 0) & (atlas.router_entropy <= math.log(16) + 1e-4)).all()
    assert ((atlas.usage_gini >= 0) & (atlas.usage_gini < 1)).all()
    for layer in range(8):
        order = atlas.usage_order(layer)
        usage = atlas.freq[:, layer].max(0).values
        assert sorted(order) == list(range(16)) and (usage[order][1:] >= usage[order][:-1]).all()
    with pytest.raises(RuntimeError, match="record"):
        AtlasBuilder(model, ["x"]).finalize()


def test_builder_ignores_an_attached_adapter(model):
    ids = make_ids(2, 12, seed=5)
    reference = AtlasBuilder(model, ["logic", "code"], l_start=3)
    reference.record("logic", ids)
    scar = attach(model, domains=["logic", "code"])
    randomize(scar, gates=True, scale=1.0)  # strong masks: routing would change if they were applied
    with scar.session("core=logic"):
        assert not torch.equal(logits_of(model, ids), logits_of(build_model(), ids))
    builder = scar.atlas_builder()
    builder.record("logic", ids)
    assert torch.equal(builder.counts, reference.counts) and builder.l_start == scar.config.l_start
    builder.record("code", make_ids(2, 12, seed=6))
    atlas = builder.finalize()
    scar.set_atlas(atlas)
    assert torch.equal(scar.atlas.freq, atlas.freq) and torch.equal(scar.atlas.log_ratio, atlas.log_ratio)
    assert bool(scar.atlas.delta_mask.any())  # trained masks survive a statistics refresh


def test_redundancy_probe(model):
    builder = AtlasBuilder(model, ["logic"], l_start=3)
    builder.record("logic", make_ids(1, 8))
    matrices = builder.probe_redundancy(make_ids(1, 8), max_tokens=6)
    assert sorted(matrices) == list(range(8)) and tuple(matrices[0].shape) == (16, 16)
    assert torch.allclose(matrices[3].diagonal(), torch.ones(16), atol=1e-4)
    assert (builder.redundancy <= 1.0 + 1e-5).all() and bool(builder.redundancy.any())
    strict = builder.finalize(eps_red=2.5)  # threshold below -1: every expert counts as redundant
    assert strict.dormant.all() and torch.equal(strict.redundancy, builder.redundancy)
    assert count_hooks(model) == 0


def test_atlas_file_round_trip_and_copy(tmp_path):
    atlas = ExpertAtlas(["a", "b"], num_layers=5, num_experts=8, top_k=2, l_start=2)
    generator = torch.Generator().manual_seed(0)
    freq = torch.rand(2, 5, 8, generator=generator)
    atlas.set_statistics(freq, torch.tensor([10, 20]), delta=1e-3, eps_dormant=0.1)
    with torch.no_grad():
        atlas.alpha.normal_(generator=generator)
        atlas.delta_mask.normal_(generator=generator)
    atlas.save_file(tmp_path / "expert_atlas.safetensors")
    loaded = ExpertAtlas.from_file(tmp_path / "expert_atlas.safetensors")
    assert loaded.domains == ["a", "b"] and loaded.top_k == 2 and loaded.l_start == 2
    for key, value in atlas.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value), key
    same = ExpertAtlas(["a", "b"], 5, 8, 2, l_start=2)
    same.copy_from(atlas)
    assert torch.equal(same.alpha, atlas.alpha) and torch.equal(same.freq, atlas.freq)
    shifted = ExpertAtlas(["a", "b"], 5, 8, 2, l_start=3)  # another zone: statistics only
    shifted.copy_from(atlas)
    assert torch.equal(shifted.log_ratio, atlas.log_ratio) and not bool(shifted.alpha.any())
    with pytest.raises(ValueError, match="does not match"):
        ExpertAtlas(["a", "c"], 5, 8, 2, l_start=2).copy_from(atlas)


def test_attach_with_atlas_allocates_least_used_experts(model):
    builder = AtlasBuilder(model, ["logic", "code", "science", "chat", "general"], l_start=3)
    for index, domain in enumerate(builder.domains):
        builder.record(domain, make_ids(2, 16, seed=index))
    atlas = builder.finalize()
    scar = ScarMoE.attach(model, ScarConfig.for_model(model, **ZONE), atlas=atlas)
    assert torch.equal(scar.atlas.freq, atlas.freq) and scar.atlas is not atlas
    for layer in scar.config.fork_layers:
        assert scar.falsifier.expert_index(layer).tolist() == sorted(atlas.usage_order(layer)[:4])
    organ = scar.add_organ("extra", "code", experts_per_layer=2)
    for layer in organ.layer_indices():
        skip = 4 if layer >= 5 else 0
        assert organ.layer(layer).expert_index.tolist() == sorted(atlas.usage_order(layer)[skip : skip + 2])
    with pytest.raises(ValueError, match="does not match"):
        ScarMoE(build_model(), ScarConfig.for_model(model, domains=["a", "b"], **ZONE), atlas=atlas)


def test_organs_added_after_the_statistics_arrive_follow_them(model, tmp_path):
    """An atlas installed after `attach`, or read from a package, ranks the experts of every organ added later."""
    builder = AtlasBuilder(model, ["logic", "code", "science", "chat", "general"], l_start=3)
    for index, domain in enumerate(builder.domains):
        builder.record(domain, make_ids(2, 16, seed=index))
    atlas = builder.finalize()
    fallback = ExpertAllocator(16, 4, seed=0)  # what the adapter uses while it holds no statistics

    def choices(scar, name, order):
        """Expert sets of organ `name`, and what `order` selects among the experts the others left free."""
        organ = scar.organs[name]
        got, expected = [], []
        for layer in organ.layer_indices():
            taken = scar._reserved(layer) - set(organ.layer(layer).expert_index.tolist())
            got.append(organ.layer(layer).expert_index.tolist())
            expected.append(sorted([expert for expert in order(layer) if expert not in taken][:2]))
        return got, expected

    scar = attach(model)
    assert not scar.atlas.has_statistics
    scar.add_organ("blind", "code", experts_per_layer=2)
    got, seeded = choices(scar, "blind", fallback.order)
    assert got == seeded  # no statistics: the seeded permutation
    blind = {key: value.clone() for key, value in scar.organs["blind"].state_dict().items()}

    scar.set_atlas(atlas)
    scar.add_organ("late", "logic", experts_per_layer=2)
    got, least_used = choices(scar, "late", atlas.usage_order)
    assert got == least_used and got != choices(scar, "late", fallback.order)[1]
    for key, value in scar.organs["blind"].state_dict().items():
        assert torch.equal(value, blind[key]), key  # mounted organs keep their experts and weights

    scar.save_pretrained(tmp_path)
    scar.detach()
    loaded = ScarMoE.from_pretrained(model, tmp_path)  # the statistics arrive with the tensors, after construction
    assert loaded.atlas.has_statistics and torch.equal(loaded.atlas.freq, atlas.freq)
    loaded.add_organ("later", "science", experts_per_layer=2)
    got, least_used = choices(loaded, "later", atlas.usage_order)
    assert got == least_used and got != choices(loaded, "later", fallback.order)[1]
    loaded.check_expert_sets()


def test_masks_apply_from_l_start_in_auto_mode_and_everywhere_in_explicit_mode(model, ids):
    scar = attach(model)
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        scar.atlas.delta_mask.copy_(torch.randn(scar.atlas.delta_mask.shape, generator=generator) * 0.3)
        scar.atlas.set_lower_masks(delta=torch.randn(scar.atlas.delta_lower.shape, generator=generator) * 0.3)

    auto = router_biases(model, lambda: model(input_ids=ids))
    probs = torch.softmax(scar.last_outputs.mode_logits, dim=-1).reshape(-1, 5)
    for layer in range(8):
        if layer < scar.config.l_start:
            assert not bool(auto[layer].any()), f"layer {layer} must stay unbiased in auto mode"
        else:
            assert torch.allclose(auto[layer], probs @ scar.atlas.mask(layer), atol=1e-5)

    with scar.session("core=code"):
        explicit = router_biases(model, lambda: model(input_ids=ids))
    for layer in range(8):
        expected = scar.atlas.mask(layer)[1].expand(ids.numel(), 16)
        assert torch.allclose(explicit[layer], expected, atol=1e-5), layer
    with scar.session("core=code", ablate="masks"):
        assert not any(bool(bias.any()) for bias in router_biases(model, lambda: model(input_ids=ids)).values())


def test_mask_bias_is_clamped_to_mask_max(model, ids):
    scar = attach(model, mask_max=1.5)
    with torch.no_grad():
        scar.atlas.delta_mask.fill_(0.0)
        scar.atlas.delta_mask[:, :, :8] = 100.0
        scar.atlas.delta_mask[:, :, 8:12] = -100.0
        scar.atlas.delta_mask[:, :, 12:] = 0.7
    for mode in ("auto", "core=logic"):
        with scar.session(mode):
            biases = router_biases(model, lambda: model(input_ids=ids))
        for layer in range(scar.config.l_start, 8):
            bias = biases[layer]
            assert torch.allclose(bias[:, :8], torch.full_like(bias[:, :8], 1.5), atol=1e-5)
            assert torch.allclose(bias[:, 8:12], torch.full_like(bias[:, 8:12], -1.5), atol=1e-5)
            assert torch.allclose(bias[:, 12:], torch.full_like(bias[:, 12:], 0.7), atol=1e-5)
    assert torch.isfinite(logits_of(model, ids)).all()
    # The clamp is on the effective bias sum_c pi(c) m[c, l], and gradients still reach the unclamped entries.
    scar.train()
    with scar.session("auto", force_relay_mask=False):
        model(input_ids=ids).logits.pow(2).sum().backward()
    grad = scar.atlas.delta_mask.grad
    assert bool(grad[:, :, 12:].any()) and not bool(grad[:, :, :12].any())
