"""ROW_BRAKE_LEGACY C3: the aim organ, a query-only low-rank delta on the sequence mixers of the layers from `l_start` on."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from conftest import (
    attach,
    attach_p2,
    balance_gate,
    build_model,
    cache_tensors,
    logits_of,
    make_ids,
    randomize,
    step_decode,
)
from safetensors.torch import load_file

from scar_moe import ScarConfig, ScarMoE
from scar_moe.backbone import count_hooks, query_projection
from scar_moe.organs import AimLayer

AIMED = [3, 4, 5, 6, 7]  # l_start .. L-1: sparse attention at 3 and 7, Gated DeltaNet at 4, 5, 6
KEY_DIM, HEADS, HEAD_DIM = 32, 4, 32  # tiny backbone: in_proj_qkv -> [32 | 32 | 64], q_proj -> 4 x [32 | 32]


def aim_only(model, scope: str = "all", **overrides):
    """An adapter whose only live component is the aim organ (random `A`, `B`, head gates)."""
    scar = attach_p2(model, aim_rank=4, aim_scope=scope, **overrides)
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in scar.aim.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.3)
    return scar


def projections(model, layer: int) -> dict[str, torch.nn.Module]:
    """Every projection of the sequence mixer of one layer, by name."""
    block = model.model.layers[layer]
    if hasattr(block, "linear_attn"):
        mixer = block.linear_attn
        return {name: getattr(mixer, name) for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")}
    mixer = block.self_attn
    return {
        "q_proj": mixer.q_proj,
        "k_proj": mixer.k_proj,
        "v_proj": mixer.v_proj,
        "index_qk_proj": mixer.indexer.index_qk_proj,
    }


def capture_projections(model, layers=AIMED):
    """Record `(input, output)` of every mixer projection of `layers` (hooks registered now see earlier hooks' work)."""
    seen, handles = {}, []
    for layer in layers:
        for name, module in projections(model, layer).items():
            handles.append(
                module.register_forward_hook(
                    lambda m, args, out, key=(layer, name): seen.__setitem__(key, (args[0].detach(), out.detach()))
                )
            )
    return seen, lambda: [handle.remove() for handle in handles]


def query_mask(layer: int) -> torch.Tensor:
    """Bool mask over the output channels of the query projection of `layer`: True on the query channels."""
    if layer in (3, 7):
        mask = torch.zeros(HEADS, 2 * HEAD_DIM, dtype=torch.bool)
        mask[:, :HEAD_DIM] = True
        return mask.flatten()
    mask = torch.zeros(2 * KEY_DIM + 64, dtype=torch.bool)
    mask[:KEY_DIM] = True
    return mask


# ---------------------------------------------------------------------------------------------- construction
def test_aim_is_off_by_default_and_laid_out_per_mixer(model):
    plain = attach_p2(model)
    assert plain.config.aim_rank == 0 and plain.aim is None and "aim" not in plain.parameters_by_group()
    hooks = count_hooks(model)
    plain.detach()
    cfg = ScarConfig.for_model(model, aim_rank=4)
    assert (cfg.aim_alpha, cfg.aim_scope) == (16.0, "gated")
    for overrides, match in ((dict(aim_scope="some"), "aim_scope"), (dict(aim_rank=-1), "aim_rank"),
                             (dict(aim_alpha=0.0), "aim_alpha")):
        with pytest.raises(ValueError, match=match):
            ScarConfig.for_model(model, **overrides)

    scar = attach_p2(model, aim_rank=4, aim_alpha=8.0)
    assert scar.aim.layer_indices() == AIMED and count_hooks(model) == hooks + len(AIMED)  # one hook per projection
    for layer in AIMED:
        aim, attention = scar.aim.layer(layer), layer in (3, 7)
        assert isinstance(aim, AimLayer) and aim.rank == 4 and aim.scale == 2.0
        assert aim.A.shape == (4, 64) and bool(aim.A.any())
        assert aim.B.shape == ((HEADS * HEAD_DIM if attention else KEY_DIM), 4) and not bool(aim.B.any())  # zero-init
        if attention:  # a learnable gate per head, initialised to 1
            assert torch.equal(aim.head_gate, torch.ones(HEADS)) and aim.head_gate.requires_grad
        else:
            assert aim.head_gate is None
        projection = query_projection(model.model.layers[layer])
        assert projection.kind == ("attention" if attention else "deltanet")
        assert projection.query_dim == aim.B.shape[0] and projection.out_features == projection.module.out_features
    groups = scar.parameters_by_group()
    assert {id(p) for p in groups["aim"]} == {id(p) for p in scar.aim.parameters()}
    assert {id(p) for p in scar.parameters_named("aim.*")} == {id(p) for p in scar.aim.parameters()}
    assert all(p.dtype == torch.float32 for p in scar.aim.parameters())
    scar.detach()
    assert count_hooks(model) == 0


def test_aim_layer_formula_and_weight_delta():
    torch.manual_seed(0)
    for heads, block, head_dim, gated in ((4, 12, 6, True), (1, 20, 5, False)):
        aim = AimLayer(16, num_heads=heads, block=block, head_dim=head_dim, rank=3, alpha=6.0, head_gate=gated)
        with torch.no_grad():
            aim.B.normal_(std=0.5)
            if gated:
                aim.head_gate.copy_(torch.tensor([1.0, 0.0, -2.0, 0.5]))
        x, out = torch.randn(7, 16), torch.randn(7, heads * block)
        delta = 2.0 * (x @ aim.A.T) @ aim.B.T  # (alpha / r) * (x A^T) B^T
        if gated:
            delta = (delta.view(7, heads, head_dim) * aim.head_gate[None, :, None]).reshape(7, -1)
        assert torch.allclose(aim.delta(x), delta, atol=1e-6)
        new = aim.add(out, x).view(7, heads, block)
        old = out.view(7, heads, block)
        assert torch.equal(new[..., head_dim:], old[..., head_dim:])  # non-query channels are copies
        assert torch.allclose(new[..., :head_dim], old[..., :head_dim] + delta.view(7, heads, head_dim), atol=1e-6)
        if gated:
            assert torch.equal(new[:, 1], old[:, 1])  # a closed head gate leaves that head alone
        weight = aim.weight_delta()
        assert weight.shape == (heads * block, 16)
        assert torch.allclose(aim.add(out, x), out + x @ weight.T, atol=1e-5)  # the same update as a weight delta
        assert not bool(weight.view(heads, block, 16)[:, head_dim:].any())
        half = aim.add(out.to(torch.bfloat16), x.to(torch.bfloat16))  # float32 sum, rounded once
        assert half.dtype == torch.bfloat16
        copied = out.to(torch.bfloat16).view(7, heads, block)[..., head_dim:]
        assert torch.equal(half.view(7, heads, block)[..., head_dim:], copied)
    with pytest.raises(ValueError):
        AimLayer(16, 1, 4, 5, 3, 6.0, False)


# ---------------------------------------------------------------------------------------------- channels
@pytest.mark.parametrize("scope", ["all", "gated"])
def test_aim_touches_query_channels_only(model, scope):
    """Key / value channels, the output gate of the attention heads and every other projection stay bit-identical."""
    ids = make_ids(2, 10)
    seen, release = capture_projections(model)
    logits_of(model, ids)
    base = dict(seen)
    release()

    scar = aim_only(model, scope)
    seen, release = capture_projections(model)  # registered after the adapter: sees what the mixers receive
    with scar.session("auto", force_relay_mask=True):
        logits_of(model, ids)
    release()
    for layer in AIMED:
        names = projections(model, layer)
        query_name = "q_proj" if layer in (3, 7) else "in_proj_qkv"
        for name, module in names.items():
            x, out = seen[(layer, name)]
            plain = F.linear(x, module.weight, module.bias)
            if name != query_name:
                assert torch.equal(out, plain), f"layer {layer}: {name} was modified"
                continue
            mask = query_mask(layer)
            assert torch.equal(out[..., ~mask], plain[..., ~mask]), f"layer {layer}: non-query channels of {name}"
            assert (out[..., mask] - plain[..., mask]).abs().max() > 1e-3, f"layer {layer}: the query did not move"
            expected = plain + x @ scar.aim.layer(layer).weight_delta().T
            assert torch.allclose(out, expected, atol=1e-5)
    # At the first aimed layer the mixer input is still the base model's: compare with the base run directly.
    for name in projections(model, 3):
        x, out = seen[(3, name)]
        base_x, base_out = base[(3, name)]
        assert torch.equal(x, base_x)
        if name == "q_proj":
            mask = query_mask(3)
            assert torch.equal(out[..., ~mask], base_out[..., ~mask]) and not torch.equal(out, base_out)
        else:
            assert torch.equal(out, base_out)
    # A head whose gate is closed keeps its query bit for bit.
    with torch.no_grad():
        scar.aim.layer(3).head_gate[2] = 0.0
    seen, release = capture_projections(model, [3])
    with scar.session("auto", force_relay_mask=True):
        logits_of(model, ids)
    release()
    out = seen[(3, "q_proj")][1].view(2, 10, HEADS, 2 * HEAD_DIM)
    reference = base[(3, "q_proj")][1].view(2, 10, HEADS, 2 * HEAD_DIM)
    assert torch.equal(out[:, :, 2], reference[:, :, 2]) and not torch.equal(out[:, :, 1], reference[:, :, 1])


def test_gated_aim_leaves_unrelayed_rows_bit_identical(model):
    ids = make_ids(2, 10)
    base = logits_of(model, ids)
    seen, release = capture_projections(model)
    logits_of(model, ids)
    base_seen = dict(seen)
    release()
    scar = aim_only(model, "gated")
    mask = torch.zeros(ids.shape, dtype=torch.bool)
    mask[0, [6, 8]] = True  # two rows of the first sequence; the second sequence is not relayed at all
    rows = mask.flatten()

    seen, release = capture_projections(model)
    with scar.session("auto", force_relay_mask=mask):
        out = logits_of(model, ids)
    release()
    assert torch.equal(scar.last_telemetry.gated, mask)
    # Hook level: on un-relayed rows the projection output is passed on untouched, at every aimed layer ...
    for layer in AIMED:
        name = "q_proj" if layer in (3, 7) else "in_proj_qkv"
        module = projections(model, layer)[name]
        x, got = seen[(layer, name)]
        plain = F.linear(x, module.weight, module.bias)
        flat, flat_plain = got.reshape(20, -1), plain.reshape(20, -1)
        assert torch.equal(flat[~rows], flat_plain[~rows]), f"layer {layer}: un-relayed rows were modified"
        channels = query_mask(layer)
        assert torch.equal(flat[rows][:, ~channels], flat_plain[rows][:, ~channels])
        assert (flat[rows][:, channels] - flat_plain[rows][:, channels]).abs().max() > 1e-3
    # ... and at the first one, where the inputs are the base model's, they are the base model's output.
    first, base_first = seen[(3, "q_proj")][1].reshape(20, -1), base_seen[(3, "q_proj")][1].reshape(20, -1)
    assert torch.equal(first[~rows], base_first[~rows]) and not torch.equal(first[rows], base_first[rows])
    # Output level: the sequence without relayed rows and the tokens before the first relayed row are the base
    # model's, bit for bit; from the first relayed row on the sequence legitimately changes.
    assert torch.equal(out[1], base[1])
    assert torch.equal(out[0, :6], base[0, :6])
    assert (out[0, 6:] - base[0, 6:]).abs().max() > 1e-4
    # Nothing relayed, nothing aimed.
    with scar.session("auto", force_relay_mask=False):
        assert torch.equal(logits_of(model, ids), base)
    # scope "all" re-aims every row, relayed or not.
    scar.config.aim_scope = "all"
    with scar.session("auto", force_relay_mask=False):
        everywhere = logits_of(model, ids)
    assert (everywhere[1] - base[1]).abs().max() > 1e-4


def test_aim_respects_modes_and_ablation(model, ids):
    base = logits_of(model, ids)
    scar = aim_only(model, "all")
    with scar.session("auto"):
        aimed = logits_of(model, ids)
    assert not torch.equal(aimed, base)
    for kwargs in (dict(mode="off"), dict(mode="fast"), dict(mode="auto", ablate="aim")):
        with scar.session(**kwargs):
            assert torch.equal(logits_of(model, ids), base), kwargs
    scar.detach()
    assert torch.equal(logits_of(model, ids), base)


# ---------------------------------------------------------------------------------------------- export
def test_export_aim_deltas_reproduces_scope_all_as_merged_weights(model):
    ids = make_ids(2, 10)
    base = logits_of(model, ids)
    scar = aim_only(model, "all")
    hooked = logits_of(model, ids)
    hooked_steps, _ = step_decode(model, ids)
    deltas = scar.export_aim_deltas()
    weights = dict(model.named_parameters())
    assert sorted(deltas) == sorted(
        [f"model.layers.{layer}.self_attn.q_proj.weight" for layer in (3, 7)]
        + [f"model.layers.{layer}.linear_attn.in_proj_qkv.weight" for layer in (4, 5, 6)]
    )
    for name, delta in deltas.items():
        layer = int(name.split(".")[2])
        assert delta.shape == weights[name].shape and delta.dtype == torch.float32 and not delta.requires_grad
        mask = query_mask(layer)
        assert not bool(delta[~mask].any()) and bool(delta[mask].any())  # the query rows, nothing else
    assert sorted(scar.export_aim_deltas(layers=[4, 7])) == [
        "model.layers.4.linear_attn.in_proj_qkv.weight", "model.layers.7.self_attn.q_proj.weight"
    ]
    with pytest.raises(KeyError, match="no aim layer"):
        scar.export_aim_deltas(layers=[2])

    twin = build_model()  # a copy of the base weights, merged offline, no adapter attached
    merged = dict(twin.named_parameters())
    with torch.no_grad():
        for name, delta in deltas.items():
            merged[name].add_(delta)
    assert (hooked - base).abs().max() > 1e-2
    assert (logits_of(twin, ids) - hooked).abs().max() <= 1e-5
    assert (step_decode(twin, ids)[0] - hooked_steps).abs().max() <= 1e-5
    scar.detach()
    assert attach_p2(model).export_aim_deltas() == {}  # no aim organ, nothing to merge


# ---------------------------------------------------------------------------------------------- invariants
@pytest.mark.parametrize("scope", ["gated", "all"])
def test_i2_i3_with_the_aim_organ(scope):
    model = build_model(num_experts=32)
    ids = make_ids(2, 12)
    base = logits_of(model, ids)
    scar = attach_p2(model, aim_rank=4, aim_scope=scope, relay_organ_experts=4)
    randomize(scar, gates=False)  # A and the head gates random, B = 0
    for mode in ("auto", "strict_causal", "core=code"):
        with scar.session(mode, force_relay_mask=True), torch.no_grad():
            assert torch.equal(model(input_ids=ids).logits, base)  # I2
    with scar.session("auto", force_relay_mask=True), torch.enable_grad():
        assert torch.equal(model(input_ids=ids).logits.detach(), base)  # also when the zero delta is in the graph

    randomize(scar, gates=True)  # random aim parameters, live relay
    gate = balance_gate(scar, model, ids)
    assert gate.any() and (~gate).any()
    full = logits_of(model, ids)
    assert torch.equal(scar.last_telemetry.gated, gate)
    stepped, stepped_cache = step_decode(model, ids)
    assert (full - stepped).abs().max() <= 1e-5  # I3: full forward == token-by-token cached decoding
    with scar.session("auto", ablate="aim"):
        assert (logits_of(model, ids) - full).abs().max() > 1e-4  # the aim is part of what was compared
    with torch.no_grad():  # prefix through the cache, the rest in one chunk
        prefix = model(input_ids=ids[:, :5], use_cache=True)
        rest = model(input_ids=ids[:, 5:], cache=prefix.cache, use_cache=True)
    assert (torch.cat([prefix.logits, rest.logits], dim=1) - full).abs().max() <= 1e-5
    # The DeltaNet conv state caches the pre-convolution values, aim delta included: both paths agree on it.
    with torch.no_grad():
        full_cache = model(input_ids=ids, use_cache=True).cache
    compared = 0
    for layer, (whole, steps) in enumerate(zip(cache_tensors(full_cache), cache_tensors(stepped_cache))):
        assert len(whole) == len(steps)
        for a, b in zip(whole, steps):
            if a.is_floating_point() and a.shape == b.shape:
                compared += 1
                assert (a - b).abs().max() <= 1e-5, f"cache of layer {layer} differs between the two paths"
    assert compared >= 8


def test_cache_with_the_aim_organ_never_grows_and_is_untouched_below_the_zone(model):
    ids = make_ids(2, 10)
    with torch.no_grad():
        base = cache_tensors(model(input_ids=ids, use_cache=True).cache)
    scar = aim_only(model, "gated")
    with scar.session("auto", force_relay_mask=True), torch.no_grad():
        aimed = cache_tensors(model(input_ids=ids, use_cache=True).cache)
        _, stepped = step_decode(model, ids)
    shapes = [[t.shape for t in layer] for layer in base]
    assert [[t.shape for t in layer] for layer in aimed] == shapes  # no growth
    assert [[t.shape for t in layer] for layer in cache_tensors(stepped)] == shapes
    for layer in range(3):
        assert all(torch.equal(a, b) for a, b in zip(aimed[layer], base[layer])), f"trunk layer {layer} changed"
    assert any(not torch.equal(a, b) for a, b in zip(aimed[4], base[4]))  # the re-aimed layers legitimately differ


def test_aim_reaches_the_deltanet_cache_through_the_query_channels_only(model):
    """First aimed layer = a Gated DeltaNet: its conv state changes in the query channels alone (the cache holds
    the pre-convolution values) and its recurrent state, written from key / value / gates, not at all."""
    ids = make_ids(2, 10)
    with torch.no_grad():
        base = model(input_ids=ids, use_cache=True).cache
    scar = aim_only(model, "all", l_start=4, l_fork=5, l_end=6)
    assert scar.aim.layer_indices() == [4, 5, 6, 7] and scar.aim.layer(4).head_gate is None
    with torch.no_grad():
        aimed = model(input_ids=ids, use_cache=True).cache
    conv, base_conv = aimed.layers[4].conv_states[0], base.layers[4].conv_states[0]
    assert conv.shape == base_conv.shape == (2, 2 * KEY_DIM + 64, 4)
    assert torch.equal(conv[:, KEY_DIM:], base_conv[:, KEY_DIM:])  # key and value channels: bit-identical
    assert (conv[:, :KEY_DIM] - base_conv[:, :KEY_DIM]).abs().max() > 1e-3  # the query channels carry the delta
    assert torch.equal(aimed.layers[4].recurrent_states[0], base.layers[4].recurrent_states[0])
    assert not torch.equal(aimed.layers[5].recurrent_states[0], base.layers[5].recurrent_states[0])  # downstream
    for mine, plain in zip(cache_tensors(aimed)[:4], cache_tensors(base)[:4]):  # nothing below the aim moved
        assert mine and all(torch.equal(a, b) for a, b in zip(mine, plain))
    stepped, _ = step_decode(model, ids)
    with torch.no_grad():
        assert (model(input_ids=ids).logits - stepped).abs().max() <= 1e-5


def test_generate_with_the_aim_organ_matches_greedy_full_forwards(model):
    prompt = make_ids(1, 5, seed=4)
    base = model.generate(prompt, max_new_tokens=8, do_sample=False)
    scar = attach_p2(model, aim_rank=4)
    randomize(scar, gates=True, scale=0.3)
    with scar.session("auto", force_relay_mask=True):
        generated = model.generate(prompt, max_new_tokens=8, do_sample=False)
        sequence, margins = prompt, []
        for _ in range(8):
            last = logits_of(model, sequence, use_cache=False)[:, -1]
            top = last.topk(2).values[0]
            margins.append(float(top[0] - top[1]))
            sequence = torch.cat([sequence, last.argmax(-1, keepdim=True)], dim=1)
            if int(sequence[0, -1]) == model.config.eos_token_id:
                break
    assert min(margins) > 1e-4, "greedy choice too close to a tie for a meaningful comparison"
    assert torch.equal(generated, sequence) and not torch.equal(generated, base)
    with scar.session("auto", force_relay_mask=True, ablate="aim"):
        assert not torch.equal(model.generate(prompt, max_new_tokens=8, do_sample=False), generated)


# ---------------------------------------------------------------------------------------------- training
def test_aim_gradients_and_nothing_trainable_below_l_start(model):
    ids = make_ids(2, 10)
    scar = attach_p2(model, aim_rank=4)
    scar.train()
    seen = {}
    handles = [
        layer.register_forward_hook(lambda m, a, out, index=index: seen.__setitem__(index, out.requires_grad))
        for index, layer in enumerate(model.model.layers)
    ]

    def backward():
        scar.zero_grad()
        with scar.session("auto", force_relay_mask=True):
            model(input_ids=ids, labels=ids).loss.backward()

    backward()  # B = 0: only B receives gradient, and it does so although the commit gain is still zero
    assert [seen[index] for index in range(8)] == [False, False, False, True, True, True, True, True]
    for layer in AIMED:
        aim = scar.aim.layer(layer)
        assert bool(aim.B.grad.any()), f"aim layer {layer}: B received no gradient"
        assert not bool(aim.A.grad.any())
    assert scar.rho.grad is not None and all(p.grad is None for p in model.parameters())
    randomize(scar, gates=True)
    backward()
    for name, parameter in scar.aim.named_parameters():
        assert parameter.grad is not None and bool(parameter.grad.any()), name
    assert all(p.grad is None for p in model.parameters())
    for handle in handles:
        handle.remove()

    # A gated aim only learns from the rows that were relayed.
    scar.zero_grad()
    with scar.session("auto", force_relay_mask=False):
        model(input_ids=ids, labels=ids).loss.backward()
    assert all(p.grad is None or not bool(p.grad.any()) for p in scar.aim.parameters())


def test_aim_on_a_bfloat16_backbone_and_in_the_coupled_role(ids):
    model = build_model().to(torch.bfloat16)
    base = logits_of(model, ids)
    scar = attach(model, aim_rank=4, aim_scope="all")
    assert scar.config.falsifier_role == "coupled"
    randomize(scar, gates=False)
    with scar.session("auto", force_relay_mask=True):
        assert torch.equal(logits_of(model, ids), base)  # identity is exact in bf16 as well
    randomize(scar, gates=True)
    with scar.session("auto", force_relay_mask=True):
        out = logits_of(model, ids)
    assert out.dtype == torch.bfloat16 and torch.isfinite(out.float()).all() and not torch.equal(out, base)
    scar.train()
    with scar.session("auto", force_relay_mask=True):
        model(input_ids=ids).logits.float().pow(2).mean().backward()
    grad = scar.aim.layer(4).B.grad
    assert grad is not None and grad.dtype == torch.float32 and bool(grad.any())
    assert all(p.grad is None and p.dtype == torch.bfloat16 for p in model.parameters())


def test_a_mixer_that_bypasses_the_projection_hooks_is_reported(model, ids):
    scar = aim_only(model, "all")
    projection = model.model.layers[5].linear_attn.in_proj_qkv
    saved = dict(projection._forward_hooks)
    projection._forward_hooks.clear()  # what a replaced mixer forward amounts to: the module hook never fires
    with scar.session("auto"), pytest.raises(RuntimeError, match=r"no query projection at layers \[5\]"):
        logits_of(model, ids)
    assert scar._state is None
    with scar.session("auto", ablate="aim"):
        logits_of(model, ids)  # with the aim switched off nothing is expected of the hooks
    projection._forward_hooks.update(saved)
    with scar.session("auto"):
        logits_of(model, ids)


# ---------------------------------------------------------------------------------------------- package I/O
def test_aim_round_trips_in_its_own_file(model, tmp_path):
    ids = make_ids(2, 10)
    scar = aim_only(model, "gated")
    randomize(scar, gates=True)
    with scar.session("strict_causal"):
        reference = logits_of(model, ids)
    state = {key: value.clone() for key, value in scar.state_dict().items()}
    scar.save_pretrained(tmp_path)
    files = sorted(p.name for p in tmp_path.iterdir() if p.is_file())
    assert "organ_aim.safetensors" in files and "organ_relay.safetensors" not in files
    stored = load_file(tmp_path / "organ_aim.safetensors")
    assert set(stored) == {key for key in state if key.startswith("aim.")}
    assert {"aim.layers.3.A", "aim.layers.3.B", "aim.layers.3.head_gate", "aim.layers.4.B"} <= set(stored)
    assert "aim.layers.4.head_gate" not in stored
    scar.detach()
    loaded = ScarMoE.from_pretrained(model, tmp_path)
    assert loaded.config == scar.config and loaded.config.aim_rank == 4
    assert all(torch.equal(value, state[key]) for key, value in loaded.state_dict().items())
    with loaded.session("strict_causal"):
        assert torch.equal(logits_of(model, ids), reference)
    loaded.detach()
    (tmp_path / "organ_aim.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="aim_rank=4"):
        ScarMoE.from_pretrained(model, tmp_path)
