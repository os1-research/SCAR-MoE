"""PlainLoRA: target discovery, identity at init, gradients, parameter matching, persistence, merged weights."""

from __future__ import annotations

import copy
import json
import sys

import pytest
import torch
import torch.nn.functional as F
from conftest import build_model, logits_of, make_ids
from torch import nn

from scar_moe.eval import lora as lora_module
from scar_moe.eval.lora import CONFIG_NAME, TARGETS, WEIGHTS_NAME, PlainLoRA, find_decoder
from scar_moe.eval.system import HFSystem
from scar_moe.eval.toy import ToyTokenizer


def count_hooks(module: nn.Module) -> int:
    return sum(len(sub._forward_hooks) + len(sub._forward_pre_hooks) for sub in module.modules())


def randomize(lora: PlainLoRA, seed: int = 0, scale: float = 0.05) -> None:
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in lora.B.values():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * scale)


@pytest.fixture
def ids():
    return make_ids(batch=2, length=12)


# ---------------------------------------------------------------------------------------------- discovery
def test_default_targets_are_the_linear_projections_of_the_upper_layers(model):
    lora = PlainLoRA(model, rank=4)
    # tiny backbone: 8 layers, [deltanet, deltanet, deltanet, attention] * 2; the default is the upper half
    assert lora.layers == [4, 5, 6, 7] and lora.rank == 4 and lora.alpha == 8.0 and lora.scale == 2.0
    expected = []
    for index in (4, 5, 6):
        expected += [f"layers.{index}.linear_attn.{name}" for name in ("in_proj_qkv", "in_proj_z", "out_proj")]
        expected += [f"layers.{index}.mlp.shared_expert.{name}" for name in ("gate_proj", "up_proj", "down_proj")]
    expected += [f"layers.7.self_attn.{name}" for name in ("q_proj", "k_proj", "v_proj", "o_proj")]
    expected += [f"layers.7.mlp.shared_expert.{name}" for name in ("gate_proj", "up_proj", "down_proj")]
    assert lora.module_names == expected and len(expected) == 25
    for name in lora.module_names:
        linear = model.get_submodule(lora.full_name(name))
        assert isinstance(linear, nn.Linear) and lora.full_name(name) == "model." + name
        a, b = lora.A[name.replace(".", "__")], lora.B[name.replace(".", "__")]
        assert a.shape == (4, linear.in_features) and b.shape == (linear.out_features, 4)
        assert a.dtype == b.dtype == torch.float32 and a.requires_grad and b.requires_grad
        assert not bool(b.any()) and bool(a.any())
    # the backbone is not a sub-module of the adapter: only the factors are parameters
    assert len(list(lora.parameters())) == 50 and all("lora" not in name for name, _ in model.named_parameters())
    assert lora.model is model and set(lora.state_dict()) == {
        f"{side}.{name.replace('.', '__')}" for name in expected for side in "AB"
    }
    assert "rank=4" in repr(lora) and "modules=25" in repr(lora)
    assert count_hooks(model) == 0 and not lora.is_attached


def test_layers_and_targets_select_modules(model):
    attention = PlainLoRA(model, rank=2, layers=range(8), targets=("attn",))
    assert attention.module_names == [
        f"layers.{index}.self_attn.{name}" for index in (3, 7) for name in ("q_proj", "k_proj", "v_proj", "o_proj")
    ]
    recurrent = PlainLoRA(model, rank=2, layers=[1, 0], targets=["deltanet"])
    assert (
        recurrent.layers == [0, 1]
        and len(recurrent.module_names) == 6
        and all("linear_attn" in name for name in recurrent.module_names)
    )
    shared = PlainLoRA(model, rank=2, layers=[7], targets=("shared_expert",))
    assert shared.module_names == [
        f"layers.7.mlp.shared_expert.{name}" for name in ("gate_proj", "up_proj", "down_proj")
    ]
    assert set(TARGETS) == {"attn", "deltanet", "shared_expert"}
    with pytest.raises(ValueError, match="unknown LoRA targets"):
        PlainLoRA(model, rank=2, targets=("experts",))
    with pytest.raises(ValueError, match="outside"):
        PlainLoRA(model, rank=2, layers=[8])
    with pytest.raises(ValueError, match=r"no nn\.Linear"):
        PlainLoRA(model, rank=2, layers=[0], targets=("attn",))  # layer 0 is a DeltaNet layer
    with pytest.raises(ValueError, match="at least 1"):
        PlainLoRA(model, rank=0)
    # the decoder itself and wrappers around the model are accepted too
    assert (
        PlainLoRA(model.model, rank=2).full_name("layers.4.mlp.shared_expert.up_proj")
        == "layers.4.mlp.shared_expert.up_proj"
    )
    wrapper = nn.ModuleDict({"inner": nn.ModuleDict({"lm": model})})
    assert (
        PlainLoRA(wrapper, rank=2).full_name("layers.7.self_attn.q_proj") == "inner.lm.model.layers.7.self_attn.q_proj"
    )


def test_decoder_is_found_without_the_adapter_runtime(model, monkeypatch):
    with_runtime = find_decoder(model)
    monkeypatch.setitem(sys.modules, "scar_moe.backbone", None)  # `from ..backbone import ...` now fails
    assert find_decoder(model) is with_runtime is model.model
    assert PlainLoRA(model, rank=2).module_names == PlainLoRA(model.model, rank=2).module_names
    with pytest.raises(TypeError, match="text decoder"):
        find_decoder(nn.Linear(2, 2))
    with pytest.raises(TypeError, match="found 2"):
        find_decoder(nn.ModuleList([model, build_model()]))
    with pytest.raises(TypeError):
        find_decoder("not a module")


# ---------------------------------------------------------------------------------------------- size matching
def test_target_params_picks_the_closest_rank(model):
    per_rank = PlainLoRA(model, rank=1).num_parameters
    assert per_rank == sum(
        linear.in_features + linear.out_features
        for linear in (model.get_submodule(f"model.{name}") for name in PlainLoRA(model, rank=1).module_names)
    )
    assert PlainLoRA(model, rank=6).num_parameters == 6 * per_rank
    for target, rank in [
        (per_rank * 7, 7),
        (per_rank * 7 + per_rank // 2 - 1, 7),
        (per_rank * 7 + per_rank // 2 + 1, 8),
        (1, 1),
        (per_rank // 3, 1),
        (per_rank * 20 - 3, 20),
    ]:
        lora = PlainLoRA(model, target_params=target)
        assert lora.rank == rank == PlainLoRA.match_params(model, target)
        assert abs(lora.num_parameters - target) <= min(
            abs((rank - 1) * per_rank - target) if rank > 1 else float("inf"), abs((rank + 1) * per_rank - target)
        )
    assert (
        PlainLoRA.match_params(model, 5000, layers=[7], targets=("attn",))
        == PlainLoRA(model, target_params=5000, layers=[7], targets=("attn",)).rank
    )
    assert PlainLoRA(model).rank == 8  # neither given: the default rank
    with pytest.raises(ValueError, match="not both"):
        PlainLoRA(model, rank=4, target_params=1000)
    with pytest.raises(ValueError, match="positive"):
        PlainLoRA(model, target_params=0)


# ---------------------------------------------------------------------------------------------- identity and effect
def test_fresh_lora_is_an_exact_identity_and_leaves_no_hooks(model, ids):
    base = logits_of(model, ids)
    lora = PlainLoRA(model, rank=4)
    with lora.active() as active:
        assert active is lora and lora.is_attached and count_hooks(model) == 25
        assert torch.equal(logits_of(model, ids), base)
        with torch.no_grad():
            generated = model.generate(input_ids=ids, max_new_tokens=6, do_sample=False, pad_token_id=0)
    assert count_hooks(model) == 0 and not lora.is_attached
    with torch.no_grad():
        assert torch.equal(model.generate(input_ids=ids, max_new_tokens=6, do_sample=False, pad_token_id=0), generated)
    assert torch.equal(logits_of(model, ids), base)


def test_trained_lora_changes_the_model_only_while_active(model, ids):
    base = logits_of(model, ids)
    lora = PlainLoRA(model, rank=4)
    randomize(lora)
    assert torch.equal(logits_of(model, ids), base)  # not attached yet
    with lora.active():
        changed = logits_of(model, ids)
        with lora.active():  # nesting keeps a single set of hooks
            assert count_hooks(model) == 25 and torch.equal(logits_of(model, ids), changed)
        assert lora.is_attached and torch.equal(logits_of(model, ids), changed)
    assert not torch.equal(changed, base) and torch.equal(logits_of(model, ids), base) and count_hooks(model) == 0
    lora.attach()
    assert torch.equal(logits_of(model, ids), changed)
    lora.detach()
    lora.detach()  # idempotent
    assert torch.equal(logits_of(model, ids), base)
    # an exception inside the block still removes the hooks
    with pytest.raises(RuntimeError, match="boom"), lora.active():
        raise RuntimeError("boom")
    assert count_hooks(model) == 0 and all(parameter.requires_grad for parameter in model.parameters())


def test_every_target_module_is_reached(model, ids):
    base = logits_of(model, ids)
    lora = PlainLoRA(model, rank=2)
    for name in lora.module_names:
        key = name.replace(".", "__")
        with torch.no_grad():
            lora.B[key].fill_(0.05)
        with lora.active():
            assert not torch.equal(logits_of(model, ids), base), name
        with torch.no_grad():
            lora.B[key].zero_()
    with lora.active():
        assert torch.equal(logits_of(model, ids), base)


# ---------------------------------------------------------------------------------------------- gradients
def test_gradient_reaches_only_the_lora_parameters(model, ids):
    lora = PlainLoRA(model, rank=4)
    assert all(parameter.requires_grad for parameter in model.parameters())
    with lora.active():
        assert not any(parameter.requires_grad for parameter in model.parameters())  # backbone frozen while active
        loss = F.cross_entropy(model(input_ids=ids).logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten())
        loss.backward()
    assert all(parameter.requires_grad for parameter in model.parameters())  # and restored afterwards
    assert all(parameter.grad is None for parameter in model.parameters())
    # with B = 0 the gradient of A vanishes and B gets all of it
    assert all(parameter.grad is not None and bool(parameter.grad.any()) for parameter in lora.B.values())
    assert all(parameter.grad is not None and not bool(parameter.grad.any()) for parameter in lora.A.values())
    randomize(lora)
    lora.zero_grad()
    with lora.active():
        F.cross_entropy(model(input_ids=ids).logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten()).backward()
    assert all(bool(parameter.grad.any()) for parameter in lora.parameters())
    assert all(parameter.grad is None for parameter in model.parameters())


def test_a_few_optimizer_steps_lower_the_loss_and_respect_frozen_flags(model, ids):
    for parameter in model.model.embed_tokens.parameters():
        parameter.requires_grad_(False)  # a flag the user set must survive attach / detach
    lora = PlainLoRA(model, rank=4)
    optimizer = torch.optim.SGD(lora.parameters(), lr=0.5)
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    losses = []
    for _ in range(4):
        with lora.active():
            loss = F.cross_entropy(model(input_ids=ids).logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
    assert all(
        torch.equal(parameter, before[name]) for name, parameter in model.named_parameters()
    )  # backbone untouched
    assert not model.model.embed_tokens.weight.requires_grad and model.lm_head.weight.requires_grad


def test_factors_stay_float32_on_a_half_precision_model(ids):
    model = build_model().to(torch.bfloat16)
    lora = PlainLoRA(model, rank=4)
    assert all(parameter.dtype == torch.float32 for parameter in lora.parameters())
    try:
        base = logits_of(model, ids)
        with lora.active():
            same = logits_of(model, ids)
        randomize(lora, scale=0.5)
        with lora.active():
            changed = logits_of(model, ids)
    except (RuntimeError, NotImplementedError) as error:
        pytest.skip(f"bfloat16 is not runnable on this CPU build: {error}")
    assert base.dtype == changed.dtype == torch.bfloat16 and torch.equal(same, base) and not torch.equal(changed, base)
    assert all(parameter.dtype == torch.float32 for parameter in lora.parameters())


# ---------------------------------------------------------------------------------------------- persistence
def test_save_and_load_reproduce_the_outputs(model, ids, tmp_path):
    lora = PlainLoRA(model, rank=3, layers=[5, 6, 7], targets=("attn", "shared_expert"), alpha=4.5, seed=11)
    randomize(lora, seed=5)
    with lora.active():
        expected = logits_of(model, ids)
    directory = lora.save(tmp_path / "plain")
    assert (
        sorted(path.name for path in directory.iterdir())
        == [CONFIG_NAME, WEIGHTS_NAME]
        == ["plain_lora.json", "plain_lora.safetensors"]
    )
    config = json.loads((directory / CONFIG_NAME).read_text())
    assert (config["rank"], config["alpha"], config["layers"], config["targets"], config["seed"]) == (
        3,
        4.5,
        [5, 6, 7],
        ["attn", "shared_expert"],
        11,
    )
    assert (
        config["modules"] == lora.module_names
        and config["num_parameters"] == lora.num_parameters
        and config["kind"] == "plain_lora"
    )
    other = build_model()  # same weights (seeded), another instance
    loaded = PlainLoRA.load(other, directory)
    assert not loaded.is_attached and (loaded.rank, loaded.alpha, loaded.layers, loaded.targets) == (
        3,
        4.5,
        [5, 6, 7],
        ("attn", "shared_expert"),
    )
    assert all(torch.equal(loaded.state_dict()[key], value) for key, value in lora.state_dict().items())
    with loaded.active():
        assert torch.equal(logits_of(other, ids), expected)
    assert not torch.equal(logits_of(other, ids), expected)
    # saving twice into the same directory overwrites cleanly
    lora.save(directory)
    assert torch.equal(
        PlainLoRA.load(model, directory).A["layers__7__self_attn__q_proj"], lora.A["layers__7__self_attn__q_proj"]
    )


def test_load_rejects_a_different_backbone_or_a_damaged_package(model, tmp_path):
    from safetensors.torch import load_file, save_file

    lora = PlainLoRA(model, rank=2, layers=[6, 7])
    directory = lora.save(tmp_path / "plain")
    with pytest.raises(ValueError, match="outside"):
        PlainLoRA.load(
            build_model(
                num_hidden_layers=4,
                layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            ),
            directory,
        )
    wider = build_model(shared_expert_intermediate_size=48)
    with pytest.raises(ValueError, match="saved shape"):
        PlainLoRA.load(wider, directory)
    tensors = load_file(str(directory / WEIGHTS_NAME))
    tensors.pop(next(iter(tensors)))
    save_file(tensors, str(directory / WEIGHTS_NAME))
    with pytest.raises(ValueError, match="exactly the tensors"):
        PlainLoRA.load(model, directory)
    config = json.loads((directory / CONFIG_NAME).read_text())
    (directory / CONFIG_NAME).write_text(json.dumps({**config, "kind": "something else"}))
    with pytest.raises(ValueError, match="plain LoRA"):
        PlainLoRA.load(model, directory)


# ---------------------------------------------------------------------------------------------- merged weights
def test_merge_deltas_are_the_exact_weight_updates(model, ids):
    lora = PlainLoRA(model, rank=4)
    randomize(lora, seed=2)
    deltas = lora.merge_deltas()
    assert list(deltas) == ["model." + name for name in lora.module_names]
    generator = torch.Generator().manual_seed(0)
    for name, delta in deltas.items():
        linear = model.get_submodule(name)
        key = name.removeprefix("model.").replace(".", "__")
        assert delta.shape == linear.weight.shape and delta.dtype == torch.float32 and not delta.requires_grad
        assert torch.equal(delta, (lora.B[key] @ lora.A[key]).detach() * lora.scale)
        x = torch.randn(3, 5, linear.in_features, generator=generator)
        with lora.active(), torch.no_grad():
            hooked = linear(x)
        assert torch.allclose(hooked, F.linear(x, linear.weight + delta), atol=1e-5, rtol=1e-5)
    with lora.active():
        expected = logits_of(model, ids)
    merged = copy.deepcopy(model)
    with torch.no_grad():
        for name, delta in deltas.items():
            merged.get_submodule(name).weight.add_(delta)
    assert torch.allclose(logits_of(merged, ids), expected, atol=2e-4, rtol=1e-4)
    assert not torch.allclose(logits_of(model, ids), expected, atol=1e-3)
    assert all(not bool(delta.any()) for delta in PlainLoRA(model, rank=4).merge_deltas().values())  # zero at init


# ---------------------------------------------------------------------------------------------- as a system
def test_lora_runs_as_a_system_through_hfsystem(model):
    tok = ToyTokenizer()
    lora = PlainLoRA(model, rank=4)
    base = HFSystem(model, tok, name="base", eos_token_id=[511])
    tuned = HFSystem(model, tok, activate=lora.active, name="plain_lora", eos_token_id=[511])
    prompts = [make_ids(1, length, seed=length).tolist()[0] for length in (9, 14, 20, 6)]
    choices = [[[40, 41], [42]] for _ in prompts]
    assert tuned.generate(prompts, 10) == base.generate(prompts, 10)  # identity at init, also through generate
    assert tuned.choice_logprobs(prompts, choices) == base.choice_logprobs(prompts, choices)
    randomize(lora, scale=0.5)
    assert tuned.generate(prompts, 10) != base.generate(prompts, 10)
    assert tuned.choice_logprobs(prompts, choices) != base.choice_logprobs(prompts, choices)
    # batched generation with the hooks active equals one prompt at a time
    assert tuned.generate(prompts, 10) == HFSystem(
        model, tok, activate=lora.active, max_batch=1, eos_token_id=[511]
    ).generate(prompts, 10)
    assert count_hooks(model) == 0 and base.generate(prompts[:1], 4) == HFSystem(
        model, tok, eos_token_id=[511]
    ).generate(prompts[:1], 4)


def test_module_exports():
    assert set(lora_module.__all__) <= set(dir(lora_module))
