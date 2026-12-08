"""The non-negotiable invariants I1-I4 , `generate()` and gradient flow (A5, A9)."""

from __future__ import annotations

import pytest
import torch
from conftest import (
    attach,
    balance_gate,
    build_model,
    cache_tensors,
    logits_of,
    make_ids,
    randomize,
    step_decode,
    zero_init_names,
)

from scar_moe import ScarMoE
from scar_moe.backbone import count_hooks

MODES = ["auto", "core=logic", "core=chat", "strict_causal"]


def with_organs(model):
    scar = attach(model)
    scar.add_organ("logic_plus", "logic")
    scar.add_organ("coder", "code", experts_per_layer=3, layers=[4, 6, 7])
    return scar


# ---------------------------------------------------------------------------------------------- I1
def test_i1_frozen_backbone_and_exact_detach(model32, ids):
    model = model32
    base = logits_of(model, ids)
    model.lm_head.weight.requires_grad_(False)  # a pre-existing flag that must be restored as it was
    flags = {name: p.requires_grad for name, p in model.named_parameters()}
    identity = {name: id(p) for name, p in model.named_parameters()}
    weights = {name: value.clone() for name, value in model.state_dict().items()}

    scar = with_organs(model)
    assert all(not p.requires_grad for p in model.parameters())
    assert {id(p) for p in scar.parameters()}.isdisjoint(id(p) for p in model.parameters())
    assert set(model.state_dict()) == set(weights)  # nothing was registered on the backbone
    assert all(module is not model and module is not model.model for module in scar.modules())

    randomize(scar, gates=True)
    scar.train()
    optimizer = torch.optim.SGD(scar.parameters(), lr=0.05)
    for _ in range(2):
        with scar.session("auto", force_relay_mask=True):
            loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    assert all(p.grad is None for p in model.parameters())
    assert {name: id(p) for name, p in model.named_parameters()} == identity  # no re-registration
    for name, value in model.state_dict().items():
        assert torch.equal(value, weights[name]), f"base tensor {name} was modified"
    assert all(not p.requires_grad for p in model.parameters())

    scar.detach()
    assert {name: p.requires_grad for name, p in model.named_parameters()} == flags
    assert count_hooks(model) == 0 and torch.equal(logits_of(model, ids), base)


# ---------------------------------------------------------------------------------------------- I2
def test_zero_init_parameters_are_exactly_the_write_gates(model32):
    scar = with_organs(model32)
    zero = zero_init_names(scar)
    names = [name for name, _ in scar.named_parameters()]
    gates = {"rho", "brake.v_brake", "atlas.alpha", "atlas.delta_mask"}
    gates |= {name for name in names if name.endswith((".B_gu", ".B_d"))}  # LoRA B of falsifier and organs
    gates |= {name for name in names if name.startswith("organs.") and name.endswith(".gain")}  # organ gains s_m
    gates |= {"verdict.refine.up", "verdict.feedback.up"}  # stream-writing maps start silent
    assert len(gates) == 4 + 2 * (2 + 4 + 3) + (4 + 3) + 2
    assert gates <= zero  # A9: rho, v_brake, organ gains, mask alpha / delta, LoRA B
    assert (zero - gates) == {name for name in names if name.endswith(".router_delta")}  # dR may stay zero


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("grad", [False, True])
def test_i2_identity_at_init(model32, ids, mode, grad):
    base = logits_of(model32, ids)
    scar = with_organs(model32)
    randomize(scar, gates=False)  # every non-zero-init parameter random, every write gate still zero
    with scar.session(mode, force_relay_mask=True), torch.set_grad_enabled(grad):
        out = model32(input_ids=ids).logits
    assert torch.equal(out.detach(), base)
    assert out.requires_grad == grad
    assert scar.last_telemetry.gated.all() and (scar.last_telemetry.cycles >= 1).all()  # the relay did run
    scar.train()  # soft halting / exploration do not change the identity either
    with scar.session(mode, force_relay_mask=True), torch.no_grad():
        assert torch.equal(model32(input_ids=ids).logits, base)


def test_i2_identity_in_fast_off_and_default_mode(model32, ids):
    base = logits_of(model32, ids)
    scar = with_organs(model32)
    randomize(scar, gates=False)
    for mode in ("fast", "off", None):
        with scar.session(mode):
            assert torch.equal(logits_of(model32, ids), base)
    assert torch.equal(logits_of(model32, ids), base)  # no session: config.default_mode
    assert torch.equal(step_decode(model32, ids)[0], step_decode(build_model(num_experts=32), ids)[0])


def test_i2_every_write_gate_is_live(model32, ids):
    base = logits_of(model32, ids)
    scar = with_organs(model32)
    zero = randomize(scar, gates=False)
    scar.config.tau_safe = scar.config.tau_danger = 0.0  # reach T_max and brake, so v_brake is on the path

    def run(mode="auto"):
        with scar.session(mode, force_relay_mask=True):
            return logits_of(model32, ids)

    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():  # LoRA B alone sits behind the gains / rho: still the identity
        for name, parameter in scar.named_parameters():
            if name.endswith((".B_gu", ".B_d", ".router_delta")):
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.1)
    assert torch.equal(run(), base) and torch.equal(run("core=logic"), base)

    def opened(name, value, mode="auto"):
        parameter = dict(scar.named_parameters())[name]
        with torch.no_grad():
            parameter.fill_(value)
            out = run(mode)
            parameter.zero_()
        return out

    assert not torch.equal(opened("rho", 0.5), base)
    assert not torch.equal(opened("brake.v_brake", 0.3), base)
    assert not torch.equal(opened("atlas.delta_mask", 0.5), base)
    assert not torch.equal(opened("organs.logic_plus.layers.5.gain", 0.5), base)  # auto: posterior-weighted
    assert not torch.equal(opened("organs.coder.layers.7.gain", 0.5, "core=code"), base)
    assert torch.equal(opened("organs.coder.layers.7.gain", 0.5, "core=logic"), base)  # other domain: isolated
    assert torch.equal(run(), base)  # all gates closed again

    randomize(scar, gates=True)
    assert zero == zero_init_names(scar)
    assert (run() - base).abs().max() > 1e-3  # with every zero-init parameter randomised the output does change


REAL_LAYOUT = dict(  # 40 layers, 10 x (3 linear + 1 sparse attention), as in Qwen4-35B-A3B
    num_hidden_layers=40,
    layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 10,
    num_experts=64,
    num_experts_per_tok=8,
)


@pytest.mark.parametrize("overrides, zone", [({}, (4, 6, 6)), (REAL_LAYOUT, (20, 28, 35))], ids=["8-layer", "40-layer"])
def test_for_model_default_zone_end_to_end(overrides, zone):
    model = build_model(**overrides)
    ids = make_ids(2, 6)
    base = logits_of(model, ids)
    scar = ScarMoE.attach(model)  # no config: ScarConfig.for_model(model)
    cfg = scar.config
    assert (cfg.l_start, cfg.l_fork, cfg.l_end) == zone
    assert cfg.falsifier_experts == min(12, cfg.num_experts // 4)
    assert scar.falsifier.layer_indices() == list(cfg.fork_layers)
    randomize(scar, gates=False)
    with scar.session("strict_causal", debug=True, ablate={"hint", "anti_repeat", "falsifier"}):
        assert torch.equal(logits_of(model, ids), base)
    trace = scar.last_trace
    assert torch.equal(trace.cycles[0].proposal, trace.h_end0)  # exact replay across the whole default zone
    assert sorted(trace.pass0_indices) == list(cfg.zone_layers)
    randomize(scar, gates=True)
    with scar.session("strict_causal"):
        full = logits_of(model, ids)
        stepped, _ = step_decode(model, ids)
    assert not torch.equal(full, base) and (full - stepped).abs().max() <= 1e-5
    summary = scar.last_telemetry.summary()
    assert summary["relay_fraction"] == 1.0 and summary["extra_expert_evals"] > 0
    scar.detach()
    assert torch.equal(logits_of(model, ids), base) and count_hooks(model) == 0


# ---------------------------------------------------------------------------------------------- I3
def test_i3_cache_equivalence_with_relay_forced(model, ids):
    scar = attach(model)
    randomize(scar, gates=True)
    assert not scar.training  # I3 is scoped to eval() mode
    with scar.session("auto", force_relay_mask=True):
        full = logits_of(model, ids)
        stepped, _ = step_decode(model, ids)
    assert (full - logits_of(build_model(), ids)).abs().max() > 1e-3  # the relay is really acting
    assert (full - stepped).abs().max() <= 1e-5
    with scar.session("strict_causal"):  # prefix through the cache, then the rest in one chunk
        with torch.no_grad():
            prefix = model(input_ids=ids[:, :4], use_cache=True)
            rest = model(input_ids=ids[:, 4:], cache=prefix.cache, use_cache=True)
        chunked = torch.cat([prefix.logits, rest.logits], dim=1)
        assert (chunked - logits_of(model, ids)).abs().max() <= 1e-5


def test_i3_cache_equivalence_with_gate_masks_and_organs(model32):
    ids = make_ids(2, 12)
    scar = with_organs(model32)
    randomize(scar, gates=True)
    gate = balance_gate(scar, model32, ids)
    full = logits_of(model32, ids)
    assert torch.equal(scar.last_telemetry.gated, gate)
    stepped, _ = step_decode(model32, ids)
    assert (full - stepped).abs().max() <= 1e-5
    with scar.session("core=code"):
        assert (logits_of(model32, ids) - step_decode(model32, ids)[0]).abs().max() <= 1e-5


# ---------------------------------------------------------------------------------------------- I4
def test_i4_zero_cache_growth(model32, ids):
    scar = with_organs(model32)
    randomize(scar, gates=True)
    l_end = scar.config.l_end

    def caches(force):
        with scar.session("auto", force_relay_mask=force), torch.no_grad():
            full = model32(input_ids=ids, use_cache=True).cache
        with scar.session("auto", force_relay_mask=force):
            _, stepped = step_decode(model32, ids)
        return cache_tensors(full), cache_tensors(stepped)

    for with_relay, without_relay in zip(caches(True), caches(False)):
        assert len(with_relay) == len(without_relay) == 8
        changed_above = False
        for layer, (on, off) in enumerate(zip(with_relay, without_relay)):
            assert len(on) == len(off) and on, f"cache layer {layer} lost or gained entries"
            assert [t.shape for t in on] == [t.shape for t in off], f"cache entry of layer {layer} grew"
            if layer <= l_end:  # the relay never calls a sequence mixer and never touches the cache
                assert all(torch.equal(a, b) for a, b in zip(on, off)), f"cache of zone layer {layer} changed"
            else:
                changed_above |= any(not torch.equal(a, b) for a, b in zip(on, off))
        assert changed_above  # layers above the zone legitimately see the committed state
    with torch.no_grad():
        base = cache_tensors(build_model(num_experts=32)(input_ids=ids, use_cache=True).cache)
    relay_cache = caches(True)[0]
    assert [[t.shape for t in layer] for layer in relay_cache] == [[t.shape for t in layer] for layer in base]


# ---------------------------------------------------------------------------------------------- generate
def test_generate_with_relay_matches_greedy_full_forwards(model):
    prompt = make_ids(1, 5, seed=4)
    base = model.generate(prompt, max_new_tokens=8, do_sample=False)
    scar = attach(model)
    randomize(scar, gates=True, scale=0.3)
    with scar.session("auto", force_relay_mask=True):
        generated = model.generate(prompt, max_new_tokens=8, do_sample=False)
        assert scar.last_telemetry.summary()["relay_fraction"] == 1.0  # the relay ran on the last decoding step
        sequence, margins = prompt, []
        for _ in range(8):
            last = logits_of(model, sequence, use_cache=False)[:, -1]
            top = last.topk(2).values[0]
            margins.append(float(top[0] - top[1]))
            sequence = torch.cat([sequence, last.argmax(-1, keepdim=True)], dim=1)
            if int(sequence[0, -1]) == model.config.eos_token_id:
                break
    assert min(margins) > 1e-4, "greedy choice too close to a tie for a meaningful comparison"
    assert generated.shape[1] == sequence.shape[1] and torch.equal(generated, sequence)
    assert not torch.equal(generated, base)  # the adapter changes what is generated
    with scar.session("off"):
        assert torch.equal(model.generate(prompt, max_new_tokens=8, do_sample=False), base)


# ---------------------------------------------------------------------------------------------- gradients
def nonzero_grad(parameter) -> bool:
    return parameter.grad is not None and bool(parameter.grad.abs().sum() > 0)


def training_loss(scar, model, ids):
    with scar.session("auto", force_relay_mask=True):
        return model(input_ids=ids, labels=ids).loss


def test_gradients_reach_every_parameter_group_once_gates_are_open(model32, ids):
    """A9: open the write gates, randomise LoRA B, and every group (indeed every parameter) gets gradient."""
    scar = with_organs(model32)
    generator = torch.Generator().manual_seed(0)
    freq = torch.rand(scar.atlas.freq.shape, generator=generator) * 0.25
    scar.atlas.set_statistics(freq, torch.full((5,), 100), delta=1e-3, eps_dormant=0.1)  # log_ratio != 0
    randomize(scar, gates=True)
    scar.train()
    training_loss(scar, model32, ids).backward()
    groups = scar.parameters_by_group()
    assert set(groups) == {
        "masks", "gate", "bridge", "anti_repeat", "commit", "falsifier", "verdict", "brake",
        "organ:logic_plus", "organ:coder",
    }
    for name, parameters in groups.items():
        if name == "anti_repeat":
            continue  # gamma_rep is a calibrated scalar: it only moves the discrete selection (A11)
        assert any(nonzero_grad(p) for p in parameters), f"group {name} received no gradient"
    dead = [name for name, p in scar.named_parameters() if not nonzero_grad(p) and name != "anti_repeat.g_rep"]
    assert not dead, f"parameters without gradient: {dead}"
    assert all(p.grad is None for p in model32.parameters())  # nothing reaches the backbone


def test_gradients_after_one_optimiser_step_moves_rho_off_zero(model32, ids):
    scar = with_organs(model32)
    scar.train()
    groups = scar.parameters_by_group()
    optimizer = torch.optim.SGD(scar.parameters(), lr=0.5)
    training_loss(scar, model32, ids).backward()
    assert nonzero_grad(scar.rho) and nonzero_grad(scar.brake.v_brake) and nonzero_grad(scar.atlas.delta_mask)
    assert all(nonzero_grad(layer.gain) for organ in scar.organs.values() for layer in organ.layers.values())
    for name in ("bridge", "gate", "falsifier", "verdict"):  # still behind the closed commit gate
        assert not any(nonzero_grad(p) for p in groups[name]), name
    assert all(p.grad is None for p in model32.parameters())
    optimizer.step()
    optimizer.zero_grad()
    assert scar.rho.item() != 0.0

    training_loss(scar, model32, ids).backward()
    for name, parameters in groups.items():
        if name != "anti_repeat":
            assert any(nonzero_grad(p) for p in parameters), f"group {name} received no gradient"
    assert all(p.grad is None for p in model32.parameters())


def test_no_trainable_parameter_acts_below_l_start(model32, ids):
    """A5: the trunk builds no autograd graph, in auto and in explicit-domain mode."""
    scar = with_organs(model32)
    randomize(scar, gates=True)
    scar.atlas.set_lower_masks(delta=torch.randn(scar.atlas.delta_lower.shape) * 0.3)
    scar.train()
    seen = {}
    layers = model32.model.layers
    handles = [
        layers[index].register_forward_hook(lambda m, a, out, index=index: seen.__setitem__(index, out.requires_grad))
        for index in range(8)
    ]
    for mode in ("auto", "core=logic"):
        with scar.session(mode, force_relay_mask=True):
            model32(input_ids=ids)
        assert [seen[index] for index in range(8)] == [False, False, False, True, True, True, True, True], mode
    for handle in handles:
        handle.remove()
    assert not scar.last_outputs.u0.requires_grad or scar.last_outputs.u0.grad_fn is not None
    assert {name for name, _ in scar.atlas.named_parameters()} == {"alpha", "delta_mask"}


def test_parameter_groups_partition_the_adapter_and_set_trainable(model32, ids):
    scar = with_organs(model32)
    groups = scar.parameters_by_group()
    listed = [id(p) for parameters in groups.values() for p in parameters]
    assert len(listed) == len(set(listed)) and set(listed) == {id(p) for p in scar.parameters()}
    assert all(parameters for parameters in groups.values())
    assert all(p.dtype == torch.float32 for p in scar.parameters())

    chosen = scar.set_trainable(["commit", "organ:coder"])
    assert {id(p) for p in chosen} == {id(p) for p in groups["commit"] + groups["organ:coder"]}
    assert {name for name, p in scar.named_parameters() if p.requires_grad} == {
        "rho", *(name for name, _ in scar.named_parameters() if name.startswith("organs.coder."))
    }
    randomize(scar, gates=True)
    scar.train()
    training_loss(scar, model32, ids).backward()
    assert nonzero_grad(scar.rho) and scar.bridge.U.grad is None and scar.atlas.delta_mask.grad is None
    assert scar.set_trainable(None) == [] and not any(p.requires_grad for p in scar.parameters())
    assert len(scar.set_trainable("all")) == len(list(scar.parameters()))
    assert scar.set_trainable("brake") == [scar.brake.v_brake]
    with pytest.raises(KeyError, match="unknown parameter groups"):
        scar.set_trainable(["commit", "nope"])
