"""ROW_BRAKE_LEGACY C2: the relay organ, virtual experts that write into the hypothesis stream inside relay cycles only."""

from __future__ import annotations

import json

import pytest
import torch
from conftest import ZONE, attach, attach_p2, build_model, logits_of, make_ids, randomize, step_decode
from safetensors.torch import load_file

from scar_moe import ScarConfig, ScarMoE
from scar_moe.organs import RelayOrgan, VirtualExpertBank

ZONE_LAYERS = [3, 4, 5, 6]


def with_organ(model, **overrides):
    return attach_p2(model, **{"relay_organ_experts": 4, **overrides})


def forced(scar, model, ids, mask=True, **session):
    with scar.session(session.pop("mode", "auto"), force_relay_mask=mask, debug=True, **session):
        return logits_of(model, ids)


def live(scar, seed: int = 0) -> None:
    """Random adapter with an open commit gate and open relay-organ gains (brake vector zero)."""
    randomize(scar, gates=True, seed=seed)
    with torch.no_grad():
        scar.brake.v_brake.zero_()


# ---------------------------------------------------------------------------------------------- construction
def test_relay_organ_is_off_by_default_and_configurable(model32):
    plain = attach_p2(model32)
    assert plain.config.relay_organ_experts == 0 and plain.relay_organ is None
    assert "relay_organ" not in plain.parameters_by_group()
    assert not any(name.startswith("relay_organ") for name in plain.state_dict())
    plain.detach()

    cfg = ScarConfig.for_model(model32, relay_organ_experts=1)
    assert (cfg.relay_organ_rank, cfg.relay_organ_alpha, cfg.relay_organ_top_k) == (16, 32.0, 1)  # top_k <= experts
    assert ScarConfig(8, 64, 32, 4).relay_organ_rank == 16 and ScarConfig(8, 64, 32, 4).relay_organ_top_k == 2
    for overrides, match in (
        (dict(relay_organ_experts=-1), "relay_organ_experts"),
        (dict(relay_organ_experts=4, relay_organ_top_k=5), "relay_organ_top_k"),
        (dict(relay_organ_experts=4, relay_organ_rank=0), "relay_organ_rank"),
        (dict(relay_organ_experts=22), "outside every organ"),  # 32 - 8 falsifier - 22 < K = 4
        (dict(relay_organ_alpha=0.0), "relay_organ_alpha"),
    ):
        with pytest.raises(ValueError, match=match):
            ScarConfig.for_model(model32, **overrides)
    with pytest.raises(ValueError, match="LoRA rank of 'relay_organ'"):
        ScarMoE(model32, ScarConfig.for_model(model32, relay_organ_experts=2, relay_organ_rank=48))


def test_relay_organ_layout_gains_and_expert_sets(model32):
    scar = with_organ(model32, t_max=3, relay_organ_rank=8, relay_organ_top_k=3)
    organ = scar.relay_organ
    assert isinstance(organ, RelayOrgan) and organ.layer_indices() == ZONE_LAYERS  # a bank on every zone layer
    assert organ.gain.shape == (3, 4) and not bool(organ.gain.any())  # (T_max, zone layers), zero-init write gate
    for layer in ZONE_LAYERS:
        bank = organ.bank(layer)
        assert isinstance(bank, VirtualExpertBank) and bank.top_k == 3
        assert bank.lora.A_gu.shape == (4, 8, 64) and bank.lora.B_d.shape == (4, 64, 8)
        assert not bool(bank.lora.B_gu.any()) and not bool(bank.lora.B_d.any()) and bool(bank.lora.A_gu.any())
        assert bank.router_delta.shape == (4, 64) and not bool(bank.router_delta.any())
    groups = scar.parameters_by_group()
    assert {id(p) for p in groups["relay_organ"]} == {id(p) for p in organ.parameters()}
    assert {id(p) for p in scar.parameters_named("relay_organ.*")} == {id(p) for p in organ.parameters()}
    listed = [id(p) for parameters in groups.values() for p in parameters]
    assert len(listed) == len(set(listed)) and set(listed) == {id(p) for p in scar.parameters()}
    # Per expert r * (2d + 3I) LoRA values plus a router row: 8 x 16 x rank 16 on the real geometry is 11.8M.
    per_layer = 4 * (8 * (2 * 64 + 3 * 32) + 64)
    assert sum(p.numel() for p in organ.parameters()) == 4 * per_layer + 3 * 4
    assert 8 * 16 * (16 * (2 * 2048 + 3 * 512) + 2048) + 2 * 16 == 11_796_512

    # Disjoint from the falsifier and from domain organs, whichever is mounted first.
    coder = scar.add_organ("coder", "code", experts_per_layer=3, layers=[4, 6, 7])
    scar.check_expert_sets()
    for layer in ZONE_LAYERS:
        mine = set(organ.expert_index(layer).tolist())
        assert len(mine) == 4
        if layer >= 5:
            assert mine.isdisjoint(scar.falsifier.expert_index(layer).tolist())
        if coder.layer(layer) is not None:
            assert mine.isdisjoint(coder.layer(layer).expert_index.tolist())
    with torch.no_grad():
        coder.layer(4).bank.lora.expert_index.copy_(organ.expert_index(4)[:3])
    with pytest.raises(ValueError, match="overlap"):
        scar.check_expert_sets()


def test_relay_organ_takes_the_least_used_experts_left_by_the_falsifier(model32):
    probe = attach_p2(model32)
    freq = torch.rand(probe.atlas.freq.shape, generator=torch.Generator().manual_seed(0)) * 0.25
    probe.atlas.set_statistics(freq, torch.full((5,), 100), delta=1e-3, eps_dormant=0.1)
    atlas = probe.atlas
    probe.detach()
    scar = ScarMoE.attach(model32, ScarConfig.for_model(model32, relay_organ_experts=4, **ZONE), atlas)
    for layer in ZONE_LAYERS:
        order = atlas.usage_order(layer)
        fork = scar.falsifier.expert_index(layer).tolist() if layer >= 5 else []
        assert fork == sorted(order[: len(fork)])  # the falsifier keeps the first pick it always had
        rest = [expert for expert in order if expert not in fork]
        assert scar.relay_organ.expert_index(layer).tolist() == sorted(rest[:4])
    late = scar.add_organ("late", "logic", experts_per_layer=2)  # domain organs come after both
    for layer in ZONE_LAYERS:
        taken = set(scar.relay_organ.expert_index(layer).tolist())
        taken |= set(scar.falsifier.expert_index(layer).tolist()) if layer >= 5 else set()
        rest = [expert for expert in atlas.usage_order(layer) if expert not in taken]
        assert late.layer(layer).expert_index.tolist() == sorted(rest[:2])


def test_mounting_the_relay_organ_leaves_every_other_initial_value_unchanged(model32):
    """Optional components draw their initial values from their own stream."""
    plain = ScarMoE(model32, ScarConfig.for_model(model32, **ZONE))
    both = ScarMoE(model32, ScarConfig.for_model(model32, relay_organ_experts=4, aim_rank=4, **ZONE))
    state = both.state_dict()
    for key, value in plain.state_dict().items():
        assert torch.equal(value, state[key]), key
    again = ScarMoE(model32, ScarConfig.for_model(model32, relay_organ_experts=4, aim_rank=4, **ZONE))
    assert all(torch.equal(value, again.state_dict()[key]) for key, value in state.items())  # and it is seeded


# ---------------------------------------------------------------------------------------------- write gate
def test_relay_organ_gain_is_the_write_gate(model32, ids):
    base = logits_of(model32, ids)
    scar = with_organ(model32)
    randomize(scar, gates=False)
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():  # everything behind the gain is live: LoRA B, the router delta, the commit gain
        for name, parameter in scar.named_parameters():
            if name.endswith((".B_gu", ".B_d", ".router_delta")):
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.1)
    assert torch.equal(forced(scar, model32, ids), base)  # rho = 0
    with torch.no_grad():
        scar.rho.fill_(0.5)
    scar.config.t_min = 2  # both cycles for every row
    closed = forced(scar, model32, ids)
    n = ids.numel()
    assert scar.last_telemetry.extra_expert_evals == forced_evals(scar, n, organ_cells=0)  # closed: not evaluated
    with torch.no_grad():
        scar.relay_organ.gain[0, 2] = 0.3
    opened = forced(scar, model32, ids)
    assert not torch.equal(opened, closed)
    assert scar.last_telemetry.extra_expert_evals == forced_evals(scar, n, organ_cells=1)  # counted in the cost
    assert scar.last_telemetry.active_param_multiple > 1.0
    assert torch.equal(forced(scar, model32, ids, ablate="relay_organ"), closed)  # the ablation closes it again
    with torch.no_grad():
        scar.relay_organ.gain.zero_()
        scar.rho.zero_()
    assert torch.equal(forced(scar, model32, ids), base)


def forced_evals(scar, rows: int, organ_cells: int, cycles: int | None = None) -> int:
    """Extra expert evaluations of a forward that relays `rows` rows for `cycles` cycles each (critic role).

    `organ_cells` counts the `(cycle, layer)` cells in which the relay organ is evaluated on those rows.
    """
    cycles = scar.config.t_max if cycles is None else cycles
    routed = cycles * rows * len(ZONE_LAYERS) * scar.config.top_k
    falsifier = cycles * rows * 2 * scar.config.falsifier_top_k
    return routed + falsifier + organ_cells * rows * scar.config.relay_organ_top_k


def test_relay_organ_adds_gain_times_its_routed_experts_in_that_cycle_only(model32, ids):
    scar = with_organ(model32, relay_organ_top_k=2)
    live(scar)
    scar.config.t_min = 2  # every row runs both cycles
    with torch.no_grad():
        scar.relay_organ.gain.zero_()
    forced(scar, model32, ids)
    silent = scar.last_trace
    assert not silent.cycles[0].relay_organ_indices  # zero gain, nothing to train: the bank is not even evaluated

    # The last zone layer of the second cycle: nothing downstream in the zone, so the proposal moves by exactly
    # gain * inject(sum_e g_e f_e(x)) and the first cycle is untouched.
    seen = {}
    bank = scar.relay_organ.bank(6)
    handle = bank.register_forward_hook(lambda m, args, out: seen.update(x=args[1], out=out[0], chosen=out[1]))
    proposals = []
    for gain in (0.25, 0.5):
        with torch.no_grad():
            scar.relay_organ.gain[1, 3] = gain
        forced(scar, model32, ids)
        trace = scar.last_trace
        assert torch.equal(trace.cycles[0].proposal, silent.cycles[0].proposal)  # gain[t, l] is per cycle
        assert sorted(trace.cycles[1].relay_organ_indices) == [6] and not trace.cycles[0].relay_organ_indices
        proposals.append(trace.cycles[1].proposal - silent.cycles[1].proposal)
    handle.remove()
    assert proposals[0].abs().max() > 1e-4
    assert torch.allclose(proposals[1], 2.0 * proposals[0], atol=1e-5)
    chosen = scar.last_trace.cycles[1].relay_organ_indices[6]
    assert chosen.shape == (ids.numel(), 2) and torch.equal(chosen, seen["chosen"])
    assert torch.isin(chosen, scar.relay_organ.expert_index(6)).all()  # top-k routing among its own experts
    # The value itself: the bank output behind the gain, injected like any MoE output of that layer.
    layer = model32.model.layers[6]
    captured = {}
    original = layer.mlp_hyper_connection.forward  # the relay enters the sub-modules through `.forward` (A1)

    def recording(state):
        result = original(state)
        captured["inject"] = result[2]
        return result

    layer.mlp_hyper_connection.forward = recording
    try:
        forced(scar, model32, ids)
    finally:
        del layer.mlp_hyper_connection.forward
    expected = 0.5 * (seen["out"].unsqueeze(-2) * captured["inject"].unsqueeze(-1)).flatten(-2)
    assert torch.allclose(proposals[1], expected, atol=1e-5)


def test_relay_organ_runs_in_relay_cycles_only_on_relayed_rows(model32):
    ids = make_ids(2, 10)
    scar = with_organ(model32)
    live(scar)
    scar.config.t_min = 2
    calls = []
    for layer in ZONE_LAYERS:
        scar.relay_organ.bank(layer).register_forward_hook(
            lambda m, args, out, layer=layer: calls.append((layer, args[1].shape[0]))
        )
    mask = torch.zeros(ids.shape, dtype=torch.bool)
    mask[0, [2, 3, 8]] = True  # only the first sequence is relayed

    forced(scar, model32, ids, mask=mask)
    assert sorted(calls) == sorted((layer, 3) for layer in ZONE_LAYERS for _ in range(2))  # 2 cycles x 3 rows
    with_organ_trace = scar.last_trace
    with_organ_logits = logits_of_session(scar, model32, ids, mask)
    assert scar.last_telemetry.extra_expert_evals == forced_evals(scar, 3, organ_cells=8)

    calls.clear()
    forced(scar, model32, ids, mask=mask, ablate="relay_organ")
    assert not calls
    without_trace = scar.last_trace
    without_logits = logits_of_session(scar, model32, ids, mask, ablate="relay_organ")
    assert scar.last_telemetry.extra_expert_evals == forced_evals(scar, 3, organ_cells=0)
    assert torch.equal(with_organ_trace.h_end0, without_trace.h_end0)  # pass 0 never sees the relay organ
    assert not torch.equal(with_organ_trace.committed, without_trace.committed)
    assert not torch.equal(with_organ_logits[0], without_logits[0])
    assert torch.equal(with_organ_logits[1], without_logits[1])  # the un-relayed sequence is untouched, bit for bit
    assert torch.equal(with_organ_logits[0, :2], without_logits[0, :2])  # and so is everything before the first row

    calls.clear()
    for mode, force in (("auto", False), ("fast", None), ("off", None)):  # no relay, no relay organ
        with scar.session(mode, force_relay_mask=force):
            logits_of(model32, ids)
    assert not calls

    # Rows that halt after the first cycle are not evaluated in the second (I6).
    scar.config.t_min = 1
    with torch.no_grad():
        scar.exit_probe.weight.zero_()
        scar.exit_probe.bias.fill_(-4.0)
    forced(scar, model32, ids, mask=mask)
    assert sorted(calls) == sorted((layer, 3) for layer in ZONE_LAYERS)
    assert scar.last_telemetry.extra_expert_evals == forced_evals(scar, 3, organ_cells=4, cycles=1)


def logits_of_session(scar, model, ids, mask, **session):
    with scar.session("auto", force_relay_mask=mask, **session):
        return logits_of(model, ids)


def test_relay_organ_is_batched_over_rows(model32):
    """One call per bank and cycle for all relayed rows; the loop is over the organ's few experts."""
    ids = make_ids(4, 12)
    scar = with_organ(model32, relay_organ_experts=8, relay_organ_top_k=2)
    live(scar)
    scar.config.t_min = 2
    lora = scar.relay_organ.bank(4).lora
    calls = []
    original = lora.expert_output

    def counting(j, base, x, expert=None):
        calls.append(x.shape[0])
        return original(j, base, x, expert)

    lora.expert_output = counting
    forced(scar, model32, ids)
    n = ids.numel()
    assert len(calls) <= 2 * 8 and sum(calls) == 2 * n * 2  # <= experts calls per cycle, top_k slots per row


# ---------------------------------------------------------------------------------------------- invariants
def test_i2_i3_with_the_relay_organ(model32):
    ids = make_ids(2, 10)
    base = logits_of(model32, ids)
    scar = with_organ(model32)
    randomize(scar, gates=False)
    for mode in ("auto", "strict_causal", "core=logic"):
        with scar.session(mode, force_relay_mask=True):
            assert torch.equal(logits_of(model32, ids), base)  # I2
    live(scar)
    with scar.session("strict_causal"):
        full = logits_of(model32, ids)
        stepped, _ = step_decode(model32, ids)
    assert (full - base).abs().max() > 1e-3 and (full - stepped).abs().max() <= 1e-5  # I3
    with scar.session("strict_causal", ablate="relay_organ"):
        assert not torch.equal(logits_of(model32, ids), full)  # the organ is part of what was compared


def test_relay_organ_trains_behind_the_commit_gate(model32, ids):
    scar = with_organ(model32)
    scar.train()

    def backward():
        scar.zero_grad()
        with scar.session("auto", force_relay_mask=True):
            model32(input_ids=ids, labels=ids).loss.backward()
        return {name: p.grad for name, p in scar.relay_organ.named_parameters()}

    grads = backward()  # rho = 0: nothing behind the commit gate moves
    assert all(grad is None or not bool(grad.any()) for grad in grads.values())
    with torch.no_grad():
        scar.rho.fill_(0.5)
    grads = backward()  # the gain opens first: its gradient is the base experts' output ...
    assert bool(grads["gain"].any())
    assert not bool(grads["layers.4.lora.B_d"].any())  # ... and LoRA B still sits behind the zero gain
    with torch.no_grad():
        scar.relay_organ.gain.fill_(0.2)
    grads = backward()
    for name in ("gain", "layers.3.lora.B_d", "layers.4.lora.B_gu", "layers.6.router_delta"):
        assert bool(grads[name].any()), name
    assert not bool(grads["layers.4.lora.A_d"].any())  # A waits for B, as in every LoRA
    randomize(scar, gates=True)
    grads = backward()
    assert all(bool(grad.any()) for grad in grads.values())
    assert all(p.grad is None for p in model32.parameters())


def test_relay_organ_in_the_coupled_role_and_under_bfloat16(ids):
    model = build_model(num_experts=32).to(torch.bfloat16)
    base = logits_of(model, ids)
    scar = attach(model, relay_organ_experts=4)  # legacy roles: the falsifier reads the organ's contribution too
    assert scar.config.falsifier_role == "coupled" and all(p.dtype == torch.float32 for p in scar.parameters())
    randomize(scar, gates=False)
    assert torch.equal(forced(scar, model, ids), base)  # identity is exact in bf16 as well
    randomize(scar, gates=True)
    out = forced(scar, model, ids)
    assert out.dtype == torch.bfloat16 and torch.isfinite(out.float()).all()
    assert not torch.equal(out, forced(scar, model, ids, ablate="relay_organ"))
    scar.train()
    with scar.session("auto", force_relay_mask=True):
        model(input_ids=ids).logits.float().pow(2).mean().backward()
    assert scar.relay_organ.gain.grad.dtype == torch.float32 and bool(scar.relay_organ.gain.grad.any())


def test_ortho_loss_covers_the_relay_organ(model32):
    plain = attach_p2(model32, lora_null_space_init=False)
    reference = plain.ortho_loss().item()
    plain.detach()
    scar = with_organ(model32, lora_null_space_init=False)
    assert scar.ortho_loss().item() > reference  # the read-side term of the organ's experts
    randomize(scar, gates=True)
    scar.ortho_loss().backward()
    assert bool(scar.relay_organ.bank(5).lora.B_d.grad.any()) and bool(scar.relay_organ.bank(3).lora.A_gu.grad.any())


# ---------------------------------------------------------------------------------------------- package I/O
def test_relay_organ_round_trips_in_its_own_file(model32, tmp_path):
    ids = make_ids(2, 10)
    scar = with_organ(model32, t_max=3)
    live(scar)
    with scar.session("strict_causal"):
        reference = logits_of(model32, ids)
    state = {key: value.clone() for key, value in scar.state_dict().items()}
    scar.save_pretrained(tmp_path / "pkg")
    files = sorted(p.name for p in (tmp_path / "pkg").iterdir() if p.is_file())
    assert files == [
        "adapter_config.json",
        "expert_atlas.safetensors",
        "latent_relay_bridge.safetensors",
        "modeling_scar_hook.py",
        "organ_falsifier.safetensors",
        "organ_relay.safetensors",
    ]
    stored = load_file(tmp_path / "pkg" / "organ_relay.safetensors")
    assert set(stored) == {key for key in state if key.startswith("relay_organ.")}
    assert {"relay_organ.gain", "relay_organ.layers.3.lora.expert_index", "relay_organ.layers.6.router_delta"} <= set(
        stored
    )
    assert stored["relay_organ.gain"].shape == (3, 4)
    for name in ("latent_relay_bridge.safetensors", "organ_falsifier.safetensors"):  # the core files are unchanged
        assert not any(key.startswith("relay_organ") for key in load_file(tmp_path / "pkg" / name))
    config = json.loads((tmp_path / "pkg" / "adapter_config.json").read_text())
    assert config["relay_organ_experts"] == 4 and config["falsifier_role"] == "critic"

    scar.detach()
    loaded = ScarMoE.from_pretrained(model32, tmp_path / "pkg")
    assert loaded.config == scar.config and set(loaded.state_dict()) == set(state)
    for key, value in loaded.state_dict().items():
        assert torch.equal(value, state[key]), key  # including the expert index sets
    with loaded.session("strict_causal"):
        assert torch.equal(logits_of(model32, ids), reference)
    loaded.detach()

    (tmp_path / "pkg" / "organ_relay.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="relay_organ_experts=4"):
        ScarMoE.from_pretrained(model32, tmp_path / "pkg")

    # A directory reused by an adapter without the organ does not keep the stale file.
    scar.save_pretrained(tmp_path / "pkg")
    plain = attach_p2(model32)
    plain.save_pretrained(tmp_path / "pkg")
    assert not (tmp_path / "pkg" / "organ_relay.safetensors").exists()
    plain.detach()
    assert ScarMoE.from_pretrained(model32, tmp_path / "pkg").relay_organ is None
