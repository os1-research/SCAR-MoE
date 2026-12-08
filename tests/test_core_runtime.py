"""Wrapper runtime: hook hygiene, exception safety, control modes, telemetry, outputs, dtypes and backends."""

from __future__ import annotations

import pytest
import torch
from conftest import ZONE, attach, balance_gate, build_model, logits_of, make_ids, randomize

from scar_moe import ScarConfig, ScarMoE, ScarOutputs, ScarTelemetry
from scar_moe.backbone import count_hooks


# ---------------------------------------------------------------------------------------------- hook hygiene
def test_attach_twice_raises_and_detach_leaves_no_hooks(model, ids):
    base = logits_of(model, ids)
    assert count_hooks(model) == 0
    scar = attach(model)
    installed = count_hooks(model)
    assert installed > 0 and scar.is_attached
    with pytest.raises(RuntimeError, match="already attached"):
        attach(model)
    with pytest.raises(RuntimeError, match="already attached"):
        scar.reattach()
    assert count_hooks(model) == installed and all(not p.requires_grad for p in model.parameters())
    scar.detach()
    assert count_hooks(model) == 0 and not scar.is_attached and all(p.requires_grad for p in model.parameters())
    scar.detach()  # idempotent
    other = attach(model)  # a new adapter can take over
    other.detach()
    scar.reattach()  # and the first one can come back with its weights
    randomize(scar, gates=True)
    with scar.session("strict_causal"):
        changed = logits_of(model, ids)
    scar.detach()
    assert not torch.equal(changed, base) and torch.equal(logits_of(model, ids), base) and count_hooks(model) == 0


def test_foreign_hooks_survive_attach_and_detach(model, ids):
    with torch.no_grad():
        model(input_ids=ids, output_hidden_states=True, output_router_logits=True)  # transformers installs recorders
    foreign = count_hooks(model)
    marker = []
    handle = model.model.layers[5].mlp.gate.register_forward_hook(lambda m, a, o: marker.append(1))
    scar = attach(model)
    randomize(scar, gates=True)
    with scar.session("strict_causal"), torch.no_grad():
        out = model(input_ids=ids, output_hidden_states=True)
    assert len(out.hidden_states) == 9 and len(marker) == 1
    scar.detach()
    assert count_hooks(model) == foreign + 1
    handle.remove()


def test_failed_attach_rolls_back(model, monkeypatch):
    scar = ScarMoE(model, ScarConfig.for_model(model, **ZONE))
    monkeypatch.setattr(scar._interceptor, "install", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        scar.reattach()
    assert count_hooks(model) == 0 and all(p.requires_grad for p in model.parameters())
    monkeypatch.undo()
    attach(model).detach()  # the model is free for another adapter


def test_adapter_never_touches_the_global_rng(model32, ids):
    torch.manual_seed(1234)
    before = torch.get_rng_state().clone()
    scar = attach(model32, explore_prob=0.5, halt_train="sample")
    scar.add_organ("logic_plus", "logic")
    scar.train()
    with torch.no_grad():
        model32(input_ids=ids)  # exploration and sampled halting draw from the adapter's own seeded generator
        with scar.session("strict_causal"):
            model32(input_ids=ids)
    assert scar.last_outputs.num_rows == ids.numel()
    scar.detach()
    assert torch.equal(torch.get_rng_state(), before)
    again = attach(model32, explore_prob=0.5, halt_train="sample")  # same seed, same initial weights
    again.add_organ("logic_plus", "logic")
    assert all(torch.equal(a, b) for a, b in zip(scar.state_dict().values(), again.state_dict().values()))


def test_seed_restarts_the_adapter_random_stream(model, ids):
    """`seed()` makes exploration gating and the `relay_max_rows` subsample reproducible from any point on."""
    torch.manual_seed(99)
    before = torch.get_rng_state().clone()
    scar = attach(model, explore_prob=0.5)
    scar.train()

    def rows(mode: str = "auto") -> list[int]:
        with scar.session(mode), torch.no_grad():
            model(input_ids=ids)
        return scar.last_outputs.rows.tolist()

    fresh = [rows(), rows()]  # the gate is far below tau_loop at init: these rows are pure exploration
    assert 0 < len(fresh[0]) < ids.numel() and fresh[0] != fresh[1]  # the stream advances between forwards
    scar.seed(scar.config.seed)
    assert [rows(), rows()] == fresh  # a new adapter starts its stream at `config.seed`
    scar.seed(11)
    first = [rows(), rows()]
    scar.seed(11)
    assert [rows(), rows()] == first and first != fresh
    scar.seed(12)
    assert rows() != first[0]

    scar.config.explore_prob, scar.config.relay_max_rows = 0.0, 5  # the memory valve draws from the same stream
    scar.seed(11)
    kept = rows("strict_causal")
    assert len(kept) == 5 and rows("strict_causal") != kept
    scar.seed(11)
    assert rows("strict_causal") == kept
    scar.seed(12)
    assert rows("strict_causal") != kept
    assert scar.config.seed == 0 and torch.equal(torch.get_rng_state(), before)  # nothing else is reseeded


# ---------------------------------------------------------------------------------------------- exception safety
def test_exception_inside_a_forward_leaves_no_stale_state(model, ids):
    scar = attach(model)
    randomize(scar, gates=True)
    with scar.session("strict_causal"):
        expected = logits_of(model, ids)
    assert scar._state is None and scar.last_outputs is not None

    def explode(module, args, output):
        raise ValueError("layer exploded")

    handle = model.model.layers[7].register_forward_hook(explode)
    with scar.session("strict_causal"), pytest.raises(ValueError, match="layer exploded"):
        logits_of(model, ids)
    handle.remove()
    assert scar._state is None  # cleared although the forward raised after the relay
    with scar.session("strict_causal"):
        assert torch.equal(logits_of(model, ids), expected)

    handle = model.model.layers[4].mlp.register_forward_hook(explode)  # inside the zone, capture half built
    with scar.session("strict_causal"), pytest.raises(ValueError, match="layer exploded"):
        logits_of(model, make_ids(3, 7))
    handle.remove()
    assert scar._state is None and scar.last_outputs is None and scar.last_telemetry is None
    with scar.session("strict_causal"):
        assert torch.equal(logits_of(model, ids), expected)  # different shape than the failed forward: no residue


def test_exception_inside_the_relay_is_propagated_and_cleaned_up(model, ids, monkeypatch):
    scar = attach(model)
    randomize(scar, gates=True)
    with scar.session("strict_causal"):
        expected = logits_of(model, ids)
    original = scar._relay.run
    captures = []

    def failing(capture, *args, **kwargs):
        captures.append(capture)
        raise RuntimeError("relay failed")

    monkeypatch.setattr(scar._relay, "run", failing)
    with scar.session("strict_causal"), pytest.raises(RuntimeError, match="relay failed"):
        logits_of(model, ids)
    assert scar._state is None and scar.last_outputs is None
    assert not captures[0].open and captures[0].h_start is None and not captures[0].mixer_out  # tensors released
    monkeypatch.setattr(scar._relay, "run", original)
    with scar.session("strict_causal"):
        assert torch.equal(logits_of(model, ids), expected)


# ---------------------------------------------------------------------------------------------- control modes
def test_sessions_nest_and_restore(model, ids):
    scar = attach(model, default_mode="fast")
    logits_of(model, ids)
    assert scar.last_telemetry.mode == "fast"
    with scar.session("strict_causal"):
        with scar.session("off"):
            logits_of(model, ids)
            assert scar.last_telemetry is None
        logits_of(model, ids)
        assert scar.last_telemetry.mode == "strict_causal" and scar.last_telemetry.gated.all()
    with pytest.raises(ValueError):
        with scar.session("auto"):
            raise ValueError("user error")
    logits_of(model, ids)
    assert scar.last_telemetry.mode == "fast"  # restored after normal exit and after an exception
    scar.set_mode("core", domain="science")
    logits_of(model, ids)
    assert scar.last_telemetry.mode == "core" and (scar.last_telemetry.domain == 2).all()
    with scar.session():  # no argument: the configured default
        logits_of(model, ids)
        assert scar.last_telemetry.mode == "fast"


@pytest.mark.parametrize(
    "kwargs, error, match",
    [
        (dict(mode="warp"), ValueError, "unknown SCAR control mode"),
        (dict(mode="core"), ValueError, "needs a domain"),
        (dict(mode="core=klingon"), ValueError, "unknown domain"),
        (dict(mode="core=logic", domain="code"), ValueError, "conflicting domains"),
        (dict(mode="fast", force_relay_mask=True), ValueError, "never runs the relay"),
        (dict(mode="auto", force_relay_mask=torch.ones(4, dtype=torch.bool)), ValueError, "force_relay_mask"),
        (dict(mode="auto", force_relay_mask="all"), TypeError, "force_relay_mask"),
        (dict(mode="auto", attention_mask=torch.ones(4)), ValueError, "attention_mask"),
        (dict(mode="auto", ablate=["hint", "nope"]), ValueError, "unknown ablations"),
    ],
)
def test_invalid_sessions(model, kwargs, error, match):
    scar = attach(model)
    with pytest.raises(error, match=match):
        with scar.session(**kwargs):
            pass
    with scar.session("strict_causal", domain="code"):  # explicit domain combined with another mode
        logits_of(model, make_ids())
    assert scar.last_telemetry.mode == "strict_causal" and (scar.last_telemetry.domain == 1).all()


def test_parse_control_tags():
    assert ScarMoE.parse_control("<|scar:auto|>Prove it.") == ("Prove it.", "auto")
    assert ScarMoE.parse_control("Hi <|scar:core=logic|>there") == ("Hi there", "core=logic")
    assert ScarMoE.parse_control("<|scar:fast|>a<|scar: strict_causal |>b") == ("ab", "strict_causal")  # last wins
    assert ScarMoE.parse_control("no tags <|other|>") == ("no tags <|other|>", None)
    for bad in ("<|scar:turbo|>x", "<|scar:core|>x", "<|scar:core=|>x", "<|scar:fast=1|>x"):
        with pytest.raises(ValueError):
            ScarMoE.parse_control(bad)


def test_parsed_tag_drives_a_session(model, ids):
    scar = attach(model)
    text, mode = scar.parse_control("<|scar:core=code|>def f(): pass")
    assert text == "def f(): pass"
    with scar.session(mode):
        logits_of(model, ids)
    assert scar.last_telemetry.mode == "core" and (scar.last_telemetry.domain == 1).all()


# ---------------------------------------------------------------------------------------------- telemetry / outputs
def test_telemetry_contents_and_summary(model):
    ids = make_ids(2, 12)
    scar = attach(model)
    randomize(scar, gates=True)
    gate = balance_gate(scar, model, ids)
    scar.config.tau_safe = 0.0
    logits_of(model, ids)
    telemetry = scar.last_telemetry
    assert isinstance(telemetry, ScarTelemetry) and telemetry.mode == "auto" and not telemetry.soft
    assert (telemetry.batch_size, telemetry.seq_len) == (2, 12)
    for name in ("u0", "valid", "gated", "audited", "cycles", "verdict", "domain", "decision", "brake_gate",
                 "brake_weight"):
        value = getattr(telemetry, name)
        assert value.shape == (2, 12) and value.device.type == "cpu" and not value.requires_grad, name
    for name in ("d_clash", "u_end", "fresh_experts"):
        assert getattr(telemetry, name).shape == (2, 2, 12), name
    assert torch.equal(telemetry.gated, gate) and telemetry.valid.all() and not telemetry.audited.any()
    assert torch.equal(telemetry.cycles, 2 * gate.long()) and torch.equal(telemetry.verdict > 0, gate)
    assert torch.equal(torch.isnan(telemetry.d_clash[0]), ~gate) and torch.equal(torch.isnan(telemetry.u_end[1]), ~gate)
    assert (telemetry.fresh_experts[:, ~gate] == 0).all() and (telemetry.fresh_experts[:, gate] > 0).all()
    assert ((telemetry.u0 > 0) & (telemetry.u0 < 1)).all() and int(telemetry.domain.max()) < 5
    summary = telemetry.summary()
    assert set(summary) == {
        "mode", "tokens", "gated_fraction", "audited_fraction", "relay_fraction", "mean_u0", "mean_cycles",
        "mean_cycles_per_token", "mean_d_clash", "mean_fresh_experts", "fresh_fraction", "verdict_consensus",
        "verdict_unresolved",
        "verdict_brake", "decision_rows", "brake_rows", "extra_expert_evals", "active_param_multiple",
        "critic_rows", "scored_sequences", "mean_brake_score", "brake_alarms",
    }
    assert summary["critic_rows"] == int(gate.sum()) and torch.equal(telemetry.judged, gate)  # coupled: every row
    assert summary["scored_sequences"] == summary["brake_alarms"] == 0 and summary["mean_brake_score"] == 0.0
    for name in ("brake_score", "brake_alarm", "decision_u0"):  # per sequence; nothing without decision rows
        assert getattr(telemetry, name).shape == (2,) and getattr(telemetry, name).device.type == "cpu", name
    assert torch.isnan(telemetry.brake_score).all() and torch.isnan(telemetry.decision_u0).all()
    assert summary["decision_rows"] == 0 and not telemetry.decision.any()  # no decision window / mask given
    assert summary["brake_rows"] == summary["verdict_brake"] == int(telemetry.braked.sum())  # legacy table
    assert torch.equal(telemetry.braked, telemetry.verdict == 3) and (telemetry.brake_gate[~gate] == 0).all()
    fraction = gate.float().mean().item()
    assert summary["tokens"] == 24 and summary["gated_fraction"] == pytest.approx(fraction)
    assert summary["mean_cycles"] == 2.0 and summary["mean_cycles_per_token"] == pytest.approx(2 * fraction)
    assert summary["verdict_consensus"] + summary["verdict_unresolved"] + summary["verdict_brake"] == int(gate.sum())
    assert summary["extra_expert_evals"] == int(gate.sum()) * 2 * (4 * 4 + 2 * 4)
    assert 1.0 < summary["active_param_multiple"] < 3.0 and 0.0 <= summary["mean_d_clash"] <= 1.0
    assert telemetry.slots_per_cycle == 4 * 4  # K slots in each of the four zone layers
    assert summary["fresh_fraction"] == pytest.approx(summary["mean_fresh_experts"] / 16)
    assert 0.0 < summary["fresh_fraction"] <= 1.0
    assert all(isinstance(value, (int, float, str)) for value in summary.values())


def test_telemetry_counts_the_organ_experts_of_pass_0(model32):
    """Domain organs add virtual experts to pass 0 on every token of their domain, relayed or not."""
    ids = make_ids(2, 12)
    n = ids.numel()
    scar = attach(model32)
    scar.add_organ("logic_plus", "logic", experts_per_layer=3, top_k=2, layers=[4, 7])  # in the zone and above it
    randomize(scar, gates=True)
    scar.config.tau_safe = 0.0  # two cycles for every relayed row
    cost = scar._cost

    def telemetry(mode, force=None, **session):
        with scar.session(mode, force_relay_mask=force, **session):
            logits_of(model32, ids)
        return scar.last_telemetry

    pass0 = 2 * 2 * n  # top_k = 2 virtual experts per token at each of the two layers
    quiet = telemetry("core=logic", False)
    assert not quiet.relayed.any() and quiet.extra_expert_evals == pass0
    assert quiet.active_param_multiple == pytest.approx(1.0 + pass0 * cost.expert / (n * cost.base_per_token))
    assert quiet.summary()["extra_expert_evals"] == pass0 and quiet.summary()["active_param_multiple"] > 1.0
    for idle in (telemetry("core=code", False), telemetry("fast"), telemetry("core=logic", False, ablate="organs")):
        assert idle.extra_expert_evals == 0 and idle.active_param_multiple == 1.0  # no organ expert was evaluated

    # With the relay on, both costs add up. Per relayed row and cycle: K routed experts in each of the 4 zone
    # layers, K_fal falsifier experts in each of the 2 fork layers, and the organ's 2 experts at layer 4.
    relay = 2 * n * (4 * 4 + 2 * 4)
    assert telemetry("core=code", True).extra_expert_evals == relay
    busy = telemetry("core=logic", True)
    assert busy.extra_expert_evals == relay + 2 * n * 2 + pass0
    spent = busy.extra_expert_evals * cost.expert + 2 * n * 4 * cost.sublayer
    assert busy.active_param_multiple == pytest.approx(1.0 + spent / (n * cost.base_per_token))

    # Auto mode: every token carries some weight of every domain; under hard routing only the arg-max domain fires.
    assert telemetry("auto", False).extra_expert_evals == pass0
    scar.config.hard_mode_routing = True
    hard = telemetry("auto", False)
    logic = int((hard.domain == 0).sum())
    assert 0 < logic < n and hard.extra_expert_evals == 2 * 2 * logic
    scar.config.hard_mode_routing = False

    mask = torch.ones_like(ids)
    mask[1, 8:] = 0  # the multiple is per valid token; padded rows still pass through the organ
    with scar.session("core=logic", force_relay_mask=False), torch.no_grad():
        model32(input_ids=ids, attention_mask=mask)
    padded = scar.last_telemetry
    assert padded.extra_expert_evals == pass0 and int(padded.valid.sum()) == n - 4
    assert padded.active_param_multiple == pytest.approx(1.0 + pass0 * cost.expert / ((n - 4) * cost.base_per_token))

    scar.config.telemetry = False
    assert telemetry("core=logic", True) is None  # nothing is counted when telemetry is off


def test_telemetry_is_optional(model, ids):
    scar = attach(model, telemetry=False)
    randomize(scar, gates=True)
    with scar.session("strict_causal", debug=True):
        with_off = logits_of(model, ids)
    assert scar.last_telemetry is None and scar.last_outputs is not None and scar.last_trace is not None
    scar.config.telemetry = True
    with scar.session("strict_causal"):
        assert torch.equal(logits_of(model, ids), with_off)
    assert scar.last_telemetry is not None and scar.last_trace is None  # traces only on request


def test_last_outputs_are_differentiable_per_row_tensors(model32):
    ids = make_ids(2, 9)
    scar = attach(model32, t_max=3)
    randomize(scar, gates=True)
    scar.train()
    mask = torch.zeros(2, 9, dtype=torch.bool)
    mask[0, 3:7] = True
    mask[1, 5:] = True
    with scar.session("auto", force_relay_mask=mask):
        model32(input_ids=ids)
    out = scar.last_outputs
    g = int(mask.sum())
    assert isinstance(out, ScarOutputs) and out.num_rows == g and (out.batch_size, out.seq_len) == (2, 9)
    assert torch.equal(out.rows, mask.flatten().nonzero().flatten())  # row = b * T + t
    assert out.u0_all.shape == (2, 9) and out.mode_logits.shape == (2, 9, 5) and out.valid.all()
    assert torch.equal(out.u0, out.u0_all.flatten()[out.rows])
    for name in ("u_end", "d_clash", "active", "halt_weights"):
        assert getattr(out, name).shape == (3, g), name
    for name in ("u0", "brake_weight", "cycles", "verdict", "audited"):
        assert getattr(out, name).shape == (g,), name
    for name in ("u0_all", "mode_logits", "u0", "u_end", "d_clash", "halt_weights", "brake_weight"):
        assert getattr(out, name).requires_grad, f"{name} must carry a graph for the losses"
    dense = out.to_dense(out.final_d_clash(), fill=-1.0)
    assert dense.shape == (2, 9) and torch.equal(dense == -1.0, ~mask)
    assert out.expected_cycles().shape == (g,) and ((out.expected_cycles() >= 1) & (out.expected_cycles() <= 3)).all()

    (out.final_d_clash().mean() + out.u0_all.mean() + out.mode_logits.logsumexp(-1).mean()).backward()
    assert bool(scar.verdict.P.grad.any()) and bool(scar.falsifier.layer(5).bank.lora.B_d.grad.any())
    assert bool(scar.gate.proj.grad.any()) and bool(scar.mode_classifier.head.grad.any())
    assert all(p.grad is None for p in model32.parameters())


def test_outputs_without_relayed_rows(model, ids):
    scar = attach(model)
    with scar.session("fast"):
        logits_of(model, ids)
    out = scar.last_outputs
    assert out.num_rows == 0 and out.u0_all.shape == ids.shape
    assert out.d_clash.shape == (2, 0) and out.final_d_clash().shape == (0,) and out.cycles.dtype == torch.long
    assert scar.last_telemetry.summary()["mean_cycles"] == 0.0
    with scar.session("off"):
        logits_of(model, ids)
    assert scar.last_outputs is None and scar.last_telemetry is None


# ---------------------------------------------------------------------------------------------- dtypes and backends
def test_bfloat16_backbone_with_float32_adapter(ids):
    model = build_model(num_experts=32).to(torch.bfloat16)
    base = logits_of(model, ids)
    scar = attach(model)
    scar.add_organ("logic_plus", "logic")
    assert all(p.dtype == torch.float32 for p in scar.parameters())  # float32 master weights
    randomize(scar, gates=False)
    for mode in ("strict_causal", "core=logic"):
        with scar.session(mode, force_relay_mask=True):
            assert torch.equal(logits_of(model, ids), base)  # identity is exact in bf16 as well
    randomize(scar, gates=True)
    with scar.session("core=logic", force_relay_mask=True, debug=True):
        out = logits_of(model, ids)
    assert out.dtype == torch.bfloat16 and torch.isfinite(out.float()).all() and not torch.equal(out, base)
    trace = scar.last_trace
    assert trace.committed.dtype == torch.bfloat16 and trace.cycles[0].proposal.dtype == torch.bfloat16
    assert scar.last_outputs.d_clash.dtype == torch.float32 and scar.last_outputs.u0_all.dtype == torch.float32
    scar.train()
    with scar.session("auto", force_relay_mask=True):
        model(input_ids=ids).logits.float().pow(2).mean().backward()
    assert scar.rho.grad is not None and scar.rho.grad.dtype == torch.float32 and bool(scar.rho.grad)
    assert all(p.grad is None and p.dtype == torch.bfloat16 for p in model.parameters())


def test_expert_backends(model, ids):
    scar = attach(model)
    randomize(scar, gates=True)
    with scar.session("strict_causal"):
        grouped = logits_of(model, ids)
    model.set_experts_implementation("eager")
    with scar.session("strict_causal"):
        eager = logits_of(model, ids)
    assert (eager - grouped).abs().max() <= 1e-5
    scar.train()
    with scar.session("strict_causal"):
        model(input_ids=ids).logits.sum().backward()  # eager is supported for training
    model.set_experts_implementation("batched_mm")
    with scar.session("strict_causal"), pytest.raises(RuntimeError, match="experts implementation 'batched_mm'"):
        model(input_ids=ids)
    scar.eval()
    with scar.session("strict_causal"):
        assert (logits_of(model, ids) - grouped).abs().max() <= 1e-5  # inference still works on other backends


def test_gradient_checkpointing_is_rejected_in_training_mode(model, ids):
    scar = attach(model)
    randomize(scar, gates=True)
    with scar.session("strict_causal"):
        expected = logits_of(model, ids)
    enable = getattr(model, "activation_checkpointing_enable", None) or model.gradient_checkpointing_enable
    disable = getattr(model, "activation_checkpointing_disable", None) or model.gradient_checkpointing_disable
    enable()
    with scar.session("strict_causal"):
        assert torch.equal(logits_of(model, ids), expected)  # harmless while the adapter is in eval mode
    scar.train()
    with scar.session("strict_causal"), pytest.raises(RuntimeError, match="gradient checkpointing"):
        model(input_ids=ids)
    with scar.session("off"):
        logits_of(model, ids)  # pure base mode is never blocked
    disable()
    with scar.session("strict_causal"):
        model(input_ids=ids).logits.sum().backward()
    assert scar.rho.grad is not None
