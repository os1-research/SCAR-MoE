"""ROW_BRAKE_LEGACY C4: the hinge brake gate, decision rows (window / mask), the brake scope and the forced brake."""

from __future__ import annotations

import numpy
import pytest
import torch
from conftest import attach, attach_p2, build_model, logits_of, make_ids, randomize

from scar_moe import ScarConfig
from scar_moe.gate import decision_window_rows, select_relay_rows
from scar_moe.verdict import VERDICT_BRAKE, VERDICT_CONSENSUS, VERDICT_UNRESOLVED, EpistemicBrake


def critic(model, **overrides):
    """Critic-role adapter with random parameters, a live commit gate and a non-zero brake vector."""
    scar = attach_p2(model, **overrides)
    randomize(scar, gates=True)
    return scar


def run(scar, model, ids, force=True, **session):
    with scar.session(session.pop("mode", "auto"), force_relay_mask=force, debug=True, **session):
        return logits_of(model, ids)


def spread_thresholds(scar, model, ids, **session) -> torch.Tensor:
    """Put `tau_danger` at the median final `D_clash` of the relayed rows; returns those scores."""
    scar.config.tau_safe, scar.config.tau_danger = 0.0, 1.0
    run(scar, model, ids, **session)
    d = scar.last_outputs.final_d_clash().detach().clone()
    ordered = d.sort().values
    middle = ordered.numel() // 2
    scar.config.tau_danger = float(ordered[middle - 1] + ordered[middle]) / 2.0
    assert ordered[middle - 1] < ordered[middle], "the test needs distinct clash scores around the threshold"
    return d


# ---------------------------------------------------------------------------------------------- unit level
def test_hinge_gate_is_exactly_closed_at_and_below_tau_danger():
    d = torch.tensor([0.0, 0.3, 0.65, 0.66, 0.675, 0.7, 0.9], requires_grad=True)
    gate = EpistemicBrake.hinge(d, tau_danger=0.65, width=0.05)
    assert gate[:3].tolist() == [0.0, 0.0, 0.0]  # exactly 0 for D <= tau_danger
    assert torch.allclose(gate[3:], torch.tensor([0.2, 0.5, 1.0, 1.0]), atol=1e-5) and gate[5] == 1.0
    gate.sum().backward()
    slope = torch.tensor([0.0, 0.0, 0.0, 20.0, 20.0, 0.0, 0.0])  # 1 / width inside the ramp, flat outside
    assert torch.allclose(d.grad, slope, atol=1e-3)
    assert torch.equal(
        EpistemicBrake.gate(d.detach(), 0.65, kind="hinge", alpha_b=10.0, width=0.05), gate.detach()
    )
    sigmoid = EpistemicBrake.gate(d.detach(), 0.65, kind="sigmoid", alpha_b=10.0, width=0.05)
    assert torch.equal(sigmoid, EpistemicBrake.strength(d.detach(), 0.65, 10.0)) and bool((sigmoid > 0).all())
    with pytest.raises(ValueError, match="brake_gate"):
        EpistemicBrake.gate(d, 0.65, kind="step", alpha_b=10.0, width=0.05)
    brake = EpistemicBrake(state_size=8)
    with torch.no_grad():
        brake.v_brake.normal_()
    assert not bool(brake(gate[:3].detach(), kappa=3.0).any())  # a closed gate contributes exactly nothing


def test_brake_config_defaults_and_validation(model):
    cfg = ScarConfig.for_model(model)
    assert (cfg.brake_gate, cfg.brake_width, cfg.brake_scope) == ("hinge", 0.05, "decision")
    for overrides, match in (
        (dict(brake_gate="step"), "brake_gate"),
        (dict(brake_scope="some"), "brake_scope"),
        (dict(brake_width=0.0), "brake_width"),
    ):
        with pytest.raises(ValueError, match=match):
            ScarConfig.for_model(model, **overrides)


def test_decision_window_rows_handle_padding_on_either_side():
    assert decision_window_rows(2, 5, 2).view(2, 5).tolist() == [[False, False, False, True, True]] * 2
    left = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=torch.bool).flatten()
    assert decision_window_rows(2, 5, 2, left).view(2, 5).int().tolist() == [[0, 0, 0, 1, 1], [0, 0, 0, 1, 1]]
    right = torch.tensor([[1, 1, 1, 0, 0], [1, 0, 0, 0, 0]], dtype=torch.bool).flatten()
    assert decision_window_rows(2, 5, 2, right).view(2, 5).int().tolist() == [[0, 1, 1, 0, 0], [1, 0, 0, 0, 0]]
    assert decision_window_rows(2, 5, 9, right).view(2, 5).int().tolist() == [[1, 1, 1, 0, 0], [1, 0, 0, 0, 0]]
    assert decision_window_rows(1, 3, 9).all() and not decision_window_rows(2, 5, 0, left).any()
    assert not decision_window_rows(2, 5, 0).any()


def test_decision_rows_are_always_selected():
    u = torch.tensor([0.1, 0.6, 0.2, 0.9, 0.2, 0.3])
    valid = torch.tensor([True, True, True, True, True, False])
    marks = torch.tensor([True, False, False, False, True, True])
    chosen = select_relay_rows(u, 0.5, valid=valid, decision=marks)
    assert chosen.rows.tolist() == [0, 1, 3, 4] and chosen.deciding.tolist() == [True, False, False, False, True, False]
    assert select_relay_rows(u, 0.5, valid=valid, force=False, decision=marks).rows.tolist() == [0, 4]
    audit = torch.ones(6, dtype=torch.bool)
    audited = select_relay_rows(u, 0.5, valid=valid, audit=audit, decision=marks)
    assert audited.audited.tolist() == [False, False, True, False, False, False]  # decision rows are not "audited"
    assert select_relay_rows(u, 0.5).deciding is not None and not select_relay_rows(u, 0.5).deciding.any()
    # The memory valve of training subsamples the other rows only.
    big = torch.full((200,), 0.9)
    marks = torch.zeros(200, dtype=torch.bool)
    marks[:10] = True
    generator = torch.Generator().manual_seed(0)
    capped = select_relay_rows(big, 0.5, training=True, max_rows=25, decision=marks, generator=generator)
    assert capped.rows.numel() == 25 and capped.gated[:10].all()
    tight = select_relay_rows(big, 0.5, training=True, max_rows=4, decision=marks, generator=generator)
    assert tight.rows.tolist() == list(range(10))  # decision rows are kept even beyond the valve


# ---------------------------------------------------------------------------------------------- the hinge in the relay
@pytest.mark.parametrize("scope", ["decision", "all"])
def test_closed_hinge_is_an_exact_no_op_row_by_row(model32, scope):
    ids = make_ids(2, 10)
    scar = critic(model32, brake_scope=scope)
    everywhere = torch.ones(ids.shape, dtype=torch.bool)
    d = spread_thresholds(scar, model32, ids, decision_mask=everywhere)
    tau, width = scar.config.tau_danger, scar.config.brake_width
    closed = d <= tau  # in float32, as the gate compares
    assert closed.any() and (~closed).any()

    run(scar, model32, ids, decision_mask=everywhere)
    braked, outputs = scar.last_trace.committed, scar.last_outputs
    assert torch.allclose(outputs.brake_gate, torch.clamp((d - tau) / width, 0.0, 1.0), atol=1e-6)
    assert not bool(outputs.brake_gate[closed].any()) and bool(outputs.brake_gate[~closed].all())
    assert torch.equal(outputs.brake_gate, outputs.brake_weight)
    assert torch.equal(outputs.verdict == VERDICT_BRAKE, ~closed)  # verdict `brake` <=> the gate is open
    assert not (outputs.verdict[closed] == VERDICT_BRAKE).any()
    telemetry = scar.last_telemetry
    assert telemetry.summary()["brake_rows"] == int((~closed).sum()) == telemetry.summary()["verdict_brake"]
    assert torch.equal(telemetry.braked.flatten(), ~closed) and telemetry.summary()["decision_rows"] == ids.numel()
    assert torch.allclose(telemetry.brake_gate.flatten(), outputs.brake_gate)

    saved = scar.brake.v_brake.detach().clone()
    with torch.no_grad():
        scar.brake.v_brake.zero_()
    run(scar, model32, ids, decision_mask=everywhere)
    plain = scar.last_trace.committed
    assert torch.equal(braked[closed], plain[closed])  # rows with D <= tau_danger: bit-identical to a zero vector
    expected = plain[~closed] + scar.config.kappa * outputs.brake_gate[~closed, None] * saved
    assert torch.allclose(braked[~closed], expected, atol=1e-5)
    assert (braked[~closed] - plain[~closed]).abs().max() > 1e-3

    # Every row closed: the whole forward is the zero-vector forward, bit for bit.
    zero_logits = run(scar, model32, ids, decision_mask=everywhere)
    with torch.no_grad():
        scar.brake.v_brake.copy_(saved)
    scar.config.tau_danger = float(d.max())  # D <= tau_danger everywhere, with equality on one row
    assert torch.equal(run(scar, model32, ids, decision_mask=everywhere), zero_logits)
    assert not bool(scar.last_outputs.brake_gate.any()) and scar.last_telemetry.summary()["brake_rows"] == 0


def test_brake_scope_decision_restricts_the_brake_to_decision_rows(model32):
    ids = make_ids(2, 10)
    scar = critic(model32)
    assert scar.config.brake_scope == "decision"
    scar.config.tau_safe = scar.config.tau_danger = 0.0  # D > tau_danger on every row
    marks = torch.zeros(ids.shape, dtype=torch.bool)
    marks[0, 7:] = True
    marks[1, 8:] = True
    flat = marks.flatten()

    run(scar, model32, ids, decision_mask=marks)
    outputs, braked = scar.last_outputs, scar.last_trace.committed
    assert torch.equal(outputs.decision, flat) and torch.equal(outputs.brake_gate > 0, flat)
    assert torch.equal(outputs.verdict == VERDICT_BRAKE, flat)
    assert torch.equal(scar.last_telemetry.decision, marks) and scar.last_telemetry.summary()["decision_rows"] == 5
    run(scar, model32, ids, decision_mask=marks, ablate="brake")
    plain, quiet = scar.last_trace.committed, scar.last_outputs
    assert torch.equal(braked[~flat], plain[~flat]) and not torch.equal(braked[flat], plain[flat])
    assert not bool(quiet.brake_gate.any()) and not (quiet.verdict == VERDICT_BRAKE).any()

    without = run(scar, model32, ids)  # no decision rows in the forward: the brake cannot act at all
    assert not bool(scar.last_outputs.brake_gate.any()) and not scar.last_outputs.decision.any()
    assert torch.equal(without, run(scar, model32, ids, ablate="brake"))

    scar.config.brake_scope = "all"  # every relayed row may brake
    run(scar, model32, ids)
    assert bool(scar.last_outputs.brake_gate.all()) and (scar.last_outputs.verdict == VERDICT_BRAKE).all()
    assert scar.last_telemetry.summary()["brake_rows"] == ids.numel()


def test_decision_rows_are_forced_into_the_relay(model32):
    ids = make_ids(2, 10)
    attention = torch.ones(2, 10, dtype=torch.long)
    attention[1, 7:] = 0
    scar = critic(model32)
    with torch.no_grad():
        scar.gate.weight.mul_(0.01)
        scar.gate.bias.fill_(-4.0)  # u ~ 0.02: nothing is gated on its own
    marks = torch.zeros(ids.shape, dtype=torch.bool)
    marks[0, [1, 9]] = True
    marks[1, [5, 6, 8]] = True  # position 8 of the second sequence is padding

    def relayed(mode="auto", **session):
        with scar.session(mode, **session), torch.no_grad():
            model32(input_ids=ids, attention_mask=attention)
        return scar.last_telemetry

    assert not relayed().relayed.any()
    expected = marks & attention.bool()  # padding is never a decision row
    for extra in ({}, {"force_relay_mask": False}):
        telemetry = relayed(decision_mask=marks, **extra)
        assert torch.equal(telemetry.relayed, expected) and torch.equal(telemetry.decision, expected)
        assert torch.equal(telemetry.gated, expected) and not telemetry.audited.any()
        assert torch.equal(scar.last_outputs.decision, torch.ones(4, dtype=torch.bool))
    other = torch.zeros(ids.shape, dtype=torch.bool)
    other[0, 3] = True
    telemetry = relayed(decision_mask=marks, force_relay_mask=other)  # in addition to whatever else is relayed
    assert torch.equal(telemetry.relayed, expected | other) and torch.equal(telemetry.decision, expected)
    assert scar.last_outputs.decision.tolist() == [True, False, True, True, True]
    telemetry = relayed(decision_mask=marks, mode="strict_causal")
    assert torch.equal(telemetry.relayed, attention.bool()) and torch.equal(telemetry.decision, expected)

    scar.train()  # the training memory valve keeps them
    scar.config.relay_max_rows, scar.config.explore_prob = 5, 0.0
    telemetry = relayed(decision_mask=marks, mode="strict_causal")
    assert int(telemetry.relayed.sum()) == 5 and (telemetry.relayed & expected).sum() == 4


# ---------------------------------------------------------------------------------------------- decision window
def test_decision_window_marks_the_end_of_a_forward_that_starts_a_sequence(model32):
    ids = make_ids(2, 10)
    scar = critic(model32)
    with torch.no_grad():
        scar.gate.bias.fill_(-6.0)

    def decision(inputs, **kwargs):
        with scar.session("auto", decision_window=3), torch.no_grad():
            out = model32(input_ids=inputs, **kwargs)
        return scar.last_telemetry.decision, out

    marks, first = decision(ids, use_cache=True)
    assert marks.int().tolist() == [[0] * 7 + [1] * 3] * 2
    assert torch.equal(scar.last_telemetry.relayed, marks)  # relayed although the gate is closed
    left = torch.ones(2, 10, dtype=torch.long)
    left[1, :4] = 0
    assert decision(ids, attention_mask=left)[0].int().tolist() == [[0] * 7 + [1] * 3] * 2
    right = torch.ones(2, 10, dtype=torch.long)
    right[1, 6:] = 0
    assert decision(ids, attention_mask=right)[0].int().tolist() == [[0] * 7 + [1] * 3, [0, 0, 0, 1, 1, 1, 0, 0, 0, 0]]
    short = torch.zeros(2, 10, dtype=torch.long)
    short[0, :2] = 1
    short[1, 8:] = 1
    assert decision(ids, attention_mask=short)[0].int().tolist() == [[1, 1] + [0] * 8, [0] * 8 + [1, 1]]
    # Not a forward that starts a sequence: a continuation through the cache, or a single token.
    assert not decision(ids[:, :4], cache=first.cache, use_cache=True)[0].any()
    assert not decision(ids[:, :1])[0].any()
    assert not scar.last_telemetry.relayed.any()
    with scar.session("auto"), torch.no_grad():  # no window, no decision rows
        model32(input_ids=ids)
    assert not scar.last_telemetry.decision.any() and scar.last_telemetry.summary()["decision_rows"] == 0


@pytest.mark.parametrize("padding", ["left", "right", "none"])
def test_decision_window_through_generate(model32, padding):
    ids = make_ids(2, 9, seed=3)
    attention = torch.ones(2, 9, dtype=torch.long)
    if padding == "left":
        attention[1, :3] = 0
        expected = [[0] * 7 + [1, 1], [0] * 7 + [1, 1]]
    elif padding == "right":
        attention[1, 6:] = 0
        expected = [[0] * 7 + [1, 1], [0, 0, 0, 0, 1, 1, 0, 0, 0]]
    else:
        expected = [[0] * 7 + [1, 1]] * 2
    ids = ids * attention  # pad token 0
    kwargs = {} if padding == "none" else {"attention_mask": attention}
    scar = critic(model32)
    with torch.no_grad():
        scar.gate.bias.fill_(-6.0)  # the gate relays nothing: whatever is relayed is a decision row
    scar.config.tau_safe = scar.config.tau_danger = 0.0  # ... and its brake gate is open
    seen = []
    handle = model32.model.register_forward_hook(lambda m, a, o: seen.append((scar.last_telemetry, scar.last_outputs)))
    with scar.session("auto", decision_window=2):
        generated = model32.generate(ids, max_new_tokens=4, do_sample=False, **kwargs)
    handle.remove()
    assert generated.shape == (2, 13) and len(seen) == 4
    prompt, prompt_outputs = seen[0]
    assert prompt.decision.int().tolist() == expected  # the last K non-padding positions of the prompt
    assert torch.equal(prompt.relayed, prompt.decision) and torch.equal(prompt.valid, attention.bool())
    assert prompt_outputs.decision.all() and bool(prompt_outputs.brake_gate.all())
    assert prompt.summary()["decision_rows"] == 4 == prompt.summary()["brake_rows"]
    for step, _ in seen[1:]:  # later decoding steps have no decision rows, hence no brake
        assert step.decision.shape == (2, 1) and not step.decision.any() and not step.relayed.any()
        assert step.summary()["brake_rows"] == 0
    # The brake acted on the prompt and so on what is generated; closing it gives the un-braked continuation.
    with scar.session("auto", decision_window=2, ablate="brake"):
        unbraked = model32.generate(ids, max_new_tokens=4, do_sample=False, **kwargs)
    with scar.session("auto", ablate="brake"):
        plain = model32.generate(ids, max_new_tokens=4, do_sample=False, **kwargs)
    with scar.session("auto", decision_window=2), torch.no_grad():
        braked_logits = model32(input_ids=ids, **kwargs).logits
    with scar.session("auto", decision_window=2, ablate="brake"), torch.no_grad():
        unbraked_logits = model32(input_ids=ids, **kwargs).logits
    assert (braked_logits - unbraked_logits).abs().max() > 1e-3
    assert unbraked.shape == plain.shape == generated.shape


def test_decision_mask_and_window_validation(model, ids):
    scar = attach_p2(model)
    marks = torch.ones(ids.shape, dtype=torch.bool)
    for kwargs, error, match in (
        (dict(decision_window=-1), ValueError, "decision_window"),
        (dict(decision_window=1.5), ValueError, "decision_window"),
        (dict(decision_window=True), ValueError, "decision_window"),
        (dict(decision_mask=torch.ones(4, dtype=torch.bool)), ValueError, "decision_mask"),
        (dict(decision_mask=[[True]]), ValueError, "decision_mask"),
        (dict(decision_window=2, decision_mask=marks), ValueError, "one of them"),
        (dict(mode="fast", decision_window=2), ValueError, "never runs the relay"),
        (dict(mode="fast", decision_mask=marks), ValueError, "never runs the relay"),
        (dict(brake_force=True), ValueError, "brake_force"),
    ):
        with pytest.raises(error, match=match):
            with scar.session(**kwargs):
                pass
    with scar.session("auto", decision_mask=torch.ones(3, 3, dtype=torch.bool)):
        with pytest.raises(ValueError, match="decision_mask has shape"):
            logits_of(model, ids)
    assert scar._state is None
    for kwargs in (dict(decision_window=0), dict(decision_window=None), dict(mode="off", decision_window=2)):
        with scar.session(**kwargs):
            logits_of(model, ids)  # 0 / None switch the window off; mode `off` ignores everything
    with scar.session("auto", decision_window=torch.tensor(3).item()), torch.no_grad():
        model(input_ids=ids)
    assert int(scar.last_telemetry.decision.sum()) == 2 * 3
    with scar.session("auto", decision_window=numpy.int64(2)), torch.no_grad():  # any integral type
        model(input_ids=ids)
    assert int(scar.last_telemetry.decision.sum()) == 2 * 2
    with scar.session("auto", decision_mask=marks.long()):  # any 0 / 1 tensor of the right shape
        logits_of(model, ids)
    assert scar.last_telemetry.decision.all()


# ---------------------------------------------------------------------------------------------- forced brake
@pytest.mark.parametrize("scope", ["decision", "all"])
@pytest.mark.parametrize("train", [False, True])
def test_brake_force_opens_the_gate_on_decision_rows_only(model32, scope, train):
    ids = make_ids(2, 10)
    scar = critic(model32, brake_scope=scope)
    marks = torch.zeros(ids.shape, dtype=torch.bool)
    marks[:, -3:] = True
    flat = marks.flatten()
    spread_thresholds(scar, model32, ids)
    scar.train(train)

    with scar.session("auto", force_relay_mask=True, decision_mask=marks), torch.no_grad():
        model32(input_ids=ids)
    natural = scar.last_outputs.brake_gate.clone()
    with scar.session("auto", force_relay_mask=True, decision_mask=marks, brake_force=True), torch.no_grad():
        model32(input_ids=ids)
    outputs = scar.last_outputs
    assert torch.equal(outputs.brake_gate[flat], torch.ones(6))  # fully open, whatever D_clash says
    assert torch.equal(outputs.brake_gate[~flat], natural[~flat])  # the other rows keep their own gate
    assert (outputs.verdict[flat] == VERDICT_BRAKE).all()
    if scope == "decision":
        assert not bool(natural[~flat].any())
    else:
        assert bool(natural[~flat].any()) and not bool(natural[~flat].all())
    assert torch.equal(outputs.brake_weight, outputs.brake_gate)
    assert scar.last_telemetry.summary()["brake_rows"] == int((outputs.brake_gate > 0).sum())
    with scar.session("auto", force_relay_mask=True, decision_mask=marks, brake_force=True, ablate="brake"):
        logits_of(model32, ids)
    assert not bool(scar.last_outputs.brake_gate.any())  # the ablation wins over the force


def test_brake_force_trains_the_brake_vector_alone(model32):
    """Stage 4: the gate forced open on the decision rows of the chosen sequences, a loss on what follows."""
    ids = make_ids(2, 10)
    scar = attach_p2(model32, explore_prob=0.0)  # v_brake = 0, falsifier untrained; no exploration rows
    with torch.no_grad():
        scar.rho.fill_(0.3)
    marks = torch.zeros(ids.shape, dtype=torch.bool)
    marks[0, 4:7] = True  # the first sequence only (e.g. the ill-posed example of a pair)
    scar.train()
    for ablate in ((), ("falsifier",)):  # the forced brake does not need the critic at all
        scar.zero_grad()
        with scar.session("auto", decision_mask=marks, brake_force=True, ablate=ablate):
            loss = model32(input_ids=ids, labels=ids).loss
        assert torch.equal(scar.last_outputs.brake_gate, torch.ones(3))
        assert torch.equal(scar.last_outputs.rows, marks.flatten().nonzero().flatten())
        loss.backward()
        assert bool(scar.brake.v_brake.grad.any())
        critic_grads = [p.grad for name, p in scar.named_parameters() if name.startswith(("falsifier.", "verdict."))]
        assert all(grad is None or not bool(grad.any()) for grad in critic_grads)
    with torch.no_grad():
        scar.brake.v_brake.normal_(std=0.5, generator=torch.Generator().manual_seed(0))
    scar.eval()
    with scar.session("auto", decision_mask=marks, brake_force=True):
        forced = logits_of(model32, ids)
    with scar.session("auto", decision_mask=marks):
        natural = logits_of(model32, ids)
    assert torch.equal(forced[1], natural[1])  # the other sequence has no decision rows: untouched
    assert torch.equal(forced[0, :4], natural[0, :4]) and (forced[0, 4:] - natural[0, 4:]).abs().max() > 1e-3


# ---------------------------------------------------------------------------------------------- training mode
def test_training_uses_the_same_hinge_as_an_expectation_over_cycles(model32):
    ids = make_ids(2, 10)
    scar = critic(model32, t_max=3)
    everywhere = torch.ones(ids.shape, dtype=torch.bool)
    spread_thresholds(scar, model32, ids, decision_mask=everywhere, soft=True)
    scar.config.brake_width = 0.2
    scar.train()
    with scar.session("auto", force_relay_mask=True, decision_mask=everywhere, debug=True):
        model32(input_ids=ids)
    outputs, trace, cfg = scar.last_outputs, scar.last_trace, scar.config
    gates = torch.stack([EpistemicBrake.hinge(c.d_clash, cfg.tau_danger, cfg.brake_width) for c in trace.cycles])
    expected = (outputs.halt_weights.detach() * gates).sum(0)  # sum_t p_t * g(D_t): the hard rule in expectation
    assert torch.allclose(outputs.brake_gate, expected, atol=1e-6)
    assert ((gates > 0) & (gates < 1)).any(), "the test needs rows inside the ramp"
    assert torch.equal(outputs.verdict == VERDICT_BRAKE, outputs.brake_gate > 0)
    brake = cfg.kappa * outputs.brake_gate.detach()[:, None] * scar.brake.v_brake.detach()
    mixture = sum(p[:, None] * c.proposal for p, c in zip(outputs.halt_weights.detach(), trace.cycles))
    commit = trace.h_end0 + scar.rho.detach() * (mixture - trace.h_end0) + brake
    assert torch.allclose(trace.committed, commit, atol=1e-5)
    # Differentiable in D_clash inside the ramp: a loss on the gate reaches the critic (and only the critic).
    outputs.brake_gate.sum().backward()
    assert bool(scar.verdict.P.grad.any()) and scar.exit_probe.weight.grad is None and scar.rho.grad is None
    # Outside the ramp the gate is flat.
    scar.zero_grad()
    scar.config.tau_danger = 1.0
    with scar.session("auto", force_relay_mask=True, decision_mask=everywhere):
        model32(input_ids=ids)
    scar.last_outputs.brake_gate.sum().backward()
    assert not bool(scar.last_outputs.brake_gate.any()) and not bool(scar.verdict.P.grad.any())

    scar.config.halt_train, scar.config.tau_danger = "sample", 0.0  # one sampled cycle per row: its own gate
    scar.seed(4)
    with scar.session("auto", force_relay_mask=True, decision_mask=everywhere, debug=True), torch.no_grad():
        model32(input_ids=ids)
    outputs, trace = scar.last_outputs, scar.last_trace
    gates = torch.stack([EpistemicBrake.hinge(c.d_clash, 0.0, cfg.brake_width) for c in trace.cycles])
    assert all(any(torch.isclose(g, row) for g in column) for row, column in zip(outputs.brake_gate, gates.T))


def test_strict_causal_tightens_the_hinge_threshold(model32):
    ids = make_ids(2, 10)
    scar = critic(model32, brake_scope="all")
    d = spread_thresholds(scar, model32, ids)
    scar.config.tau_danger = float(d.max()) + 0.01
    run(scar, model32, ids)
    assert not bool(scar.last_outputs.brake_gate.any())
    run(scar, model32, ids, force=None, mode="strict_causal")
    tightened = scar.config.tau_danger * scar.config.strict_danger_scale
    expected = torch.clamp((d - tightened) / scar.config.brake_width, 0.0, 1.0)
    assert bool(expected.any()) and torch.allclose(scar.last_outputs.brake_gate, expected, atol=1e-6)


# ---------------------------------------------------------------------------------------------- coupled role
def test_hinge_and_decision_scope_in_the_coupled_role(model32):
    """The legacy decision table with the new gate: brake at T_max only, and only where the brake may act."""
    ids = make_ids(2, 10)
    scar = attach(model32, brake_gate="hinge", brake_scope="decision")
    assert scar.config.falsifier_role == "coupled"
    randomize(scar, gates=True)
    scar.config.tau_safe, scar.config.tau_danger = 0.0, 0.0  # no consensus; D >= tau_danger everywhere
    marks = torch.zeros(ids.shape, dtype=torch.bool)
    marks[:, -2:] = True
    flat = marks.flatten()
    run(scar, model32, ids, decision_mask=marks)
    outputs, trace = scar.last_outputs, scar.last_trace
    gate = EpistemicBrake.hinge(trace.cycles[-1].d_clash, 0.0, scar.config.brake_width)
    assert torch.allclose(outputs.brake_weight[flat], gate[flat], atol=1e-6)
    assert not bool(outputs.brake_weight[~flat].any())
    assert (outputs.verdict[flat] == VERDICT_BRAKE).all()
    assert (outputs.verdict[~flat] == VERDICT_UNRESOLVED).all()  # no brake verdict where the brake cannot act
    run(scar, model32, ids)  # no decision rows: never a brake
    assert not bool(scar.last_outputs.brake_weight.any()) and not (scar.last_outputs.verdict == VERDICT_BRAKE).any()
    run(scar, model32, ids, decision_mask=marks, ablate="brake")  # ablated: no brake term, no brake verdict
    assert not bool(scar.last_outputs.brake_weight.any()) and not (scar.last_outputs.verdict == VERDICT_BRAKE).any()
    scar.config.tau_safe = scar.config.tau_danger = 1.0  # consensus after the first cycle: the table does not brake
    with torch.no_grad():
        scar.exit_probe.weight.zero_()
        scar.exit_probe.bias.fill_(-4.0)
    run(scar, model32, ids, decision_mask=marks)
    assert (scar.last_outputs.verdict == VERDICT_CONSENSUS).all() and not bool(scar.last_outputs.brake_weight.any())
    run(scar, model32, ids, decision_mask=marks, brake_force=True)  # ... unless the gate is forced
    assert torch.equal(scar.last_outputs.brake_weight, flat.float())
    assert torch.equal(scar.last_outputs.brake_gate, flat.float())
    assert torch.equal(scar.last_outputs.verdict == VERDICT_BRAKE, flat)  # verdict `brake` where it was applied


def test_coupled_legacy_brake_is_unchanged(model32):
    """Sigmoid gate on every relayed row at T_max: what a package saved before legacy runs."""
    ids = make_ids(2, 10)
    scar = attach(model32)
    assert (scar.config.brake_gate, scar.config.brake_scope) == ("sigmoid", "all")
    randomize(scar, gates=True)
    scar.config.tau_safe = scar.config.tau_danger = 0.0
    run(scar, model32, ids)
    outputs, trace = scar.last_outputs, scar.last_trace
    strength = torch.sigmoid(scar.config.alpha_b * trace.cycles[-1].d_clash)
    assert torch.allclose(outputs.brake_weight, strength, atol=1e-6) and (outputs.verdict == VERDICT_BRAKE).all()
    assert torch.allclose(outputs.brake_gate, strength, atol=1e-6) and not outputs.decision.any()
    assert scar.last_telemetry.summary()["brake_rows"] == ids.numel()
    base = build_model(num_experts=32)
    assert not torch.equal(run(scar, model32, ids), logits_of(base, ids))
