"""docs/ADDITIVE_LEGACY.md, section A: the brake pooled per sequence (A1), the critic on decision rows only (A2), the brake as
a signal (A3), the relay on decision rows only (A4), the zero-init bridge (A5), anti-repeat off (A6) and the
per-sequence outputs (A7). `attach_p3` builds what `ScarConfig.for_model` gives new adapters: among the rest, no
anti-repeat term. A test that needs the penalty asks for it by name."""

from __future__ import annotations

import dataclasses
import importlib
import io
import json
import math
import re
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from conftest import (
    ROW_BRAKE_LEGACY,
    ZONE,
    attach_p2,
    attach_p3,
    balance_gate,
    build_model,
    logits_of,
    make_ids,
    randomize,
    step_decode,
    zero_init_names,
)

from safetensors.torch import load_file, save_file

from scar_moe import ScarConfig, ScarMoE
from scar_moe.config import (
    ANTI_REPEAT_MODES,
    BRAKE_ACTIONS,
    BRAKE_POOLS,
    BRIDGE_INITS,
    CRITIC_SCOPES,
    LEGACY_DEFAULTS,
    RELAY_SCOPES,
)
from scar_moe.relay import LatentBridge, LatentRelay, RelayOptions, group_mean
from scar_moe.verdict import VERDICT_BRAKE, EpistemicBrake

ADDITIVE_LEGACY_FIELDS = ("brake_pool", "critic_scope", "brake_action", "relay_scope", "bridge_init")
CRITIC = ("falsifier.", "verdict.P", "verdict.Q")
ANSWER_PATH = ("rho", "bridge.", "gate.", "exit_probe.", "relay_organ.", "aim.", "anti_repeat.")


def live(model, **overrides):
    """A legacy adapter with every parameter random, a live commit gain and a non-zero brake vector."""
    scar = attach_p3(model, **overrides)
    randomize(scar, gates=True)
    return scar


def run(scar, model, ids, mode="auto", **session):
    with scar.session(mode, debug=True, **session):
        return logits_of(model, ids)


def window(ids: torch.Tensor, k: int) -> torch.Tensor:
    """Decision mask of the last `k` positions of every sequence."""
    mask = torch.zeros(ids.shape, dtype=torch.bool)
    mask[:, -k:] = True
    return mask


def by_sequence(outputs, values: torch.Tensor) -> list[torch.Tensor]:
    """`values (G,)` of the decision rows of each sequence."""
    sequence = outputs.rows // outputs.seq_len
    return [values[outputs.decision & (sequence == b)] for b in range(outputs.batch_size)]


def closed_scores(scar, model, ids, **session) -> list[torch.Tensor]:
    """Final `D_clash` of the decision rows of every sequence, read with the brake closed (it never depends on the
    thresholds in the critic role)."""
    scar.config.tau_safe, scar.config.tau_danger = 0.0, 1.0
    run(scar, model, ids, **session)
    outputs = scar.last_outputs
    assert not bool(outputs.brake_gate.any())
    return by_sequence(outputs, outputs.final_d_clash().detach().clone())


def same(a: torch.Tensor, b: torch.Tensor) -> bool:
    """`torch.equal` that takes NaN in the same places as equal (rows without a critic value)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if not a.is_floating_point():
        return torch.equal(a, b)
    return torch.equal(torch.isnan(a), torch.isnan(b)) and torch.equal(torch.nan_to_num(a), torch.nan_to_num(b))


def grad_sum(parameter) -> float:
    return 0.0 if parameter.grad is None else float(parameter.grad.abs().sum())


def gradients(scar, prefixes: tuple[str, ...]) -> dict[str, float]:
    return {name: grad_sum(p) for name, p in scar.named_parameters() if name.startswith(prefixes)}


# ---------------------------------------------------------------------------------------------- config
def test_additive_legacy_fields_defaults_choices_and_legacy_values(model):
    config = ScarConfig.for_model(model)
    assert {name: getattr(config, name) for name in (*ADDITIVE_LEGACY_FIELDS, "anti_repeat_mode")} == {
        "brake_pool": "sequence",
        "critic_scope": "decision",
        "brake_action": "steer",
        "relay_scope": "gate",
        "bridge_init": "zero",
        "anti_repeat_mode": "off",  # a default-built adapter is the identity relay
    }
    plain = ScarConfig(8, 64, 16, 4)  # the dataclass defaults are the new ones too
    assert (plain.brake_pool, plain.anti_repeat_mode) == ("sequence", "off")
    for mode in ("penalty", "exclusive"):  # the second opinion stays available as a setting
        assert ScarConfig.for_model(model, anti_repeat_mode=mode).anti_repeat_mode == mode
    assert (BRAKE_POOLS, CRITIC_SCOPES) == (("sequence", "row"), ("decision", "all"))
    assert BRAKE_ACTIONS == ("steer", "signal")
    assert (RELAY_SCOPES, BRIDGE_INITS) == (("gate", "decision"), ("zero", "legacy"))
    assert ANTI_REPEAT_MODES == ("penalty", "exclusive", "off")
    # What a saved config without a field means (the table of docs/ADDITIVE_LEGACY.md, on top of the legacy entries).
    assert {name: LEGACY_DEFAULTS[name] for name in (*ADDITIVE_LEGACY_FIELDS, "anti_repeat_mode")} == ROW_BRAKE_LEGACY == {
        "brake_pool": "row",
        "critic_scope": "all",
        "brake_action": "steer",
        "relay_scope": "gate",
        "bridge_init": "legacy",
        "anti_repeat_mode": "penalty",
    }
    for name in (*ADDITIVE_LEGACY_FIELDS, "anti_repeat_mode"):
        with pytest.raises(ValueError, match=name):
            ScarConfig.for_model(model, **{name: "bogus"})
    assert ScarConfig.for_model(model, anti_repeat_mode="off", brake_action="signal").brake_action == "signal"
    # Round trip: a legacy record carries its fields; a record without them is a legacy adapter.
    record = config.to_dict()
    assert ScarConfig.from_dict(record) == config
    older = ScarConfig.from_dict({k: v for k, v in record.items() if k not in ADDITIVE_LEGACY_FIELDS})
    assert {name: getattr(older, name) for name in ADDITIVE_LEGACY_FIELDS} == {name: ROW_BRAKE_LEGACY[name] for name in ADDITIVE_LEGACY_FIELDS}
    assert (older.falsifier_role, older.brake_gate, older.brake_scope) == ("critic", "hinge", "decision")
    assert older.anti_repeat_mode == "off"  # the record says so; only a record without the field means "penalty"
    bare = {k: v for k, v in record.items() if k not in (*ADDITIVE_LEGACY_FIELDS, "anti_repeat_mode")}
    assert ScarConfig.from_dict(bare).anti_repeat_mode == "penalty"


def test_pooled_brake_and_scoped_critic_need_a_critic_with_a_decision_scoped_hinge_brake(model):
    # A1: the pool is taken over the decision rows the critic scores.
    with pytest.raises(ValueError, match="brake_pool='sequence'.*falsifier_role='critic'"):
        ScarConfig.for_model(model, falsifier_role="coupled")
    with pytest.raises(ValueError, match="brake_pool='sequence'.*brake_scope='decision'"):
        ScarConfig.for_model(model, brake_scope="all")
    # ... and its gate must be able to close: a sigmoid never does, every scored sequence would carry an alarm.
    with pytest.raises(ValueError, match="brake_pool='sequence' needs brake_gate='hinge'"):
        ScarConfig.for_model(model, brake_gate="sigmoid")
    assert ScarConfig.for_model(model, brake_gate="sigmoid", brake_pool="row").brake_gate == "sigmoid"
    legacy = ScarConfig.from_dict({k: v for k, v in ScarConfig.for_model(model).to_dict().items()
                                   if k not in (*ADDITIVE_LEGACY_FIELDS, "falsifier_role", "brake_gate", "brake_scope")})
    assert (legacy.brake_pool, legacy.brake_gate, legacy.falsifier_role) == ("row", "sigmoid", "coupled")
    # A2: a critic that runs on decision rows only cannot serve a brake that acts on every row.
    with pytest.raises(ValueError, match="critic_scope='decision'.*brake_scope='decision'"):
        ScarConfig.for_model(model, brake_scope="all", brake_pool="row")
    assert ScarConfig.for_model(model, brake_scope="all", brake_pool="row", critic_scope="all").brake_scope == "all"
    assert ScarConfig.for_model(model, brake_pool="row").critic_scope == "decision"  # every other mix is allowed
    assert ScarConfig.for_model(model, critic_scope="all").brake_pool == "sequence"
    # ... and `critic_scope` is ignored in the coupled role, whatever the brake scope.
    for scope in ("decision", "all"):
        coupled = ScarConfig.for_model(model, falsifier_role="coupled", brake_pool="row", brake_scope=scope)
        assert coupled.critic_scope == "decision"

    # The fields are read at every forward, so a live config is checked there as well.
    ids = make_ids(1, 6)
    scar = attach_p3(model)
    scar.config.brake_scope = "all"
    with pytest.raises(ValueError, match="brake_pool='sequence'"), scar.session("auto", force_relay_mask=True):
        logits_of(model, ids)
    scar.config.brake_pool = "row"
    with pytest.raises(ValueError, match="critic_scope='decision'"), scar.session("auto", force_relay_mask=True):
        logits_of(model, ids)
    scar.config.critic_scope = "all"
    with scar.session("auto", force_relay_mask=True):
        logits_of(model, ids)
    assert not torch.isnan(scar.last_outputs.d_clash).any()  # the critic of every relayed row
    scar.config.brake_scope, scar.config.brake_pool, scar.config.brake_gate = "decision", "sequence", "sigmoid"
    with pytest.raises(ValueError, match="brake_gate='hinge'"), scar.session("auto", force_relay_mask=True):
        logits_of(model, ids)
    # The relay refuses the pool by itself as well (it is given resolved options, not the config).
    options = scar._relay_options
    scar._relay_options = lambda state: dataclasses.replace(options(state), brake_gate="sigmoid")
    scar.config.brake_gate = "hinge"
    with pytest.raises(ValueError, match="brake_gate='hinge'"), scar.session("auto", force_relay_mask=True):
        logits_of(model, ids)
    del scar._relay_options
    with scar.session("auto", force_relay_mask=True):
        logits_of(model, ids)


# ---------------------------------------------------------------------------------------------- A1: pooled gate
@pytest.mark.parametrize("halting", ["hard", "soft"])
def test_pooled_gate_is_the_gate_of_the_mean_and_one_per_sequence(model32, halting):
    ids = make_ids(3, 10)
    scar = live(model32)
    balance_gate(scar, model32, ids)  # some rows outside the decision rows are relayed too
    mask = window(ids, 4)
    session = {"decision_mask": mask, "soft": halting == "soft"}
    scores = closed_scores(scar, model32, ids, **session)
    means = torch.stack([d.mean() for d in scores])
    order = means.argsort(descending=True)
    top, second = int(order[0]), int(order[1])
    assert means[top] - means[second] > 1e-4, "the test needs two sequences with distinct scores"

    # Two sequences on both sides of the threshold in one batch.
    tau = float(means[top] + means[second]) / 2.0
    scar.config.tau_danger = tau
    run(scar, model32, ids, **session)
    outputs, config = scar.last_outputs, scar.config
    sequence = outputs.rows // outputs.seq_len
    assert outputs.num_rows > int(mask.sum()) and int(outputs.decision.sum()) == int(mask.sum())
    assert torch.equal(outputs.to_dense(outputs.decision.float()).bool(), mask)
    assert outputs.brake_score.shape == (3,) and outputs.brake_score.dtype == torch.float32
    assert torch.allclose(outputs.brake_score, means, atol=1e-6)  # the mean of `final_d_clash` over decision rows
    assert torch.allclose(
        outputs.brake_score, torch.stack([d.mean() for d in by_sequence(outputs, outputs.final_d_clash())]), atol=1e-6
    )
    expected = EpistemicBrake.gate(
        outputs.brake_score, tau, kind=config.brake_gate, alpha_b=config.alpha_b, width=config.brake_width
    )
    assert expected[top] > 0 and not bool(expected[order[1:]].any())
    for b in range(3):
        mine = outputs.decision & (sequence == b)
        assert int(mine.sum()) == 4
        assert torch.equal(outputs.brake_gate[mine], expected[b].expand(4))  # the gate of the score, on every row
    assert not bool(outputs.brake_gate[~outputs.decision].any())  # nothing outside the decision rows
    assert outputs.brake_alarm.tolist() == [b == top for b in range(3)]
    assert torch.equal(outputs.verdict == VERDICT_BRAKE, outputs.decision & (sequence == top))
    assert torch.equal(outputs.brake_weight, outputs.brake_gate)
    summary = scar.last_telemetry.summary()
    assert (summary["brake_alarms"], summary["brake_rows"], summary["scored_sequences"]) == (1, 4, 3)
    assert summary["mean_brake_score"] == pytest.approx(float(means.mean()), abs=1e-6)
    assert torch.equal(scar.last_telemetry.brake_alarm, outputs.brake_alarm)

    # One decision per sequence is not the per-row decision: a sequence whose mean stays below the threshold
    # while one of its rows is above it brakes nowhere when pooled, and on that row with `brake_pool="row"`.
    spread = torch.stack([d.max() - d.mean() for d in scores])
    wide = int(spread.argmax())
    assert spread[wide] > 1e-4
    scar.config.tau_danger = float(scores[wide].max() + scores[wide].mean()) / 2.0
    run(scar, model32, ids, **session)
    pooled = scar.last_outputs
    assert not bool(pooled.brake_alarm[wide]) and not bool(pooled.brake_gate[sequence == wide].any())
    scar.config.brake_pool = "row"
    run(scar, model32, ids, **session)
    rows = scar.last_outputs
    mine = rows.decision & (sequence == wide)
    opened = by_sequence(rows, rows.brake_gate)[wide] > 0
    assert opened.any()  # some of its rows open the gate, each for itself
    if halting == "hard":  # exactly the rows whose own score is above the threshold (soft: in some cycle)
        assert torch.equal(opened, scores[wide] > scar.config.tau_danger) and not opened.all()
    assert bool(rows.brake_alarm[wide]) and torch.equal(rows.verdict[mine] == VERDICT_BRAKE, opened)
    assert torch.allclose(rows.brake_score, pooled.brake_score, atol=1e-6)  # the published score is the same
    for b in range(3):  # with `row`, the alarm is: any decision row of the sequence
        assert bool(rows.brake_alarm[b]) == bool(by_sequence(rows, rows.brake_gate)[b].any())


def test_pooled_score_follows_the_committed_cycle_when_halting_is_sampled(model32):
    """`halt_train="sample"` commits one cycle per row; the pooled score reads `D_clash` of that cycle."""
    ids = make_ids(2, 8)
    scar = live(model32, halt_train="sample", commit_weighting="hard")
    with torch.no_grad():
        scar.exit_probe.weight.zero_()
        scar.exit_probe.bias.zero_()  # u_end = 0.5 = tau_loop: either cycle is drawn with probability 1/2
        scar.rho.fill_(1.0)
    scar.config.tau_safe, scar.config.tau_danger = 0.0, 1.0
    scar.train()
    scar.seed(4)
    everywhere = torch.ones(ids.shape, dtype=torch.bool)
    run(scar, model32, ids, decision_mask=everywhere)
    outputs, trace = scar.last_outputs, scar.last_trace
    fused = torch.stack([cycle.fused for cycle in trace.cycles])  # (2, G, hc*d); every row runs both cycles
    drawn = (fused - trace.committed.float()).abs().amax(dim=-1).argmin(dim=0)  # the cycle each row committed
    assert set(drawn.tolist()) == {0, 1}, "the test needs rows committing either cycle"
    sampled = outputs.d_clash.gather(0, drawn.unsqueeze(0)).squeeze(0)
    expected = torch.stack([d.mean() for d in by_sequence(outputs, sampled)])
    assert torch.allclose(outputs.brake_score, expected, atol=1e-6)
    mixture = torch.stack([d.mean() for d in by_sequence(outputs, outputs.final_d_clash())])
    assert not torch.allclose(outputs.brake_score, mixture, atol=1e-4)  # not the expectation over the cycles


@pytest.mark.parametrize("train", [False, True])
def test_pooled_gate_is_differentiable_and_reaches_the_critic_only(model32, train):
    ids = make_ids(2, 10)
    scar = live(model32, relay_organ_experts=4, aim_rank=4)
    mask = window(ids, 3)
    scores = closed_scores(scar, model32, ids, decision_mask=mask, force_relay_mask=True, soft=train)
    means = torch.stack([d.mean() for d in scores])
    # Sequence 0 half-way up the ramp of the hinge, where the gate has a slope.
    scar.config.tau_danger = float(means[0]) - scar.config.brake_width / 2.0
    scar.train(train)
    for loss_on in ("brake_score", "brake_gate"):
        scar.zero_grad()
        with scar.session("auto", decision_mask=mask, force_relay_mask=True):
            model32(input_ids=ids)
        outputs = scar.last_outputs
        assert outputs.brake_gate[outputs.decision][0].item() == pytest.approx(0.5, abs=1e-3)
        getattr(outputs, loss_on).sum().backward()
        critic = gradients(scar, CRITIC)
        assert critic and all(value > 0 for value in critic.values()), (loss_on, critic)
        assert not any(gradients(scar, ANSWER_PATH).values()), loss_on  # nothing for the answer path
        assert grad_sum(scar.brake.v_brake) == 0.0
    # ... and the language-model loss, with the gate open, gives the critic nothing (I8).
    scar.zero_grad()
    with scar.session("auto", decision_mask=mask, force_relay_mask=True):
        loss = model32(input_ids=ids, labels=ids).loss
    assert bool(scar.last_outputs.brake_alarm[0])
    loss.backward()
    assert not any(gradients(scar, CRITIC).values())
    assert grad_sum(scar.rho) > 0 and grad_sum(scar.brake.v_brake) > 0 and grad_sum(scar.bridge.beta) > 0


def test_sequence_gate_gives_exactly_zero_for_a_non_finite_score_whatever_the_gate():
    """The rule of the pooled gate itself, for either gate function (the config only lets the hinge reach it)."""
    score = torch.tensor([0.9, float("nan"), 0.2, float("inf"), 0.66], requires_grad=True)
    for kind in ("hinge", "sigmoid"):
        options = RelayOptions(2, 1, 0.5, 0.35, 0.65, 1.0, 1.0, 10.0, 0.1, False, brake_gate=kind, brake_width=0.05)
        gate = LatentRelay._sequence_gate(score, options)
        expected = EpistemicBrake.gate(score.detach(), 0.65, kind=kind, alpha_b=10.0, width=0.05)
        assert gate[[1, 3]].tolist() == [0.0, 0.0] and torch.equal(gate[[0, 2, 4]], expected[[0, 2, 4]]), kind
        assert gate[0] > 0.9 and gate[4] > 0  # an open gate stays what the gate function says
        (grad,) = torch.autograd.grad(gate.sum(), score)
        assert torch.isfinite(grad).all() and grad[[1, 3]].tolist() == [0.0, 0.0], kind  # nor a NaN gradient
        assert grad[4] > 0


@pytest.mark.parametrize("halting", ["hard", "soft"])
def test_pooled_brake_fails_closed_and_can_be_forced(model32, halting):
    ids = make_ids(2, 10)
    scar = live(model32)
    mask = window(ids, 3)
    session = {"decision_mask": mask, "force_relay_mask": True, "soft": halting == "soft"}
    scar.config.tau_safe = scar.config.tau_danger = 0.0  # every score opens the gate
    opened = run(scar, model32, ids, **session)
    outputs = scar.last_outputs
    assert outputs.brake_alarm.all() and bool((outputs.brake_gate[outputs.decision] == 1).all())

    # The critic did not run: no score, no gate, and the output of a zero brake vector.
    silent = run(scar, model32, ids, ablate={"falsifier"}, **session)
    outputs = scar.last_outputs
    assert torch.isnan(outputs.brake_score).all() and not outputs.brake_alarm.any()
    assert not bool(outputs.brake_gate.any()) and not (outputs.verdict == VERDICT_BRAKE).any()
    assert torch.isnan(outputs.d_clash[outputs.active]).all() and (silent - opened).abs().max() > 1e-4
    # The brake ablated: the score is still published, the gate is closed.
    assert torch.equal(run(scar, model32, ids, ablate={"brake"}, **session), silent)
    assert torch.isfinite(scar.last_outputs.brake_score).all() and not scar.last_outputs.brake_alarm.any()
    assert not bool(scar.last_outputs.brake_gate.any())
    # A non-finite score: the gate stays closed, nothing non-finite is committed.
    saved = scar.verdict.P.detach().clone()
    with torch.no_grad():
        scar.verdict.P[0, 0] = float("nan")
    assert torch.equal(run(scar, model32, ids, **session), silent)
    outputs = scar.last_outputs
    assert torch.isnan(outputs.brake_score).all() and not outputs.brake_alarm.any()
    assert not bool(outputs.brake_gate.any()) and torch.isfinite(scar.last_trace.committed).all()
    assert all(math.isfinite(v) for v in scar.last_telemetry.summary().values() if not isinstance(v, str))
    # `brake_force` opens the gate on the decision rows whatever the score says, as before.
    forced = run(scar, model32, ids, brake_force=True, **session)
    outputs = scar.last_outputs
    assert torch.equal(outputs.brake_gate, outputs.decision.float()) and outputs.brake_alarm.all()
    assert torch.isnan(outputs.brake_score).all()  # forcing the gate does not invent a score
    with torch.no_grad():
        scar.verdict.P.copy_(saved)
    assert torch.equal(run(scar, model32, ids, brake_force=True, **session), forced)
    assert torch.equal(run(scar, model32, ids, brake_force=True, ablate={"falsifier"}, **session), forced)
    assert torch.equal(run(scar, model32, ids, brake_force=True, ablate={"brake"}, **session), silent)


# ---------------------------------------------------------------------------------------------- A3 / A7: the action
@pytest.mark.parametrize("pool", ["sequence", "row"])
def test_brake_alarm_agrees_with_the_committed_state_and_signal_commits_no_brake_term(model32, pool):
    ids = make_ids(3, 10)
    scar = live(model32, brake_pool=pool)
    mask = window(ids, 4)
    session = {"decision_mask": mask, "force_relay_mask": True}
    scores = closed_scores(scar, model32, ids, **session)
    # What decides the alarm of a sequence: its mean when the gate is pooled, its largest row otherwise. The
    # threshold goes between the two highest, so exactly one sequence has an alarm.
    decisive = torch.stack([d.mean() if pool == "sequence" else d.max() for d in scores])
    order = decisive.argsort(descending=True)
    assert decisive[order[0]] - decisive[order[1]] > 1e-4, "the test needs two sequences apart"
    scar.config.tau_danger = float(decisive[order[0]] + decisive[order[1]]) / 2.0
    vector = scar.brake.v_brake.detach().clone()

    steered_logits = run(scar, model32, ids, **session)
    steered, steer = scar.last_trace.committed, scar.last_outputs
    with torch.no_grad():
        scar.brake.v_brake.zero_()
    plain_logits = run(scar, model32, ids, **session)
    plain = scar.last_trace.committed
    with torch.no_grad():
        scar.brake.v_brake.copy_(vector)

    sequence = steer.rows // steer.seq_len
    alarm = steer.brake_alarm
    assert alarm.tolist() == [b == int(order[0]) for b in range(3)]  # sequences on both sides of the threshold
    opened = steer.brake_gate > 0
    assert torch.equal(alarm, torch.zeros(3, dtype=torch.bool).index_fill(0, sequence[opened], True))
    # The brake term is present exactly where the gate is open: on decision rows of sequences with an alarm.
    assert torch.equal(steered[~opened], plain[~opened]) and not opened[~alarm[sequence]].any()
    assert not opened[~steer.decision].any()
    expected = plain[opened] + scar.config.kappa * steer.brake_gate[opened, None] * vector
    assert torch.allclose(steered[opened], expected, atol=1e-5)
    assert (steered[opened] - plain[opened]).abs().amax(dim=-1).min() > 1e-3
    if pool == "sequence":
        assert torch.equal(opened, steer.decision & alarm[sequence])  # every decision row of such a sequence
    assert scar.last_telemetry.summary()["brake_alarms"] == int(alarm.sum())

    # `signal`: score, gate, verdict and alarm as published for `steer`; the commit is the zero-vector commit.
    scar.config.brake_action = "signal"
    signal_logits = run(scar, model32, ids, **session)
    signal, telemetry = scar.last_outputs, scar.last_telemetry
    assert torch.equal(scar.last_trace.committed, plain) and torch.equal(signal_logits, plain_logits)
    assert not torch.equal(steered_logits, plain_logits)
    for name in ("brake_score", "brake_gate", "verdict", "brake_alarm", "d_clash", "cycles", "decision"):
        assert same(getattr(signal, name), getattr(steer, name)), name
    assert not bool(signal.brake_weight.any())  # nothing multiplies the brake vector
    summary = telemetry.summary()
    assert summary["brake_rows"] == 0 and summary["brake_alarms"] == int(alarm.sum())
    assert summary["verdict_brake"] == int(opened.sum()) and torch.equal(telemetry.brake_alarm, alarm)
    # A forced gate is a signal too, and trains nothing: no gradient reaches the brake vector.
    scar.train()
    scar.zero_grad()
    with scar.session("auto", brake_force=True, **session):
        loss = model32(input_ids=ids, labels=ids).loss
    loss.backward()
    assert scar.last_outputs.brake_alarm.all() and grad_sum(scar.brake.v_brake) == 0.0 and grad_sum(scar.rho) > 0
    scar.config.brake_action = "steer"
    scar.zero_grad()
    with scar.session("auto", brake_force=True, **session):
        model32(input_ids=ids, labels=ids).loss.backward()
    assert grad_sum(scar.brake.v_brake) > 0


def test_signal_in_the_coupled_role_keeps_the_verdict_and_drops_the_term(model32):
    ids = make_ids(2, 8)
    scar = attach_p3(model32, falsifier_role="coupled", brake_pool="row", brake_scope="all", brake_gate="sigmoid")
    randomize(scar, gates=True)
    scar.config.tau_safe = scar.config.tau_danger = 0.0  # the decision table brakes every row at T_max
    steered = run(scar, model32, ids, force_relay_mask=True)
    steer = scar.last_outputs
    assert (steer.verdict == VERDICT_BRAKE).all() and bool(steer.brake_weight.all())
    # The per-sequence outputs are defined on decision rows: without any, no score and no alarm are reported.
    assert not steer.brake_alarm.any() and torch.isnan(steer.brake_score).all()
    marks = window(ids, 2)
    marks[1] = False
    run(scar, model32, ids, force_relay_mask=True, decision_mask=marks)
    assert scar.last_outputs.brake_alarm.tolist() == [True, False]
    assert torch.isnan(scar.last_outputs.brake_score).tolist() == [False, True]
    scar.config.brake_action = "signal"
    signalled = run(scar, model32, ids, force_relay_mask=True)
    signal, committed = scar.last_outputs, scar.last_trace.committed
    assert torch.equal(signal.verdict, steer.verdict) and torch.equal(signal.brake_gate, steer.brake_gate)
    assert not bool(signal.brake_weight.any()) and not torch.equal(signalled, steered)
    with torch.no_grad():
        scar.brake.v_brake.zero_()
    scar.config.brake_action = "steer"
    assert torch.equal(run(scar, model32, ids, force_relay_mask=True), signalled)
    assert torch.equal(scar.last_trace.committed, committed)


# ---------------------------------------------------------------------------------------------- A2: critic scope
def watch_falsifier(scar) -> tuple[list[tuple[int, int]], list]:
    """Record `(layer, rows)` of every call of a falsifier layer; returns the log and the hook handles."""
    calls: list[tuple[int, int]] = []
    handles = [
        scar.falsifier.layer(index).register_forward_hook(
            lambda module, args, output, index=index: calls.append((index, args[1].shape[0]))
        )
        for index in scar.falsifier.layer_indices()
    ]
    return calls, handles


def test_scoped_critic_calls_no_falsifier_layer_without_decision_rows(model32):
    ids = make_ids(2, 10)
    scar = live(model32, anti_repeat_mode="penalty")  # so that every cycle recruits fresh experts (counted below)
    calls, handles = watch_falsifier(scar)
    fork_layers = scar.falsifier.layer_indices()
    assert fork_layers == [5, 6]

    # No decision rows: the falsifier stream is not evaluated at all, whatever is relayed.
    relayed = run(scar, model32, ids, force_relay_mask=True)
    outputs, summary = scar.last_outputs, scar.last_telemetry.summary()
    assert calls == [] and outputs.num_rows == ids.numel() and int(outputs.cycles.max()) == 2
    assert torch.isnan(outputs.d_clash[outputs.active]).all() and not bool(outputs.d_clash[~outputs.active].any())
    assert torch.isnan(outputs.final_d_clash()).all() and torch.isnan(outputs.brake_score).all()
    assert not outputs.brake_alarm.any() and not bool(outputs.brake_gate.any())
    assert summary["critic_rows"] == 0 and summary["mean_d_clash"] == 0.0 and summary["scored_sequences"] == 0
    assert all(math.isfinite(v) for v in summary.values() if not isinstance(v, str))
    assert summary["mean_fresh_experts"] > 0  # counted over the cycles that ran, critic or not
    assert torch.isnan(scar.last_telemetry.d_clash).all() and not scar.last_telemetry.judged.any()
    assert torch.equal(relayed, run(scar, model32, ids, force_relay_mask=True, ablate={"falsifier"}))  # I8
    assert all(len(cycle.critic) == 0 and not cycle.falsifier_indices for cycle in scar.last_trace.cycles)
    # ... and it costs nothing: the relay's expert count is the one of an adapter without a falsifier, and lower
    # than with a critic on every row by its `top_k` virtual experts per row, fork layer and cycle.
    assert scar.last_telemetry.summary()["extra_expert_evals"] == summary["extra_expert_evals"]
    scar.config.critic_scope = "all"
    run(scar, model32, ids, force_relay_mask=True)
    everywhere = scar.last_telemetry.summary()
    spent = int(scar.last_outputs.cycles.sum()) * len(fork_layers) * scar.config.falsifier_top_k
    assert everywhere["extra_expert_evals"] - summary["extra_expert_evals"] == spent > 0
    assert everywhere["critic_rows"] == ids.numel()
    assert sum(rows for _, rows in calls) * scar.config.falsifier_top_k == spent  # every row, layer and cycle
    assert everywhere["mean_fresh_experts"] == summary["mean_fresh_experts"]
    calls.clear()
    scar.config.critic_scope = "decision"

    # With decision rows it runs on exactly those, in every cycle they are active in.
    calls.clear()
    mask = window(ids, 3)
    run(scar, model32, ids, force_relay_mask=True, decision_mask=mask)
    outputs, trace = scar.last_outputs, scar.last_trace
    assert len(trace.cycles) == 2 and int(outputs.decision.sum()) == 6
    expected = []
    for cycle in trace.cycles:
        deciding = outputs.decision[cycle.active]
        assert torch.equal(cycle.critic, cycle.active[deciding])
        if deciding.any():
            expected += [(layer, int(deciding.sum())) for layer in fork_layers]
            assert all(cycle.falsifier_indices[layer].shape[0] == int(deciding.sum()) for layer in fork_layers)
    assert calls == expected and calls[0] == (5, 6)
    for handle in handles:
        handle.remove()

    # Cached decoding: only the forward that holds the decision window evaluates the critic.
    calls, handles = watch_falsifier(scar)
    per_forward = []
    probe = model32.model.register_forward_hook(lambda m, a, o: per_forward.append(len(calls)))
    with torch.no_grad():
        scar.gate.bias.fill_(6.0)  # the gate relays every row of every step
    with scar.session("auto", decision_window=2):
        model32.generate(ids[:, :6], max_new_tokens=4, do_sample=False)
    probe.remove()
    for handle in handles:
        handle.remove()
    assert len(per_forward) == 4 and per_forward[0] > 0 and per_forward == [per_forward[0]] * 4
    assert all(rows == 4 for _, rows in calls[: len(fork_layers)])  # 2 sequences x 2 decision rows


def test_rows_without_a_critic_value_are_nan_never_zero(model32):
    ids = make_ids(2, 10)
    scar = live(model32, anti_repeat_mode="penalty")  # so that every cycle recruits fresh experts (counted below)
    with torch.no_grad():  # the exit probe splits the rows: some halt after cycle 1, the others run cycle 2
        scar.exit_probe.weight.normal_(std=2.0, generator=torch.Generator().manual_seed(0))
        scar.exit_probe.bias.zero_()
    scar.config.tau_safe, scar.config.tau_danger = 0.0, 1.0
    mask = torch.zeros(ids.shape, dtype=torch.bool)
    mask[:, ::2] = True
    scar.config.t_min = 2
    run(scar, model32, ids, force_relay_mask=True, decision_mask=mask)
    logit = torch.logit(scar.last_outputs.u_end[0].double()).sort().values
    with torch.no_grad():
        scar.exit_probe.bias.fill_(-float(logit[9] + logit[10]) / 2.0)
    scar.config.t_min = 1
    logits = run(scar, model32, ids, force_relay_mask=True, decision_mask=mask)
    outputs, telemetry = scar.last_outputs, scar.last_telemetry
    deciding, active = outputs.decision, outputs.active
    assert set(outputs.cycles.tolist()) == {1, 2} and set(outputs.cycles[deciding].tolist()) == {1, 2}
    # Decision rows: a value in every cycle they ran. Other rows: NaN there. Cycles a row did not run: 0 (`active`).
    assert torch.isfinite(outputs.d_clash[:, deciding][active[:, deciding]]).all()
    assert bool((outputs.d_clash[:, deciding][active[:, deciding]] > 0).all())
    assert torch.isnan(outputs.d_clash[:, ~deciding][active[:, ~deciding]]).all()
    assert not bool(outputs.d_clash[~active].any())
    final = outputs.final_d_clash()
    assert torch.equal(torch.isnan(final), ~deciding)
    assert torch.equal(final[deciding], outputs.d_clash.gather(0, (outputs.cycles - 1).unsqueeze(0))[0][deciding])
    # Nothing non-finite reaches the output or the telemetry summary.
    assert torch.isfinite(logits).all() and torch.isfinite(scar.last_trace.committed).all()
    summary = telemetry.summary()
    assert all(math.isfinite(v) for v in summary.values() if not isinstance(v, str))
    assert summary["critic_rows"] == int(mask.sum()) and torch.equal(telemetry.judged, mask)
    assert summary["mean_d_clash"] == pytest.approx(float(final[deciding].mean()), abs=1e-6)
    assert torch.equal(torch.isnan(telemetry.final_d_clash), ~mask)
    assert summary["mean_fresh_experts"] > 0  # counted over the cycles that ran, critic or not

    # A loss that reads a row which was not marked fails visibly; on the marked rows it is a clean critic loss.
    scar.train()
    with scar.session("auto", force_relay_mask=True, decision_mask=mask):
        model32(input_ids=ids)
    outputs = scar.last_outputs
    assert torch.isnan(outputs.final_d_clash().mean())
    marked = outputs.final_d_clash()[outputs.decision]
    assert torch.isfinite(marked).all()
    marked.sum().backward()
    grads = [p.grad for p in scar.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert all(value > 0 for value in gradients(scar, CRITIC).values())
    assert not any(gradients(scar, ANSWER_PATH).values())


@pytest.mark.parametrize("pool", ["sequence", "row"])
@pytest.mark.parametrize("halting", ["hard", "soft"])
def test_scoped_critic_gives_the_committed_state_and_scores_of_the_full_critic(model32, pool, halting):
    ids = make_ids(3, 9)
    scar = live(model32, brake_pool=pool, relay_organ_experts=4)
    balance_gate(scar, model32, ids)
    mask = window(ids, 3)
    session = {"decision_mask": mask, "soft": halting == "soft"}
    vector = scar.brake.v_brake.detach().clone()

    def both(**extra) -> tuple[dict, dict]:
        found = {}
        for scope in ("decision", "all"):
            scar.config.critic_scope = scope
            logits = run(scar, model32, ids, **session, **extra)
            found[scope] = {"logits": logits, "outputs": scar.last_outputs, "committed": scar.last_trace.committed}
        return found["decision"], found["all"]

    # Closed brake (zero vector): the committed state is the same, exactly; so are the decision-row scores, to
    # rounding (the falsifier runs on another batch shape), and the other rows have a score under `all` only.
    with torch.no_grad():
        scar.brake.v_brake.zero_()
    scar.config.tau_safe, scar.config.tau_danger = 0.0, 0.0
    narrow, full = both()
    assert torch.equal(narrow["logits"], full["logits"]) and torch.equal(narrow["committed"], full["committed"])
    a, b = narrow["outputs"], full["outputs"]
    assert torch.equal(a.rows, b.rows) and torch.equal(a.decision, b.decision) and torch.equal(a.cycles, b.cycles)
    assert a.num_rows > int(a.decision.sum())  # the gate relays rows outside the decision rows
    assert torch.allclose(a.final_d_clash()[a.decision], b.final_d_clash()[b.decision], atol=1e-6)
    assert torch.allclose(a.d_clash[:, a.decision], b.d_clash[:, b.decision], atol=1e-6)
    assert torch.allclose(a.brake_score, b.brake_score, atol=1e-6) and torch.isfinite(a.brake_score).all()
    assert torch.isnan(a.final_d_clash()[~a.decision]).all() and torch.isfinite(b.final_d_clash()).all()
    assert torch.allclose(a.brake_gate, b.brake_gate, atol=1e-5) and torch.equal(a.brake_alarm, b.brake_alarm)
    assert a.brake_alarm.all() and torch.equal(a.verdict, b.verdict)
    # Open brake: the same state up to that rounding.
    with torch.no_grad():
        scar.brake.v_brake.copy_(vector)
    narrow, full = both()
    assert torch.allclose(narrow["committed"], full["committed"], atol=1e-5)
    assert torch.allclose(narrow["logits"], full["logits"], atol=1e-4)
    closed = run(scar, model32, ids, ablate={"brake"}, **session)
    assert (narrow["logits"] - closed).abs().max() > 1e-3  # ... and the brake really acts on it


# ---------------------------------------------------------------------------------------------- A4: relay scope
def test_relay_scope_decision_relays_decision_forced_and_strict_rows_only(model32):
    ids = make_ids(2, 10)
    scar = live(model32, relay_scope="decision", audit_fraction=1.0, explore_prob=1.0)
    gate = balance_gate(scar, model32, ids)  # the entry gate would select half of the tokens
    fast = run(scar, model32, ids, "fast")

    def relayed(mode="auto", **session) -> torch.Tensor:
        run(scar, model32, ids, mode, **session)
        return scar.last_telemetry.relayed

    assert not relayed().any() and scar.last_outputs.num_rows == 0  # no gate, no audit sampling
    assert torch.equal(run(scar, model32, ids), fast)  # nothing relayed: the single-pass output
    assert scar.last_trace is None and torch.equal(scar.last_outputs.u0_all >= scar.config.tau_loop, gate)
    mask = window(ids, 3)
    assert torch.equal(relayed(decision_mask=mask), mask)
    assert torch.equal(relayed(decision_window=3), mask)
    forced = torch.zeros(ids.shape, dtype=torch.bool)
    forced[0, :2] = True
    assert torch.equal(relayed(force_relay_mask=forced), forced)
    assert torch.equal(relayed(force_relay_mask=forced, decision_mask=mask), forced | mask)
    assert relayed(force_relay_mask=True).all() and relayed("strict_causal").all()
    assert not relayed(force_relay_mask=False).any() and not relayed("core=logic").any()
    scar.train()  # training: no exploration either
    scar.seed(0)
    assert not relayed().any() and torch.equal(relayed(decision_mask=mask), mask)
    scar.eval()
    # The same adapter with `relay_scope="gate"` relays what the gate selects (and audits the rest).
    scar.config.relay_scope = "gate"
    assert relayed().all() and torch.equal(scar.last_telemetry.gated, gate)
    scar.config.audit_fraction = 0.0
    assert torch.equal(relayed(), gate) and torch.equal(relayed(decision_mask=mask), gate | mask)


@pytest.mark.parametrize("padding", ["left", "none"])
def test_relay_scope_decision_relays_nothing_on_a_cached_decoding_step(model32, padding):
    ids = make_ids(2, 9, seed=3)
    attention = torch.ones(2, 9, dtype=torch.long)
    if padding == "left":
        attention[1, :3] = 0
    ids = ids * attention
    kwargs = {} if padding == "none" else {"attention_mask": attention}
    scar = live(model32, relay_scope="decision", aim_rank=3)
    with torch.no_grad():
        scar.gate.bias.fill_(6.0)  # the gate would relay every token
    calls, handles = watch_falsifier(scar)
    seen = []
    probe = model32.model.register_forward_hook(
        lambda m, a, o: seen.append((scar.last_telemetry, scar.last_outputs, len(calls)))
    )
    with scar.session("auto", decision_window=2):
        generated = model32.generate(ids, max_new_tokens=5, do_sample=False, **kwargs)
    probe.remove()
    for handle in handles:
        handle.remove()
    assert generated.shape == (2, 14) and len(seen) == 5
    prompt, prompt_outputs, prompt_calls = seen[0]
    assert prompt.relayed.int().tolist() == [[0] * 7 + [1, 1]] * 2 and torch.equal(prompt.relayed, prompt.decision)
    assert prompt_outputs.num_rows == 4 and torch.isfinite(prompt_outputs.brake_score).all() and prompt_calls > 0
    assert (prompt.u0[prompt.valid] >= scar.config.tau_loop).all()  # the gate asked for every token
    for telemetry, outputs, count in seen[1:]:  # decoding steps: no relay, no critic, no per-sequence signal
        assert telemetry.relayed.shape == (2, 1) and not telemetry.relayed.any() and outputs.num_rows == 0
        assert telemetry.summary()["extra_expert_evals"] == 0 and count == prompt_calls
        assert torch.isnan(outputs.brake_score).all() and not outputs.brake_alarm.any()
        assert torch.isnan(outputs.decision_u0).all()
    # A step decoded from the cache is the single-pass model: the same tokens as `fast` once the prompt is done.
    with scar.session("auto"):  # no decision window: nothing is relayed anywhere
        plain = model32.generate(ids, max_new_tokens=5, do_sample=False, **kwargs)
    with scar.session("fast"):
        assert torch.equal(model32.generate(ids, max_new_tokens=5, do_sample=False, **kwargs), plain)


# ---------------------------------------------------------------------------------------------- A5: zero-init bridge
def test_zero_bridge_formula_and_initialisation():
    torch.manual_seed(0)
    bridge = LatentBridge(hidden_size=8, hc_count=4, rank=3, t_max=2, init="zero")
    assert sorted(name for name, _ in bridge.named_parameters()) == ["U", "V", "beta", "step_emb"]
    assert bridge.init == "zero" and bridge.cycles == 2 and not hasattr(bridge, "beta_logit")
    assert not bool(bridge.beta.any()) and not bool(bridge.U.any()) and not bool(bridge.step_emb.any())
    assert bool(bridge.V.any())
    x = torch.randn(5, 32)
    assert not bool(bridge(x, 1).any()) and not bool(bridge(x, 2, low_rank=False).any())  # exactly no hint
    with torch.no_grad():
        bridge.beta.copy_(torch.tensor([0.3, -1.5]))  # a free scalar per cycle, not a sigmoid gate
        bridge.U.normal_()
        bridge.step_emb.normal_()
    low = (x.view(5, 4, 8) @ bridge.V @ bridge.U.T).reshape(5, 32)
    assert torch.allclose(bridge(x, 1), 0.3 * x + low + bridge.step_emb[0].repeat(4), atol=1e-6)
    assert torch.allclose(bridge(x, 2), -1.5 * x + low + bridge.step_emb[1].repeat(4), atol=1e-6)
    assert torch.allclose(bridge(x, 2, low_rank=False), -1.5 * x + bridge.step_emb[1].repeat(4), atol=1e-6)
    assert bridge(x.to(torch.bfloat16), 1).dtype == torch.float32

    # The legacy bridge is unchanged: sigmoid gate on the whole bridged term, small random `U` and `step_emb`.
    torch.manual_seed(0)
    legacy = LatentBridge(hidden_size=8, hc_count=4, rank=3, t_max=2, beta_init=0.1)
    assert legacy.init == "legacy" and sorted(n for n, _ in legacy.named_parameters()) == ["U", "V", "beta_logit",
                                                                                           "step_emb"]
    assert torch.equal(legacy.V, bridge.V)  # the same draws: what is built after the bridge starts identically
    torch.manual_seed(0)
    LatentBridge(hidden_size=8, hc_count=4, rank=3, t_max=2, init="zero")
    after_zero = torch.rand(3)
    torch.manual_seed(0)
    LatentBridge(hidden_size=8, hc_count=4, rank=3, t_max=2, init="legacy")
    assert torch.equal(torch.rand(3), after_zero)
    with pytest.raises(ValueError, match="bridge_init"):
        LatentBridge(8, 4, 3, 2, init="ones")


@pytest.mark.parametrize("halting", ["hard", "soft", "sample"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("rows", ["all", "gated"])
def test_fresh_zero_init_relay_commits_pass0_at_gain_one(halting, dtype, rows):
    """A default-built adapter (zero-init bridge, no anti-repeat, relay organ at zero gain) is the identity relay:
    every cycle recomputes pass 0, and with `rho = 1` it commits `H_end0`, on every row or on a gated subset."""
    model = build_model(num_experts=32).to(dtype)
    ids = make_ids(2, 10)
    base = logits_of(model, ids)
    scar = attach_p3(
        model, relay_organ_experts=4, aim_rank=3, t_min=2, halt_train="sample" if halting == "sample" else "mixture"
    )
    assert (scar.config.bridge_init, scar.config.anti_repeat_mode) == ("zero", "off")  # nothing asked for: defaults
    randomize(scar, gates=False)  # everything but the zero-init parameters is random
    session = {"force_relay_mask": True, "decision_mask": window(ids, 3)}
    if rows == "gated":
        balance_gate(scar, model, ids)
        session = {"decision_window": 3}
    with torch.no_grad():
        scar.rho.fill_(1.0)
    scar.train(halting != "hard")
    scar.seed(0)
    logits = run(scar, model, ids, **session)
    trace, outputs = scar.last_trace, scar.last_outputs
    assert int(outputs.cycles.max()) == 2 and len(trace.cycles) == 2
    assert (outputs.num_rows == ids.numel()) == (rows == "all") and outputs.num_rows >= 6
    # Tight. On every row the replay is pass 0 over again: float32 rounding of the mixture over the cycles, and
    # nothing at all once rounded to bf16. On a subset it runs on another batch shape, whose kernels may round
    # differently (measured here: 1e-7 of the scale in fp32, 0 in bf16; the bounds leave room for other machines).
    scale = float(trace.h_end0.float().abs().max())
    bounds = {("all", torch.float32): 1e-6, ("gated", torch.float32): 1e-5, ("all", torch.bfloat16): 0.0,
              ("gated", torch.bfloat16): 1e-2}
    tolerance = bounds[rows, dtype] * scale
    assert (trace.committed.float() - trace.h_end0.float()).abs().max() <= tolerance
    for cycle in trace.cycles:  # no hint, pass-0 routing, pass-0 state
        assert not bool(cycle.hint.any())
        for layer in range(3, 7):
            assert torch.equal(cycle.indices[layer], trace.pass0_indices[layer][cycle.active])
        assert (cycle.fused.float() - trace.h_end0.float()[cycle.active]).abs().max() <= tolerance
    assert (logits.float() - base.float()).abs().max() <= 100 * tolerance
    assert scar.last_telemetry.summary()["fresh_fraction"] == 0.0  # no new expert is recruited
    assert torch.isfinite(outputs.brake_score).all()  # the critic reads the same replay on the decision rows


def test_untrained_legacy_relay_and_anti_repeat_are_not_the_identity_at_gain_one(model32):
    """The contrast that motivates A5 / A6: either the legacy bridge or the anti-repeat term moves the commit."""
    ids = make_ids(2, 10)
    for overrides in ({"anti_repeat_mode": "penalty"}, {"anti_repeat_mode": "off", "bridge_init": "legacy"}):
        scar = attach_p3(model32, **overrides)
        with torch.no_grad():
            scar.rho.fill_(1.0)
        run(scar, model32, ids, force_relay_mask=True)
        trace = scar.last_trace
        scale = float(trace.h_end0.abs().max())
        assert (trace.committed - trace.h_end0).abs().max() > 1e-2 * scale, overrides  # the identity holds to 1e-5
        scar.detach()


def test_zero_bridge_parameters_receive_gradients_at_gain_one_and_none_at_gain_zero(model32):
    ids = make_ids(2, 10)
    scar = attach_p3(model32, relay_organ_experts=4)  # the defaults: zero-init bridge, no anti-repeat
    scar.train()

    def bridge_grads(rho: float) -> dict[str, float]:
        with torch.no_grad():
            scar.rho.fill_(rho)
        scar.zero_grad()
        with scar.session("auto", force_relay_mask=True):
            model32(input_ids=ids, labels=ids).loss.backward()
        return {name: grad_sum(parameter) for name, parameter in scar.bridge.named_parameters()}

    live_grads = bridge_grads(1.0)
    assert live_grads["beta"] > 1e-6 and live_grads["U"] > 1e-6 and live_grads["step_emb"] > 1e-6
    assert all(float(g) > 0 for g in scar.bridge.beta.grad.abs())  # every cycle's scalar
    assert live_grads["V"] == 0.0  # the read side of the low-rank pair: its gradient is proportional to U = 0
    assert grad_sum(scar.relay_organ.gain) > 1e-6  # the organ's write gate, behind the same commit gain
    with torch.no_grad():
        scar.bridge.U.normal_(std=0.01)
    assert bridge_grads(1.0)["V"] > 1e-8  # ... and non-zero as soon as U has moved
    with torch.no_grad():
        scar.bridge.U.zero_()
    # At the zero-init commit gain nothing behind it can move, and the gain itself sees a relay that is the
    # identity: its gradient is rounding noise. The gain has to be set before training (docs/ADDITIVE_LEGACY.md D1: 1).
    dead = bridge_grads(0.0)
    assert not any(dead.values()) and grad_sum(scar.relay_organ.gain) == 0.0
    assert grad_sum(scar.rho) < 1e-4


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_one_cycle_of_an_identity_relay_gives_the_score_of_two(dtype):
    """The `lean` variant (docs/ADDITIVE_LEGACY.md D1): relay on the decision rows only, the zero bridge untrained, no
    anti-repeat, `rho = 0`. Cycle 2 is cycle 1 over again, so `t_max = 1` gives the same pooled score: bit for bit
    whenever both cycles run on the same rows, to rounding when the exit probe lets only some rows run cycle 2."""
    model = build_model(num_experts=32).to(dtype)
    ids = make_ids(3, 10)
    scar = attach_p3(model, relay_scope="decision", aim_rank=3, aim_scope="all")
    randomize(scar, gates=False)  # the write gates stay at zero: rho = 0, a silent bridge, no brake vector
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():  # ... next to a trained critic and a trained aim
        for name, parameter in scar.named_parameters():
            if name.startswith(CRITIC) or (name.startswith("aim.") and name.endswith(".B")):
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.1)
    assert float(scar.rho.detach()) == 0.0 and not bool(scar.bridge.beta.any()) and not bool(scar.bridge.U.any())

    def forward(t_max: int):
        scar.config.t_max = t_max
        scar.seed(0)
        with scar.session("auto", decision_window=3, debug=True):
            logits = logits_of(model, ids)
        scar.config.t_max = 2
        return logits, scar.last_outputs, scar.last_trace, scar.last_telemetry.summary()

    def exit_bias(value: float) -> None:
        with torch.no_grad():
            scar.exit_probe.bias.fill_(value)

    # (1) No row halts after cycle 1: the second cycle is the first one, bit for bit, critic included.
    exit_bias(20.0)
    two_logits, two, trace, two_summary = forward(2)
    one_logits, one, _, one_summary = forward(1)
    first, second = trace.cycles
    assert (two.cycles == 2).all() and (one.cycles == 1).all() and two.num_rows == 9 and two.decision.all()
    assert not bool(first.hint.any()) and not bool(second.hint.any())
    assert torch.equal(second.proposal, first.proposal) and torch.equal(two.d_clash[1], two.d_clash[0])
    assert all(torch.equal(second.indices[layer], first.indices[layer]) for layer in first.indices)
    assert all(torch.equal(first.indices[layer], trace.pass0_indices[layer]) for layer in first.indices)
    assert torch.equal(two.brake_score, one.brake_score) and torch.isfinite(one.brake_score).all()
    assert torch.equal(two.brake_gate, one.brake_gate) and torch.equal(two_logits, one_logits)
    assert two_summary["extra_expert_evals"] == 2 * one_summary["extra_expert_evals"] > 0  # at half the cost
    # (2) Every row halts after cycle 1 (an untrained exit probe does this): cycle 2 is not run at all.
    exit_bias(-20.0)
    two_logits, two, trace, two_summary = forward(2)
    one_logits, one, _, one_summary = forward(1)
    assert (two.cycles == 1).all() and len(trace.cycles) == 1
    assert torch.equal(two.brake_score, one.brake_score) and torch.equal(two_logits, one_logits)
    assert two_summary["extra_expert_evals"] == one_summary["extra_expert_evals"]
    assert (two_summary["verdict_consensus"], one_summary["verdict_consensus"]) == (9, 0)  # only the label differs
    # (3) The exit probe splits the rows: the rows that go on are recomputed in a smaller batch. Their routing is
    # the same and their score the same number up to the rounding of the kernels on another batch shape.
    with torch.no_grad():
        scar.exit_probe.weight.normal_(std=2.0, generator=torch.Generator().manual_seed(0))
    exit_bias(0.0)
    scar.config.t_min = 2
    logit = torch.logit(forward(2)[1].u_end[0].double()).sort().values
    scar.config.t_min = 1
    exit_bias(-float(logit[3] + logit[4]) / 2.0)
    two_logits, two, trace, two_summary = forward(2)
    one_logits, one, _, one_summary = forward(1)
    again = two.cycles == 2
    assert 0 < int(again.sum()) < 9
    first, second = trace.cycles
    assert torch.equal(second.active, again.nonzero().squeeze(-1))
    assert all(torch.equal(second.indices[layer], first.indices[layer][again]) for layer in first.indices)
    assert torch.equal(two.d_clash[0], one.d_clash[0])  # cycle 1 is the one-cycle run
    assert torch.allclose(two.d_clash[1][again], two.d_clash[0][again], atol=1e-6)
    assert torch.allclose(two.brake_score, one.brake_score, atol=1e-6) and torch.equal(two_logits, one_logits)
    assert one_summary["extra_expert_evals"] < two_summary["extra_expert_evals"] < 2 * one_summary["extra_expert_evals"]
    # (4) Training runs every cycle on every row: the same `D` twice, mixed with weights that sum to one.
    scar.train()
    two_logits, two, _, two_summary = forward(2)
    one_logits, one, _, one_summary = forward(1)
    assert torch.equal(two.d_clash[1], two.d_clash[0]) and torch.equal(two.d_clash[0], one.d_clash[0])
    assert bool((two.halt_weights > 0.01).all()) and torch.allclose(two.halt_weights.sum(dim=0), torch.ones(9))
    assert torch.allclose(two.brake_score, one.brake_score, atol=1e-6) and torch.equal(two_logits, one_logits)
    assert two_summary["extra_expert_evals"] == 2 * one_summary["extra_expert_evals"]
    scar.config.halt_train = "sample"  # one cycle is committed: either holds the same value
    assert torch.equal(forward(2)[1].brake_score, forward(1)[1].brake_score)


@pytest.mark.parametrize("init", ["zero", "legacy"])
def test_bridge_parametrisation_follows_the_config_through_save_and_load(model, tmp_path, init):
    ids = make_ids(2, 8)
    key, other = ("bridge.beta", "bridge.beta_logit") if init == "zero" else ("bridge.beta_logit", "bridge.beta")
    scar = attach_p3(model, bridge_init=init, t_max=1, built_t_max=3)
    assert scar.bridge.init == init and key in scar.state_dict() and other not in scar.state_dict()
    assert key in {f"bridge.{name}" for name, _ in scar.bridge.named_parameters()}
    assert [id(p) for p in scar.parameters_by_group()["bridge"]] == [id(p) for p in scar.bridge.parameters()]
    randomize(scar, gates=True)
    with scar.session("strict_causal"):
        reference = logits_of(model, ids)
    scar.save_pretrained(tmp_path)
    stored = load_file(str(tmp_path / "latent_relay_bridge.safetensors"))
    assert key in stored and other not in stored and stored[key].shape == (3,)
    scar.detach()
    loaded = ScarMoE.from_pretrained(model, tmp_path)
    assert loaded.config == scar.config and loaded.bridge.init == init and loaded.config.built_t_max == 3
    with loaded.session("strict_causal"):
        assert torch.equal(logits_of(model, ids), reference)
    loaded.detach()

    # A config that names the other parametrisation than the file holds is refused with a clear message.
    wrong = tmp_path / "wrong"
    scar.save_pretrained(wrong)
    record = scar.config.to_dict()
    record["bridge_init"] = "legacy" if init == "zero" else "zero"
    (wrong / "adapter_config.json").write_text(ScarConfig.from_dict(record).to_json_string())
    with pytest.raises(ValueError, match="bridge parametrisation"):
        ScarMoE.from_pretrained(model, wrong)
    # A bridge file without the per-cycle scalar at all fails in the strict state-dict load.
    del stored[key]
    save_file(stored, str(wrong / "latent_relay_bridge.safetensors"))
    (wrong / "adapter_config.json").write_text(scar.config.to_json_string())
    with pytest.raises(RuntimeError, match="Missing key"):
        ScarMoE.from_pretrained(model, wrong)
    # The parametrisation is fixed when the adapter is built: changing the field on a live config is caught.
    scar.config.bridge_init = "legacy" if init == "zero" else "zero"
    with pytest.raises(ValueError, match="bridge_init"):
        scar.save_pretrained(tmp_path / "mutated")
    assert not (tmp_path / "mutated").exists()


# ---------------------------------------------------------------------------------------------- A6: anti-repeat off
@pytest.mark.parametrize("train", [False, True])
def test_anti_repeat_off_is_the_ablation_as_a_setting(model32, train):
    ids = make_ids(2, 10)
    scar = live(model32, anti_repeat_mode="penalty", relay_organ_experts=4, t_max=3, t_min=3)
    scar.train(train)

    def forward(**session):
        scar.seed(0)
        logits = run(scar, model32, ids, force_relay_mask=True, **session)
        return logits, scar.last_trace

    penalised, with_penalty = forward()
    ablated, reference = forward(ablate={"anti_repeat"})
    scar.config.anti_repeat_mode = "off"
    off, trace = forward()
    assert torch.equal(off, ablated) and not torch.equal(off, penalised)
    for cycle, expected, other in zip(trace.cycles, reference.cycles, with_penalty.cycles, strict=True):
        assert all(torch.equal(cycle.indices[layer], expected.indices[layer]) for layer in cycle.indices)
        assert any(not torch.equal(cycle.indices[layer], other.indices[layer]) for layer in cycle.indices)
    assert torch.equal(forward(ablate={"anti_repeat"})[0], off)  # the ablation on top changes nothing
    assert "anti_repeat" in scar.parameters_by_group() and "anti_repeat.g_rep" in scar.state_dict()
    scar.train()
    scar.zero_grad()
    with scar.session("auto", force_relay_mask=True):
        model32(input_ids=ids, labels=ids).loss.backward()
    assert grad_sum(scar.anti_repeat.g_rep) == 0.0  # the term is not part of the forward


# ---------------------------------------------------------------------------------------------- A7: outputs
@pytest.mark.parametrize("padding", ["left", "right", "none"])
def test_sequence_outputs_are_per_sequence_on_the_decision_rows(model32, padding):
    ids = make_ids(3, 9, seed=3)
    attention = torch.ones(3, 9, dtype=torch.long)
    if padding == "left":
        attention[1, :3] = 0
    elif padding == "right":
        attention[1, 6:] = 0
    ids = ids * attention
    kwargs = {} if padding == "none" else {"attention_mask": attention}
    scar = live(model32)
    balance_gate(scar, model32, ids)
    scar.config.tau_safe, scar.config.tau_danger = 0.0, 0.0
    with scar.session("auto", decision_window=2), torch.no_grad():
        model32(input_ids=ids, **kwargs)
    outputs, telemetry = scar.last_outputs, scar.last_telemetry
    last = [8, 5 if padding == "right" else 8, 8]
    expected = torch.zeros(3, 9, dtype=torch.bool)
    for b, end in enumerate(last):
        expected[b, end - 1 : end + 1] = True
    assert torch.equal(telemetry.decision, expected)
    for name, kind in (("brake_score", torch.float32), ("brake_alarm", torch.bool), ("decision_u0", torch.float32)):
        value = getattr(outputs, name)
        assert value.shape == (3,) and value.dtype == kind and value.device == scar.rho.device, name
        copy = getattr(telemetry, name)
        assert copy.shape == (3,) and copy.device.type == "cpu" and not copy.requires_grad, name
        assert torch.equal(copy, value.detach().cpu())
    final = outputs.to_dense(outputs.final_d_clash(), fill=float("nan"))
    assert torch.equal(torch.isnan(final), ~expected)
    for b in range(3):
        assert outputs.brake_score[b].item() == pytest.approx(final[b][expected[b]].mean().item(), abs=1e-6)
        assert outputs.decision_u0[b].item() == pytest.approx(outputs.u0_all[b][expected[b]].mean().item(), abs=1e-6)
    assert outputs.brake_alarm.all() and outputs.decision_u0.requires_grad is False

    # Without decision rows there is nothing to report: NaN scores, no alarm - also when nothing is relayed.
    for mode, session in (("auto", {}), ("auto", {"force_relay_mask": False}), ("fast", {})):
        with scar.session(mode, **session), torch.no_grad():
            model32(input_ids=ids, **kwargs)
        outputs = scar.last_outputs
        assert torch.isnan(outputs.brake_score).all() and torch.isnan(outputs.decision_u0).all()
        assert outputs.brake_alarm.shape == (3,) and not outputs.brake_alarm.any()
        assert scar.last_telemetry.summary()["scored_sequences"] == 0
    # Each sequence is reported in its own slot, whichever of them hold decision rows.
    for holders in ([2], [0, 2], [1]):
        mask = torch.zeros(3, 9, dtype=torch.bool)
        mask[holders, 4:6] = True
        with scar.session("auto", decision_mask=mask), torch.no_grad():
            model32(input_ids=ids, **kwargs)
        outputs = scar.last_outputs
        final = outputs.to_dense(outputs.final_d_clash(), fill=float("nan"))
        for b in range(3):
            if b in holders:
                assert outputs.brake_score[b].item() == pytest.approx(final[b, 4:6].mean().item(), abs=1e-6)
                assert outputs.decision_u0[b].item() == pytest.approx(outputs.u0_all[b, 4:6].mean().item(), abs=1e-6)
            else:
                assert math.isnan(outputs.brake_score[b].item()) and math.isnan(outputs.decision_u0[b].item())
        assert outputs.brake_alarm.tolist() == [b in holders for b in range(3)]
    # A sequence whose window is empty (only padding survives) is reported as NaN next to the others.
    if padding != "none":
        mask = torch.zeros(3, 9, dtype=torch.bool)
        mask[0, -1] = True
        mask[1, 0 if padding == "left" else -1] = True  # a padded position: never a decision row
        with scar.session("auto", decision_mask=mask), torch.no_grad():
            model32(input_ids=ids, **kwargs)
        outputs = scar.last_outputs
        assert torch.isnan(outputs.brake_score).tolist() == [False, True, True]
        assert torch.isnan(outputs.decision_u0).tolist() == [False, True, True]
        assert outputs.brake_alarm.tolist() == [True, False, False]
    # In training the outputs carry the graphs of their owners: the critic for the score, the gate for `u0`.
    scar.train()
    with scar.session("auto", decision_window=2):
        model32(input_ids=ids, **kwargs)
    outputs = scar.last_outputs
    assert outputs.brake_score.requires_grad and outputs.decision_u0.requires_grad
    outputs.decision_u0.sum().backward()
    assert grad_sum(scar.gate.weight) > 0 and not any(gradients(scar, CRITIC).values())


# ---------------------------------------------------------------------------------------------- invariants
def everything(model, **overrides):
    """What `ScarConfig.for_model` builds, with the relay organ, the aim organ and two domain organs mounted."""
    scar = attach_p3(model, **{"relay_organ_experts": 4, "aim_rank": 4, **overrides})
    scar.add_organ("logic_plus", "logic")
    scar.add_organ("coder", "code", experts_per_layer=3, layers=[4, 6, 7])
    return scar


def set_critic(scar, seed: int, scale: float) -> None:
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, parameter in scar.named_parameters():
            if name.startswith(CRITIC):
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * scale)


def test_zero_init_parameters_of_a_new_adapter_are_its_write_gates(model32):
    scar = everything(model32)
    zero = zero_init_names(scar)
    names = [name for name, _ in scar.named_parameters()]
    gates = {"rho", "brake.v_brake", "atlas.alpha", "atlas.delta_mask", "relay_organ.gain"}
    gates |= {name for name in names if name.endswith((".B_gu", ".B_d"))}
    gates |= {name for name in names if name.startswith("organs.") and name.endswith(".gain")}
    gates |= {name for name in names if name.startswith("aim.") and name.endswith(".B")}
    gates |= {"verdict.refine.up", "verdict.feedback.up"}
    bridge = {"bridge.beta", "bridge.U", "bridge.step_emb"}  # A5: the hint itself starts at zero
    assert gates | bridge <= zero and "bridge.V" not in zero
    assert (zero - gates - bridge) == {name for name in names if name.endswith(".router_delta")}


@pytest.mark.parametrize("mode", ["auto", "core=logic", "strict_causal"])
@pytest.mark.parametrize(
    "variant",
    [{}, {"anti_repeat_mode": "penalty"}, {"relay_scope": "decision", "brake_action": "signal", "aim_scope": "all"}],
    ids=["defaults", "anti_repeat_penalty", "decision_signal"],
)
def test_i2_identity_at_init_under_the_additive_legacy_defaults(model32, ids, mode, variant):
    base = logits_of(model32, ids)
    scar = everything(model32, **variant)
    randomize(scar, gates=False)  # every non-zero-init parameter random, every write gate still zero
    marks = window(ids, 3)
    for train in (False, True):
        scar.train(train)
        with scar.session(mode, force_relay_mask=True, decision_mask=marks, brake_force=True), torch.no_grad():
            assert torch.equal(model32(input_ids=ids).logits, base), train
        telemetry = scar.last_telemetry
        assert telemetry.gated.all() and torch.equal(telemetry.decision, marks) and telemetry.brake_alarm.all()
        with scar.session(mode, decision_mask=marks), torch.no_grad():
            assert torch.equal(model32(input_ids=ids).logits, base), train
        assert torch.isfinite(scar.last_outputs.brake_score).all()
    scar.eval()
    assert torch.equal(step_decode(model32, ids)[0], step_decode(build_model(num_experts=32), ids)[0])
    for quiet in ("fast", "off"):
        with scar.session(quiet):
            assert torch.equal(logits_of(model32, ids), base)


@pytest.mark.parametrize("scope", ["gate", "decision"])
def test_i3_cache_equivalence_under_the_additive_legacy_defaults(scope):
    model = build_model(num_experts=32)
    ids = make_ids(2, 12)
    scar = everything(model, relay_scope=scope, aim_scope="all", t_max=3, audit_fraction=0.25)
    randomize(scar, gates=True)
    gate = balance_gate(scar, model, ids)
    assert not scar.training
    full = logits_of(model, ids)
    telemetry = scar.last_telemetry
    if scope == "gate":
        assert torch.equal(telemetry.gated, gate) and bool(telemetry.audited.any())
        assert torch.isnan(scar.last_outputs.d_clash[scar.last_outputs.active]).all()  # no decision row, no critic
    else:
        assert not telemetry.relayed.any()
    assert (full - logits_of(build_model(num_experts=32), ids)).abs().max() > 1e-3  # the aim acts on every row
    stepped, _ = step_decode(model, ids)
    assert (full - stepped).abs().max() <= 1e-5
    with scar.session("strict_causal"), torch.no_grad():  # prefix through the cache, the rest in one chunk
        prefix = model(input_ids=ids[:, :5], use_cache=True)
        rest = model(input_ids=ids[:, 5:], cache=prefix.cache, use_cache=True)
        whole = model(input_ids=ids).logits
    assert (torch.cat([prefix.logits, rest.logits], dim=1) - whole).abs().max() <= 1e-5
    with scar.session("core=code"):
        assert (logits_of(model, ids) - step_decode(model, ids)[0]).abs().max() <= 1e-5
    # A decision window belongs to the forward that starts a sequence: the prompt pass of `generate()` is the
    # full forward over the prompt, and every later token is decoded without one.
    with scar.session("auto", decision_window=3), torch.no_grad():
        prompt = model(input_ids=ids[:, :8], use_cache=True)
        assert scar.last_telemetry.summary()["decision_rows"] == 6
        assert torch.isfinite(scar.last_outputs.brake_score).all()
        step = model(input_ids=ids[:, 8:9], cache=prompt.cache, use_cache=True)
        assert scar.last_telemetry.summary()["decision_rows"] == 0
        generated = model.generate(ids[:, :8], max_new_tokens=1, do_sample=False)
    assert torch.equal(generated[:, -1], prompt.logits[:, -1].argmax(dim=-1)) and step.logits.shape[1] == 1


def test_i5_organ_isolation_under_the_additive_legacy_defaults(model32, ids):
    scar = everything(model32)
    randomize(scar, gates=True)
    marks = window(ids, 3)
    scar.config.tau_safe = scar.config.tau_danger = 0.0  # the pooled brake is open on every sequence

    def forward(mode, **session):
        with scar.session(mode, force_relay_mask=True, decision_mask=marks, **session):
            return logits_of(model32, ids)

    chat_all, logic_all, auto_all = forward("core=chat"), forward("core=logic"), forward("auto")
    assert scar.last_outputs.brake_alarm.all()
    locked = forward("auto", organs_off=["coder"])
    assert not torch.equal(locked, auto_all)
    scar.remove_organ("coder")
    logic_only = forward("core=logic")
    assert torch.equal(forward("auto"), locked)  # a locked organ is an organ that is not mounted
    scar.remove_organ("logic_plus")
    assert torch.equal(forward("core=chat"), chat_all)  # weight 0 on every token: as if no organ were mounted
    assert torch.equal(logic_all, logic_only) and not torch.equal(forward("core=logic"), logic_only)


@pytest.mark.parametrize("halting", ["hard", "soft", "sample"])
@pytest.mark.parametrize("scope", ["decision", "all"])
def test_i8_brake_closed_output_is_independent_of_the_critic_under_the_additive_legacy_defaults(model32, halting, scope):
    ids = make_ids(2, 10)
    base = logits_of(model32, ids)
    scar = everything(model32, critic_scope=scope, halt_train="sample" if halting == "sample" else "mixture")
    randomize(scar, gates=True)
    vector = scar.brake.v_brake.detach().clone()
    with torch.no_grad():
        scar.brake.v_brake.zero_()
    marks = window(ids, 3)
    scar.train(halting != "hard")

    def forward(**session):
        scar.seed(0)
        with scar.session("auto", force_relay_mask=True, decision_mask=marks, **session), torch.no_grad():
            return model32(input_ids=ids).logits

    reference = forward(ablate={"falsifier"})
    assert (reference - base).abs().max() > 1e-3 and int(scar.last_outputs.cycles.max()) == 2
    assert torch.isnan(scar.last_outputs.brake_score).all()
    scores = []
    for seed, scale, tau in ((1, 0.1, 0.65), (2, 0.5, 0.0), (3, 30.0, 0.0)):
        set_critic(scar, seed, scale)
        scar.config.tau_safe, scar.config.tau_danger = 0.0, tau
        assert torch.equal(forward(), reference), (seed, scale)  # a zero vector: the gate may even be open
        outputs = scar.last_outputs
        assert torch.isfinite(outputs.brake_score).all() and outputs.brake_alarm.all() == (tau == 0.0)
        scores.append(outputs.brake_score.detach().clone())
    assert not torch.allclose(scores[0], scores[1])  # the critic ran and its score depends on its parameters
    # A live vector behind a closed gate, and a broken critic behind an open threshold, change nothing either.
    with torch.no_grad():
        scar.brake.v_brake.copy_(vector)
    scar.config.tau_danger = 1.0
    assert torch.equal(forward(), reference) and not scar.last_outputs.brake_alarm.any()
    scar.config.tau_danger = 0.0
    assert not torch.equal(forward(), reference) and scar.last_outputs.brake_alarm.all()  # the one door, open
    with torch.no_grad():
        for name, parameter in scar.named_parameters():
            if name.startswith(CRITIC):
                parameter.fill_(float("nan"))
    assert torch.equal(forward(), reference)
    assert torch.isnan(scar.last_outputs.brake_score).all() and not scar.last_outputs.brake_alarm.any()


def test_i8_gradients_stay_on_their_side_under_the_additive_legacy_defaults(model32):
    ids = make_ids(2, 10)
    scar = everything(model32)
    randomize(scar, gates=True)
    marks = window(ids, 3)
    scar.config.tau_safe = scar.config.tau_danger = 0.0  # the brake is open: the critic's door is in use
    scar.train()
    with scar.session("auto", force_relay_mask=True, decision_mask=marks):
        loss = model32(input_ids=ids, labels=ids).loss
    assert scar.last_outputs.brake_alarm.all()
    loss.backward()
    critic = {name: grad_sum(p) for name, p in scar.named_parameters() if name.startswith(("falsifier.", "verdict."))}
    assert critic and not any(critic.values())  # nothing for the falsifier, `P`, `Q` (nor refine / feedback)
    assert all(grad_sum(p) > 0 for p in (scar.rho, scar.bridge.beta, scar.relay_organ.gain, scar.brake.v_brake))
    for loss_on in ("brake_score", "final_d_clash", "brake_gate"):
        scar.zero_grad()
        scar.config.tau_danger = 0.0 if loss_on != "brake_gate" else 0.45  # inside or near the ramp of the hinge
        with scar.session("auto", force_relay_mask=True, decision_mask=marks):
            model32(input_ids=ids)
        outputs = scar.last_outputs
        value = outputs.final_d_clash()[outputs.decision] if loss_on == "final_d_clash" else getattr(outputs, loss_on)
        value.sum().backward()
        assert not any(gradients(scar, ANSWER_PATH).values()), loss_on
        assert grad_sum(scar.brake.v_brake) == 0.0
        if loss_on != "brake_gate":
            assert all(value > 0 for value in gradients(scar, CRITIC).values()), loss_on


# ---------------------------------------------------------------------------------------------- legacy packages
def legacy_dictionary(config: ScarConfig) -> dict:
    """The record a legacy package holds: the config without any field of legacy."""
    return {name: value for name, value in config.to_dict().items() if name not in ADDITIVE_LEGACY_FIELDS}


def battery(scar, model, ids) -> dict[str, torch.Tensor]:
    """Outputs of a set of control sessions that exercises the relay, the critic, the brake and the organs."""
    marks = window(ids, 3)
    sessions = {
        "auto": ("auto", {}),
        "forced": ("auto", {"force_relay_mask": True}),
        "strict": ("strict_causal", {}),
        "window": ("auto", {"decision_window": 3}),
        "mask": ("auto", {"decision_mask": marks, "force_relay_mask": True}),
        "force": ("auto", {"decision_mask": marks, "brake_force": True}),
        "soft": ("auto", {"decision_mask": marks, "force_relay_mask": True, "soft": True}),
        "ablated": ("auto", {"force_relay_mask": True, "ablate": {"falsifier", "anti_repeat"}}),
    }
    found: dict[str, torch.Tensor] = {}
    for label, (mode, session) in sessions.items():
        with scar.session(mode, **session):
            found[label] = logits_of(model, ids)
        outputs = scar.last_outputs
        for name in ("rows", "d_clash", "brake_gate", "brake_weight", "verdict", "cycles", "halt_weights", "u_end"):
            found[f"{label}/{name}"] = getattr(outputs, name).detach().clone()
        found[f"{label}/final"] = outputs.final_d_clash().detach().clone()
    with scar.session("auto", decision_window=2), torch.no_grad():
        found["generate"] = model.generate(ids[:, :6], max_new_tokens=4, do_sample=False)
    with scar.session("auto"):
        found["stepped"] = step_decode(model, ids)[0]
    return found


@pytest.mark.parametrize("role", ["critic", "coupled"])
def test_a_legacy_config_dictionary_reproduces_the_row_brake_legacy_runtime(model32, tmp_path, role):
    """A legacy package: its config has the legacy fields and none of legacy (a legacy package neither)."""
    ids = make_ids(2, 10)
    overrides = {"relay_organ_experts": 4, "aim_rank": 3, "t_max": 3, "audit_fraction": 0.2}
    if role == "coupled":
        overrides = {"falsifier_role": "coupled", "brake_gate": "sigmoid", "brake_scope": "all", "t_max": 3}
    explicit = attach_p2(model32, **overrides)  # every legacy field pinned to its legacy value
    explicit.add_organ("logic_plus", "logic")
    record = legacy_dictionary(explicit.config)
    assert not set(ADDITIVE_LEGACY_FIELDS) & set(record) and record["falsifier_role"] == role
    config = ScarConfig.from_dict(record)
    assert config == explicit.config and {name: getattr(config, name) for name in ROW_BRAKE_LEGACY} == ROW_BRAKE_LEGACY
    assert config != ScarConfig.from_dict({**record, "bridge_init": "zero"})

    randomize(explicit, gates=True)
    balance_gate(explicit, model32, ids)
    with explicit.session("auto", force_relay_mask=True):
        logits_of(model32, ids)
    middle = float(explicit.last_outputs.final_d_clash().median())
    explicit.config.tau_safe = explicit.config.tau_danger = middle  # consensus halts and brakes, on part of the rows
    record = legacy_dictionary(explicit.config)
    state = {name: value.clone() for name, value in explicit.state_dict().items()}
    assert "bridge.beta_logit" in state and "bridge.beta" not in state
    reference = battery(explicit, model32, ids)
    assert bool(reference["mask/brake_gate"].any()) and len(set(reference["forced/verdict"].tolist())) >= 2
    assert len(set(reference["forced/cycles"].tolist())) >= 2  # rows halt in different cycles
    explicit.save_pretrained(tmp_path / "package")
    explicit.detach()

    # (1) An adapter built from the dictionary: the same parameter names, the same behaviour, bit for bit.
    rebuilt = ScarMoE.attach(model32, ScarConfig.from_dict(record))
    assert list(rebuilt.state_dict()) == list(state) and rebuilt.bridge.init == "legacy"
    rebuilt.load_state_dict(state, strict=True)
    found = battery(rebuilt, model32, ids)
    assert set(found) == set(reference)
    for name, expected in reference.items():
        assert same(found[name], expected), name
    assert not torch.isnan(found["forced/d_clash"]).any()  # the critic of legacy scores every relayed row
    rebuilt.detach()

    # (2) The package with the config file as legacy wrote it.
    path = tmp_path / "package" / "adapter_config.json"
    saved = json.loads(path.read_text())
    assert all(saved[name] == ROW_BRAKE_LEGACY[name] for name in ADDITIVE_LEGACY_FIELDS)
    path.write_text(json.dumps({k: v for k, v in saved.items() if k not in ADDITIVE_LEGACY_FIELDS}, indent=2, sort_keys=True))
    loaded = ScarMoE.from_pretrained(model32, tmp_path / "package")
    assert loaded.config == explicit.config and loaded.bridge.init == "legacy"
    assert all(torch.equal(loaded.state_dict()[name], value) for name, value in state.items())
    found = battery(loaded, model32, ids)
    for name, expected in reference.items():
        assert same(found[name], expected), name
    loaded.save_pretrained(tmp_path / "again")  # saved again, the legacy fields are written out with these values
    again = json.loads((tmp_path / "again" / "adapter_config.json").read_text())
    assert {name: again[name] for name in ROW_BRAKE_LEGACY} == ROW_BRAKE_LEGACY

    # (3) It is these fields that carry the behaviour: the same tensors under the new defaults are another model.
    if role == "critic":
        loaded.config.brake_pool, loaded.config.critic_scope = "sequence", "decision"
        marks = window(ids, 3)
        with loaded.session("auto", decision_mask=marks, force_relay_mask=True):
            changed = logits_of(model32, ids)
        outputs = loaded.last_outputs
        assert torch.isnan(outputs.final_d_clash()[~outputs.decision]).all()
        gates = by_sequence(outputs, outputs.brake_gate)
        assert all(bool((g == g[0]).all()) for g in gates)
        assert not torch.equal(changed, reference["mask"])
    loaded.detach()


# ---------------------------------------------------------------------------------------------- A/B with legacy
ROW_BRAKE_LEGACY_COMMIT = "ae4b3ce"  # "legacy: Addendum C runtime, ...": the runtime the legacy packages were made with
ROW_BRAKE_LEGACY_PACKAGE = "scar_moe_row_brake_legacy"
CORE_MODULES = (
    "__init__", "atlas", "backbone", "config", "gate", "interceptor", "io", "losses", "model", "organs", "relay",
    "telemetry", "verdict",
)


@pytest.fixture(scope="module")
def row_brake_legacy(tmp_path_factory):
    """The runtime of legacy, read from the history of this repository and imported under another name.

    Skipped where the history is not there (an exported tree, a shallow clone, no git).
    """
    root = Path(__file__).resolve().parents[1]
    command = ["git", "-C", str(root), "archive", ROW_BRAKE_LEGACY_COMMIT, *(f"scar_moe/{name}.py" for name in CORE_MODULES)]
    try:
        archive = subprocess.run(command, capture_output=True, timeout=120, check=True).stdout
    except (OSError, subprocess.SubprocessError) as error:
        pytest.skip(f"the legacy runtime (commit {ROW_BRAKE_LEGACY_COMMIT}) cannot be read from the git history: {error}")
    target = tmp_path_factory.mktemp("row_brake_legacy")
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(target, filter="data")
    (target / "scar_moe").rename(target / ROW_BRAKE_LEGACY_PACKAGE)
    sys.path.insert(0, str(target))
    try:
        model = importlib.import_module(f"{ROW_BRAKE_LEGACY_PACKAGE}.model")
        config = importlib.import_module(f"{ROW_BRAKE_LEGACY_PACKAGE}.config")
    finally:
        sys.path.remove(str(target))
    assert not hasattr(config, "BRAKE_POOLS") and "brake_pool" not in config.ScarConfig.__dataclass_fields__
    yield SimpleNamespace(ScarMoE=model.ScarMoE, ScarConfig=config.ScarConfig)
    for name in [name for name in sys.modules if name.split(".")[0] == ROW_BRAKE_LEGACY_PACKAGE]:
        del sys.modules[name]


def training_gradients(scar, model, ids) -> dict[str, torch.Tensor]:
    scar.train()
    scar.seed(3)
    scar.zero_grad()
    with scar.session("auto", force_relay_mask=True, decision_mask=window(ids, 3)):
        loss = model(input_ids=ids, labels=ids).loss
    loss.backward()
    found = {"loss": loss.detach().clone()}
    found.update({name: p.grad.clone() for name, p in scar.named_parameters() if p.grad is not None})
    scar.zero_grad()
    scar.eval()
    return found


@pytest.mark.parametrize(
    "overrides",
    [
        {"falsifier_role": "coupled", "brake_gate": "sigmoid", "brake_scope": "all", "t_max": 3},
        {"relay_organ_experts": 4, "aim_rank": 3, "t_max": 3, "audit_fraction": 0.2},
        {"relay_organ_experts": 2, "aim_rank": 2, "aim_scope": "all", "halt_train": "sample", "fork_mode": "split",
         "anti_repeat_mode": "exclusive", "brake_scope": "all"},
    ],
    ids=["coupled_legacy_roles", "row_brake_legacy_defaults", "row_brake_legacy_variants"],
)
def test_a_row_brake_legacy_package_behaves_as_under_the_row_brake_legacy_runtime(row_brake_legacy, tmp_path, overrides):
    """The same adapter under the committed legacy code and under this code: every output is equal, bit for bit."""
    ids = make_ids(2, 10)
    old_model, new_model = build_model(num_experts=32), build_model(num_experts=32)
    old = row_brake_legacy.ScarMoE.attach(old_model, row_brake_legacy.ScarConfig.for_model(old_model, **ZONE, **overrides))
    old.add_organ("logic_plus", "logic")
    randomize(old, gates=True)
    balance_gate(old, old_model, ids)
    with old.session("auto", force_relay_mask=True):
        logits_of(old_model, ids)
    old.config.tau_safe = old.config.tau_danger = float(old.last_outputs.final_d_clash().median())
    record = old.config.to_dict()
    assert not set(ADDITIVE_LEGACY_FIELDS) & set(record)  # what legacy wrote: none of the new fields
    old.save_pretrained(tmp_path / "package")
    reference = {**battery(old, old_model, ids), **training_gradients(old, old_model, ids)}
    assert bool(reference["mask/brake_weight"].any()) and len(set(reference["forced/cycles"].tolist())) >= 2

    # The dictionary and the tensors of legacy in this runtime.
    new = ScarMoE.attach(new_model, ScarConfig.from_dict(record))
    assert all(getattr(new.config, name) == ROW_BRAKE_LEGACY[name] for name in ADDITIVE_LEGACY_FIELDS)
    new.load_state_dict(old.state_dict(), strict=True)
    found = {**battery(new, new_model, ids), **training_gradients(new, new_model, ids)}
    assert set(found) == set(reference)
    for name, expected in reference.items():
        assert same(found[name], expected), name
    new.detach()
    # The package legacy saved, loaded by this runtime.
    loaded = ScarMoE.from_pretrained(new_model, tmp_path / "package")
    assert list(loaded.state_dict()) == list(old.state_dict()) and loaded.bridge.init == "legacy"
    found = {**battery(loaded, new_model, ids), **training_gradients(loaded, new_model, ids)}
    for name, expected in reference.items():
        assert same(found[name], expected), name


# ---------------------------------------------------------------------------------------------- dtypes
@pytest.mark.parametrize("action", ["steer", "signal"])
def test_bfloat16_backbone_under_the_additive_legacy_defaults(action):
    """Float32 adapter on a bfloat16 backbone: exact identity, exact I8, a pooled float32 score and a live brake."""
    model = build_model(num_experts=32).to(torch.bfloat16)
    ids = make_ids(3, 10)
    base = logits_of(model, ids)
    scar = everything(model, brake_action=action)
    assert all(p.dtype == torch.float32 for p in scar.parameters())
    marks = window(ids, 3)
    randomize(scar, gates=False)
    for mode in ("auto", "core=logic", "strict_causal"):
        with scar.session(mode, force_relay_mask=True, decision_mask=marks, brake_force=True):
            assert torch.equal(logits_of(model, ids), base), mode  # identity is exact in bf16 as well

    randomize(scar, gates=True)
    vector = scar.brake.v_brake.detach().clone()
    with torch.no_grad():
        scar.brake.v_brake.zero_()
    reference = run(scar, model, ids, force_relay_mask=True, decision_mask=marks, ablate={"falsifier"})
    assert reference.dtype == torch.bfloat16 and not torch.equal(reference, base)
    means = torch.stack([d.mean() for d in closed_scores(scar, model, ids, force_relay_mask=True, decision_mask=marks)])
    order = means.argsort(descending=True)
    scar.config.tau_danger = float(means[order[0]] + means[order[1]]) / 2.0
    assert torch.equal(run(scar, model, ids, force_relay_mask=True, decision_mask=marks), reference)  # I8
    outputs = scar.last_outputs
    assert outputs.brake_alarm.tolist() == [b == int(order[0]) for b in range(3)]
    for name in ("brake_score", "decision_u0", "brake_gate", "d_clash"):
        assert getattr(outputs, name).dtype == torch.float32, name
    assert torch.allclose(outputs.brake_score, means, atol=1e-6)

    with torch.no_grad():
        scar.brake.v_brake.copy_(vector)
    braked = run(scar, model, ids, force_relay_mask=True, decision_mask=marks)
    trace, outputs = scar.last_trace, scar.last_outputs
    assert trace.committed.dtype == torch.bfloat16 and torch.isfinite(braked.float()).all()
    assert torch.equal(braked, reference) == (action == "signal")  # only `steer` writes the brake term
    assert scar.last_telemetry.summary()["brake_rows"] == (3 if action == "steer" else 0)
    assert scar.last_telemetry.summary()["brake_alarms"] == 1

    scar.train()
    with scar.session("auto", force_relay_mask=True, decision_mask=marks, brake_force=True):
        model(input_ids=ids).logits.float().pow(2).mean().backward()
    for name in ("rho", "relay_organ.gain", "aim.layers.4.B", "bridge.beta", "bridge.U", "bridge.step_emb"):
        grad = dict(scar.named_parameters())[name].grad
        assert grad is not None and grad.dtype == torch.float32 and bool(grad.any()), name
    assert bool(scar.brake.v_brake.grad.any()) == (action == "steer")
    assert all(p.grad is None and p.dtype == torch.bfloat16 for p in model.parameters())
    scar.eval()
    with scar.session("auto", decision_window=3):
        assert model.generate(ids, max_new_tokens=3, do_sample=False).shape == (3, 13)


# ---------------------------------------------------------------------------------------------- the pool itself
def test_group_mean_keeps_a_non_finite_value_inside_its_group():
    values = torch.tensor([1.0, 2.0, float("nan"), 4.0, 6.0, 9.0], requires_grad=True)
    index = torch.tensor([0, 0, 2, 3, 3, 3])
    mean = group_mean(values, index, 5)
    assert mean.dtype == torch.float32 and mean[0].item() == 1.5 and mean[3].item() == pytest.approx(19.0 / 3.0)
    assert torch.isnan(mean).tolist() == [False, True, True, False, True]  # empty groups and the NaN group only
    (mean[0] + mean[3]).backward()
    assert torch.allclose(values.grad, torch.tensor([0.5, 0.5, 0.0, 1 / 3, 1 / 3, 1 / 3]))
    assert torch.isnan(group_mean(torch.zeros(0), torch.zeros(0, dtype=torch.long), 2)).all()
    doubles = group_mean(torch.tensor([1.0, 3.0], dtype=torch.float64), torch.tensor([1, 1]), 2)
    assert doubles.dtype == torch.float32 and doubles[1].item() == 2.0


def test_a_sequence_without_a_finite_score_fails_closed_on_its_own(model32):
    """One sequence whose critic value is broken: its gate stays closed, the other sequences decide as before."""
    ids = make_ids(3, 10)
    scar = live(model32, t_max=1)  # one cycle: the judged rows are the decision rows, in order
    mask = window(ids, 3)
    session = {"decision_mask": mask, "force_relay_mask": True}
    scar.config.tau_safe = scar.config.tau_danger = 0.0  # every finite score opens the gate
    healthy = run(scar, model32, ids, **session)
    reference, committed = scar.last_outputs, scar.last_trace.committed
    assert reference.brake_alarm.all()
    clash = scar.verdict.clash

    def broken(p_acc, q_acc):
        score = clash(p_acc, q_acc)
        return torch.cat([torch.full_like(score[:3], float("nan")), score[3:]])  # the rows of sequence 0

    scar.verdict.clash = broken
    try:
        logits = run(scar, model32, ids, **session)
    finally:
        del scar.verdict.clash
    outputs = scar.last_outputs
    sequence = outputs.rows // outputs.seq_len
    assert torch.isnan(outputs.brake_score).tolist() == [True, False, False]
    assert torch.equal(outputs.brake_score[1:], reference.brake_score[1:])
    assert outputs.brake_alarm.tolist() == [False, True, True]
    assert not bool(outputs.brake_gate[sequence == 0].any())
    assert torch.equal(outputs.brake_gate[sequence > 0], reference.brake_gate[sequence > 0])
    assert torch.isfinite(logits).all() and torch.isfinite(scar.last_trace.committed).all()
    assert torch.equal(scar.last_trace.committed[sequence > 0], committed[sequence > 0])
    assert not torch.equal(scar.last_trace.committed[sequence == 0], committed[sequence == 0])
    assert torch.equal(logits[1:], healthy[1:]) and not torch.equal(logits[0], healthy[0])
    summary = scar.last_telemetry.summary()
    assert summary["scored_sequences"] == 2 and summary["brake_alarms"] == 2 and summary["critic_rows"] == 6
    assert all(math.isfinite(v) for v in summary.values() if not isinstance(v, str))


# ---------------------------------------------------------------------------------------------- staged generation
def padded_prompts(pads=(0, 3, 1), length=9, seed=3) -> tuple[torch.Tensor, torch.Tensor]:
    """Left-padded prompts `(ids, attention_mask)`: row `b` has `pads[b]` padding tokens in front."""
    ids = make_ids(len(pads), length, seed=seed)
    attention = torch.ones(len(pads), length, dtype=torch.long)
    for row, count in enumerate(pads):
        attention[row, :count] = 0
    return ids * attention, attention


def prompt_rows(attention: torch.Tensor, end: int, k: int) -> torch.Tensor:
    """`(B, T)` mask of the last `k` prompt tokens of a left-padded batch whose prompts end before column `end`."""
    mask = torch.zeros(attention.shape, dtype=torch.bool)
    mask[:, max(end - k, 0) : end] = True
    return mask & attention.bool()


def generate(model, scar, ids, attention, new_tokens: int, mode: str = "auto", **session):
    """Greedy `generate()` under a session: `(sequences, step logits (B, n, V), what every forward published)`."""
    seen = []
    handle = model.model.register_forward_hook(
        lambda module, args, output: seen.append((scar.last_outputs, scar.last_trace, scar.last_telemetry))
    )
    try:
        with scar.session(mode, debug=True, **session), torch.no_grad():
            out = model.generate(
                ids, attention_mask=attention, max_new_tokens=new_tokens, do_sample=False, output_logits=True,
                return_dict_in_generate=True,
            )
    finally:
        handle.remove()
    return out.sequences, torch.stack(out.logits, dim=1), seen


def staged_adapter(model, kind: str):
    """`identity`: a fresh relay at gain 1 with a trained-looking critic and brake vector, so the brake term on the
    decision rows is all the adapter adds. `trained`: every parameter random, the gate split over the tokens."""
    scar = attach_p3(model, relay_organ_experts=4, aim_rank=3)
    if kind == "identity":
        randomize(scar, gates=False)
        generator = torch.Generator().manual_seed(7)
        with torch.no_grad():
            scar.rho.fill_(1.0)
            scar.brake.v_brake.copy_(torch.randn(scar.brake.v_brake.shape, generator=generator) * 0.5)
            for name, parameter in scar.named_parameters():
                if name.startswith(CRITIC):
                    parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.1)
    else:
        randomize(scar, gates=True)
        balance_gate(scar, model, make_ids(3, 21, seed=9))
    return scar


@pytest.mark.parametrize("padding", ["left", "right", "none"])
def test_decision_once_mask_is_the_explicit_decision_window_of_a_generation(padding):
    """`decision_mask` + `decision_once` on the last K prompt positions is `decision_window=K`, for the whole
    `generate()` call: same tokens, same score, same committed state, no decision row on a decoding step."""
    from scar_moe.gate import decision_window_rows

    model = build_model(num_experts=32)
    model.generation_config.eos_token_id = None  # every row runs the whole budget
    ids = make_ids(3, 9, seed=3)
    attention = torch.ones(3, 9, dtype=torch.long)
    if padding == "left":
        attention[1, :3] = 0
    elif padding == "right":
        attention[1, 6:] = 0
    ids = ids * attention
    scar = staged_adapter(model, "trained")
    scar.config.tau_safe = scar.config.tau_danger = 0.0  # every scored sequence alarms: the brake term is live
    window, window_logits, by_window = generate(model, scar, ids, attention, 6, decision_window=2)
    mask = decision_window_rows(3, 9, 2, attention.bool().reshape(-1)).view(3, 9)
    assert int(mask.sum()) == 6 and bool(mask[1, 4:6].all() if padding == "right" else mask[:, -2:].all())
    once, once_logits, by_mask = generate(model, scar, ids, attention, 6, decision_mask=mask, decision_once=True)
    assert torch.equal(once, window) and torch.equal(once_logits, window_logits) and once.shape == (3, 15)
    assert len(by_mask) == len(by_window) == 6
    (first, trace, telemetry), (reference, reference_trace, _) = by_mask[0], by_window[0]
    assert torch.equal(telemetry.decision, mask) and first.brake_alarm.all()
    assert torch.equal(first.brake_score, reference.brake_score) and torch.isfinite(first.brake_score).all()
    assert torch.equal(first.rows, reference.rows) and torch.equal(first.brake_gate, reference.brake_gate)
    assert torch.equal(trace.committed, reference_trace.committed)  # the committed prompt rows, bit for bit
    for outputs, _, step in by_mask[1:]:  # the decoding steps: no decision row, no score, and no error
        assert step.decision.shape == (3, 1) and not step.decision.any()
        assert torch.isnan(outputs.brake_score).all() and not outputs.brake_alarm.any()
    assert any(bool(step.relayed.any()) for _, _, step in by_mask[1:])  # the gate still relays what it selects
    # ... and the brake on those rows is what the generation would lose without them.
    plain, plain_logits, _ = generate(model, scar, ids, attention, 6)
    assert (plain_logits - once_logits).abs().max() > 1e-2


@pytest.mark.parametrize("kind", ["identity", "trained"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_a_continued_stage_with_the_prompt_mask_is_the_single_pass_generation(kind, dtype):
    """A generation cut after `n` tokens and continued from prompt + what was written, with the decision rows of
    the prompt named for the continued stage, is the uncut generation: the same tokens, and on the prompt's
    decision rows the score, gate and committed state of the first stage, to the rounding of recomputing the
    prefix in one forward (measured here: at most 6e-8 on the score, 3e-8 on the state, 1.5e-7 on the logits in
    fp32, as for the base model's own continued stage, and nothing in bf16; the bounds below are 1e-6 / 1e-5)."""
    model = build_model(num_experts=32).to(dtype)
    model.generation_config.eos_token_id = None
    ids, attention = padded_prompts()
    prompt_end, k, total, cut = ids.shape[1], 3, 10, 4
    scar = staged_adapter(model, kind)
    scar.config.tau_safe, scar.config.tau_danger = 0.0, 1.0
    scores = generate(model, scar, ids, attention, 1, decision_window=k)[2][0][0].brake_score
    order = scores.argsort()
    scar.config.tau_danger = float(scores[order[0]] + scores[order[1]]) / 2.0  # two of the three sequences alarm

    single, single_logits, single_seen = generate(model, scar, ids, attention, total, decision_window=k)
    quiet = generate(model, scar, ids, attention, total, decision_window=k, ablate={"brake"})[0]
    assert single_seen[0][0].brake_alarm.tolist() == [b != int(order[0]) for b in range(3)]
    assert not torch.equal(quiet, single)  # the brake on the prompt rows decides what is written
    if kind == "identity":  # ... and it is all this adapter adds: without it, the base model
        with scar.session("off"), torch.no_grad():
            base = model.generate(ids, attention_mask=attention, max_new_tokens=total, do_sample=False)
        assert torch.equal(quiet, base)
    else:  # the gate relays tokens of the prompt and of the answer besides the decision rows
        assert single_seen[0][0].num_rows > 3 * k and any(bool(s.relayed.any()) for _, _, s in single_seen[1:])

    # Stage 1: the first `cut` tokens. Stage 2: a new `generate()` over prompt + those tokens.
    mask = prompt_rows(attention, prompt_end, k)
    first, first_logits, first_seen = generate(model, scar, ids, attention, cut, decision_mask=mask, decision_once=True)
    assert torch.equal(first, single[:, : prompt_end + cut]) and torch.equal(first_logits, single_logits[:, :cut])
    longer = torch.cat([attention, torch.ones(3, cut, dtype=torch.long)], dim=1)
    mask = prompt_rows(longer, prompt_end, k)  # the same tokens of the prompt, inside the longer input
    second, second_logits, second_seen = generate(
        model, scar, first, longer, total - cut, decision_mask=mask, decision_once=True
    )
    assert torch.equal(second, single)  # the continuation tokens of the single pass, exactly
    assert (second_logits.float() - single_logits[:, cut:].float()).abs().max() <= 1e-5
    (start, start_trace, start_telemetry), (again, again_trace, again_telemetry) = first_seen[0], second_seen[0]
    assert torch.equal(again_telemetry.decision, mask) and torch.equal(start_telemetry.decision, mask[:, :prompt_end])
    assert torch.allclose(again.brake_score, start.brake_score, atol=1e-6)
    assert torch.equal(again.brake_alarm, start.brake_alarm) and torch.allclose(again.decision_u0, start.decision_u0)
    assert torch.allclose(again.brake_gate[again.decision], start.brake_gate[start.decision], atol=1e-5)
    again_state, start_state = again_trace.committed[again.decision], start_trace.committed[start.decision]
    assert torch.allclose(again_state.float(), start_state.float(), atol=1e-6)
    assert again.num_rows >= start.num_rows  # the gate also relays tokens of the answer written so far
    assert all(not telemetry.decision.any() for _, _, telemetry in second_seen[1:])

    # The rows that go on are batched among themselves: other rows, another padding, the same generation.
    rows = [0, 2]
    trim = int(longer[rows].argmax(dim=1).min())  # padding columns the smaller batch no longer needs
    assert trim == 0 or not bool(longer[rows][:, :trim].any())
    part_attention = longer[rows][:, trim:]
    part_mask = prompt_rows(part_attention, prompt_end - trim, k)
    part, part_logits, part_seen = generate(
        model, scar, first[rows][:, trim:], part_attention, total - cut, decision_mask=part_mask, decision_once=True
    )
    assert torch.equal(part[:, -(total - cut) :], single[rows][:, -(total - cut) :])
    assert (part_logits.float() - single_logits[rows][:, cut:].float()).abs().max() <= 1e-5
    assert torch.allclose(part_seen[0][0].brake_score, start.brake_score[rows], atol=1e-6)
    assert torch.equal(part_seen[0][0].brake_alarm, start.brake_alarm[rows])

    # What a continued stage is without it: no decision rows (the commit and the brake on the prompt rows are
    # gone), or a window on the last tokens, which are tokens of the answer.
    for session in ({}, {"decision_window": k}):
        other, other_logits, other_seen = generate(model, scar, first, longer, total - cut, **session)
        assert (other_logits.float() - single_logits[:, cut:].float()).abs().max() > 1e-2, session
        marked = other_seen[0][2].decision
        assert not bool((marked & mask).any()) and int(marked.sum()) == (3 * k if session else 0)


def test_decision_once_ignores_the_mask_on_cached_forwards_only(model32):
    ids = make_ids(2, 10)
    scar = live(model32)
    mask = window(ids[:, :5], 2)  # (2, 5): the forward that starts the sequence
    with pytest.raises(ValueError, match="decision_once.*decision_mask"):
        scar.session("auto", decision_once=True).__enter__()
    with pytest.raises(ValueError, match="decision_once.*decision_mask"):
        scar.session("auto", decision_window=2, decision_once=True).__enter__()
    with pytest.raises(TypeError, match="decision_once"):
        scar.session("auto", decision_mask=mask, decision_once=1).__enter__()

    def decided() -> torch.Tensor:
        return scar.last_telemetry.decision

    # With the flag: the mask applies to the forward that starts a sequence, whatever follows it from the cache.
    with scar.session("auto", decision_mask=mask, decision_once=True), torch.no_grad():
        start = model32(input_ids=ids[:, :5], use_cache=True)
        assert torch.equal(decided(), mask) and torch.isfinite(scar.last_outputs.brake_score).all()
        step = model32(input_ids=ids[:, 5:6], cache=start.cache, use_cache=True)  # a decoding step
        assert decided().shape == (2, 1) and not decided().any()
        chunk = model32(input_ids=ids[:, 6:], cache=step.cache, use_cache=True)  # a cached chunk of another shape
        assert decided().shape == (2, 4) and not decided().any()
        again = model32(input_ids=ids[:, :5], use_cache=True)  # the next sequence of the block starts: marked
        assert torch.equal(decided(), mask) and torch.equal(again.logits, start.logits)
        # A cached forward that happens to have the mask's shape is a continuation all the same.
        same_shape = model32(input_ids=ids[:, 5:], cache=again.cache, use_cache=True)
        assert decided().shape == (2, 5) and not decided().any()
        assert torch.isnan(scar.last_outputs.brake_score).all()
        # ... but a forward that starts a sequence with another shape is an error, never an unmarked forward.
        wrong = re.escape("decision_mask has shape (2, 5) but this forward has (B, T) = (2, 10)")
        with pytest.raises(ValueError, match=wrong):
            model32(input_ids=ids)
        with pytest.raises(ValueError, match="decision_mask has shape"):
            model32(input_ids=ids[:, :1], use_cache=True)
    # Without the flag nothing changed: the mask must match every forward, cached or not.
    with scar.session("auto", decision_mask=mask), torch.no_grad():
        start_plain = model32(input_ids=ids[:, :5], use_cache=True)
        assert torch.equal(start_plain.logits, start.logits) and torch.equal(decided(), mask)
        with pytest.raises(ValueError, match="decision_mask has shape.*5 cached tokens: pass decision_once=True"):
            model32(input_ids=ids[:, 5:6], cache=start_plain.cache, use_cache=True)
        marked = model32(input_ids=ids[:, 5:], cache=start_plain.cache, use_cache=True)  # same shape: it applies
        assert torch.equal(decided(), mask) and not torch.equal(marked.logits, same_shape.logits)
        with pytest.raises(ValueError, match="decision_mask has shape") as error:
            model32(input_ids=ids)
        assert "decision_once" not in str(error.value)  # no cache here: the hint would be wrong

    # A harness that drives the layers itself says how much was processed before (`begin_forward`).
    captured = {}
    layer = model32.model.layers[scar.config.l_start]
    handle = layer.register_forward_pre_hook(
        lambda module, args, kwargs: captured.update(args=args, kwargs=dict(kwargs)), with_kwargs=True
    )
    logits_of(model32, ids[:, :5])
    handle.remove()
    with scar.session("auto", decision_mask=mask, decision_once=True), torch.no_grad():
        scar.begin_forward()
        layer(*captured["args"], **captured["kwargs"])
        assert torch.equal(scar._state.decision.deciding.view(2, 5), mask)
        scar.begin_forward(past_length=7)
        layer(*captured["args"], **captured["kwargs"])
        assert not scar._state.decision.deciding.any()
    scar._state = None

    # The other session options keep their meaning: a forced gate is forced on the start forward's rows, a
    # single teacher-forced forward (training, scoring) is a start forward with or without the flag.
    with scar.session("auto", decision_mask=mask, decision_once=True, brake_force=True), torch.no_grad():
        forced = model32(input_ids=ids[:, :5], use_cache=True)
        assert scar.last_outputs.brake_alarm.all() and int(scar.last_telemetry.braked.sum()) == 4
        model32(input_ids=ids[:, 5:6], cache=forced.cache, use_cache=True)
        assert not scar.last_telemetry.braked.any()
    scar.train()
    full = window(ids, 3)
    found = []
    for once in (False, True):
        scar.seed(0)
        with scar.session("auto", decision_mask=full, decision_once=once), torch.no_grad():
            found.append((model32(input_ids=ids).logits, scar.last_outputs.brake_score))
    assert torch.equal(found[0][0], found[1][0]) and torch.equal(found[0][1], found[1][1])
