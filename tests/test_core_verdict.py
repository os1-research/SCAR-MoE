"""Verdict head : clash, decision table, fusion, brake, commit, soft halting."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from conftest import attach, logits_of, randomize

from scar_moe.verdict import (
    VERDICT_BRAKE,
    VERDICT_CONSENSUS,
    VERDICT_FAST,
    VERDICT_NAMES,
    VERDICT_UNRESOLVED,
    EpistemicBrake,
    LowRankInject,
    VerdictHead,
    commit,
    commit_gain,
)

TABLE = dict(t_min=1, t_max=2, tau_safe=0.3, tau_loop=0.5, tau_danger=0.7)


def forced(scar, model, ids, **session):
    with scar.session("auto", force_relay_mask=True, debug=True, **session):
        return logits_of(model, ids)


# ---------------------------------------------------------------------------------------------- unit level
def test_decision_table_branches():
    d = torch.tensor([0.1, 0.1, 0.5, 0.9, 0.7, 0.29])
    u = torch.tensor([0.2, 0.8, 0.2, 0.2, 0.9, 0.49])
    halt, _ = VerdictHead.decide(d, u, 1, **TABLE)
    assert halt.tolist() == [True, False, False, False, False, True]  # consensus needs D < tau_safe AND u < tau_loop
    halt, code = VerdictHead.decide(d, u, 2, **TABLE)
    assert halt.all()  # every row stops at T_max
    assert code.tolist() == [
        VERDICT_CONSENSUS,
        VERDICT_UNRESOLVED,  # low clash but still uncertain
        VERDICT_UNRESOLVED,  # tau_safe <= D < tau_danger
        VERDICT_BRAKE,  # D >= tau_danger
        VERDICT_BRAKE,
        VERDICT_CONSENSUS,
    ]
    halt, _ = VerdictHead.decide(d, u, 1, **{**TABLE, "t_min": 2})
    assert not halt.any()  # no consensus halt before T_min
    assert VERDICT_NAMES == ("fast", "consensus", "unresolved", "brake") and VERDICT_FAST == 0


def test_clash_score():
    torch.manual_seed(0)
    head = VerdictHead(hidden_size=16, hc_count=4, clash_dim=8, refine_rank=4)
    p, q = torch.randn(5, 16), torch.randn(5, 16)
    d = head.clash(p, q)
    expected = 0.5 * (1 - F.cosine_similarity(p @ head.P.T, q @ head.Q.T, dim=-1))
    assert torch.allclose(d, expected, atol=1e-6) and ((d >= 0) & (d <= 1)).all()
    with torch.no_grad():
        head.Q.copy_(head.P)
    assert head.clash(p, p).abs().max() < 1e-6  # agreement
    assert (head.clash(p, -p) - 1).abs().max() < 1e-6  # head-on conflict
    assert torch.allclose(head.clash(torch.zeros(2, 16), q[:2]), torch.full((2,), 0.5))
    assert head.clash(p.to(torch.bfloat16), q.to(torch.bfloat16)).dtype == torch.float32


def test_fusion_and_low_rank_inject():
    torch.manual_seed(0)
    head = VerdictHead(hidden_size=16, hc_count=4, clash_dim=8, refine_rank=4)
    inject = head.refine
    assert isinstance(inject, LowRankInject) and not bool(inject.up.any()) and bool(inject.down.any())  # silent at init
    assert torch.equal(inject.stream_scale, torch.ones(4))
    with torch.no_grad():
        inject.stream_scale.copy_(torch.tensor([1.0, 2.0, 0.0, -1.0]))
        inject.up.normal_(std=0.1)
    q = torch.randn(3, 16)
    assert torch.allclose(inject(q), inject(7.0 * q), atol=1e-5)  # reads the RMS-normalised input
    low = (q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + 1e-6)) @ inject.down.T @ inject.up.T
    injected = inject(q)
    assert injected.shape == (3, 64)
    assert torch.allclose(injected.view(3, 4, 16), low[:, None, :] * inject.stream_scale[None, :, None], atol=1e-6)
    proposal, d = torch.randn(3, 64), torch.tensor([0.0, 0.5, 1.0])
    fused = head.fuse(proposal, d, q, eta=2.0)
    assert torch.allclose(fused, proposal - 2.0 * (1 - d)[:, None] * injected, atol=1e-6)
    assert torch.equal(fused[2], proposal[2])  # full clash: the critique is not applied
    assert torch.equal(head.fuse(proposal, d, None, eta=2.0), proposal)


def test_brake_and_commit_formulas():
    brake = EpistemicBrake(state_size=8)
    assert not bool(brake.v_brake.any())
    d = torch.tensor([0.2, 0.7, 0.9])
    strength = EpistemicBrake.strength(d, tau_danger=0.7, alpha_b=10.0)
    assert torch.allclose(strength, torch.sigmoid(10.0 * (d - 0.7))) and strength[1] == 0.5
    with torch.no_grad():
        brake.v_brake.copy_(torch.arange(8.0))
    term = brake(strength, kappa=0.5)
    assert torch.allclose(term, 0.5 * strength[:, None] * torch.arange(8.0))
    h_end0, fused = torch.randn(3, 8), torch.randn(3, 8)
    u0, rho = torch.tensor([0.2, 0.5, 1.0]), torch.tensor(0.6)
    soft = commit(h_end0, fused, u0, rho, term, "soft")
    assert torch.allclose(soft, h_end0 + 0.6 * u0[:, None] * (fused - h_end0) + term, atol=1e-6)
    for weighting in ("straight_through", "hard"):  # the gain is rho for every row, whatever u is
        out = commit(h_end0, fused, u0, rho, term, weighting)
        assert torch.allclose(out, h_end0 + 0.6 * (fused - h_end0) + term, atol=1e-6)
    assert torch.equal(commit(h_end0, fused, u0, rho, term), commit(h_end0, fused, u0, rho, term, "straight_through"))
    # A closed commit gate is an exact identity, in any stream dtype and under every weighting.
    for dtype in (torch.float32, torch.bfloat16):
        base = h_end0.to(dtype)
        for weighting in ("straight_through", "soft", "hard"):
            assert torch.equal(commit(base, fused, u0, torch.tensor(0.0), torch.zeros(3, 8), weighting), base)
    with pytest.raises(ValueError, match="commit_weighting"):
        commit(h_end0, fused, u0, rho, term, "half")


def test_commit_gain_weightings_and_gate_gradient():
    u = torch.tensor([0.05, 0.5, 0.93], requires_grad=True)
    rho = torch.tensor(0.25, requires_grad=True)
    straight = commit_gain(u, rho, "straight_through")
    assert torch.equal(straight.detach(), torch.full((3,), 0.25))  # exactly rho, even for u = 0.05
    straight.sum().backward()
    assert torch.equal(u.grad, torch.full((3,), 0.25)) and rho.grad.item() == 3.0  # gradient still reaches the gate
    u.grad, rho.grad = None, None
    soft = commit_gain(u, rho, "soft")
    assert torch.allclose(soft, 0.25 * u)
    soft.sum().backward()
    assert torch.equal(u.grad, torch.full((3,), 0.25)) and rho.grad.item() == pytest.approx(1.48)
    u.grad, rho.grad = None, None
    hard = commit_gain(u, rho, "hard")
    assert torch.equal(hard.detach(), torch.full((3,), 0.25))
    hard.sum().backward()
    assert u.grad is None and rho.grad.item() == 3.0  # no gradient to the gate


def test_halting_probability():
    d, u = torch.tensor([0.1, 0.3, 0.9]), torch.tensor([0.1, 0.5, 0.1])
    lam = VerdictHead.halting_probability(d, u, tau_safe=0.3, tau_loop=0.5, temperature=0.1)
    assert torch.allclose(lam, torch.sigmoid((0.3 - d) / 0.1) * torch.sigmoid((0.5 - u) / 0.1))
    assert lam[0] > 0.85 and lam[1] == pytest.approx(0.25) and lam[2] < 0.01


# ---------------------------------------------------------------------------------------------- inside the relay
def expected_commit(scar, trace, outputs, fused):
    gain = scar.rho * (outputs.u0 if scar.config.commit_weighting == "soft" else torch.ones_like(outputs.u0))
    brake = scar.config.kappa * outputs.brake_weight[:, None] * scar.brake.v_brake
    return (trace.h_end0 + gain[:, None] * (fused - trace.h_end0) + brake).detach()


def test_consensus_halt_after_first_cycle(model, ids):
    scar = attach(model)
    randomize(scar, gates=True)
    with torch.no_grad():
        scar.exit_probe.weight.zero_()
        scar.exit_probe.bias.fill_(-4.0)  # u_end ~ 0.02 < tau_loop
    scar.config.tau_safe = scar.config.tau_danger = 1.0  # D < tau_safe always
    forced(scar, model, ids)
    outputs, trace, telemetry = scar.last_outputs, scar.last_trace, scar.last_telemetry
    assert len(trace.cycles) == 1 and (outputs.cycles == 1).all() and (outputs.verdict == VERDICT_CONSENSUS).all()
    assert outputs.active[0].all() and not outputs.active[1].any()
    assert torch.equal(outputs.halt_weights, torch.tensor([[1.0], [0.0]]).expand(2, ids.numel()))
    assert not bool(outputs.brake_weight.any())
    assert torch.allclose(trace.committed, expected_commit(scar, trace, outputs, trace.cycles[0].fused), atol=1e-5)
    assert telemetry.summary()["verdict_consensus"] == ids.numel() and telemetry.summary()["mean_cycles"] == 1.0
    assert torch.isnan(telemetry.d_clash[1]).all() and not torch.isnan(telemetry.d_clash[0]).any()

    scar.config.t_min = 2  # consensus may not halt before T_min
    forced(scar, model, ids)
    assert (scar.last_outputs.cycles == 2).all() and (scar.last_outputs.verdict == VERDICT_CONSENSUS).all()
    scar.config.t_min = 1
    with torch.no_grad():
        scar.exit_probe.bias.fill_(4.0)  # still uncertain: no consensus, another cycle
    forced(scar, model, ids)
    assert (scar.last_outputs.cycles == 2).all() and (scar.last_outputs.verdict == VERDICT_UNRESOLVED).all()


def test_unresolved_and_brake_at_t_max(model, ids):
    scar = attach(model)
    randomize(scar, gates=True)
    scar.config.tau_safe, scar.config.tau_danger = 0.0, 1.0  # never safe, never dangerous
    base_relay = forced(scar, model, ids)
    outputs, trace = scar.last_outputs, scar.last_trace
    assert (outputs.cycles == 2).all() and (outputs.verdict == VERDICT_UNRESOLVED).all()
    assert not bool(outputs.brake_weight.any())
    assert torch.equal(outputs.halt_weights[1], torch.ones(ids.numel()))
    assert torch.allclose(trace.committed, expected_commit(scar, trace, outputs, trace.cycles[1].fused), atol=1e-5)

    scar.config.tau_danger = 0.0  # D >= tau_danger for every row: epistemic brake
    braked = forced(scar, model, ids)
    outputs, trace = scar.last_outputs, scar.last_trace
    assert (outputs.verdict == VERDICT_BRAKE).all() and scar.last_telemetry.summary()["verdict_brake"] == ids.numel()
    strength = torch.sigmoid(scar.config.alpha_b * (trace.cycles[1].d_clash - 0.0))
    assert torch.allclose(outputs.brake_weight, strength, atol=1e-6)
    with_brake = expected_commit(scar, trace, outputs, trace.cycles[1].fused)
    assert torch.allclose(trace.committed, with_brake, atol=1e-5)
    assert not torch.allclose(braked, base_relay)  # the steering vector reaches the logits
    with torch.no_grad():
        scar.brake.v_brake.zero_()
    assert torch.equal(forced(scar, model, ids), base_relay)  # v_brake is the only thing the brake adds


def test_strict_causal_tightens_tau_danger_and_core_lowers_tau_loop(model, ids):
    scar = attach(model)
    randomize(scar, gates=True)
    scar.config.tau_safe = 0.0
    forced(scar, model, ids)
    d_last = scar.last_trace.cycles[1].d_clash
    scar.config.tau_danger = float(d_last.max()) + 0.01
    forced(scar, model, ids)
    assert (scar.last_outputs.verdict == VERDICT_UNRESOLVED).all()
    with scar.session("strict_causal"):
        logits_of(model, ids)
    tightened = scar.config.tau_danger * scar.config.strict_danger_scale
    assert tightened < float(d_last.max())
    assert torch.equal(scar.last_outputs.verdict == VERDICT_BRAKE, d_last >= tightened)
    assert scar.last_telemetry.gated.all()

    with torch.no_grad():
        scar.gate.weight.zero_()
        scar.gate.bias.fill_(float(torch.logit(torch.tensor(0.45))))  # between 0.8 * tau_loop and tau_loop
    logits_of(model, ids)
    assert not scar.last_telemetry.gated.any()
    with scar.session("core=logic"):
        logits_of(model, ids)
    assert scar.last_telemetry.gated.all() and scar.last_telemetry.mode == "core"


@pytest.mark.parametrize("how", ["force_relay_mask", "strict_causal", "audit"])
def test_a13_straight_through_commit_does_not_vanish_with_a_closed_gate(model, ids, how):
    """With `rho = 0.25` every relayed row commits 25% of the relay result, although the gate says u ~ 0.05."""
    scar = attach(model, audit_fraction=1.0 if how == "audit" else 0.0)
    assert scar.config.commit_weighting == "straight_through"  # the default (A13)
    randomize(scar, gates=True)
    with torch.no_grad():
        scar.rho.fill_(0.25)
        scar.gate.weight.mul_(0.1)
        scar.gate.bias.fill_(-3.0)  # u ~ 0.05 everywhere: nothing is gated on its own
    scar.config.tau_safe, scar.config.tau_danger = 0.0, 1.0  # two cycles, no brake

    def run(**session):
        mode = "strict_causal" if how == "strict_causal" else "auto"
        force = True if how == "force_relay_mask" else None
        with scar.session(mode, force_relay_mask=force, debug=True, **session):
            return logits_of(model, ids)

    run()
    outputs, trace, telemetry = scar.last_outputs, scar.last_trace, scar.last_telemetry
    assert outputs.num_rows == ids.numel() and float(outputs.u0.max()) < 0.1
    assert telemetry.audited.all() if how == "audit" else telemetry.gated.all()
    fused = trace.cycles[-1].fused
    assert torch.equal(trace.committed, trace.h_end0 + 0.25 * (fused - trace.h_end0))  # exactly, no u factor
    scar.config.tau_danger = 0.0  # ... plus the brake term when the epistemic brake fires
    run()
    outputs, trace = scar.last_outputs, scar.last_trace
    brake = scar.config.kappa * outputs.brake_weight[:, None] * scar.brake.v_brake.detach()
    assert bool(outputs.brake_weight.all())
    with_brake = trace.h_end0 + 0.25 * (trace.cycles[-1].fused - trace.h_end0) + brake
    assert torch.allclose(trace.committed, with_brake, atol=1e-6)
    scar.config.tau_danger = 1.0

    scar.config.commit_weighting = "soft"  # the pre-A13 rule scales the commit by u
    run()
    outputs, trace = scar.last_outputs, scar.last_trace
    soft = trace.h_end0 + 0.25 * outputs.u0.detach()[:, None] * (trace.cycles[-1].fused - trace.h_end0)
    assert torch.allclose(trace.committed, soft, atol=1e-6)
    scar.config.commit_weighting = "hard"
    run()
    trace = scar.last_trace
    assert torch.equal(trace.committed, trace.h_end0 + 0.25 * (trace.cycles[-1].fused - trace.h_end0))


@pytest.mark.parametrize("weighting, gate_trains", [("straight_through", True), ("soft", True), ("hard", False)])
def test_a13_gate_gradient_under_each_commit_weighting(model, ids, weighting, gate_trains):
    scar = attach(model, commit_weighting=weighting)
    randomize(scar, gates=True)
    with torch.no_grad():
        scar.rho.fill_(0.25)
    scar.train()
    with scar.session("auto", force_relay_mask=True, debug=True):
        loss = model(input_ids=ids, labels=ids).loss
    loss.backward()
    outputs, trace = scar.last_outputs, scar.last_trace
    mixture = sum(p[:, None] * c.fused for p, c in zip(outputs.halt_weights.detach(), trace.cycles))
    assert torch.allclose(trace.committed, expected_commit(scar, trace, outputs, mixture), atol=1e-5)
    gate = [scar.gate.proj, scar.gate.weight, scar.gate.bias, scar.gate.summary.gain]
    if gate_trains:  # the gate still learns where the relay helps
        assert all(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in gate)
    else:
        assert all(p.grad is None or not bool(p.grad.any()) for p in gate)
    assert bool(scar.rho.grad) and bool(scar.exit_probe.weight.grad.any())
    assert all(p.grad is None for p in model.parameters())


def test_soft_halting_mixture(model, ids):
    scar = attach(model, t_max=3)
    randomize(scar, gates=True)
    scar.train()
    with scar.session("auto", force_relay_mask=True, debug=True), torch.no_grad():
        model(input_ids=ids)
    outputs, trace, cfg = scar.last_outputs, scar.last_trace, scar.config
    n = ids.numel()
    assert len(trace.cycles) == 3 and outputs.active.all() and (outputs.cycles == 3).all()
    lam = [
        VerdictHead.halting_probability(c.d_clash, c.u_end, cfg.tau_safe, cfg.tau_loop, cfg.halt_temperature)
        for c in trace.cycles
    ]
    p1, p2 = lam[0], lam[1] * (1 - lam[0])
    p3 = (1 - lam[0]) * (1 - lam[1])  # explicit remainder at T_max (A10)
    expected = torch.stack([p1, p2, p3])
    assert torch.allclose(outputs.halt_weights, expected, atol=1e-6)
    assert torch.allclose(outputs.halt_weights.sum(0), torch.ones(n), atol=1e-6)
    strength = torch.sigmoid(cfg.alpha_b * (trace.cycles[2].d_clash - cfg.tau_danger))
    assert torch.allclose(outputs.brake_weight, p3 * strength, atol=1e-6)  # soft brake weighted by p_Tmax
    mixture = sum(p[:, None] * c.fused for p, c in zip(expected, trace.cycles))
    assert torch.allclose(trace.committed, expected_commit(scar, trace, outputs, mixture), atol=1e-5)
    assert torch.allclose(outputs.final_d_clash(), (expected * outputs.d_clash).sum(0))
    assert torch.allclose(outputs.expected_cycles(), p1 + 2 * p2 + 3 * p3, atol=1e-6)

    scar.config.t_min = 2  # lam_1 is forced to zero
    with scar.session("auto", force_relay_mask=True), torch.no_grad():
        model(input_ids=ids)
    assert not bool(scar.last_outputs.halt_weights[0].any())
    assert torch.allclose(scar.last_outputs.halt_weights.sum(0), torch.ones(n), atol=1e-6)


def test_soft_override_in_eval_mode_and_hard_in_training(model, ids):
    scar = attach(model)
    randomize(scar, gates=True)
    hard = forced(scar, model, ids)
    assert not scar.last_telemetry.soft
    soft = forced(scar, model, ids, soft=True)
    assert scar.last_telemetry.soft and not torch.allclose(soft, hard)
    assert ((scar.last_outputs.halt_weights > 0) & (scar.last_outputs.halt_weights < 1)).any()
    scar.train()
    assert torch.equal(forced(scar, model, ids, soft=False), hard)


def test_sampled_halting_commits_one_cycle_per_row(model, ids):
    scar = attach(model, t_max=3, halt_train="sample", seed=5)
    randomize(scar, gates=True)
    with torch.no_grad():
        scar.exit_probe.weight.zero_()
        scar.exit_probe.bias.fill_(-4.0)
    scar.config.tau_safe = 0.52  # halting probabilities well inside (0, 1)
    scar.train()

    def run():
        with scar.session("auto", force_relay_mask=True, debug=True), torch.no_grad():
            model(input_ids=ids)
        return scar.last_outputs, scar.last_trace

    outputs, trace = run()
    fused = torch.stack([c.fused for c in trace.cycles])  # (T, n, D)
    candidates = torch.stack([expected_commit(scar, trace, outputs, f) for f in fused])
    match = (candidates - trace.committed).abs().amax(-1) < 1e-5  # (T, n)
    assert (match.sum(0) >= 1).all(), "every row commits the proposal of exactly one cycle"
    picked = match.float().argmax(0)
    assert len(set(picked.tolist())) > 1, "rows should stop at different cycles"
    assert torch.allclose(outputs.halt_weights.sum(0), torch.ones(ids.numel()), atol=1e-6)  # still p_t
    assert ((outputs.halt_weights > 0.01) & (outputs.halt_weights < 0.99)).any()
    second, _ = run()  # the seeded generator advances: a new draw
    again = attach_again(scar, model, ids)
    assert torch.equal(again, trace.committed) and second is not outputs


def attach_again(scar, model, ids):
    """Rebuild the same adapter: the first sampled draw is reproducible from `config.seed`."""
    state = {k: v.clone() for k, v in scar.state_dict().items()}
    config = scar.config
    scar.detach()
    clone = type(scar).attach(model, config)
    clone.load_state_dict(state)
    clone.train()
    with clone.session("auto", force_relay_mask=True, debug=True), torch.no_grad():
        model(input_ids=ids)
    return clone.last_trace.committed


def test_adaptive_uncertainty_commit_and_convergence_early_halting(model, ids):
    """Adaptive uncertainty commit suppresses 1-hop overshoot and convergence_tol halts settled multi-cycle rows early."""
    from scar_moe import ScarConfig, ScarMoE
    from scar_moe.verdict import VERDICT_CONSENSUS, commit

    # 1. Unit check on commit_weighting='adaptive_uncertainty':
    h0 = torch.ones(2, 16)
    fused = torch.full((2, 16), 3.0)
    u0 = torch.tensor([0.80, 0.80], requires_grad=True)  # Governor escalated both prompts at Token 0
    u_final = torch.tensor([0.02, 0.75], requires_grad=True)  # Row 0 settled (1-hop), Row 1 genuinely deep
    rho = torch.tensor(0.8, requires_grad=True)
    brake = torch.zeros(2, 16)

    committed = commit(h0, fused, u0, rho, brake, weighting="adaptive_uncertainty", u_final=u_final)
    st_committed = commit(h0, fused, u0.detach(), rho.detach(), brake, weighting="straight_through")
    drift_row0 = float((committed[0] - h0[0]).detach().abs().max())
    drift_row1 = float((committed[1] - h0[1]).detach().abs().max())
    st_drift = float((st_committed[0] - h0[0]).abs().max())
    assert drift_row0 < 0.10 * st_drift, "settled low-u_final row must suppress relay overshoot"
    assert abs(drift_row1 - st_drift) <= 1e-5 * max(st_drift, 1.0), "high-uncertainty row must commit full rho"
    committed.sum().backward()
    assert rho.grad is not None and u_final.grad is not None

    # 2. End-to-end LatentRelay convergence_tol early halting on settled proposals:

    cfg = ScarConfig.for_model(
        model,
        l_start=3,
        l_fork=5,
        l_end=6,
        t_max=3,
        t_min=1,
        commit_weighting="adaptive_uncertainty",
        convergence_tol=0.05,
    )
    scar = ScarMoE.attach(model, cfg)
    with torch.no_grad():
        # Force exit_probe high (so exit_probe alone would NEVER halt before t_max=3),
        # while the silent/identity relay proposals converge immediately at cycle 1 (`||p_1 - h_end0|| == 0 <= 0.05`)!
        scar.exit_probe.weight.zero_()
        scar.exit_probe.bias.fill_(5.0)
        scar.rho.fill_(0.5)
    with scar.session("auto", force_relay_mask=True):
        _ = logits_of(model, ids)
    assert int(scar.last_outputs.cycles.max().item()) == 1, "converged rows must halt at cycle 1 instead of t_max=3"
    assert (scar.last_outputs.verdict == VERDICT_CONSENSUS).all()
    scar.detach()
