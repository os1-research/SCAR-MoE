"""ROW_BRAKE_LEGACY C1: the falsifier as a pure critic, and invariant I8 (brake closed => the output ignores the falsifier)."""

from __future__ import annotations

import pytest
import torch
from conftest import attach, attach_p2, build_model, logits_of, make_ids, randomize

from scar_moe import ScarConfig
from scar_moe.verdict import VERDICT_BRAKE, VERDICT_CONSENSUS, VERDICT_UNRESOLVED, VerdictHead

CRITIC = ("falsifier.", "verdict.")  # everything the critic owns (refine / feedback are unused in this role)
ANSWER_PATH = ("rho", "bridge.", "relay_organ.", "aim.", "gate.", "exit_probe.")


def full_adapter(model, **overrides):
    """Critic-role adapter with every legacy component mounted and every parameter random (brake vector zero)."""
    scar = attach_p2(model, relay_organ_experts=4, aim_rank=4, **overrides)
    scar.add_organ("logic_plus", "logic")
    randomize(scar, gates=True)
    with torch.no_grad():
        scar.brake.v_brake.zero_()
    return scar


def set_critic(scar, seed: int, scale: float) -> None:
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, parameter in scar.named_parameters():
            if name.startswith(CRITIC):
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * scale)


def relay_all(scar, model, ids, *, train: bool = False, grad: bool = False, **session):
    """Logits with the relay forced on every row; the adapter's random stream restarts so runs are comparable."""
    scar.train(train)
    scar.seed(0)
    with scar.session("auto", force_relay_mask=True, **session), torch.set_grad_enabled(grad):
        return model(input_ids=ids).logits


def grad_sum(parameter) -> float:
    return 0.0 if parameter.grad is None else float(parameter.grad.abs().sum())


# ---------------------------------------------------------------------------------------------- defaults
def test_new_configs_are_critic_and_the_role_is_validated(model):
    cfg = ScarConfig.for_model(model)
    assert (cfg.falsifier_role, cfg.brake_gate, cfg.brake_scope) == ("critic", "hinge", "decision")
    assert ScarConfig(8, 64, 16, 4).falsifier_role == "critic"
    assert attach_p2(model).config.falsifier_role == "critic"
    with pytest.raises(ValueError, match="falsifier_role"):
        ScarConfig.for_model(model, falsifier_role="judge")


# ---------------------------------------------------------------------------------------------- I8: values
@pytest.mark.parametrize("halting", ["hard", "soft", "sample"])
def test_i8_brake_closed_output_is_identical_for_any_falsifier_and_without_it(model32, halting):
    """Random falsifier / verdict parameters, relay on all rows, 2 cycles, zero brake vector: `torch.equal` logits."""
    ids = make_ids(2, 10)
    base = logits_of(model32, ids)
    scar = full_adapter(model32, halt_train="sample" if halting == "sample" else "mixture")
    train = halting != "hard"
    reference = relay_all(scar, model32, ids, train=train, ablate={"falsifier"})
    assert not bool(scar.last_outputs.d_clash.any())  # the falsifier stream did not run
    assert (reference - base).abs().max() > 1e-3  # the relay is really acting on the output
    assert int(scar.last_outputs.cycles.max()) == 2 and scar.last_outputs.num_rows == ids.numel()

    clashes = []
    for seed, scale in ((1, 0.1), (2, 0.5), (3, 30.0)):
        set_critic(scar, seed, scale)
        assert torch.equal(relay_all(scar, model32, ids, train=train), reference), (seed, scale)
        outputs = scar.last_outputs
        assert outputs.falsifier_role == "critic" and not bool(outputs.brake_gate.any())
        assert not (outputs.verdict == VERDICT_BRAKE).any()
        clashes.append(outputs.d_clash.detach().clone())
    assert not torch.allclose(clashes[0], clashes[1])  # the critic ran and its score depends on its parameters
    assert bool(clashes[0].any()) and ((clashes[0] >= 0) & (clashes[0] <= 1)).all()

    # A broken critic (NaN everywhere) cannot reach the output either: the gate fails closed.
    with torch.no_grad():
        for name, parameter in scar.named_parameters():
            if name.startswith(CRITIC):
                parameter.fill_(float("nan"))
    assert torch.equal(relay_all(scar, model32, ids, train=train), reference)
    assert torch.isnan(scar.last_outputs.d_clash).any() and not bool(scar.last_outputs.brake_gate.any())
    everywhere = torch.ones(ids.shape, dtype=torch.bool)  # ... not even on decision rows, with a live brake vector
    for scale in (0.0, 0.5):
        with torch.no_grad():
            scar.brake.v_brake.fill_(scale)
        assert torch.equal(relay_all(scar, model32, ids, train=train, decision_mask=everywhere), reference)
        outputs = scar.last_outputs
        assert outputs.decision.all() and torch.isnan(outputs.d_clash).any() and not bool(outputs.brake_gate.any())
        assert not (outputs.verdict == VERDICT_BRAKE).any()


@pytest.mark.parametrize("train", [False, True])
def test_i8_holds_for_every_way_of_closing_the_brake(model32, train):
    ids = make_ids(2, 10)
    scar = full_adapter(model32)
    reference = relay_all(scar, model32, ids, train=train, ablate={"falsifier"})
    everywhere = torch.ones(ids.shape, dtype=torch.bool)
    set_critic(scar, 5, 0.3)
    with torch.no_grad():
        scar.brake.v_brake.normal_(std=0.5, generator=torch.Generator().manual_seed(0))

    # No decision rows: a decision-scoped brake has nowhere to act, whatever D_clash is.
    assert torch.equal(relay_all(scar, model32, ids, train=train), reference)
    # Decision rows everywhere, but D_clash <= tau_danger on all of them: the hinge is exactly closed.
    scar.config.tau_danger = 1.0
    assert torch.equal(relay_all(scar, model32, ids, train=train, decision_mask=everywhere), reference)
    assert scar.last_outputs.decision.all() and not bool(scar.last_outputs.brake_gate.any())
    # The brake ablated.
    scar.config.tau_danger = 0.0
    out = relay_all(scar, model32, ids, train=train, decision_mask=everywhere, ablate={"brake"})
    assert torch.equal(out, reference)
    # ... and the same rows with the gate open do change the output: the brake is the critic's only door.
    opened = relay_all(scar, model32, ids, train=train, decision_mask=everywhere)
    assert not torch.equal(opened, reference) and bool(scar.last_outputs.brake_gate.all())
    assert (scar.last_outputs.verdict == VERDICT_BRAKE).all()
    # A zero brake vector closes it again, for either gate shape and scope.
    with torch.no_grad():
        scar.brake.v_brake.zero_()
    for gate, scope in (("hinge", "all"), ("sigmoid", "all"), ("sigmoid", "decision")):
        scar.config.brake_gate, scar.config.brake_scope = gate, scope
        assert torch.equal(relay_all(scar, model32, ids, train=train, decision_mask=everywhere), reference)


def test_i8_on_a_gated_subset_and_through_cached_decoding(model32):
    """The invariant does not depend on which rows are relayed or on how the tokens are fed."""
    ids = make_ids(2, 10)
    scar = full_adapter(model32)
    mask = torch.zeros(ids.shape, dtype=torch.bool)
    mask[0, [1, 4, 5, 9]] = True
    mask[1, [0, 2, 7]] = True

    def run(**session):
        with scar.session("auto", force_relay_mask=mask, **session):
            return logits_of(model32, ids)

    reference = run(ablate={"falsifier"})
    set_critic(scar, 7, 0.4)
    assert torch.equal(run(), reference)

    def stepped(**session):
        cache, pieces = None, []
        with scar.session("strict_causal", **session), torch.no_grad():
            for t in range(ids.shape[1]):
                out = model32(input_ids=ids[:, t : t + 1], cache=cache, use_cache=True)
                cache = out.cache
                pieces.append(out.logits)
        return torch.cat(pieces, dim=1)

    assert torch.equal(stepped(), stepped(ablate={"falsifier"}))


def test_coupled_role_still_depends_on_the_falsifier(model32):
    """The legacy role is unchanged: there the falsifier writes into the hypothesis stream."""
    ids = make_ids(2, 10)
    scar = attach(model32)
    assert scar.config.falsifier_role == "coupled"
    randomize(scar, gates=True)
    with torch.no_grad():
        scar.brake.v_brake.zero_()
    assert not torch.equal(relay_all(scar, model32, ids), relay_all(scar, model32, ids, ablate={"falsifier"}))


# ---------------------------------------------------------------------------------------------- I8: gradients
@pytest.mark.parametrize("brake_open", [False, True])
def test_i8_language_model_loss_gives_no_gradient_to_the_critic(model32, brake_open):
    ids = make_ids(2, 10)
    scar = full_adapter(model32)
    session = {}
    if brake_open:  # a live brake on decision rows, inside the ramp of the hinge
        with torch.no_grad():
            scar.brake.v_brake.normal_(std=0.3, generator=torch.Generator().manual_seed(0))
        scar.config.tau_danger, scar.config.brake_width = 0.3, 0.5
        session["decision_mask"] = torch.ones(ids.shape, dtype=torch.bool)
    scar.train()
    with scar.session("auto", force_relay_mask=True, **session):
        loss = model32(input_ids=ids, labels=ids).loss
    outputs = scar.last_outputs
    if brake_open:
        assert ((outputs.brake_gate > 0) & (outputs.brake_gate < 1)).any(), "the test needs rows inside the ramp"
        assert outputs.brake_gate.requires_grad and outputs.d_clash.requires_grad
    loss.backward()
    critic = {name: p for name, p in scar.named_parameters() if name.startswith(CRITIC)}
    assert len(critic) > 10 and {"verdict.P", "verdict.Q"} <= set(critic)
    received = {name: grad_sum(p) for name, p in critic.items() if p.grad is not None and bool(p.grad.any())}
    assert not received, f"critic parameters moved by the language-model loss: {sorted(received)}"
    for prefix in ANSWER_PATH:  # ... while the answer path is trained by it
        total = sum(grad_sum(p) for name, p in scar.named_parameters() if name.startswith(prefix))
        assert total > 0.0, f"{prefix} received no gradient from the language-model loss"
    assert (grad_sum(scar.brake.v_brake) > 0.0) == brake_open
    assert all(p.grad is None for p in model32.parameters())


@pytest.mark.parametrize("loss_on", ["d_clash", "final_d_clash", "brake_gate"])
def test_i8_critic_loss_gives_no_gradient_to_the_answer_path(model32, loss_on):
    ids = make_ids(2, 10)
    scar = full_adapter(model32)
    scar.config.tau_danger, scar.config.brake_width = 0.3, 0.5
    scar.train()
    with scar.session("auto", force_relay_mask=True, decision_mask=torch.ones(ids.shape, dtype=torch.bool)):
        model32(input_ids=ids)
    outputs = scar.last_outputs
    assert outputs.halt_weights.requires_grad and outputs.u_end.requires_grad  # the answer path's own outputs
    value = {"d_clash": outputs.d_clash, "final_d_clash": outputs.final_d_clash(), "brake_gate": outputs.brake_gate}
    value[loss_on].sum().backward()
    moved = {
        name: grad_sum(p)
        for name, p in scar.named_parameters()
        if not name.startswith(CRITIC) and p.grad is not None and bool(p.grad.any())
    }
    assert not moved, f"answer-path parameters moved by a loss on {loss_on}: {sorted(moved)}"
    for name in ("rho", "bridge.U", "relay_organ.gain", "aim.layers.4.B", "gate.weight", "exit_probe.weight"):
        assert grad_sum(dict(scar.named_parameters())[name]) == 0.0
    assert grad_sum(scar.verdict.P) > 0.0 and grad_sum(scar.verdict.Q) > 0.0
    assert all(grad_sum(layer.bank.lora.B_d) > 0.0 for layer in scar.falsifier.layers.values())
    assert scar.verdict.refine.up.grad is None and scar.verdict.feedback.up.grad is None  # unused in this role
    assert all(p.grad is None for p in model32.parameters())


def test_critic_losses_train_the_critic_while_the_answer_path_is_frozen(model32):
    """Stage order of the phase: answer path first, then the critic on its own, without moving the output."""
    ids = make_ids(2, 10)
    scar = full_adapter(model32)
    before = relay_all(scar, model32, ids)
    critic = scar.parameters_named("falsifier.*", "verdict.P", "verdict.Q")
    for parameter in scar.parameters():
        parameter.requires_grad_(False)
    for parameter in critic:
        parameter.requires_grad_(True)
    optimizer = torch.optim.SGD(critic, lr=0.5)
    scar.train()
    scores = []
    for _ in range(3):
        with scar.session("auto", force_relay_mask=True):
            model32(input_ids=ids)
        loss = scar.last_outputs.final_d_clash().mean()
        scores.append(loss.item())
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    assert scores[-1] < scores[0]  # the critic learns
    assert torch.equal(relay_all(scar, model32, ids), before)  # and the answer path has not moved at all


# ---------------------------------------------------------------------------------------------- halting / verdict
def split_exit_probe(scar, model, ids) -> torch.Tensor:
    """Make the exit probe of cycle 1 fall on both sides of `tau_loop`; returns `u_end^(1)` per row."""
    with torch.no_grad():
        scar.exit_probe.weight.normal_(std=2.0, generator=torch.Generator().manual_seed(0))
        scar.exit_probe.bias.zero_()
    scar.config.t_min = 2  # every row runs cycle 1 and 2, so the probe values of both are visible
    relay_all(scar, model, ids)
    logit = torch.logit(scar.last_outputs.u_end[0].double()).sort().values
    middle = logit.numel() // 2
    with torch.no_grad():
        scar.exit_probe.bias.fill_(-float(logit[middle - 1] + logit[middle]) / 2.0)
    relay_all(scar, model, ids)
    scar.config.t_min = 1
    u = scar.last_outputs.u_end[0].detach().clone()
    below = u < scar.config.tau_loop
    assert below.any() and (~below).any(), "the exit probe failed to split the rows"
    return u


def test_critic_halting_depends_on_the_exit_probe_only(model32):
    ids = make_ids(2, 10)
    scar = full_adapter(model32, t_max=3)
    u1 = split_exit_probe(scar, model32, ids)
    scar.config.tau_safe = 0.0  # D < tau_safe never holds: a coupled falsifier would let nobody reach consensus

    relay_all(scar, model32, ids, debug=True)
    outputs, trace = scar.last_outputs, scar.last_trace
    first = u1 < scar.config.tau_loop
    assert torch.equal(outputs.cycles == 1, first)  # hard halting: u_end^(t) < tau_loop, nothing else
    assert torch.equal(outputs.active[1], ~first)
    second = torch.zeros_like(first)
    second[~first] = trace.cycles[1].u_end < scar.config.tau_loop
    assert torch.equal(outputs.cycles == 2, second) and torch.equal(outputs.cycles == 3, ~first & ~second)
    # Verdict codes: consensus = halted before T_max, unresolved = ran T_max (no brake: no decision rows).
    assert torch.equal(outputs.verdict == VERDICT_CONSENSUS, outputs.cycles < 3)
    assert torch.equal(outputs.verdict == VERDICT_UNRESOLVED, outputs.cycles == 3)
    # D_clash is computed and reported in every executed cycle, and only there.
    assert bool(outputs.d_clash[0].all()) and not bool(outputs.d_clash[1][first].any())
    assert bool(outputs.d_clash[1][~first].all())
    # Each row commits the proposal of its halting cycle: fused = proposal, no refine term.
    proposal = torch.zeros_like(trace.h_end0)
    for index, cycle in enumerate(trace.cycles):
        assert torch.equal(cycle.fused, cycle.proposal.float())
        stops = outputs.cycles[cycle.active] == index + 1
        proposal[cycle.active[stops]] = cycle.proposal[stops]
    expected = trace.h_end0 + scar.rho.detach() * (proposal - trace.h_end0)
    assert torch.equal(trace.committed, expected)

    # The falsifier decides nothing of this: the same cycles and verdicts without it and with another one.
    cycles, verdict = outputs.cycles.clone(), outputs.verdict.clone()
    relay_all(scar, model32, ids, ablate={"falsifier"})
    assert torch.equal(scar.last_outputs.cycles, cycles) and torch.equal(scar.last_outputs.verdict, verdict)
    set_critic(scar, 11, 1.0)
    relay_all(scar, model32, ids)
    assert torch.equal(scar.last_outputs.cycles, cycles) and torch.equal(scar.last_outputs.verdict, verdict)

    scar.config.t_min = 2  # no halt before T_min
    relay_all(scar, model32, ids)
    assert (scar.last_outputs.cycles >= 2).all()
    scar.config.t_min, scar.config.t_max = 1, 1  # a single cycle: every row "ran T_max"
    relay_all(scar, model32, ids)
    assert (scar.last_outputs.cycles == 1).all() and (scar.last_outputs.verdict == VERDICT_UNRESOLVED).all()


def test_critic_soft_halting_is_the_exit_probability_alone(model32):
    ids = make_ids(2, 10)
    scar = full_adapter(model32, t_max=3)
    split_exit_probe(scar, model32, ids)
    relay_all(scar, model32, ids, train=True, debug=True)
    outputs, trace, cfg = scar.last_outputs, scar.last_trace, scar.config
    assert outputs.active.all() and (outputs.cycles == 3).all()  # training: every row runs every cycle
    lam = [VerdictHead.exit_probability(c.u_end, cfg.tau_loop, cfg.halt_temperature) for c in trace.cycles]
    assert torch.allclose(lam[0], torch.sigmoid((cfg.tau_loop - trace.cycles[0].u_end) / cfg.halt_temperature))
    expected = torch.stack([lam[0], lam[1] * (1 - lam[0]), (1 - lam[0]) * (1 - lam[1])])  # explicit remainder
    assert torch.allclose(outputs.halt_weights, expected, atol=1e-6)
    assert ((expected > 0.05) & (expected < 0.95)).any()
    mixture = sum(p[:, None] * c.proposal for p, c in zip(expected, trace.cycles))
    assert torch.allclose(trace.committed, trace.h_end0 + scar.rho.detach() * (mixture - trace.h_end0), atol=1e-5)
    # `final_d_clash` weights D_clash by the halting distribution without handing its gradient to the answer path.
    assert torch.allclose(outputs.final_d_clash(), (expected * outputs.d_clash).sum(0), atol=1e-6)
    assert torch.allclose(outputs.expected_cycles(), expected[0] + 2 * expected[1] + 3 * expected[2], atol=1e-6)
    # The hard verdict of a soft forward: the first cycle whose probe is below tau_loop.
    hard = torch.full((ids.numel(),), 3)
    for index in (1, 0):
        hard[trace.cycles[index].u_end < cfg.tau_loop] = index + 1
    assert torch.equal(outputs.verdict == VERDICT_CONSENSUS, hard < 3)
    scar.config.t_min = 2
    relay_all(scar, model32, ids, train=True)
    assert not bool(scar.last_outputs.halt_weights[0].any())


def test_unit_exit_decisions():
    u = torch.tensor([0.2, 0.5, 0.8])
    halt, code = VerdictHead.decide_exit(u, 1, t_min=1, t_max=2, tau_loop=0.5)
    assert halt.tolist() == [True, False, False] and (code == VERDICT_CONSENSUS).all()  # strict: u < tau_loop
    halt, code = VerdictHead.decide_exit(u, 2, t_min=1, t_max=2, tau_loop=0.5)
    assert halt.all() and (code == VERDICT_UNRESOLVED).all() and code.dtype == torch.long
    halt, _ = VerdictHead.decide_exit(u, 1, t_min=2, t_max=3, tau_loop=0.5)
    assert not halt.any()
    lam = VerdictHead.exit_probability(u, tau_loop=0.5, temperature=0.1)
    assert torch.allclose(lam, torch.sigmoid((0.5 - u) / 0.1)) and lam[1] == 0.5


# ---------------------------------------------------------------------------------------------- no writes
def test_critic_never_writes_into_the_hypothesis_stream(model32):
    ids = make_ids(2, 10)
    scar = full_adapter(model32, fork_mode="split")  # the split fork is a coupled-role notion: ignored here
    scar.config.t_min = 2
    relay_all(scar, model32, ids, debug=True)
    trace = scar.last_trace
    assert len(trace.cycles) == 2 and sorted(trace.cycles[0].falsifier_indices) == [5, 6]
    reserved = torch.cat([scar.falsifier.expert_index(layer) for layer in (5, 6)])
    used = torch.cat([cycle.indices[layer].flatten() for cycle in trace.cycles for layer in (5, 6)])
    for cycle in trace.cycles:
        assert all(cycle.indices[layer].shape == (ids.numel(), 4) for layer in (3, 4, 5, 6))  # all K slots
    relay_all(scar, model32, ids, debug=True, ablate={"falsifier"})
    plain = scar.last_trace
    for mine, other in zip(trace.cycles, plain.cycles):
        assert not other.falsifier_indices
        assert torch.equal(mine.hint, other.hint)  # no feedback term in the hint
        assert torch.equal(mine.proposal, other.proposal) and torch.equal(mine.fused, other.fused)
        assert all(torch.equal(mine.indices[layer], other.indices[layer]) for layer in (3, 4, 5, 6))
    assert torch.equal(trace.committed, plain.committed)
    # The hypothesis router is the one of an adapter without a falsifier: its experts are not barred.
    assert torch.isin(used, reserved).any(), "expected the hypothesis to use some falsifier-set experts"

    coupled = attach(build_model(num_experts=32))  # legacy bars them
    randomize(coupled, gates=True)
    coupled.config.tau_safe = 0.0
    with coupled.session("auto", force_relay_mask=True, debug=True):
        logits_of(coupled.model, ids)
    for cycle in coupled.last_trace.cycles:
        for layer in (5, 6):
            assert not torch.isin(cycle.indices[layer], coupled.falsifier.expert_index(layer)).any()
