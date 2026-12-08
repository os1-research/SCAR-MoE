"""Latent relay in context-replay mode : exact replay, row bookkeeping, anti-repeat."""

from __future__ import annotations

import math

import pytest
import torch
from conftest import ROW_BRAKE_LEGACY, ZONE, attach, build_model, logits_of, make_ids, randomize

from scar_moe import ScarConfig, ScarMoE
from scar_moe.relay import EXCLUSIVE_FALLBACK, AntiRepeat, LatentBridge
from scar_moe.verdict import VERDICT_CONSENSUS

ZONE_LAYERS = [3, 4, 5, 6]


def forced(scar, model, ids, mask=True, **session):
    with scar.session(session.pop("mode", "auto"), force_relay_mask=mask, debug=True, **session):
        return logits_of(model, ids)


def count_expert_rows(model):
    """Wrap `experts.forward` of every layer (as accelerate would) and log `(layer, rows, slots)` per call."""
    log, undo = [], []
    for index, layer in enumerate(model.model.layers):
        experts = layer.mlp.experts
        original = experts.forward

        def wrapped(x, top_k_index, top_k_weights, _original=original, _index=index):
            log.append((_index, x.shape[0], top_k_index.shape[1]))
            return _original(x, top_k_index, top_k_weights)

        experts.forward = wrapped
        undo.append(experts)
    return log, lambda: [delattr(experts, "forward") for experts in undo]


# ---------------------------------------------------------------------------------------------- building blocks
def test_latent_bridge_formula():
    torch.manual_seed(0)
    bridge = LatentBridge(hidden_size=8, hc_count=4, rank=3, t_max=2, beta_init=0.1)
    assert torch.allclose(torch.sigmoid(bridge.beta_logit), torch.full((2,), 0.1))
    assert bool(bridge.U.any()) and bool(bridge.V.any()) and bool(bridge.step_emb.any())  # behind the commit gate (A9)
    x = torch.randn(5, 32)
    low = (x.view(5, 4, 8) @ bridge.V @ bridge.U.T).reshape(5, 32)
    assert torch.allclose(bridge(x, 1), 0.1 * (x + low) + bridge.step_emb[0].repeat(4), atol=1e-6)
    assert torch.allclose(bridge(x, 2, low_rank=False), 0.1 * x + bridge.step_emb[1].repeat(4), atol=1e-6)
    assert bridge(x.to(torch.bfloat16), 1).dtype == torch.float32


def test_anti_repeat_bias():
    anti = AntiRepeat(gamma_init=2.0, decay=0.5)
    assert anti.gamma.item() == pytest.approx(2.0)
    history = [torch.tensor([[0, 1], [2, 3]]), torch.tensor([[1, 4], [2, 5]])]  # pass 0, cycle 1
    bias = anti(history, num_experts=8, slots=2)
    expected = torch.zeros(2, 8)
    expected[0, 0], expected[0, 1], expected[0, 4] = -1.0, -3.0, -2.0  # -gamma * sum_k lam^(t-1-k) a^(k)
    expected[1, 2], expected[1, 3], expected[1, 5] = -3.0, -1.0, -2.0
    assert torch.allclose(bias, expected)
    exclusive = anti(history, 8, 2, mode="exclusive")
    assert torch.equal(torch.isinf(exclusive), expected < 0) and (exclusive[expected == 0] == 0).all()
    # Row 0 keeps 8 - 3 used - 4 blocked = 1 < 2 eligible experts: finite fallback, independent of gamma.
    tight = anti(history, 8, 2, mode="exclusive", blocked=torch.tensor([3, 5, 6, 7]))
    assert torch.allclose(tight[0], EXCLUSIVE_FALLBACK * expected[0] / 2.0) and torch.isfinite(tight[0]).all()
    assert torch.isinf(tight[1, [2, 3, 5]]).all()  # row 1 still has 8 - 5 = 3 >= 2 eligible experts
    with torch.no_grad():
        anti.g_rep.fill_(5.0)
    assert torch.equal(anti(history, 8, 2, mode="exclusive"), exclusive)  # exclusive mode ignores gamma (A11)


# ---------------------------------------------------------------------------------------------- exact replay (A2)
def test_zero_hint_cycle_equals_pass0_bit_exactly(model, ids):
    scar = attach(model)
    randomize(scar, gates=False)
    out = forced(scar, model, ids, ablate={"hint", "anti_repeat", "falsifier"})
    trace = scar.last_trace
    assert trace.cycles and all(torch.equal(cycle.proposal, trace.h_end0) for cycle in trace.cycles)
    for layer in ZONE_LAYERS:
        assert torch.equal(trace.cycles[0].indices[layer], trace.pass0_indices[layer])
    assert trace.cycles[0].hint is None and torch.equal(out, logits_of(build_model(), ids))


@pytest.mark.parametrize("mode", ["auto", "core=code"])
def test_zero_hint_cycle_is_exact_with_masks_and_organs(model32, ids, mode):
    """The relay's direct path applies the same masks and virtual experts as the pass-0 hooks."""
    scar = attach(model32, t_max=3)
    scar.add_organ("coder", "code")
    scar.add_organ("logic_plus", "logic", experts_per_layer=3)
    randomize(scar, gates=True)
    scar.config.tau_safe = 0.0  # run all three cycles
    forced(scar, model32, ids, mode=mode, ablate={"hint", "anti_repeat", "falsifier"})
    trace = scar.last_trace
    assert len(trace.cycles) == 3
    for cycle in trace.cycles:
        assert torch.equal(cycle.proposal, trace.h_end0)
        assert all(torch.equal(cycle.indices[layer], trace.pass0_indices[layer]) for layer in ZONE_LAYERS)
    # ... and those adapters are live: the same run differs from the base model.
    assert not torch.allclose(trace.h_end0, _zone_output(build_model(num_experts=32), ids))


def _zone_output(model, ids):
    seen = {}
    handle = model.model.layers[6].register_forward_hook(lambda m, a, out: seen.update(out=out.reshape(-1, 256)))
    logits_of(model, ids)
    handle.remove()
    return seen["out"]


def test_hint_and_bridge_ablations(model, ids):
    scar = attach(model)
    randomize(scar, gates=True)
    full = forced(scar, model, ids)
    hint = scar.last_trace.cycles[0].hint
    assert hint is not None and bool(hint.any())
    no_bridge = forced(scar, model, ids, ablate="bridge")
    with torch.no_grad():
        saved = scar.bridge.U.clone()
        scar.bridge.U.zero_()
    assert torch.equal(forced(scar, model, ids), no_bridge)  # ablating the bridge == U V^T = 0
    with torch.no_grad():
        scar.bridge.U.copy_(saved)
    assert not torch.equal(no_bridge, full)
    no_repeat = forced(scar, model, ids, ablate="anti_repeat")
    assert not torch.equal(no_repeat, full)
    with pytest.raises(ValueError, match="unknown ablations"):
        scar.session("auto", ablate="everything").__enter__()


# ---------------------------------------------------------------------------------------------- second opinion
def second_opinion_oracle(model, ids, gamma: float):
    """Independent reference, written against the backbone only (no adapter code).

    Pass 0 is observed with plain hooks; the zone's MoE sub-layers are then re-run with the pass-0 mixer injections
    replayed and a penalty of `gamma` on every expert used in pass 0. Returns `(H_end0, proposal_1)` for all rows.
    """
    layers = model.model.layers
    seen, handles = {}, []
    for index in ZONE_LAYERS:
        layer = layers[index]
        mixer = layer.linear_attn if hasattr(layer, "linear_attn") else layer.self_attn
        handles += [
            layer.attn_hyper_connection.register_forward_hook(
                lambda m, a, out, index=index: seen.__setitem__(("gain", index), out[2].reshape(-1, 4))
            ),
            mixer.register_forward_hook(
                lambda m, a, out, index=index: seen.__setitem__(
                    ("mix", index), (out[0] if isinstance(out, tuple) else out).reshape(-1, 64)
                )
            ),
            layer.mlp.gate.register_forward_hook(
                lambda m, a, out, index=index: seen.__setitem__(("used", index), out[2])
            ),
        ]
    handles.append(layers[3].register_forward_pre_hook(lambda m, a: seen.__setitem__("start", a[0].reshape(-1, 256))))
    handles.append(layers[6].register_forward_hook(lambda m, a, out: seen.__setitem__("end", out.reshape(-1, 256))))
    with torch.no_grad():
        model(input_ids=ids)
        for handle in handles:
            handle.remove()
        state = seen["start"]
        for index in ZONE_LAYERS:
            layer = layers[index]
            mlp = layer.mlp
            state = state + (seen[("mix", index)].unsqueeze(-2) * seen[("gain", index)].unsqueeze(-1)).flatten(-2)
            mixed, residual, inject = layer.mlp_hyper_connection.forward(state)
            penalty = torch.zeros(mixed.shape[0], mlp.gate.weight.shape[0]).scatter_(1, seen[("used", index)], -gamma)
            probs = torch.softmax(torch.nn.functional.linear(mixed, mlp.gate.weight).float() + penalty, dim=-1)
            weights, chosen = probs.topk(4, dim=-1)
            weights = (weights / weights.sum(-1, keepdim=True)).to(mixed.dtype)
            routed = mlp.experts.forward(mixed, chosen, weights)
            out = routed + torch.sigmoid(mlp.shared_expert_gate.forward(mixed)) * mlp.shared_expert.forward(mixed)
            state = residual + (out.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)
    return seen["end"], state


@pytest.mark.parametrize(
    "via, dtype", [("config", torch.float32), ("session", torch.float32), ("config", torch.bfloat16)]
)
def test_second_opinion_cycle_for_calibration(ids, via, dtype):
    """`t_max=1` with hint, bridge and falsifier ablated: one zone re-run that differs from pass 0 only by the
    anti-repeat bias, committed as `H_end0 + rho * (proposal_1 - H_end0)`."""
    model = build_model().to(dtype)
    ablate = ["hint", "bridge", "falsifier"]
    if via == "config":
        # The second opinion is a legacy calibration tool: it lives off the anti-repeat penalty (`ROW_BRAKE_LEGACY`).
        scar = ScarMoE.attach(model, ScarConfig.for_model(model, t_max=1, ablate=ablate, **ZONE, **ROW_BRAKE_LEGACY))
        session = {}
    else:
        scar = attach(model, t_max=1)
        session = {"ablate": ablate}
    with torch.no_grad():
        scar.rho.fill_(0.3)
    gamma = scar.anti_repeat.gamma.item()
    assert gamma == pytest.approx(1.0)
    with scar.session("strict_causal", debug=True, **session):
        out = logits_of(model, ids)
    trace, outputs = scar.last_trace, scar.last_outputs
    cycle = trace.cycles[0]
    assert len(trace.cycles) == 1 and cycle.hint is None and not cycle.falsifier_indices
    assert (outputs.cycles == 1).all() and not bool(outputs.d_clash.any()) and not bool(outputs.brake_weight.any())

    h_end0, proposal = second_opinion_oracle(build_model().to(dtype), ids, gamma)
    assert torch.equal(trace.h_end0, h_end0)
    assert torch.equal(cycle.proposal, proposal)  # the zone re-run with only the anti-repeat bias
    assert not torch.allclose(proposal.float(), h_end0.float(), atol=1e-3)  # a genuinely different opinion
    for layer in ZONE_LAYERS:  # gamma = 1 dwarfs the logit spread of the tiny model: entirely fresh experts
        assert not (cycle.indices[layer].unsqueeze(-1) == trace.pass0_indices[layer].unsqueeze(1)).any()
    # Evaluated in float32 and rounded once to the stream dtype (a no-op for an fp32 backbone).
    expected = (h_end0.float() + scar.rho.detach() * (proposal.float() - h_end0.float())).to(dtype)
    assert trace.committed.dtype == dtype
    assert torch.equal(trace.committed, expected)  # exactly H_end0 + rho * (proposal_1 - H_end0)

    # The same committed state injected into an untouched copy of the backbone gives the same logits.
    twin = build_model().to(dtype)
    handle = twin.model.layers[6].register_forward_hook(lambda m, a, o: expected.view_as(o))
    assert torch.equal(logits_of(twin, ids), out)
    handle.remove()

    scar.train()  # training mode: a single cycle carries the whole stopping mass (v_brake is still zero)
    with scar.session("strict_causal", debug=True, **session):
        model(input_ids=ids).logits.float().sum().backward()
    assert torch.equal(scar.last_trace.committed, expected) and bool(scar.rho.grad)
    assert torch.equal(scar.last_outputs.halt_weights, torch.ones(1, ids.numel()))
    if via == "config":  # session ablations add to the configured ones: nothing is left to differ from pass 0
        scar.eval()
        with scar.session("strict_causal", debug=True, ablate="anti_repeat"):
            logits_of(model, ids)
        assert torch.equal(scar.last_trace.cycles[0].proposal, h_end0)
        assert torch.equal(scar.last_trace.committed, h_end0)


# ---------------------------------------------------------------------------------------------- row bookkeeping
def test_gated_rows_only_equals_all_rows_restricted(model, ids):
    scar = attach(model)
    randomize(scar, gates=True)
    forced(scar, model, ids)
    everything = scar.last_trace
    mask = torch.zeros(ids.shape, dtype=torch.bool)
    mask[0, [1, 2, 7]] = True
    mask[1, [0, 5, 6, 9]] = True
    forced(scar, model, ids, mask=mask)
    subset = scar.last_trace
    rows = mask.flatten().nonzero().flatten()
    assert torch.equal(subset.rows, rows) and torch.equal(scar.last_outputs.rows, rows)
    assert torch.equal(scar.last_telemetry.gated, mask) and scar.last_outputs.num_rows == 7
    assert (subset.committed - everything.committed[rows]).abs().max() <= 1e-6
    for mine, full in zip(subset.cycles, everything.cycles):
        assert (mine.proposal - full.proposal[rows]).abs().max() <= 1e-6
        assert (mine.d_clash - full.d_clash[rows]).abs().max() <= 1e-6
        assert all(torch.equal(mine.indices[layer], full.indices[layer][rows]) for layer in ZONE_LAYERS)
    with scar.session("auto", force_relay_mask=torch.ones(3, 3, dtype=torch.bool)):
        with pytest.raises(ValueError, match="force_relay_mask has shape"):
            logits_of(model, ids)


def test_active_set_shrinks_across_cycles_without_mixing_rows(model, ids):
    scar = attach(model, t_max=3)
    randomize(scar, gates=True)
    with torch.no_grad():
        scar.exit_probe.weight.zero_()
        scar.exit_probe.bias.fill_(-4.0)  # consensus then depends on D only
    scar.config.t_min, scar.config.tau_safe, scar.config.tau_danger = 3, 0.0, 1.0
    forced(scar, model, ids)
    reference = scar.last_trace  # nobody halts early: every row runs all three cycles
    n = ids.numel()
    assert [cycle.active.numel() for cycle in reference.cycles] == [n, n, n]

    scar.config.t_min = 1
    scar.config.tau_safe = float(reference.cycles[0].d_clash.median())
    forced(scar, model, ids)
    trace, outputs = scar.last_trace, scar.last_outputs
    halted_first = reference.cycles[0].d_clash < scar.config.tau_safe
    assert 0 < int(halted_first.sum()) < n, "the test needs rows halting at different cycles"
    survivors = (~halted_first).nonzero().flatten()
    assert torch.equal(trace.cycles[1].active, survivors)
    assert torch.equal(outputs.cycles == 1, halted_first)
    assert torch.equal(outputs.active[1], ~halted_first) and outputs.active[0].all()
    assert (outputs.verdict[halted_first] == VERDICT_CONSENSUS).all()
    # Rows that continue see exactly what they would see if nobody had dropped out.
    second = trace.cycles[1]
    assert (second.proposal - reference.cycles[1].proposal[survivors]).abs().max() <= 1e-6
    assert (second.d_clash - reference.cycles[1].d_clash[survivors]).abs().max() <= 1e-6
    for layer in ZONE_LAYERS:
        assert torch.equal(second.indices[layer], reference.cycles[1].indices[layer][survivors])
    halted_second = torch.zeros(n, dtype=torch.bool)
    halted_second[survivors] = second.d_clash < scar.config.tau_safe
    if len(trace.cycles) == 3:
        last = trace.cycles[2].active
        assert torch.equal(last, (~halted_first & ~halted_second).nonzero().flatten())
        assert (trace.cycles[2].proposal - reference.cycles[2].proposal[last]).abs().max() <= 1e-6
    assert torch.equal(outputs.cycles == 2, halted_second)
    # Each row commits the fused state of its own halting cycle.
    fused = torch.zeros_like(trace.h_end0)
    for index, cycle in enumerate(trace.cycles):
        stops = outputs.cycles[cycle.active] == index + 1
        fused[cycle.active[stops]] = cycle.fused[stops]
    expected = trace.h_end0 + scar.rho.detach() * (fused - trace.h_end0)  # straight-through commit: gain = rho
    expected = expected + scar.config.kappa * outputs.brake_weight[:, None] * scar.brake.v_brake
    assert torch.allclose(trace.committed, expected, atol=1e-5)
    # Per-cycle records are zero-filled where a row was inactive, NaN in the telemetry.
    assert not bool(outputs.d_clash[1][halted_first].any())
    assert torch.isnan(scar.last_telemetry.d_clash[1].flatten()[halted_first]).all()
    assert torch.equal(outputs.halt_weights.sum(0), torch.ones(n))
    assert torch.allclose(outputs.final_d_clash()[halted_first], reference.cycles[0].d_clash[halted_first], atol=1e-6)


@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (3, 1)])
def test_relay_on_degenerate_shapes(model, shape):
    ids = make_ids(*shape)
    scar = attach(model)
    randomize(scar, gates=True)
    out = forced(scar, model, ids)
    assert out.shape == (*shape, 512) and torch.isfinite(out).all()
    assert scar.last_outputs.num_rows == shape[0] * shape[1]
    assert not torch.equal(out, logits_of(build_model(), ids))


# ---------------------------------------------------------------------------------------------- anti-repeat
def test_exclusive_anti_repeat_recruits_disjoint_experts(model32, ids):
    scar = attach(model32, anti_repeat_mode="exclusive", t_max=3)
    randomize(scar, gates=True)
    scar.config.tau_safe = 0.0
    forced(scar, model32, ids)
    trace = scar.last_trace
    assert len(trace.cycles) == 3
    for layer in ZONE_LAYERS:
        used = torch.cat([trace.pass0_indices[layer]] + [cycle.indices[layer] for cycle in trace.cycles], dim=1)
        assert used.shape == (ids.numel(), 16)
        assert all(len(set(row.tolist())) == 16 for row in used), f"repeated expert at layer {layer}"
    fresh = scar.last_telemetry.fresh_experts
    assert (fresh == 4 * len(ZONE_LAYERS)).all()  # K fresh experts per zone layer in every cycle
    summary = scar.last_telemetry.summary()
    assert summary["mean_fresh_experts"] == 16.0 and summary["fresh_fraction"] == 1.0


def test_exclusive_falls_back_when_experts_run_out(model, ids):
    scar = attach(model, anti_repeat_mode="exclusive", t_max=3)  # E = 16: 12 usable at fork layers, 16 needed
    randomize(scar, gates=True)
    scar.config.tau_safe = 0.0
    out = forced(scar, model, ids)
    trace = scar.last_trace
    assert torch.isfinite(out).all() and len(trace.cycles) == 3
    for layer in (5, 6):
        reserved = scar.falsifier.expert_index(layer)
        for cycle in trace.cycles:
            picked = cycle.indices[layer]
            assert not torch.isin(picked, reserved).any()  # exclusions stay hard even in the fallback
            assert all(len(set(row.tolist())) == 4 for row in picked)
        first = torch.cat([trace.pass0_indices[layer], trace.cycles[0].indices[layer]], dim=1)
        assert all(len(set(row.tolist())) == 8 for row in first)  # still disjoint while experts remain
    for layer in (3, 4):  # 16 experts, 16 needed: exactly exhausted, still exclusive
        used = torch.cat([trace.pass0_indices[layer]] + [cycle.indices[layer] for cycle in trace.cycles], dim=1)
        assert all(len(set(row.tolist())) == 16 for row in used)


def test_penalty_mode_turns_experts_over(model32, ids):
    scar = attach(model32, anti_repeat_gamma=0.05)
    randomize(scar, gates=True)
    with torch.no_grad():
        scar.anti_repeat.g_rep.fill_(math.log(math.expm1(0.05)))
    scar.config.tau_safe = 0.0

    def overlap(**session):
        forced(scar, model32, ids, **session)
        trace = scar.last_trace
        shared = 0
        for layer in (3, 4):
            first, second = trace.pass0_indices[layer], trace.cycles[0].indices[layer]
            shared += int((first.unsqueeze(-1) == second.unsqueeze(1)).sum())
        return shared

    none, mild = overlap(ablate="anti_repeat"), overlap()
    with torch.no_grad():
        scar.anti_repeat.g_rep.fill_(50.0)
    strong = overlap()
    assert strong == 0 and strong < mild < none
    assert scar.last_telemetry.fresh_experts[0].min() >= 8  # both non-fork layers are fully fresh


def test_mask_is_clamped_but_penalties_and_exclusions_are_not(model32, ids):
    scar = attach(model32, mask_max=4.0, anti_repeat_gamma=50.0)
    reserved = scar.falsifier.expert_index(5).tolist()
    free = next(e for e in range(32) if e not in reserved and e not in scar.falsifier.expert_index(6).tolist())
    with torch.no_grad():
        scar.atlas.delta_mask[0, :, free] = 100.0  # logic domain, every layer from l_start on
        scar.atlas.delta_mask[0, 5 - scar.config.l_start, reserved[0]] = 100.0
    scar.config.tau_safe = 0.0
    forced(scar, model32, ids, mode="core=logic")
    trace = scar.last_trace
    for layer in ZONE_LAYERS:
        assert (trace.pass0_indices[layer] == free).any(-1).all()  # +4 after the clamp wins pass 0
        # -gamma * usage = -50 is not clamped: 4 - 50 < 0, the expert is turned over. (A clamped sum would give +4,
        # an unclamped mask +50: either way the expert would be recruited again.)
        assert not (trace.cycles[0].indices[layer] == free).any()
    assert (trace.pass0_indices[5] == reserved[0]).any(-1).all()
    for cycle in trace.cycles:
        assert not (cycle.indices[5] == reserved[0]).any()  # -inf on the falsifier set beats any mask


# ---------------------------------------------------------------------------------------------- compute (I6, A1)
def test_i6_relay_work_is_proportional_to_the_gated_rows(model, ids):
    scar = attach(model)
    randomize(scar, gates=True)
    scar.config.tau_safe = 0.0  # two cycles for every gated row
    mask = torch.zeros(ids.shape, dtype=torch.bool)
    mask[0, [2, 3]] = True
    mask[1, [4, 8, 9]] = True
    n, g = ids.numel(), 5
    log, restore = count_expert_rows(model)
    try:
        forced(scar, model, ids, mask=mask)
    finally:
        restore()
    for layer in range(8):
        calls = [(rows, slots) for index, rows, slots in log if index == layer]
        if layer in ZONE_LAYERS:
            assert calls == [(n, 4), (g, 4), (g, 4)], f"layer {layer}: pass 0 on all rows, cycles on gated rows only"
        else:
            assert calls == [(n, 4)], f"layer {layer} must not be re-entered"
    routed = sum(rows * slots for index, rows, slots in log) - 8 * n * 4
    assert routed == 2 * len(ZONE_LAYERS) * g * 4
    telemetry = scar.last_telemetry
    assert telemetry.extra_expert_evals == routed + 2 * 2 * g * 4  # + K_fal falsifier experts on 2 fork layers
    assert telemetry.summary()["extra_expert_evals"] == telemetry.extra_expert_evals
    assert 1.0 < telemetry.active_param_multiple < 1.0 + 2 * g / n
    assert torch.equal(telemetry.cycles, 2 * mask.long())

    log, restore = count_expert_rows(model)
    try:
        forced(scar, model, ids, mask=False)
    finally:
        restore()
    assert [(rows, slots) for _, rows, slots in log] == [(n, 4)] * 8  # un-gated tokens cost nothing extra
    assert scar.last_telemetry.extra_expert_evals == 0 and scar.last_telemetry.active_param_multiple == 1.0


def test_a1_relay_bypasses_module_hooks_and_router_recorder(model, ids):
    scar = attach(model)
    randomize(scar, gates=True)
    scar.config.tau_safe = 0.0
    calls = {"mlp": 0, "gate": 0, "experts": 0, "mixer": 0, "mlp_hc": 0}
    layer = model.model.layers[5]
    handles = [
        layer.mlp.register_forward_hook(lambda m, a, o: calls.__setitem__("mlp", calls["mlp"] + 1)),
        layer.mlp.gate.register_forward_hook(lambda m, a, o: calls.__setitem__("gate", calls["gate"] + 1)),
        layer.mlp.experts.register_forward_hook(lambda m, a, o: calls.__setitem__("experts", calls["experts"] + 1)),
        layer.linear_attn.register_forward_hook(lambda m, a, o: calls.__setitem__("mixer", calls["mixer"] + 1)),
        layer.mlp_hyper_connection.register_forward_hook(
            lambda m, a, o: calls.__setitem__("mlp_hc", calls["mlp_hc"] + 1)
        ),
    ]
    with scar.session("auto", force_relay_mask=True), torch.no_grad():
        out = model(input_ids=ids, output_router_logits=True)
    for handle in handles:
        handle.remove()
    assert (scar.last_outputs.cycles == 2).all()
    assert calls == {"mlp": 1, "gate": 1, "experts": 1, "mixer": 1, "mlp_hc": 1}
    assert len(out.router_logits) == 8  # exactly num_layers entries, no relay calls recorded
    assert all(tuple(entry.shape) == (ids.numel(), 16) for entry in out.router_logits)
    assert out.aux_loss is not None and torch.isfinite(out.aux_loss)
    with scar.session("off"), torch.no_grad():
        plain = model(input_ids=ids, output_router_logits=True)
    assert len(plain.router_logits) == 8


# ---------------------------------------------------------------------------------------------- lifecycle / validation
def run_upper_layers(model, trunk):
    decoder = model.model
    hidden = trunk["args"][0]
    for layer in decoder.layers[3:]:
        hidden = layer(hidden, **trunk["kwargs"])
    return model.lm_head(decoder.hyper_connection_mixer(hidden))


def capture_trunk(model, ids, layer_idx=3):
    trunk = {}
    handle = model.model.layers[layer_idx].register_forward_pre_hook(
        lambda m, a, k: trunk.update(args=a, kwargs=dict(k)), with_kwargs=True
    )
    with torch.no_grad():
        model(input_ids=ids, use_cache=False)
    handle.remove()
    return trunk


def test_layers_driven_directly_from_a_cached_trunk_state(model, ids):
    """A harness may skip `Qwen4MoeTextModel.forward` and call layers `l_start..L-1` itself."""
    scar = attach(model)
    randomize(scar, gates=True)
    with scar.session("auto", force_relay_mask=True):
        reference = logits_of(model, ids, use_cache=False)
        trunk = capture_trunk(model, ids)
        assert scar._state is None  # the text-model hook cleared the state of the full forward
        with torch.no_grad():
            first = run_upper_layers(model, trunk)
            telemetry = scar.last_telemetry
            second = run_upper_layers(model, trunk)  # no begin_forward(): the l_start hook starts a fresh state
    assert torch.equal(first, reference) and torch.equal(second, reference)
    assert scar.last_telemetry is not telemetry and scar.last_telemetry.summary()["relay_fraction"] == 1.0
    assert scar.last_outputs.num_rows == ids.numel()
    # A different control mode for the next direct run is picked up as well.
    with scar.session("fast"), torch.no_grad():
        fast = run_upper_layers(model, trunk)
    assert scar.last_telemetry.mode == "fast" and not scar.last_telemetry.relayed.any()
    assert not torch.equal(fast, reference)
    with scar.session("off"), torch.no_grad():
        off = run_upper_layers(model, trunk)
    assert scar.last_telemetry is None and scar.last_outputs is None and torch.equal(off, logits_of(build_model(), ids))


def test_begin_forward_is_an_idempotent_reset(model, ids):
    scar = attach(model)
    randomize(scar, gates=True)
    trunk = capture_trunk(model, ids)
    with scar.session("auto", force_relay_mask=True), torch.no_grad():
        expected = run_upper_layers(model, trunk)
        assert scar.last_outputs is not None and scar._state is not None and scar._state.finished
        scar.begin_forward()
        assert scar.last_outputs is None and scar.last_telemetry is None and scar.last_trace is None
        state = scar._state
        assert state is not None and not state.entered
        scar.begin_forward()
        scar.begin_forward(past_length=3)
        assert scar._state is not state and scar._state.past_length == 3 and not scar._state.entered
        prepared = scar._state
        again = run_upper_layers(model, trunk)
        assert scar._state is prepared and prepared.entered  # the prepared state was used, not replaced
    assert torch.equal(again, expected)
    with scar.session("off"):
        scar.begin_forward()
        assert scar._state is None
    scar.detach()
    scar.begin_forward()  # harmless without hooks
    assert scar._state is None


def test_full_forward_resets_through_text_model_and_first_layer(model, ids):
    scar = attach(model)
    randomize(scar, gates=True)
    with scar.session("auto", force_relay_mask=True):
        expected = logits_of(model, ids)
        trunk = capture_trunk(model, ids)
        with torch.no_grad():
            run_upper_layers(model, trunk)
        stale = scar._state
        assert stale is not None and stale.finished
        # Driving the decoder layers from layer 0 (no text-model forward): layer 0 starts the fresh state.
        zero = capture_trunk(model, ids, layer_idx=0)
        scar._state = stale
        decoder = model.model
        with torch.no_grad():
            hidden = zero["args"][0]
            for layer in decoder.layers:
                hidden = layer(hidden, **{**zero["kwargs"], "cache": None})
            direct = model.lm_head(decoder.hyper_connection_mixer(hidden))
        assert scar._state is not stale and scar._state.finished
    assert torch.allclose(direct, expected, atol=1e-6)


def test_state_left_by_another_session_is_never_reused(model, ids):
    scar = attach(model)
    randomize(scar, gates=True)
    scar.atlas.set_lower_masks(delta=torch.randn(scar.atlas.delta_lower.shape) * 0.5)
    upper = capture_trunk(model, ids)
    lower = capture_trunk(model, ids, layer_idx=2)
    lower["kwargs"]["cache"] = None
    layer = model.model.layers[2]
    with scar.session("core=logic"), torch.no_grad():
        run_upper_layers(model, upper)  # direct drive: the state outlives the call
        assert scar._state is not None and scar._state.session.domain == 0
        masked = layer(*lower["args"], **lower["kwargs"])  # explicit-domain masks act below the zone
    with scar.session("off"), torch.no_grad():
        clean = layer(*lower["args"], **lower["kwargs"])
        assert scar._state is None  # the leftover state of the other session was dropped, not consulted
    scar.detach()
    with torch.no_grad():
        reference = layer(*lower["args"], **lower["kwargs"])
    assert torch.equal(clean, reference) and not torch.equal(masked, reference)


def test_unsupported_relay_configurations(model):
    with pytest.raises(NotImplementedError, match="relay_mode='full'"):
        ScarMoE.attach(model, ScarConfig.for_model(model, relay_mode="full", **ZONE))
    with pytest.raises(ValueError, match="PLE"):
        ScarMoE.attach(model, ScarConfig.for_model(model, l_start=1, l_fork=4, l_end=6))  # layer 1 owns the PLE
    with pytest.raises(ValueError, match="does not match the backbone"):
        ScarMoE.attach(model, ScarConfig(num_layers=8, hidden_size=64, num_experts=32, top_k=4, **ZONE))
    scar = attach(model)
    scar.config.t_max = 5
    with scar.session("auto", force_relay_mask=True), pytest.raises(ValueError, match="t_max"):
        logits_of(model, make_ids())
    assert scar._state is None
