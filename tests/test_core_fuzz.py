"""Randomised cross-checks of the runtime: one random configuration and control session per seed.

Every case checks what must hold for *any* combination of roles, gates, scopes, pools, bridges, organs, ablations,
shapes and padding: identity at init (I2), finite and consistent outputs (per row and per sequence), I8 in the
critic role, cache equivalence (I3) where relay decisions are per token, the package round trip (I7) and a clean
training step.
"""

from __future__ import annotations

import math
import random

import pytest
import torch
from conftest import ZONE, build_model, make_ids, randomize, step_decode

from scar_moe import ScarConfig, ScarMoE

SHAPES = [(1, 1), (1, 7), (3, 1), (2, 9), (2, 6)]
OPTIONAL_ABLATIONS = ("hint", "bridge", "anti_repeat", "relay_organ", "aim", "brake", "masks")
CRITIC = ("falsifier.", "verdict.")


def draw_case(seed: int) -> dict:
    rng = random.Random(seed)
    experts = rng.choice([16, 32])
    config = dict(
        falsifier_role=rng.choice(["critic", "critic", "coupled"]),
        brake_gate=rng.choice(["hinge", "sigmoid"]),
        brake_scope=rng.choice(["decision", "all"]),
        relay_organ_experts=rng.choice([0, 2, 4] if experts == 32 else [0, 2]),
        aim_rank=rng.choice([0, 3]),
        aim_scope=rng.choice(["gated", "all"]),
        fork_mode=rng.choice(["additive", "split"]),
        anti_repeat_mode=rng.choice(["penalty", "exclusive", "off"]),
        halt_train=rng.choice(["mixture", "sample"]),
        commit_weighting=rng.choice(["straight_through", "soft", "hard"]),
        t_max=rng.choice([1, 2, 3]),
        audit_fraction=rng.choice([0.0, 0.3]),
        seed=rng.randrange(5),
        brake_action=rng.choice(["steer", "steer", "signal"]),
        relay_scope=rng.choice(["gate", "gate", "decision"]),
        bridge_init=rng.choice(["zero", "legacy"]),
    )
    # The pooled brake and the decision-scoped critic exist for a critic with a decision-scoped brake only, and
    # the pooled gate must be able to close: it is the hinge.
    narrow = config["falsifier_role"] == "critic" and config["brake_scope"] == "decision"
    config["brake_pool"] = rng.choice(["sequence", "sequence", "row"]) if narrow else "row"
    config["critic_scope"] = rng.choice(["decision", "decision", "all"]) if narrow else "all"
    if config["brake_gate"] != "hinge":
        config["brake_pool"] = "row"
    shape = rng.choice(SHAPES)
    attention = None
    if shape[1] > 3 and rng.random() < 0.4:
        attention = torch.ones(shape, dtype=torch.long)
        if rng.random() < 0.5:
            attention[-1, : rng.randrange(1, 3)] = 0  # left padding
        else:
            attention[-1, -rng.randrange(1, 3) :] = 0  # right padding
    generator = torch.Generator().manual_seed(seed)
    force = rng.choice([None, True, False, "mask"])
    session: dict = {"force_relay_mask": torch.rand(shape, generator=generator) < 0.5 if force == "mask" else force}
    decision = rng.choice(["none", "none", "window", "mask"])
    if decision == "window":
        session["decision_window"] = rng.randrange(1, 4)
    elif decision == "mask":
        session["decision_mask"] = torch.rand(shape, generator=generator) < 0.4
    if decision != "none" and rng.random() < 0.4:
        session["brake_force"] = True
    session["ablate"] = {name for name in OPTIONAL_ABLATIONS if rng.random() < 0.12}
    return dict(
        experts=experts,
        config=config,
        organ=experts == 32 and rng.random() < 0.5,
        shape=shape,
        ids_seed=rng.randrange(100),
        attention=attention,
        mode=rng.choice(["auto", "strict_causal", "core=logic", "auto"]),
        session=session,
        decision=decision,
        per_token=decision == "none" and force != "mask" and attention is None and shape[1] > 1,
        scale=rng.choice([0.05, 0.1, 0.2]),
    )


def check_sequences(case: dict, outputs, summary: dict) -> None:
    """The per-sequence outputs against the per-row ones (ADDITIVE_LEGACY A1, A2, A3, A7)."""
    config, session = case["config"], case["session"]
    batch = case["shape"][0]
    score, alarm, u0 = outputs.brake_score, outputs.brake_alarm, outputs.decision_u0
    assert score.shape == alarm.shape == u0.shape == (batch,) and alarm.dtype == torch.bool, case
    assert score.dtype == u0.dtype == torch.float32
    sequence = outputs.rows // outputs.seq_len
    deciding = outputs.decision
    holds = torch.zeros(batch, dtype=torch.bool).index_fill(0, sequence[deciding], True)
    critic = config["falsifier_role"] == "critic"
    judged = "falsifier" not in session["ablate"]
    final = outputs.final_d_clash()
    assert torch.equal(torch.isnan(u0), ~holds), case
    assert torch.equal(torch.isnan(score), ~holds | (not judged)), case
    if critic and config["critic_scope"] == "decision":  # a critic value on the decision rows and nowhere else
        assert torch.equal(torch.isnan(final), ~deciding | (not judged)), case
        assert summary["critic_rows"] == (int(deciding.sum()) if judged else 0), case
    else:
        assert not bool(torch.isnan(outputs.d_clash).any()), case
    assert summary["scored_sequences"] == int((~torch.isnan(score)).sum())
    assert summary["brake_alarms"] == int(alarm.sum())
    braked = outputs.verdict == 3
    for b in range(batch):
        mine = deciding & (sequence == b)
        assert bool(alarm[b]) == bool(braked[mine].any()), case
        if not bool(mine.any()):
            continue
        assert u0[b].item() == pytest.approx(outputs.u0[mine].mean().item(), abs=1e-6), case
        if judged and config["halt_train"] == "mixture":
            assert score[b].item() == pytest.approx(final[mine].mean().item(), abs=1e-5), case
        if config["brake_pool"] == "sequence":
            gates = outputs.brake_gate[mine]
            assert bool((gates == gates[0]).all()), f"one gate per sequence: {case}"
    if critic:
        assert torch.equal(braked, outputs.brake_gate > 0), case  # open gate <=> verdict `brake`
    if config["brake_action"] == "signal":
        assert not bool(outputs.brake_weight.any()), case
    elif critic:
        assert torch.equal(outputs.brake_weight, outputs.brake_gate), case


@pytest.mark.parametrize("seed", range(40))
def test_random_configuration(seed, tmp_path):
    case = draw_case(seed)
    model = build_model(num_experts=case["experts"])
    scar = ScarMoE.attach(model, ScarConfig.for_model(model, **ZONE, **case["config"]))
    if case["organ"]:
        scar.add_organ("logic_plus", "logic", experts_per_layer=2)
    ids = make_ids(*case["shape"], seed=case["ids_seed"])
    kwargs = {} if case["attention"] is None else {"attention_mask": case["attention"]}
    mode, session, config = case["mode"], case["session"], case["config"]

    def logits(**overrides):
        with scar.session(mode, **{**session, **overrides}), torch.no_grad():
            return model(input_ids=ids, **kwargs).logits

    with scar.session("off"), torch.no_grad():
        base = model(input_ids=ids, **kwargs).logits

    # I2: identity at init, whatever the non-gate parameters are, in eval and in training mode.
    randomize(scar, gates=False, seed=seed)
    for train in (False, True):
        scar.train(train)
        assert torch.equal(logits(), base), f"identity at init (train={train}): {case}"
    scar.eval()

    # A live adapter: finite, self-consistent outputs.
    randomize(scar, gates=True, seed=seed, scale=case["scale"])
    live = logits()
    outputs, summary = scar.last_outputs, scar.last_telemetry.summary()
    rows = outputs.num_rows
    assert torch.isfinite(live).all(), case
    assert outputs.brake_gate.shape == (rows,) and outputs.decision.shape == (rows,)
    assert outputs.d_clash.shape == (config["t_max"], rows)
    assert bool(((outputs.brake_gate >= 0) & (outputs.brake_gate <= 1)).all())
    assert summary["decision_rows"] == int(outputs.decision.sum())
    assert summary["brake_rows"] == int((outputs.brake_weight > 0).sum())
    assert all(math.isfinite(value) for value in summary.values() if not isinstance(value, str)), case
    ablated = session["ablate"]
    if "brake" in ablated:
        assert not bool(outputs.brake_gate.any()) and not bool(outputs.brake_weight.any())
    elif session.get("brake_force"):
        assert bool((outputs.brake_gate[outputs.decision] == 1).all())
    elif config["brake_scope"] == "decision":
        assert not bool(outputs.brake_gate[~outputs.decision].any())
    check_sequences(case, outputs, summary)

    # I8: in the critic role a zero brake vector hides the falsifier completely, in eval and in training mode.
    if config["falsifier_role"] == "critic":
        saved = scar.brake.v_brake.detach().clone()
        with torch.no_grad():
            scar.brake.v_brake.zero_()
        for train in (False, True):
            scar.train(train)
            scar.seed(1)
            with_critic = logits()
            scar.seed(1)
            assert torch.equal(with_critic, logits(ablate=ablated | {"falsifier"})), f"I8 (train={train}): {case}"
        scar.eval()
        with torch.no_grad():
            scar.brake.v_brake.copy_(saved)

    # I3: cached decoding, where every relay decision is a per-token one.
    if case["per_token"]:
        with scar.session(mode, **session):
            stepped, _ = step_decode(model, ids)
        assert (logits() - stepped).abs().max() <= 2e-4, f"I3: {case}"

    # I7: the package round trip.
    if seed % 2 == 0:
        scar.save_pretrained(tmp_path)
        scar.detach()
        loaded = ScarMoE.from_pretrained(model, tmp_path)
        assert loaded.config == scar.config
        with loaded.session(mode, **session), torch.no_grad():
            assert torch.equal(model(input_ids=ids, **kwargs).logits, live), f"round trip: {case}"
        loaded.detach()
        scar.reattach()

    # A training step: finite loss, gradients on the adapter only, none on the critic from the language-model loss.
    if case["shape"][1] > 1:
        scar.train()
        with scar.session(mode, **session):
            loss = model(input_ids=ids, labels=ids, **kwargs).loss
        assert torch.isfinite(loss), case
        if loss.requires_grad:  # otherwise nothing of the adapter took part (no relay, masks ablated, ...)
            loss.backward()
            assert all(p.grad is None for p in model.parameters())
            assert all(torch.isfinite(p.grad).all() for p in scar.parameters() if p.grad is not None), case
            if config["falsifier_role"] == "critic":
                moved = [
                    name
                    for name, p in scar.named_parameters()
                    if name.startswith(CRITIC) and p.grad is not None and bool(p.grad.any())
                ]
                assert not moved, f"critic parameters moved by the language-model loss: {moved[:3]} in {case}"
    scar.detach()
