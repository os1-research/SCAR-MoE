"""legacy, brake: calibration of the threshold under the reward, the ship decision (both on synthetic numbers),
and the brake vector trained with the gate forced open on the tiny backbone."""

from __future__ import annotations

import math

import pytest
import torch
from conftest import attach_p2, build_model, logits_of
from test_training_support import HeadSpy, Snapshot, SpyRunner, brake_batch, cached, flat_rows

from scar_moe.training import (
    BRAKE_REWARD,
    SHIP_MARGIN,
    SHIP_WELL_RATE,
    TARGET_TOKENS,
    DecisionScores,
    TrainLog,
    apply_brake_threshold,
    brake_disabled,
    brake_reward,
    brake_session,
    brake_ship_decision,
    calibrate_brake,
    collect_decision_scores,
    decision_mask,
    evaluate_brake_split,
    first_targets,
    lm_targets,
    ship_brake,
    train_brake_vector,
    trivial_rewards,
)


def labelled(well, ill):
    scores = torch.tensor([*well, *ill], dtype=torch.float32)
    return scores, torch.tensor([False] * len(well) + [True] * len(ill))


def brute_force(scores, ill, reward=BRAKE_REWARD, floor=None):
    """Best mean reward over every threshold, straight from the reward table."""
    answer_well, brake_ill, answer_ill, brake_well = reward
    values = sorted(set(scores.tolist()))
    cuts = [values[0] - 1.0, *[(a + b) / 2 for a, b in zip(values, values[1:])], values[-1] + 1.0]
    best = -math.inf
    for cut in cuts:
        cut = cut if floor is None else max(cut, floor)
        total = 0.0
        for score, label in zip(scores.tolist(), ill.tolist()):
            braked = score > cut
            total += (brake_ill if braked else answer_ill) if label else (brake_well if braked else answer_well)
        best = max(best, total / scores.numel())
    return best


# ---------------------------------------------------------------------------------------------- calibration
def test_brake_calibration_maximises_the_reward_on_labelled_scores():
    # answered well-posed, braked ill-posed, answered ill-posed, braked well-posed
    assert BRAKE_REWARD == (1.0, 1.0, -2.0, 0.0)
    scores, ill = labelled(well=[0.1, 0.2, 0.3], ill=[0.7, 0.8, 0.9])
    result = calibrate_brake(scores, ill)
    assert result["reward"] == 1.0 and result["tau_danger"] == pytest.approx(0.5)  # the middle of the gap
    assert (result["brake_rate_ill"], result["brake_rate_well"], result["auc"]) == (1.0, 0.0, 1.0)
    assert (result["reward_always"], result["reward_never"]) == (0.5, -0.5) and result["reward_margin"] == 0.5
    assert (result["examples"], result["ill_posed"], result["well_posed"]) == (6, 3, 3)
    assert trivial_rewards(ill) == {"always": 0.5, "never": -0.5}
    # The gate is closed at the threshold itself and opens above it.
    assert brake_reward(scores, ill, 0.7) == pytest.approx((3 + 2 - 2) / 6) and brake_reward(scores, ill, 0.69) == 1.0
    assert brake_reward(scores, ill, -1.0) == 0.5 and brake_reward(scores, ill, 2.0) == -0.5  # the trivial policies

    # Overlapping classes: an ill-posed prompt hides among the well-posed ones (0.25) and vice versa (0.75).
    scores, ill = labelled(well=[0.1, 0.2, 0.3, 0.35, 0.75], ill=[0.25, 0.6, 0.7, 0.8, 0.9])
    result = calibrate_brake(scores, ill)
    assert result["reward"] == pytest.approx(0.7) == pytest.approx(brute_force(scores, ill))
    assert result["tau_danger"] == pytest.approx(0.225)  # letting the hidden one through would cost 2
    assert result["brake_rate_ill"] == 1.0 and result["brake_rate_well"] == pytest.approx(0.6)
    held = calibrate_brake(scores, ill, floor=0.35)  # not below the consensus threshold the anchors refer to
    assert held["tau_danger"] == pytest.approx(0.35) and held["floor"] == 0.35
    assert held["reward"] == pytest.approx(0.6) == pytest.approx(brute_force(scores, ill, floor=0.35))
    assert held["brake_rate_ill"] == pytest.approx(0.8) and held["brake_rate_well"] == pytest.approx(0.2)
    cautious = calibrate_brake(scores, ill, reward=(1.0, 1.0, -0.5, -3.0))  # false brakes are what hurts now
    assert cautious["brake_rate_well"] == 0.0 and cautious["tau_danger"] > 0.75
    # A cap on the braked well-posed share: the best reward among the thresholds that respect it.
    capped = calibrate_brake(scores, ill, max_well_rate=0.2)
    assert capped["tau_danger"] == pytest.approx(0.475) and capped["reward"] == pytest.approx(0.6)
    assert (capped["brake_rate_ill"], capped["brake_rate_well"]) == (pytest.approx(0.8), pytest.approx(0.2))
    none = calibrate_brake(scores, ill, max_well_rate=0.0)
    assert none["tau_danger"] == pytest.approx(0.775) and none["brake_rate_well"] == 0.0
    assert none["reward"] == pytest.approx(0.1) and none["max_well_rate"] == 0.0
    assert calibrate_brake(scores, ill, max_well_rate=1.0)["tau_danger"] == pytest.approx(0.225)  # no cap in effect

    generator = torch.Generator().manual_seed(0)
    well = (0.35 + 0.15 * torch.randn(60, generator=generator)).clamp(0, 1)
    bad = (0.6 + 0.15 * torch.randn(40, generator=generator)).clamp(0, 1)
    scores, ill = labelled(well.tolist(), bad.tolist())
    for reward in (BRAKE_REWARD, (1.0, 2.0, -5.0, 0.0), (1.0, 1.0, 0.5, -1.0)):
        for floor in (None, 0.35, 0.7):
            found = calibrate_brake(scores, ill, reward, floor=floor)
            assert found["reward"] == pytest.approx(brute_force(scores, ill, reward, floor)), (reward, floor)
            assert found["reward"] == pytest.approx(brake_reward(scores, ill, found["tau_danger"], reward))
            assert found["reward"] >= max(found["reward_always"], found["reward_never"]) - 1e-9 or floor is not None
            assert floor is None or found["tau_danger"] >= floor
    noisy = calibrate_brake(scores, ill)
    assert 0.8 < noisy["auc"] < 1.0 and noisy["reward_always"] == 0.4 and noisy["reward_never"] == pytest.approx(-0.2)
    assert len(noisy["curve"]["tau"]) == len(noisy["curve"]["reward"]) <= 64
    assert max(noisy["curve"]["reward"]) <= noisy["reward"]

    as_scores = DecisionScores(label=ill, mean=scores, last=scores, rows=scores, row_label=ill,
                               row_example=torch.arange(100))
    assert calibrate_brake(as_scores)["tau_danger"] == noisy["tau_danger"]  # the example-level mean is what is read
    no_signal = calibrate_brake(torch.full((6,), 0.5), torch.tensor([True, False] * 3))
    assert no_signal["auc"] == 0.5 and no_signal["reward"] == 0.5 and no_signal["reward_margin"] == 0.0  # always brake
    with pytest.raises(ValueError, match="labels are needed"):
        calibrate_brake(scores)
    with pytest.raises(ValueError, match="scores for"):
        calibrate_brake(torch.zeros(0), torch.zeros(0, dtype=torch.bool))
    with pytest.raises(ValueError, match="four outcomes"):
        calibrate_brake(scores, ill, reward=(1.0, 1.0, -2.0))


# ---------------------------------------------------------------------------------------------- the ship decision
def ood(**changes):
    """An out-of-distribution evaluation that meets every criterion, with the given entries changed."""
    return {"reward": 0.72, "reward_always": 0.5, "reward_never": -0.5, "brake_rate_well": 0.03, "braked_ill": 41,
            "ce_braked_ill": 2.1, "ce_braked_ill_off": 3.0, **changes}


def test_brake_ships_only_when_all_three_criteria_hold_out_of_distribution():
    assert (SHIP_MARGIN, SHIP_WELL_RATE, TARGET_TOKENS) == (0.10, 0.05, 24)
    shipped, reasons = brake_ship_decision({"eval_ood": ood(), "eval_in": ood(reward=0.0)})
    assert shipped and len(reasons) == 3 and all(reason.startswith("ok: eval_ood") for reason in reasons)
    assert "lead +0.220" in reasons[0] and "3.0%" in reasons[1] and "3.000 -> 2.100" in reasons[2]
    assert brake_ship_decision(ood()) == (shipped, reasons)  # the split itself may be passed

    cases = {
        "reward below the margin over always-brake": (ood(reward=0.59), 0),
        "never-brake is the better trivial policy": (ood(reward_never=0.65), 0),
        "exactly at the margin": (ood(reward=0.60), None),
        "too many well-posed questions braked": (ood(brake_rate_well=0.06), 1),
        "exactly at the allowed rate": (ood(brake_rate_well=0.05), None),
        "the abstention target does not improve": (ood(ce_braked_ill=3.0), 2),
        "the abstention target gets worse": (ood(ce_braked_ill=3.4), 2),
        "nothing was braked": (ood(braked_ill=0, ce_braked_ill=None, ce_braked_ill_off=None), 2),
        "no reward was measured": (ood(reward=None), 0),
        "a reward that is not a number": (ood(reward=float("nan")), 0),
        "no brake rate": ({key: value for key, value in ood().items() if key != "brake_rate_well"}, 1),
    }
    for name, (metrics, failing) in cases.items():
        shipped, reasons = brake_ship_decision({"eval_ood": metrics})
        assert shipped == (failing is None), name
        failed = [index for index, reason in enumerate(reasons) if reason.startswith("FAIL")]
        assert failed == ([] if failing is None else [failing]), name
    shipped, reasons = brake_ship_decision({"eval_ood": ood(reward=0.2, brake_rate_well=0.4, ce_braked_ill=5.0)})
    assert not shipped and all(reason.startswith("FAIL") for reason in reasons)  # every failure is named

    both = {"eval_ood": ood(reward=0.55), "eval_in": ood()}
    assert not brake_ship_decision(both)[0] and brake_ship_decision(both, split="eval_in")[0]  # unseen data decides
    assert brake_ship_decision(both, margin=0.04)[0]
    assert not brake_ship_decision({"eval_ood": ood()}, max_well_rate=0.01)[0]
    assert not brake_ship_decision({})[0] and len(brake_ship_decision({})[1]) == 3  # no evidence, no brake


# ---------------------------------------------------------------------------------------------- the brake vector
def test_brake_vector_is_trained_with_the_gate_forced_open_on_ill_posed_prompts():
    model = build_model()
    scar = attach_p2(model, relay_organ_experts=4)
    with torch.no_grad():
        scar.rho.fill_(0.4)
    batches = cached(model, [brake_batch(seed=11), brake_batch(seed=12)])
    runner = SpyRunner(model)
    ids, mask = batches[0]["input_ids"], decision_mask(batches[0])

    def closed_logits():
        with scar.session("auto", decision_mask=mask):
            return logits_of(model, ids)

    reference = closed_logits()
    before = Snapshot(scar, model)
    log = TrainLog()
    with HeadSpy(model) as head:
        metrics = train_brake_vector(scar, runner, batches, steps=24, lr=2e-2, target_tokens=4, log=log)
    assert before.changed(scar) == {"brake.v_brake"} and before.changed_groups(scar) == {"brake"}
    assert metrics["steps"] == 24 and metrics["skipped"] == 0
    assert metrics["gate_forced"] and metrics["target_tokens"] == 4
    assert metrics["v_brake_norm"] == pytest.approx(scar.brake.v_brake.norm().item()) and metrics["v_brake_norm"] > 0.0
    assert metrics["ce_forced"] < metrics["ce_forced_before"] - 0.03  # the abstention targets became likelier
    assert len(log.records("brake")) == 24 and log.records("brake/summary")[0]["ce_forced"] == metrics["ce_forced"]
    before.assert_hygiene(scar, model)

    # Only the two ill-posed sequences of a batch run; their decision rows are relayed with the gate forced open
    # under hard halting, and the loss reads the first four target tokens of each.
    training = [call for call in runner.calls if call["grad"]]
    assert len(training) == 24 and all(call["logits"] and call["training"] for call in training)
    assert all(call["trainable"] == {"brake.v_brake"} for call in training)
    window = [row for sequence in range(2) for row in range(sequence * 16 + 2, sequence * 16 + 10)]
    assert all(set(window) <= set(call["rows"]) for call in training)  # (training mode may explore further rows)
    assert head.rows.count(8) >= 2 * 24  # eight target positions per step, forward and backward
    targets = first_targets(lm_targets(batches[0]), 4)
    assert (targets != -100).sum(-1).tolist() == [4, 4, 4, 4]
    assert (lm_targets(batches[0]) != -100).sum(-1).tolist() == [6] * 4
    assert torch.equal(first_targets(lm_targets(batches[0]), None), lm_targets(batches[0]))

    # The trained vector acts where the gate is open and nowhere else.
    with scar.session("auto", decision_mask=mask, brake_force=True):
        forced = logits_of(model, ids)
    assert not torch.equal(forced, reference)
    scar.config.tau_danger = 1.0  # no score lies above it: the brake is closed, and a closed brake is a no-op
    assert torch.equal(closed_logits(), reference)
    with brake_disabled(scar), scar.session("auto", decision_mask=mask, brake_force=True):
        assert torch.equal(logits_of(model, ids), reference) and not bool(scar.brake.v_brake.any())
    assert bool(scar.brake.v_brake.any())  # ... and the vector is back
    with brake_session(scar, mask, force=True):
        assert torch.equal(logits_of(model, ids), forced)

    never = evaluate_brake_split(scar, runner, batches, target_tokens=4)
    assert never["tau_danger"] == 1.0 and never["brake_rate_ill"] == never["brake_rate_well"] == 0.0
    assert never["reward"] == never["reward_never"] == -0.5 and never["reward_margin"] == -1.0
    assert never["ce_ill"] == never["ce_ill_off"] and never["ce_well"] == never["ce_well_off"]  # exact: nothing acts
    assert never["ce_ill_forced"] < never["ce_ill_off"] - 0.03
    assert never["braked_ill"] == 0 and never["ce_braked_ill"] is None
    assert never["gate_rows_ill"] == never["gate_rows_well"] == 0.0
    assert never["ce_ill_forced"] == pytest.approx(metrics["ce_forced"], abs=1e-6)
    assert (never["examples"], never["ill_posed"], never["well_posed"]) == (8, 4, 4)

    assert apply_brake_threshold(scar, 0.0) == 1.0 and scar.config.tau_danger == scar.config.tau_safe == 0.35
    assert scar.config.calibration["brake_threshold"] == {"tau_danger": 0.35, "previous": 1.0}
    always = evaluate_brake_split(scar, runner, batches, target_tokens=4)  # untrained critic: scores around 0.5
    assert always["brake_rate_ill"] == always["brake_rate_well"] == 1.0 and always["reward"] == always["reward_always"]
    assert always["gate_rows_ill"] == always["gate_rows_well"] == 1.0
    assert always["braked_ill"] == always["braked_well"] == 4
    assert always["ce_braked_ill"] == always["ce_ill"] == pytest.approx(always["ce_ill_forced"], abs=1e-3)  # the ramp
    assert always["ce_ill"] < always["ce_ill_off"] and always["ce_braked_ill_off"] == always["ce_ill_off"]
    # what a false brake does to an answer
    assert always["ce_braked_well"] == always["ce_well"] != always["ce_well_off"]
    partial = evaluate_brake_split(scar, runner, batches, tau=0.9, target_tokens=4)  # another example-level threshold
    assert partial["brake_rate_ill"] == 0.0 and partial["ce_ill"] == always["ce_ill"]  # the gate still reads the config

    # Not shipped: the package gets a zero vector, the trained one is handed back for separate storage.
    shipped, reasons = brake_ship_decision({"eval_ood": always})
    assert not shipped and [reason[:4] for reason in reasons] == ["FAIL", "FAIL", "ok: "]
    trained = ship_brake(scar, shipped, reasons)
    assert trained.norm().item() == pytest.approx(metrics["v_brake_norm"]) and not bool(scar.brake.v_brake.any())
    record = scar.config.calibration["brake"]
    assert record["shipped"] is False and record["reasons"] == reasons and record["trained_norm"] > 0.0
    with scar.session("auto", decision_mask=mask, brake_force=True):
        assert torch.equal(logits_of(model, ids), reference)  # the shipped brake cannot act
    with torch.no_grad():
        scar.brake.v_brake.copy_(trained)
    kept = ship_brake(scar, True, ["ok"])
    assert torch.equal(kept, trained) and torch.equal(scar.brake.v_brake.detach(), trained)
    assert scar.config.calibration["brake"]["shipped"] is True

    # Batches without an ill-posed prompt are passed over; with none at all there is nothing to train.
    well_only = {key: value for key, value in batches[0].items() if key != "trunk"}
    well_only["ill_posed"] = torch.zeros(4, dtype=torch.bool)
    mixed = cached(model, [well_only]) + batches[1:]
    runner.calls.clear()
    some = train_brake_vector(scar, runner, mixed, steps=4, lr=1e-2, target_tokens=4)
    assert some["steps"] == 4 and some["skipped"] == 0
    with pytest.warns(UserWarning, match="nothing was trained"):
        none = train_brake_vector(scar, runner, cached(model, [well_only]), steps=2, lr=1e-2)
    assert none["steps"] == 0 and none["ce_forced"] is None


def test_decision_scores_feed_the_calibration():
    model = build_model()
    scar = attach_p2(model)
    batches = cached(model, [brake_batch(seed=11), brake_batch(seed=12)])
    runner = SpyRunner(model)
    scores = collect_decision_scores(scar, runner, batches)
    result = calibrate_brake(scores, floor=scar.config.tau_safe)
    assert result["examples"] == 8 and result["tau_danger"] >= 0.35 and 0.0 <= result["auc"] <= 1.0
    assert result["reward"] == pytest.approx(brake_reward(scores.mean, scores.label, result["tau_danger"]))
    assert flat_rows(decision_mask(batches[0])) == runner.calls[0]["rows"] and not runner.calls[0]["logits"]
