"""legacy, critic: the falsifier trained as a pure critic. It learns a separable signal, anchors its scores to
the thresholds, reads the decision window from the first step, and cannot move a single logit (invariant I8)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from conftest import attach, attach_p2, build_model, logits_of
from test_training_support import (
    Snapshot,
    SpyRunner,
    brake_batch,
    cached,
    flat_rows,
    names_of,
    signal_pair,
    text_batch,
)

from scar_moe.training import (
    FALSIFIER_PARAMETERS,
    CachedTrunkRunner,
    DecisionScores,
    TrainLog,
    answer_states,
    collect_decision_scores,
    decision_clash,
    decision_mask,
    decision_metrics,
    decision_objective,
    evaluate_critic,
    scar_activation,
    states_difference,
    train_critic,
)


def critic_setup(**adapter):
    """A legacy adapter whose answer path acts (so that "the logits did not move" means something) on a tiny
    backbone, with triplet pairs and brake batches that carry a learnable signal."""
    model = build_model()
    scar = attach_p2(model, **{"relay_organ_experts": 4, **adapter})
    with torch.no_grad():
        scar.rho.fill_(0.4)
        scar.relay_organ.gain.fill_(0.3)
    data = {
        "pairs": cached(model, [signal_pair(seed=seed) for seed in (1, 2)]),
        "held_pairs": cached(model, [signal_pair(seed=7, batch=6)]),
        "brakes": cached(model, [brake_batch(seed=seed) for seed in (11, 12)]),
        "held_brakes": cached(model, [brake_batch(seed=13, rows=6)]),
        "text": cached(model, [text_batch(3, 12, seed=5)]),
    }
    return model, scar, data


def test_critic_training_separates_a_learnable_signal_and_cannot_move_a_logit():
    model, scar, data = critic_setup()
    runner = SpyRunner(model)
    probes = [data["text"][0]["input_ids"], data["brakes"][0]["input_ids"]]

    def logits():
        with scar.session("auto", force_relay_mask=True):
            return [logits_of(model, ids) for ids in probes]

    reference = logits()
    assert not torch.equal(reference[0], logits_of(build_model(), probes[0]))  # the answer path does act
    before = Snapshot(scar, model)
    log = TrainLog()
    metrics = train_critic(
        scar, runner, data["pairs"], steps=30, decision_batches=data["brakes"], text_batches=data["text"],
        text_rows=12, lr=2e-3, eval_triplet_batches=data["held_pairs"], eval_decision_batches=data["held_brakes"],
        eval_text_batches=data["text"], invariance_batches=[data["text"][0], data["brakes"][0]], log=log,
    )
    assert set(metrics.pop("optimizer_state")) == {"critic"} and metrics["mode"] == "summed"
    spied = list(runner.calls)

    # The three terms fall: margin, absolute anchors, decision-window anchors (present from step 0).
    trained = metrics["triplets"]
    assert trained["steps"] == 30 and trained["loss_tail"] < 0.2 * trained["loss_first"]
    assert trained["margin_loss_first"] > 0.1 and trained["margin_loss_tail"] < 0.02
    assert trained["anchor_first"] > 0.3 and trained["anchor_tail"] < 0.05
    assert metrics["decision"]["decision_first"] > 0.1 and metrics["decision"]["decision_tail"] < 0.03
    first = log.records("critic")[0]
    assert {"margin_loss", "anchor", "ortho", "decision", "d_pos", "d_neg", "d_text", "d_ill", "d_well"} <= set(first)
    assert first["step"] == 0 and log.stages() == ["critic", "critic/summary"]

    # Held-out pairs and prompts: the signal carried over to examples the critic has not seen ...
    was, now = metrics["eval_before"], metrics["eval"]
    assert was["triplets"]["pairs"] == now["triplets"]["pairs"] == 6 and was["decision"]["examples"] == 6
    assert was["triplets"]["pair_accuracy"] < 0.5 and was["triplets"]["auc"] < 0.5
    assert now["triplets"]["pair_accuracy"] == 1.0 and now["triplets"]["auc"] == 1.0
    gap, gap_before = (found["triplets"]["d_neg"] - found["triplets"]["d_pos"] for found in (now, was))
    assert gap > 0.1 > gap_before
    assert was["triplets"]["text_below_safe"] == 0.0 and now["triplets"]["text_below_safe"] > 0.8
    assert now["triplets"]["text_above_danger"] == 0.0  # ordinary text would not be braked
    assert was["decision"]["auc"] < 0.5 and now["decision"]["auc"] == now["decision"]["auc_last"] == 1.0
    assert now["decision"]["auc_rows"] > 0.7 and now["decision"]["d_ill"] - now["decision"]["d_well"] > 0.15
    assert now["decision"]["well_above_danger"] == 0.0
    # ... and on the training examples the absolute anchors hold: every score is on its side of both thresholds.
    fitted = evaluate_critic(scar, runner, triplet_batches=data["pairs"], decision_batches=data["brakes"])
    assert fitted["triplets"]["pos_below_safe"] == 1.0 and fitted["triplets"]["neg_above_danger"] == 1.0
    assert fitted["decision"]["ill_above_danger"] == 1.0 and fitted["decision"]["well_below_safe"] == 1.0
    assert fitted["decision"]["d_ill"] > 0.65 > 0.35 > fitted["decision"]["d_well"]
    runner.calls.clear()

    # I8: the answer path is bit-identical. Only what `D_clash` is read through moved.
    assert metrics["answer_path"] == {"max_abs_diff": 0.0, "identical": True}
    assert all(torch.equal(found, expected) for found, expected in zip(logits(), reference))
    changed = before.changed(scar)
    assert changed <= names_of(scar, *FALSIFIER_PARAMETERS) and {"verdict.P", "verdict.Q"} <= changed
    assert before.changed_groups(scar) == {"falsifier", "verdict"}
    assert not any(name.startswith(("verdict.refine", "verdict.feedback", "relay_organ", "bridge")) for name in changed)
    before.assert_hygiene(scar, model)

    # Every training forward ends with the relay zone; a step runs valid, flawed, text and decision rows.
    training = [call for call in spied if call["grad"]]
    assert len(training) == 30 * 4 and not any(call["logits"] for call in training)
    assert all(call["trainable"] == names_of(scar, *FALSIFIER_PARAMETERS) for call in training)
    windows = {tuple(flat_rows(decision_mask(batch))) for batch in data["brakes"]}
    assert {tuple(call["rows"]) for call in training[3::4]} == windows  # exactly the decision rows
    assert all(len(call["rows"]) == 12 for call in training[2::4])  # twelve random tokens of ordinary text


def test_critic_phases_can_alternate_and_resume_and_a_coupled_falsifier_is_reported():
    model, scar, data = critic_setup()
    runner = SpyRunner(model)
    log = TrainLog()
    options = dict(decision_batches=data["brakes"], text_batches=data["text"], text_rows=12, lr=2e-3, log=log)
    first = train_critic(scar, runner, data["pairs"], steps=4, mode="alternating", total_steps=10, **options)
    state = first.pop("optimizer_state")
    assert set(state) == {"critic", "critic/decision"} and first["mode"] == "alternating"
    assert first["decision"]["steps"] == first["triplets"]["steps"] == 4 and "eval_before" in first
    second = train_critic(scar, runner, data["pairs"], steps=6, mode="alternating", start_step=4, total_steps=10,
                          optimizer_state=state, **options)
    steps = [entry["step"] for name in state for entry in second["optimizer_state"][name]["state"].values()]
    assert all(int(step) == 10 for step in steps)
    assert "eval_before" not in second and second["start_step"] == 4
    for stage in ("critic", "critic/decision"):
        assert [record["step"] for record in log.records(stage)] == list(range(10))
    assert "decision" not in log.records("critic")[0] and "decision" in log.records("critic/decision")[0]
    training = [call for call in runner.calls if call["grad"]]
    assert len(training) == 10 * 4  # three forwards of the triplet phase, then one of the decision phase
    assert second["eval"]["decision"]["auc"] >= first["eval_before"]["decision"]["auc"]

    plain = train_critic(scar, runner, data["pairs"], steps=1, lr=1e-3)  # no decision data: the triplet loss alone
    assert plain["mode"] == "triplets" and "decision" not in plain and set(plain["eval"]) == {"triplets"}
    assert "text_rows" not in plain["eval"]["triplets"] and plain["triplets"]["anchor_first"] is not None
    with pytest.raises(ValueError, match="mode must be one of"):
        train_critic(scar, runner, data["pairs"], steps=1, mode="joint")
    with pytest.raises(ValueError, match="optimiser state does not belong"):
        train_critic(scar, runner, data["pairs"], steps=1, optimizer_state={"critic": state["critic"]},
                     parameters=("verdict.P",))

    # legacy adapter: the falsifier writes into the answer path, the check says so instead of passing silently.
    old_model = build_model()
    coupled = attach(old_model)
    with torch.no_grad():
        coupled.rho.fill_(0.4)
        coupled.verdict.refine.up.normal_(std=0.1)
    pairs, text = cached(old_model, [signal_pair(seed=1)]), cached(old_model, [text_batch(3, 12, seed=5)])
    with pytest.warns(UserWarning, match="coupled to the answer path"):
        moved = train_critic(coupled, CachedTrunkRunner(old_model), pairs, steps=6, text_batches=text, text_rows=12,
                             lr=2e-3, invariance_batches=text,
                             invariance=scar_activation(coupled, force_relay=True))
    assert not moved["answer_path"]["identical"] and moved["answer_path"]["max_abs_diff"] > 0.0


def test_decision_anchors_are_hinges_on_every_decision_row():
    model = build_model()
    scar = attach_p2(model, relay_organ_experts=4)
    with torch.no_grad():
        scar.rho.fill_(0.4)
    batch = cached(model, [brake_batch(seed=3)])[0]
    runner = SpyRunner(model)
    scar.train()
    scar.set_trainable("all")
    loss, parts = decision_objective(scar, runner, window=4)(batch)
    assert not runner.calls[-1]["logits"] and runner.calls[-1]["rows"] == flat_rows(decision_mask(batch, 4))
    scores, sequence, last = decision_clash(scar, runner, batch, window=4, grad=True)
    assert scores.shape == (16,) and sequence.tolist() == [0] * 4 + [1] * 4 + [2] * 4 + [3] * 4
    assert last.tolist() == [False, False, False, True] * 4  # the final prompt token of every sequence
    ill = batch["ill_posed"][sequence]
    assert ill.tolist() == [True] * 4 + [False] * 4 + [True] * 4 + [False] * 4
    # tau_danger + 0.05, tau_safe - 0.05
    expected = torch.where(ill, F.relu(0.70 - scores), F.relu(scores - 0.30)).mean()
    assert float(loss.detach()) == pytest.approx(float(expected.detach()), rel=1e-6)
    assert set(parts) == {"decision", "d_ill", "d_well"}
    assert float(parts["d_ill"]) == pytest.approx(float(scores.detach()[ill].mean()))
    loss.backward()
    assert scar.verdict.P.grad is not None and any(p.grad is not None for p in scar.falsifier.parameters())
    answer_path = [scar.rho, *scar.bridge.parameters(), *scar.relay_organ.parameters(), *scar.exit_probe.parameters()]
    assert all(parameter.grad is None for parameter in answer_path)  # a critic loss never reaches the answer path
    scar.zero_grad(set_to_none=True)

    custom = torch.zeros_like(batch["input_ids"], dtype=torch.bool)
    custom[:, 2:5] = True  # a stored decision mask wins over the window before the answer
    scores, sequence, last = decision_clash(scar, runner, {**batch, "decision_mask": custom})
    assert runner.calls[-1]["rows"] == flat_rows(custom) and last.tolist() == [False, False, True] * 4
    slack_free = decision_objective(scar, runner, window=4, slack=0.0)(batch)[0]
    assert float(slack_free.detach()) < float(loss.detach())
    scar.eval()


def test_decision_scores_are_what_the_brake_reads():
    model, scar, data = critic_setup()
    runner = SpyRunner(model)
    batches = data["brakes"]
    scores = collect_decision_scores(scar, runner, batches)
    assert isinstance(scores, DecisionScores) and len(scores) == 8 and scores.rows.numel() == 8 * 8
    assert scores.label.tolist() == [True, False, True, False] * 2 and not any(call["grad"] for call in runner.calls)
    assert scores.row_example.tolist() == [index for index in range(8) for _ in range(8)]
    assert torch.equal(scores.row_label, scores.label[scores.row_example])
    per_example = scores.rows.view(8, 8)
    assert torch.allclose(scores.mean, per_example.mean(-1)) and torch.equal(scores.last, per_example[:, -1])
    # Hard decisions: the score of a row is the one of its halting cycle, and the gate is the hinge on it.
    outputs = scar.last_outputs
    assert bool(outputs.decision.all()) and torch.equal(outputs.final_d_clash().float().cpu(), scores.rows[32:])
    hinge = ((scores.rows - scar.config.tau_danger) / scar.config.brake_width).clamp(0.0, 1.0)
    assert scores.gate is not None and torch.allclose(scores.gate, hinge, atol=1e-6)
    scar.config.tau_safe, scar.config.tau_danger = 0.0, 0.0  # in critic mode the scores do not depend on thresholds
    again = collect_decision_scores(scar, runner, batches)
    assert torch.equal(again.rows, scores.rows) and bool((again.gate > 0).all())
    scar.config.tau_safe, scar.config.tau_danger = 0.35, 0.65

    report = decision_metrics(scar, DecisionScores(
        label=torch.tensor([True, True, False, False]),
        mean=torch.tensor([0.9, 0.5, 0.6, 0.1]),
        last=torch.tensor([0.9, 0.2, 0.3, 0.1]),
        rows=torch.tensor([0.9, 0.9, 0.5, 0.5, 0.6, 0.6, 0.1, 0.1]),
        row_label=torch.tensor([True, True, True, True, False, False, False, False]),
        row_example=torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]),
    ))
    assert report["auc"] == 0.75 and report["auc_last"] == 0.75 and report["auc_rows"] == 0.75
    assert (report["examples"], report["ill_posed"], report["rows"]) == (4, 2, 8)
    assert report["d_ill"] == pytest.approx(0.7) and report["d_well"] == pytest.approx(0.35)
    assert (report["ill_above_danger"], report["well_above_danger"]) == (0.5, 0.0)
    assert (report["ill_below_safe"], report["well_below_safe"]) == (0.0, 0.5)

    promptless = {key: value.clone() for key, value in batches[0].items() if key != "trunk"}
    promptless["completion_mask"][1] = True  # an answer that starts the sequence leaves no prompt to decide on
    with pytest.warns(UserWarning, match="1 brake examples have no decision row"):
        fewer = collect_decision_scores(scar, runner, cached(model, [promptless]))
    assert len(fewer) == 3 and fewer.label.tolist() == [True, True, False] and fewer.row_example.max() == 2
    with pytest.raises(ValueError, match="no brake batches"):
        collect_decision_scores(scar, runner, [])

    found = evaluate_critic(scar, runner, decision_batches=batches)
    assert set(found) == {"decision"} and found["decision"]["examples"] == 8
    both = evaluate_critic(scar, runner, triplet_batches=data["pairs"], text_batches=data["text"], text_rows=5)
    assert set(both) == {"triplets"} and both["triplets"]["text_rows"] == 5 and both["triplets"]["pairs"] == 6
    family = [{**part, "family": ["math", "code", "math"]} for part in data["pairs"][0]]
    by_family = evaluate_critic(scar, runner, triplet_batches=[tuple(family)])["triplets"]["pair_accuracy_by_family"]
    assert set(by_family) == {"code", "math"} and all(0.0 <= value <= 1.0 for value in by_family.values())

    states = answer_states(runner, scar_activation(scar), data["text"])
    assert states_difference(states, states) == {"max_abs_diff": 0.0, "identical": True}
    shifted = [state + 0.5 for state in states]
    assert states_difference(states, shifted) == {"max_abs_diff": pytest.approx(0.5), "identical": False}
    with pytest.raises(ValueError, match="cannot be compared"):
        states_difference(states, [])
