"""The training stages on the tiny backbone: each trains exactly its parameters, leaves the backbone alone,
and lowers its own objective on a fixed small batch."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from conftest import attach, attach_p3, build_model, logits_of, randomize
from test_training_support import (
    PAD,
    HeadSpy,
    Snapshot,
    SpyRunner,
    cached,
    completion_batch,
    flat_rows,
    names_of,
    text_batch,
    toy_encode,
    triplet_pair,
)

from scar_moe.data import generate_brake_examples, generate_traces
from scar_moe.losses import counterfactual_margin_loss, ortho_loss
from scar_moe.training import (
    FALSIFIER_PARAMETERS,
    JOINT_LM_PARAMETERS,
    RELAY_PARAMETERS,
    SECOND_OPINION,
    BrakeFeatures,
    CachedTrunkRunner,
    FullRunner,
    TrainLog,
    anchor_loss,
    apply_thresholds,
    base_entropy,
    brake_batches,
    cache_trunk,
    calibrate_tau_loop,
    calibrate_thresholds,
    clash_scores,
    collect_brake_features,
    decision_mask,
    evaluate_brake,
    evaluate_exit_probe,
    evaluate_falsifier,
    evaluate_gate,
    evaluate_lm,
    exit_probe_outputs,
    falsifier_objective,
    gate_outputs,
    prediction_mask,
    pretrain_exit_probe,
    pretrain_gate,
    relay_objective,
    sequence_clash,
    teacher_targets,
    text_clash,
    token_entropy,
    trace_batches,
    train_brake,
    train_domain_organ,
    train_falsifier,
    train_joint,
    train_relay_distill,
    train_relay_lm,
    zero_shot_preset,
    zone_end_state,
)
from scar_moe.training import relay_training
from scar_moe.training.common import tensor_quantile


# ---------------------------------------------------------------------------------------------- gate pre-training
def domain_batches(model, seeds, rows=5, length=10, per_domain=6):
    """Trunk-cached batches whose tokens identify the domain and whose "entropy" is linear in the trunk state.

    Domain `c` only uses its own `per_domain` token ids, and the synthetic entropy is a fixed linear read-out of the
    stream-mean state at `l_start`, i.e. of exactly what the gate reads: both targets are recoverable.
    """
    readout = torch.randn(64, generator=torch.Generator().manual_seed(0))
    batches = []
    for seed in seeds:
        domain = torch.arange(rows) % 5
        offsets = torch.randint(0, per_domain, (rows, length), generator=torch.Generator().manual_seed(seed))
        ids = 3 + domain[:, None] * per_domain + offsets
        batches.append({"input_ids": ids, "attention_mask": torch.ones_like(ids), "domain": domain})
    batches = cache_trunk(model, batches)
    for batch in batches:
        state = batch["trunk"].hidden.unflatten(-1, (4, 64)).mean(dim=-2)
        batch["entropy"] = (state @ readout) / state.norm(dim=-1)
    return batches


def test_gate_pretraining_learns_recoverable_targets_without_running_the_relay(model):
    scar = attach(model)
    train, held = domain_batches(model, range(6)), domain_batches(model, range(100, 102))
    runner = SpyRunner(model)
    before = Snapshot(scar, model)
    log = TrainLog()
    metrics = pretrain_gate(scar, runner, train, quantile=0.5, steps=30, lr=1e-2, eval_batches=held, log=log)

    assert metrics["auc"] > 0.9 and metrics["precision"] > 0.75 and metrics["recall"] > 0.75  # chance: 0.5
    assert 0.3 < metrics["gated_fraction"] < 0.7 and metrics["mode_accuracy"] > 0.8  # chance: 0.2
    assert metrics["heldout"] and metrics["eval_tokens"] == 100 and metrics["train_tokens"] == 300
    assert metrics["steps"] == 30 and metrics["bce_first"] > 0.6  # starts at the entropy of the base rate
    assert metrics["bce_tail"] < 0.5 * metrics["bce_first"] and metrics["loss_tail"] < 0.5 * metrics["loss_first"]
    assert len(log.records("gate")) == 30 and log.records("gate/summary")[0]["auc"] == metrics["auc"]

    assert runner.calls == []  # both heads read the cached state: no layer ran, let alone the relay
    changed = before.changed(scar)
    assert changed == {name for name in before.parameters if name.startswith(("gate.", "mode_classifier."))}
    assert before.changed_groups(scar) == {"gate", "masks"}  # of `masks`, only the mode classifier (asserted above)
    before.assert_hygiene(scar, model)

    entropies = torch.cat([batch["entropy"].flatten() for batch in train])
    record = scar.config.calibration["gate"]
    assert metrics["entropy_threshold"] == record["entropy_threshold"] == tensor_quantile(entropies, 0.5)
    assert record["quantile"] == 0.5 and record["tokens"] == 300 and 0.45 < record["positive_rate"] <= 0.5
    again = evaluate_gate(scar, runner, held, metrics["entropy_threshold"])
    assert again["auc"] == metrics["auc"] and again["mode_accuracy"] == metrics["mode_accuracy"]


def test_gate_heads_read_the_cached_state_or_the_zone_with_identical_results(model):
    scar = attach(model)
    randomize(scar, gates=True)
    plain = [{**text_batch(3, 10, seed=seed, padded=True), "domain": torch.tensor([seed, 4, 1])} for seed in range(3)]
    stored = cached(model, plain)
    spy = SpyRunner(model)
    for raw, item in zip(plain, stored):
        direct = gate_outputs(scar, spy, item)
        assert spy.calls == []  # served from the cached state
        through_zone = gate_outputs(scar, spy, raw)
        call = spy.calls.pop()
        assert not call["logits"] and call["rows"] == []  # layers l_start..l_end only, and the relay stays off
        assert all(torch.equal(a, b) for a, b in zip(direct, through_zone))
        with scar.session("strict_causal"):
            FullRunner(model)(raw)
        published = scar.last_outputs  # exactly what the adapter publishes in an ordinary forward
        assert torch.equal(direct[0], published.u0_all) and torch.equal(direct[1], published.mode_logits)
        assert torch.equal(direct[2], raw["attention_mask"].bool()) and not direct[0].requires_grad
    assert gate_outputs(scar, spy, stored[0], grad=True)[0].requires_grad
    below = cache_trunk(model, plain[:1], 2)[0]  # a state cut below the zone is not what the heads read ...
    lower = SpyRunner(model, 2)
    assert torch.equal(gate_outputs(scar, lower, below)[0], gate_outputs(scar, spy, stored[0])[0])
    assert len(lower.calls) == 1  # ... so the zone start is reached through the layers in between

    state = {name: value.clone() for name, value in scar.state_dict().items()}
    results = []
    for batches in (stored, plain):  # training on either path is the same computation
        scar.load_state_dict(state)
        metrics = pretrain_gate(scar, spy, batches, quantile=0.6, steps=5, lr=1e-2, holdout=0.34)
        results.append((metrics, {name: value.clone() for name, value in scar.state_dict().items()}))
    (first, trained), (second, again) = results
    assert all(torch.equal(value, again[name]) for name, value in trained.items())
    assert {key: value for key, value in first.items() if key != "seconds"} == {
        key: value for key, value in second.items() if key != "seconds"
    }
    assert first["heldout"] and first["mode_accuracy"] is not None


def test_gate_targets_come_from_the_base_model_when_nothing_is_cached(model):
    batches = [text_batch(3, 10, seed=seed, padded=True) for seed in range(4)]
    scar = attach(model)
    randomize(scar, gates=True)  # an adapter that changes the logits: the targets must still be the base model's
    full = FullRunner(model)
    with scar.session("off"):
        expected = [token_entropy(full(batch)) for batch in batches]
    with scar.session("strict_causal"), HeadSpy(model) as spy:
        assert torch.allclose(base_entropy(scar, full, batches[0], chunk=8), expected[0], atol=1e-5)
    assert max(spy.rows) <= 8  # the LM head is applied chunk by chunk: no (B*T, V) logits
    assert torch.equal(base_entropy(scar, full, {**batches[0], "entropy": expected[1]}), expected[1])  # cached wins

    before = Snapshot(scar, model)
    metrics = pretrain_gate(scar, full, batches, quantile=0.75, steps=3, lr=1e-3, holdout=0.25, init_bias=False)
    assert metrics["heldout"] and metrics["mode_accuracy"] is None
    assert metrics["train_tokens"] + metrics["eval_tokens"] == sum(int(b["attention_mask"].sum()) for b in batches)
    pools = [e[b["attention_mask"].bool()] for e, b in zip(expected, batches)]
    # One of the four batches is held out: the threshold is the quantile of the base entropies of the other three.
    candidates = [tensor_quantile(torch.cat(pools[:skip] + pools[skip + 1 :]), 0.75) for skip in range(4)]
    assert any(metrics["entropy_threshold"] == pytest.approx(value, rel=1e-6) for value in candidates)
    assert 0.2 < metrics["positive_rate"] < 0.3  # a quarter of the non-padding training tokens are positives
    assert before.changed(scar) == {name for name in before.parameters if name.startswith("gate.")}  # no domain labels
    before.assert_hygiene(scar, model)

    single = pretrain_gate(scar, full, batches[:1], steps=1, lr=1e-3)
    assert not single["heldout"] and single["eval_tokens"] == single["train_tokens"]  # nothing to hold out
    with pytest.raises(ValueError, match="at least one batch"):
        pretrain_gate(scar, full, [], steps=1)


def zone_batches(model, scar, seeds, rows=5, length=10):
    """Trunk-cached batches whose "entropy" is a linear read-out of the base model's state leaving the relay zone."""
    readout = torch.randn(64, generator=torch.Generator().manual_seed(1))
    batches = cache_trunk(model, [text_batch(rows, length, seed=seed) for seed in seeds])
    runner = CachedTrunkRunner(model)
    for batch in batches:
        with scar.session("off"):
            state = runner(batch, zone_only=True).unflatten(-1, (4, 64)).mean(dim=-2)
        batch["entropy"] = (state @ readout) / state.norm(dim=-1)
    return batches


def test_exit_probe_pretraining_learns_a_target_recoverable_at_the_zone_end(model):
    scar = attach(model)
    randomize(scar, gates=True)  # an adapter that acts: the probe must still be fitted on the base model's states
    train, held = zone_batches(model, scar, range(6)), zone_batches(model, scar, range(100, 102))
    runner = SpyRunner(model)
    before = Snapshot(scar, model)
    log = TrainLog()
    metrics = pretrain_exit_probe(scar, runner, train, quantile=0.5, steps=40, lr=1e-2, eval_batches=held, log=log)

    assert metrics["auc"] > 0.85 and metrics["precision"] > 0.7 and metrics["recall"] > 0.7  # chance: 0.5
    assert 0.3 < metrics["uncertain_fraction"] < 0.7 and "mode_accuracy" not in metrics
    assert metrics["heldout"] and metrics["eval_tokens"] == 100 and metrics["train_tokens"] == 300
    assert metrics["bce_first"] > 0.6 and metrics["bce_tail"] < 0.6 * metrics["bce_first"] and metrics["steps"] == 40
    assert len(log.records("exit_probe")) == 40 and log.records("exit_probe/summary")[0]["auc"] == metrics["auc"]
    assert before.changed(scar) == {name for name in before.parameters if name.startswith("exit_probe.")}
    before.assert_hygiene(scar, model)

    # One zone-only forward per batch in mode `off` (the adapter publishes nothing); training itself runs no layer.
    assert len(runner.calls) == 6 + 2 and all(not call["logits"] and call["rows"] is None for call in runner.calls)
    assert not any(call["grad"] for call in runner.calls)
    record = scar.config.calibration["exit_probe"]
    entropies = torch.cat([batch["entropy"].flatten() for batch in train])
    assert metrics["entropy_threshold"] == record["entropy_threshold"] == tensor_quantile(entropies, 0.5)
    again = evaluate_exit_probe(scar, runner, held, metrics["entropy_threshold"])
    assert again["auc"] == metrics["auc"] and again["uncertain_fraction"] == metrics["uncertain_fraction"]

    with scar.session("off"):
        state = CachedTrunkRunner(model)(held[0], zone_only=True)
    with scar.session("auto", force_relay_mask=True):  # whatever session is active, the features are the base model's
        assert torch.equal(zone_end_state(scar, runner, held[0]), state)
        u, logits, valid = exit_probe_outputs(scar, runner, held[0])
    assert logits is None and bool(valid.all()) and torch.equal(u, scar.exit_probe(state.flatten(0, 1)).view(5, 10))
    marker = torch.zeros_like(state)
    assert zone_end_state(scar, runner, {**held[0], "zone_end": marker}) is marker  # pre-computed features are used
    assert exit_probe_outputs(scar, runner, held[0], grad=True)[0].requires_grad


def test_both_probes_share_the_entropy_target(model):
    scar = attach(model)
    batches = cached(model, [text_batch(3, 10, seed=seed, padded=True) for seed in range(4)])
    runner = CachedTrunkRunner(model)
    gate = pretrain_gate(scar, runner, batches, quantile=0.7, steps=2, lr=1e-3, holdout=0.25)
    probe = pretrain_exit_probe(scar, runner, batches, quantile=0.2, steps=2, lr=1e-3, holdout=0.25)
    assert probe["entropy_threshold"] == gate["entropy_threshold"]  # the gate's recorded threshold wins the quantile
    assert probe["positive_rate"] == pytest.approx(gate["positive_rate"])
    assert set(scar.config.calibration) == {"gate", "exit_probe"}
    explicit = pretrain_exit_probe(scar, runner, batches, steps=1, lr=1e-3, entropy_threshold=1.5)
    assert explicit["entropy_threshold"] == 1.5
    del scar.config.calibration["gate"]
    alone = pretrain_exit_probe(scar, runner, batches, quantile=0.2, steps=1, lr=1e-3, holdout=0.25)
    assert alone["entropy_threshold"] < gate["entropy_threshold"] and alone["positive_rate"] > 0.7
    with pytest.raises(ValueError, match="at least one batch"):
        pretrain_exit_probe(scar, runner, [], steps=1)


def test_tau_loop_is_calibrated_to_a_compute_budget(model):
    scar = attach(model)
    train = domain_batches(model, range(4))
    runner = CachedTrunkRunner(model)
    pretrain_gate(scar, runner, train, steps=12, lr=1e-2, eval_batches=train[:1])
    before = Snapshot(scar, model)
    for target in (0.25, 0.6):
        result = calibrate_tau_loop(scar, runner, train, target)
        assert result["tokens"] == 200 and result["gated_fraction"] == pytest.approx(target, abs=0.005)
        assert scar.config.tau_loop == result["tau_loop"]
        assert scar.config.calibration["tau_loop"]["target_fraction"] == target
        usage = evaluate_lm(runner, scar, train)  # what the adapter really gates in auto mode
        assert usage["gated_fraction"] == pytest.approx(target, abs=0.005)
    assert result["previous_tau_loop"] != result["tau_loop"]
    assert calibrate_tau_loop(scar, runner, train, 0.0)["gated_fraction"] == 0.0
    assert evaluate_lm(runner, scar, train)["gated_fraction"] == 0.0
    assert calibrate_tau_loop(scar, runner, train, 1.0)["tau_loop"] == 0.0
    assert evaluate_lm(runner, scar, train)["gated_fraction"] == 1.0
    assert before.changed(scar) == set()  # a threshold, not a parameter
    before.assert_hygiene(scar, model)
    with pytest.raises(ValueError, match="target_fraction"):
        calibrate_tau_loop(scar, runner, train, 1.5)


# ---------------------------------------------------------------------------------------------- organ training: falsifier
def test_falsifier_training_ranks_and_anchors_the_clash_scores(model):
    scar = attach(model)
    train, text = cached(model, [triplet_pair(seed=1)]), cached(model, [text_batch(3, 12, seed=5)])
    runner = SpyRunner(model)
    base = logits_of(model, train[0].positive["input_ids"])
    before = Snapshot(scar, model)
    log = TrainLog()
    metrics = train_falsifier(
        scar, runner, train, steps=16, margin=0.2, lr=2e-3, text_batches=text, text_rows=12,
        eval_batches=train, eval_text_batches=text, log=log,
    )

    assert metrics["margin_loss_first"] > 0.15 and metrics["margin_loss_tail"] < 0.02  # hinge at margin 0.2
    assert metrics["anchor_first"] > 0.4 and metrics["anchor_tail"] < 0.05  # three hinges of about 0.15 each
    assert metrics["loss_tail"] < 0.1 * metrics["loss_first"] and metrics["steps"] == 16
    assert len(log.records("falsifier")) == 16
    assert {"margin_loss", "anchor", "ortho", "d_pos", "d_neg", "d_text"} <= set(log.records("falsifier")[0])
    # Before: every score sits in the unresolved band. After: ranked, and on the right side of both thresholds.
    assert metrics["pos_below_safe_before"] == 0.0 and metrics["neg_above_danger_before"] == 0.0
    assert metrics["text_below_safe_before"] == 0.0 and metrics["heldout"] and metrics["text_heldout"]
    assert metrics["auc"] == 1.0 and metrics["pair_accuracy"] == 1.0 and metrics["pairs"] == 3
    assert metrics["d_pos"] < scar.config.tau_safe and metrics["d_neg"] > scar.config.tau_danger
    assert metrics["pos_below_safe"] == 1.0 and metrics["neg_above_danger"] == 1.0
    assert metrics["text_rows"] == 12 and metrics["text_below_safe"] > 0.8 and metrics["text_above_danger"] == 0.0

    # Only what D_clash is read through moved: not the commit gain, not the verdict's write maps.
    assert before.changed(scar) <= names_of(scar, *FALSIFIER_PARAMETERS)
    assert {"verdict.P", "verdict.Q"} <= before.changed(scar)
    assert before.changed_groups(scar) == {"falsifier", "verdict"}
    assert scar.rho.item() == 0.0
    with scar.session("auto", force_relay_mask=True):  # the commit gate is closed: the model itself has not moved
        assert torch.equal(logits_of(model, train[0].positive["input_ids"]), base)
    before.assert_hygiene(scar, model)

    spans = [flat_rows(batch["completion_mask"]) for batch in (train[0].positive, train[0].negative)]
    training_calls = [call for call in runner.calls if call["grad"]]
    assert len(training_calls) == 3 * 16 and all(not call["logits"] for call in runner.calls)  # zone only, no LM head
    assert [call["rows"] for call in training_calls[:2]] == spans  # relay forced on exactly the completion tokens
    drawn = [call["rows"] for call in training_calls[2::3]]  # then on 12 random tokens of the text batch
    assert all(len(rows) == 12 for rows in drawn) and len({tuple(rows) for rows in drawn}) > 8
    assert all(call["trainable"] == names_of(scar, *FALSIFIER_PARAMETERS) for call in training_calls)


def test_anchors_are_hinges_on_the_verdict_thresholds(model):
    scar = attach(model)
    assert (scar.config.tau_safe, scar.config.tau_danger) == (0.35, 0.65)
    d_pos = torch.tensor([0.1, 0.5], requires_grad=True)
    d_neg = torch.tensor([0.9, 0.6], requires_grad=True)
    d_text = torch.tensor([0.2, 0.3, 0.7, 0.4], requires_grad=True)
    loss = anchor_loss(scar, d_pos, d_neg, d_text)
    # low = 0.30, high = 0.70: mean(0, 0.2) + mean(0, 0.1) + mean(0, 0, 0.4, 0.1)
    assert loss.item() == pytest.approx(0.1 + 0.05 + 0.125)
    loss.backward()
    assert d_pos.grad.tolist() == [0.0, 0.5] and d_neg.grad.tolist() == [0.0, -0.5]  # only the violators are pushed
    assert d_text.grad.tolist() == [0.0, 0.0, 0.25, 0.25]
    assert anchor_loss(scar, d_pos, d_neg).item() == pytest.approx(0.15)  # the text anchor is optional
    assert anchor_loss(scar, d_pos, d_neg, slack=0.0).item() == pytest.approx(0.075 + 0.025)
    satisfied = anchor_loss(scar, torch.tensor([0.1]), torch.tensor([0.9]), torch.tensor([0.25]))
    assert satisfied.item() == 0.0
    scar.config.tau_safe, scar.config.tau_danger = 0.05, 0.95  # the anchors follow the thresholds of the config
    assert anchor_loss(scar, torch.tensor([0.1]), torch.tensor([0.9])).item() == pytest.approx(0.1 + 0.1)
    empty = anchor_loss(scar, d_pos[:0], d_neg[:0], d_text[:0])
    assert empty.item() == 0.0 and empty.requires_grad  # nothing relayed: a zero that still back-propagates


def test_falsifier_objective_without_anchors_is_the_specification_loss(model):
    scar = attach(model)
    pair, text = cached(model, [triplet_pair(seed=1)])[0], cached(model, [text_batch(3, 12, seed=5)])
    runner = SpyRunner(model)
    scar.train()
    relative = falsifier_objective(scar, runner, lambda_anchor=0.0, lambda_cf=2.0, lambda_ortho=0.5, text_batches=text)
    loss, parts = relative(pair)
    assert len(runner.calls) == 2  # no anchor, so no forward on the text either
    assert set(parts) == {"margin_loss", "d_pos", "d_neg", "ortho"}
    d_pos, d_neg = (sequence_clash(scar, runner, batch, grad=True)[0] for batch in pair)
    expected = 2.0 * counterfactual_margin_loss(d_pos, d_neg, 0.2) + 0.5 * ortho_loss(scar)
    assert loss.item() == pytest.approx(expected.item(), rel=1e-6) and loss.requires_grad

    runner.calls.clear()
    anchored = falsifier_objective(scar, runner, lambda_ortho=0.0, text_batches=text, text_rows=7, seed=3)
    loss, parts = anchored(pair)
    assert len(runner.calls) == 3 and len(runner.calls[2]["rows"]) == 7 and "ortho" not in parts
    d_text = clash_scores(scar.last_outputs)  # the text forward was the last one
    by_hand = counterfactual_margin_loss(d_pos, d_neg, 0.2) + anchor_loss(scar, d_pos, d_neg, d_text)
    assert loss.item() == pytest.approx(by_hand.item(), rel=1e-6)
    assert parts["anchor"].item() == pytest.approx(anchor_loss(scar, d_pos, d_neg, d_text).item(), rel=1e-6)
    assert parts["d_text"].item() == pytest.approx(d_text.mean().item())
    rows = [anchored(pair) and runner.calls[-1]["rows"] for _ in range(3)]
    assert len({tuple(found) for found in rows}) == 3  # fresh text tokens on every call

    scar.eval()
    scores = text_clash(scar, runner, text[0], 5, generator=torch.Generator().manual_seed(0))
    assert scores.shape == (5,) and not scores.requires_grad and bool(((scores >= 0) & (scores <= 1)).all())
    report = evaluate_falsifier(scar, runner, [pair], text_batches=text, text_rows=9)
    assert report["text_rows"] == 9 and report["pairs"] == 3 and 0.0 <= report["text_below_safe"] <= 1.0
    assert "text_rows" not in evaluate_falsifier(scar, runner, [pair])


def test_sequence_clash_is_a_per_sequence_mean_over_the_completion(model):
    scar = attach(model)
    randomize(scar, gates=True)
    batch = completion_batch(3, 12, prompt=5, seed=3)
    batch["attention_mask"][2, 9:] = 0  # padding inside the completion span is never relayed
    runner = SpyRunner(model)
    score, tokens = sequence_clash(scar, runner, batch)
    assert tokens.tolist() == [7.0, 7.0, 4.0] and score.shape == (3,) and bool(((score >= 0) & (score <= 1)).all())
    assert not runner.calls[-1]["logits"]  # the forward ended with the relay zone
    outputs = scar.last_outputs
    assert torch.allclose(score, outputs.to_dense(outputs.final_d_clash()).sum(-1) / tokens)  # what the verdict saw
    assert torch.equal(clash_scores(outputs), outputs.final_d_clash())

    # With every cycle run and the last one read, the score no longer depends on the thresholds.
    last, _ = sequence_clash(scar, runner, batch, cycle="last", soft=True)
    outputs = scar.last_outputs
    assert bool((outputs.cycles == scar.config.t_max).all())
    assert torch.allclose(last, outputs.to_dense(outputs.d_clash[-1]).sum(-1) / tokens)
    scar.config.tau_safe, scar.config.tau_danger = 0.0, 1.0
    assert torch.equal(sequence_clash(scar, runner, batch, cycle="last", soft=True)[0], last)
    with pytest.raises(ValueError, match="cycle"):
        sequence_clash(scar, runner, batch, cycle="first")
    window = decision_mask(batch, 2)  # any other span can be scored through `mask`
    assert sequence_clash(scar, runner, batch, mask=window)[1].tolist() == [2.0, 2.0, 2.0]
    assert runner.calls[-1]["rows"] == flat_rows(window)

    scar.train()
    metrics = train_falsifier(scar, runner, [triplet_pair(seed=3)], steps=3, lr=1e-3, relay_rows=4, holdout=0.0)
    relayed = [len(call["rows"]) for call in runner.calls if call["grad"]]
    assert relayed == [4] * 6 and scar.config.relay_max_rows is None  # the memory valve of the stage, then restored
    assert metrics["steps"] + metrics["skipped"] == 3  # sequences left without a relayed row are dropped
    assert not metrics["heldout"] and metrics["text_heldout"] is None and "text_rows" not in metrics


# ---------------------------------------------------------------------------------------------- organ training: domain organ
def test_domain_organ_training_lowers_the_loss_and_stays_isolated(model):
    scar = attach(model)
    batch = text_batch(3, 12, seed=1)
    runner = FullRunner(model)
    base = runner(batch)
    before = Snapshot(scar, model)
    with HeadSpy(model) as spy:
        metrics = train_domain_organ(
            scar, runner, "coder", "code", [batch], steps=16, lr=5e-3, eval_batches=[batch], experts_per_layer=3,
            loss_rows=20,
        )
    assert spy.rows.count(20) == 2 * 16 and max(spy.rows) == 33  # 20 sampled rows per step; evaluation: all 33
    assert metrics["ce_before"] == metrics["base_ce"]  # a freshly mounted organ is the identity
    assert metrics["ce_after"] < metrics["ce_before"] - 0.05 and metrics["loss_tail"] < metrics["loss_first"] - 0.03
    assert metrics["isolated"] is True and metrics["isolation_domain"] == "logic" and metrics["organ"] == "coder"
    assert before.changed_groups(scar) == {"organ:coder"}
    assert all(name.startswith("organs.coder.") for name in before.changed(scar))
    assert scar.organs["coder"].spec.experts_per_layer == 3
    before.assert_hygiene(scar, model)
    for mode, same in (("core=logic", True), ("core=chat", True), ("core=code", False)):
        with scar.session(mode):
            assert torch.equal(runner(batch), base) == same, mode  # exact isolation outside its own domain

    organ = scar.organs["coder"]
    more = train_domain_organ(scar, runner, "coder", "code", [batch], steps=2, lr=5e-3, eval_batches=[batch])
    assert more["isolated"] is True and more["ce_before"] == pytest.approx(metrics["ce_after"], abs=1e-6)
    assert scar.organs["coder"] is not organ  # re-mounted from a temporary file for the isolation reference
    assert [spec.name for spec in scar.config.organs] == ["coder"]
    with pytest.raises(ValueError, match="mounted for domain 'code'"):
        train_domain_organ(scar, runner, "coder", "chat", [batch], steps=1)
    with pytest.raises(ValueError, match="unknown domain"):
        train_domain_organ(scar, runner, "poet", "poetry", [batch], steps=1)


# ---------------------------------------------------------------------------------------------- relay alignment
def test_relay_lm_training_lowers_the_loss_through_the_write_paths_and_gates(model):
    scar = attach(model)
    batches = cached(model, [text_batch(3, 12, seed=1)])
    runner = SpyRunner(model)
    before = Snapshot(scar, model)
    log = TrainLog()
    with HeadSpy(model) as spy:
        metrics = train_relay_lm(
            scar, runner, batches, steps=24, lr=2e-2, lrs={"commit": 1e-1}, explore_prob=0.0, force_relay=True,
            loss_rows=20, log=log,
        )
    assert set(spy.rows) == {20}  # 20 of the 33 labelled positions per step, forward and backward
    series = log.series("relay", "ce")
    assert len(series) == 24 and metrics["ce_first"] == series[0]
    assert metrics["ce_tail"] < metrics["ce_first"] - 0.05 and sum(series[-6:]) < sum(series[:6])
    assert metrics["loss_tail"] < metrics["loss_first"] and metrics["relay_fraction"] == 1.0
    assert metrics["rho"] == scar.rho.item() != 0.0

    # The commit gain, the bridge, the refine / feedback maps and the gates moved; the clash projections did not.
    changed = before.changed(scar)
    assert changed <= names_of(scar, *RELAY_PARAMETERS) and not changed & {"verdict.P", "verdict.Q"}
    assert {"rho", "bridge.U", "verdict.refine.up", "verdict.feedback.up", "gate.proj"} <= changed
    assert before.changed_groups(scar) == {"commit", "bridge", "gate", "verdict"}
    assert scar.config.explore_prob == 0.05 and scar.config.relay_max_rows is None
    before.assert_hygiene(scar, model)
    assert all(call["logits"] and call["grad"] and call["training"] for call in runner.calls)
    assert all(call["rows"] == list(range(36)) for call in runner.calls)
    assert all(call["trainable"] == names_of(scar, *RELAY_PARAMETERS) for call in runner.calls)

    paired = evaluate_lm(runner, scar, batches, force_relay_mask=True)  # inference behaviour, token by token
    assert paired["delta"] < -0.05 and paired["z"] < -3.0 and paired["adapter_ce"] < paired["base_ce"]


def test_relay_training_starts_from_the_given_gain_and_respects_the_memory_caps(model, monkeypatch):
    scar = attach(model)
    batches = cached(model, [text_batch(3, 12, seed=1)])
    runner = SpyRunner(model)
    metrics = train_relay_lm(scar, runner, batches, steps=1, lr=1e-3, rho_init=0.25, explore_prob=1.0, relay_rows=10)
    # Adam's first step moves a scalar by its learning rate: the commit gain learns 20 times faster than `lr`.
    assert abs(scar.rho.item() - 0.25) == pytest.approx(20 * 1e-3, rel=1e-3)
    assert len(runner.calls[0]["rows"]) == 10 and metrics["relay_fraction"] == pytest.approx(10 / 36)
    slow = train_relay_lm(scar, runner, batches, steps=1, lr=1e-3, lrs={"commit": 1e-4}, rho_init=0.25)
    assert abs(slow["rho"] - 0.25) == pytest.approx(1e-4, rel=1e-2)

    seen = []
    original = relay_training.sample_rows

    def spy(rows, limit, generator=None, first=None):
        seen.append((limit, None if first is None else first.tolist()))
        return original(rows, limit, generator, first)

    monkeypatch.setattr(relay_training, "sample_rows", spy)
    scar.train()
    with torch.no_grad():
        scar.rho.fill_(0.25)
    half = torch.zeros(3, 12, dtype=torch.bool)
    half[:, ::2] = True
    for relayed_first, expected in ((False, None), (True, flat_rows(half))):
        objective = relay_objective(scar, runner, loss_rows=8, relayed_first=relayed_first)
        with scar.session("auto", force_relay_mask=half):  # the session of the objective itself is nested inside
            loss, parts = objective(batches[0])
        assert loss.requires_grad and set(parts) == {"ce", "mean_u", "relay_fraction", "rho", "budget"}
    assert [first for _, first in seen[-2:]] == [None, runner.calls[-1]["rows"]] and seen[-1][0] == 8
    plain = relay_objective(scar, runner, mu_budget=0.0)(batches[0])[1]
    assert "budget" not in plain  # no budget term, e.g. in the joint phase where the gates are frozen


def test_relay_budget_pulls_the_gate_down_even_when_nothing_is_relayed(model):
    scar = attach(model)
    batches = cached(model, [text_batch(3, 12, seed=1)])
    runner = SpyRunner(model)
    before = Snapshot(scar, model)
    metrics = train_relay_lm(
        scar, runner, batches, steps=8, groups=("gate",), budget=0.0, mu_budget=5.0, lr=2e-2, explore_prob=0.0
    )
    assert all(call["rows"] == [] for call in runner.calls) and metrics["relay_fraction"] == 0.0  # u ~ 0.05 < tau_loop
    assert metrics["steps"] == 8 and metrics["loss_tail"] < metrics["loss_first"]  # only the budget term has a gradient
    assert metrics["mean_u"] < 0.045 and metrics["ce_tail"] == metrics["ce_first"]
    assert before.changed_groups(scar) == {"gate"} and scar.rho.item() == 0.0
    explored = train_relay_lm(scar, runner, batches, steps=2, lr=1e-3, explore_prob=1.0)
    assert explored["relay_fraction"] == 1.0 and scar.config.explore_prob == 0.05  # exploration relays the tokens
    with pytest.raises(KeyError, match="neither parameter groups"):
        train_relay_lm(scar, runner, batches, steps=1, groups=("commit", "relay"))


def test_joint_training_alternates_the_two_objectives_and_both_improve(model):
    scar = attach(model)
    text, pairs = cached(model, [text_batch(3, 12, seed=5)]), cached(model, [triplet_pair(seed=1)])
    runner = SpyRunner(model)
    before = Snapshot(scar, model)
    log = TrainLog()
    metrics = train_joint(
        scar, runner, text, pairs, steps=16, lr=5e-3, falsifier_lr=2e-3, text_rows=12, force_relay=True,
        loss_rows=20, eval_lm_batches=text, eval_triplet_batches=pairs, log=log,
    )

    # Sub-step (a): language-model loss through the write paths; sub-step (b): margin + anchors on the falsifier.
    lm_names, falsifier_names = names_of(scar, *JOINT_LM_PARAMETERS), names_of(scar, *FALSIFIER_PARAMETERS)
    assert not lm_names & falsifier_names
    training_calls = [call for call in runner.calls if call["grad"]]
    assert len(training_calls) == 16 * 4
    for step in range(16):
        lm_call, positive, negative, anchor = training_calls[4 * step : 4 * step + 4]
        assert lm_call["logits"] and lm_call["trainable"] == lm_names and lm_call["rows"] == list(range(36))
        for call in (positive, negative, anchor):
            assert not call["logits"] and call["trainable"] == falsifier_names  # zone only, its own parameters
        assert positive["rows"] == flat_rows(pairs[0].positive["completion_mask"]) and len(anchor["rows"]) == 12

    lm, clash = metrics["lm"], metrics["falsifier"]
    assert lm["steps"] == clash["steps"] == 16 and lm["skipped"] == clash["skipped"] == 0
    series = log.series("joint/lm", "ce")
    assert lm["ce_first"] == series[0] and lm["ce_tail"] < lm["ce_first"] - 0.1 and sum(series[-4:]) < sum(series[:4])
    assert clash["loss_tail"] < 0.3 * clash["loss_first"] and clash["margin_loss_tail"] < 0.05
    assert clash["anchor_tail"] < 0.5 * clash["anchor_first"]
    assert log.stages() == ["joint/lm", "joint/falsifier", "joint/summary"]
    assert len(log.records("joint/lm")) == len(log.records("joint/falsifier")) == 16

    # Both objectives hold at the end, which neither stage achieves for the other when run alone.
    assert clash["eval_before"]["pos_below_safe"] == 0.0 and clash["eval_before"]["text_below_safe"] == 0.0
    assert clash["eval"]["auc"] == 1.0 and clash["eval"]["pos_below_safe"] == 1.0
    assert clash["eval"]["neg_above_danger"] == 1.0 and clash["eval"]["text_below_safe"] > 0.5
    assert clash["eval"]["text_above_danger"] == 0.0  # ordinary text is not braked
    assert lm["eval_before"]["delta"] == 0.0 and metrics["rho"] == scar.rho.item() > 0.0
    forced = evaluate_lm(runner, scar, text, force_relay_mask=True)
    assert forced["delta"] < -0.1 and forced["z"] < -3.0
    assert metrics["heldout"] == {"lm": True, "triplets": True}

    changed = before.changed(scar)
    assert changed <= lm_names | falsifier_names and {"rho", "verdict.P", "verdict.refine.up", "bridge.U"} <= changed
    assert not any(name.startswith(("gate.", "exit_probe.", "mode_classifier.", "brake.")) for name in changed)
    assert scar.config.relay_max_rows is None
    before.assert_hygiene(scar, model)


def test_joint_training_options(model):
    scar = attach(model)
    text = cached(model, [text_batch(3, 12, seed=seed) for seed in (5, 6)])
    pairs = cached(model, [triplet_pair(seed=seed) for seed in (1, 2)])
    runner = SpyRunner(model)
    before = Snapshot(scar, model)
    metrics = train_joint(
        scar, runner, text, pairs, steps=1, rho_init=0.25, explore_prob=1.0, relay_rows=9, text_rows=6,
        lm_parameters=("commit",), falsifier_parameters=("verdict.P",), lambda_anchor=0.0, holdout=0.5,
    )
    assert before.changed(scar) == {"rho", "verdict.P"}  # any selection per sub-step
    assert abs(metrics["rho"] - 0.25) == pytest.approx(20 * 5e-4, rel=1e-2)  # one Adam step from the given start
    training_calls = [call for call in runner.calls if call["grad"]]
    assert len(training_calls) == 3 and all(len(call["rows"]) <= 9 for call in training_calls)  # no text anchor
    assert metrics["falsifier"]["anchor_first"] is None and metrics["falsifier"]["anchor_tail"] is None
    assert metrics["heldout"] == {"lm": True, "triplets": True}
    assert metrics["lm"]["eval"]["tokens"] == 33 and metrics["falsifier"]["eval"]["pairs"] == 3  # one batch held out
    before.assert_hygiene(scar, model)
    with pytest.raises(ValueError, match="joint/falsifier: no batches"):
        train_joint(scar, runner, text, [], steps=1)


def test_relay_distillation_against_a_cacheable_teacher(model):
    scar = attach(model)
    full = FullRunner(model)
    batch = trace_batches(generate_traces(6, seed=0), toy_encode, 3, 24, PAD, teacher_max_len=96)[1]
    teacher = batch["teacher"]
    answers = int(prediction_mask(batch).sum())
    assert answers == int(prediction_mask(teacher).sum()) == 10

    targets = teacher_targets(scar, full, teacher, k=16, temperature=2.0)
    assert tuple(targets["ids"].shape) == tuple(targets["logp"].shape) == (answers, 16)
    assert targets["temperature"] == 2.0
    rows = prediction_mask(teacher).flatten().nonzero().flatten()
    base_logits = logits_of(model, teacher["input_ids"], attention_mask=teacher["attention_mask"])
    top = F.log_softmax(base_logits.flatten(0, 1)[rows] / 2.0, dim=-1).topk(16)
    assert torch.equal(targets["ids"], top.indices) and torch.allclose(targets["logp"], top.values)
    assert torch.allclose(targets["rest"], 1.0 - top.values.exp().sum(-1), atol=1e-5)
    state = {name: value.clone() for name, value in scar.state_dict().items()}
    randomize(scar, gates=True)
    drifted = teacher_targets(scar, full, teacher, k=16, temperature=2.0)  # the teacher is always the frozen base
    assert torch.equal(drifted["ids"], targets["ids"]) and torch.equal(drifted["logp"], targets["logp"])
    scar.load_state_dict(state)

    def distill(data, steps=10, **kwargs):
        scar.load_state_dict(state)
        return train_relay_distill(
            scar, full, [data], steps=steps, lr=2e-2, lrs={"commit": 1e-1}, explore_prob=0.0, force_relay=True,
            temperature=2.0, top_k=16, **kwargs,
        )

    before = Snapshot(scar, model)
    log = TrainLog()
    metrics = distill(batch, log=log)
    assert metrics["loss_tail"] < metrics["loss_first"] and metrics["kl_first"] > 0.0 and metrics["steps"] == 10
    assert log.records("relay_distill")[0]["loss"] == pytest.approx(metrics["ce_first"] + metrics["kl_first"], rel=1e-5)
    assert before.changed_groups(scar) == {"commit", "bridge", "gate", "verdict"}
    assert not before.changed(scar) & {"verdict.P", "verdict.Q"}
    before.assert_hygiene(scar, model)
    with HeadSpy(model) as spy:  # teacher targets and the loss of a step only ever touch answer rows
        teacher_targets(scar, full, teacher, k=16, temperature=2.0, chunk=4)
        distill(batch, steps=1, loss_rows=6)
    assert max(spy.rows) <= 10 and spy.rows[:3] == [4, 4, 2] and spy.rows.count(6) == 2

    from_cache = distill({**batch, "teacher_targets": targets, "teacher": None})  # the teacher batch is not needed
    assert {key: value for key, value in from_cache.items() if key != "seconds"} == {
        key: value for key, value in metrics.items() if key != "seconds"
    }
    seen = []

    def flat_teacher(data):
        seen.append(data)
        return torch.zeros(3, data["input_ids"].shape[1], 512)

    uniform = distill(batch, teacher_logits_fn=flat_teacher)
    assert len(seen) == 1 and seen[0] is teacher  # the custom teacher reads the question + trace batch
    assert uniform["kl_first"] != metrics["kl_first"]
    assert distill(batch, mu_kl=0.0)["loss_first"] == pytest.approx(metrics["ce_first"], rel=1e-6)

    with pytest.raises(ValueError, match="temperature 2.0, not 1.0"):
        train_relay_distill(scar, full, [{**batch, "teacher_targets": targets}], steps=1, temperature=1.0)
    with pytest.raises(ValueError, match='"teacher_targets" or a "teacher" batch'):
        train_relay_distill(scar, full, [{key: value for key, value in batch.items() if key != "teacher"}], steps=1)
    short = {key: value[:, :-1] for key, value in teacher.items()}  # the teacher lost an answer token
    with pytest.raises(ValueError, match="answer tokens"):
        train_relay_distill(scar, full, [{**batch, "teacher": short}], steps=1)


def test_zero_shot_preset_round_trip(model):
    scar = attach(model)
    batch = text_batch(2, 10)
    runner = FullRunner(model)

    def forced():
        with scar.session("auto", force_relay_mask=True):
            return runner(batch)

    base = forced()
    state = {name: value.clone() for name, value in scar.state_dict().items()}
    previous = zero_shot_preset(scar)
    assert previous == {"rho": 0.0, "penalty": pytest.approx(1.0)}
    assert scar.rho.item() == 0.25 and scar.anti_repeat.gamma.item() == pytest.approx(1.0)
    assert not torch.equal(forced(), base)  # 25% of the relay result is now committed, with no training at all
    assert zero_shot_preset(scar, **previous) == {"rho": 0.25, "penalty": pytest.approx(1.0)}
    assert all(torch.equal(value, state[name]) for name, value in scar.state_dict().items())  # undone bit for bit
    assert torch.equal(forced(), base)

    previous = zero_shot_preset(scar, rho=0.5, penalty=2.5, **SECOND_OPINION)  # the measured probe: one pure cycle
    assert scar.config.t_max == 1 and scar.config.ablate == ["bridge", "falsifier", "hint"]
    assert scar.rho.item() == 0.5 and scar.anti_repeat.gamma.item() == pytest.approx(2.5)
    assert previous == {"rho": 0.0, "penalty": pytest.approx(1.0), "t_max": 2, "ablate": []}
    forced()
    assert bool((scar.last_outputs.cycles == 1).all()) and not bool(scar.last_outputs.d_clash.any())
    zero_shot_preset(scar, **previous)
    assert scar.config.t_max == 2 and scar.config.ablate == []
    assert all(torch.equal(value, state[name]) for name, value in scar.state_dict().items())

    with torch.no_grad():  # arbitrary trained values are restored exactly as well
        scar.rho.fill_(0.1234567)
        scar.anti_repeat.g_rep.fill_(-3.7654321)
    state = {name: value.clone() for name, value in scar.state_dict().items()}
    zero_shot_preset(scar, **zero_shot_preset(scar, rho=0.9, penalty=0.01))
    assert all(torch.equal(value, state[name]) for name, value in scar.state_dict().items())

    for kwargs, match in (
        ({"penalty": 0.0}, "penalty must be positive"),
        ({"t_max": 3}, r"t_max must lie in \[1, 2\]"),
        ({"ablate": ["hint", "brakes"]}, "unknown ablations"),
    ):
        with pytest.raises(ValueError, match=match):
            zero_shot_preset(scar, **kwargs)
    assert scar.config.t_max == 2 and scar.config.ablate == []
    assert all(torch.equal(value, state[name]) for name, value in scar.state_dict().items())  # nothing half-applied


def test_zero_shot_preset_switches_the_second_opinion_on_where_an_adapter_has_none(model):
    """An adapter with the defaults of legacy has a zero bridge and no anti-repeat term: its relay is the
    identity, and a penalty strength alone would change nothing."""
    scar = attach_p3(model)
    batch = text_batch(2, 10)
    runner = FullRunner(model)

    def forced():
        with scar.session("auto", force_relay_mask=True):
            return runner(batch)

    base = forced()
    state = {name: value.clone() for name, value in scar.state_dict().items()}
    previous = zero_shot_preset(scar, rho=1.0, **SECOND_OPINION)
    assert previous == {"rho": 0.0, "penalty": pytest.approx(1.0), "t_max": 2, "ablate": [], "anti_repeat_mode": "off"}
    assert scar.config.anti_repeat_mode == "penalty" and scar.config.t_max == 1
    assert not torch.equal(forced(), base)  # other experts computed the rows, and all of it is committed
    undone = zero_shot_preset(scar, **previous)
    assert undone["anti_repeat_mode"] == "penalty" and scar.config.anti_repeat_mode == "off"
    assert all(torch.equal(value, state[name]) for name, value in scar.state_dict().items())
    assert torch.equal(forced(), base)
    with pytest.raises(ValueError, match=r"t_max must lie in \[1, 2\]"):  # the cycles of a zero bridge are counted too
        zero_shot_preset(scar, t_max=3)
    assert zero_shot_preset(scar, anti_repeat_mode="exclusive")["anti_repeat_mode"] == "off"
    assert scar.config.anti_repeat_mode == "exclusive"
    scar.detach()


def test_stages_run_on_a_bfloat16_backbone_with_float32_adapter_math():
    model = build_model().to(torch.bfloat16)
    scar = attach(model)
    runner = CachedTrunkRunner(model)
    lm = cached(model, [text_batch(3, 12, seed=1), text_batch(3, 12, seed=2, padded=True)])
    assert lm[0]["trunk"].hidden.dtype == torch.bfloat16
    before = Snapshot(scar, model)
    pairs = cached(model, [triplet_pair(seed=1)])
    gate = pretrain_gate(scar, runner, lm, steps=3, lr=1e-2, holdout=0.5)
    probe = pretrain_exit_probe(scar, runner, lm, steps=3, lr=1e-2, holdout=0.5)
    falsifier = train_falsifier(scar, runner, pairs, steps=6, lr=2e-3, text_batches=lm[:1], text_rows=12)
    relay = train_relay_lm(
        scar, runner, lm[:1], steps=6, lr=2e-2, lrs={"commit": 1e-1}, explore_prob=0.0, force_relay=True
    )
    joint = train_joint(
        scar, runner, lm[:1], pairs, steps=4, lr=5e-3, falsifier_lr=2e-3, text_rows=12, force_relay=True
    )
    brake = train_brake(scar, runner, cached(model, [completion_with_labels()]), steps=6, lr=2e-2)
    for metrics in (gate, probe, falsifier, relay, joint["lm"], joint["falsifier"], brake):
        assert math.isfinite(metrics["loss_first"]) and metrics["loss_tail"] < metrics["loss_first"]
    assert before.changed_groups(scar) == {"gate", "falsifier", "verdict", "commit", "bridge", "brake"}
    before.assert_hygiene(scar, model)
    assert all(parameter.dtype == torch.float32 for parameter in scar.parameters())
    assert all(parameter.dtype == torch.bfloat16 for parameter in model.parameters())
    paired = evaluate_lm(runner, scar, lm, force_relay_mask=True)
    assert math.isfinite(paired["adapter_ce"]) and paired["delta"] != 0.0


def completion_with_labels():
    batch = completion_batch(4, 12, prompt=5, seed=4)
    batch["ill_posed"] = torch.tensor([True, False, True, False])
    return batch


# ---------------------------------------------------------------------------------------------- brake calibration
def synthetic_features(well, ill, u_end=None):
    clash = torch.tensor([*well, *ill], dtype=torch.float32)
    label = torch.tensor([False] * len(well) + [True] * len(ill))
    u_end = torch.full_like(clash, 0.1) if u_end is None else torch.tensor(u_end, dtype=torch.float32)
    return BrakeFeatures(label=label, d_clash=clash, u=torch.full_like(clash, 0.1), u_end=u_end)


def brute_force(features, reward, grid, tau_loop=None, safes=None):
    """Best total reward over the grid (`tau_safe` from `safes`, default the grid), straight from the reward table."""
    answer, brake, confident = reward
    best = -float("inf")
    for safe in grid if safes is None else safes:
        for danger in grid:
            if safe > danger:
                continue
            total = 0.0
            for label, clash, u_end in zip(features.label.tolist(), features.d_clash.tolist(), features.u_end.tolist()):
                braked = clash >= danger
                sure = clash < safe and (tau_loop is None or u_end < tau_loop)
                if not label:
                    total += 0.0 if braked else answer
                else:
                    total += brake if braked else (confident if sure else 0.0)
            best = max(best, total)
    return best


def test_threshold_calibration_finds_the_known_optimum():
    separable = synthetic_features(well=[0.1, 0.2, 0.3], ill=[0.7, 0.8, 0.9])
    result = calibrate_thresholds(separable)
    assert result["reward"] == 1.0 and result["total_reward"] == 6.0  # every example earns +1
    assert result["tau_danger"] == 0.5  # centre of the optimal values 0.35 ... 0.65
    assert result["tau_safe"] == 0.5  # as many consensus halts as the reward allows
    assert result["rates"] == {
        "well_answered": 1.0, "well_braked": 0.0, "ill_braked": 1.0, "ill_confident": 0.0, "ill_unresolved": 0.0,
    }
    assert result["baselines"] == {"never_brake": pytest.approx(-0.5), "always_brake": 0.5}
    surface = result["surface"]
    assert len(surface["grid"]) == 21 and surface["max"] == 1.0 and surface["mean_reward"][5][3] is None
    assert surface["mean_reward"][0][10] == 1.0 and surface["optimal_cells"] == sum(
        row.count(1.0) for row in surface["mean_reward"]
    )
    assert surface["min"] == pytest.approx(-0.5)  # tau_safe = tau_danger = 1: all six answered with confidence

    # Overlapping classes: an ill-posed example hides among the well-posed ones (0.25) and vice versa (0.75).
    mixed = synthetic_features(well=[0.1, 0.2, 0.3, 0.35, 0.75], ill=[0.25, 0.6, 0.7, 0.8, 0.9])
    grid = [round(0.05 * step, 2) for step in range(21)]
    result = calibrate_thresholds(mixed)
    assert result["surface"]["grid"] == grid  # the default grid: 0, 0.05, ..., 1
    assert result["total_reward"] == brute_force(mixed, (1.0, 1.0, -2.0), grid) == 8.0
    assert result["tau_danger"] == 0.45  # centre of the optimal values 0.35 ... 0.6: brakes four of five ill-posed
    assert result["tau_safe"] == 0.25  # confident strictly below the hidden ill-posed example
    assert result["rates"]["ill_confident"] == 0.0 and result["rates"]["ill_unresolved"] == pytest.approx(0.2)
    assert result["rates"]["well_braked"] == pytest.approx(0.2) and result["rates"]["ill_braked"] == pytest.approx(0.8)

    generator = torch.Generator().manual_seed(0)
    noisy = synthetic_features(
        well=(0.35 + 0.15 * torch.randn(40, generator=generator)).clamp(0, 1).tolist(),
        ill=(0.6 + 0.15 * torch.randn(40, generator=generator)).clamp(0, 1).tolist(),
        u_end=torch.rand(80, generator=generator).tolist(),
    )
    cases = (((1.0, 1.0, -2.0), None), ((1.0, 2.0, -5.0), None), ((1.0, 1.0, 0.5), None), ((1.0, 1.0, -2.0), 0.5))
    for reward, tau_loop in cases:
        result = calibrate_thresholds(noisy, reward, grid, tau_loop=tau_loop)
        assert result["total_reward"] == pytest.approx(brute_force(noisy, reward, grid, tau_loop))
        assert 0.0 <= result["tau_safe"] <= result["tau_danger"] <= 1.0
    rewarded = calibrate_thresholds(noisy, (1.0, 1.0, 0.5))  # confidence that pays: no unresolved band is left
    assert rewarded["tau_safe"] == rewarded["tau_danger"]
    assert calibrate_thresholds(noisy, tau_loop=0.5)["reward"] >= calibrate_thresholds(noisy)["reward"]

    coarse = calibrate_thresholds(separable, grid=[0.9, 0.1, 0.5])  # any grid, in any order
    assert coarse["surface"]["grid"] == [0.1, 0.5, 0.9] and coarse["tau_danger"] == 0.5 and coarse["reward"] == 1.0
    assert coarse["surface"]["safe_grid"] == [0.1, 0.5, 0.9] and not coarse["tau_safe_held"]

    # A held tau_safe (where the falsifier was anchored): only tau_danger >= tau_safe is searched.
    held = calibrate_thresholds(mixed, tau_safe=0.35)
    assert held["tau_safe"] == 0.35 and held["tau_safe_held"] and held["surface"]["safe_grid"] == [0.35]
    assert held["total_reward"] == brute_force(mixed, (1.0, 1.0, -2.0), grid, safes=[0.35]) == 6.0
    assert held["total_reward"] < 8.0  # the hidden ill-posed example (0.25) is now answered confidently
    assert held["tau_danger"] == 0.45 and len(held["surface"]["mean_reward"]) == 1  # centre of 0.35 ... 0.6
    assert held["surface"]["mean_reward"][0][6] is None and held["surface"]["mean_reward"][0][7] == 0.6
    assert held["rates"]["ill_confident"] == pytest.approx(0.2) and held["rates"]["ill_unresolved"] == 0.0
    for reward, tau_loop in cases:
        pinned = calibrate_thresholds(noisy, reward, grid, tau_loop=tau_loop, tau_safe=0.4)
        assert pinned["total_reward"] == pytest.approx(brute_force(noisy, reward, grid, tau_loop, safes=[0.4]))
        assert pinned["tau_safe"] == 0.4 <= pinned["tau_danger"]
    with pytest.raises(ValueError, match="at or above the held tau_safe"):
        calibrate_thresholds(separable, grid=[0.1, 0.2], tau_safe=0.5)
    with pytest.raises(ValueError, match="no examples"):
        calibrate_thresholds(synthetic_features([], []))


def test_brake_features_thresholds_and_training(model):
    scar = attach(model)
    examples = generate_brake_examples(8, seed=0)
    batches = cached(model, brake_batches(examples, toy_encode, 4, 32, PAD))
    runner = SpyRunner(model)
    before = Snapshot(scar, model)

    # The brake decision is read on the tokens immediately before the answer : 8 of them by default.
    features = collect_brake_features(scar, runner, batches)
    assert len(features) == 8 and features.label.tolist() == [example.label == "ill_posed" for example in examples]
    assert bool(((features.d_clash >= 0) & (features.d_clash <= 1)).all()) and features.u.dtype == torch.float32
    assert set(features.examples()[0]) == {"ill_posed", "d_clash", "u", "u_end"}
    windows = [flat_rows(decision_mask(batch, 8)) for batch in batches]
    assert [call["rows"] for call in runner.calls] == windows and not any(call["logits"] for call in runner.calls)
    for batch in batches:  # prompt tokens only: nothing of the (class-specific) target text has been read
        assert not (decision_mask(batch, 8) & batch["completion_mask"]).any()
    scar.config.tau_safe, scar.config.tau_danger = 0.0, 0.0  # the features do not depend on the current thresholds
    again = collect_brake_features(scar, runner, batches)
    assert torch.equal(again.d_clash, features.d_clash) and torch.equal(again.u_end, features.u_end)
    narrow = collect_brake_features(scar, runner, batches, window=1)  # the last prompt token only
    assert [len(call["rows"]) for call in runner.calls[-2:]] == [4, 4] and len(narrow) == 8
    assert not torch.equal(narrow.d_clash, features.d_clash)
    answers = [flat_rows(prediction_mask(batch)) for batch in batches]
    leaky = collect_brake_features(scar, runner, batches, span="answer")  # the teacher-forced answer span instead
    assert [call["rows"] for call in runner.calls[-2:]] == answers and len(leaky) == 8
    shared = [set(answer) & set(window) for answer, window in zip(answers, windows)]
    assert all(len(rows) == 4 for rows in shared)  # the two spans share the last prompt token of each sequence
    with pytest.raises(ValueError, match="span"):
        collect_brake_features(scar, runner, batches, span="prompt")
    promptless = cached(model, brake_batches(examples, toy_encode, 4, 32, PAD, min_prompt=0))
    with pytest.warns(UserWarning, match="2 brake examples have an empty decision span"):
        assert len(collect_brake_features(scar, runner, promptless)) == 6  # targets that pushed the prompt out

    calibration = calibrate_thresholds(features)
    assert 0.0 <= calibration["auc"] <= 1.0  # how much signal the thresholds were fitted on
    fitted = {"tau_safe": calibration["tau_safe"], "tau_danger": calibration["tau_danger"]}
    assert apply_thresholds(scar, **fitted) == {"tau_safe": 0.0, "tau_danger": 0.0}  # returns the previous pair
    assert (scar.config.tau_safe, scar.config.tau_danger) == (fitted["tau_safe"], fitted["tau_danger"])
    assert scar.config.calibration["thresholds"] == fitted
    with pytest.raises(ValueError, match="tau_safe <= tau_danger"):
        apply_thresholds(scar, 0.7, 0.3)
    assert before.changed(scar) == set()

    runner.calls.clear()
    log = TrainLog()
    metrics = train_brake(scar, runner, batches[:1], steps=16, lr=2e-2, eval_batches=batches[1:], log=log)
    series = log.series("brake", "loss")
    assert metrics["loss_tail"] < metrics["loss_first"] - 0.05 and series[-1] < series[8] < series[0]
    assert before.changed_groups(scar) == {"brake"} and metrics["v_brake_norm"] > 0.0
    reported = {"ce_ill", "ce_well", "base_ce_ill", "base_ce_well", "braked_ill", "braked_well", "ce_ill_before"}
    assert reported <= set(metrics)
    assert metrics["ce_ill_before"] == pytest.approx(metrics["base_ce_ill"], abs=1e-6)  # v_brake started at zero
    forced = flat_rows(prediction_mask(batches[0]) | decision_mask(batches[0], 8))  # decision window + answer span
    assert sorted(set(windows[0]) | set(answers[0])) == forced and len(forced) > len(answers[0])
    training_calls = [call for call in runner.calls if call["grad"]]
    assert len(training_calls) == 16 and all(call["rows"] == forced and call["logits"] for call in training_calls)
    assert all(call["trainable"] == {"brake.v_brake"} for call in training_calls)
    before.assert_hygiene(scar, model)
    scores = evaluate_brake(scar, runner, batches[:1])
    assert set(scores) == {"ce_ill", "ce_well", "base_ce_ill", "base_ce_well", "braked_ill", "braked_well"}
    assert 0.0 <= scores["braked_ill"] <= 1.0 and scores["base_ce_ill"] > 0.0
    scar.config.tau_safe, scar.config.tau_danger = 0.0, 0.0  # every score is "dangerous": the brake always fires ...
    assert evaluate_brake(scar, runner, batches[:1])["braked_well"] == 1.0
    scar.config.tau_safe, scar.config.tau_danger = 1.0, 1.0  # ... or never
    assert evaluate_brake(scar, runner, batches[:1])["braked_ill"] == 0.0

    runner.calls.clear()
    with HeadSpy(model) as spy:
        train_brake(
            scar, runner, batches[:1], steps=2, lr=1e-2, train_verdict=True, eval_batches=batches[1:], window=3,
            loss_rows=5, relay_rows=None,
        )
    assert before.changed_groups(scar) == {"brake", "verdict"}
    forced = flat_rows(prediction_mask(batches[0]) | decision_mask(batches[0], 3))  # a narrower decision window
    training_calls = [call for call in runner.calls if call["grad"]]
    assert [call["rows"] for call in training_calls] == [forced, forced] and len(forced) > len(answers[0])
    assert spy.rows.count(5) == 2 * 2  # five sampled answer positions per step through the LM head
