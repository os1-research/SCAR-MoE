"""Shared training utilities: batches and targets, optimiser, the generic loop, logging and LM evaluation."""

from __future__ import annotations

import inspect
import json
import math

import pytest
import torch
from conftest import attach, attach_p2, build_model, randomize
from test_training_support import (
    PAD,
    HeadSpy,
    Snapshot,
    completion_batch,
    names_of,
    text_batch,
    toy_encode,
    trainable_names,
)

from scar_moe import ScarConfig
from scar_moe.data import generate_brake_examples, generate_traces
from scar_moe.training import (
    ALL_PARAMETERS,
    DECISION_WINDOW,
    FALSIFIER_PARAMETERS,
    JOINT_LM_PARAMETERS,
    LOSS_ROWS,
    RELAY_PARAMETERS,
    RELAY_ROWS,
    ZONE_ROWS,
    BatchCycle,
    CachedTrunkRunner,
    FitResult,
    FullRunner,
    LazyLogits,
    Phase,
    Runner,
    SplitBatches,
    TrainLog,
    TrunkCache,
    Zipped,
    binary_auc,
    brake_batches,
    build_optimizer,
    cache_trunk,
    count_parameters,
    decision_mask,
    domain_targets,
    collect_brake_features,
    evaluate_lm,
    fit,
    label_mask,
    label_nll,
    labelled_rows,
    lm_batches,
    lm_targets,
    optimizer_state_to,
    organ_lock,
    prediction_mask,
    random_token_mask,
    release,
    resolve_parameters,
    run_phases,
    sample_rows,
    sampled_nll,
    seed_adapter,
    seed_everything,
    select_parameters,
    session_options,
    split_holdout,
    sub_batches,
    supports_session,
    trace_batches,
    train_brake,
    train_domain_organ,
    train_falsifier,
    train_joint,
    train_relay_distill,
    train_relay_lm,
    warmup_cosine,
)
from scar_moe.training.batches import Augmented
from scar_moe.training.common import frozen, preserved, record_calibration, tensor_quantile, to_jsonable, write_json


# ---------------------------------------------------------------------------------------------- batches and targets
def test_lm_targets_and_prediction_mask():
    batch = text_batch(3, 6, padded=True)  # rows 1 and 2 end with 2 and 4 padding tokens
    ids, mask = batch["input_ids"], batch["attention_mask"].bool()
    targets = lm_targets(batch)
    assert targets.shape == ids.shape and (targets[:, -1] == -100).all()
    expected = torch.where(mask[:, 1:], ids[:, 1:], torch.full_like(ids[:, 1:], -100))
    assert torch.equal(targets[:, :-1], expected)  # every non-padding token is predicted from its left neighbour
    assert torch.equal(prediction_mask(batch), targets != -100)

    assert torch.equal(label_mask(batch), mask)  # plain text: every non-padding token is a target

    answer = completion_batch(2, 8, prompt=5)
    assert torch.equal(label_mask(answer), answer["completion_mask"]) and label_mask(answer, full=True).all()
    scored = prediction_mask(answer)
    assert scored[:, 4:7].all()  # starts on the last prompt token, ends before the last answer token
    assert not scored[:, :4].any() and not scored[:, 7].any()
    assert torch.equal(lm_targets(answer)[:, 4:7], answer["input_ids"][:, 5:8])
    assert (lm_targets(answer, full=True) != -100)[:, :7].all()  # full=True ignores the completion span

    answer["labels"] = torch.full_like(answer["input_ids"], -100)
    answer["labels"][0, 2] = 77  # explicit labels (Hugging Face convention) win over the completion span
    targets = lm_targets(answer)
    assert targets[0, 1] == 77 and int((targets != -100).sum()) == 1
    assert label_mask(answer).nonzero().tolist() == [[0, 2]]

    whole = completion_batch(1, 4, prompt=0)  # a completion that starts the sequence: its first token has no predictor
    assert prediction_mask(whole).tolist() == [[True, True, True, False]]
    del whole["attention_mask"]
    assert prediction_mask(whole).tolist() == [[True, True, True, False]]


def test_batch_builders_carry_what_the_stages_need():
    texts = {"logic": ["all men are mortal", "socrates is a man"], "chat": ["hi there", "how are you", "fine thanks"]}
    domains = ["logic", "code", "chat"]
    batches = lm_batches(texts, toy_encode, batch_size=2, max_len=3, pad_id=PAD, domains=domains)
    assert [batch["domain"].tolist() for batch in batches] == [[0, 2], [0, 2], [2]]  # dealt round-robin: mixed batches
    assert batches[0]["input_ids"].shape == (2, 3) and batches[0]["attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]
    assert batches[0]["input_ids"][0].tolist() == toy_encode("all men are")
    with pytest.raises(ValueError, match="unknown domains"):
        lm_batches({"poetry": ["x"]}, toy_encode, 2, 3, PAD, domains)
    assert domain_targets(batches[0], domains).tolist() == [0, 2]
    assert domain_targets({"input_ids": torch.zeros(3, 2), "domain": "chat"}, domains).tolist() == [2, 2, 2]
    assert domain_targets({"input_ids": torch.zeros(3, 2), "domain": 1}, domains).tolist() == [1, 1, 1]
    assert domain_targets({"input_ids": torch.zeros(3, 2)}, domains) is None
    with pytest.raises(ValueError, match="domain labels"):
        domain_targets({"input_ids": torch.zeros(1, 2), "domain": 3}, domains)

    examples = generate_brake_examples(5, seed=0)
    brake = brake_batches(examples, toy_encode, batch_size=4, max_len=64, pad_id=PAD)
    assert [len(batch["input_ids"]) for batch in brake] == [4, 1]
    assert brake[0]["ill_posed"].tolist() == [example.label == "ill_posed" for example in examples[:4]]
    row = brake[0]["input_ids"][0][brake[0]["completion_mask"][0]]
    assert row.tolist() == toy_encode(examples[0].target)[:64]
    # Short sequences: the target is cut at its end so that the prompt tokens the brake decision reads survive.
    lengths = [(len(toy_encode(example.prompt)), len(toy_encode(example.target))) for example in examples[:4]]
    assert lengths == [(6, 26), (6, 1), (18, 2), (16, 32)]
    short = brake_batches(examples[:4], toy_encode, batch_size=4, max_len=28, pad_id=PAD)[0]
    assert short["completion_mask"].sum(-1).tolist() == [22, 1, 2, 20]  # 28 - 6 and 28 - 8 tokens of the long targets
    assert decision_mask(short).sum(-1).tolist() == [6, 6, 8, 8] and short["input_ids"].shape == (4, 28)
    assert short["input_ids"][3][short["completion_mask"][3]].tolist() == toy_encode(examples[3].target)[:20]
    assert short["input_ids"][3][:8].tolist() == toy_encode(examples[3].prompt)[-8:]  # the end of the prompt
    whole = brake_batches(examples[:4], toy_encode, batch_size=4, max_len=28, pad_id=PAD, min_prompt=0)[0]
    assert whole["completion_mask"].sum(-1).tolist() == [26, 1, 2, 28]  # the data layer's rule: the prompt gives way
    assert decision_mask(whole).sum(-1).tolist() == [2, 6, 8, 0]  # ... and one example has no decision span left
    with pytest.raises(ValueError, match="no room for a target"):
        brake_batches(examples, toy_encode, batch_size=4, max_len=8, pad_id=PAD)

    traces = generate_traces(4, seed=0)
    distill = trace_batches(traces, toy_encode, batch_size=4, max_len=48, pad_id=PAD, teacher_max_len=160)
    student, teacher = distill[0], distill[0]["teacher"]
    assert teacher["input_ids"].shape[1] > student["input_ids"].shape[1]  # the teacher also reads the trace
    for row in range(4):  # both end with exactly the same answer tokens
        answer = toy_encode(traces[row].answer)
        assert student["input_ids"][row][student["completion_mask"][row]].tolist() == answer
        assert teacher["input_ids"][row][teacher["completion_mask"][row]].tolist() == answer


def test_holdout_split_and_zipped_sequences():
    items = list(range(10))
    train, held = split_holdout(items, 0.2, seed=0)
    assert len(train) == 8 and len(held) == 2 and sorted([*train, *held]) == items
    assert list(train) == sorted(train) and list(held) == sorted(held)
    assert [list(part) for part in split_holdout(items, 0.2, seed=0)] == [list(train), list(held)]  # seeded
    assert list(split_holdout(items, 0.2, seed=1)[1]) != list(held)
    assert [len(part) for part in split_holdout(iter(items), 0.5)] == [5, 5]  # one-shot iterators are materialised
    assert [len(part) for part in split_holdout(items[:2], 0.01)] == [1, 1]  # at least one batch on each side
    assert [len(part) for part in split_holdout(items[:1], 0.2)] == [1, 0]  # nothing to hold out
    assert [len(part) for part in split_holdout(items, 0.0)] == [10, 0]

    pairs = Zipped(items, [str(item) for item in items])
    assert len(pairs) == 10 and pairs[3] == (3, "3") and list(pairs)[-1] == (9, "9")
    with pytest.raises(ValueError, match="different lengths"):
        Zipped(items, items[:3])


def test_decision_window_and_random_token_masks():
    batch = completion_batch(2, 12, prompt=5)
    batch["completion_mask"][1] = False
    batch["completion_mask"][1, 8:11] = True  # row 1: prompt of 8 tokens, 3 answer tokens, 1 padding token
    batch["attention_mask"][1, 11] = 0
    assert decision_mask(batch, 1).nonzero().tolist() == [[0, 4], [1, 7]]  # the last prompt token of each sequence
    assert decision_mask(batch, 3).nonzero().tolist() == [[0, 2], [0, 3], [0, 4], [1, 5], [1, 6], [1, 7]]
    assert decision_mask(batch).sum(dim=-1).tolist() == [5, 8]  # 8 tokens by default, never wider than the prompt
    assert not (decision_mask(batch) & batch["completion_mask"]).any()  # it has read nothing of the answer
    with pytest.raises(ValueError, match="window"):
        decision_mask(batch, 0)
    batch["completion_mask"][0] = True  # an answer that starts the sequence leaves no prompt to decide on
    assert decision_mask(batch, 3).sum(dim=-1).tolist() == [0, 3]
    assert not decision_mask(text_batch(2, 6)).any()  # plain text: every token is a target
    labelled = {**text_batch(1, 6), "labels": torch.tensor([[-100, -100, -100, 7, 8, -100]])}
    assert decision_mask(labelled, 2).tolist() == [[False, True, True, False, False, False]]
    batch["completion_mask"][0] = False
    batch["completion_mask"][0, 5:] = True

    generator = torch.Generator().manual_seed(0)
    mask = random_token_mask(batch, 6, generator)
    assert mask.shape == (2, 12) and int(mask.sum()) == 6 and not mask[1, 11]  # padding is never drawn
    assert not torch.equal(mask, random_token_mask(batch, 6, generator))  # a fresh draw per call
    assert torch.equal(mask, random_token_mask(batch, 6, torch.Generator().manual_seed(0)))  # seeded
    assert torch.equal(random_token_mask(batch, 500), batch["attention_mask"].bool())


def test_loss_rows_are_sampled_without_bias_and_within_the_limit():
    batch = completion_batch(2, 12, prompt=5)
    targets = lm_targets(batch)
    rows = labelled_rows(targets)
    assert rows.tolist() == [4, 5, 6, 7, 8, 9, 10, 16, 17, 18, 19, 20, 21, 22]
    assert sample_rows(rows, None) is rows and sample_rows(rows, 14) is rows  # nothing to drop
    generator = torch.Generator().manual_seed(0)
    drawn = [sample_rows(rows, 4, generator) for _ in range(200)]
    assert all(pick.numel() == 4 and pick.tolist() == sorted(set(pick.tolist())) for pick in drawn)
    counts = torch.bincount(torch.cat(drawn), minlength=24)[rows].float()
    assert counts.min() > 30 and counts.max() < 90  # uniform: every labelled row about 200 * 4 / 14 = 57 times
    seeded = [sample_rows(rows, 4, torch.Generator().manual_seed(1)) for _ in range(2)]
    assert torch.equal(seeded[0], seeded[1])
    first = torch.tensor([19, 4, 5, 100])  # preferred rows come first, the rest is filled up at random
    assert {4, 5, 19} <= set(sample_rows(rows, 5, generator, first).tolist())
    assert set(sample_rows(rows, 2, generator, first).tolist()) < {4, 5, 19}

    hidden = torch.randn(2, 12, 16, generator=generator, requires_grad=True)
    weight = torch.randn(40, 16, generator=generator)
    seen = []
    lazy = LazyLogits(hidden, lambda block: seen.append(block.shape[0]) or block @ weight.T)
    targets = targets.clamp_max(39)
    nll, picked = sampled_nll(lazy, targets, 5, torch.Generator().manual_seed(2), chunk=3)
    assert seen == [3, 2] and picked.numel() == 5 and set(picked.tolist()) <= set(rows.tolist())
    assert torch.allclose(nll, label_nll(hidden @ weight.T, targets, rows=picked)[0], atol=1e-6)
    assert sampled_nll(lazy, targets, None)[1].numel() == 14  # no limit: every labelled position


def test_batches_can_be_split_into_steps_and_cycled(model):
    batch = {**completion_batch(5, 8, prompt=3), "domain": torch.arange(5), "l_start": 3, "note": "kept"}
    batch["teacher"] = text_batch(5, 10, seed=3)
    batch["entropy"] = torch.rand(5, 8)
    parts = sub_batches(batch, 2)
    assert [part["input_ids"].shape[0] for part in parts] == [2, 2, 1]
    assert torch.equal(torch.cat([part["entropy"] for part in parts]), batch["entropy"])
    assert parts[1]["domain"].tolist() == [2, 3] and parts[1]["note"] == "kept" and parts[1]["l_start"] == 3
    assert torch.equal(parts[2]["teacher"]["input_ids"], batch["teacher"]["input_ids"][4:])  # nested batches too
    with pytest.raises(ValueError, match="not aligned"):
        sub_batches({**batch, "teacher_targets": {"ids": torch.zeros(7, 4)}}, 2)
    with pytest.raises(ValueError, match="size"):
        sub_batches(batch, 0)

    shards = cache_trunk(model, [text_batch(3, 9, seed=1, padded=True), text_batch(2, 9, seed=2)], 3)
    steps = SplitBatches(shards, 2)
    assert len(steps) == 3 and [step["input_ids"].shape[0] for step in steps] == [2, 1, 2]
    assert "trunk" not in steps[0] and steps[0]["l_start"] == 3  # the state is sliced, the layer arguments rebuilt
    runner = CachedTrunkRunner(model, 3)
    whole = runner(shards[0])
    assert torch.equal(torch.cat([runner(steps[0]), runner(steps[1])]), whole)

    cycle, again = BatchCycle("abc", seed=0), BatchCycle("abc", seed=0)
    walk = [cycle.next() for _ in range(9)]
    assert all(sorted(walk[start : start + 3]) == ["a", "b", "c"] for start in (0, 3, 6))  # whole passes
    assert walk == [again.next() for _ in range(9)] and len(cycle) == 3  # seeded
    assert len({tuple(walk[start : start + 3]) for start in (0, 3, 6)}) > 1  # a fresh order on every pass
    ordered = BatchCycle("abc", shuffle=False)
    assert [ordered.next() for _ in range(4)] == ["a", "b", "c", "a"]
    with pytest.raises(ValueError, match="no batches"):
        BatchCycle([])
    extended = Augmented([{"x": 1}, {"x": 2}], "y", ["a", "b"])
    assert len(extended) == 2 and extended[1] == {"x": 2, "y": "b"}
    with pytest.raises(ValueError, match="values for"):
        Augmented([{"x": 1}], "y", [])


# ---------------------------------------------------------------------------------------------- statistics / logging
def test_binary_auc_and_quantile():
    assert binary_auc(torch.tensor([0.1, 0.4, 0.35, 0.8]), torch.tensor([0, 0, 1, 1])) == pytest.approx(0.75)
    assert binary_auc(torch.tensor([0.1, 0.2, 0.8, 0.9]), torch.tensor([0, 0, 1, 1])) == 1.0
    assert binary_auc(torch.tensor([0.1, 0.2, 0.8, 0.9]), torch.tensor([1, 1, 0, 0])) == 0.0
    assert binary_auc(torch.ones(6), torch.tensor([0, 1, 0, 1, 1, 0])) == 0.5  # ties count one half
    assert math.isnan(binary_auc(torch.rand(4), torch.ones(4)))  # a single class has no ranking
    generator = torch.Generator().manual_seed(0)
    scores = torch.randint(0, 6, (40,), generator=generator).float()  # many ties
    labels = torch.rand(40, generator=generator) < 0.4
    positives, negatives = scores[labels], scores[~labels]
    above, level = positives[:, None] > negatives[None, :], positives[:, None] == negatives[None, :]
    wins = above.double() + 0.5 * level.double()
    assert binary_auc(scores, labels) == pytest.approx(wins.mean().item(), abs=1e-9)

    values = torch.rand(101, generator=generator)
    for q in (0.0, 0.25, 0.5, 0.9, 1.0):
        assert tensor_quantile(values, q) == pytest.approx(torch.quantile(values.double(), q).item(), abs=1e-12)
    assert tensor_quantile(torch.tensor([3.0]), 0.7) == 3.0
    with pytest.raises(ValueError):
        tensor_quantile(torch.zeros(0), 0.5)
    with pytest.raises(ValueError):
        tensor_quantile(values, 1.5)


def test_train_log_keeps_history_and_writes_json_lines(tmp_path):
    log = TrainLog(tmp_path / "logs" / "train.jsonl")
    log.log("gate", 0, loss=torch.tensor(1.5), auc=float("nan"))
    log.log("gate", 1, loss=1.25, nested={"a": torch.tensor([1, 2])})
    log.log("gate/summary", steps=2, path=tmp_path)
    assert log.series("gate", "loss") == [1.5, 1.25] and log.stages() == ["gate", "gate/summary"]
    assert log.records("gate")[0] == {"stage": "gate", "step": 0, "loss": 1.5, "auc": None}
    lines = [json.loads(line) for line in (tmp_path / "logs" / "train.jsonl").read_text().splitlines()]
    assert lines == log.history and lines[1]["nested"] == {"a": [1, 2]} and lines[2]["path"] == str(tmp_path)
    memory_only = TrainLog()
    memory_only.log("x", value=1)
    assert memory_only.path is None and memory_only.history == [{"stage": "x", "value": 1}]

    data = {
        "nan": float("nan"),
        "inf": float("inf"),
        "tensor": torch.ones(2, 2),
        "tuple": (1, 2.5),
        "config": ScarConfig(8, 64, 16, 4),
    }
    plain = to_jsonable(data)
    assert plain["nan"] is None and plain["inf"] is None and plain["tensor"] == [[1.0, 1.0], [1.0, 1.0]]
    assert plain["tuple"] == [1, 2.5] and plain["config"]["num_layers"] == 8
    assert json.loads(write_json(tmp_path / "deep" / "data.json", data).read_text()) == plain


# ---------------------------------------------------------------------------------------------- optimiser
def test_build_optimizer_groups_learning_rates_and_weight_decay(model):
    scar = attach(model)
    optimizer = build_optimizer(scar, ["commit", "bridge", "gate"], 1e-3, lrs={"commit": 1e-2}, weight_decay=0.05)
    groups = {group["name"]: group for group in optimizer.param_groups}
    assert set(groups) == {"commit:no_decay", "bridge", "bridge:no_decay", "gate", "gate:no_decay"}
    assert groups["commit:no_decay"]["lr"] == 1e-2 and groups["bridge"]["lr"] == 1e-3 and groups["gate"]["lr"] == 1e-3
    for name, group in groups.items():
        matrices = [parameter.ndim >= 2 for parameter in group["params"]]
        assert all(matrices) != name.endswith(":no_decay") and len(set(matrices)) == 1
        assert group["weight_decay"] == (0.0 if name.endswith(":no_decay") else 0.05)
    assert groups["commit:no_decay"]["params"] == [scar.rho]  # gates, gains and biases are never decayed
    assert any(parameter is scar.gate.bias for parameter in groups["gate:no_decay"]["params"])
    assert any(parameter is scar.bridge.U for parameter in groups["bridge"]["params"])
    optimised = [id(parameter) for group in optimizer.param_groups for parameter in group["params"]]
    by_group = scar.parameters_by_group()
    wanted = {id(parameter) for name in ("commit", "bridge", "gate") for parameter in by_group[name]}
    assert len(optimised) == len(set(optimised)) and set(optimised) == wanted
    assert {id(parameter) for parameter in scar.parameters() if parameter.requires_grad} == wanted  # exactly these

    with pytest.raises(KeyError, match="neither parameter groups"):
        build_optimizer(scar, ["commit", "nope"], 1e-3)
    with pytest.raises(KeyError, match="not optimised"):
        build_optimizer(scar, ["commit"], 1e-3, lrs={"bridge": 1e-2})
    assert build_optimizer(scar, "commit", 1e-3).param_groups[0]["weight_decay"] == 0.0  # nothing decays by default


def test_parameters_are_selected_by_group_or_by_name_pattern(model):
    scar = attach(model)
    every = {name for name, _ in scar.named_parameters()}

    def starting(*prefixes):
        return {name for name in every if name.startswith(prefixes)}

    assert names_of(scar, "falsifier") == starting("falsifier.")
    assert names_of(scar, "verdict.P", "verdict.Q") == {"verdict.P", "verdict.Q"}
    assert names_of(scar, "verdict.refine.*") == starting("verdict.refine.") and len(starting("verdict.refine.")) == 3
    assert names_of(scar, "mode_classifier.*") == starting("mode_classifier.")  # the part of `masks` the gate fits
    assert names_of(scar, "gate.*") == starting("gate.") and names_of(scar, "gate") == starting("gate.", "exit_probe.")
    # The selections of the stages: organ training reads D_clash, relay alignment writes into the state; they never overlap.
    reading, writing = names_of(scar, *FALSIFIER_PARAMETERS), names_of(scar, *JOINT_LM_PARAMETERS)
    assert reading == starting("falsifier.") | {"verdict.P", "verdict.Q"}
    assert writing == {"rho"} | starting("bridge.", "verdict.refine.", "verdict.feedback.")
    assert names_of(scar, *RELAY_PARAMETERS) == writing | starting("gate.", "exit_probe.")
    assert not reading & names_of(scar, *RELAY_PARAMETERS)
    assert reading | writing >= starting("verdict.")  # together they cover the verdict head

    chosen = resolve_parameters(scar, ["verdict.P", "verdict", "verdict.P"])  # overlapping: no duplicates
    assert [len(parameters) for parameters in chosen.values()] == [1, 7]
    flags = trainable_names(scar)
    assert resolve_parameters(scar, "commit") == {"commit": [scar.rho]} and trainable_names(scar) == flags
    select_parameters(scar, ("commit", "verdict.feedback.*"))  # exactly these become trainable
    assert trainable_names(scar) == {"rho"} | starting("verdict.feedback.")
    with pytest.raises(KeyError, match="neither parameter groups"):
        resolve_parameters(scar, ["commit", "verdict.R"])


def test_stage_defaults_follow_the_real_model_findings():
    def defaults(function):
        return {name: value.default for name, value in inspect.signature(function).parameters.items()}

    # Memory: relayed rows per step and positions scored through the LM head on a 40 GB card .
    assert (RELAY_ROWS, ZONE_ROWS, LOSS_ROWS) == (320, 448, 256)
    for stage in (train_relay_lm, train_relay_distill, train_joint, train_brake, train_domain_organ):
        assert defaults(stage)["relay_rows"] == RELAY_ROWS and defaults(stage)["loss_rows"] == LOSS_ROWS, stage
    assert defaults(train_falsifier)["relay_rows"] == ZONE_ROWS and "loss_rows" not in defaults(train_falsifier)
    # organ training: absolute anchoring is on (B3) and only what D_clash is read through is trained.
    assert defaults(train_falsifier)["lambda_anchor"] == 1.0 and defaults(train_falsifier)["anchor_slack"] == 0.05
    assert defaults(train_falsifier)["parameters"] == FALSIFIER_PARAMETERS == ("falsifier", "verdict.P", "verdict.Q")
    # relay alignment writes into the state (B4); the joint phase splits the step between the two selections.
    assert defaults(train_relay_lm)["groups"] == RELAY_PARAMETERS
    assert defaults(train_joint)["lm_parameters"] == JOINT_LM_PARAMETERS
    assert defaults(train_joint)["falsifier_parameters"] == FALSIFIER_PARAMETERS
    # brake calibration: the brake decision is read on the 8 tokens before the answer (B5).
    assert DECISION_WINDOW == 8 and defaults(collect_brake_features)["span"] == "decision"
    assert defaults(collect_brake_features)["window"] == defaults(train_brake)["window"] == DECISION_WINDOW


# ---------------------------------------------------------------------------------------------- the generic loop
def test_fit_runs_any_loss_closure_and_restores_the_adapter(model):
    scar = attach(model)
    before = Snapshot(scar, model)
    seen = []

    def loss_fn(item):
        flags = (scar.rho.requires_grad, scar.bridge.U.requires_grad)
        seen.append((item, scar.training, scar.config.explore_prob, *flags))
        loss = (scar.rho - item) ** 2
        return loss, {"target": item}

    log = TrainLog()
    result = fit(
        scar, [1.0, 2.0, 3.0], loss_fn, parameters="commit", steps=30, lr=0.2, log=log, stage="toy", explore_prob=0.75
    )
    assert isinstance(result, FitResult) and result.steps == 30 and result.skipped == 0
    assert len(log.records("toy")) == 30 and result.seconds > 0.0
    assert result.first("target") == result.history[0]["target"] and result.first("missing") is None
    assert result.tail("loss") == pytest.approx(sum(record["loss"] for record in result.history[-3:]) / 3)
    assert all(training and explore == 0.75 and rho and not bridge for _, training, explore, rho, bridge in seen)
    assert sorted(item for item, *_ in seen[:3]) == [1.0, 2.0, 3.0]  # every epoch visits every batch once
    summary = result.summary()
    assert summary["loss_tail"] < 0.5 * summary["loss_first"] and 1.0 < scar.rho.item() < 3.0
    assert set(result.history[0]) == {"loss", "target", "grad_norm"} and log.records("toy")[4]["step"] == 4
    assert before.changed(scar) == {"rho"} and scar.config.explore_prob == 0.05
    before.assert_hygiene(scar, model)

    def visited(seed, shuffle=True):
        order = []
        with torch.no_grad():
            scar.rho.zero_()
        fit(scar, [1.0, 2.0, 3.0], lambda item: order.append(item) or (scar.rho - item) ** 2, parameters="commit",
            steps=9, lr=0.1, seed=seed, shuffle=shuffle)
        return order, scar.rho.item()

    assert visited(0) == visited(0) and visited(0)[0] != visited(1)[0]  # deterministic under a seed
    assert visited(0, shuffle=False)[0] == [1.0, 2.0, 3.0] * 3
    assert visited(0)[0] != [1.0, 2.0, 3.0] * 3


def test_fit_skips_losses_without_a_graph_and_fails_loudly(model):
    scar = attach(model)
    before = Snapshot(scar, model)

    def sometimes(item):
        return (scar.rho - 1.0) ** 2 if item else torch.zeros(())

    result = fit(scar, [True, False], sometimes, parameters="commit", steps=10, lr=0.1, shuffle=False)
    assert result.steps == 5 and result.skipped == 5
    with pytest.warns(UserWarning, match="nothing was trained"):
        assert fit(scar, [False], sometimes, parameters="commit", steps=3, lr=0.1).steps == 0
    with pytest.raises(FloatingPointError, match="non-finite loss at step 0"):
        fit(scar, [1], lambda item: scar.rho * float("nan"), parameters="commit", steps=3, lr=0.1, stage="toy")
    with pytest.raises(ValueError, match="no batches"):
        fit(scar, [], sometimes, parameters="commit", steps=3, lr=0.1)
    with pytest.raises(ValueError, match="explore_prob"):  # config overrides are validated ...
        fit(scar, [True], sometimes, parameters="commit", steps=1, lr=0.1, explore_prob=2.0)
    assert scar.config.explore_prob == 0.05  # ... and never left behind
    before.assert_hygiene(scar, model)

    scar.train()
    scar.set_trainable(["bridge"])
    with preserved(scar, tau_loop=0.9):
        scar.eval()
        scar.set_trainable("all")
        assert scar.config.tau_loop == 0.9
    assert scar.training and scar.config.tau_loop == 0.5
    assert {name.split(".")[0] for name, parameter in scar.named_parameters() if parameter.requires_grad} == {"bridge"}


def test_phases_alternate_with_their_own_parameters_optimisers_and_batches(model):
    scar = attach(model)
    before = Snapshot(scar, model)
    calls = []

    def gain_loss(item):  # depends on rho only
        calls.append(("gain", item, trainable_names(scar), scar.rho.item(), scar.brake.v_brake[0].item()))
        return (scar.rho - item) ** 2

    def brake_loss(item):  # depends on both, but may only move the brake vector
        calls.append(("brake", item, trainable_names(scar), scar.rho.item(), scar.brake.v_brake[0].item()))
        loss = (scar.brake.v_brake[0] * (1.0 + scar.rho) - item) ** 2
        return loss, {"target": item}

    log = TrainLog()
    phases = [
        Phase("toy/gain", [1.0, 2.0], gain_loss, "commit", 0.2),
        Phase("toy/brake", [-1.0, -2.0, -3.0], brake_loss, "brake", 0.05, shuffle=False),
    ]
    results = run_phases(scar, phases, 12, seed=0, log=log, explore_prob=0.5)
    assert set(results) == {"toy/gain", "toy/brake"} and all(result.steps == 12 for result in results.values())
    assert [name for name, *_ in calls] == ["gain", "brake"] * 12  # one sub-step of each per step, in order
    for (_, _, flags, rho, _), (_, _, later_flags, later_rho, _) in zip(calls[0::2], calls[1::2]):
        assert flags == {"rho"} and later_flags == {"brake.v_brake"}  # only the phase's own parameters need grad
        assert later_rho != rho  # the second sub-step already sees the update of the first
    assert [item for name, item, *_ in calls if name == "brake"] == [-1.0, -2.0, -3.0] * 4  # its own batch order
    assert sorted(item for name, item, *_ in calls[:4] if name == "gain") == [1.0, 2.0]
    assert log.stages() == ["toy/gain", "toy/brake"] and len(log.records("toy/brake")) == 12
    assert "target" in results["toy/brake"].history[0] and "target" not in results["toy/gain"].history[0]
    assert results["toy/gain"].summary()["loss_tail"] < results["toy/gain"].summary()["loss_first"]
    assert before.changed(scar) == {"rho", "brake.v_brake"} and scar.config.explore_prob == 0.05
    before.assert_hygiene(scar, model)

    # The trajectory of one phase does not depend on gradients of the other: rho moves exactly as when alone.
    rho_joint = scar.rho.item()
    with torch.no_grad():
        scar.rho.zero_()
        scar.brake.v_brake.zero_()
    fit(scar, [1.0, 2.0], lambda item: (scar.rho - item) ** 2, parameters="commit", steps=12, lr=0.2, seed=0)
    assert scar.rho.item() == rho_joint

    def sometimes(item):
        return (scar.rho - 1.0) ** 2 if item else torch.zeros(())

    skipping = [Phase("a", [False], sometimes, "commit", 0.1), Phase("b", [True], sometimes, "commit", 0.1)]
    with pytest.warns(UserWarning, match="a: no batch produced"):
        results = run_phases(scar, skipping, 4)
    assert results["a"].steps == 0 and results["a"].skipped == 4 and results["b"].steps == 4
    with pytest.raises(ValueError, match="distinct names"):
        run_phases(scar, [skipping[0], skipping[0]], 1)
    with pytest.raises(ValueError, match="b: no batches"):
        run_phases(scar, [skipping[0], Phase("b", [], sometimes, "commit", 0.1)], 1)
    before.assert_hygiene(scar, model)


def test_a_run_trained_in_segments_is_the_uninterrupted_run(model):
    scar = attach(model)
    schedule = warmup_cosine(warmup=2, floor=0.2)

    def run(segments):
        with torch.no_grad():
            scar.rho.zero_()
        visited, log, state, done = [], TrainLog(), None, 0
        for steps in segments:
            result = fit(
                scar, [1.0, 2.0, 3.0], lambda item: visited.append(item) or (scar.rho - item) ** 2, parameters="commit",
                steps=steps, lr=0.1, seed=4, log=log, stage="toy", schedule=schedule, start_step=done,
                total_steps=sum(segments), optimizer_state=state,
            )
            state, done = result.optimizer_state, done + steps
            assert all(not value.requires_grad and value.device.type == "cpu" for value in state["state"][0].values())
        return visited, scar.rho.item(), log, state

    whole_order, whole_rho, whole_log, whole_state = run([9])
    order, rho, log, state = run([4, 3, 2])
    assert order == whole_order and rho == whole_rho  # the same batches in the same order, the same parameter, exactly
    assert log.series("toy", "lr_scale") == whole_log.series("toy", "lr_scale")
    assert [record["step"] for record in log.records("toy")] == list(range(9))
    assert int(state["state"][0]["step"]) == int(whole_state["state"][0]["step"]) == 9
    scales = whole_log.series("toy", "lr_scale")
    assert scales[:3] == [0.5, 1.0, 1.0]
    assert scales[-1] == pytest.approx(0.2 + 0.8 * 0.5 * (1 + math.cos(math.pi * 6 / 7)))
    assert all(a >= b for a, b in zip(scales[1:], scales[2:]))  # warm-up, then a cosine down to the floor
    fresh = run([4])[1]
    restarted = fit(scar, [1.0, 2.0, 3.0], lambda item: (scar.rho - item) ** 2, parameters="commit", steps=5, lr=0.1,
                    seed=4, schedule=schedule, start_step=4, total_steps=9)  # without the optimiser state
    assert fresh != whole_rho and restarted.steps == 5 and scar.rho.item() != whole_rho

    assert warmup_cosine(0.25, 0.0)(0, 8) == 0.5
    assert warmup_cosine(0.25, 0.0)(7, 8) == pytest.approx(0.5 * (1 + math.cos(math.pi * 5 / 6)))
    assert warmup_cosine(0, 1.0)(3, 10) == 1.0  # no warm-up, no decay
    with pytest.raises(ValueError, match="warmup"):
        warmup_cosine(-1)
    with pytest.raises(ValueError, match="must not be negative"):
        fit(scar, [1.0], lambda item: (scar.rho - item) ** 2, parameters="commit", steps=1, lr=0.1, start_step=-1)
    with pytest.raises(ValueError, match="optimiser state does not belong"):
        fit(scar, [1.0], lambda item: (scar.rho - item) ** 2, parameters=("commit", "brake"), steps=1, lr=0.1,
            optimizer_state=state)
    assert optimizer_state_to(None) is None
    assert optimizer_state_to(state)["state"][0]["step"] is not state["state"][0]["step"]


def test_the_loop_trains_any_module_with_parameters(model):
    class Plain(torch.nn.Module):  # no config, no parameter groups, no control session: e.g. a LoRA
        def __init__(self):
            super().__init__()
            self.left = torch.nn.Parameter(torch.zeros(()))
            self.right = torch.nn.Parameter(torch.zeros(2, 2))

    plain = Plain().eval()
    assert resolve_parameters(plain, "*") == {"*": [plain.left, plain.right]}
    assert resolve_parameters(plain, ALL_PARAMETERS) == resolve_parameters(plain, "*")
    assert resolve_parameters(plain, ("left", "*")) == {"left": [plain.left], "*": [plain.right]}
    assert count_parameters([plain.left, plain.right, plain.left]) == 5
    result = fit(plain, [1.0, 2.0], lambda item: (plain.left - item) ** 2 + plain.right.pow(2).sum(), parameters="left",
                 steps=20, lr=0.2)
    assert result.steps == 20 and 1.0 < plain.left.item() < 2.0 and not bool(plain.right.any())
    assert not plain.training and plain.left.requires_grad and plain.left.grad is None  # as it was found
    with pytest.raises(ValueError, match="no config to override"):
        fit(plain, [1.0], lambda item: (plain.left - item) ** 2, parameters="left", steps=1, lr=0.1, explore_prob=0.5)
    with pytest.raises(KeyError, match="neither parameter groups"):
        fit(plain, [1.0], lambda item: (plain.left - item) ** 2, parameters="rho", steps=1, lr=0.1)

    class Bare:  # not even a module: only `parameters()`
        def __init__(self):
            self.weight = torch.nn.Parameter(torch.zeros(()))

        def parameters(self):
            return [self.weight]

    bare = Bare()
    fit(bare, [3.0], lambda item: (bare.weight - item) ** 2, parameters="*", steps=10, lr=0.3)
    assert bare.weight.item() > 1.0 and bare.weight.grad is None
    release(bare)

    # The backbone can be frozen around a stage that no adapter protects.
    weights = list(model.parameters())
    assert all(parameter.requires_grad for parameter in weights)
    with frozen(model, keep=weights[:1]):
        assert weights[0].requires_grad and not any(parameter.requires_grad for parameter in weights[1:])
    assert all(parameter.requires_grad for parameter in weights)


def test_session_options_follow_what_the_runtime_supports(model32):
    scar = attach_p2(model32, domains=["logic", "code", "causal"])
    assert supports_session(scar, "decision_mask", "brake_force", "decision_window", "organs_off")
    assert not supports_session(scar, "decision_mask", "telepathy") and supports_session(scar)
    mask = torch.zeros(2, 3, dtype=torch.bool)
    assert session_options(scar, decision_mask=mask, telepathy=1) == {"decision_mask": mask}

    class Old:  # a runtime from before addendum C
        organs = {"causal": None}

        def session(self, mode=None, *, force_relay_mask=None, ablate=()):
            raise NotImplementedError

    assert session_options(Old(), decision_mask=mask, force_relay_mask=mask) == {"force_relay_mask": mask}
    assert not supports_session(Old(), "brake_force") and not supports_session(object(), "mode")
    assert organ_lock(Old(), ["causal"]) == {"ablate": ("organs",)}  # all organs off locks the named one too

    assert organ_lock(scar) == {} and organ_lock(scar, ["causal"]) == {}  # nothing is mounted
    scar.add_organ("causal", "causal", experts_per_layer=2)
    scar.add_organ("coder", "code", experts_per_layer=2)
    assert organ_lock(scar) == {"organs_off": ["causal", "coder"]}
    assert organ_lock(scar, "coder") == {"organs_off": ["coder"]}
    assert organ_lock(scar, ["causal", "poet"]) == {"organs_off": ["causal"]}
    with scar.session("core=causal", **organ_lock(scar)):
        pass  # what the runtime accepts


def test_release_drops_the_last_forward(model):
    batch = text_batch()
    scar = attach(model)
    scar.train()
    scar.set_trainable(["falsifier"])
    with scar.session("auto", force_relay_mask=True):
        outputs = FullRunner(model).adapter_outputs(batch, grad=True)
    outputs.d_clash.sum().backward()
    assert scar.last_outputs is not None and any(parameter.grad is not None for parameter in scar.parameters())
    release(scar)
    assert scar.last_outputs is None and scar.last_telemetry is None
    assert all(parameter.grad is None for parameter in scar.parameters())
    with scar.session("auto", force_relay_mask=True):  # and the adapter works normally afterwards
        assert FullRunner(model).adapter_outputs(batch).num_rows == batch["input_ids"].numel()


def test_seeding_helpers(model):
    generator = seed_everything(7)
    draws = (torch.rand(3), torch.rand(3, generator=generator))
    again = seed_everything(7)
    assert torch.equal(torch.rand(3), draws[0]) and torch.equal(torch.rand(3, generator=again), draws[1])

    batch = text_batch()
    scar = attach(model, explore_prob=0.5)
    scar.train()
    runner = FullRunner(model)

    def explored(seed):
        seed_adapter(scar, seed)
        return [runner.adapter_outputs(batch).rows.tolist() for _ in range(2)]

    first = explored(3)
    assert first[0] != first[1]  # the adapter's stream advances from forward to forward ...
    assert explored(3) == first and explored(4) != first  # ... and restarts on demand


# ---------------------------------------------------------------------------------------------- evaluation
def manual_statistics(scar, runner, batches, **session):
    """Per-token losses from the full logits tensor: the reference for the chunked, lazy evaluation."""
    base, adapted = [], []
    for batch in batches:
        targets = lm_targets(batch)
        with scar.session("off"):
            base.append(label_nll(runner(batch), targets)[0].double())
        with scar.session(**session):
            adapted.append(label_nll(runner(batch), targets)[0].double())
    return torch.cat(base), torch.cat(adapted)


def test_evaluate_lm_pairs_every_token_with_the_base_model(model):
    batches = [text_batch(3, 10, seed=1, padded=True), completion_batch(2, 9, prompt=4, seed=2)]
    scar = attach(model)
    full, trunk = FullRunner(model), CachedTrunkRunner(model)
    assert isinstance(full, Runner) and isinstance(trunk, Runner)
    labelled = sum(int(prediction_mask(batch).sum()) for batch in batches)
    with HeadSpy(model) as spy:
        identity = evaluate_lm(full, scar, batches, force_relay_mask=True, chunk=7)
    assert max(spy.rows) <= 7 and sum(spy.rows) == 2 * labelled  # the head only ever sees labelled rows, in chunks
    assert identity["tokens"] == labelled and identity["adapter_ce"] == identity["base_ce"]  # identity at init
    assert identity["delta"] == 0.0 and identity["delta_se"] == 0.0 and identity["z"] == 0.0
    assert identity["gated_fraction"] == 1.0 and identity["mean_cycles"] == 2.0
    assert identity["relayed_tokens"] == labelled and identity["relayed_delta"] == 0.0

    randomize(scar, gates=True)
    scar.train()  # evaluation always measures inference behaviour and puts the mode back
    result = evaluate_lm(full, scar, batches, mode="auto", force_relay_mask=True)
    assert scar.training
    scar.eval()
    base, adapted = manual_statistics(scar, full, batches, mode="auto", force_relay_mask=True)
    diff = adapted - base
    error = diff.std(unbiased=True).item() / math.sqrt(diff.numel())
    assert result["tokens"] == diff.numel() == labelled
    assert result["base_ce"] == pytest.approx(base.mean().item(), rel=1e-6)
    assert result["adapter_ce"] == pytest.approx(adapted.mean().item(), rel=1e-6)
    assert result["delta"] == pytest.approx(diff.mean().item(), rel=1e-4) and result["delta"] != 0.0
    assert result["delta_se"] == pytest.approx(error, rel=1e-4)
    assert result["z"] == pytest.approx(diff.mean().item() / error, rel=1e-4)
    assert result["relayed_tokens"] == labelled and result["relayed_delta"] == pytest.approx(result["delta"])
    valid = sum(int(batch["attention_mask"].sum()) for batch in batches)
    extra = 0
    for batch in batches:
        with scar.session("auto", force_relay_mask=True):
            full(batch)
        extra += scar.last_telemetry.extra_expert_evals
    assert result["gated_fraction"] == 1.0 and result["relay_fraction"] == 1.0 and 1.0 <= result["mean_cycles"] <= 2.0
    assert result["extra_expert_evals"] == extra > 0
    assert result["extra_expert_evals_per_token"] == pytest.approx(extra / valid)
    assert result["active_param_multiple"] > 1.0

    assert evaluate_lm(trunk, scar, cache_trunk(model, batches), mode="auto", force_relay_mask=True) == result
    quiet = evaluate_lm(full, scar, batches, mode="fast")
    assert quiet["gated_fraction"] == 0.0 and quiet["mean_cycles"] == 0.0 and quiet["extra_expert_evals"] == 0
    assert quiet["relayed_tokens"] == 0 and quiet["relayed_delta"] == 0.0

    # Relayed tokens alone: with the relay forced on half of the positions, the paired difference splits in two.
    half = torch.zeros(3, 10, dtype=torch.bool)
    half[:, ::2] = True
    first = [batches[0]]
    partial = evaluate_lm(full, scar, first, force_relay_mask=half)
    base, adapted = manual_statistics(scar, full, first, mode="auto", force_relay_mask=half)
    on_relayed = half.flatten()[labelled_rows(lm_targets(first[0]))]
    assert partial["relayed_tokens"] == int(on_relayed.sum()) < partial["tokens"]
    assert partial["relayed_delta"] == pytest.approx((adapted - base)[on_relayed].mean().item(), rel=1e-4)
    assert evaluate_lm(full, scar, [])["tokens"] == 0
    with pytest.raises(ValueError, match="not attached"):
        evaluate_lm(FullRunner(build_model(seed=1)), scar, batches)  # a runner on some other model


def test_evaluate_lm_reads_the_cached_base_loss(model, tmp_path):
    batches = [text_batch(3, 10, seed=1, padded=True), completion_batch(2, 9, prompt=4, seed=2)]
    scar = attach(model)
    randomize(scar, gates=True)
    cache = TrunkCache.build(tmp_path / "cache", model, batches)
    runner = CachedTrunkRunner(model)
    reference = evaluate_lm(FullRunner(model), scar, batches, mode="strict_causal")
    cached = evaluate_lm(runner, scar, cache, mode="strict_causal")
    assert cached["tokens"] == reference["tokens"]
    for name in ("base_ce", "adapter_ce", "delta", "delta_se", "z"):
        assert cached[name] == pytest.approx(reference[name], rel=1e-6, abs=1e-9), name

    shifted = [{**batch, "nll": batch["nll"] + 1.0} for batch in cache]  # proves the cached values are what is read
    read = evaluate_lm(runner, scar, shifted, mode="strict_causal")
    assert read["base_ce"] == pytest.approx(reference["base_ce"] + 1.0)
    recomputed = evaluate_lm(runner, scar, shifted, mode="strict_causal", use_cached=False)
    assert recomputed["base_ce"] == pytest.approx(reference["base_ce"], rel=1e-6)


def test_calibration_records_live_on_the_config(model):
    scar = attach(model)
    record_calibration(scar, "gate", {"entropy_threshold": torch.tensor(0.93), "quantile": 0.5})
    record_calibration(scar, "tau_loop", {"tau_loop": 0.4})
    assert scar.config.calibration == {
        "gate": {"entropy_threshold": pytest.approx(0.93), "quantile": 0.5},
        "tau_loop": {"tau_loop": 0.4},
    }
    assert ScarConfig.from_dict(scar.config.to_dict()).tau_loop == scar.config.tau_loop  # the config still round-trips
