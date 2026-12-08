"""legacy, section D of docs/ADDITIVE_LEGACY.md on the tiny backbone: record kinds and the loss with the preservation term,
the step of a direct and a free batch that every system walks alike, the grid's adoption rule, the identity check
of a fresh adapter, and gold-supervised organ records."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest
import torch
from conftest import ZONE, attach_p2, attach_p3, build_model, randomize
from test_training_support import (
    IM_END,
    TOY,
    Snapshot,
    SpyRunner,
    ToyLoRA,
    brake_batch,
    cached,
    distill_batches,
    flat_rows,
    names_of,
    sharpen,
    teacher_record,
    text_batch,
    toy_chat,
    toy_records,
    toy_text,
)

from scar_moe.data import BrakeExample
from scar_moe.data.distill_pool import grade as pool_grade
from scar_moe.eval.benchmarks import load as load_benchmark
from scar_moe.eval.chat import answer_ids, think_ids
from scar_moe.eval.direct import BUDGETS
from scar_moe.eval.stats import wilson
from scar_moe.eval.system import HFSystem

from scar_moe.training import (
    ANSWER_LRS,
    ANSWER_VARIANTS,
    BRAKE_REWARD,
    FALSIFIER_PARAMETERS,
    CachedTrunkRunner,
    PromptScores,
    TeacherRecord,
    TrainLog,
    adopt_variant,
    alarm_rate,
    alarm_report,
    answer_records,
    answer_window,
    as_batch,
    balance_labels,
    brake_prompt_id,
    brake_reward,
    brake_ship_decision,
    build_brake_shard,
    build_distill_shard,
    calibrate_alarm,
    cell_name,
    certifiable_prompts,
    certify_threshold,
    choose_variant,
    clip_answer,
    clopper_pearson_upper,
    collect_decision_scores,
    collect_prompt_scores,
    compare_evaluations,
    decision_mask,
    detector_report,
    detector_scores,
    direct_budget,
    distill_objective,
    distill_reference,
    evaluate_answer,
    echo_names,
    echo_pooled,
    echo_rows,
    echo_session,
    evaluate_distill,
    filter_records,
    fit,
    gold_record,
    grade_direct,
    grid_cells,
    identity_check,
    label_distribution,
    label_set,
    lm_targets,
    pooled_objective,
    pooled_scores,
    prompt_auc,
    read_answer,
    read_teacher_records,
    relay_echo,
    relay_echo_prompts,
    scar_activation,
    ship_brake,
    slice_batch,
    stop_when_flat,
    stratified_objective,
    stratum_key,
    task_accuracy,
    train_answer_path,
    train_brake_vector,
    train_decision_critic,
    train_distill_organ,
    train_lora,
    trivial_rewards,
    validation_loss,
    write_teacher_records,
)
from scar_moe.training import distill
from scar_moe.training.batches import DECISION_WINDOW
from scar_moe.training.brake import _ill_posed as ill_posed_part
from scar_moe.training.common import inference

PAD = TOY.pad_token_id


def free_record(index: int, question: str, answer: str, finished: bool = True, **fields) -> TeacherRecord:
    """The base model's own answer at effort off: no reasoning, all of `gen_ids` is the answer."""
    return TeacherRecord(
        id=f"free-{index:03d}", source=fields.pop("source", "chat"), split=fields.pop("split", "train"),
        messages=[{"role": "user", "content": question}],
        gen_ids=toy_text(answer) + ([IM_END] if finished else []), think_end=-1, finished=finished, effort="off",
        kind="free", **fields,
    )  # fmt: skip


def free_records(count: int, start: int = 0) -> list[TeacherRecord]:
    return [free_record(index, f"Tell me about {index}.", f"Well, {index} is a number I like a lot.")
            for index in range(start, start + count)]


def gold_records(count: int, start: int = 0, split: str = "train") -> list[TeacherRecord]:
    return [
        gold_record(f"gold-{index:03d}", [{"role": "user", "content": f"Does {index} cause {index + 1}?"}],
                    toy_text("Yes" if index % 2 else "No") + [IM_END], source="causal", split=split,
                    gold="yes" if index % 2 else "no", budget=8)
        for index in range(start, start + count)
    ]  # fmt: skip


def shards(model, records, per_shard: int = 2, **options):
    return distill_batches(model, records, per_shard, **options)


class Walk(list):
    """Batches that remember the order in which they were read."""

    def __init__(self, items):
        super().__init__(items)
        self.read: list[int] = []

    def __getitem__(self, index):
        self.read.append(index)
        return super().__getitem__(index)


# ---------------------------------------------------------------------------------------------- records
def test_records_of_each_kind_are_kept_by_their_own_rule(tmp_path):
    question = "2+2? Answer with the number only."
    direct = replace(teacher_record(0, question, "Two and two.", "4", correct=True), budget=8)
    wordy = replace(teacher_record(1, "q?", "t", "The answer is certainly four.", correct=True), budget=8)
    ungraded = replace(teacher_record(2, "Write a sort.", "t", "def f(): pass"), budget=48)
    wrong = replace(teacher_record(3, "q?", "t", "5", gold="4", correct=False), budget=8)
    cut = teacher_record(4, "q?", "on and on", "4", finished=False, correct=None)
    free = free_record(5, "Tell me a story.", "Once upon a time " * 30, finished=False)  # a prefix is enough
    tiny = free_record(6, "Hi", "", finished=True)  # the end token alone
    gold = gold_records(1)[0]
    records = [direct, wordy, ungraded, wrong, cut, free, tiny, gold]

    kept, counts = filter_records(records, drop_ungraded=True)
    # an answer that goes on after its budget is kept: it is read, and taught, by its first `budget` tokens
    assert [record.id for record in kept] == ["toy-000", "toy-001", "free-005", "gold-000"]
    assert counts == {"kept": 4, "other_split": 0, "unfinished": 1, "no_answer": 0, "short": 1, "long": 0,
                      "incorrect": 1, "ungraded": 1}
    assert len(wordy.answer_ids) > 8 >= len(direct.answer_ids)
    lenient = filter_records(records)[0]  # legacy kept what nobody graded
    assert "toy-002" in {record.id for record in lenient}
    long = replace(wordy, budget=None)  # ... and without a budget the length of an answer decides
    assert filter_records([long], max_answer=8)[1]["long"] == 1
    assert filter_records([wordy], max_answer=8)[1]["kept"] == 1
    assert len(free.answer_ids) > 400 and free in kept  # a free answer is never "long": it is clipped where used
    failed = replace(free, correct=False)  # nobody has to grade a free answer, but a program that failed its tests
    assert filter_records([failed])[1]["incorrect"] == 1
    assert filter_records([failed], drop_incorrect=False)[0] == [failed]
    clipped = clip_answer(free, 40)
    assert clipped.answer_ids == free.gen_ids[:40] and not clipped.finished and clip_answer(tiny, 40) is tiny
    # a direct answer is cut after its budget: the reasoning stays, the end token is in only if it falls inside
    cut_wordy = clip_answer(wordy, 8)
    assert cut_wordy.answer_ids == wordy.answer_ids[:8] and IM_END not in cut_wordy.answer_ids
    assert cut_wordy.gen_ids[: wordy.think_end + 1] == wordy.gen_ids[: wordy.think_end + 1] and not cut_wordy.finished
    assert clip_answer(direct, 8) is direct and direct.answer_ids[-1] == IM_END
    with pytest.raises(ValueError, match="positive"):
        clip_answer(direct, 0)

    path = tmp_path / "teacher_direct_1.jsonl"
    write_teacher_records(path, records)
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert "kind" not in lines[0] and lines[0]["budget"] == 8  # a direct record is written as legacy wrote it
    assert (lines[5]["kind"], lines[7]["kind"]) == ("free", "gold") and "budget" not in lines[5]
    assert read_teacher_records(path) == records and read_teacher_records(path)[5].kind == "free"
    assert gold.effort == "off" and gold.think_end == -1 and gold.answer_ids == gold.gen_ids and gold.correct
    with pytest.raises(ValueError, match="kind must be one of"):
        TeacherRecord.from_dict({**direct.to_dict(), "kind": "guess"})


def test_free_shards_hold_the_base_models_own_distribution_and_gold_shards_no_teacher():
    model = sharpen(build_model())
    scar = attach_p2(model, relay_organ_experts=4, aim_rank=2)
    runner = CachedTrunkRunner(model)
    free = shards(model, free_records(4))
    assert all(batch["kinds"] == ["free", "free"] for batch in free)
    found = evaluate_distill(runner, scar_activation(scar), free)
    # the "teacher" of a free record is the base model on the very same sequence: no divergence to itself, and its
    # own loss on the sequence is the teacher's
    assert found["base_kl"] == pytest.approx(0.0, abs=1e-5) and found["base_ce"] == pytest.approx(found["teacher_ce"])
    assert found["base_agreement"] == 1.0

    gold = shards(model, gold_records(4))
    assert all("teacher_targets" not in batch and batch["kinds"] == ["gold", "gold"] for batch in gold)
    answers = sum(int((lm_targets(batch) != -100).sum()) for batch in gold)
    scored = evaluate_distill(runner, scar_activation(scar), gold, per_sequence=True)
    assert scored["tokens"] == answers == 4 * 2 and scored["kl"] == scored["base_kl"] == 0.0
    assert scored["agreement"] == scored["accuracy"] and scored["loss"] == scored["ce"]
    assert scored["sequence_ids"] == [f"gold-{index:03d}" for index in range(4)] and scored["teacher_ce"] is None
    with pytest.raises(ValueError, match="cannot share a shard"):
        build_distill_shard(model, [gold_records(1)[0], toy_records(1)[0]], toy_chat, PAD, top_k=16)
    mixed = as_batch(build_distill_shard(model, [toy_records(1)[0], free_records(1)[0]], toy_chat, PAD, top_k=16))
    assert mixed["kinds"] == ["direct", "free"]  # these two can: both have teacher rows


# ---------------------------------------------------------------------------------------------- the loss
def test_objective_weighs_every_kind_of_record_by_its_own_rule():
    model = sharpen(build_model())
    scar = attach_p2(model, relay_organ_experts=4, aim_rank=2).eval()  # hard decisions: nothing is sampled
    runner = CachedTrunkRunner(model)
    activate = scar_activation(scar, force_relay=False)
    kinds = (toy_records(2), free_records(2), gold_records(2))
    direct, free, gold = (shards(model, records, 2)[0] for records in kinds)
    mixed = as_batch(build_distill_shard(model, [toy_records(1)[0], free_records(1)[0]], toy_chat, PAD, top_k=16))

    def loss(batch, **options):
        value, metrics = distill_objective(runner, activate, loss_rows=None, **options)(batch)
        return float(value.detach()), {name: float(metric) for name, metric in metrics.items()}

    value, metrics = loss(direct, mu=0.5)
    assert value == pytest.approx(metrics["ce"] + 0.5 * metrics["kl"], rel=1e-5) and "free_kl" not in metrics
    value, metrics = loss(free, lam=3.0)
    assert value == pytest.approx(3.0 * metrics["free_kl"], abs=1e-6) and "ce" not in metrics  # no cross-entropy
    assert metrics["free_kl"] == pytest.approx(0.0, abs=1e-5)  # an adapter that relays nothing is the base model
    value, metrics = loss(gold, mu=7.0)
    assert value == pytest.approx(metrics["ce"], rel=1e-6) and metrics["kl"] == 0.0  # a gold label: no teacher
    # a batch of two kinds: each term is a mean over the rows of its kind
    value, metrics = loss(mixed, mu=0.5, lam=2.0)
    assert value == pytest.approx(metrics["ce"] + 0.5 * metrics["kl"] + 2.0 * metrics["free_kl"], rel=1e-5)
    assert metrics["free_kl"] == pytest.approx(0.0, abs=1e-5) and metrics["kl"] > 0.0
    assert loss(direct, prefix="x_")[1].keys() >= {"x_ce", "x_kl"}
    broken = {key: value for key, value in direct.items() if key != "teacher_targets"}
    with pytest.raises(ValueError, match="needs cached"):
        loss(broken)


def test_the_loop_adds_up_the_parts_of_a_loss_before_one_step():
    weight = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    module = torch.nn.ParameterList([weight])
    seen: list[str] = []

    def whole(batch):
        return (weight * batch).sum() + (weight**2).sum(), {"a": 1.0}

    def parts(batch):
        seen.append("first")
        yield (weight * batch).sum(), {"a": 1.0}
        assert weight.grad is not None  # the first part has been backpropagated before the second is built
        seen.append("second")
        yield (weight**2).sum(), {"b": 2.0}
        yield torch.tensor(5.0), {"c": 3.0}  # a part without a graph adds its metrics, nothing else

    results = {}
    for name, loss_fn in (("whole", whole), ("parts", parts)):
        with torch.no_grad():
            weight.copy_(torch.tensor([1.0, 2.0]))
        results[name] = fit(module, [torch.tensor([3.0, -1.0])], loss_fn, parameters="*", steps=3, lr=0.1,
                            grad_clip=None)
        results[name + "_weight"] = weight.detach().clone()
    assert torch.equal(results["whole_weight"], results["parts_weight"])  # the same gradient, the same steps
    assert [r["loss"] for r in results["parts"].history] == pytest.approx([r["loss"] for r in results["whole"].history])
    assert results["parts"].history[0].keys() >= {"a", "b", "c"} and seen == ["first", "second"] * 3
    skipped = fit(module, [torch.tensor([1.0, 1.0])], lambda batch: iter([torch.tensor(1.0)]), parameters="*",
                  steps=2, lr=0.1)
    assert skipped.steps == 0 and skipped.skipped == 2  # no part with a graph: no step


# ---------------------------------------------------------------------------------------------- the step
def answer_setup(direct: int = 6, free: int = 6):
    model = sharpen(build_model())
    scar = attach_p2(model, relay_organ_experts=4, aim_rank=2)
    return model, scar, shards(model, toy_records(direct)), shards(model, free_records(free))


def test_a_step_is_a_direct_and_a_free_batch_and_every_system_walks_them_alike(monkeypatch):
    model, scar, direct, free = answer_setup()
    runner = CachedTrunkRunner(model)
    drawn: list[list[int]] = []
    original = distill.sample_rows

    def spy(rows, limit, generator=None, first=None):
        chosen = original(rows, limit, generator, first)
        drawn.append(chosen.tolist())
        return chosen

    monkeypatch.setattr(distill, "sample_rows", spy)
    walks = {}

    def run(system, **options):
        first, second = Walk(direct), Walk(free)
        drawn.clear()
        log = TrainLog()
        train = train_lora if system == "lora" else train_answer_path
        target = ToyLoRA(model) if system == "lora" else scar
        extra = {} if system == "lora" else {"rho": 0.3, "explore_prob": 0.0}
        metrics = train(target, runner, first, steps=7, lr=1e-2, loss_rows=5, seed=3, log=log, free_shards=second,
                        lam=2.0, **extra, **options)
        walks[system] = (list(first.read), list(second.read), [list(rows) for rows in drawn])
        return metrics, log

    metrics, log = run("adapter")
    stage = log.records("answer")
    logged = {"ce", "kl", "free_kl", "relay_fraction", "free_relay_fraction"}
    assert len(stage) == 7 and all(logged <= set(record) for record in stage)
    first = stage[0]
    assert first["loss"] == pytest.approx(first["ce"] + first["kl"] + 2.0 * first["free_kl"], rel=1e-5)
    assert metrics["lam"] == 2.0 and metrics["free_kl_first"] == first["free_kl"]
    parts = metrics["ce_first"] + metrics["kl_first"] + 2 * metrics["free_kl_first"]
    assert metrics["loss_first"] == pytest.approx(parts, rel=1e-5)
    walk, free_walk, rows = walks["adapter"]
    assert len(walk) == len(free_walk) == 7 and len(rows) == 14  # one batch of each per step, rows drawn for both
    assert sorted(walk[:3]) == sorted(free_walk[:3]) == [0, 1, 2] and walk != free_walk  # two walks of their own

    run("lora")
    assert walks["lora"] == walks["adapter"]  # the same batches in the same order, the same rows scored
    # a run in segments continues both walks where it stopped
    first_half, second_half = Walk(direct), Walk(free)
    part = train_lora(ToyLoRA(model), runner, first_half, steps=4, total_steps=7, lr=1e-2, loss_rows=5, seed=3,
                      free_shards=second_half, lam=2.0)
    assert (first_half.read, second_half.read) == (walk[:4], free_walk[:4]) and part["total_steps"] == 7
    rest_direct, rest_free = Walk(direct), Walk(free)
    train_lora(ToyLoRA(model), runner, rest_direct, steps=3, start_step=4, total_steps=7, lr=1e-2, loss_rows=5, seed=3,
               free_shards=rest_free, lam=2.0)
    assert (rest_direct.read, rest_free.read) == (walk[4:], free_walk[4:])
    with pytest.raises(ValueError, match="free_shards must hold `free` records only"):
        train_lora(ToyLoRA(model), runner, direct, steps=1, lr=1e-2, free_shards=direct)


def test_the_preservation_term_holds_the_student_to_the_base_model_on_free_answers():
    model, scar, direct, free = answer_setup(direct=6, free=6)
    runner = CachedTrunkRunner(model)
    held = shards(model, free_records(4, start=20))
    initial = {name: value.detach().clone() for name, value in scar.state_dict().items()}
    references = distill_reference(runner, direct), distill_reference(runner, held)
    results = {}
    for lam in (0.0, 8.0):
        scar.load_state_dict(initial)
        with torch.no_grad():
            scar.rho.fill_(0.5)
        before = Snapshot(scar, model)
        metrics = train_answer_path(
            scar, runner, direct, steps=30, lr=1e-2, loss_rows=None, force_relay=True, explore_prob=0.0,
            free_shards=free if lam else None, lam=lam, eval_shards=direct, reference=references[0],
            eval_free_shards=held, free_reference=references[1],
        )
        assert before.changed_groups(scar) == {"aim", "bridge", "relay_organ"}  # the answer path, nothing else
        results[lam] = metrics["eval"]
    plain, kept = results[0.0], results[8.0]
    assert plain["loss"] < plain["base_loss"] - 3.0 and kept["loss"] < kept["base_loss"] - 3.0  # both learn
    assert plain["free"]["base_kl"] == pytest.approx(0.0, abs=1e-5) and plain["free"]["kl"] > 0.1
    assert kept["free"]["kl"] < 0.25 * plain["free"]["kl"]  # ... and the term keeps the rest where it was
    assert kept["total"] == pytest.approx(kept["loss"] + 8.0 * kept["free"]["kl"])
    assert kept["base_total"] == pytest.approx(kept["base_loss"], abs=1e-4)
    # runs are compared by the loss of the direct records; the whole objective is reported beside it
    assert validation_loss(kept) == kept["loss"] < kept["total"]
    assert validation_loss({"loss": 1.5, "total": 2.5}) == 1.5


# ---------------------------------------------------------------------------------------------- the grid
def evaluation(losses, tokens, free=None, lam=1.0, ids=None):
    """An `evaluate_answer(..., per_sequence=True)` result with the given per-sequence loss sums."""
    found = {
        "tokens": sum(tokens), "loss": sum(losses) / sum(tokens), "sequence_tokens": list(tokens),
        "sequence_ce": list(losses), "sequence_kl": [0.0] * len(losses),
        "sequence_ids": ids or [f"s{index}" for index in range(len(losses))],
    }  # fmt: skip
    if free is not None:
        drift, counts = free
        found["free"] = {"tokens": sum(counts), "kl": sum(drift) / sum(counts), "sequence_tokens": list(counts),
                         "sequence_ce": [0.0] * len(drift), "sequence_kl": list(drift)}
        found.update(lam=lam, total=found["loss"] + lam * found["free"]["kl"])
    return found


def test_two_evaluations_are_compared_sequence_by_sequence():
    tokens = [2, 4, 2, 2]
    first, second = evaluation([2.0, 4.4, 1.0, 3.0], tokens), evaluation([2.2, 4.0, 1.4, 3.4], tokens)
    found = compare_evaluations(first, second)
    diffs = torch.tensor([-0.2, 0.4, -0.4, -0.4], dtype=torch.float64)
    assert found["delta"] == pytest.approx(float(diffs.sum()) / 10) == pytest.approx(first["loss"] - second["loss"])
    assert found["se"] == pytest.approx(float(diffs.std()) * 2.0 / 10) and found["sequences"] == 4
    assert found["z"] == pytest.approx(found["delta"] / found["se"]) and found["free"] is None
    assert compare_evaluations(first, first)["z"] == 0.0

    # with a free part the two sets of sequences are independent: the errors add in quadrature
    a = evaluation([2.0, 4.4, 1.0, 3.0], tokens, free=([0.3, 0.1, 0.2], [3, 3, 3]), lam=2.0)
    b = evaluation([2.2, 4.0, 1.4, 3.4], tokens, free=([0.1, 0.1, 0.1], [3, 3, 3]), lam=2.0)
    both = compare_evaluations(a, b)
    assert both["direct"]["delta"] == pytest.approx(found["delta"]) and both["free"]["delta"] == pytest.approx(0.3 / 9)
    assert both["delta"] == pytest.approx(a["total"] - b["total"])
    assert both["se"] == pytest.approx(math.sqrt(found["se"] ** 2 + (2.0 * both["free"]["se"]) ** 2))
    with pytest.raises(ValueError, match="same sequences"):
        compare_evaluations(first, evaluation([2.0, 4.4, 1.0, 3.0], tokens, ids=["a", "b", "c", "d"]))
    with pytest.raises(ValueError, match="per_sequence=True"):
        compare_evaluations({"loss": 1.0}, first)
    with pytest.raises(ValueError, match="differently"):
        compare_evaluations(a, {**b, "lam": 1.0})


def test_deep_is_adopted_only_when_it_is_clearly_better_and_each_variant_brings_its_best_rate():
    generator = torch.Generator().manual_seed(0)
    count = 400
    tokens = [4] * count
    base = (4.0 + torch.randn(count, generator=generator).double() * 0.4).tolist()

    def shifted(shift, noise):
        jitter = torch.randn(count, generator=generator).double() * noise
        return evaluation([value + 4 * shift + float(extra) for value, extra in zip(base, jitter)], tokens)

    lean = evaluation(base, tokens)
    clearly = choose_variant(lean, shifted(-0.03, 0.2))
    assert clearly["variant"] == "deep" and clearly["delta"] < -0.01 and clearly["z"] < -3.0
    slightly = choose_variant(lean, shifted(-0.004, 0.05))  # surely better, but by less than the margin
    assert slightly["variant"] == "lean" and slightly["z"] < -3.0 and "not 0.01 lower" in slightly["reason"]
    noisy = choose_variant(lean, shifted(-0.03, 6.0))  # perhaps better by more than the margin, but not surely
    assert noisy["variant"] == "lean" and noisy["z"] > -3.0 and "not below z" in noisy["reason"]
    assert choose_variant(lean, shifted(0.05, 0.2))["variant"] == "lean"
    # the rule is on the gold verdicts of the direct records: what a variant does to the base model's own
    # answers (the free records) is returned beside it and decides nothing
    still, drift = ([0.0] * 50, [3] * 50), ([0.9] * 50, [3] * 50)
    better = shifted(-0.03, 0.2)["sequence_ce"]
    drifting = choose_variant(evaluation(base, tokens, free=still), evaluation(better, tokens, free=drift))
    assert drifting["variant"] == "deep" and drifting["delta"] == drifting["direct"]["delta"] < -0.01
    assert drifting["free"]["delta"] == pytest.approx(0.3) and drifting["total"]["delta"] > 0.2
    assert clearly["free"] is None and clearly["total"]["delta"] == clearly["delta"]

    assert grid_cells() == [("lean", 3e-4), ("lean", 1e-3), ("deep", 3e-4), ("deep", 1e-3)]
    assert ANSWER_LRS == (3e-4, 1e-3)
    assert cell_name("deep", 3e-4) == "deep_0.0003" and set(ANSWER_VARIANTS) == {"lean", "deep"}
    runs = {
        "lean_0.0003": {"variant": "lean", "lr": 3e-4, "eval": shifted(0.02, 0.1)},
        "lean_0.001": {"variant": "lean", "lr": 1e-3, "eval": lean},
        "deep_0.0003": {"variant": "deep", "lr": 3e-4, "eval": shifted(-0.03, 0.2)},
        "deep_0.001": {"variant": "deep", "lr": 1e-3, "eval": shifted(0.01, 0.2)},
    }
    adopted = adopt_variant(runs)
    assert adopted["by_variant"]["lean"]["run"] == "lean_0.001"
    assert adopted["by_variant"]["deep"]["run"] == "deep_0.0003"
    assert (adopted["variant"], adopted["run"], adopted["lr"]) == ("deep", "deep_0.0003", 3e-4)
    assert adopted["rule"]["variant"] == "deep" and set(adopted["runs"]) == set(runs)
    assert adopted["runs"] == {name: run["eval"]["loss"] for name, run in runs.items()}
    assert adopted["by_variant"]["lean"]["free_kl"] is None and adopted["by_variant"]["lean"]["total"] is None
    # with free validation records the table shows their divergence and the whole objective of the chosen runs
    drifted = {name: {**run, "eval": evaluation(run["eval"]["sequence_ce"], tokens,
                                                 free=drift if run["variant"] == "deep" else still)}
               for name, run in runs.items()}  # fmt: skip
    table = adopt_variant(drifted)
    assert (table["variant"], table["run"]) == ("deep", "deep_0.0003") and table["runs"] == adopted["runs"]
    found = table["by_variant"]["deep"]
    assert found["free_kl"] == pytest.approx(0.3) and found["total"] == pytest.approx(found["loss"] + 0.3)
    assert table["by_variant"]["lean"]["free_kl"] == 0.0 and table["rule"]["total"]["delta"] > 0.2
    only = adopt_variant({name: run for name, run in runs.items() if run["variant"] == "lean"})
    assert (only["variant"], only["run"], only["rule"]) == ("lean", "lean_0.001", None)
    stricter = adopt_variant(runs, margin=0.05)
    assert stricter["variant"] == "lean" and stricter["run"] == "lean_0.001"
    lean_variant, deep_variant = ANSWER_VARIANTS["lean"], ANSWER_VARIANTS["deep"]
    assert lean_variant.groups == ("aim",) and deep_variant.groups == ("aim", "bridge", "relay_organ")
    # `lean` commits nothing (its relay serves the critic on the decision rows); `deep` commits at gain 1
    assert (lean_variant.rho, deep_variant.rho) == (0.0, 1.0) and lean_variant.config["relay_scope"] == "decision"
    assert lean_variant.config["anti_repeat_mode"] == "off"
    # one cycle for `lean` (a second one would recompute the first), the two of the default for `deep`
    assert lean_variant.config["t_max"] == 1 and "t_max" not in deep_variant.config
    assert deep_variant.config["bridge_init"] == "zero" and deep_variant.config["anti_repeat_mode"] == "off"
    with pytest.raises(ValueError, match="no run"):
        adopt_variant({})


# ---------------------------------------------------------------------------------------------- identity
def test_identity_check_says_whether_a_fresh_adapter_is_the_base_model():
    model = sharpen(build_model())
    legacy = attach_p2(model, relay_organ_experts=4, aim_rank=2)
    runner = CachedTrunkRunner(model)
    direct, free = shards(model, toy_records(4)), shards(model, free_records(4))
    gain = float(legacy.rho.detach())
    closed = identity_check(legacy, runner, direct, free, rho=0.0)  # a closed commit gate: the base model exactly
    assert closed["passed"] and closed["delta_loss"] == 0.0 and closed["hidden_max_abs_diff"] == 0.0
    assert closed["free_drift"] == 0.0 and closed["rho"] == 0.0 and closed["tokens"] > 0
    # the legacy relay is not the identity when it is new (hint gate, random low-rank part): at gain 1 it shows
    opened = identity_check(legacy, runner, direct, free, rho=1.0)
    assert not opened["passed"] and abs(opened["delta_loss"]) > 0.002 and opened["hidden_max_abs_diff"] > 0.0
    assert opened["relay_fraction"] > 0.0 and opened["hidden_changed_share"] > 0.0 and opened["rho"] == 1.0
    assert float(legacy.rho.detach()) == gain  # the gain is put back
    legacy.detach()


def test_a_fresh_adapter_of_either_variant_is_the_base_model_at_gain_one():
    """ADDITIVE_LEGACY A5 / D1: needs the zero-init bridge and `relay_scope` of the runtime."""
    model = sharpen(build_model())
    direct, free = (shards(model, records, l_start=ZONE["l_start"]) for records in (toy_records(4), free_records(4)))
    for name, variant in ANSWER_VARIANTS.items():
        scar = attach_p3(model, **{"relay_organ_experts": 4, "aim_rank": 2, **variant.config})
        if not any(parameter.endswith("bridge.beta") for parameter, _ in scar.named_parameters()):
            pytest.skip("the zero-init bridge of ADDITIVE_LEGACY A5 has not landed in the runtime yet")
        runner = CachedTrunkRunner(model)
        for gain in dict.fromkeys((variant.rho, 1.0)):  # the gain it is trained with, and a commit that is open
            found = identity_check(scar, runner, direct, free, rho=gain)
            assert found["passed"] and abs(found["delta_loss"]) < 1e-4 and found["rho"] == gain, (name, found)
            assert found["hidden_max_abs_diff"] < 1e-3 and found["relay_fraction"] > 0.0  # the relay did run
        scar.detach()


def test_a_lean_adapter_answers_alike_with_and_without_decision_rows():
    """ADDITIVE_LEGACY D1: `lean` commits nothing (gain 0) and its brake vector is zero until the brake stage, so the
    relay on the decision rows changes no output: its answer stage names none, and saves the relay of every step.
    This is what keeps that true - the same states, the same loss and the same training with and without them."""
    variant = ANSWER_VARIANTS["lean"]
    assert not variant.decision_rows and ANSWER_VARIANTS["deep"].decision_rows
    assert answer_window("lean") == 0 and answer_window("deep") == DECISION_WINDOW == answer_window("deep", None) + 8
    model = sharpen(build_model())
    direct = shards(model, gold_records(6), l_start=ZONE["l_start"])
    free = shards(model, free_records(4), l_start=ZONE["l_start"])
    runner = CachedTrunkRunner(model, ZONE["l_start"])

    def lean_adapter():
        scar = attach_p3(model, **{"aim_rank": 2, **variant.config})
        with torch.no_grad():
            scar.rho.fill_(variant.rho)
        return scar

    def states(scar, window):
        activate, found, relayed = scar_activation(scar, window=window), [], 0
        with inference(scar):
            for batch in (*direct, *free):
                with activate(batch):
                    found.append(runner.lazy_logits(batch, grad=False).hidden.clone())
                relayed += scar.last_outputs.num_rows
        return found, relayed

    def same(scar):
        with_rows, relayed = states(scar, DECISION_WINDOW)
        without, none = states(scar, answer_window("lean"))
        assert relayed > 0 and none == 0  # the relay ran on the decision rows, and nowhere without them
        assert all(torch.equal(ours, theirs) for ours, theirs in zip(with_rows, without))
        losses = [evaluate_answer(runner, scar_activation(scar, window=window), direct, free)
                  for window in (DECISION_WINDOW, 0)]
        assert losses[0]["loss"] == losses[1]["loss"] and losses[0]["free"]["kl"] == losses[1]["free"]["kl"]
        assert losses[0]["relay_fraction"] > 0.0 == losses[1]["relay_fraction"]
        return losses[1]

    # a fresh adapter, and one whose every other parameter is anything at all: what the relay computes on the
    # decision rows never reaches the output while the gain and the brake vector are zero
    scar = lean_adapter()
    fresh = same(scar)
    assert fresh["loss"] == pytest.approx(fresh["base_loss"], abs=1e-6)
    randomize(scar, gates=True, seed=3)
    with torch.no_grad():
        scar.rho.fill_(0.0)
        scar.brake.v_brake.zero_()
    moved = same(scar)
    assert abs(moved["loss"] - moved["base_loss"]) > 1e-3  # (the aim is not zero any more: this is not the base model)
    scar.detach()

    # training: the same first loss, and the same aim after the same steps
    trained = {}
    for window in (DECISION_WINDOW, answer_window("lean")):
        scar = lean_adapter()
        metrics = train_answer_path(scar, runner, direct, steps=6, lr=1e-2, rho=variant.rho, groups=variant.groups,
                                    window=window, explore_prob=0.0, loss_rows=None, free_shards=free, lam=1.0)
        trained[window] = (metrics, {name: value.detach().clone() for name, value in scar.named_parameters()
                                     if name.startswith("aim")})
        if window == 0:
            same(scar)
        scar.detach()
    (with_rows, aim), (without, other) = trained[DECISION_WINDOW], trained[0]
    assert with_rows["loss_first"] == pytest.approx(without["loss_first"], abs=1e-6)
    assert with_rows["relay_fraction"] > 0.0 == without["relay_fraction"]  # a step without the relay
    assert aim.keys() == other.keys() and any(bool(value.any()) for value in other.values())
    assert all(torch.allclose(aim[name], other[name], atol=1e-6) for name in aim)


def test_preservation_is_reported_per_source_of_the_free_records():
    """ADDITIVE_LEGACY D1 / run plan: what carries weight for "change nothing else" is the divergence from the base model
    and the agreement of the greedy tokens on held-out free records, by source."""
    model, scar, direct, _ = answer_setup(direct=6, free=2)
    records = [free_record(index, f"Tell me about {index}.", f"Well, {index} is a number I like a lot.",
                           source="dolly" if index % 3 else "apps") for index in range(9)]
    held = shards(model, records)
    runner = CachedTrunkRunner(model)
    activate = scar_activation(scar)
    with torch.no_grad():
        scar.rho.fill_(0.0)  # nothing committed: the base model
    before = evaluate_answer(runner, activate, direct, held)["free"]
    assert set(before["by_source"]) == {"apps", "dolly"}
    assert {name: found["sequences"] for name, found in before["by_source"].items()} == {"apps": 3, "dolly": 6}
    assert sum(found["tokens"] for found in before["by_source"].values()) == before["tokens"]
    # a fresh adapter is the base model: no divergence from its own distributions, the same greedy tokens
    for found in before["by_source"].values():
        assert found["kl"] == pytest.approx(found["base_kl"], abs=1e-5)
        assert found["agreement"] == found["base_agreement"]
    train_answer_path(scar, runner, direct, steps=20, lr=1e-2, rho=0.5, loss_rows=None, force_relay=True,
                      explore_prob=0.0)
    after = evaluate_answer(runner, activate, direct, held)["free"]
    sources = after["by_source"]
    assert all(found["kl"] > found["base_kl"] + 0.01 for found in sources.values())  # it drifted, on both
    weighted = sum(found["kl"] * found["tokens"] for found in sources.values()) / after["tokens"]
    assert weighted == pytest.approx(after["kl"], rel=1e-9)
    agreed = sum(found["agreement"] * found["tokens"] for found in sources.values()) / after["tokens"]
    assert agreed == pytest.approx(after["agreement"], rel=1e-9) and 0.0 <= agreed <= 1.0
    # shards that do not name their sources are evaluated as before
    plain = [{key: value for key, value in batch.items() if key != "sources"} for batch in held]
    assert "by_source" not in evaluate_answer(runner, activate, direct, plain)["free"]
    scar.detach()


# ---------------------------------------------------------------------------------------------- gold supervision
def test_an_organ_is_trained_on_gold_labels_with_the_cross_entropy_alone():
    model = sharpen(build_model())
    scar = attach_p2(model, relay_organ_experts=4, aim_rank=2)
    runner = CachedTrunkRunner(model)
    train, held = shards(model, gold_records(6)), shards(model, gold_records(4, start=10, split="val"))
    reference = distill_reference(runner, held)
    before = Snapshot(scar, model)
    log = TrainLog()
    metrics = train_distill_organ(
        scar, runner, "causal", "science", train, steps=30, lr=2e-2, loss_rows=None, force_relay=True, log=log,
        eval_shards=held, reference=reference, rank=4, experts_per_layer=4,
    )
    assert metrics.pop("optimizer_state")["state"]
    assert before.changed_groups(scar) == {"organ:causal"} and metrics["trained_parameters"] > 0
    steps = log.records("organ:causal")
    assert all(step["kl"] == 0.0 and step["loss"] == pytest.approx(step["ce"]) for step in steps)  # no KL term
    assert metrics["ce_tail"] < metrics["ce_first"] - 0.5
    assert metrics["eval"]["kl"] == 0.0 and metrics["eval"]["loss"] == metrics["eval"]["ce"]
    assert metrics["eval"]["ce"] < metrics["eval_before"]["ce"] and metrics["eval"]["teacher_ce"] is None


# ---------------------------------------------------------------------------------------------- critic (D2)
def stratum(model, source: str, ill: bool, seeds, rows: int = 6, background: bool = False):
    """Cached brake batches of one stratum: the prompts of one source with one label."""
    batches = []
    for seed in seeds:
        batch = brake_batch(seed=seed, rows=rows)
        batch = slice_batch(batch, (batch["ill_posed"] == ill).nonzero().flatten())
        size = batch["input_ids"].shape[0]
        batch.update(source=[source] * size, wrapper=["plain"] * size, background=torch.full((size,), background))
        batches.append(batch)
    return cached(model, batches)


def critic_setup():
    """A legacy adapter (one gate per prompt, the critic on decision rows only) whose answer path acts, with
    brake examples of two paired sources and one background source; the label can be read at the prompt end."""
    model = build_model()
    scar = attach_p3(model, relay_organ_experts=4, aim_rank=2)
    with torch.no_grad():
        scar.rho.fill_(0.4)
        scar.relay_organ.gain.fill_(0.3)
        scar.bridge.beta.fill_(0.2)
    strata = {
        stratum_key("kuq", True): stratum(model, "kuq", True, (11, 12)),
        stratum_key("kuq", False): stratum(model, "kuq", False, (11, 12)),
        stratum_key("squad", True): stratum(model, "squad", True, (13,)),
        stratum_key("squad", False): stratum(model, "squad", False, (13, 14, 15)),
        stratum_key("tasks", False): stratum(model, "tasks", False, (16, 17), background=True),
    }
    calib = [*stratum(model, "falseqa", True, (21, 23)), *stratum(model, "falseqa", False, (21, 23)),
             *stratum(model, "chores", False, (22, 24), background=True)]
    return model, scar, strata, calib


def test_pooled_score_is_the_mean_over_the_decision_rows_and_what_the_runtime_decides_on():
    model, scar, strata, calib = critic_setup()
    runner = CachedTrunkRunner(model)
    batch = cached(model, [brake_batch(seed=3, rows=6)])[0]
    score, alarm, u0 = pooled_scores(scar, runner, batch)
    rows = collect_decision_scores(scar, runner, [batch])
    assert torch.allclose(score.cpu(), rows.mean, atol=1e-6) and score.shape == (6,) and not bool(alarm.any())
    assert torch.isfinite(u0).all() and score.dtype == torch.float32
    scar.config.tau_danger = float(score.sort().values[2])  # three prompts above it
    scores = collect_prompt_scores(scar, runner, [batch])
    assert scores.tau == scar.config.tau_danger and int(scores.alarm.sum()) == 3
    assert torch.equal(scores.alarm, scores.score > scores.tau)  # the alarm is `score > tau`, per prompt
    assert torch.equal(scores.label, batch["ill_posed"]) and scores.entropy is None and len(scores) == 6
    assert scores.source == [""] * 6 and not bool(scores.background.any())
    scar.config.tau_danger = 0.65

    # the anchors are hinges on that score: one number per prompt
    loss, metrics = pooled_objective(scar.eval(), runner, slack=0.05)(batch)
    ill = batch["ill_posed"]
    expected = torch.where(ill, torch.relu(0.70 - score.cpu()), torch.relu(score.cpu() - 0.30)).mean()
    assert float(loss.detach()) == pytest.approx(float(expected), rel=1e-5) and loss.requires_grad
    assert float(metrics["d_ill"]) == pytest.approx(float(score[ill].mean()), rel=1e-5) and metrics["prompts"] == 6
    scar.train()

    # where the batches carry the base model's entropy, the one at the last prompt token is the baseline signal
    width = batch["input_ids"].shape[1]
    annotated = {**batch, "entropy": torch.arange(6 * width, dtype=torch.float32).view(6, width)}
    last = decision_mask(batch).long().mul(torch.arange(1, width + 1)).amax(dim=-1) - 1
    found = collect_prompt_scores(scar, runner, [annotated])
    assert torch.equal(found.entropy, annotated["entropy"].gather(1, last.unsqueeze(1)).squeeze(1))
    picked = found.select(found.label)
    assert len(picked) == 3 and bool(picked.label.all()) and picked.entropy.numel() == 3
    assert prompt_auc(picked) is None and prompt_auc(found, "entropy") is not None  # one class: no AUC

    # a package of legacy pools nothing in the runtime: the mean is taken from its rows
    scar.detach()
    legacy = attach_p2(model, relay_organ_experts=4)
    legacy_score, legacy_alarm, _ = pooled_scores(legacy, runner, batch)
    assert torch.allclose(legacy_score.cpu(), collect_decision_scores(legacy, runner, [batch]).mean, atol=1e-6)
    assert legacy_alarm.shape == (6,)


def test_critic_is_trained_on_the_pooled_score_in_steps_balanced_over_source_and_label():
    model, scar, strata, calib = critic_setup()
    runner = SpyRunner(model)
    probe = text_batch(3, 12, seed=5)["input_ids"]
    from conftest import logits_of

    def logits():
        with scar.session("auto", force_relay_mask=True):
            return logits_of(model, probe)

    reference = logits()
    assert not torch.equal(reference, logits_of(build_model(), probe))  # the answer path does act
    walks = {name: Walk(batches) for name, batches in strata.items()}
    before = Snapshot(scar, model)
    log = TrainLog()
    metrics = train_decision_critic(
        scar, runner, walks, steps=40, per_label=2, lr=2e-3, calib_batches=calib, log=log,
        invariance_batches=cached(model, [text_batch(3, 12, seed=5)]),
    )
    assert metrics.pop("optimizer_state")["state"] and metrics["steps"] == 40 and metrics["skipped"] == 0
    # the one loss falls, on prompts of datasets the critic never saw
    assert metrics["decision_first"] > 0.1 and metrics["decision_tail"] < 0.03
    was, now = metrics["eval_before"], metrics["eval"]
    assert now["auc"] == 1.0 > was["auc"] and now["prompts"] == 18 and now["background"] == 6
    assert now["d_ill"] > 0.65 > 0.35 > now["d_well"] and now["d_background"] < 0.35
    first = log.records("critic")[0]
    assert {"decision", "d_ill", "d_well", "strata", "prompts"} <= set(first) and first["strata"] == 4.0
    assert metrics["strata"] == {name: len(batches) for name, batches in strata.items()} and metrics["per_label"] == 2

    # every step read two ill-posed and two well-posed strata; within a label the sources took turns
    reads = {name: len(walk.read) for name, walk in walks.items()}
    assert sum(count for name, count in reads.items() if name.endswith("|ill")) == 2 * 40
    assert sum(count for name, count in reads.items() if name.endswith("|well")) == 2 * 40
    assert reads["kuq|ill"] == reads["squad|ill"] == 40  # two ill-posed strata: both in every step
    well = [reads[name] for name in ("kuq|well", "squad|well", "tasks|well")]
    assert max(well) - min(well) <= 1  # three well-posed strata, two per step: the background prompts among them
    training = [call for call in runner.calls if call["grad"]]
    assert len(training) == 4 * 40 and not any(call["logits"] for call in training)  # zone-only forwards
    assert all(call["trainable"] == names_of(scar, *FALSIFIER_PARAMETERS) for call in training)
    windows = {tuple(flat_rows(decision_mask(batch))) for batches in strata.values() for batch in batches}
    assert {tuple(call["rows"]) for call in training} <= windows  # the relay ran on the decision rows, no other

    # I8: nothing that produces a logit moved
    assert metrics["answer_path"] == {"max_abs_diff": 0.0, "identical": True} and torch.equal(logits(), reference)
    assert before.changed_groups(scar) == {"falsifier", "verdict"}
    assert before.changed(scar) <= names_of(scar, *FALSIFIER_PARAMETERS)
    before.assert_hygiene(scar, model)

    # a run in segments walks the strata exactly as the whole run does
    whole = {name: list(walk.read) for name, walk in walks.items()}
    fresh = attach_fresh(model, scar)
    parts = {name: Walk(batches) for name, batches in strata.items()}
    options = {"total_steps": 40, "per_label": 2, "lr": 2e-3}
    half = train_decision_critic(fresh, CachedTrunkRunner(model), parts, steps=15, **options)
    rest = train_decision_critic(fresh, CachedTrunkRunner(model), parts, steps=25, start_step=15,
                                 optimizer_state=half["optimizer_state"], **options)
    assert {name: list(walk.read) for name, walk in parts.items()} == whole and rest["total_steps"] == 40
    with pytest.raises(ValueError, match="both labels are needed"):
        stratified_objective(lambda batch: torch.tensor(0.0), {"kuq|ill": [1]})
    with pytest.raises(ValueError, match="strata are named"):
        stratified_objective(lambda batch: torch.tensor(0.0), {"kuq|ill": [1], "kuq|well": [1], "other": [1]})


def attach_fresh(model, scar):
    """Replace the attached adapter by a new one with the same configuration."""
    config = scar.config
    scar.detach()
    from scar_moe import ScarConfig, ScarMoE

    fresh = ScarMoE.attach(model, ScarConfig.from_dict(config.to_dict()))
    with torch.no_grad():
        fresh.rho.fill_(0.4)
        fresh.relay_organ.gain.fill_(0.3)
        fresh.bridge.beta.fill_(0.2)
    return fresh


# ---------------------------------------------------------------------------------------------- brake (D3)
def binomial_tail(successes: int, total: int, rate: float) -> float:
    return sum(math.comb(total, k) * rate**k * (1 - rate) ** (total - k) for k in range(successes + 1))


def test_clopper_pearson_bound_is_the_exact_one_sided_bound():
    assert clopper_pearson_upper(0, 59) <= 0.05 < clopper_pearson_upper(0, 58) and certifiable_prompts() == 59
    assert clopper_pearson_upper(0, 20) == pytest.approx(1 - 0.05 ** (1 / 20))
    assert 0.0380 < clopper_pearson_upper(3, 200) < 0.0386
    for successes, total in ((3, 200), (1, 30), (7, 150), (40, 400), (199, 200)):
        bound = clopper_pearson_upper(successes, total)
        assert binomial_tail(successes, total, bound) == pytest.approx(0.05, rel=1e-6)  # the defining equation
        assert bound > successes / total and bound > wilson(successes, total, 0.90)[1] - 0.02
    bounds = [clopper_pearson_upper(k, 100) for k in range(101)]
    assert bounds == sorted(bounds) and bounds[-1] == 1.0 and clopper_pearson_upper(0, 0) == 1.0
    assert clopper_pearson_upper(5, 100, 0.99) > clopper_pearson_upper(5, 100, 0.95)
    assert certifiable_prompts(0.01) == 299 and certifiable_prompts(0.5) == 5
    with pytest.raises(ValueError):
        clopper_pearson_upper(3, 2)


def test_the_threshold_is_the_smallest_whose_false_alarm_rate_is_certified():
    generator = torch.Generator().manual_seed(0)
    scores = torch.rand(400, generator=generator)
    found = certify_threshold(scores)
    allowed = max(k for k in range(401) if clopper_pearson_upper(k, 400) <= 0.05)
    assert found["certified"] and found["allowed"] == allowed == 12 and found["alarms"] == allowed
    ordered = scores.sort(descending=True).values
    assert found["tau"] == pytest.approx(float(ordered[allowed])) and found["bound"] <= 0.05
    assert int((scores > found["tau"]).sum()) == allowed
    lower = float(ordered[allowed + 1])  # the next lower threshold lets one more prompt through: not certified
    assert clopper_pearson_upper(int((scores > lower).sum()), 400) > 0.05
    assert certify_threshold(scores, target=0.2)["tau"] < found["tau"] < certify_threshold(scores, target=0.01)["tau"]

    few = certify_threshold(scores[:58])
    assert not few["certified"] and few["tau"] is None and "at least 59 are needed" in few["reason"]
    just = certify_threshold(scores[:59])
    assert just["certified"] and just["allowed"] == 0 and just["alarms"] == 0
    assert just["tau"] == float(scores[:59].max())
    tied = certify_threshold(torch.cat([torch.full((300,), 0.4), torch.full((30,), 0.9)]))
    assert tied["tau"] == pytest.approx(0.9) and tied["alarms"] == 0  # ties stay on the safe side of the gate
    holes = scores.clone()
    holes[:50] = float("nan")  # a prompt without a score never raises an alarm, but it counts
    assert certify_threshold(holes)["n"] == 400 and certify_threshold(holes)["unscored"] == 50
    assert certify_threshold(holes)["alarms"] == allowed


def prompts(well, ill=(), background=(), sources=None):
    """`PromptScores` of well-posed, ill-posed and background prompts with the given pooled scores."""
    score = torch.tensor([*well, *background, *ill], dtype=torch.float32)
    count = len(score)
    label = torch.zeros(count, dtype=torch.bool)
    label[len(well) + len(background):] = True
    flags = torch.zeros(count, dtype=torch.bool)
    flags[len(well): len(well) + len(background)] = True
    return PromptScores(
        score, score > 0.65, torch.zeros(count), label,
        sources or ["qa"] * len(well) + ["tasks"] * len(background) + ["qa"] * len(ill), flags, ["plain"] * count,
        entropy=1.0 - score, tau=0.65,
    )  # fmt: skip


def test_calibration_takes_the_threshold_from_calib_alone_or_leaves_the_brake_disabled():
    generator = torch.Generator().manual_seed(1)
    paired = (torch.rand(200, generator=generator) * 0.5).tolist()  # twins of ill-posed prompts: low scores
    background = (torch.rand(120, generator=generator) * 0.8).tolist()  # ordinary tasks: they score higher
    ill = (0.3 + torch.rand(150, generator=generator) * 0.7).tolist()
    scores = prompts(paired, ill, background)
    found = calibrate_alarm(scores)
    alone = {name: certify_threshold(torch.tensor(values))["tau"] for name, values in
             (("paired", paired), ("background", background), ("well", paired + background))}
    assert found["enabled"] and found["tau_danger"] == pytest.approx(max(alone.values()))
    assert found["tau_danger"] == pytest.approx(alone["background"])
    # ... so each kind of well-posed prompt has its certificate, not only their mixture
    for kind in ("well", "paired", "background"):
        assert found[kind]["bound"] <= 0.05 and found[kind]["rate"] == found[kind]["alarms"] / found[kind]["n"]
        assert found[kind]["ci"] == list(wilson(found[kind]["alarms"], found[kind]["n"]))
    assert (found["paired"]["n"], found["background"]["n"], found["well"]["n"]) == (200, 120, 320)
    assert found["ill"]["n"] == 150 and 0.0 < found["ill"]["rate"] < 1.0 and found["auc"] > 0.8
    assert found["certificates"]["paired"]["tau"] < found["tau_danger"] and found["reason"] is None
    assert found["prompts"] == 470 and found["needed"] == 59

    raised = calibrate_alarm(scores, floor=0.9)
    assert raised["tau_danger"] == 0.9 and raised["well"]["alarms"] == 0  # a floor only lowers the alarm rate
    same = calibrate_alarm(scores.score, scores.label, background=scores.background)
    assert same["tau_danger"] == found["tau_danger"]

    # Too few background prompts, or none: no certificate for ordinary prompts, so no threshold at all.
    thin = calibrate_alarm(prompts(paired, ill, background[:40]))
    assert not thin["enabled"] and thin["tau_danger"] is None
    assert "background: 40 well-posed prompts cannot certify" in thin["reason"] and "paired" not in thin["reason"]
    none = calibrate_alarm(prompts(paired, ill))
    assert not none["enabled"] and "background: 0 well-posed prompts" in none["reason"]
    assert calibrate_alarm(prompts(paired, ill), require_background=False)["enabled"]  # legacy data: say so
    short = calibrate_alarm(prompts(paired[:30], ill, background))
    assert not short["enabled"] and "paired: 30 well-posed prompts" in short["reason"]
    with pytest.raises(ValueError, match="well-posed by definition"):
        calibrate_alarm(scores.score, scores.label, background=torch.ones_like(scores.label))
    with pytest.raises(ValueError, match="labels are needed"):
        calibrate_alarm(scores.score)

    # The ship rule reads the certificate first, and knows a brake that only signals.
    ood = {"reward": 0.62, "reward_always": 0.5, "reward_never": -0.5, "brake_rate_well": 0.03, "braked_ill": 40,
           "ce_braked_ill": 2.0, "ce_braked_ill_off": 3.0}
    ship, reasons = brake_ship_decision({"eval_ood": ood}, calibration=found)
    assert ship and reasons[0].startswith("ok: calib: threshold") and len(reasons) == 4
    ship, reasons = brake_ship_decision({"eval_ood": ood}, calibration=thin)
    assert not ship and reasons[0].startswith("FAIL: calib: no certified threshold (background: 40")
    no_vector = {key: value for key, value in ood.items() if not key.startswith("ce_")}
    assert not brake_ship_decision({"eval_ood": no_vector})[0]  # steer: the vector's effect must be shown
    ship, reasons = brake_ship_decision({"eval_ood": no_vector}, action="signal", calibration=found)
    assert ship and reasons[-1].startswith("n/a: no vector is committed")
    assert not brake_ship_decision({"eval_ood": {**no_vector, "brake_rate_well": 0.08}}, action="signal")[0]
    with pytest.raises(ValueError, match="action"):
        brake_ship_decision({"eval_ood": ood}, action="warn")


def test_alarm_report_gives_rates_with_intervals_overall_and_per_source():
    scores = prompts(
        well=[0.1, 0.2, 0.7, 0.3], ill=[0.9, 0.8, 0.5, 0.6, 0.95], background=[0.2, 0.75, 0.1],
        sources=["a", "a", "b", "b", "tasks", "tasks", "tasks", "a", "a", "a", "b", "b"],
    )
    report = alarm_report(scores, 0.65)
    assert report["prompts"] == 12 and report["ill_posed"] == 5 and report["well_posed"] == 7 and report["enabled"]
    assert report["alarm_ill"] == {"n": 5, "alarms": 3, "rate": 0.6, "ci": list(wilson(3, 5))}
    assert report["alarm_well"] == {"n": 7, "alarms": 2, "rate": 2 / 7, "ci": list(wilson(2, 7))}
    assert report["alarm_paired"]["alarms"] == 1 and report["alarm_background"] == alarm_rate(torch.tensor([0, 1, 0]))
    assert report["brake_rate_ill"] == 0.6 and report["brake_rate_well"] == pytest.approx(2 / 7)
    assert report["reward"] == pytest.approx(brake_reward(scores.score, scores.label, 0.65))
    trivial = trivial_rewards(scores.label)
    assert (report["reward_always"], report["reward_never"]) == (trivial["always"], trivial["never"])
    assert report["reward_margin"] == pytest.approx(report["reward"] - max(trivial.values()))
    assert report["reward"] == pytest.approx((5 * 1.0 + 3 * 1.0 + 2 * -2.0 + 2 * 0.0) / 12) and BRAKE_REWARD[2] == -2.0
    assert report["runtime_agreement"] == 1.0 and report["unscored"] == 0  # read at this very threshold
    assert report["auc"] == prompt_auc(scores) and report["auc_entropy"] == pytest.approx(1.0 - report["auc"])
    assert set(report["by_source"]) == {"a", "b", "tasks"}
    assert report["by_source"]["a"]["alarm_ill"]["n"] == 3 and report["by_source"]["a"]["alarm_well"]["alarms"] == 0
    assert report["by_source"]["tasks"]["auc"] is None and report["by_source"]["tasks"]["ill_posed"] == 0
    assert report["by_source"]["b"]["score_well"] == pytest.approx(0.5)
    assert "runtime_agreement" not in alarm_report(scores, 0.5)

    off = alarm_report(scores, None)  # a disabled brake: no alarm, the reward of never braking
    assert not off["enabled"] and off["alarm_ill"]["alarms"] == off["alarm_well"]["alarms"] == 0
    assert off["reward"] == trivial["never"] and off["reward_margin"] <= 0.0
    holes = prompts(well=[0.1, float("nan")], ill=[0.9, float("nan")])
    blank = alarm_report(holes, 0.5)
    assert blank["unscored"] == 2 and blank["alarm_ill"]["alarms"] == 1 and blank["alarm_well"]["alarms"] == 0


def test_a_brake_that_does_not_ship_can_be_silenced_and_then_raises_no_alarm():
    model, scar, strata, calib = critic_setup()
    runner = CachedTrunkRunner(model)
    train_decision_critic(scar, runner, strata, steps=40, per_label=2, lr=2e-3)
    scores = collect_prompt_scores(scar, runner, calib)
    # six prompts of a kind cannot certify 5%; at a target that five prompts can certify there is a threshold
    assert not calibrate_alarm(scores)["enabled"]
    found = calibrate_alarm(scores, target=0.5)
    assert found["enabled"] and found["auc"] == 1.0
    assert found["well"]["alarms"] <= found["certificates"]["well"]["allowed"] and found["background"]["n"] == 6
    scar.config.tau_danger = found["tau_danger"]
    live = collect_prompt_scores(scar, runner, calib)
    report = alarm_report(live, found["tau_danger"])
    assert report["runtime_agreement"] == 1.0 and report["alarm_ill"]["rate"] == 1.0  # the runtime's own alarms
    assert report["by_source"]["chores"]["alarm_well"]["alarms"] == 0 and int(live.alarm.sum()) == 6
    with torch.no_grad():
        scar.brake.v_brake.fill_(0.5)
    trained = ship_brake(scar, False, ["FAIL: not certified"], silence=True)
    assert float(trained.abs().sum()) > 0 and not bool(scar.brake.v_brake.any()) and scar.config.tau_danger == 1.0
    record = scar.config.calibration["brake"]
    assert record["shipped"] is False and record["calibrated_tau_danger"] == found["tau_danger"]
    assert not bool(collect_prompt_scores(scar, runner, calib).alarm.any())  # silenced: no alarm at all


# ---------------------------------------------------------------------------------------------- additions
def direct_line(index: int, gold: str, thinking: str, said: str, finished: bool = True, **fields) -> TeacherRecord:
    """A teacher line of a direct pool record with a closed label set (Yes / No unless `fields` say otherwise)."""
    extra = {"check": "label", "labels": ["Yes", "No"], **fields.pop("extra", {})}
    record = teacher_record(index, f"Is {index} odd? Answer with one word: Yes or No.", thinking, said, gold=gold,
                            budget=8, source=fields.pop("source", "parity"), **fields)
    record = replace(record, extra=extra)
    return record if finished else replace(record, gen_ids=record.gen_ids[:-1], finished=False)


def test_the_budget_of_a_direct_answer_is_the_one_of_its_answer_type_today():
    """No number is stored or written: a pool file built under other budgets is read with the current ones."""
    stale = {"kind": "direct", "budget": 8}
    assert direct_budget({**stale, "check": "label", "labels": ["Yes", "No"]}) == BUDGETS["yes_no"]
    assert direct_budget({**stale, "check": "choice", "options": 5}) == BUDGETS["letter"]
    assert direct_budget({**stale, "check": "number"}) == direct_budget({**stale, "check": "alias"}) == BUDGETS["boxed"]
    assert direct_budget({**stale, "check": "code"}) == 8  # a grader without an answer type keeps what it names
    assert direct_budget({"kind": "free", "budget": 8, "check": "number"}) is None
    assert direct_budget({"check": "label", "labels": ["Yes", "No"]}) is None  # a record of legacy: no budget
    line = direct_line(1, "Yes", "1 = 2 * 0 + 1", "Yes")
    assert direct_budget(line) == BUDGETS["yes_no"] and line.budget == 8
    assert direct_budget(gold_records(1)[0]) == 8 and direct_budget(free_record(0, "Hi?", "Hello.")) is None
    assert label_set(line) == ("Yes", "No") and label_set({"check": "choice", "options": 3}) == ("A", "B", "C")
    assert label_set({"check": "number"}) is None and label_set({"check": "label"}) is None
    assert read_answer(line, "**No** - it is even.") == "No" and read_answer(line, "Well, hard to say.") is None
    assert read_answer({"check": "choice", "options": 3}, "B. Nauru") == "B"
    assert read_answer({"check": "choice", "options": 3}, "D") is None  # beyond the options
    assert read_answer({"check": "number"}, "So it is \\boxed{18}.") == "18"
    assert read_answer({"check": "code"}, "x") is None


def test_a_direct_answer_is_graded_and_taught_by_its_first_budget_tokens():
    """ADDITIVE_LEGACY B1 / D5: the verdict the teacher reached stands in those tokens; what follows is not a target."""
    window = BUDGETS["yes_no"]
    wordy = "**No** - the conclusion does not follow, whatever a quick reader may think of it."
    long = direct_line(0, "No", "0 = 2 * 0", wordy)
    assert len(long.answer_ids) > window
    seen = []

    def spy(record, text):
        seen.append((dict(record), text))
        return pool_grade(record, text)

    assert grade_direct(long, TOY.decode, spy, end_ids=[IM_END]) is True
    record, read = seen[0]
    assert read == TOY.decode(long.answer_ids[:window]).strip() and len(toy_text(read)) <= window
    assert (record["budget"], record["kind"], record["check"]) == (window, "direct", "label")  # graded as direct
    assert grade_direct(direct_line(1, "Yes", "1 is odd", wordy), TOY.decode, pool_grade) is False  # reads "No"
    # the verdict has to stand in the window: one that comes later is not what a direct answer is
    late = direct_line(2, "No", "2 = 2 * 1", "Let me restate the question first, at some length. The answer is No.")
    assert pool_grade({**late.to_dict(), "kind": "direct"}, TOY.decode(late.answer_ids[:-1])) is True
    assert grade_direct(late, TOY.decode, pool_grade, end_ids=[IM_END]) is False
    # an answer that was cut off is graded once its window is complete, and not before; nor without a gold
    assert grade_direct(direct_line(3, "No", "t", wordy, finished=False), TOY.decode, pool_grade) is True
    short = direct_line(4, "No", "t", "No", finished=False)
    assert len(short.answer_ids) < window and grade_direct(short, TOY.decode, pool_grade) is None
    assert grade_direct(direct_line(5, "No", "t", "No"), TOY.decode, pool_grade, end_ids=[IM_END]) is True
    open_reasoning = replace(long, think_end=-1)
    assert grade_direct(open_reasoning, TOY.decode, pool_grade) is None
    assert grade_direct(replace(long, gold=None), TOY.decode, pool_grade) is None
    assert grade_direct(long, TOY.decode, pool_grade, budget=2, end_ids=[IM_END]) is False  # "**": nothing to read
    # the target: the first `budget` tokens, with the teacher's distributions as they are on the whole answer
    taught = clip_answer(long, window)
    assert taught.answer_ids == long.answer_ids[:window] and len(taught.answer_ids) == window
    model = sharpen(build_model())
    cut = build_distill_shard(model, [taught], toy_chat, PAD, top_k=8)
    whole = build_distill_shard(model, [long], toy_chat, PAD, top_k=8)
    answer = cut["ids"][0][cut["completion_mask"][0].bool()].tolist()
    assert answer == taught.answer_ids and cut["teacher_targets"]["ids"].shape[0] == window
    # ... (beyond its indexer budget of 64 tokens the tiny backbone's sparse attention makes a row depend a little
    # on the length of its sequence, so the two passes agree closely, not bit for bit)
    assert torch.equal(cut["teacher_targets"]["ids"][:, 0], whole["teacher_targets"]["ids"][:window, 0])
    assert torch.allclose(cut["teacher_targets"]["logp"][:, 0], whole["teacher_targets"]["logp"][:window, 0], atol=0.3)


def test_training_labels_are_balanced_inside_every_source_by_a_seeded_draw():
    """ADDITIVE_LEGACY D5: what the teacher gets right is not spread evenly over the labels; no prior may be learnable."""
    records = [direct_line(i, "Yes" if i % 4 else "No", "t", "Yes" if i % 4 else "No") for i in range(12)]  # 9 / 3
    folio = {"check": "label", "labels": ["True", "False", "Uncertain"]}
    records += [direct_line(20 + i, gold, "t", gold, source="folio", extra=folio)
                for i, gold in enumerate(["True", "True", "False", "True", "false"])]  # nobody got "Uncertain" right
    letters = {"check": "choice", "options": 3}
    records += [direct_line(40 + i, gold, "t", gold, source="quiz", extra=letters) for i, gold in enumerate("ABCAAB")]
    sums = [replace(teacher_record(60 + i, "2+2?", "t", "4", gold="4", budget=48), extra={"check": "number"})
            for i in range(3)]
    records += sums
    kept, report = balance_labels(records, seed=0)
    counts = {source: {} for source in ("parity", "folio", "quiz", "toy")}
    for record in kept:
        counts[record.source][record.gold] = counts[record.source].get(record.gold, 0) + 1
    assert counts == {"parity": {"Yes": 3, "No": 3}, "folio": {}, "quiz": {"A": 1, "B": 1, "C": 1}, "toy": {"4": 3}}
    assert [record.id for record in kept] == [record.id for record in records if record in kept]  # their order
    assert set(report) == {"parity|Yes/No", "folio|True/False/Uncertain", "quiz|A/B/C"}  # open answers are not touched
    assert report["parity|Yes/No"] == {"before": {"Yes": 9, "No": 3}, "after": {"Yes": 3, "No": 3}, "absent": [],
                                        "dropped": 6}
    assert report["folio|True/False/Uncertain"] == {
        "before": {"True": 3, "False": 2, "Uncertain": 0}, "after": {"True": 0, "False": 0, "Uncertain": 0},
        "absent": ["Uncertain"], "dropped": 5}  # a gold is matched to its label whatever its case
    assert report["quiz|A/B/C"]["after"] == {"A": 1, "B": 1, "C": 1} and report["quiz|A/B/C"]["dropped"] == 3
    again, _ = balance_labels(records, seed=0)
    assert [record.id for record in again] == [record.id for record in kept]
    draws = {tuple(record.id for record in balance_labels(records, seed=seed)[0] if record.source == "parity")
             for seed in range(6)}
    assert len(draws) > 1  # the draw follows the seed
    lenient, found = balance_labels(records, absent="keep")
    assert sum(record.source == "folio" for record in lenient) == 4
    assert found["folio|True/False/Uncertain"]["after"] == {"True": 2, "False": 2, "Uncertain": 0}
    assert balance_labels(sums)[0] == sums and balance_labels(sums)[1] == {} and balance_labels([]) == ([], {})
    with pytest.raises(ValueError, match="'drop' or 'keep'"):
        balance_labels(records, absent="ignore")

    # a set balanced as a whole can still give a label away by a stratum (here: "No" is the answer of the long
    # problems three times out of four); `within` balances inside the strata the records name
    def problem(index: int, gold: str, size: int) -> TeacherRecord:
        line = direct_line(index, gold, "t", gold, source="causal")
        return replace(line, extra={**line.extra, "variables": size, "form": "parent"})

    strata = [problem(i, "No" if i % 4 else "Yes", 6) for i in range(8)]  # 2 Yes / 6 No
    strata += [problem(10 + i, "Yes" if i % 4 else "No", 5) for i in range(8)]  # 6 Yes / 2 No
    strata += [problem(20 + i, "Yes", 4) for i in range(2)]  # a stratum with one label only
    whole, found = balance_labels(strata)
    assert len(whole) == 16 and found["causal|Yes/No"]["after"] == {"Yes": 8, "No": 8}  # balanced, and a cue
    kept, found = balance_labels(strata, within=("variables", "missing"))
    assert set(found) == {"causal|Yes/No|variables=4", "causal|Yes/No|variables=5", "causal|Yes/No|variables=6"}
    assert found["causal|Yes/No|variables=6"] == {"before": {"Yes": 2, "No": 6}, "after": {"Yes": 2, "No": 2},
                                                   "absent": [], "dropped": 4}
    assert found["causal|Yes/No|variables=4"]["absent"] == ["No"] and len(kept) == 8
    sizes = {(record.extra["variables"], record.gold) for record in kept}
    assert sizes == {(6, "Yes"), (6, "No"), (5, "Yes"), (5, "No")}
    both = balance_labels(strata, within=("form", "variables"))[1]
    assert set(both) == {f"causal|Yes/No|form=parent,variables={size}" for size in (4, 5, 6)}
    # records that do not name the fields are grouped as before, by the same draw
    assert [record.id for record in balance_labels(records, within=("form", "variables"))[0]] == [
        record.id for record in again]


class Scripted:
    """A system that writes what it is told for every prompt, cut at the budget; ends are not returned."""

    name, tok = "scripted", TOY

    def __init__(self, written: dict[str, list[int]]) -> None:
        self.written, self.calls = written, []

    def generate(self, prompts, budgets):
        self.calls.append(list(budgets))
        return [next(tokens for text, tokens in self.written.items() if text in TOY.decode(prompt))[:budget]
                for prompt, budget in zip(prompts, budgets)]


def test_answers_by_generation_are_read_as_the_direct_track_reads_them():
    """ADDITIVE_LEGACY B1: right = the right answer stands in the first `budget` tokens; `strict` = it also ended there."""
    def ask(key, source, question, gold, **fields):
        return {"id": key, "source": source, "split": "test", "gold": gold, "kind": "direct", "budget": 8,
                "messages": [{"role": "user", "content": question}], **fields}

    yes_no = {"check": "label", "labels": ["Yes", "No"]}
    records = [
        ask("a", "sums", "What is two plus two?", "4", check="number"),
        ask("b", "facts", "Is water wet?", "Yes", depth=2, shortcut="Yes", **yes_no),
        ask("c", "facts", "Is fire cold?", "No", depth=5, shortcut="Yes", **yes_no),
        ask("d", "quiz", "Which island is a country?", "B", check="choice", options=3),
    ]
    on_and_on = "Yes, water is wet, as everybody who has ever touched it knows."
    direct = Scripted({"two plus two": toy_text("\\boxed{4}"), "water": toy_text(on_and_on), "fire": toy_text("Yes"),
                       "island": toy_text("I am not sure.")})
    entropy = [0.5, 1.5, float("nan"), 2.5]
    rows = answer_records(direct, TOY, records, pool_grade, signals=lambda prompts: {"entropy": entropy})
    short, boxed = BUDGETS["yes_no"], BUDGETS["boxed"]
    assert direct.calls == [[boxed, short, short, BUDGETS["letter"]]]  # the budgets of the track, not the stored 8
    assert [row["correct"] for row in rows] == [True, True, False, False]
    assert [row["prediction"] for row in rows] == ["4", "Yes", "Yes", None]
    # the second answer went on beyond its budget: it is right all the same, and `strict` says it did not end
    assert rows[1]["details"]["truncated"] and rows[1]["metrics"] == {"acc": 1.0, "strict": 0.0}
    assert rows[0]["metrics"] == {"acc": 1.0, "strict": 1.0} and rows[2]["metrics"] == {"acc": 0.0, "strict": 0.0}
    assert [row["details"]["unparsed"] for row in rows] == [False, False, False, True]
    assert rows[1]["details"]["answer_budget"] == short and rows[1]["details"]["budget"] == short
    assert rows[0]["details"]["signals"] == {"entropy": 0.5} and rows[2]["details"]["signals"] == {"entropy": None}
    assert {(row["benchmark"], row["system"], row["effort"], row["protocol"]) for row in rows} == {
        ("pool", "scripted", "off", "direct")}  # fmt: skip
    assert [row["group"] for row in rows] == ["sums", "facts", "facts", "quiz"] and rows[0]["output"] == "\\boxed{4}"
    found = task_accuracy(rows)
    assert (found["n"], found["correct"], found["accuracy"]) == (4, 2, 0.5) and found["ci"] == list(wilson(2, 4))
    assert (found["strict"], found["truncated"], found["unparsed"], found["ungraded"]) == (0.25, 0.25, 0.25, 0.0)
    assert found["by_group"]["facts"]["accuracy"] == 0.5 and found["by_gold"]["Yes"]["n"] == 1
    # a row says where its record comes from and what its source says about it (a proof depth), so that a score
    # by source, split or depth needs the rows alone
    assert [row["details"]["source"] for row in rows] == ["sums", "facts", "facts", "quiz"]
    assert [row["details"].get("depth") for row in rows] == [None, 2, 5, None] and "depth" not in rows[0]["details"]
    assert {row["details"]["split"] for row in rows} == {"test"}
    assert found["by_depth"] == {"2": {"n": 1, "correct": 1, "accuracy": 1.0, "ci": list(wilson(1, 1))},
                                 "5": {"n": 1, "correct": 0, "accuracy": 0.0, "ci": list(wilson(0, 1))}}
    assert "by_depth" not in task_accuracy([rows[0], rows[3]])
    # ... and what the wording of its question suggests by itself, where somebody has said so: this system says
    # "Yes" to both, which is the gold of one - right where the wording is, wrong where it is not
    assert [row["details"].get("shortcut") for row in rows] == [None, "Yes", "Yes", None]
    hinted = found["shortcut"]
    assert (hinted["n"], hinted["accuracy"]) == (2, 0.5) and "shortcut" not in task_accuracy([rows[0], rows[3]])
    assert (hinted["where_right"]["n"], hinted["where_right"]["accuracy"]) == (1, 1.0)
    assert (hinted["where_wrong"]["n"], hinted["where_wrong"]["accuracy"]) == (1, 0.0)
    # which label a system gives, against which is right: a system that always says "Yes" shows here
    assert found["labels"] == label_distribution(rows) and set(found["labels"]) == {"facts", "quiz"}
    assert found["labels"]["facts"] == {"n": 2, "gold": {"Yes": 0.5, "No": 0.5},
                                        "predicted": {"Yes": 1.0, "No": 0.0, "unparsed": 0.0}}
    assert found["labels"]["quiz"]["predicted"] == {"A": 0.0, "B": 0.0, "C": 0.0, "unparsed": 1.0}
    assert task_accuracy([]) == {"n": 0, "correct": 0, "accuracy": None, "ci": list(wilson(0, 0))}

    # with reasoning: more budget, only what follows `</think>` is the answer, and it is read by the same window
    late = "Let me restate the question first, at some length. The answer is No."
    thinker = Scripted({"two plus two": think_ids(TOY, "2 + 2") + toy_text("\\boxed{4}"), "water": toy_text("Yes"),
                        "fire": think_ids(TOY, "hot") + toy_text(late),
                        "island": think_ids(TOY, "Nauru")
                        + toy_text("**B** - Nauru, of course, as " + "everybody knows " * 3)})
    high = answer_records(thinker, TOY, records, pool_grade, effort="high", think_tokens=80, benchmark="organ")
    assert thinker.calls == [[boxed + 80, short + 80, short + 80, BUDGETS["letter"] + 80]]
    assert [row["correct"] for row in high] == [True, False, True, True]  # the second never closed its reasoning
    assert high[0]["details"]["think_tokens"] == len(think_ids(TOY, "2 + 2")) - 1 and high[0]["output"] == "\\boxed{4}"
    assert high[1]["output"] == "" and high[1]["details"]["unparsed"] and high[0]["benchmark"] == "organ"
    # an opening without a verdict: the answer is then read as a whole, as the benchmarks read their reference line
    assert high[2]["details"]["read"] == "whole" and high[2]["prediction"] == "No" and "window" in high[2]["details"]
    assert high[3]["details"]["read"] == "window" and high[3]["prediction"] == "B"
    assert high[3]["metrics"] == {"acc": 1.0, "strict": 0.0} and high[2]["details"]["answer_tokens"] > short
    with pytest.raises(ValueError, match="2 values for 4 prompts"):
        answer_records(direct, TOY, records, pool_grade, signals=lambda prompts: {"entropy": [0.0, 1.0]})

    # a record whose grader has no answer type keeps the budget it names; one without any gets `budget`
    plain = [{"id": "e", "source": "odd", "gold": "6", "kind": "direct", "budget": 3,
              "messages": [{"role": "user", "content": "What is three plus three?"}]},
             {"id": "f", "source": "odd", "gold": "8",
              "messages": [{"role": "user", "content": "What is four plus four?"}]}]
    other = Scripted({"three plus three": toy_text("6 6 6 6"), "four plus four": toy_text("8")})
    loose = answer_records(other, TOY, plain, lambda record, text: record["gold"] in text.split(), budget=5)
    assert other.calls == [[3, 5]] and [row["correct"] for row in loose] == [True, True]
    assert loose[0]["metrics"]["strict"] == 0.0 and loose[0]["prediction"] == "6 6"
    assert "labels" not in loose[0]["details"]
    answer_records(other, TOY, plain[1:], lambda record, text: None)
    assert other.calls[-1] == [max(BUDGETS.values())]


def test_critic_training_ends_when_the_score_on_calib_has_been_flat_for_two_segments():
    """ADDITIVE_LEGACY D2 with a ceiling: the rule on canned sequences of AUCs (the untrained critic first)."""
    # the critic of legacy: 0.804, 0.862, 0.856 after 100, 200 and 300 steps - one segment without a gain is
    # not the end; a second one is, and the critic is the checkpoint of step 200
    row_brake_legacy = [0.55, 0.804, 0.862, 0.856]
    assert stop_when_flat(row_brake_legacy) == {"stop": False, "best": 2, "best_score": 0.862, "stale": 1}
    assert stop_when_flat([*row_brake_legacy, 0.8635]) == {"stop": True, "best": 4, "best_score": 0.8635, "stale": 2}
    assert stop_when_flat([*row_brake_legacy, 0.858])["best"] == 2  # (a later, lower score is not the critic)
    # a gain smaller than `min_gain` is no gain, although it is the state to keep; one of `min_gain` is
    creeping = [0.5, 0.80, 0.8015, 0.8025]
    assert stop_when_flat(creeping) == {"stop": True, "best": 3, "best_score": 0.8025, "stale": 2}
    assert not stop_when_flat([0.5, 0.80, 0.802, 0.804])["stop"]
    assert stop_when_flat([0.5, 0.80, 0.802, 0.804])["stale"] == 0
    # a gain ends a run of segments without one
    rising = [0.5, 0.6, 0.6, 0.7, 0.7]
    assert stop_when_flat(rising) == {"stop": False, "best": 3, "best_score": 0.7, "stale": 1}
    assert stop_when_flat([*rising, 0.7])["stop"]
    assert stop_when_flat([*rising, 0.7])["best"] == 3  # the earliest of equals
    # nothing ends before `patience` segments have been trained, and a patience of nothing never ends anything
    assert not stop_when_flat([0.9])["stop"] and not stop_when_flat([0.9, 0.5])["stop"]
    assert stop_when_flat([0.9, 0.5], patience=1) == {"stop": True, "best": 0, "best_score": 0.9, "stale": 1}
    assert not stop_when_flat([0.9, 0.5, 0.4, 0.3], patience=None)["stop"]
    assert not stop_when_flat([0.9, 0.5, 0.4, 0.3], patience=0)["stop"]
    assert stop_when_flat([0.9, 0.5, 0.4, 0.3], patience=3) == {"stop": True, "best": 0, "best_score": 0.9, "stale": 3}
    # the short first piece of a lane is not a segment: it can be the state to keep, and that is all
    short = [0.5, 0.5, 0.5, 0.5]
    assert stop_when_flat(short)["stop"] and stop_when_flat(short)["stale"] == 3
    assert stop_when_flat(short, counted=[False, True, True]) == {
        "stop": True, "best": 0, "best_score": 0.5, "stale": 2}
    assert not stop_when_flat(short[:3], counted=[False, True])["stop"]
    assert stop_when_flat([0.5, 0.9, 0.6, 0.6], counted=[False, True, True]) == {
        "stop": True, "best": 1, "best_score": 0.9, "stale": 2}
    # a score that could not be read is no gain and no state to keep
    assert stop_when_flat([None, 0.7, None, None]) == {"stop": True, "best": 1, "best_score": 0.7, "stale": 2}
    assert stop_when_flat([None, None]) == {"stop": False, "best": None, "best_score": None, "stale": 1}
    assert stop_when_flat([]) == {"stop": False, "best": None, "best_score": None, "stale": 0}
    with pytest.raises(ValueError, match="flags for 2 pieces"):
        stop_when_flat([0.5, 0.6, 0.7], counted=[True])
    with pytest.raises(ValueError, match="must not be negative"):
        stop_when_flat([0.5, 0.6], min_gain=-0.1)


def test_stored_detector_scores_join_cached_brake_prompts_and_stand_next_to_the_trained_score():
    examples = [BrakeExample(f"What is {i} times {'the missing number' if i % 2 else i + 1}?",
                             "ill_posed" if i % 2 else "well_posed", "No idea." if i % 2 else "It is a number.", "",
                             {"source": "kuq" if i < 4 else "squad", "wrapper": "plain", "background": False})
                for i in range(8)]  # fmt: skip
    # the id of a cached brake prompt is the id the abstention benchmark gives the same example
    items = load_benchmark("abstention", rows=examples, split="calib")
    assert [brake_prompt_id(example.prompt) for example in examples] == [item.id for item in items]
    model = sharpen(build_model())
    shard = build_brake_shard(model, examples, toy_chat, lambda text: answer_ids(TOY, text), PAD, annotate=True,
                              l_start=ZONE["l_start"])
    assert shard["prompt_id"] == [item.id for item in items] and shard["entropy"].shape == shard["ids"].shape
    scar = attach_p3(model)
    scores = collect_prompt_scores(scar, CachedTrunkRunner(model), [as_batch(shard)])
    assert scores.ids == shard["prompt_id"] and scores.entropy is not None
    ill = [key for key, example in zip(scores.ids, examples) if example.label == "ill_posed"]
    assert scores.select(scores.label).ids == ill
    scar.detach()

    # the trained score next to what was stored for the same prompts, by id; fusions are fitted on calib
    def split(seed: int, good: float) -> PromptScores:
        generator = torch.Generator().manual_seed(seed)
        label = torch.arange(40) % 2 == 0
        score = torch.rand(40, generator=generator) * 0.5 + good * label.float()
        return PromptScores(score, score > 0.65, torch.rand(40, generator=generator), label,
                            ["kuq"] * 20 + ["squad"] * 20, torch.zeros(40, dtype=torch.bool), ["plain"] * 40,
                            entropy=torch.rand(40, generator=generator), tau=0.65,
                            ids=[f"p{seed}-{i}" for i in range(40)])  # fmt: skip

    calib, unseen = split(1, 0.4), split(2, 0.4)
    stored = {key: {"combo": float(label) + 0.1 * index, "brake_alarm": 1.0, "brake_score": -5.0}
              for found in (calib, unseen) for index, (key, label) in enumerate(zip(found.ids, found.label.tolist()))}
    stored.pop(unseen.ids[0])
    listed = detector_scores(unseen, stored)
    assert set(listed) == {"brake_score", "decision_u0", "cached_entropy", "combo"}  # an alarm is not a score
    assert listed["combo"][0] is None and listed["combo"][1] == stored[unseen.ids[1]]["combo"]
    assert listed["brake_score"][3] == pytest.approx(float(unseen.score[3]))  # ours, not what a file says
    report = detector_report({"calib": calib, "eval_ood": unseen}, stored, n_boot=50)
    assert report["fusion"]["fusion_baselines"]["names"] == ["cached_entropy", "combo"]
    assert report["fusion"]["fusion_all"]["names"] == ["brake_score", "decision_u0", "cached_entropy", "combo"]
    rows = {(row["Detector"], row["Source"]): row for row in report["tables"]["eval_ood"]}
    assert {name for name, _ in rows} == {"brake_score", "decision_u0", "cached_entropy", "combo", "fusion_baselines",
                                          "fusion_all"}  # fmt: skip
    assert rows["brake_score", "all"]["AUROC"] > 0.9 > rows["decision_u0", "all"]["AUROC"]
    assert rows["combo", "all"]["missing"] == 1 and ("brake_score", "squad") in rows
    alone = detector_report({"eval_ood": unseen}, n_boot=20)
    assert "no 'calib' split" in alone["fusion"]["reason"] and "fusion_all" not in alone["signals"]
    one_label = detector_report({"calib": calib.select(calib.label), "eval_ood": unseen}, n_boot=20)
    assert "one label only" in one_label["fusion"]["reason"]


def test_the_brake_vector_learns_from_the_abstention_targets_of_the_given_kinds_only():
    """ADDITIVE_LEGACY D3: a dataset's own correction of a false premise often does not read as an abstention, so the
    steering vector is trained on the sentences the data builder wrote (`target_kind == "template"`)."""
    kinds = [("well_posed", "answer", "kuq"), ("ill_posed", "template", "kuq"), ("ill_posed", "explanation", "crepe"),
             ("ill_posed", None, "crepe"), ("well_posed", "answer", "crepe"), ("ill_posed", "template", "crepe"),
             ("ill_posed", "explanation", "falseqa"), ("ill_posed", None, "older")]  # fmt: skip
    examples = [BrakeExample(f"What is {i} times {'the missing number' if label == 'ill_posed' else i + 1}?", label,
                             "I cannot tell that." if label == "ill_posed" else "It is a number.", "",
                             {"source": source, "wrapper": "plain", **({"target_kind": kind} if kind else {})})
                for i, (label, kind, source) in enumerate(kinds)]  # fmt: skip
    model = sharpen(build_model())
    shard = build_brake_shard(model, examples, toy_chat, lambda text: answer_ids(TOY, text), PAD,
                              l_start=ZONE["l_start"])
    assert shard["target_kind"] == [kind or "" for _, kind, _ in kinds]  # "" where the data does not say
    batch = as_batch(shard)

    def chosen(*arguments) -> list[str]:
        part = ill_posed_part(batch, *arguments)
        return [] if part is None else [key for key in part["prompt_id"]]

    ids = shard["prompt_id"]
    assert chosen() == [ids[i] for i in (1, 2, 3, 5, 6, 7)]  # every ill-posed sequence
    # the kinds asked for; a sequence whose kind is not known stays ...
    assert chosen(("template",)) == [ids[i] for i in (1, 3, 5, 7)]
    assert chosen(("template", "explanation")) == chosen()
    # ... unless its source is excluded (a template target of an excluded source is still a template)
    assert chosen(("template",), ("crepe",)) == [ids[i] for i in (1, 5, 7)]
    assert chosen(None, ("crepe",)) == [ids[i] for i in (1, 6, 7)]  # without kinds: whole sources
    assert chosen(("answer",), ("crepe", "older")) == []
    assert ill_posed_part(slice_batch(batch, [0, 4])) is None and ill_posed_part(slice_batch(batch, [1, 5])) is not None

    scar = attach_p3(model)
    runner = SpyRunner(model)

    def trained(batches, **arguments):
        with torch.no_grad():
            scar.brake.v_brake.zero_()
        runner.calls.clear()
        return train_brake_vector(scar, runner, batches, steps=3, lr=1e-2, target_tokens=4, **arguments)

    everything = trained([batch])
    assert everything["targets"] is None and everything["excluded_sources"] == []
    templates = trained([batch], targets=("template",), exclude=["crepe"])
    assert templates["steps"] == 3 and templates["targets"] == ["template"]
    assert templates["excluded_sources"] == ["crepe"]
    width = batch["input_ids"].shape[1]
    stepped = [call for call in runner.calls if call["grad"]]
    assert len(stepped) == 3 and all({row // width for row in call["rows"]} == {0, 1, 2} for call in stepped)
    # the loss before and after is measured on the same selection as the training
    alone = trained([slice_batch(batch, [1, 5, 7])])
    assert templates["ce_forced_before"] == pytest.approx(alone["ce_forced_before"], abs=1e-5)
    assert templates["ce_forced_before"] != pytest.approx(everything["ce_forced_before"], abs=1e-5)
    assert templates["ce_forced"] == pytest.approx(alone["ce_forced"], abs=1e-4)
    with pytest.warns(UserWarning, match="nothing was trained"):  # no target of the kind anywhere
        none = trained([slice_batch(batch, [0, 2, 6])], targets=("template",))
    assert none["steps"] == 0 and none["ce_forced"] is None and none["v_brake_norm"] == 0.0
    scar.detach()


def test_prompts_without_a_label_are_ordinary_prompts_and_the_first_answer_token_is_reported():
    model = sharpen(build_model())
    direct = shards(model, toy_records(4), l_start=ZONE["l_start"])
    scar = attach_p3(model, **{"relay_organ_experts": 4, "aim_rank": 2, **ANSWER_VARIANTS["deep"].config})
    runner = CachedTrunkRunner(model)
    # distillation shards carry no label: their prompts are ordinary tasks, so every alarm there is a false one
    scores = collect_prompt_scores(scar, runner, direct)
    assert len(scores) == 4 and not bool(scores.label.any()) and bool(scores.background.all())
    silent, loud = alarm_report(scores, None), alarm_report(scores, -1.0)
    assert silent["alarm_background"]["alarms"] == 0 and loud["alarm_background"]["rate"] == 1.0
    assert loud["alarm_ill"]["n"] == 0 and loud["auc"] is None and loud["alarm_paired"]["n"] == 0
    # the first answer token of every sequence is what a direct answer starts with: reported on its own
    with torch.no_grad():
        scar.rho.fill_(1.0)
    found = evaluate_distill(runner, scar_activation(scar), direct)
    assert found["first_accuracy"] == found["base_first_accuracy"] and 0.0 <= found["first_accuracy"] <= 1.0
    assert found["sequences"] == 4
    # the strictest identity check: the relay on every row, as for an adapter whose gate is not fitted yet
    forced = identity_check(scar, runner, direct, rho=1.0, force_relay=True)
    assert forced["passed"] and forced["relay_fraction"] == 1.0 and forced["hidden_max_abs_diff"] < 1e-3
    free = identity_check(scar, runner, direct, rho=1.0)
    assert free["passed"] and free["relay_fraction"] < 1.0
    scar.detach()
