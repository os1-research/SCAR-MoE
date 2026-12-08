"""legacy, answer path: teacher records, token alignment, distillation shards, the distillation loop for the
adapter and for a plain LoRA, the commit-gain sweep and the paired evaluation, on the tiny backbone."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
from conftest import attach_p2, build_model, logits_of, randomize
from test_training_support import (
    IM_END,
    THINK_CLOSE,
    TOY,
    HeadSpy,
    Snapshot,
    SpyRunner,
    ToyLoRA,
    distill_batches,
    flat_rows,
    names_of,
    reference_tokenizer,
    sharpen,
    teacher_record,
    toy_chat,
    toy_records,
    toy_text,
)

from scar_moe.eval.chat import answer_ids, chat_ids, control_id, think_ids
from scar_moe.training import (
    ANSWER_GROUPS,
    CachedTrunkRunner,
    FullRunner,
    TeacherRecord,
    TrainLog,
    alignment,
    answer_batch,
    answer_groups,
    base_activation,
    build_distill_shard,
    capture_trunk,
    decision_mask,
    distill_objective,
    distill_reference,
    evaluate_distill,
    filter_records,
    isolation_report,
    lm_targets,
    organ_lock,
    prediction_mask,
    read_teacher_records,
    scar_activation,
    student_sequence,
    sweep_rho,
    teacher_sequence,
    token_entropy,
    token_nll,
    train_answer_path,
    train_distill_organ,
    train_lora,
    write_teacher_records,
)
from scar_moe.training import distill

PAD = TOY.pad_token_id


def mixed_records() -> list[TeacherRecord]:
    """Records whose questions, reasoning and answers differ in length, so that shards are padded."""
    return [
        teacher_record(0, "Why is the sky blue?", "Short waves scatter more.", "Blue light scatters most."),
        teacher_record(1, "2+2?", "Add them.", "4"),
        teacher_record(2, "Capital of France?", "It is a well known city, the capital.", "Paris, of course."),
    ]


# ---------------------------------------------------------------------------------------------- teacher records
def test_teacher_records_round_trip_and_are_filtered(tmp_path):
    good = toy_records(3)
    think = toy_text("thinking")
    unfinished = teacher_record(10, "q?", "t", "a b", finished=False)
    never_closed = replace(teacher_record(11, "q?", "on and on", "x y"), think_end=-1)  # no `</think>` was written
    empty = TeacherRecord("toy-012", "toy", "train", [{"role": "user", "content": "q?"}], [*think, THINK_CLOSE, IM_END],
                          len(think), True)  # the answer is the end-of-turn token alone
    long = teacher_record(13, "q?", "t", "word " * 90)  # 450 answer bytes, i.e. tokens
    wrong = teacher_record(14, "q?", "t", "It is 5.", gold="4", correct=False)
    right = teacher_record(15, "q?", "t", "It is 4.", gold="4", correct=True, split="val")
    direct = TeacherRecord("toy-016", "toy", "test", [{"role": "user", "content": "q?"}], [*toy_text("Four."), IM_END],
                           -1, True, effort="off")  # a teacher run with the reasoning off: all of it is the answer
    records = [*good, unfinished, never_closed, empty, long, wrong, right, direct]

    folder = tmp_path / "distill"
    first = folder / "teacher_1765000000.jsonl"
    assert write_teacher_records(first, records) == len(records)
    lines = [json.loads(line) for line in first.read_text().splitlines()]
    assert set(lines[0]) == {"id", "source", "split", "messages", "gen_ids", "think_end", "finished", "gold",
                             "correct", "effort"}
    # A restarted run: one prompt again, the unfinished one finished this time, a line the writer never completed.
    second = folder / "teacher_1765000999.jsonl"
    write_teacher_records(second, [good[0], replace(unfinished, finished=True)])
    with second.open("a") as handle:
        handle.write(json.dumps({**good[1].to_dict(), "id": "toy-050", "check": "number", "answer_text": "It is 2."}))
        handle.write('\n{"id": "toy-099", "messages": [{"role": "us')
    write_teacher_records(folder / "teacher_causal_1765000001.jsonl", toy_records(2, start=70))  # another set

    report: dict[str, int] = {}
    loaded = read_teacher_records(folder / "teacher_[0-9]*.jsonl", report)  # the main set only
    assert report == {"files": 2, "lines": len(records) + 4, "unreadable": 1, "duplicates": 2}
    by_id = {record.id: record for record in loaded}
    assert len(loaded) == len(records) + 1 and not any(name.startswith("toy-07") for name in by_id)
    assert by_id["toy-010"].finished  # a finished answer replaces the unfinished one; the first of two finished stays
    assert all(by_id[record.id] == record for record in records if record.id != "toy-010")
    assert by_id["toy-050"].extra == {"check": "number", "answer_text": "It is 2."}  # unknown keys are kept ...
    assert by_id["toy-050"].to_dict()["check"] == "number"  # ... and written again
    assert read_teacher_records([first, second]) == loaded and read_teacher_records(str(first))[0] == good[0]
    assert len(read_teacher_records(folder / "teacher_causal_*.jsonl")) == 2
    with pytest.raises(FileNotFoundError):
        read_teacher_records(folder / "missing.jsonl")

    kept, counts = filter_records(loaded)
    assert [record.id for record in kept] == ["toy-000", "toy-001", "toy-002", "toy-010", "toy-015", "toy-016",
                                              "toy-050"]
    assert counts == {"kept": 7, "other_split": 0, "unfinished": 0, "no_answer": 1, "short": 1, "long": 1,
                      "incorrect": 1, "ungraded": 0}  # (`ungraded` is a rule of legacy, off here)
    assert sum(counts.values()) == len(loaded)
    assert direct.answer_ids == direct.gen_ids and good[0].answer_ids == [*toy_text("It is 0."), IM_END]
    lenient, counts = filter_records(loaded, drop_incorrect=False, max_answer=1000, min_answer=1)
    assert {"toy-012", "toy-013", "toy-014"} <= {record.id for record in lenient} and counts["kept"] == 10
    val, counts = filter_records(loaded, split="val")
    assert [record.id for record in val] == ["toy-015"] and counts["other_split"] == len(loaded) - 1
    assert filter_records(records)[1]["unfinished"] == 1  # before the restart finished it
    with pytest.raises(ValueError, match="without"):
        TeacherRecord.from_dict({"id": "x", "messages": []})


def test_student_and_teacher_sequences_align_token_by_token():
    record = mixed_records()[0]
    answer = record.answer_ids
    assert answer == [*toy_text("Blue light scatters most."), IM_END]
    student, start = student_sequence(record, toy_chat)
    teacher, teacher_start = teacher_sequence(record, toy_chat)
    off, high = toy_chat(record.messages, "off"), toy_chat(record.messages, "high")
    assert student == off + answer and start == len(off)
    assert teacher == high + record.gen_ids and teacher_start == len(high) + record.think_end + 1
    assert TOY.decode(off[-2:]) == "<think></think>" and TOY.decode(high[-1:]) == "<think>"  # the chat protocol
    assert "set to off." in TOY.decode(off) and "set to high." in TOY.decode(high)
    # The answer occupies the end of both sequences, and each of its tokens is predicted from the same token: the
    # previous answer token, or `</think>` for the first one.
    for offset, token in enumerate(answer):
        assert student[start + offset] == teacher[teacher_start + offset] == token
        assert student[start + offset - 1] == teacher[teacher_start + offset - 1]
    assert student[start - 1] == teacher[teacher_start - 1] == THINK_CLOSE
    assert alignment(record, toy_chat) == {
        "student_tokens": len(student),
        "teacher_tokens": len(teacher),
        "answer_tokens": len(answer),
        "student_start": start,
        "teacher_start": teacher_start,
        "aligned": True,
        "same_predecessor": True,
    }

    # As batches: the positions whose logits are scored, and what they have to predict.
    batch, teacher_batch = answer_batch([(student, start)], PAD), answer_batch([(teacher, teacher_start)], PAD)
    rows = prediction_mask(batch)[0].nonzero().flatten()
    teacher_rows = prediction_mask(teacher_batch)[0].nonzero().flatten()
    assert rows.tolist() == list(range(start - 1, len(student) - 1))
    assert teacher_rows.tolist() == list(range(teacher_start - 1, len(teacher) - 1))
    assert lm_targets(batch)[0, rows].tolist() == lm_targets(teacher_batch)[0, teacher_rows].tolist() == answer
    assert decision_mask(batch)[0].nonzero().flatten().tolist() == list(range(start - 8, start))  # the prompt end

    direct = TeacherRecord("d", "toy", "train", record.messages, [*toy_text("Blue."), IM_END], -1, True, effort="off")
    assert student_sequence(direct, toy_chat) == teacher_sequence(direct, toy_chat)  # nothing to distil from
    broken = replace(record, think_end=len(record.gen_ids) - 1)  # `</think>` claimed at the very end: no answer
    assert not alignment(broken, toy_chat)["aligned"]
    with pytest.raises(ValueError, match="non-empty answer"):
        build_distill_shard(build_model(), [broken], toy_chat, PAD)

    padded = answer_batch([(student, start), (student[:start] + answer[:2], start)], PAD)
    assert padded["attention_mask"].sum(-1).tolist() == [len(student), start + 2]
    assert padded["completion_mask"].sum(-1).tolist() == [len(answer), 2] and padded["input_ids"][1, -1] == PAD


# ---------------------------------------------------------------------------------------------- shards
def test_sequences_are_the_reference_tokenizers_own_rendering_of_the_two_turns():
    """With the real tokenizer (skipped without a local copy): what the student and the teacher are built to read
    is, token for token, how the chat template itself renders the finished turn at effort `off` and `high`."""
    tok = reference_tokenizer()

    def chat(messages, effort):
        return chat_ids(tok, messages, effort)

    def rendered(messages, effort):
        ids = tok.apply_chat_template(
            messages, tools=[], add_generation_prompt=False, tokenize=True, reasoning_effort=effort
        )
        ids = ids["input_ids"] if hasattr(ids, "keys") else ids
        return [int(token) for token in (ids[0] if ids and isinstance(ids[0], (list, tuple)) else ids)]

    close, end = control_id(tok, "</think>"), control_id(tok, "<|im_end|>")
    question = [{"role": "user", "content": "A train leaves at 9:40 and arrives at 13:05. How long is the trip?"}]
    reasoning, answer = "From 9:40 to 13:05 is 3 hours 25 minutes, i.e. 205 minutes.", "The trip takes 205 minutes."
    generated = think_ids(tok, reasoning) + answer_ids(tok, answer)  # what the teacher writes after `<think>`
    record = TeacherRecord("gsm8k-00001", "gsm8k", "train", question, generated, generated.index(close), True)
    assert chat(question, "off")[-1] == close and chat(question, "high")[-1] == control_id(tok, "<think>")
    assert record.answer_ids == answer_ids(tok, answer) and record.answer_ids[-1] == end

    found = alignment(record, chat)
    assert found["aligned"] and found["same_predecessor"] and found["answer_tokens"] == len(record.answer_ids)
    student, start = student_sequence(record, chat)
    teacher, teacher_start = teacher_sequence(record, chat)
    turn = {"role": "assistant", "content": answer}
    whole = rendered([*question, {**turn, "reasoning_content": reasoning}], "high")
    plain = rendered([*question, turn], "off")
    assert teacher == whole[: len(teacher)] and student == plain[: len(student)]
    assert tok.decode(whole[len(teacher) :]) == tok.decode(plain[len(student) :]) == "\n"  # only the turn separator
    assert student[start:] == teacher[teacher_start:] == record.answer_ids
    batch = answer_batch([(student, start)], tok.pad_token_id)
    window = batch["input_ids"][0][decision_mask(batch, 8)[0]].tolist()
    assert window == student[start - 8 : start] and window[-1] == close and tok.decode(window[:1]) == "?"
    kept, counts = filter_records([record, replace(record, id="x", think_end=-1)])
    assert [item.id for item in kept] == ["gsm8k-00001"] and counts["no_answer"] == 1


def test_distill_shard_holds_the_trunk_state_and_the_teacher_distribution():
    model = sharpen(build_model())
    records = mixed_records()
    shard = build_distill_shard(model, records, toy_chat, PAD, l_start=3, top_k=8)
    students = [student_sequence(record, toy_chat) for record in records]
    lengths, answers = [len(ids) for ids, _ in students], [len(record.answer_ids) for record in records]
    assert len(set(lengths)) == 3 and shard["ids"].shape == (3, max(lengths)) and shard["l_start"] == 3
    for row, (ids, start) in enumerate(students):
        assert shard["ids"][row, : len(ids)].tolist() == ids and bool((shard["ids"][row, len(ids) :] == PAD).all())
        assert flat_rows(shard["completion_mask"][row : row + 1]) == list(range(start, len(ids)))
    assert shard["attention_mask"].sum(-1).tolist() == lengths
    assert shard["record_ids"] == ["toy-000", "toy-001", "toy-002"] and shard["sources"] == ["toy"] * 3

    trunk = capture_trunk(model, shard["ids"], shard["attention_mask"], 3)  # the state and the layer arguments
    assert torch.equal(shard["hidden"], trunk.hidden) and set(shard["layer_kwargs"]) == set(trunk.layer_kwargs)
    assert all(part.shape[0] == 3 for part in shard["layer_kwargs"]["position_embeddings"])

    # Teacher targets: the base model's distribution at the positions of the *teacher* sequence that predict the
    # answer, i.e. after it has read its own reasoning.
    targets, offsets = shard["teacher_targets"], shard["answer_offsets"]
    assert offsets.tolist() == [0, answers[0], answers[0] + answers[1], sum(answers)]
    assert targets["ids"].shape == targets["logp"].shape == (sum(answers), 8) and targets["temperature"] == 1.0

    def check(found, row, logits, start, stop):
        log_p = F.log_softmax(logits[start - 1 : stop - 1].float(), dim=-1)
        part = slice(int(offsets[row]), int(offsets[row + 1]))
        assert torch.allclose(found["logp"][part], log_p.topk(8).values, atol=1e-4)
        assert torch.allclose(log_p.gather(1, found["ids"][part]), found["logp"][part], atol=1e-4)
        assert torch.allclose(found["rest"][part], 1.0 - log_p.topk(8).values.exp().sum(-1), atol=1e-4)
        own = -log_p.gather(1, torch.tensor(records[row].answer_ids)[:, None]).squeeze(1)
        assert torch.allclose(found["nll"][part], own, atol=1e-4)  # the teacher's loss on its own answer

    teachers = [teacher_sequence(record, toy_chat) for record in records]
    together = answer_batch(teachers, PAD)  # one padded forward, as the builder runs it
    logits = logits_of(model, together["input_ids"], attention_mask=together["attention_mask"])
    for row, (ids, start) in enumerate(teachers):
        check(targets, row, logits[row], start, len(ids))
    student_log_p = F.log_softmax(logits_of(model, shard["ids"][:1, : lengths[0]])[0].float(), dim=-1)
    start = students[0][1]
    assert not torch.allclose(student_log_p[start - 1 : lengths[0] - 1].topk(8).values, targets["logp"][: answers[0]],
                              atol=1e-2)  # ... which is not what the student sees without the reasoning

    # Annotations for the gate and the exit probe: the base model on every position of the student sequence.
    full = FullRunner(model)({"input_ids": shard["ids"], "attention_mask": shard["attention_mask"]})
    assert torch.allclose(shard["entropy"], token_entropy(full), atol=1e-4)
    plain = {"input_ids": shard["ids"], "attention_mask": shard["attention_mask"]}
    assert torch.allclose(shard["nll"], token_nll(full, lm_targets(plain, full=True)), atol=1e-4)

    # The teacher pass may be cut into pieces under a token budget: here every teacher sequence runs alone. (The
    # tiny backbone's sparse attention keeps 64 tokens, so its logits depend a little on the padding of a longer
    # sequence; each piece is therefore checked against the forward it came from.)
    pieces = build_distill_shard(model, records, toy_chat, PAD, l_start=3, top_k=8, teacher_tokens=120)
    assert torch.equal(pieces["hidden"], shard["hidden"]) and torch.equal(pieces["answer_offsets"], offsets)
    for row, (ids, start) in enumerate(teachers):
        check(pieces["teacher_targets"], row, logits_of(model, torch.tensor([ids]))[0], start, len(ids))

    # An attached adapter is switched off for all of it, and its `l_start` is the default.
    scar = attach_p2(model, relay_organ_experts=4)
    randomize(scar, gates=True)
    labelled = build_distill_shard(model, records, toy_chat, PAD, top_k=8, annotate=False, domain=lambda record: 2)
    assert torch.equal(labelled["hidden"], shard["hidden"]) and labelled["l_start"] == 3
    assert torch.equal(labelled["teacher_targets"]["ids"], targets["ids"])
    assert torch.equal(labelled["teacher_targets"]["logp"], targets["logp"])
    assert labelled["domain"].tolist() == [2, 2, 2] and "entropy" not in labelled and "domain" not in shard
    with pytest.raises(ValueError, match="at least one"):
        build_distill_shard(model, [], toy_chat, PAD)


# ---------------------------------------------------------------------------------------------- the answer path
def answer_setup(count: int = 4, **adapter):
    model = sharpen(build_model())
    scar = attach_p2(model, **{"relay_organ_experts": 4, **adapter})
    return model, scar, distill_batches(model, mixed_records() + toy_records(count - 3, start=3))


def test_answer_path_distillation_lowers_the_loss_and_moves_only_the_answer_path():
    model, scar, train = answer_setup(aim_rank=2)
    runner = SpyRunner(model)
    reference = distill_reference(runner, train)
    runner.calls.clear()
    with torch.no_grad():
        scar.rho.fill_(0.3)  # e.g. by `sweep_rho`; the stage freezes the gain it finds
    before = Snapshot(scar, model)
    log = TrainLog()
    with HeadSpy(model) as spy:
        metrics = train_answer_path(
            scar, runner, train, steps=14, lr=1e-2, loss_rows=10, force_relay="answer", eval_shards=train,
            reference=reference, log=log,
        )
    state = metrics.pop("optimizer_state")
    assert metrics["steps"] == 14 and metrics["skipped"] == 0 and state["state"]
    assert metrics["loss_first"] == pytest.approx(metrics["ce_first"] + metrics["kl_first"], rel=1e-5)  # mu = 1
    assert log.series("answer", "loss")[0] == metrics["loss_first"] and len(log.records("answer")) == 14
    assert log.records("answer/summary")[0]["trained_parameters"] == metrics["trained_parameters"]
    assert "optimizer_state" not in log.records("answer/summary")[0]

    # Exactly the answer path moved, and the commit gain is still the frozen value, bit for bit.
    assert before.changed_groups(scar) == {"bridge", "relay_organ", "aim"} == set(ANSWER_GROUPS)
    assert not any(name.startswith(("falsifier.", "verdict.", "gate.", "exit_probe.", "brake.")) or name == "rho"
                   for name in before.changed(scar))
    assert torch.equal(scar.rho.detach(), torch.tensor(0.3)) and metrics["rho"] == pytest.approx(0.3)
    assert metrics["groups"] == ["bridge", "relay_organ", "aim"] == list(answer_groups(scar))
    groups = scar.parameters_by_group()
    assert metrics["parameters_by_group"] == {name: sum(p.numel() for p in groups[name]) for name in ANSWER_GROUPS}
    assert metrics["trained_parameters"] == sum(metrics["parameters_by_group"].values())
    before.assert_hygiene(scar, model)

    training = [call for call in runner.calls if call["grad"]]
    assert len(training) == 14 and all(call["logits"] and call["training"] for call in training)
    assert all(call["trainable"] == names_of(scar, *ANSWER_GROUPS) for call in training)
    by_rows = {tuple(flat_rows(prediction_mask(batch) | decision_mask(batch))) for batch in train}
    assert {tuple(call["rows"]) for call in training} == by_rows  # the answer positions and the decision rows
    assert all(not call["grad"] and not call["training"] for call in runner.calls if call not in training)
    scored = [rows for rows in spy.rows if rows == 10]
    assert len(scored) == 2 * 14 and max(spy.rows) <= sum(int(prediction_mask(b).sum()) for b in train)

    # Inference behaviour, paired with the base model on the same answer tokens.
    scored = sum(int(prediction_mask(b).sum()) for b in train)
    assert metrics["eval_before"]["tokens"] == metrics["eval"]["tokens"] == scored
    assert metrics["eval"]["loss"] < metrics["eval_before"]["loss"] - 0.5 and metrics["eval"]["delta_loss"] < -0.5
    assert metrics["eval"]["ce"] < metrics["eval_before"]["ce"] - 0.5 and metrics["eval"]["z_loss"] < -3.0
    assert metrics["eval"]["base_loss"] == metrics["eval_before"]["base_loss"]  # the reference never moves
    assert metrics["eval"]["relayed_answer_fraction"] == 1.0


def test_answer_path_guards_the_commit_gain_and_adapts_to_what_the_adapter_has():
    model, scar, train = answer_setup()
    runner = SpyRunner(model)
    assert answer_groups(scar) == ("bridge", "relay_organ") and answer_groups(scar, "bridge") == ("bridge",)
    with pytest.raises(ValueError, match="rho = 0"):  # nothing behind a closed gate could learn
        train_answer_path(scar, runner, train, steps=1)
    with pytest.raises(ValueError, match="frozen"):
        train_answer_path(scar, runner, train, steps=1, rho=0.2, groups=("bridge", "commit"))
    with pytest.raises(ValueError, match="frozen"):
        train_answer_path(scar, runner, train, steps=1, rho=0.2, groups=("bridge", "rho"))
    assert scar.rho.item() == 0.0  # a rejected call changes nothing
    with pytest.raises(ValueError, match="teacher_targets"):
        train_answer_path(scar, runner, [{key: value for key, value in train[0].items() if key != "teacher_targets"}],
                          steps=1, rho=0.2)
    with pytest.raises(ValueError, match="not attached"):
        train_answer_path(scar, CachedTrunkRunner(build_model(seed=1)), train, steps=1, rho=0.2)

    # The gate decides at inference; training relays what it would: the decision rows, plus exploration.
    before = Snapshot(scar, model)
    runner.calls.clear()
    metrics = train_answer_path(scar, runner, train, steps=3, rho=0.2, lr=1e-2, loss_rows=6, explore_prob=0.0,
                                relay_rows=5)
    assert before.changed_groups(scar) == {"bridge", "relay_organ"}  # the gain was set by the run that failed above
    assert scar.rho.item() == pytest.approx(0.2) and metrics["rho"] == pytest.approx(0.2)
    rows = [call["rows"] for call in runner.calls if call["grad"]]
    windows = {tuple(flat_rows(decision_mask(batch))) for batch in train}
    assert {tuple(found) for found in rows} <= windows  # 16 decision rows survive the cap of 5 relayed rows
    assert scar.config.relay_max_rows is None and scar.config.explore_prob == 0.05  # stage settings are undone
    assert metrics["relay_fraction"] == pytest.approx(16 / int(train[0]["attention_mask"].sum()), rel=0.1)

    bare = attach_p2(sharpen(build_model()))  # no relay organ, no aim: the bridge is the answer path
    assert answer_groups(bare) == ("bridge",)


def test_sweep_rho_is_training_free_and_keeps_the_best_positive_gain():
    model, scar, val = answer_setup()
    runner = CachedTrunkRunner(model)
    before = Snapshot(scar, model)
    reference = distill_reference(runner, val)
    result = sweep_rho(scar, runner, val, grid=(0.5, 0.0, 0.2), force_relay=True, reference=reference)
    table = result["table"]
    assert [row["rho"] for row in table] == [0.0, 0.2, 0.5] and result["previous"] == 0.0 and result["applied"]
    assert table[0]["delta_loss"] == 0.0 and table[0]["loss"] == table[0]["base_loss"]  # rho = 0 is the base model
    assert all(row["delta_loss"] != 0.0 and row["relayed_answer_fraction"] == 1.0 for row in table[1:])
    best = min(table[1:], key=lambda row: row["loss"])  # only a positive gain can be trained behind
    assert result["rho"] == best["rho"] and result["loss"] == best["loss"]
    assert scar.rho.item() == pytest.approx(result["rho"]) and before.changed(scar) == {"rho"}
    before.parameters["rho"] = scar.rho.detach().clone()
    before.assert_hygiene(scar, model)

    kept = sweep_rho(scar, runner, val, grid=(0.0, 0.4), apply=False)  # computes its own reference
    assert kept["rho"] == 0.4 and not kept["applied"] and kept["previous"] == pytest.approx(result["rho"])
    assert scar.rho.item() == pytest.approx(result["rho"])
    free = sweep_rho(scar, runner, val, grid=(0.0, 0.4), positive=False, force_relay=True)
    assert free["rho"] == min(free["table"], key=lambda row: (row["loss"], row["rho"]))["rho"]
    with pytest.raises(ValueError, match="no gain"):
        sweep_rho(scar, runner, val, grid=(0.0,))
    assert scar.rho.item() == pytest.approx(free["rho"])  # a failed sweep leaves the gain where it was


def test_distillation_is_deterministic_and_runs_in_segments():
    def run(segments, seed=0):
        model, scar, train = answer_setup(count=5)
        runner, log, state, done = CachedTrunkRunner(model), TrainLog(), None, 0
        for steps in segments:
            metrics = train_answer_path(
                scar, runner, train, steps=steps, rho=0.3, lr=1e-2, loss_rows=6, force_relay="answer", seed=seed,
                log=log, start_step=done, total_steps=sum(segments), optimizer_state=state,
            )
            state = metrics.pop("optimizer_state")
            done += steps
            assert all(int(entry["step"]) == done for entry in state["state"].values())  # the optimiser carries on
        return {name: value.clone() for name, value in scar.state_dict().items()}, log, metrics

    whole, log, metrics = run([6])
    again, _, _ = run([6])
    assert all(torch.equal(value, again[name]) for name, value in whole.items())  # the same adapter, bit for bit
    other, _, _ = run([6], seed=1)
    assert any(not torch.equal(value, other[name]) for name, value in whole.items())

    _, pieces, last = run([2, 4])
    assert [record["step"] for record in pieces.records("answer")] == list(range(6))
    assert pieces.series("answer", "lr_scale") == log.series("answer", "lr_scale")  # one schedule over the run
    scales = log.series("answer", "lr_scale")
    assert scales[0] == 1.0 and scales[-1] < scales[1] and min(scales) >= 0.1  # warm-up of one step, then the cosine
    assert pieces.series("answer", "loss")[:2] == log.series("answer", "loss")[:2]  # the first segment is the same
    assert last["start_step"] == 2 and last["total_steps"] == 6 and last["steps"] == 4 and metrics["total_steps"] == 6


# ---------------------------------------------------------------------------------------------- the LoRA baseline
def test_lora_baseline_trains_through_the_same_loop(monkeypatch):
    model, scar, train = answer_setup()
    runner = CachedTrunkRunner(model)
    drawn: list[tuple[int, list[int]]] = []
    original = distill.sample_rows

    def spy(rows, limit, generator=None, first=None):
        chosen = original(rows, limit, generator, first)
        drawn.append((rows.numel(), chosen.tolist()))
        return chosen

    monkeypatch.setattr(distill, "sample_rows", spy)
    log = TrainLog()
    train_answer_path(
        scar, runner, train, steps=10, rho=0.3, lr=1e-2, loss_rows=6, force_relay="answer", seed=3, log=log
    )
    adapter_draws, before = list(drawn), Snapshot(scar, model)
    drawn.clear()

    lora = ToyLoRA(model)
    initial = [parameter.detach().clone() for parameter in lora.parameters()]
    reference = distill_reference(runner, train)
    with HeadSpy(model) as head:
        metrics = train_lora(lora, runner, train, steps=10, lr=5e-2, loss_rows=6, seed=3, log=log, eval_shards=train,
                             reference=reference)
    assert metrics.pop("optimizer_state")["state"]
    # Same batches in the same order, the same answer positions scored, the same learning-rate curve.
    assert drawn == adapter_draws and len({count for count, _ in drawn}) > 1
    assert log.series("lora", "lr_scale") == log.series("answer", "lr_scale")
    assert head.rows.count(6) == 2 * 10 and metrics["steps"] == 10
    assert metrics["trained_parameters"] == sum(parameter.numel() for parameter in lora.parameters())
    assert all(not torch.equal(now, was) for now, was in zip(lora.parameters(), initial))  # A and B both moved
    assert all(parameter.grad is None and parameter.requires_grad for parameter in lora.parameters())
    assert metrics["eval"]["loss"] < metrics["eval_before"]["loss"] - 0.2 and metrics["eval"]["z_loss"] < -2.0
    assert metrics["eval_before"]["delta_loss"] == 0.0  # B starts at zero: the LoRA is the base model
    assert metrics["eval"]["relayed_answer_fraction"] == 0.0  # the attached adapter was switched off throughout
    assert before.changed(scar) == set() and scar.last_outputs is None
    before.assert_hygiene(scar, model)
    with lora.active():  # the deltas act only while the LoRA is active
        active = runner.lazy_logits(train[0]).hidden
    with scar.session("off"):
        assert not torch.equal(active, runner.lazy_logits(train[0]).hidden)

    scar.detach()  # the baseline needs no adapter at all, and nobody has frozen the backbone for it
    assert all(parameter.requires_grad for parameter in model.parameters())
    bare = CachedTrunkRunner(model, 3)
    alone = train_lora(ToyLoRA(model, seed=1), bare, train, steps=2, lr=1e-2, loss_rows=6, seed=3)
    assert alone["steps"] == 2 and all(parameter.grad is None for parameter in model.parameters())
    assert all(parameter.requires_grad for parameter in model.parameters())  # as it was found


def test_plain_lora_of_the_eval_package_trains_through_the_same_loop():
    lora_module = pytest.importorskip("scar_moe.eval.lora")
    model, scar, train = answer_setup()
    runner = CachedTrunkRunner(model)
    base = {name: value.clone() for name, value in model.state_dict().items()}
    lora = lora_module.PlainLoRA(model, rank=2)
    count = sum(parameter.numel() for parameter in lora.parameters())
    metrics = train_lora(lora, runner, train, steps=5, lr=1e-2, loss_rows=6, eval_shards=train)
    assert metrics["trained_parameters"] == count == lora.num_parameters
    assert metrics["loss_tail"] < metrics["loss_first"] and metrics["eval"]["delta_loss"] < 0.0
    assert all(torch.equal(value, base[name]) for name, value in model.state_dict().items())
    assert all(parameter.grad is None and not parameter.requires_grad for parameter in model.parameters())
    assert scar.rho.item() == 0.0


# ---------------------------------------------------------------------------------------------- evaluation
def manual_rows(runner, activate, batch):
    """Per answer token `(nll, kl, top1)` from the full logits tensor: the reference for the lazy evaluation."""
    with torch.no_grad(), activate(batch):
        logits = runner(batch).float()
    rows = prediction_mask(batch).flatten().nonzero().flatten()
    log_s = F.log_softmax(logits.flatten(0, 1)[rows], dim=-1)
    labels = lm_targets(batch).flatten()[rows]
    teacher = batch["teacher_targets"]
    inside = log_s.gather(1, teacher["ids"])
    kl = (teacher["logp"].exp() * (teacher["logp"] - inside)).sum(-1)
    rest_s = torch.log1p(-inside.exp().sum(-1).clamp_max(1.0 - 1e-7))
    kl = kl + teacher["rest"] * (teacher["rest"].clamp_min(1e-30).log() - rest_s)
    return -log_s.gather(1, labels[:, None]).squeeze(1), kl, log_s.argmax(-1), labels, teacher["ids"][:, 0]


def test_evaluate_distill_pairs_every_answer_token_with_the_base_model():
    model, scar, val = answer_setup()
    randomize(scar, gates=True)  # an adapter that changes the logits
    scar.train()  # the evaluation measures inference behaviour and puts the mode back
    runner = CachedTrunkRunner(model)
    activate = scar_activation(scar, force_relay=True)
    with HeadSpy(model) as spy:
        result = evaluate_distill(runner, activate, val, chunk=7)
    assert scar.training and max(spy.rows) <= 7  # the LM head only ever sees answer rows, a chunk at a time
    scar.eval()
    base = [manual_rows(runner, base_activation(scar), batch) for batch in val]
    system = [manual_rows(runner, activate, batch) for batch in val]
    nll, kl, top1, labels, teacher = (torch.cat([rows[index] for rows in system]) for index in range(5))
    base_nll, base_kl, base_top1 = (torch.cat([rows[index] for rows in base]) for index in range(3))
    count = nll.numel()
    assert result["tokens"] == count == sum(spy.rows) // 2 and result["sequences"] == 4

    def close(name, value, tolerance=1e-4):
        assert result[name] == pytest.approx(float(value), abs=tolerance), name

    close("ce", nll.mean())
    close("kl", kl.mean(), 1e-3)
    close("loss", nll.mean() + kl.mean(), 1e-3)
    close("base_ce", base_nll.mean())
    close("base_kl", base_kl.mean(), 1e-3)
    close("agreement", (top1 == teacher).float().mean())
    close("base_agreement", (base_top1 == teacher).float().mean())
    close("accuracy", (top1 == labels).float().mean())
    diff = (nll - base_nll).double()
    close("delta_ce", diff.mean())
    close("delta_ce_se", diff.std() / math.sqrt(count))
    close("z_ce", diff.mean() / (diff.std() / math.sqrt(count)), 1e-2)
    sizes = [int(prediction_mask(batch).sum(-1)[row]) for batch in val for row in range(batch["input_ids"].shape[0])]
    means = torch.stack([part.mean() for part in diff.split(sizes)])
    close("delta_ce_sequence", means.mean())
    close("z_ce_sequence", means.mean() / (means.std() / math.sqrt(len(sizes))), 1e-2)
    gained = int(((top1 == teacher) & (base_top1 != teacher)).sum())
    lost = int(((top1 != teacher) & (base_top1 == teacher)).sum())
    assert (result["agreement_gained"], result["agreement_lost"]) == (gained, lost)
    assert result["teacher_ce"] == pytest.approx(float(torch.cat([b["teacher_targets"]["nll"] for b in val]).mean()))
    assert result["relayed_answer_fraction"] == 1.0 and result["relayed_delta_ce"] == pytest.approx(result["delta_ce"])
    assert result["relay_fraction"] == 1.0 and result["active_param_multiple"] > 1.0  # the relay's cost, as measured

    reference = distill_reference(runner, val)
    assert len(reference) == 2 and reference.nll[0].numel() == int(prediction_mask(val[0]).sum())
    assert evaluate_distill(runner, activate, val, reference=reference) == result  # the base pass can be reused
    same = evaluate_distill(runner, base_activation(scar), val, reference=reference)
    assert same["delta_ce"] == same["delta_kl"] == same["z_ce"] == 0.0 and same["agreement_gained"] == 0
    assert same["ce"] == result["base_ce"] and "relay_fraction" not in same and same["relayed_answer_fraction"] == 0.0
    part = evaluate_distill(runner, scar_activation(scar, force_relay=False), val[:1], reference=None)
    assert 0.0 < part["relayed_answer_fraction"] < 0.5  # the decision rows alone: one answer row per sequence
    assert evaluate_distill(runner, activate, []) == {"tokens": 0, "sequences": 0}
    with pytest.raises(ValueError, match="reference covers 2 shards"):
        evaluate_distill(runner, activate, val[:1], reference=reference)
    with pytest.raises(ValueError, match="teacher_targets"):
        evaluate_distill(runner, activate, [{k: v for k, v in val[0].items() if k != "teacher_targets"}])

    # The objective of a training step is the same loss on the sampled positions.
    scar.train()
    loss, parts = distill_objective(runner, activate, mu=0.5, loss_rows=None)(val[0])
    first_nll, first_kl = system[0][0], system[0][1]
    assert loss.requires_grad and set(parts) == {"ce", "kl", "relay_fraction"}
    assert parts["relay_fraction"] == 1.0 and float(parts["kl"]) > 0.0
    assert float(loss.detach()) == pytest.approx(float(parts["ce"]) + 0.5 * float(parts["kl"]), rel=1e-5)
    assert float(parts["ce"]) == pytest.approx(float(first_nll.mean()), abs=0.5)  # soft halting, same order


# ---------------------------------------------------------------------------------------------- the domain organ
def test_a_domain_organ_is_distilled_alone_and_can_be_locked_out_exactly():
    model = sharpen(build_model(num_experts=32))
    scar = attach_p2(model, relay_organ_experts=4, domains=["logic", "code", "causal"])
    with torch.no_grad():
        scar.rho.fill_(0.3)
    train = distill_batches(model, mixed_records() + toy_records(1, start=3))
    runner = SpyRunner(model)
    reference = distill_reference(runner, train)
    plain = evaluate_distill(runner, scar_activation(scar), train, reference=reference)
    before = Snapshot(scar, model)
    runner.calls.clear()
    log = TrainLog()
    metrics = train_distill_organ(
        scar, runner, "causal", "causal", train, steps=12, lr=1e-2, loss_rows=10, eval_shards=train,
        reference=reference, log=log, rank=4, experts_per_layer=3,
    )
    assert metrics.pop("optimizer_state")["state"]
    assert before.changed_groups(scar) == {"organ:causal"}  # everything else is exactly as the stages left it
    assert all(name.startswith("organs.causal.") for name in before.changed(scar))
    assert metrics["loss_tail"] < metrics["loss_first"] - 0.2
    assert metrics["eval"]["loss"] < metrics["eval_before"]["loss"] - 0.2
    assert (metrics["organ"], metrics["domain"], metrics["mode"]) == ("causal", "causal", "core=causal")
    assert (metrics["rank"], metrics["experts_per_layer"], metrics["top_k"]) == (4, 3, 2)
    assert metrics["layers"] == [3, 4, 5, 6]  # the relay zone
    assert metrics["trained_parameters"] == sum(p.numel() for p in scar.parameters_by_group()["organ:causal"])
    assert len(log.records("organ:causal")) == 12 and log.records("organ:causal/summary")[0]["organ"] == "causal"
    training = [call for call in runner.calls if call["grad"]]
    assert len(training) == 12 and all(call["trainable"] == names_of(scar, "organ:causal") for call in training)
    before.assert_hygiene(scar, model)

    # Locked, the organ leaves no trace: the adapter evaluates exactly as it did before the organ existed.
    lock = organ_lock(scar, "causal")
    assert lock in ({"organs_off": ["causal"]}, {"ablate": ("organs",)}) and organ_lock(scar, "nope") == {}
    locked = evaluate_distill(runner, scar_activation(scar, **lock), train, reference=reference)
    for key in ("ce", "kl", "agreement"):
        assert locked[key] == plain[key]
    active = evaluate_distill(runner, scar_activation(scar, mode="core=causal"), train, reference=reference)
    assert active["ce"] == metrics["eval"]["ce"] < plain["ce"]
    for locked_mode in ({"mode": "auto", "decision_window": 8, **lock}, "core=logic"):
        report = isolation_report(scar, runner, train[:1], locked_mode)
        assert report["isolated"] and report["locked_max_abs_diff"] == 0.0 and report["locked_differing_positions"] == 0
        assert report["acts"] and report["active_max_abs_diff"] > 0.0 and report["organ"] == "causal"
        assert report["deterministic"] and report["repeat_max_abs_diff"] == 0.0  # the same forward twice
        assert report["tokens"] == int(train[0]["attention_mask"].sum())
    assert report["active_session"]["mode"] == "core=causal" and "causal" in scar.organs  # mounted again
    gated = isolation_report(scar, runner, train[:1], {"mode": "auto", **lock}, relay=None, name="causal")
    assert gated["isolated"] and gated["locked_session"]["force_relay_mask"] is None

    more = train_distill_organ(scar, runner, "causal", "causal", train, steps=2, lr=1e-2, loss_rows=10)
    assert more["steps"] == 2 and more["rank"] == 4  # an organ that is mounted is trained on
    with pytest.raises(ValueError, match="mounted for domain 'causal'"):
        train_distill_organ(scar, runner, "causal", "logic", train, steps=1)
    with pytest.raises(ValueError, match="already mounted"):
        train_distill_organ(scar, runner, "causal", "causal", train, steps=1, rank=8)
    with pytest.raises(ValueError, match="unknown domain"):
        train_distill_organ(scar, runner, "poet", "poetry", train, steps=1)
    with pytest.raises(ValueError, match="name the organ"):
        scar.add_organ("coder", "code", experts_per_layer=2)
        isolation_report(scar, runner, train[:1], "core=logic")
