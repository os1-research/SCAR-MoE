"""What the legacy drivers build their data with: lazy selections of batches, per-sequence domain names and the
mode classifier fitted to them, chat-formatted triplet and brake shards."""

from __future__ import annotations

import pytest
import torch
from conftest import attach_p2, build_model
from test_training_support import IM_END, TOY, cached, text_batch, toy_chat, toy_records, toy_text

from scar_moe.data import TripletBatch, generate_brake_examples, generate_triplets
from scar_moe.data.distill_pool import _forge_rows
from scar_moe.training import (
    DECISION_MASK,
    CachedTrunkRunner,
    FullRunner,
    Joined,
    StepBatches,
    TrainLog,
    answer_batch,
    as_batch,
    build_brake_shard,
    build_distill_shard,
    build_triplet_shard,
    decision_mask,
    decision_rows,
    domain_targets,
    evaluate_gate,
    load_shard,
    mode_shares,
    pretrain_gate,
    save_shard,
    source_domain,
    take_batches,
)
from scar_moe.training.distill import SOURCE_DOMAINS


def toy_answer(text: str) -> list[int]:
    return toy_text(text.strip()) + [IM_END]


class Counted(list):
    """A list that counts how often an item is read."""

    reads = 0

    def __getitem__(self, index):
        self.reads += 1
        return super().__getitem__(index)


# ---------------------------------------------------------------------------------------------- sequences of batches
def test_batches_are_selected_and_joined_without_reading_them():
    items = Counted(range(10))
    assert take_batches(items, None) is items and take_batches(items, 12) is items
    spread = take_batches(items, 4)
    assert items.reads == 0 and len(spread) == 4
    assert [spread[i] for i in range(4)] == [0, 2, 5, 7] and items.reads == 4  # evenly spread, the first included
    drawn = take_batches(items, 4, seed=3)
    again = take_batches(items, 4, seed=3)
    assert list(drawn) == list(again) == sorted(drawn) and list(drawn) != list(take_batches(items, 4, seed=4))
    assert len(take_batches(items, 0)) == 0
    with pytest.raises(ValueError, match="negative"):
        take_batches(items, -1)

    first, second = Counted("abc"), Counted("de")
    joined = Joined(first, [], second)
    assert len(joined) == 5 and first.reads == second.reads == 0
    assert [joined[i] for i in range(5)] == list("abcde") and joined[-1] == "e"
    assert first.reads == 3 and second.reads == 3
    with pytest.raises(IndexError):
        joined[5]
    assert len(Joined()) == 0 and list(take_batches(joined, 2)) == ["a", "c"]


def test_answer_batches_can_share_a_width():
    rows = [([5, 6, 7, 8], 2), ([5, 6, 9], 2)]
    batch = answer_batch(rows, pad_id=0, width=6)
    assert batch["input_ids"].tolist() == [[5, 6, 7, 8, 0, 0], [5, 6, 9, 0, 0, 0]]
    assert batch["attention_mask"].sum(-1).tolist() == [4, 3] and batch["completion_mask"].sum(-1).tolist() == [2, 1]
    assert answer_batch(rows, pad_id=0)["input_ids"].shape == (2, 4)
    with pytest.raises(ValueError, match="shorter than the longest"):
        answer_batch(rows, pad_id=0, width=3)


# ---------------------------------------------------------------------------------------------- domains
def test_the_domain_of_a_record_follows_its_source():
    assert source_domain({"id": "gsm8k-00003", "source": "gsm8k"}) == "logic"
    assert source_domain({"id": "mbpp-00003", "source": "mbpp"}) == "code"
    assert source_domain({"id": "corr2cause-00001", "source": "corr2cause"}) == "causal"
    assert {SOURCE_DOMAINS[name] for name in ("sciq", "trivia", "commonsense", "folio", "aqua")} == {
        "science", "general", "logic"
    }
    assert "chat" not in SOURCE_DOMAINS.values() and "arabic" not in SOURCE_DOMAINS.values()
    # The causal set is causal whatever the source; its generated stories and corr2cause rows keep their own ids.
    assert source_domain({"id": "causal-forge-00001", "source": "forge"}) == "causal"
    assert source_domain({"id": "causal-copa-00002", "source": "copa"}) == "causal"
    # The pool's generated stories alternate causal / logic: the rule is checked against the generator itself.
    rows = _forge_rows(12, 0)
    stories = {t.prompt: t.domain for t in generate_triplets(12, seed=9000, domains=("causal", "logic"))}
    for index, row in enumerate(rows):
        assert source_domain({"id": f"forge-{index:05d}", "source": "forge"}) == stories[row["prompt"]]
    assert source_domain({"id": "forge-x", "source": "forge"}) is None
    assert source_domain({"id": "a-1", "source": "new"}) is None
    assert source_domain({"id": "a-1", "source": "new", "domain": "code"}) == "code"  # a record may say it itself
    record = toy_records(1, source="sciq")[0]
    assert source_domain(record) == "science"  # a TeacherRecord works like its line


def test_domain_labels_are_named_per_sequence_and_unknown_ones_take_no_part():
    domains = ["logic", "code", "causal"]
    batch = {"input_ids": torch.zeros(4, 3, dtype=torch.long)}
    assert domain_targets(batch, domains) is None
    assert domain_targets({**batch, "domain": "code"}, domains).tolist() == [1, 1, 1, 1]
    assert domain_targets({**batch, "domain": torch.tensor([2, 0, -1, 1])}, domains).tolist() == [2, 0, -100, 1]
    named = domain_targets({**batch, "domain": ["causal", None, "arabic", 1]}, domains)
    assert named.tolist() == [2, -100, -100, 1]  # no label, or a domain this adapter does not have: ignored
    with pytest.raises(ValueError, match="unknown domain"):
        domain_targets({**batch, "domain": "poetry"}, domains)
    with pytest.raises(ValueError, match="domain labels for"):
        domain_targets({**batch, "domain": ["code"]}, domains)
    with pytest.raises(ValueError, match="must index"):
        domain_targets({**batch, "domain": torch.tensor([0, 1, 2, 3])}, domains)

    model = build_model()
    records = [
        *toy_records(2, source="gsm8k"),
        *toy_records(2, start=2, source="mbpp"),
        *toy_records(2, start=4, source="new"),
    ]
    shards = [
        as_batch(build_distill_shard(model, records[start : start + 3], toy_chat, TOY.pad_token_id, top_k=8, l_start=3,
                                     domain=source_domain))
        for start in (0, 3)
    ]
    assert shards[0]["domain"] == ["logic", "logic", "code"] and shards[1]["domain"] == ["code", None, None]
    numbered = build_distill_shard(
        model, records[:2], toy_chat, TOY.pad_token_id, top_k=8, l_start=3, domain=lambda r: 1
    )
    assert numbered["domain"].tolist() == [1, 1]

    scar = attach_p2(model, domains=["logic", "code", "causal"])
    runner = CachedTrunkRunner(model)
    before = {name: value.clone() for name, value in scar.mode_classifier.state_dict().items()}
    log = TrainLog()
    metrics = pretrain_gate(scar, runner, shards, steps=6, lr=2e-2, eval_batches=shards, seed=1, log=log)
    assert any(not torch.equal(value, before[name]) for name, value in scar.mode_classifier.state_dict().items())
    assert len(log.series("gate", "mode_ce")) == 6  # both shards hold labelled sequences
    assert set(metrics["mode_accuracy_by_domain"]) == {"logic", "code"}  # the unlabelled sequences are not scored
    labelled = sum(int(shard["attention_mask"][row].sum()) for shard in shards for row in range(3)
                   if shard["domain"][row] is not None)
    hits = {name: metrics["mode_accuracy_by_domain"][name] for name in ("logic", "code")}
    tokens = {name: sum(int(shard["attention_mask"][row].sum()) for shard in shards for row in range(3)
                        if shard["domain"][row] == name) for name in hits}
    assert metrics["mode_accuracy"] == pytest.approx(sum(hits[name] * tokens[name] for name in hits) / labelled)
    unlabelled = [{**shards[1], "domain": [None, None, None]}]
    assert evaluate_gate(scar, runner, unlabelled, metrics["entropy_threshold"])["mode_accuracy"] is None
    alone = pretrain_gate(scar, runner, unlabelled, steps=2, eval_batches=unlabelled, log=log)  # nothing labelled
    assert alone["steps"] == 2 and alone["mode_accuracy"] is None and len(log.series("gate", "mode_ce")) == 6


def test_mode_shares_count_where_the_classifier_sends_the_tokens(monkeypatch):
    model = build_model()
    scar = attach_p2(model, domains=["logic", "code", "causal"])
    batch = text_batch(batch=3, length=10, padded=True)  # rows of 10, 8 and 6 tokens
    valid = int(batch["attention_mask"].sum())

    def classify(state):  # the first sequence is causal, except for its last token; everything else is code
        logits = torch.zeros(state.shape[0], 3)
        logits[:, 1] = 1.0
        logits[:9, 2] = 2.0
        return logits

    monkeypatch.setattr(scar.mode_classifier, "forward", classify)
    for runner, batches in ((FullRunner(model), [batch]), (CachedTrunkRunner(model), cached(model, [batch]))):
        shares = mode_shares(scar, runner, batches)
        assert shares["tokens_total"] == valid == 24 and shares["sequences_total"] == 3
        assert shares["tokens"] == pytest.approx({"logic": 0.0, "code": 15 / 24, "causal": 9 / 24})
        assert shares["sequences_any"] == pytest.approx({"logic": 0.0, "code": 1.0, "causal": 1 / 3})
        assert shares["last_token"] == pytest.approx({"logic": 0.0, "code": 1.0, "causal": 0.0})


# ---------------------------------------------------------------------------------------------- shards
def test_triplet_shards_are_chat_formatted_pairs_with_a_shared_prompt(tmp_path):
    model = build_model()
    triplets = [t for t in generate_triplets(12, seed=31) if len(t.prompt) < 330][:3]
    assert len(triplets) == 3
    shard = build_triplet_shard(model, triplets, toy_chat, toy_answer, TOY.pad_token_id, l_start=3)
    pair = load_shard(save_shard(tmp_path / "train_0000.pt", shard))
    assert isinstance(pair, TripletBatch) and pair.positive["input_ids"].shape == pair.negative["input_ids"].shape
    for row, triplet in enumerate(triplets):
        prompt = toy_chat([{"role": "user", "content": triplet.prompt}], "off")
        for batch, text in ((pair.positive, triplet.positive), (pair.negative, triplet.negative)):
            ids = batch["input_ids"][row][batch["attention_mask"][row].bool()].tolist()
            assert ids == prompt + toy_answer(text)  # the reasoning-off prompt, the completion, <|im_end|>
            span = batch["completion_mask"][row].nonzero().flatten().tolist()
            assert span == list(range(len(prompt), len(ids)))
    assert pair.positive["family"] == pair.negative["family"] == [t.domain for t in triplets]
    assert pair.positive["flaw_type"] == [t.flaw_type for t in triplets]
    assert pair.positive["hidden"].shape[:2] == pair.positive["input_ids"].shape and pair.positive["l_start"] == 3
    assert not torch.equal(pair.positive["hidden"], pair.negative["hidden"])
    steps = StepBatches([pair], max_tokens=pair.positive["input_ids"].shape[1], max_sequences=1)
    assert len(steps) == 3 and steps[1].positive["family"] == [triplets[1].domain]  # pairs are cut row by row
    with pytest.raises(ValueError, match="at least one triplet"):
        build_triplet_shard(model, [], toy_chat, toy_answer, TOY.pad_token_id)


def test_brake_shards_store_the_decision_rows_and_the_start_of_the_target(tmp_path):
    model = build_model()
    examples = [e for e in generate_brake_examples(16, seed=5) if len(e.prompt) < 200][:4]
    assert {e.label for e in examples} == {"ill_posed", "well_posed"}
    shard = build_brake_shard(
        model, examples, toy_chat, toy_answer, TOY.pad_token_id, window=8, target_tokens=6, l_start=3
    )
    batch = load_shard(save_shard(tmp_path / "eval_ood_0000.pt", shard))
    assert batch["ill_posed"].tolist() == [e.label == "ill_posed" for e in examples]
    assert batch["source"] == [str(e.meta.get("source", "")) for e in examples] and batch["l_start"] == 3
    for row, example in enumerate(examples):
        prompt = toy_chat([{"role": "user", "content": example.prompt}], "off")
        ids = batch["input_ids"][row][batch["attention_mask"][row].bool()].tolist()
        assert ids == prompt + toy_answer(example.target)[:6]  # only the start of the target is kept
        assert batch["completion_mask"][row].nonzero().flatten().tolist() == list(range(len(prompt), len(prompt) + 6))
        assert batch[DECISION_MASK][row].nonzero().flatten().tolist() == list(range(len(prompt) - 8, len(prompt)))
    assert torch.equal(decision_rows(batch, 3), batch[DECISION_MASK])  # the stored rows win over another window
    assert torch.equal(batch[DECISION_MASK], decision_mask(batch, 8))
    whole = build_brake_shard(model, examples[:1], toy_chat, toy_answer, TOY.pad_token_id, l_start=3)
    assert int(whole["completion_mask"].sum()) == len(toy_answer(examples[0].target))
    with pytest.raises(ValueError, match="at least one brake example"):
        build_brake_shard(model, [], toy_chat, toy_answer, TOY.pad_token_id)
