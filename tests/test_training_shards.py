"""Trunk shards of legacy: round trips through files, slicing into steps under a token budget (with the teacher
rows that belong to the sequences), lazy reading and the manifest."""

from __future__ import annotations

import pytest
import torch
from conftest import attach_p2, build_model
from test_training_support import TOY, completion_batch, distill_batches, text_batch, toy_records, triplet_pair

from scar_moe.data import TripletBatch
from scar_moe.training import (
    ANSWER_OFFSETS,
    TEACHER_TARGETS,
    CachedTrunkRunner,
    FullRunner,
    ShardFiles,
    StepBatches,
    as_batch,
    cache_trunk,
    label_nll_and_kl,
    lm_targets,
    load_shard,
    pair_shard,
    plan_shards,
    prediction_mask,
    read_manifest,
    save_shard,
    sequence_lengths,
    shard_files,
    slice_batch,
    step_slices,
    teacher_targets,
    trunk_shard,
    write_manifest,
)
from scar_moe.training.shards import batch_size


def same(left, right) -> bool:
    """Deep equality of batches: tensors by value and dtype, containers recursively."""
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and left.dtype == right.dtype and torch.equal(left, right)
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(same(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return type(left) is type(right) and len(left) == len(right) and all(same(a, b) for a, b in zip(left, right))
    return left == right


def answer_shard(model, seed=1, rows=5, length=12, prompt=5, top_k=6):
    """A short prompt / answer batch with its trunk state and teacher targets, as a shard dictionary."""
    batch = completion_batch(rows, length, prompt, seed)
    batch["attention_mask"][-1, length - 3 :] = 0  # the last answer is three tokens shorter
    shard = trunk_shard(model, batch, 3, annotate=True)
    shard[TEACHER_TARGETS] = teacher_targets(None, FullRunner(model), batch, k=top_k, with_nll=True)
    answers = prediction_mask(batch).sum(-1)
    shard[ANSWER_OFFSETS] = torch.cat([answers.new_zeros(1), answers.cumsum(0)])
    shard["record_ids"] = [f"r{seed}-{row}" for row in range(rows)]
    return shard


def test_steps_and_shards_are_planned_by_tokens():
    assert step_slices([10, 10, 10, 30, 30, 100], max_tokens=60) == [slice(0, 3), slice(3, 5), slice(5, 6)]
    assert step_slices([5] * 5, max_tokens=1000, max_sequences=2) == [slice(0, 2), slice(2, 4), slice(4, 5)]
    assert step_slices([7, 7, 7], max_tokens=21) == [slice(0, 3)]
    assert step_slices([7, 7, 7], 20) == [slice(0, 2), slice(2, 3)]
    assert step_slices([], 10) == [] and step_slices([50], 10) == [slice(0, 1)]  # too long: a step of its own
    assert step_slices([3, 9, 3], 18) == [slice(0, 2), slice(2, 3)]  # the padded width counts: 3 x 9 > 18
    with pytest.raises(ValueError, match="at least 1"):
        step_slices([1], 0)
    plan = plan_shards([30, 10, 20, 10, 40], max_tokens=40)
    assert plan == [[1, 3], [2], [0], [4]]  # by length, ties by index; every sequence exactly once
    assert plan_shards([8] * 5, max_tokens=1000, max_sequences=2) == [[0, 1], [2, 3], [4]]
    assert plan_shards([30, 10, 20, 10, 40], 40) == plan  # a function of the lengths alone: a rebuild finds its files


def graphs(value, name="shard") -> list[str]:
    """Names of the tensors inside a shard that carry an autograd graph or ask for gradients."""
    if isinstance(value, torch.Tensor):
        return [name] if value.requires_grad or value.grad_fn is not None else []
    if isinstance(value, dict):
        return [found for key, item in value.items() for found in graphs(item, f"{name}.{key}")]
    if isinstance(value, (list, tuple)):
        return [found for index, item in enumerate(value) for found in graphs(item, f"{name}[{index}]")]
    return []


def test_shard_round_trip_keeps_state_layer_arguments_and_dtypes(tmp_path):
    model = build_model().to(torch.bfloat16)
    # Nobody has frozen this backbone (no adapter is attached when a cache is built): the LM head would give every
    # annotation a graph that keeps the logits of each chunk alive. Nothing in a shard may carry one.
    assert all(parameter.requires_grad for parameter in model.parameters())
    shard = answer_shard(model)
    assert graphs(shard) == [] and all(parameter.grad is None for parameter in model.parameters())
    assert shard["hidden"].dtype == torch.bfloat16 and shard["hidden"].shape == (5, 12, 256) and shard["l_start"] == 3
    assert shard["entropy"].dtype == torch.float32 and shard["format"] == "scar-moe-shard"
    kwargs = shard["layer_kwargs"]
    assert {"position_embeddings", "attention_mask"} <= set(kwargs)  # what the decoder layers were called with
    assert isinstance(kwargs["position_embeddings"], tuple) and kwargs["position_embeddings"][0].dtype == torch.bfloat16

    path = save_shard(tmp_path / "distill" / "train_00000.pt", shard)
    assert path.is_file() and [item.name for item in path.parent.iterdir()] == ["train_00000.pt"]  # written atomically
    batch = load_shard(path)
    assert "ids" not in batch and "format" not in batch and torch.equal(batch["input_ids"], shard["ids"])
    assert same(batch, as_batch(shard)) and batch["record_ids"] == [f"r1-{row}" for row in range(5)]

    # The batch drives the cached runner as it is: no layer argument has to be rebuilt from the ids.
    runner = CachedTrunkRunner(model, 3)
    rebuilt = []
    runner.layer_kwargs = lambda *args: rebuilt.append(args)  # would be the fallback
    hidden = runner.lazy_logits(batch).hidden
    assert rebuilt == [] and hidden.dtype == torch.bfloat16
    plain = {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"]}
    assert torch.equal(hidden, FullRunner(model).lazy_logits(plain).hidden)  # the same forward as the whole model


def test_batches_are_cut_into_steps_with_their_teacher_rows():
    model = build_model()
    batch = as_batch(answer_shard(model))
    runner = CachedTrunkRunner(model, 3)
    whole = runner.lazy_logits(batch).hidden
    targets = lm_targets(batch)
    nll, kl, _ = label_nll_and_kl(runner.lazy_logits(batch), targets, batch[TEACHER_TARGETS])
    assert sequence_lengths(batch) == [12, 12, 12, 12, 9] and batch_size(batch) == 5

    steps = StepBatches([batch], max_tokens=24)
    assert len(steps) == 3 and [batch_size(step) for step in steps] == [2, 2, 1] and steps.heaviest() == 0
    assert torch.allclose(torch.cat([runner.lazy_logits(step).hidden for step in steps]), whole, atol=1e-5)
    parts = [label_nll_and_kl(runner.lazy_logits(step), lm_targets(step), step[TEACHER_TARGETS]) for step in steps]
    assert torch.allclose(torch.cat([part[0] for part in parts]), nll, atol=1e-5)  # the teacher rows went along
    assert torch.allclose(torch.cat([part[1] for part in parts]), kl, atol=1e-5)
    assert [step[ANSWER_OFFSETS].tolist() for step in steps] == [[0, 7, 14], [0, 7, 14], [0, 4]]
    first = steps[0]
    assert first["hidden"].shape[0] == 2 and first["l_start"] == 3 and first["record_ids"] == ["r1-0", "r1-1"]
    assert first["input_ids"].shape[1] == 12  # the padded width stays: the state was computed at this width
    assert all(part.shape[0] == 2 for part in first["layer_kwargs"]["position_embeddings"])
    assert first[TEACHER_TARGETS]["temperature"] == 1.0 and first[TEACHER_TARGETS]["ids"].shape == (14, 6)
    assert torch.equal(first["entropy"], batch["entropy"][:2])

    picked = slice_batch(batch, [4, 0])  # any rows, in any order
    assert picked["record_ids"] == ["r1-4", "r1-0"] and picked[ANSWER_OFFSETS].tolist() == [0, 4, 11]
    assert torch.equal(picked[TEACHER_TARGETS]["ids"][:4], batch[TEACHER_TARGETS]["ids"][28:32])
    assert torch.equal(picked[TEACHER_TARGETS]["ids"][4:], batch[TEACHER_TARGETS]["ids"][:7])
    assert torch.equal(slice_batch(batch, torch.tensor([1]))["input_ids"], batch["input_ids"][1:2])
    assert slice_batch(batch, slice(0, 0))[ANSWER_OFFSETS].tolist() == [0]
    with pytest.raises(IndexError, match="outside"):
        slice_batch(batch, [5])
    with pytest.raises(ValueError, match="answer_offsets"):
        slice_batch({key: value for key, value in batch.items() if key != ANSWER_OFFSETS}, slice(0, 1))

    # An in-memory trunk state and nested batches are cut the same way; the runner rebuilds what is not stored.
    cached = cache_trunk(model, [{**text_batch(3, 9, seed=2), "teacher": text_batch(3, 11, seed=3)}], 3)[0]
    part = slice_batch(cached, slice(1, 3))
    assert "trunk" not in part and part["hidden"].shape == (2, 9, 256) and part["teacher"]["input_ids"].shape == (2, 11)
    assert torch.allclose(runner.lazy_logits(part).hidden, runner.lazy_logits(cached).hidden[1:], atol=1e-5)


def test_pairs_of_batches_are_stored_and_cut_together(tmp_path):
    model = build_model()
    pair = triplet_pair(seed=1, batch=4)
    shard = pair_shard(trunk_shard(model, pair.positive, 3), trunk_shard(model, pair.negative, 3),
                       family=["math", "code", "causal", "logic"])
    loaded = load_shard(save_shard(tmp_path / "triplets" / "train_00000.pt", shard))
    assert isinstance(loaded, TripletBatch) and loaded.positive["family"] == loaded.negative["family"]
    assert torch.equal(loaded.positive["input_ids"], pair.positive["input_ids"])
    assert not torch.equal(loaded.negative["input_ids"], pair.positive["input_ids"])
    assert sequence_lengths(loaded) == [12] * 4 and batch_size(loaded) == 4
    steps = StepBatches([loaded, (loaded.positive, loaded.negative)], max_tokens=1000, max_sequences=3)
    assert [batch_size(step) for step in steps] == [3, 1, 3, 1]
    assert isinstance(steps[0], TripletBatch) and type(steps[2]) is tuple  # a named pair stays one
    assert steps[1].positive["family"] == ["logic"] and steps[1].negative["hidden"].shape[0] == 1
    assert torch.equal(steps[1].positive["completion_mask"], pair.positive["completion_mask"][3:])


def test_shard_files_are_read_lazily_and_listed_by_the_manifest(tmp_path):
    model = build_model()
    scar = attach_p2(model)  # the default `l_start` of a shard is the attached adapter's
    records = toy_records(5)
    root = tmp_path / "distill"
    entries = []
    for index, (split, start) in enumerate((("train", 0), ("train", 2), ("val", 4))):
        batch = distill_batches(model, records[start : start + 2])[0]
        shard = {("ids" if key == "input_ids" else key): value for key, value in batch.items()}
        name = f"{split}_{index:05d}.pt"
        save_shard(root / name, shard)
        entries.append({"file": name, "split": split, "lengths": sequence_lengths(batch), "ids": batch["record_ids"]})
    assert shard["l_start"] == scar.config.l_start == 3
    write_manifest(root, entries, top_k=16, set="main")
    manifest = read_manifest(root)
    assert manifest["top_k"] == 16 and manifest["set"] == "main" and [e["file"] for e in manifest["shards"]] == [
        "train_00000.pt", "train_00001.pt", "val_00002.pt",
    ]
    assert read_manifest(tmp_path) is None

    opened = []

    def loader(path):
        opened.append(path.name)
        return load_shard(path)

    train = shard_files(root, "train")
    assert len(train) == 2 and len(shard_files(root, "val")) == 1 and len(shard_files(root)) == 3
    assert len(shard_files(root, "test")) == 0
    files = ShardFiles(train.paths, lengths=[entry["lengths"] for entry in entries[:2]], keep=1, loader=loader)
    steps = StepBatches(files, max_tokens=100)  # planned from the manifest: no file is opened ...
    assert len(steps) == 4 and opened == [] and files.lengths(1) == entries[1]["lengths"]
    assert steps[0]["record_ids"] == ["toy-000"] and steps[1]["record_ids"] == ["toy-001"]
    assert opened == ["train_00000.pt"]  # ... and a shard is read once while its steps are taken
    assert steps[3]["record_ids"] == ["toy-003"] and steps[0]["record_ids"] == ["toy-000"]
    assert opened == ["train_00000.pt", "train_00001.pt", "train_00000.pt"]  # only `keep` shards stay in memory
    assert files[-1]["record_ids"] == ["toy-002", "toy-003"]
    assert len(files.subset(1)) == 1 and files.subset(None) is files
    assert files.subset(1).lengths(0) == entries[0]["lengths"]
    with pytest.raises(ValueError, match="length records"):
        ShardFiles(train.paths, lengths=[[1]])
    runner = CachedTrunkRunner(model)
    with scar.session("off"):
        assert runner.lazy_logits(steps[2]).hidden.shape[:2] == (1, len(steps[2]["input_ids"][0]))

    (root / "train_00001.pt").unlink()  # a shard the build has not written (yet): left out, not an error
    assert [path.name for path in shard_files(root, "train").paths] == ["train_00000.pt"]
    (root / "manifest.json").unlink()  # without a manifest the files are found by name
    assert [path.name for path in shard_files(root).paths] == ["train_00000.pt", "val_00002.pt"]
    assert [path.name for path in shard_files(root, "val").paths] == ["val_00002.pt"]
    unplanned = ShardFiles(shard_files(root).paths)
    assert unplanned.lengths(0) == entries[0]["lengths"]  # read from the file when nobody recorded them
    assert TOY.pad_token_id == int(unplanned[0]["input_ids"][0, -1]) or unplanned[0]["attention_mask"].all()
