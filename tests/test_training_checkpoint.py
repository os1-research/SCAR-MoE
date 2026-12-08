"""Checkpoints of a stage trained in segments: atomic directories, and a run in pieces that equals the whole run."""

from __future__ import annotations

import pytest
import torch
from conftest import attach_p2, build_model
from test_training_support import cached, signal_pair

from scar_moe import ScarMoE
from scar_moe.training import (
    CachedTrunkRunner,
    clear_checkpoint,
    find_checkpoint,
    load_checkpoint,
    save_checkpoint,
    segment_ends,
    train_critic,
    train_in_segments,
)
from scar_moe.training.checkpoint import ADAPTER_DIR, LORA_DIR, STATE_FILE


class FakeLoRA:
    """Something with `save(directory)`, as `PlainLoRA` has."""

    def save(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "weights").write_text("lora")


def test_checkpoint_is_one_directory_that_is_replaced_as_a_whole(tmp_path):
    model = build_model()
    scar = attach_p2(model)
    path = tmp_path / "ckpt" / "answer"
    assert load_checkpoint(path) is None and find_checkpoint(path) is None

    state = {"step": 3, "optimizer_state": {"state": {0: {"exp_avg": torch.ones(2)}}}, "signature": {"lr": 1e-3}}
    assert save_checkpoint(path, state, scar=scar, lora=FakeLoRA()) == path
    assert sorted(entry.name for entry in path.iterdir()) == sorted([ADAPTER_DIR, LORA_DIR, STATE_FILE])
    loaded = load_checkpoint(path)
    assert loaded["step"] == 3 and loaded["signature"] == {"lr": 1e-3} and loaded["path"] == path
    assert torch.equal(loaded["optimizer_state"]["state"][0]["exp_avg"], torch.ones(2))
    scar.detach()
    restored = ScarMoE.from_pretrained(model, loaded["path"] / ADAPTER_DIR)  # the adapter comes back from it
    assert all(torch.equal(a, b) for a, b in zip(scar.state_dict().values(), restored.state_dict().values()))

    # A loaded state can be saved again as it is (its `path` entry is not stored), and replaces the old one.
    loaded["step"] = 5
    save_checkpoint(path, loaded, scar=restored)
    again = load_checkpoint(path)
    assert again["step"] == 5 and again["path"] == path and not (path / LORA_DIR).exists()
    assert not path.with_name("answer.new").exists() and not path.with_name("answer.old").exists()

    # An interrupted swap leaves the previous checkpoint under `.old`: it is found, and a new save cleans up.
    path.rename(path.with_name("answer.old"))
    assert find_checkpoint(path) == path.with_name("answer.old") and load_checkpoint(path)["step"] == 5
    path.with_name("answer.new").mkdir()  # the half-written directory of the interrupted save
    save_checkpoint(path, {"step": 6})
    assert load_checkpoint(path)["step"] == 6 and not path.with_name("answer.old").exists()
    clear_checkpoint(path)
    assert load_checkpoint(path) is None and not any(path.parent.iterdir())


def test_a_run_in_segments_equals_the_whole_run_and_can_stop_at_a_checkpoint():
    def critic_run(segment, stop_after=None):
        model = build_model()
        scar = attach_p2(model)
        runner = CachedTrunkRunner(model)
        pairs = cached(model, [signal_pair(seed) for seed in (1, 2, 3)])
        calls = []

        def train(start_step, steps, total_steps, optimizer_state):
            calls.append((start_step, steps, total_steps, optimizer_state is None))
            return train_critic(scar, runner, pairs, steps, lr=5e-3, relay_rows=None, start_step=start_step,
                                total_steps=total_steps, optimizer_state=optimizer_state, seed=4)

        seen = []

        def after(step, metrics, optimizer_state):
            assert "optimizer_state" not in metrics and optimizer_state is not None
            seen.append(step)
            return stop_after is not None and step >= stop_after

        pieces = train_in_segments(train, 6, segment, after=after)
        return scar, calls, seen, pieces

    whole, calls, seen, pieces = critic_run(None)
    assert calls == [(0, 6, 6, True)] and seen == [6] and len(pieces) == 1

    parts, calls, seen, pieces = critic_run(4)
    assert calls == [(0, 4, 6, True), (4, 2, 6, False)] and seen == [4, 6]
    assert [piece["start_step"] for piece in pieces] == [0, 4]
    for (name, value), other in zip(whole.state_dict().items(), parts.state_dict().values()):
        assert torch.equal(value, other), f"{name} differs between the run in segments and the whole run"

    # `after` returning True stops the run at that checkpoint; the rest can be trained by a later call.
    stopped, calls, seen, pieces = critic_run(2, stop_after=2)
    assert calls == [(0, 2, 6, True)] and seen == [2] and len(pieces) == 1
    assert not all(torch.equal(a, b) for a, b in zip(whole.state_dict().values(), stopped.state_dict().values()))

    with pytest.raises(ValueError, match="segment"):
        train_in_segments(lambda **_: {}, 4, 0)
    with pytest.raises(ValueError, match="cannot train"):
        train_in_segments(lambda **_: {}, 2, start_step=3)
    assert train_in_segments(lambda **_: {}, 3, start_step=3) == []  # nothing left to do

    # The ends of the pieces can be given, so that two runs (the adapter and its baseline) share them exactly.
    assert segment_ends(10, None) == [10] and segment_ends(10, 4) == [4, 8, 10] and segment_ends(10, 4, 3) == [7, 10]
    assert segment_ends(10, [2, 5, 8]) == [2, 5, 8, 10] and segment_ends(10, [2, 5, 8, 10], start_step=5) == [8, 10]
    assert segment_ends(6, [2, 5, 8]) == [2, 5, 6] and segment_ends(4, 4) == [4] and segment_ends(4, [], 4) == []
    with pytest.raises(ValueError, match="must increase"):
        segment_ends(10, [5, 2])
    given, calls, seen, pieces = critic_run([1, 4])
    assert calls == [(0, 1, 6, True), (1, 3, 6, False), (4, 2, 6, False)] and seen == [1, 4, 6]
    assert all(torch.equal(a, b) for a, b in zip(whole.state_dict().values(), given.state_dict().values()))
