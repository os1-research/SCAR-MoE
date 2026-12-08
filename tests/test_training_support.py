"""Shared helpers of the training tests (no tests in this module)."""

from __future__ import annotations

import importlib.util
import os
import sys
import types
import zlib
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import pytest
import torch
from conftest import make_ids

from scar_moe.data import TripletBatch
from scar_moe.eval.chat import chat_ids
from scar_moe.eval.toy import ToyTokenizer
from scar_moe.training import CachedTrunkRunner, TeacherRecord, as_batch, build_distill_shard, cache_trunk

PAD = 0


def toy_encode(text: str) -> list[int]:
    """Word-hashing tokenizer for the 512-token tiny model (ids 0-2 are pad / bos / eos)."""
    return [3 + zlib.crc32(word.encode("utf-8")) % 509 for word in text.split()]


def text_batch(batch: int = 3, length: int = 12, seed: int = 1, padded: bool = False) -> dict[str, torch.Tensor]:
    """Random token batch; with `padded`, the last rows are shorter and padded on the right."""
    ids = make_ids(batch, length, seed=seed)
    mask = torch.ones_like(ids)
    if padded:
        for row in range(1, batch):
            mask[row, length - 2 * row :] = 0
        ids = ids.masked_fill(mask == 0, PAD)
    return {"input_ids": ids, "attention_mask": mask}


def completion_batch(batch: int = 3, length: int = 12, prompt: int = 5, seed: int = 1) -> dict[str, torch.Tensor]:
    """Random prompt / completion batch: the first `prompt` tokens are the prompt, the rest the completion."""
    data = text_batch(batch, length, seed)
    data["completion_mask"] = torch.zeros(batch, length, dtype=torch.bool)
    data["completion_mask"][:, prompt:] = True
    return data


def triplet_pair(seed: int = 1, batch: int = 3, length: int = 12, prompt: int = 5) -> TripletBatch:
    """A `(positive, negative)` pair that shares the prompt and differs in the completion tokens."""
    positive = completion_batch(batch, length, prompt, seed)
    negative = {key: value.clone() for key, value in positive.items()}
    negative["input_ids"][:, prompt:] = make_ids(batch, length - prompt, seed=seed + 1000)
    return TripletBatch(positive, negative)


def cached(model, batches):
    """In-memory trunk cache of plain batches or of `(positive, negative)` pairs."""
    if batches and isinstance(batches[0], tuple):
        return [type(pair)(*cache_trunk(model, list(pair))) for pair in batches]
    return cache_trunk(model, batches)


class SpyRunner(CachedTrunkRunner):
    """Cached-trunk runner that records what every forward was asked for and which rows the relay ran on."""

    def __init__(self, model, l_start=None) -> None:
        super().__init__(model, l_start)
        self.calls: list[dict] = []

    def _states(self, batch, stop_after):
        result = super()._states(batch, stop_after)
        scar = self.adapter
        outputs = None if scar is None else scar.last_outputs
        self.calls.append(
            {
                "logits": stop_after is None,  # ran past the relay zone, to the state the LM head reads
                "grad": torch.is_grad_enabled(),
                "training": None if scar is None else scar.training,
                "rows": None if outputs is None else outputs.rows.tolist(),
                "trainable": set() if scar is None else trainable_names(scar),
            }
        )
        return result


class HeadSpy:
    """Records how many rows every call of the LM head receives (`with HeadSpy(model) as spy: ...`)."""

    def __init__(self, model) -> None:
        self.rows: list[int] = []
        self._handle = model.lm_head.register_forward_pre_hook(self._record)

    def _record(self, module, args) -> None:
        self.rows.append(args[0].numel() // args[0].shape[-1])

    def __enter__(self) -> HeadSpy:
        return self

    def __exit__(self, *exc) -> None:
        self._handle.remove()


def trainable_names(scar) -> set[str]:
    """Names of the adapter parameters that currently require gradients."""
    return {name for name, value in scar.named_parameters() if value.requires_grad}


def names_of(scar, *selectors: str) -> set[str]:
    """Names of the adapter parameters behind parameter groups or name patterns."""
    from scar_moe.training import resolve_parameters

    names = {id(value): name for name, value in scar.named_parameters()}
    chosen = resolve_parameters(scar, selectors)
    return {names[id(value)] for values in chosen.values() for value in values}


def flat_rows(mask: torch.Tensor) -> list[int]:
    """Flat `b * T + t` indices of the True entries of a `(B, T)` mask, as `ScarOutputs.rows` reports them."""
    return mask.flatten().nonzero().flatten().tolist()


class Snapshot:
    """State of the adapter and of the backbone before a stage, to tell afterwards what the stage touched."""

    def __init__(self, scar, model) -> None:
        self.parameters = {name: value.detach().clone() for name, value in scar.named_parameters()}
        self.buffers = {name: value.clone() for name, value in scar.named_buffers()}
        self.flags = {name: value.requires_grad for name, value in scar.named_parameters()}
        self.training = scar.training
        self.base = {name: value.clone() for name, value in model.state_dict().items()}

    def changed(self, scar) -> set[str]:
        """Names of the adapter parameters whose values differ from the snapshot (new parameters included)."""
        return {
            name
            for name, value in scar.named_parameters()
            if name not in self.parameters or not torch.equal(value, self.parameters[name])
        }

    def changed_groups(self, scar) -> set[str]:
        """Names of the adapter parameter groups that contain a changed parameter."""
        names = {id(value): name for name, value in scar.named_parameters()}
        changed = self.changed(scar)
        return {
            group
            for group, parameters in scar.parameters_by_group().items()
            if any(names[id(parameter)] in changed for parameter in parameters)
        }

    def assert_hygiene(self, scar, model) -> None:
        """The backbone is untouched and gradient-free; the adapter's mode, flags and buffers are as before."""
        for name, value in model.state_dict().items():
            assert torch.equal(value, self.base[name]), f"base tensor {name} was modified"
        assert all(parameter.grad is None for parameter in model.parameters()), "a base parameter received gradient"
        assert all(not parameter.requires_grad for parameter in model.parameters())
        assert scar.training == self.training, "the adapter's train / eval mode was not restored"
        flags = {name: value.requires_grad for name, value in scar.named_parameters() if name in self.flags}
        assert flags == self.flags, "requires_grad flags of the adapter were not restored"
        assert all(parameter.grad is None for parameter in scar.parameters()), "gradients were left on the adapter"
        for name, value in scar.named_buffers():
            if name in self.buffers:
                assert torch.equal(value, self.buffers[name]), f"adapter buffer {name} was modified"


# ---------------------------------------------------------------------------------------------- legacy
TOY = ToyTokenizer()  # owner B's chat-protocol tokenizer for the 512-token tiny model
THINK_CLOSE, IM_END = TOY.special_tokens["</think>"], TOY.special_tokens["<|im_end|>"]


def toy_chat(messages, effort):
    """`(messages, effort) -> prompt ids` through the chat protocol of the toy tokenizer."""
    return chat_ids(TOY, messages, effort)


def toy_text(text: str) -> list[int]:
    """Ids of message content (control tokens are not recognised in it)."""
    return TOY.tokenize_segment(text, allow_special=False)


def sharpen(model, scale: float = 30.0):
    """Scale the LM head of the random tiny model: its next-token distributions become peaked and depend on the
    context, so that a teacher with a different context is a different distribution and a loss can move."""
    with torch.no_grad():
        model.lm_head.weight.mul_(scale)
    return model


def teacher_record(index: int, question: str, thinking: str, answer: str, **fields) -> TeacherRecord:
    """A finished teacher record: the reasoning, `</think>`, the answer and `<|im_end|>` as generated ids."""
    think = toy_text(thinking)
    values = {"source": "toy", "split": "train", "finished": True, **fields}
    return TeacherRecord(
        id=f"toy-{index:03d}",
        messages=[{"role": "user", "content": question}],
        gen_ids=think + [THINK_CLOSE] + toy_text(answer) + [IM_END],
        think_end=len(think),
        **values,
    )


def toy_records(count: int, start: int = 0, **fields) -> list[TeacherRecord]:
    return [
        teacher_record(index, f"{index} plus {index}?", f"{index}+{index}={2 * index}", f"It is {2 * index}.", **fields)
        for index in range(start, start + count)
    ]


def distill_batches(model, records, per_shard: int = 2, **options):
    """Distillation batches (one shard per `per_shard` records) with trunk state and cached teacher targets."""
    options.setdefault("top_k", 16)
    return [
        as_batch(build_distill_shard(model, records[start : start + per_shard], toy_chat, TOY.pad_token_id, **options))
        for start in range(0, len(records), per_shard)
    ]


def signal_pair(seed: int = 1, batch: int = 3, length: int = 12, prompt: int = 5) -> TripletBatch:
    """A `(positive, negative)` pair whose flawed completions use a token range of their own: a signal that a
    critic can learn and that carries over to pairs it has not seen."""
    positive = completion_batch(batch, length, prompt, seed)
    negative = {key: value.clone() for key, value in positive.items()}
    generator = torch.Generator().manual_seed(seed + 1000)
    positive["input_ids"][:, prompt:] = torch.randint(20, 120, (batch, length - prompt), generator=generator)
    negative["input_ids"][:, prompt:] = torch.randint(300, 400, (batch, length - prompt), generator=generator)
    return TripletBatch(positive, negative)


def brake_batch(seed: int = 1, rows: int = 4, length: int = 16, prompt: int = 10) -> dict[str, torch.Tensor]:
    """Prompt / target batch with alternating labels; the prompts of the two classes end differently, so the label
    can be read on the decision window (the last tokens of the prompt)."""
    batch = completion_batch(rows, length, prompt, seed)
    ill = torch.arange(rows) % 2 == 0
    batch["ill_posed"] = ill
    batch["input_ids"][ill, prompt - 4 : prompt] = 7
    batch["input_ids"][~ill, prompt - 4 : prompt] = 9
    return batch


class ToyLoRA:
    """A minimal hook-based LoRA with the interface `train_lora` needs: `parameters()` and `active()`.

    Rank-`rank` deltas on the down projection of the shared expert of every layer from `l_start` on; `B` starts at
    zero. It is deliberately not an `nn.Module`.
    """

    def __init__(self, model, rank: int = 2, l_start: int = 3, seed: int = 0) -> None:
        generator = torch.Generator().manual_seed(seed)
        self.targets = [layer.mlp.shared_expert.down_proj for layer in model.model.layers[l_start:]]
        self.A = [
            torch.nn.Parameter(torch.randn(rank, target.in_features, generator=generator) * 0.1)
            for target in self.targets
        ]
        self.B = [torch.nn.Parameter(torch.zeros(target.out_features, rank)) for target in self.targets]

    def parameters(self):
        return [*self.A, *self.B]

    @contextmanager
    def active(self):
        handles = [target.register_forward_hook(partial(self._add, index)) for index, target in enumerate(self.targets)]
        try:
            yield self
        finally:
            for handle in handles:
                handle.remove()

    def _add(self, index, module, args, output):
        delta = (args[0].float() @ self.A[index].T) @ self.B[index].T
        return output + delta.to(output.dtype)


def reference_tokenizer():
    """The real `Qwen4Tokenizer` from a local copy of the model repository, named by `QWEN4_TOKENIZER_DIR` as in
    `tests/test_eval_chat.py`; without one (or without tiktoken) the calling test is skipped.

    Loaded by path: no network, no checkpoint. With it the legacy code is checked against the real chat
    protocol and the real vocabulary (248,320 tokens) rather than the toy stand-in.
    """
    directory = os.environ.get("QWEN4_TOKENIZER_DIR", "")
    if not directory or not (Path(directory) / "tokenization_qwen4.py").is_file():
        pytest.skip("set QWEN4_TOKENIZER_DIR to a local Qwen4 repository to run against the reference tokenizer")
    pytest.importorskip("tiktoken")
    package = types.ModuleType("qwen4_training_reference")
    package.__path__ = [directory]
    sys.modules[package.__name__] = package
    for name in ("encoding_qwen4", "tokenization_qwen4"):
        spec = importlib.util.spec_from_file_location(f"{package.__name__}.{name}", Path(directory) / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return sys.modules[f"{package.__name__}.tokenization_qwen4"].Qwen4Tokenizer.from_pretrained(directory)
