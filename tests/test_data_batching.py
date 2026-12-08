"""Tokenizer-agnostic batching with a toy byte-level `encode`."""

from __future__ import annotations

import pytest
import torch

from scar_moe.data import batching, forge

PAD = 0


def encode(text: str) -> list[int]:
    """One id per UTF-8 byte, shifted by one so that no token collides with the padding id."""
    return [byte + 1 for byte in text.encode("utf-8")]


def decode(ids) -> str:
    return bytes(int(token) - 1 for token in ids).decode("utf-8")


def tokens(batch, row: int, mask: torch.Tensor) -> list[int]:
    return batch["input_ids"][row][mask].tolist()


def prompt_tokens(batch, row: int) -> list[int]:
    return tokens(batch, row, batch["attention_mask"][row].bool() & ~batch["completion_mask"][row])


def completion_tokens(batch, row: int) -> list[int]:
    return tokens(batch, row, batch["completion_mask"][row])


# --------------------------------------------------------------------------- encode_texts


def test_encode_texts_pads_on_the_right_and_truncates_the_tail():
    batch = batching.encode_texts(["abc", "hello world", ""], encode, max_len=5, pad_id=PAD)
    assert set(batch) == {"input_ids", "attention_mask"}
    assert batch["input_ids"].dtype == torch.long and batch["attention_mask"].dtype == torch.long
    assert batch["input_ids"].tolist() == [encode("abc") + [PAD, PAD], encode("hello"), [PAD] * 5]
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [0, 0, 0, 0, 0]]


def test_encode_texts_pads_to_the_longest_row_only():
    batch = batching.encode_texts(["ab", "abcd"], encode, max_len=100, pad_id=7)
    assert batch["input_ids"].shape == (2, 4)
    assert batch["input_ids"][0].tolist() == encode("ab") + [7, 7]
    empty = batching.encode_texts([], encode, max_len=4, pad_id=PAD)
    assert empty["input_ids"].shape == (0, 0) and empty["attention_mask"].shape == (0, 0)


def test_encode_accepts_any_iterable_of_integers():
    batch = batching.encode_texts(["abc"], lambda text: torch.tensor(encode(text)), max_len=8, pad_id=PAD)
    assert batch["input_ids"].tolist() == [encode("abc")]
    batch = batching.encode_texts(["abc"], lambda text: (token for token in encode(text)), max_len=2, pad_id=PAD)
    assert batch["input_ids"].tolist() == [encode("ab")]


# --------------------------------------------------------------------------- encode_prompt_completion


def test_completion_mask_marks_exactly_the_completion():
    prompts, completions = ["What is 2 + 2?", "Hi"], ["4", "Hello there!"]
    batch = batching.encode_prompt_completion(prompts, completions, encode, max_len=64, pad_id=PAD)
    assert set(batch) == {"input_ids", "attention_mask", "completion_mask"}
    assert batch["completion_mask"].dtype == torch.bool
    assert batch["input_ids"].shape == batch["attention_mask"].shape == batch["completion_mask"].shape == (2, 15)
    for row, (prompt, completion) in enumerate(zip(prompts, completions)):
        assert decode(prompt_tokens(batch, row)) == prompt
        assert decode(completion_tokens(batch, row)) == completion
        length = len(encode(prompt)) + len(encode(completion))
        assert batch["attention_mask"][row].tolist() == [1] * length + [0] * (15 - length)
        assert not batch["completion_mask"][row][length:].any()
        assert batch["input_ids"][row][length:].eq(PAD).all()


def test_prompt_is_truncated_from_the_left_and_the_completion_is_kept():
    batch = batching.encode_prompt_completion(["0123456789"], ["answer"], encode, max_len=10, pad_id=PAD)
    assert decode(prompt_tokens(batch, 0)) == "6789"
    assert decode(completion_tokens(batch, 0)) == "answer"
    assert batch["input_ids"].shape == (1, 10)
    exact = batching.encode_prompt_completion(["0123456789"], ["answer"], encode, max_len=6, pad_id=PAD)
    assert prompt_tokens(exact, 0) == [] and decode(completion_tokens(exact, 0)) == "answer"


def test_completion_is_cut_only_when_it_alone_exceeds_the_limit():
    batch = batching.encode_prompt_completion(["prompt"], ["0123456789"], encode, max_len=4, pad_id=PAD)
    assert batch["input_ids"].shape == (1, 4)
    assert decode(batch["input_ids"][0]) == "0123"
    assert batch["completion_mask"].all()


def test_separator_belongs_to_the_prompt():
    batch = batching.encode_prompt_completion(["Q"], ["A"], encode, max_len=8, pad_id=PAD, separator="\n")
    assert decode(prompt_tokens(batch, 0)) == "Q\n" and decode(completion_tokens(batch, 0)) == "A"
    plain = batching.encode_prompt_completion(["Q"], ["A"], encode, max_len=8, pad_id=PAD)
    assert decode(plain["input_ids"][0]) == "QA"


def test_arguments_are_checked_before_any_work():
    with pytest.raises(ValueError):
        batching.encode_prompt_completion(["a", "b"], ["c"], encode, max_len=8, pad_id=PAD)
    for call in (
        lambda: batching.encode_texts(["a"], encode, max_len=0, pad_id=PAD),
        lambda: batching.encode_prompt_completion(["a"], ["b"], encode, max_len=0, pad_id=PAD),
        lambda: batching.triplet_batches([], encode, batch_size=0, max_len=8, pad_id=PAD),
        lambda: batching.triplet_batches([], encode, batch_size=2, max_len=0, pad_id=PAD),
        lambda: batching.iter_batches([], encode, batch_size=0, max_len=8, pad_id=PAD),
    ):
        with pytest.raises(ValueError):
            call()


# --------------------------------------------------------------------------- triplet batches


def test_triplet_batches_are_aligned_row_by_row():
    triplets = forge.generate_triplets(10, seed=0)
    batches = list(batching.triplet_batches(triplets, encode, batch_size=4, max_len=4096, pad_id=PAD))
    assert [batch.positive["input_ids"].shape[0] for batch in batches] == [4, 4, 2]
    rows = iter(triplets)
    for positive, negative in batches:
        assert positive["input_ids"].shape == negative["input_ids"].shape
        for row in range(positive["input_ids"].shape[0]):
            triplet = next(rows)
            assert decode(prompt_tokens(positive, row)) == triplet.prompt + "\n"
            assert prompt_tokens(positive, row) == prompt_tokens(negative, row)
            assert decode(completion_tokens(positive, row)) == triplet.positive
            assert decode(completion_tokens(negative, row)) == triplet.negative
    assert next(rows, None) is None


def test_triplet_rows_share_one_prompt_window_under_truncation():
    triplet = forge.Triplet("math", "p" * 50, "short", "a much longer completion", "sign_error")
    (positive, negative), = batching.triplet_batches([triplet], encode, batch_size=8, max_len=40, pad_id=PAD)
    kept = 40 - len("a much longer completion")
    assert prompt_tokens(positive, 0) == prompt_tokens(negative, 0) == encode("p" * (kept - 1) + "\n")
    assert decode(completion_tokens(positive, 0)) == "short"
    assert positive["input_ids"].shape == negative["input_ids"].shape == (1, 40)
    assert int(positive["attention_mask"].sum()) == kept + len("short")
    assert int(negative["attention_mask"].sum()) == 40


def test_triplet_batches_accept_any_object_with_the_three_texts_and_a_generator():
    class Item:
        prompt, positive, negative = "why?", "because", "no reason"

    stream = (Item() for _ in range(3))
    pairs = list(batching.triplet_batches(stream, encode, batch_size=2, max_len=32, pad_id=PAD, separator=" "))
    assert len(pairs) == 2 and isinstance(pairs[0], batching.TripletBatch)
    assert decode(pairs[0].positive["input_ids"][0][pairs[0].positive["attention_mask"][0].bool()]) == "why? because"
    stacked = torch.cat([pairs[0].positive["input_ids"], pairs[0].negative["input_ids"]])
    assert stacked.shape == (4, len("why? no reason"))


# --------------------------------------------------------------------------- iter_batches


def test_iter_batches_chunks_any_iterable():
    texts = (f"text number {index}" for index in range(7))
    batches = list(batching.iter_batches(texts, encode, batch_size=3, max_len=6, pad_id=PAD))
    assert [tuple(batch["input_ids"].shape) for batch in batches] == [(3, 6), (3, 6), (1, 6)]
    assert decode(batches[2]["input_ids"][0]) == "text n"
    assert list(batching.iter_batches([], encode, batch_size=3, max_len=6, pad_id=PAD)) == []
