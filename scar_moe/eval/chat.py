"""Qwen4 chat protocol helpers shared by evaluation, teacher generation and training caches (no torch import).

The reference tokenizer (`Qwen4Tokenizer`, `trust_remote_code=True`) renders a conversation in Python:

    <|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n
    <|im_start|>user\n{content}<|im_end|>\n
    <|im_start|>assistant\n<think>{reasoning}</think>{content}<|im_end|>\n

The generation prompt ends with `<|im_start|>assistant\n<think>`; with `reasoning_effort="off"` the empty think
block is pre-filled, so it ends with `<think></think>` and the next token is the first answer token. Control tokens
are hard tokenizer boundaries and message contents are encoded as data (special-looking text stays plain text), so

    chat_ids(tok, messages, "off") + answer_ids(tok, text)
    chat_ids(tok, messages, "high") + think_ids(tok, reasoning) + answer_ids(tok, text)

are exactly the ids of the conversation with that assistant turn appended (minus the final newline).

Every function accepts any tokenizer exposing `apply_chat_template`, `decode` and either `tokenize_segment`
(reference tokenizer) or `__call__` returning `input_ids`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

EFFORTS = ("off", "low", "high", "xhigh")
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
END_OF_TEXT = "<|endoftext|>"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"

__all__ = [
    "EFFORTS",
    "END_OF_TEXT",
    "IM_END",
    "IM_START",
    "THINK_CLOSE",
    "THINK_OPEN",
    "answer_ids",
    "chat_ids",
    "control_id",
    "decode_ids",
    "encode_text",
    "eos_ids",
    "split_ids",
    "split_reasoning",
    "stop_ids",
    "think_ids",
    "to_ids",
]


def to_ids(value: Any) -> list[int]:
    """Flat list of python ints from a list / tuple / tensor / array, dropping a leading batch dimension of one."""
    if hasattr(value, "tolist"):  # torch tensor or numpy array
        value = value.tolist()
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise TypeError(f"expected a sequence of token ids, got {type(value).__name__}")
    value = [item.tolist() if hasattr(item, "tolist") else item for item in value]
    if value and isinstance(value[0], (list, tuple)):
        if len(value) != 1:
            raise ValueError(f"expected one sequence of token ids, got a batch of {len(value)}")
        return to_ids(value[0])
    return [int(token) for token in value]


def chat_ids(
    tok: Any, messages: Sequence[Mapping[str, Any]], effort: str, add_generation_prompt: bool = True
) -> list[int]:
    """Token ids of `messages` under `reasoning_effort=effort`, by default followed by the generation prompt.

    Wraps `tok.apply_chat_template(messages, tools=[], add_generation_prompt=..., tokenize=True,
    reasoning_effort=effort)`, which returns the ids or a mapping with `input_ids` (flat or with a batch dimension).
    """
    if effort not in EFFORTS:
        raise ValueError(f"unknown reasoning effort {effort!r}; expected one of {EFFORTS}")
    encoded = tok.apply_chat_template(
        [dict(message) for message in messages],
        tools=[],
        add_generation_prompt=add_generation_prompt,
        tokenize=True,
        reasoning_effort=effort,
    )
    if isinstance(encoded, str):
        raise TypeError("apply_chat_template returned text; the tokenizer ignored tokenize=True")
    if isinstance(encoded, Mapping) or hasattr(encoded, "keys"):
        encoded = encoded["input_ids"]
    elif hasattr(encoded, "input_ids"):
        encoded = encoded.input_ids
    return to_ids(encoded)


def encode_text(tok: Any, text: str) -> list[int]:
    """Ids of `text` encoded as message content: no special tokens are added or recognised when the tokenizer
    can tell data from control tokens (`tokenize_segment`); otherwise `tok(text)["input_ids"]`."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    if not text:
        return []
    segment = getattr(tok, "tokenize_segment", None)
    if callable(segment):
        return to_ids(segment(text, allow_special=False))
    try:
        encoded = tok(text, add_special_tokens=False)
    except TypeError:
        encoded = tok(text)
    return to_ids(encoded["input_ids"])


def decode_ids(tok: Any, ids: Any) -> str:
    """`tok.decode` on a plain list of ints (the reference tokenizer rejects tensors)."""
    return tok.decode(to_ids(ids))


def control_id(tok: Any, token: str) -> int:
    """Id of a control token such as `</think>` or `<|im_end|>`; `ValueError` if it is not a single token."""
    segment = getattr(tok, "tokenize_segment", None)
    if callable(segment):
        ids = to_ids(segment(token, allow_special=True))
        if len(ids) == 1:
            return ids[0]
        raise ValueError(f"{token!r} is not a single control token of this tokenizer (got {ids})")
    convert = getattr(tok, "convert_tokens_to_ids", None)
    if callable(convert):
        found = convert(token)
        if isinstance(found, int) and found >= 0 and found != getattr(tok, "unk_token_id", None):
            return found
    try:
        ids = to_ids(tok(token)["input_ids"])
    except Exception as error:  # any tokenizer failure means "not a control token"
        raise ValueError(f"cannot resolve control token {token!r}: {error}") from error
    if len(ids) != 1:
        raise ValueError(f"{token!r} is not a single control token of this tokenizer (got {ids})")
    return ids[0]


def _as_list(value: Any) -> list[int]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set, frozenset)):
        return [int(item) for item in value if item is not None]
    return [int(value)]


def stop_ids(tok: Any) -> list[int]:
    """Ids that end an assistant turn for this tokenizer: `<|im_end|>`, `<|endoftext|>`, its eos and pad ids."""
    found: list[int] = []
    for token in (IM_END, END_OF_TEXT):
        try:
            found.append(control_id(tok, token))
        except ValueError:
            pass
    found += _as_list(getattr(tok, "eos_token_id", None)) + _as_list(getattr(tok, "pad_token_id", None))
    return list(dict.fromkeys(found))


def eos_ids(model: Any = None, tok: Any = None) -> list[int]:
    """End-of-sequence ids for generation: `model.generation_config.eos_token_id` (an int or a list for Qwen4:
    `<|im_end|>`, `<|endoftext|>`), then the tokenizer's eos id; order preserved, duplicates removed."""
    found: list[int] = []
    for config in (getattr(model, "generation_config", None), getattr(model, "config", None)):
        found += _as_list(getattr(config, "eos_token_id", None))
        if found:
            break
    found += _as_list(getattr(tok, "eos_token_id", None))
    return list(dict.fromkeys(found))


def split_ids(tok: Any, ids: Any, *, open_think: bool = False) -> tuple[list[int], list[int]]:
    """Token-level split of an assistant turn into `(think_ids, answer_ids)`.

    `ids` are generated tokens (or a whole rendered conversation). The answer is everything after the last
    `</think>` up to the first end-of-turn token; the reasoning is what precedes that `</think>` (back to the last
    `<think>` if there is one). Neither part contains the think tags or the end-of-turn token.

    Without any `</think>`: an unclosed `<think>` in `ids`, or `open_think=True` (the generation prompt ended with
    `<think>`, i.e. effort other than `off`), means the model never finished reasoning, so everything is reasoning
    and the answer is empty; otherwise (effort `off`, think block pre-filled in the prompt) everything is answer.
    """
    ids = to_ids(ids)
    close, opened = control_id(tok, THINK_CLOSE), control_id(tok, THINK_OPEN)
    stops = set(stop_ids(tok))

    def until_stop(tokens: list[int]) -> list[int]:
        for index, token in enumerate(tokens):
            if token in stops:
                return tokens[:index]
        return tokens

    last_close = len(ids) - 1 - ids[::-1].index(close) if close in ids else -1
    if last_close >= 0:
        before = ids[:last_close]
        start = len(before) - before[::-1].index(opened) if opened in before else 0
        return before[start:], until_stop(ids[last_close + 1 :])
    if opened in ids:
        start = len(ids) - ids[::-1].index(opened)
        return until_stop(ids[start:]), []
    if open_think:
        return until_stop(ids), []
    return [], until_stop(ids)


def split_reasoning(tok: Any, ids: Any, *, open_think: bool = False) -> tuple[str, str]:
    """`(reasoning, content)` texts of an assistant turn: content is the text after the last `</think>` with the
    end-of-turn token and outer whitespace removed (see `split_ids` for sequences without `</think>`)."""
    think, answer = split_ids(tok, ids, open_think=open_think)
    return tok.decode(think).strip() if think else "", tok.decode(answer).strip() if answer else ""


def answer_ids(tok: Any, answer: str | Sequence[int], *, end: bool = True, open_think: bool = False) -> list[int]:
    """Ids of an assistant answer exactly as they follow the closed think block, ending with `<|im_end|>` if `end`.

    `answer` is the answer text (outer whitespace is stripped, as the chat encoder does) or generated ids, from
    which the tokens after the last `</think>` are taken (`split_ids`; pass `open_think=True` for ids generated
    with a thinking effort, so that reasoning that never closed yields an empty answer).
    """
    if isinstance(answer, str):
        ids = encode_text(tok, answer.strip())
    else:
        ids = split_ids(tok, answer, open_think=open_think)[1]
    return ids + [control_id(tok, IM_END)] if end else ids


def think_ids(tok: Any, reasoning: str | Sequence[int], *, close: bool = True) -> list[int]:
    """Ids of a reasoning block as they follow a generation prompt ending with `<think>`, ending with `</think>` if
    `close`. `reasoning` is text (outer whitespace stripped) or generated ids (their reasoning part is taken)."""
    if isinstance(reasoning, str):
        ids = encode_text(tok, reasoning.strip())
    else:
        ids = split_ids(tok, reasoning, open_think=True)[0]
    return ids + [control_id(tok, THINK_CLOSE)] if close else ids
