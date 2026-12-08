"""A small tokenizer that mimics the Qwen4 chat protocol, for tests and dry runs on the tiny random backbone.

It mirrors the parts of the reference `Qwen4Tokenizer` that this project relies on (no torch, no downloads):

- `apply_chat_template(messages, tools=[], add_generation_prompt=True, tokenize=True, reasoning_effort=...)` renders
  the same text as the reference encoder for text-only conversations (system line "Reasoning effort is set to X.",
  `<think>...</think>` on every assistant turn, generation prompt ending with `<think>` and, for `off`, with the
  pre-filled `</think>`); it returns a flat list of ids, or a mapping with a batch dimension for `return_dict=True`;
- control tokens are single ids and hard boundaries; message contents are data (`tokenize_segment(...,
  allow_special=False)` never produces a control token), while `tok(text)["input_ids"]` recognises them;
- `decode` takes an int or a list of ints and refuses tensors;
- `pad_token_id` is `<|endoftext|>` and `eos_token_id` is `<|im_end|>`.

Text is encoded as UTF-8 bytes plus a handful of whole-word tokens (so that "Yes" / "No" are single tokens, as
with the real vocabulary). Every id below `vocab_size` decodes to something, which random models need.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from .chat import END_OF_TEXT, IM_END, IM_START, THINK_CLOSE, THINK_OPEN

__all__ = ["ToyTokenizer"]

_EFFORTS = ("xhigh", "high", "low", "off")
_BYTE_OFFSET = 16
_WORDS = (
    "Yes",
    "yes",
    "No",
    "no",
    " Yes",
    " No",
    "\\boxed",
    "```python\n",
    "```",
    "def ",
    "return ",
    " the",
    " is",
    " of",
)


class ToyTokenizer:
    """Byte-level stand-in for `Qwen4Tokenizer` (see the module docstring). `vocab_size` must be at least 512."""

    model_input_names = ("input_ids", "attention_mask")

    def __init__(self, vocab_size: int = 512, eos_text_id: int = 2) -> None:
        if vocab_size < _BYTE_OFFSET + 256 + len(_WORDS):
            raise ValueError(f"vocab_size must be at least {_BYTE_OFFSET + 256 + len(_WORDS)}")
        self.vocab_size = vocab_size
        specials = [END_OF_TEXT, IM_START, IM_END, THINK_OPEN, THINK_CLOSE]
        self.special_tokens: dict[str, int] = {token: eos_text_id + offset for offset, token in enumerate(specials)}
        if max(self.special_tokens.values()) >= _BYTE_OFFSET or eos_text_id < 0:
            raise ValueError("special tokens must sit below the byte range")
        self._special_ids = {index: token for token, index in self.special_tokens.items()}
        self._words = {word: _BYTE_OFFSET + 256 + index for index, word in enumerate(_WORDS)}
        self._word_ids = {index: word for word, index in self._words.items()}
        self._word_pattern = re.compile("|".join(re.escape(word) for word in sorted(_WORDS, key=len, reverse=True)))
        self._special_pattern = re.compile("|".join(re.escape(token) for token in specials))
        self.pad_token, self.eos_token, self.bos_token, self.unk_token = END_OF_TEXT, IM_END, None, None
        self.pad_token_id = self.special_tokens[END_OF_TEXT]
        self.eos_token_id = self.special_tokens[IM_END]
        self.bos_token_id = None
        self.unk_token_id = None

    # ------------------------------------------------------------------ text <-> ids
    def _encode_data(self, text: str) -> list[int]:
        ids: list[int] = []
        position = 0
        for match in self._word_pattern.finditer(text):
            ids.extend(_BYTE_OFFSET + byte for byte in text[position : match.start()].encode("utf-8"))
            ids.append(self._words[match.group()])
            position = match.end()
        ids.extend(_BYTE_OFFSET + byte for byte in text[position:].encode("utf-8"))
        return ids

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        """Ids of `text`; control tokens are recognised only with `allow_special=True`."""
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        if not allow_special:
            return self._encode_data(text)
        ids: list[int] = []
        position = 0
        for match in self._special_pattern.finditer(text):
            ids.extend(self._encode_data(text[position : match.start()]))
            ids.append(self.special_tokens[match.group()])
            position = match.end()
        ids.extend(self._encode_data(text[position:]))
        return ids

    def encode(self, text: str, allow_special_tokens: bool = True, **_: Any) -> list[int]:
        return self.tokenize_segment(text, allow_special=allow_special_tokens)

    def __call__(self, text: str, **_: Any) -> dict[str, list[int]]:
        if not isinstance(text, str):
            raise TypeError("the toy tokenizer encodes one string at a time")
        ids = self.tokenize_segment(text, allow_special=True)
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def convert_tokens_to_ids(self, token: str) -> int | None:
        return self.special_tokens.get(token, self._words.get(token))

    def decode(self, token_ids: int | Sequence[int], **_: Any) -> str:
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        if not isinstance(token_ids, (list, tuple)):
            raise TypeError(f"{type(token_ids).__name__!r} object is not an instance of 'Sequence'")
        pieces: list[str] = []
        pending = bytearray()

        def flush() -> None:
            if pending:
                pieces.append(pending.decode("utf-8", "replace"))
                pending.clear()

        for index in token_ids:
            if not isinstance(index, int) or isinstance(index, bool):
                raise TypeError(f"token ids must be ints, got {type(index).__name__}")
            if _BYTE_OFFSET <= index < _BYTE_OFFSET + 256:
                pending.append(index - _BYTE_OFFSET)
                continue
            flush()
            if index in self._special_ids:
                pieces.append(self._special_ids[index])
            elif index in self._word_ids:
                pieces.append(self._word_ids[index])
            elif 0 <= index < self.vocab_size:
                pieces.append(f"<|reserved_token_{index}|>")
            else:
                raise ValueError(f"token id {index} is outside the vocabulary")
        flush()
        return "".join(pieces)

    # ------------------------------------------------------------------ chat protocol
    @staticmethod
    def _effort(enable_thinking: bool | None, reasoning_effort: str | None) -> str:
        if reasoning_effort is not None and reasoning_effort not in _EFFORTS:
            raise ValueError(f"unsupported reasoning_effort value: {reasoning_effort!r}, expected one of {_EFFORTS}")
        if enable_thinking is False:
            if reasoning_effort not in (None, "off"):
                raise ValueError(f"conflict thinking settings: {enable_thinking=} {reasoning_effort=} ")
            return "off"
        if enable_thinking is True and reasoning_effort == "off":
            raise ValueError(f"conflict thinking settings: {enable_thinking=} {reasoning_effort=} ")
        return reasoning_effort or "high"

    @staticmethod
    def _text(content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, str):
                    parts.append(part)
                elif isinstance(part, Mapping) and part.get("type", "text") == "text":
                    parts.append(part.get("text", ""))
                else:
                    raise ValueError("the toy tokenizer renders text content only")
            return "".join(parts)
        raise ValueError("the toy tokenizer renders text content only")

    def _segments(
        self, messages: Sequence[Mapping[str, Any]], add_generation_prompt: bool, effort: str
    ) -> list[tuple[str, bool]]:
        """`(text, allow_special)` chunks in the order of the reference encoder."""
        segments: list[tuple[str, bool]] = []
        turns = [{"role": "system", "content": f"Reasoning effort is set to {effort}."}, *messages]
        for message in turns:
            role = "system" if message.get("role") == "developer" else message.get("role")
            if role in ("system", "user"):
                segments += [
                    (f"{IM_START}{role}\n", True),
                    (self._text(message.get("content")), False),
                    (f"{IM_END}\n", True),
                ]
            elif role == "tool":
                segments += [
                    (f"{IM_START}tool\n", True),
                    (self._text(message.get("content")), False),
                    (f"\n{IM_END}\n", True),
                ]
            elif role == "assistant":
                if message.get("tool_calls"):
                    raise ValueError("the toy tokenizer does not render tool calls")
                reasoning = message.get("reasoning_content", message.get("reasoning"))
                segments += [
                    (f"{IM_START}assistant\n", True),
                    (THINK_OPEN, True),
                    (self._text(reasoning).strip(), False),
                    (THINK_CLOSE, True),
                    (self._text(message.get("content")).strip(), False),
                    (IM_END, True),
                    ("\n", True),
                ]
            else:
                raise ValueError(f"unsupported message role: {role!r}")
        if add_generation_prompt:
            segments += [(f"{IM_START}assistant\n", True), (THINK_OPEN, True)]
            if effort == "off":
                segments.append((THINK_CLOSE, True))
        return [(text, special) for text, special in segments if text]

    def apply_chat_template(
        self,
        conversation: Sequence[Mapping[str, Any]],
        tools: list[dict] | None = None,
        add_generation_prompt: bool = True,
        tokenize: bool = False,
        return_tensors: Any = None,
        return_dict: bool = False,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        **_: Any,
    ) -> Any:
        if tools:
            raise ValueError("the toy tokenizer does not render tools")
        if return_tensors is not None:
            raise ValueError("the toy tokenizer returns python lists only")
        if conversation and isinstance(conversation[0], (list, tuple)):
            raise ValueError("the toy tokenizer renders one conversation at a time")
        segments = self._segments(conversation, add_generation_prompt, self._effort(enable_thinking, reasoning_effort))
        if not tokenize:
            return "".join(text for text, _ in segments)
        ids: list[int] = []
        for text, special in segments:
            ids.extend(self.tokenize_segment(text, allow_special=special))
        if return_dict:  # the reference tokenizer adds a batch dimension here
            return {"input_ids": [ids], "attention_mask": [[1] * len(ids)]}
        return ids
