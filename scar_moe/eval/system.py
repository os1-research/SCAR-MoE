"""Systems under evaluation: the minimal protocol every benchmark talks to, and its Hugging Face implementation.

A system turns token-id prompts into greedy continuations (`generate`) and scores given continuations
(`choice_logprobs`). Prompts are built once per benchmark item (`scar_moe.eval.chat.chat_ids`) and handed to every
system unchanged, so systems differ only in the model behind the two calls.

`HFSystem` drives any `transformers` causal LM through its public API only (`model.generate`, `model(...)`): the
plain base model, the model with an adapter session or LoRA hooks active (`activate`), or a wrapper around a
competitor's model. torch is imported lazily, when a call is made.
"""

from __future__ import annotations

import contextlib
import inspect
import time
from bisect import bisect_left
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from .chat import eos_ids, to_ids

__all__ = ["PROMPT_TOKENS", "CallContext", "HFSystem", "System", "input_device"]

# Padded prompt tokens (rows * longest prompt) of the first forward of a generation batch. That forward is what a
# batch costs in memory: next to Qwen4-35B-A3B in bfloat16 on an 80 GB card (65.8 GiB resident, 13.4 GiB free) a
# forward takes about a quarter of a MiB per padded token, the cache of the decoding steps at most a tenth of
# that per cached token. Seen in the legacy runs: 22.7k tokens peak at 5.8 GiB above the model and 28.6k still
# fit; 35.8k and 50.6k ran out of memory.
PROMPT_TOKENS = 24_000


@runtime_checkable
class System(Protocol):
    """What a benchmark needs from a model. `tok` (the tokenizer the prompts were built with) is optional but
    lets `benchmarks.evaluate` find it without being told."""

    name: str

    def generate(self, prompts: list[list[int]], max_new_tokens: int) -> list[list[int]]:
        """Greedy continuation of every prompt: new tokens only, without the end-of-sequence token or padding."""
        ...

    def choice_logprobs(self, prompts: list[list[int]], choices: list[list[list[int]]]) -> list[list[float]]:
        """`out[i][j]` = sum of the token log-probabilities of continuation `choices[i][j]` given `prompts[i]`."""
        ...


@dataclass(frozen=True)
class CallContext:
    """What `HFSystem` is about to run, for `activate` callables that take one argument.

    kind:           `"generate"` (left-padded prompts, then cached single-token steps), `"prefill"` (the first
                    forward of a generation and nothing after it: same layout) or `"score"` (one right-padded
                    teacher-forced forward of prompt + continuation).
    input_ids:      `(B, T)` ids on the model's input device.
    attention_mask: `(B, T)`, 1 on real tokens.
    prompt_lengths: number of prompt tokens in every row (the rest of a scoring row is the continuation).
    """

    kind: str
    input_ids: Any
    attention_mask: Any
    prompt_lengths: tuple[int, ...]

    def decision_mask(self, window: int) -> Any:
        """`(B, T)` bool mask of the last `window` prompt tokens of every row, on the device of `input_ids`.

        This is where an answer starts in both call kinds, e.g. for `scar.session(decision_mask=...)`: in a scoring
        forward the last positions of the row belong to the continuation, not to the prompt.
        """
        import torch

        mask = self.attention_mask.bool()
        positions = torch.arange(mask.shape[1], device=mask.device).unsqueeze(0)
        first = mask.long().argmax(dim=1, keepdim=True)  # left padding shifts the prompt, right padding does not
        end = first + torch.tensor(self.prompt_lengths, device=mask.device).unsqueeze(1)
        return (positions >= end - window) & (positions < end) & mask


def input_device(model: Any) -> Any:
    """Device the input ids of `model` go to: the execution device of its input embeddings (a model dispatched
    by accelerate reports it on the embedding's hook), else the model's own device, else the CPU."""
    import torch

    try:
        embeddings = model.get_input_embeddings()
    except (AttributeError, NotImplementedError):
        embeddings = None
    if embeddings is not None:
        execution = getattr(getattr(embeddings, "_hf_hook", None), "execution_device", None)  # accelerate dispatch
        if execution is not None:
            return torch.device(execution)
        for parameter in embeddings.parameters():
            if parameter.device.type != "meta":
                return parameter.device
    device = getattr(model, "device", None)
    return torch.device(device) if device is not None else torch.device("cpu")


def _takes_argument(function: Callable[..., Any]) -> bool:
    try:
        parameters = inspect.signature(function).parameters.values()
    except (TypeError, ValueError):
        return False
    positional = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    return any(p.kind in positional and p.default is inspect.Parameter.empty for p in parameters)


def _first_id(*candidates: Any) -> int | None:
    for candidate in candidates:
        if isinstance(candidate, (list, tuple)):
            candidate = candidate[0] if candidate else None
        if candidate is not None:
            return int(candidate)
    return None


def _until(tokens: list[int], stops: set[int]) -> list[int]:
    for index, token in enumerate(tokens):
        if token in stops:
            return tokens[:index]
    return tokens


class HFSystem:
    """A `System` over a `transformers` causal LM.

    model:        the model (any device / dtype, possibly dispatched by accelerate); inputs are moved to the device
                  of its input embeddings. It must be in eval mode.
    tok:          tokenizer the prompts are built with; only `pad_token_id` / `eos_token_id` are read here.
    activate:     zero-argument callable returning a context manager that is entered around every model call
                  (`lambda: scar.session("auto", decision_window=8)`, `lora.active`); `None` runs the plain model.
                  A callable with one required positional parameter receives a `CallContext` instead.
    batch_tokens: token budget of a generation batch: `rows * (longest prompt + max_new_tokens) <= batch_tokens`.
    max_batch:    hard cap on the rows of any batch.
    prompt_tokens: token budget of the first forward of a generation batch, `rows * longest prompt` (default
                  `min(batch_tokens, PROMPT_TOKENS)`). `batch_tokens` alone lets the rows of a batch grow as the
                  budget of new tokens shrinks: 64 rows of 900 tokens for a 16-token answer, the continuation of
                  long rows by a few tokens, the single forward of `prefill`; this is what bounds those.
    score_tokens: token budget of a scoring forward, `rows * longest sequence` (default `min(batch_tokens, 16384)`).
    logit_rows:   cap on the `(position, vocabulary)` logit rows the model returns in one scoring forward
                  (2048 rows of the 248,320-token vocabulary are 1 GiB in bfloat16).
    score_rows:   log-softmax chunk, at most 256 rows in float32 at a time.
    exact:        keep padded batches token-identical to one-prompt-at-a-time runs beyond the backbone's sparse
                  attention budget (see below). `None` (default) means yes for float32 / float64 models and no for
                  half-precision ones.
    eos_token_id / pad_token_id: override the ids taken from `model.generation_config` and the tokenizer.
    generate_kwargs: extra keyword arguments for `model.generate` (they win over the defaults below).
    log:          optional `log(message)` called after every batch.

    `stats` counts batches, tokens and seconds per call kind; `decode_steps` and `decode_rows` are the decoding
    steps and the rows times steps actually run by `generate` (rows that ended early still occupy their batch),
    which is what decoding speed under a batch shape is measured with.

    Generation is greedy with a cache. Prompts are sorted by length, left-padded with an attention mask and run in
    batches; `model.generate` derives the position ids from the mask and the Qwen4 backbone masks padding in its
    recurrent layers, its convolutions and its n-gram features, so a batch yields the same tokens as one prompt at a
    time. Scoring is teacher-forced with right padding (real tokens keep their positions). Identical teacher-forcing
    inputs are run once, the model is asked for the logits of the trailing positions that hold continuations only
    (`logits_to_keep=<int>`, when its forward has that parameter), and log-probabilities are gathered in float32
    chunks of `score_rows` rows, so no `(tokens, vocabulary)` float32 tensor is ever built.

    One limit of that equivalence is in the backbone, not here: once a sequence is longer than
    `config.indexer_budget` (2048 tokens for Qwen4-35B-A3B, 64 for the tiny test model) its sparse attention keeps
    the top-scoring key groups with `torch.topk`, and groups tied at a score of exactly zero are picked by tensor
    layout, which padding changes (logits move by about 1e-2 on the tiny model; with a stable sort the difference
    vanishes). With `exact`, a row that can pass the budget is therefore never padded: it only shares a batch with
    rows of its own length. That costs batch size, so it is off by default in half precision, where batch
    composition perturbs the arithmetic anyway.
    """

    def __init__(
        self,
        model: Any,
        tok: Any,
        activate: Callable[..., Any] | None = None,
        batch_tokens: int = 48_000,
        *,
        name: str = "hf",
        max_batch: int = 64,
        prompt_tokens: int | None = None,
        score_tokens: int | None = None,
        logit_rows: int = 2048,
        score_rows: int = 256,
        exact: bool | None = None,
        eos_token_id: int | Sequence[int] | None = None,
        pad_token_id: int | None = None,
        generate_kwargs: dict[str, Any] | None = None,
        log: Callable[[str], None] | None = None,
    ) -> None:
        if batch_tokens < 1 or max_batch < 1 or logit_rows < 1:
            raise ValueError("batch_tokens, max_batch and logit_rows must be positive")
        if prompt_tokens is not None and prompt_tokens < 1:
            raise ValueError("prompt_tokens must be positive")
        if not 1 <= score_rows <= 256:
            raise ValueError("score_rows must be between 1 and 256")
        self.model, self.tok, self.name = model, tok, name
        self.activate = activate
        self._wants_context = activate is not None and _takes_argument(activate)
        self.batch_tokens, self.max_batch = int(batch_tokens), int(max_batch)
        self.prompt_tokens = int(prompt_tokens) if prompt_tokens is not None else min(self.batch_tokens, PROMPT_TOKENS)
        self.score_tokens = int(score_tokens) if score_tokens is not None else min(self.batch_tokens, 16_384)
        self.logit_rows, self.score_rows = int(logit_rows), int(score_rows)
        self.exact = exact
        if eos_token_id is None:
            self.eos_token_ids = eos_ids(model, tok)
        else:
            self.eos_token_ids = [
                int(e) for e in (eos_token_id if isinstance(eos_token_id, (list, tuple)) else [eos_token_id])
            ]
        generation_config = getattr(model, "generation_config", None)
        pad = _first_id(
            pad_token_id,
            getattr(tok, "pad_token_id", None),
            getattr(generation_config, "pad_token_id", None),
            self.eos_token_ids,
        )
        if pad is None:
            raise ValueError("no padding id: pass pad_token_id or give the tokenizer a pad_token_id")
        self.pad_token_id = pad
        self.generate_kwargs = dict(generate_kwargs or {})
        # Plain greedy decoding whatever the checkpoint's generation config says (Qwen4 ships do_sample=True,
        # temperature / top_p / top_k): unset only what is set, so wrappers with a bare `generate` keep working.
        self._greedy: dict[str, Any] = {
            knob: None
            for knob in ("temperature", "top_p", "top_k")
            if getattr(generation_config, knob, None) is not None
        }
        if getattr(generation_config, "num_beams", None) not in (None, 1):
            self._greedy["num_beams"] = 1
        self.log = log
        try:
            self._keep = "logits_to_keep" in inspect.signature(model.forward).parameters
        except (TypeError, ValueError, AttributeError):
            self._keep = False
        self.stats: dict[str, float] = dict.fromkeys(
            (
                "generate_batches",
                "prompt_tokens",
                "new_tokens",
                "generate_seconds",
                "score_batches",
                "score_tokens",
                "score_seconds",
                "decode_steps",
                "decode_rows",
                "prefill_batches",
                "prefill_seconds",
            ),
            0,
        )

    # ------------------------------------------------------------------ plumbing
    def _device(self) -> Any:
        """Device the input ids go to: the execution device of the input embeddings."""
        return input_device(self.model)

    def _pad_limit(self) -> int | None:
        """Longest sequence that may be padded without changing its result (`None`: any), see the class docstring."""
        import torch

        exact = self.exact
        if exact is None:
            dtype = getattr(self.model, "dtype", None)
            if not isinstance(dtype, torch.dtype):  # a bare wrapper: look at its weights, assume float32 without any
                parameters = getattr(self.model, "parameters", None)
                floating = (p.dtype for p in (parameters() if callable(parameters) else ()) if p.is_floating_point())
                dtype = next(floating, torch.float32)
            exact = dtype in (torch.float32, torch.float64)
        if not exact:
            return None
        config = getattr(self.model, "config", None)
        for candidate in (config, getattr(config, "text_config", None)):
            budget = getattr(candidate, "indexer_budget", None)
            if isinstance(budget, int) and budget > 0:
                return budget
        return None

    def _active(self, context: CallContext) -> Any:
        if self.activate is None:
            return contextlib.nullcontext()
        manager = self.activate(context) if self._wants_context else self.activate()
        return contextlib.nullcontext() if manager is None else manager

    def _say(self, message: str) -> None:
        if self.log is not None:
            self.log(f"[{self.name}] {message}")

    # ------------------------------------------------------------------ generation
    def _generation_batches(
        self, order: list[int], prompts: list[list[int]], budgets: list[int]
    ) -> Iterator[list[int]]:
        limit = self._pad_limit()
        batch: list[int] = []
        width = new = 0
        for index in order:  # longest prompt first, so the first row of a batch sets its width
            length = len(prompts[index])
            most = max(new, budgets[index])
            rows = len(batch) + 1
            full = (
                rows > self.max_batch or rows * (width + most) > self.batch_tokens or rows * width > self.prompt_tokens
            )
            fragile = limit is not None and length < width and length + budgets[index] > limit  # it would be padded
            if batch and (full or fragile):
                yield batch
                batch, most = [], budgets[index]
            if not batch:
                width = length
            batch.append(index)
            new = most
        if batch:
            yield batch

    def generate(
        self,
        prompts: Sequence[Sequence[int]],
        max_new_tokens: int | Sequence[int],
        *,
        stop_ids: Sequence[int] | None = None,
    ) -> list[list[int]]:
        """Greedy continuations, in the order of `prompts`: new tokens only, cut before the first end-of-sequence
        (or `stop_ids`) token, so neither that token nor batch padding is returned.

        max_new_tokens: one budget for all prompts or one per prompt (a row is cut at its own budget; greedy
                        decoding makes that identical to generating with the smaller budget).
        stop_ids:       extra token ids that end a row for this call, e.g. `</think>`.
        """
        import torch

        prompts = [to_ids(prompt) for prompt in prompts]
        if isinstance(max_new_tokens, int):
            budgets = [max_new_tokens] * len(prompts)
        else:
            budgets = [int(budget) for budget in max_new_tokens]
            if len(budgets) != len(prompts):
                raise ValueError(f"got {len(budgets)} token budgets for {len(prompts)} prompts")
        if any(budget < 0 for budget in budgets):
            raise ValueError("max_new_tokens must not be negative")
        if any(not prompt for prompt in prompts):
            raise ValueError("generate needs non-empty prompts")
        stops = list(dict.fromkeys([*self.eos_token_ids, *(int(s) for s in stop_ids or ())]))
        stop_set = set(stops)
        outputs: list[list[int]] = [[] for _ in prompts]
        order = sorted(
            (i for i in range(len(prompts)) if budgets[i] > 0), key=lambda i: (-len(prompts[i]), -budgets[i], i)
        )
        device, done = self._device(), 0
        for batch in self._generation_batches(order, prompts, budgets):
            started = time.perf_counter()
            width, new = max(len(prompts[i]) for i in batch), max(budgets[i] for i in batch)
            ids = torch.full((len(batch), width), self.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(batch), width), dtype=torch.long)
            for row, index in enumerate(batch):
                prompt = prompts[index]
                ids[row, width - len(prompt) :] = torch.tensor(prompt, dtype=torch.long)
                mask[row, width - len(prompt) :] = 1
            ids, mask = ids.to(device), mask.to(device)
            arguments: dict[str, Any] = {
                "max_new_tokens": new,
                "do_sample": False,
                "use_cache": True,
                "eos_token_id": stops or None,
                "pad_token_id": self.pad_token_id,
            }
            arguments.update(self._greedy)
            arguments.update(self.generate_kwargs)
            context = CallContext("generate", ids, mask, tuple(len(prompts[i]) for i in batch))
            with torch.no_grad(), self._active(context):
                sequences = self.model.generate(input_ids=ids, attention_mask=mask, **arguments)
            sequences = getattr(sequences, "sequences", sequences)
            rows = sequences[:, width:].tolist()
            self.stats["decode_steps"] += sequences.shape[1] - width
            self.stats["decode_rows"] += (sequences.shape[1] - width) * len(batch)
            produced = 0
            for row, index in enumerate(batch):
                outputs[index] = _until(rows[row][: budgets[index]], stop_set)
                produced += len(outputs[index])
            done += len(batch)
            elapsed = time.perf_counter() - started
            self.stats["generate_batches"] += 1
            self.stats["prompt_tokens"] += sum(len(prompts[i]) for i in batch)
            self.stats["new_tokens"] += produced
            self.stats["generate_seconds"] += elapsed
            self._say(
                f"generate {done}/{len(order)}: {len(batch)} rows, prompt <= {width}, new <= {new}, "
                f"{produced} tokens kept, {elapsed:.1f} s"
            )
        return outputs

    def prefill(self, prompts: Sequence[Sequence[int]], read: Callable[[CallContext, Any], Sequence[Any]]) -> list[Any]:
        """The first forward of `generate` on every prompt, and nothing after it.

        The prompts are batched exactly as in `generate` (sorted by length, left-padded, attention mask, the same
        `activate` context) and the model is asked for one token, which takes one forward over the prompts: the
        inputs, the cache and an adapter's view of the call are those of a real generation. Right after the forward
        of a batch, still inside the context, `read(context, logits)` is called: `logits` are the
        `(rows, vocabulary)` next-token logits at the end of the prompts as `model.generate` returns them (float32
        in current `transformers`, whatever the model's dtype), `context` is the
        `CallContext` of the batch (`kind == "prefill"`). `read` returns one value per row; the values come back
        in the order of `prompts`. What an adapter published for this forward (`last_outputs`) is still there when
        `read` runs.
        """
        import torch

        prompts = [to_ids(prompt) for prompt in prompts]
        if any(not prompt for prompt in prompts):
            raise ValueError("prefill needs non-empty prompts")
        outputs: list[Any] = [None] * len(prompts)
        order = sorted(range(len(prompts)), key=lambda i: (-len(prompts[i]), i))
        device = self._device()
        for batch in self._generation_batches(order, prompts, [1] * len(prompts)):
            started = time.perf_counter()
            width = max(len(prompts[i]) for i in batch)
            ids = torch.full((len(batch), width), self.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(batch), width), dtype=torch.long)
            for row, index in enumerate(batch):
                prompt = prompts[index]
                ids[row, width - len(prompt) :] = torch.tensor(prompt, dtype=torch.long)
                mask[row, width - len(prompt) :] = 1
            ids, mask = ids.to(device), mask.to(device)
            arguments: dict[str, Any] = {"do_sample": False, "use_cache": True, "pad_token_id": self.pad_token_id}
            arguments.update(self._greedy)
            arguments.update(self.generate_kwargs)
            arguments.update(max_new_tokens=1, return_dict_in_generate=True, output_logits=True)
            context = CallContext("prefill", ids, mask, tuple(len(prompts[i]) for i in batch))
            with torch.no_grad(), self._active(context):
                generated = self.model.generate(input_ids=ids, attention_mask=mask, **arguments)
                logits = getattr(generated, "logits", None)
                if not logits or logits[0].shape[0] != len(batch):
                    raise RuntimeError("the model's generate did not return the logits of its first step")
                values = list(read(context, logits[0]))
            if len(values) != len(batch):
                raise ValueError(f"read returned {len(values)} values for {len(batch)} rows")
            for index, value in zip(batch, values):
                outputs[index] = value
            self.stats["prefill_batches"] += 1
            self.stats["prefill_seconds"] += time.perf_counter() - started
        return outputs

    # ------------------------------------------------------------------ scoring
    def _score_batches(
        self, order: list[int], rows: list[tuple[list[int], int]]
    ) -> Iterator[tuple[list[int], int, int]]:
        """Batches of row indices with their width and the first position whose logits are needed: the last
        prompt token of the shortest prompt. The last needed position is always the end of the longest row, so
        the needed logits are the trailing `width - first` positions."""
        limit = self._pad_limit()
        batch: list[int] = []
        width = low = 0
        pinned: int | None = None  # length of the rows of this batch that must not be padded
        for index in order:
            sequence, prompt_length = rows[index]
            length, first = len(sequence), prompt_length - 1
            wide = max(width, length) if batch else length
            lo = min(low, first) if batch else first
            count = len(batch) + 1
            kept = wide - lo if self._keep else wide
            full = count > self.max_batch or count * wide > self.score_tokens or count * kept > self.logit_rows
            fragile = limit is not None and (
                (pinned is not None and pinned != wide) or (length > limit and length != wide)
            )
            if batch and (full or fragile):
                yield batch, width, low
                batch, wide, lo, pinned = [], length, first, None
            batch.append(index)
            width, low = wide, lo
            if limit is not None and length > limit:
                pinned = length
        if batch:
            yield batch, width, low

    def choice_logprobs(
        self, prompts: Sequence[Sequence[int]], choices: Sequence[Sequence[Sequence[int]]]
    ) -> list[list[float]]:
        """`out[i][j]`: sum over the tokens of `choices[i][j]` of `log p(token | prompts[i], previous tokens)`.

        Natural logarithm, float32 log-softmax of the model's logits; an empty continuation scores 0.0.
        """
        import torch

        if len(prompts) != len(choices):
            raise ValueError(f"got {len(choices)} choice lists for {len(prompts)} prompts")
        results = [[0.0] * len(options) for options in choices]
        # unique teacher-forcing inputs: (prompt + continuation[:-1], prompt length)
        rows: list[tuple[list[int], int]] = []
        row_of: dict[tuple[int, tuple[int, ...]], int] = {}
        prompt_of: dict[tuple[int, ...], int] = {}
        wanted: list[list[tuple[int, int, int]]] = []  # per row: (position, target token, job)
        jobs: list[tuple[int, int]] = []
        for i, (prompt, options) in enumerate(zip(prompts, choices)):
            prompt = to_ids(prompt)
            if not prompt:
                raise ValueError("choice_logprobs needs non-empty prompts")
            prompt_index = prompt_of.setdefault(tuple(prompt), len(prompt_of))
            for j, option in enumerate(options):
                option = to_ids(option)
                if not option:
                    continue
                key = (prompt_index, tuple(option[:-1]))
                row = row_of.get(key)
                if row is None:
                    row = row_of[key] = len(rows)
                    rows.append((prompt + option[:-1], len(prompt)))
                    wanted.append([])
                wanted[row].extend((len(prompt) - 1 + k, token, len(jobs)) for k, token in enumerate(option))
                jobs.append((i, j))
        totals = [0.0] * len(jobs)
        order = sorted(range(len(rows)), key=lambda r: (-rows[r][1], -len(rows[r][0]), r))
        device, done = self._device(), 0
        for batch, width, low in self._score_batches(order, rows):
            started = time.perf_counter()
            ids = torch.full((len(batch), width), self.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(batch), width), dtype=torch.long)
            for b, row in enumerate(batch):
                sequence = rows[row][0]
                ids[b, : len(sequence)] = torch.tensor(sequence, dtype=torch.long)
                mask[b, : len(sequence)] = 1
            ids, mask = ids.to(device), mask.to(device)
            arguments: dict[str, Any] = {"input_ids": ids, "attention_mask": mask}
            if self._keep and low > 0:
                arguments["logits_to_keep"] = width - low  # the trailing positions: a plain slice of the hidden states
            context = CallContext("score", ids, mask, tuple(rows[row][1] for row in batch))
            with torch.no_grad(), self._active(context):
                logits = self.model(**arguments).logits
            if logits.shape[1] == width:
                offset = 0
            elif logits.shape[1] == width - low:
                offset = low
            else:
                raise RuntimeError(
                    f"the model returned logits for {logits.shape[1]} positions, expected {width - low} or {width}"
                )
            vocabulary = logits.shape[-1]
            # distinct (row, position) logit rows of this batch, and the (logit row, target, job) triples read from them
            place: dict[tuple[int, int], int] = {}
            at_batch: list[int] = []
            at_time: list[int] = []
            triples: list[tuple[int, int, int]] = []
            for b, row in enumerate(batch):
                for position, token, job in wanted[row]:
                    if not 0 <= token < vocabulary:
                        raise ValueError(f"continuation token {token} is outside the vocabulary of {vocabulary}")
                    index = place.setdefault((b, position), len(place))
                    if index == len(at_batch):
                        at_batch.append(b)
                        at_time.append(position - offset)
                    triples.append((index, token, job))
            triples.sort(key=lambda triple: triple[0])
            keys = [triple[0] for triple in triples]
            for start in range(0, len(at_batch), self.score_rows):
                stop = min(start + self.score_rows, len(at_batch))
                chunk = logits[
                    torch.tensor(at_batch[start:stop], device=logits.device),
                    torch.tensor(at_time[start:stop], device=logits.device),
                ]
                log_probs = torch.log_softmax(chunk.float(), dim=-1)
                first, last = bisect_left(keys, start), bisect_left(keys, stop)
                picked = log_probs[
                    torch.tensor([index - start for index, _, _ in triples[first:last]], device=logits.device),
                    torch.tensor([token for _, token, _ in triples[first:last]], device=logits.device),
                ]
                for (_, _, job), value in zip(triples[first:last], picked.double().cpu().tolist()):
                    totals[job] += value
                del chunk, log_probs, picked
            del logits
            done += len(batch)
            elapsed = time.perf_counter() - started
            self.stats["score_batches"] += 1
            self.stats["score_tokens"] += sum(len(rows[row][0]) for row in batch)
            self.stats["score_seconds"] += elapsed
            self._say(
                f"score {done}/{len(rows)}: {len(batch)} rows x {width} tokens, {len(at_batch)} logit rows, "
                f"{elapsed:.1f} s"
            )
        for (i, j), total in zip(jobs, totals):
            results[i][j] = total
        return results
