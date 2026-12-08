"""HFSystem on the tiny backbone: batched greedy generation, teacher-forced choice scoring, `activate`, batching."""

from __future__ import annotations

import contextlib
import math
import types

import pytest
import torch
from conftest import build_model

from scar_moe.eval.chat import THINK_CLOSE, answer_ids, chat_ids, control_id, encode_text
from scar_moe.eval.system import PROMPT_TOKENS, CallContext, HFSystem, System, input_device
from scar_moe.eval.toy import ToyTokenizer

TOK = ToyTokenizer()
NO_EOS = [511]  # a token the tiny model does not produce in these tests


def random_prompts(lengths, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return [torch.randint(16, 512, (length,), generator=generator).tolist() for length in lengths]


def greedy(model, prompt, new, eos):
    """Reference: one prompt, no padding, plain `model.generate`, cut before the first eos."""
    ids = torch.tensor([prompt])
    with torch.no_grad():
        out = model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=new, do_sample=False, use_cache=True,
            eos_token_id=eos, pad_token_id=TOK.pad_token_id, temperature=None, top_p=None, top_k=None,
        )  # fmt: skip
    row = out[0, len(prompt) :].tolist()
    return next((row[:k] for k, token in enumerate(row) if token in eos), row)


def reference_logprob(model, prompt, option):
    """Reference: one un-padded forward over exactly the teacher-forcing input, float64 log-softmax."""
    if not option:
        return 0.0
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([prompt + option[:-1]])).logits[0].double()
    log_probs = torch.log_softmax(logits, dim=-1)
    return sum(log_probs[len(prompt) - 1 + k, token].item() for k, token in enumerate(option))


class Recorder:
    """A bare wrapper (not a `PreTrainedModel`) that records every call: what a competitor's model looks like."""

    def __init__(self, model, keep=True):
        self.model, self.calls, self.inside = model, [], None
        self.generation_config, self.config = model.generation_config, model.config
        if keep:
            self.forward = lambda input_ids=None, attention_mask=None, logits_to_keep=0: None
        else:
            self.forward = lambda input_ids=None, attention_mask=None: None

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def parameters(self):
        return self.model.parameters()

    def generate(self, **kwargs):
        self.calls.append(("generate", kwargs, self.inside))
        return self.model.generate(**kwargs)

    def __call__(self, **kwargs):
        self.calls.append(("forward", kwargs, self.inside))
        return self.model(**kwargs)


@pytest.fixture(scope="module")
def model():
    """Tiny backbone with the generation config of the real checkpoint (sampling on, two eos ids)."""
    model = build_model()
    config = model.generation_config
    config.do_sample, config.temperature, config.top_k, config.top_p = True, 1.0, 20, 0.95
    config.eos_token_id, config.pad_token_id = [TOK.eos_token_id, TOK.pad_token_id], TOK.pad_token_id
    return model


# ---------------------------------------------------------------------------------------------- generation
def test_batched_generation_equals_one_prompt_at_a_time(model):
    lengths = [5, 9, 9, 14, 23, 40, 3, 31, 17, 44, 12, 9]  # all stay below the sparse-attention budget of 64
    prompts = random_prompts(lengths)
    logs = []
    system = HFSystem(model, TOK, name="base", log=logs.append)
    assert isinstance(system, System) and system.eos_token_ids == [TOK.eos_token_id, TOK.pad_token_id]
    batched = system.generate(prompts, 16)
    assert system.stats["generate_batches"] == 1 and len(logs) == 1 and "12 rows" in logs[0]
    assert batched == [greedy(model, prompt, 16, system.eos_token_ids) for prompt in prompts]
    assert all(len(row) == 16 and all(isinstance(token, int) for token in row) for row in batched)
    assert system.stats["prompt_tokens"] == sum(lengths) and system.stats["new_tokens"] == 16 * len(prompts)
    # deterministic although the checkpoint's generation config asks for sampling
    assert system.generate(prompts, 16) == batched
    # tensors and tuples are accepted as prompts
    assert system.generate([torch.tensor(prompts[0]), tuple(prompts[1])], 4) == [batched[0][:4], batched[1][:4]]


def test_batched_generation_is_exact_beyond_the_sparse_attention_budget(model):
    lengths = [70, 5, 90, 90, 120, 75, 66, 60, 61, 130, 33, 90]
    prompts = random_prompts(lengths, seed=3)
    system = HFSystem(model, TOK)
    assert system._pad_limit() == model.config.indexer_budget == 64
    batched = system.generate(prompts, 12)
    assert batched == [greedy(model, prompt, 12, system.eos_token_ids) for prompt in prompts]
    # rows that can pass the budget are only batched with rows of their own length; the short ones share a batch
    assert 1 < system.stats["generate_batches"] < len(prompts)
    loose = HFSystem(model, TOK, exact=False)
    assert loose._pad_limit() is None and len(loose.generate(prompts, 12)) == len(prompts)
    assert loose.stats["generate_batches"] == 1
    half = types.SimpleNamespace(
        dtype=torch.bfloat16, config=model.config, generation_config=model.generation_config, forward=model.forward
    )
    assert HFSystem(half, TOK)._pad_limit() is None and HFSystem(half, TOK, exact=True)._pad_limit() == 64


def test_generation_stops_at_eos_and_returns_neither_eos_nor_padding(model):
    prompts = random_prompts([7, 21, 13, 30, 9, 26, 18, 11], seed=5)
    free = HFSystem(model, TOK, eos_token_id=NO_EOS).generate(prompts, 24)
    assert all(len(row) == 24 for row in free)
    # an "eos" that the model emits at different steps in different rows (and never in some)
    counts = {}
    for row in free:
        for token in set(row[1:]):
            counts[token] = counts.get(token, 0) + 1
    eos = max(sorted(counts), key=lambda token: (counts[token] < len(free), counts[token]))
    expected = [row[: row.index(eos)] if eos in row else row for row in free]
    assert len({len(row) for row in expected}) > 2 and any(len(row) == 24 for row in expected)
    for system in (HFSystem(model, TOK, eos_token_id=eos), HFSystem(model, TOK, eos_token_id=[eos], max_batch=1)):
        assert system.eos_token_ids == [eos]
        assert system.generate(prompts, 24) == expected
    assert expected == [greedy(model, prompt, 24, [eos]) for prompt in prompts]
    assert all(eos not in row for row in expected)
    # `stop_ids` end a row for one call only, on top of the configured eos
    base = HFSystem(model, TOK, eos_token_id=NO_EOS)
    assert base.generate(prompts, 24, stop_ids=[eos]) == expected and base.generate(prompts, 24) == free


def test_per_prompt_budgets_cut_rows_like_separate_calls(model):
    prompts = random_prompts([12, 8, 30, 19, 5], seed=7)
    system = HFSystem(model, TOK, eos_token_id=NO_EOS)
    full = system.generate(prompts, 20)
    budgets = [20, 0, 7, 1, 13]
    assert system.generate(prompts, budgets) == [row[:budget] for row, budget in zip(full, budgets)]
    assert system.generate(prompts, 0) == [[] for _ in prompts] and system.generate([], 5) == []
    with pytest.raises(ValueError, match="budgets"):
        system.generate(prompts, [1, 2])
    with pytest.raises(ValueError, match="negative"):
        system.generate(prompts, -1)
    with pytest.raises(ValueError, match="non-empty"):
        system.generate([[]], 3)


def test_generation_batches_are_left_padded_sorted_and_sized_by_the_token_budget(model):
    lengths = [10, 30, 20, 30, 5, 25, 15]
    prompts = random_prompts(lengths, seed=9)
    recorder = Recorder(model)
    system = HFSystem(recorder, TOK, batch_tokens=3 * (30 + 8), max_batch=64, eos_token_id=NO_EOS)
    outputs = system.generate(prompts, 8)
    assert outputs == HFSystem(model, TOK, eos_token_id=NO_EOS).generate(prompts, 8)  # order restored
    shapes = []
    for kind, kwargs, _ in recorder.calls:
        assert kind == "generate" and kwargs["do_sample"] is False and kwargs["use_cache"] is True
        assert (
            kwargs["max_new_tokens"] == 8
            and kwargs["pad_token_id"] == TOK.pad_token_id
            and kwargs["eos_token_id"] == NO_EOS
        )
        ids, mask = kwargs["input_ids"], kwargs["attention_mask"]
        assert ids.dtype == torch.long and ids.shape == mask.shape
        real = mask.sum(dim=1).tolist()
        assert real == sorted(real, reverse=True) and real[0] == ids.shape[1]
        for row, count in enumerate(real):  # padding on the left only, filled with the pad id
            assert mask[row, : ids.shape[1] - count].sum() == 0 and mask[row, ids.shape[1] - count :].all()
            assert (ids[row, : ids.shape[1] - count] == TOK.pad_token_id).all()
        assert ids.shape[0] * (ids.shape[1] + 8) <= system.batch_tokens
        shapes.append(tuple(ids.shape))
    assert shapes == [(3, 30), (4, 20)]  # sorted by length: 30 30 25 | 20 15 10 5 (4 * (20 + 8) fits the budget)
    capped = HFSystem(Recorder(model), TOK, max_batch=2, eos_token_id=NO_EOS)
    capped.generate(prompts, 8)
    assert [call[1]["input_ids"].shape[0] for call in capped.model.calls] == [2, 2, 2, 1]
    # a single prompt larger than the budget still runs, alone
    alone = HFSystem(Recorder(model), TOK, batch_tokens=10, eos_token_id=NO_EOS)
    assert alone.generate(prompts, 8) == outputs and len(alone.model.calls) == len(prompts)


def test_the_first_forward_of_a_batch_has_its_own_token_budget(model):
    """A short answer to long prompts: the budget of the batch alone would run all of them in one forward."""
    lengths = [40, 12, 40, 33, 8, 25, 40, 19]
    prompts = random_prompts(lengths, seed=11)
    plain = HFSystem(Recorder(model), TOK, eos_token_id=NO_EOS)
    assert plain.prompt_tokens == min(plain.batch_tokens, PROMPT_TOKENS) == 24_000
    expected = plain.generate(prompts, 2)
    assert [tuple(call[1]["input_ids"].shape) for call in plain.model.calls] == [(8, 40)]
    assert expected == [greedy(model, prompt, 2, NO_EOS) for prompt in prompts]
    # a budget of the batch below the default is the stricter rule: nothing changes for such a system
    assert HFSystem(model, TOK, batch_tokens=5_000).prompt_tokens == 5_000
    recorder = Recorder(model)
    system = HFSystem(recorder, TOK, prompt_tokens=100, eos_token_id=NO_EOS)
    assert system.generate(prompts, 2) == expected  # the same tokens, in the order of the prompts
    shapes = [tuple(call[1]["input_ids"].shape) for call in recorder.calls]
    assert shapes == [(2, 40), (2, 40), (4, 25)]  # 40 40 | 40 33 | 25 19 12 8: rows * longest prompt <= 100
    # the continuation of long rows by a few tokens, as a staged generation asks for it
    recorder.calls.clear()
    assert system.generate(prompts, [1, 0, 2, 2, 0, 1, 2, 0]) == [
        row[:budget] for row, budget in zip(expected, [1, 0, 2, 2, 0, 1, 2, 0])
    ]
    assert [tuple(call[1]["input_ids"].shape) for call in recorder.calls] == [(2, 40), (2, 40), (1, 25)]
    # the single forward of `prefill` is batched by the same rule
    seen = []
    system.prefill(prompts, lambda context, logits: [seen.append(tuple(context.input_ids.shape))] * len(logits))
    assert seen == shapes and system.stats["prefill_batches"] == 3
    # a prompt longer than the budget runs alone
    alone = HFSystem(Recorder(model), TOK, prompt_tokens=30, eos_token_id=NO_EOS)
    assert alone.generate(prompts, 2) == expected
    assert [tuple(call[1]["input_ids"].shape) for call in alone.model.calls] == [
        (1, 40), (1, 40), (1, 40), (1, 33), (1, 25), (1, 19), (2, 12),
    ]  # fmt: skip
    with pytest.raises(ValueError, match="prompt_tokens"):
        HFSystem(model, TOK, prompt_tokens=0)


def test_sampling_knobs_are_unset_only_when_the_checkpoint_sets_them(model):
    system = HFSystem(model, TOK)
    assert system._greedy == {"temperature": None, "top_p": None, "top_k": None}
    bare = types.SimpleNamespace(
        generation_config=types.SimpleNamespace(eos_token_id=4, pad_token_id=None, num_beams=4), config=None
    )
    assert HFSystem(bare, TOK)._greedy == {"num_beams": 1}
    assert HFSystem(model, TOK, generate_kwargs={"repetition_penalty": 1.0}).generate(
        random_prompts([6]), 3
    ) == system.generate(random_prompts([6]), 3)


# ---------------------------------------------------------------------------------------------- scoring
def chat_prompts(count, effort="off"):
    return [
        chat_ids(TOK, [{"role": "user", "content": f"Q{i}: is {i} even?" + " Really?" * (i % 3)}], effort)[
            -(28 + 5 * (i % 4)) :
        ]
        for i in range(count)
    ]


def test_choice_logprobs_match_single_forwards(model):
    prompts = chat_prompts(7)
    yes_no = [encode_text(TOK, word) for word in ("Yes", "yes", "No", "no")]
    choices = [list(yes_no) for _ in prompts]
    choices[2] = [answer_ids(TOK, "It is even."), answer_ids(TOK, "It is odd, surely."), [], encode_text(TOK, "It is")]
    choices[4] = [answer_ids(TOK, "Even."), answer_ids(TOK, "Even!"), answer_ids(TOK, "Even.")]
    choices[5] = []
    system = HFSystem(model, TOK)
    scores = system.choice_logprobs(prompts, choices)
    assert [len(row) for row in scores] == [len(row) for row in choices]
    for prompt, options, row in zip(prompts, choices, scores):
        for option, score in zip(options, row):
            assert isinstance(score, float) and score == pytest.approx(
                reference_logprob(model, prompt, option), abs=2e-5
            )
    assert scores[2][2] == 0.0 and scores[4][0] == scores[4][2] and all(score < 0 for score in scores[0])
    # single-token choices are a distribution over the next token: their probabilities sum to less than one
    assert sum(torch.tensor(scores[0]).exp()).item() < 1.0
    # tiny chunks, tiny batches and a model without `logits_to_keep` give the same numbers
    for variant in (
        HFSystem(model, TOK, score_rows=3, logit_rows=5, max_batch=2),
        HFSystem(Recorder(model, keep=False), TOK),
    ):
        again = variant.choice_logprobs(prompts, choices)
        assert all(a == pytest.approx(b, abs=2e-5) for x, y in zip(again, scores) for a, b in zip(x, y))


def test_choice_logprobs_are_exact_beyond_the_sparse_attention_budget(model):
    prompts = [
        chat_ids(
            TOK,
            [{"role": "user", "content": f"Question {i}: is {i} even? Answer with Yes or No." + " Really?" * (i % 3)}],
            "off",
        )
        for i in range(6)
    ]
    assert min(len(prompt) for prompt in prompts) > model.config.indexer_budget
    choices = [
        [encode_text(TOK, "Yes"), encode_text(TOK, "No"), answer_ids(TOK, "It depends on the number.")] for _ in prompts
    ]
    system = HFSystem(model, TOK)
    scores = system.choice_logprobs(prompts, choices)
    for prompt, options, row in zip(prompts, choices, scores):
        for option, score in zip(options, row):
            assert score == pytest.approx(reference_logprob(model, prompt, option), abs=2e-5)
    assert system.stats["score_batches"] > 1  # rows longer than the budget are never padded


def test_choice_logprobs_run_identical_inputs_once_and_ask_for_the_needed_logits_only(model, monkeypatch):
    prompts = chat_prompts(6)
    yes_no = [encode_text(TOK, word) for word in ("Yes", "yes", "No", "no")]
    recorder = Recorder(model)
    system = HFSystem(recorder, TOK, score_rows=4)
    chunks = []
    original = torch.log_softmax
    monkeypatch.setattr(
        torch,
        "log_softmax",
        lambda tensor, dim: chunks.append((tuple(tensor.shape), tensor.dtype)) or original(tensor, dim=dim),
    )
    scores = system.choice_logprobs(prompts, [yes_no] * len(prompts))
    monkeypatch.undo()
    ((kind, kwargs, _),) = recorder.calls
    ids, mask = kwargs["input_ids"], kwargs["attention_mask"]
    # four single-token choices share the prompt: six rows, one forward, right padding
    assert kind == "forward" and ids.shape == (6, max(len(prompt) for prompt in prompts))
    lengths = mask.sum(dim=1).tolist()
    assert sorted(lengths) == sorted(len(prompt) for prompt in prompts)
    for row, count in enumerate(lengths):
        assert mask[row, :count].all() and mask[row, count:].sum() == 0 and (ids[row, count:] == TOK.pad_token_id).all()
    # only the trailing positions are projected: from the last prompt token of the shortest row to the end
    assert kwargs["logits_to_keep"] == max(lengths) - (min(lengths) - 1) and isinstance(kwargs["logits_to_keep"], int)
    # float32 log-softmax over at most `score_rows` rows at a time, one row per prompt
    assert [shape[0] for shape, _ in chunks] == [4, 2] and all(
        dtype == torch.float32 and shape[1] == 512 for shape, dtype in chunks
    )
    assert all(
        score == pytest.approx(reference_logprob(model, prompt, option), abs=2e-5)
        for prompt, row in zip(prompts, scores)
        for option, score in zip(yes_no, row)
    )
    with pytest.raises(ValueError, match="between 1 and 256"):
        HFSystem(model, TOK, score_rows=257)


def test_choice_logprobs_reject_bad_input(model):
    system = HFSystem(model, TOK)
    with pytest.raises(ValueError, match="choice lists"):
        system.choice_logprobs([[20, 21]], [])
    with pytest.raises(ValueError, match="non-empty"):
        system.choice_logprobs([[]], [[[20]]])
    with pytest.raises(ValueError, match="outside the vocabulary"):
        system.choice_logprobs([[20, 21]], [[[512]]])
    assert system.choice_logprobs([], []) == []


def test_half_precision_model_scores_in_float32_chunks(monkeypatch):
    model = build_model().to(torch.bfloat16)
    prompts = chat_prompts(3)
    choices = [[encode_text(TOK, "Yes"), answer_ids(TOK, "No.")] for _ in prompts]
    dtypes = []
    original = torch.log_softmax
    monkeypatch.setattr(
        torch, "log_softmax", lambda tensor, dim: dtypes.append(tensor.dtype) or original(tensor, dim=dim)
    )
    try:
        system = HFSystem(model, TOK, eos_token_id=NO_EOS)
        scores = system.choice_logprobs(prompts, choices)
        tokens = system.generate(prompts, 4)
    except (RuntimeError, NotImplementedError) as error:  # an operator without a bfloat16 CPU kernel
        pytest.skip(f"bfloat16 is not runnable on this CPU build: {error}")
    assert dtypes and all(dtype == torch.float32 for dtype in dtypes)
    assert all(isinstance(score, float) and score < 0 and math.isfinite(score) for row in scores for score in row)
    assert [len(row) for row in tokens] == [4, 4, 4] and system._pad_limit() is None


# ---------------------------------------------------------------------------------------------- activate
def test_activate_is_entered_around_every_model_call(model):
    recorder = Recorder(model)
    entered = []

    @contextlib.contextmanager
    def session():
        entered.append("in")
        recorder.inside = True
        try:
            yield
        finally:
            recorder.inside = None
            entered.append("out")

    system = HFSystem(recorder, TOK, activate=session, max_batch=2, eos_token_id=NO_EOS)
    prompts = chat_prompts(3)
    system.generate(prompts, 3)
    system.choice_logprobs(prompts, [[encode_text(TOK, "Yes")]] * 3)
    assert len(recorder.calls) == 4 and all(inside for _, _, inside in recorder.calls)
    assert entered == ["in", "out"] * 4 and recorder.inside is None
    # a factory may return None (nothing to enter), and exceptions leave the context
    assert HFSystem(model, TOK, activate=lambda: None, eos_token_id=NO_EOS).generate(prompts, 2) == [
        row[:2] for row in system.generate(prompts, 3)
    ]

    def broken(**kwargs):
        raise RuntimeError("boom")

    recorder.generate = broken
    with pytest.raises(RuntimeError, match="boom"):
        system.generate(prompts, 3)
    assert recorder.inside is None and entered[-1] == "out"


def test_activate_with_one_parameter_receives_the_call_context(model):
    seen = []

    def session(context):
        seen.append(context)
        return contextlib.nullcontext()

    system = HFSystem(model, TOK, activate=session, eos_token_id=NO_EOS)
    prompts = random_prompts([9, 6, 12], seed=11)
    system.generate(prompts, 2)
    system.choice_logprobs(prompts, [[[20, 21, 22]], [[20]], [[20, 21]]])
    generation, scoring = seen
    assert isinstance(generation, CallContext) and (generation.kind, scoring.kind) == ("generate", "score")
    assert generation.prompt_lengths == (12, 9, 6) and scoring.prompt_lengths == (12, 9, 6)
    assert generation.input_ids.shape == (3, 12) and scoring.input_ids.shape == (3, 13)
    # last two prompt tokens: right-aligned under left padding, before the continuation under right padding
    assert generation.decision_mask(2).nonzero().tolist() == [[0, 10], [0, 11], [1, 10], [1, 11], [2, 10], [2, 11]]
    assert scoring.decision_mask(2).nonzero().tolist() == [[0, 10], [0, 11], [1, 7], [1, 8], [2, 4], [2, 5]]
    assert generation.decision_mask(100).equal(generation.attention_mask.bool())
    assert scoring.decision_mask(100).sum(dim=1).tolist() == [12, 9, 6]


def test_adapter_sessions_run_through_the_system():
    """Contract with the runtime (owner A): a session passed as `activate` is active in generation and scoring, a
    fresh adapter is an identity there too, and batching does not change what the adapter generates."""
    try:
        from conftest import attach, randomize

        backbone = build_model(num_experts=32)
        scar = attach(backbone)
    except Exception as error:  # noqa: BLE001 - the runtime is developed in parallel; its own tests cover it
        pytest.skip(f"the adapter runtime is not usable right now: {error!r}")
    prompts = random_prompts([9, 14, 20, 6, 31, 12], seed=13)
    choices = [[[40, 41], [42], [43, 44, 45]] for _ in prompts]
    base = HFSystem(backbone, TOK, activate=lambda: scar.session("off"), eos_token_id=NO_EOS)
    tokens, scores = base.generate(prompts, 8), base.choice_logprobs(prompts, choices)
    auto = HFSystem(backbone, TOK, activate=lambda: scar.session("auto"), name="scar", eos_token_id=NO_EOS)
    assert auto.generate(prompts, 8) == tokens and auto.choice_logprobs(prompts, choices) == scores  # identity at init
    randomize(scar, gates=True)
    forced = HFSystem(backbone, TOK, activate=lambda: scar.session("strict_causal"), eos_token_id=NO_EOS)
    changed = forced.generate(prompts, 8)
    assert changed != tokens and base.generate(prompts, 8) == tokens  # the session decides, per call
    one_by_one = HFSystem(
        backbone, TOK, activate=lambda: scar.session("strict_causal"), max_batch=1, eos_token_id=NO_EOS
    )
    assert one_by_one.generate(prompts, 8) == changed
    scar.detach()
    assert HFSystem(backbone, TOK, eos_token_id=NO_EOS).generate(prompts, 8) == tokens


def test_decision_rows_of_an_adapter_sit_at_the_end_of_the_prompt_in_both_call_kinds():
    """Contract with the runtime (owner A, Addendum C4): `decision_window=K` marks the last K tokens of a forward.
    That is the end of the prompt in generation and for single-token choices, but the end of the *continuation*
    when longer choices are scored; `CallContext.decision_mask(K)` names the prompt end in every case."""
    try:
        from conftest import attach_p2, randomize

        backbone = build_model(num_experts=32)
        scar = attach_p2(backbone)
        randomize(scar, gates=True)
        scar.session("auto", decision_window=4, decision_mask=None)
    except Exception as error:  # noqa: BLE001 - the runtime is developed in parallel; its own tests cover it
        pytest.skip(f"the legacy adapter runtime is not usable right now: {error!r}")

    def by_context(context):
        if context.kind == "score":
            return scar.session("auto", decision_mask=context.decision_mask(4))
        return scar.session("auto", decision_window=4)

    prompts = random_prompts([9, 14, 20, 6, 31, 12], seed=17)
    window = HFSystem(backbone, TOK, activate=lambda: scar.session("auto", decision_window=4), eos_token_id=NO_EOS)
    masked = HFSystem(backbone, TOK, activate=by_context, eos_token_id=NO_EOS)
    generated = window.generate(prompts, 6)
    assert masked.generate(prompts, 6) == generated
    assert (
        HFSystem(backbone, TOK, activate=by_context, eos_token_id=NO_EOS, max_batch=1).generate(prompts, 6) == generated
    )
    single = [[[40], [41], [42]] for _ in prompts]
    assert masked.choice_logprobs(prompts, single) == window.choice_logprobs(prompts, single)  # same decision rows
    longer = [[[40, 41, 42, 43, 44, 45]] for _ in prompts]
    with_window, with_mask = window.choice_logprobs(prompts, longer), masked.choice_logprobs(prompts, longer)
    assert (
        all(math.isfinite(row[0]) for row in with_mask) and with_window != with_mask
    )  # the window slid off the prompt
    scar.detach()


def test_inputs_go_to_the_device_of_the_input_embeddings(model):
    system = HFSystem(model, TOK)
    assert system._device() == torch.device("cpu")
    embeddings = model.get_input_embeddings()
    embeddings._hf_hook = types.SimpleNamespace(execution_device="cpu")  # what accelerate attaches when dispatching
    try:
        assert system._device() == torch.device("cpu")
    finally:
        del embeddings._hf_hook
    assert HFSystem(
        types.SimpleNamespace(generation_config=None, config=None, device="cpu"), TOK
    )._device() == torch.device("cpu")
    with pytest.raises(ValueError, match="padding id"):
        HFSystem(
            types.SimpleNamespace(generation_config=None, config=None),
            types.SimpleNamespace(pad_token_id=None, eos_token_id=None),
        )


def test_reasoning_can_be_stopped_at_the_closing_think_tag(model):
    close = control_id(TOK, THINK_CLOSE)
    prompts = chat_prompts(4, effort="high")
    system = HFSystem(model, TOK, eos_token_id=NO_EOS)
    free = system.generate(prompts, 12)
    stopped = system.generate(prompts, 12, stop_ids=[close])
    assert stopped == [row[: row.index(close)] if close in row else row for row in free]


# ---------------------------------------------------------------------------------------------- prefill
def test_prefill_is_the_first_forward_of_a_generation(model):
    prompts = random_prompts([9, 14, 20, 6, 31, 12, 14], seed=21)
    system = HFSystem(model, TOK, eos_token_id=NO_EOS)
    seen = []

    def read(context, logits):
        seen.append((context.kind, tuple(context.input_ids.shape), context.prompt_lengths, tuple(logits.shape)))
        return [row.float().clone() for row in logits]

    got = system.prefill(prompts, read)
    assert len(got) == len(prompts) and system.stats["prefill_batches"] == len(seen) >= 1
    assert all(kind == "prefill" and shape[0] == len(lengths) == rows[0] for kind, shape, lengths, rows in seen)
    assert seen[0][1][1] == 31 and seen[0][3][1] == model.config.vocab_size  # longest first, one row of logits each
    first = system.generate(prompts, 1)
    for prompt, logits, tokens in zip(prompts, got, first):
        with torch.no_grad():
            alone = model(input_ids=torch.tensor([prompt])).logits[0, -1]
        assert torch.allclose(logits, alone, atol=1e-5)  # the next-token logits at the end of the prompt
        assert int(logits.argmax()) == tokens[0]  # ... which is where a generation starts
    single = HFSystem(model, TOK, eos_token_id=NO_EOS, max_batch=1).prefill(prompts, read)
    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(got, single))
    assert system.prefill([], read) == []
    with pytest.raises(ValueError, match="non-empty"):
        system.prefill([[5], []], read)
    with pytest.raises(ValueError, match="1 values for 2 rows"):
        system.prefill([[5, 6], [7, 8]], lambda context, logits: [0])


def test_prefill_asks_the_model_for_one_token_inside_the_session(model):
    recorder = Recorder(model)

    @contextlib.contextmanager
    def session(context):
        recorder.inside = context.kind
        try:
            yield
        finally:
            recorder.inside = None

    inside = []
    system = HFSystem(recorder, TOK, activate=session, eos_token_id=NO_EOS, generate_kwargs={"max_new_tokens": 99})
    system.prefill(random_prompts([5, 8], seed=3), lambda context, logits: [inside.append(recorder.inside)] * 2)
    assert inside == ["prefill"]  # `read` runs while the session is still open
    (call,) = recorder.calls
    assert call[0] == "generate" and call[2] == "prefill"
    kwargs = call[1]
    assert kwargs["max_new_tokens"] == 1 and kwargs["output_logits"] and kwargs["return_dict_in_generate"]
    assert kwargs["do_sample"] is False and kwargs["use_cache"] is True
    assert kwargs["input_ids"].shape == (2, 8) and kwargs["attention_mask"][1].tolist() == [0, 0, 0, 1, 1, 1, 1, 1]

    class Silent:  # a wrapper whose generate gives no logits back
        generation_config = config = None

        def generate(self, **kwargs):
            return types.SimpleNamespace(sequences=kwargs["input_ids"])

    with pytest.raises(RuntimeError, match="did not return the logits"):
        HFSystem(Silent(), TOK).prefill([[5, 6]], lambda context, logits: [0])


def test_stats_count_the_decoding_steps_and_rows(model):
    prompts = random_prompts([12, 12, 12], seed=5)
    system = HFSystem(model, TOK, eos_token_id=NO_EOS)
    system.generate(prompts, 7)
    assert system.stats["generate_batches"] == 1
    assert (system.stats["decode_steps"], system.stats["decode_rows"]) == (7, 21)
    system.generate(prompts[:1], [4])
    assert (system.stats["decode_steps"], system.stats["decode_rows"]) == (11, 25)
    assert system.stats["prefill_batches"] == 0


def test_input_device_follows_the_embeddings(model):
    assert input_device(model) == torch.device("cpu")
    assert input_device(types.SimpleNamespace(device="cpu")) == torch.device("cpu")
    assert input_device(types.SimpleNamespace()) == torch.device("cpu")
