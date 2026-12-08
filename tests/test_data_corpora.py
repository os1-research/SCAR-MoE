"""Calibration shards: synthetic generators, Hub wiring and the offline fallback of `source="auto"`."""

from __future__ import annotations

import logging

import pytest

from scar_moe.data import _hub, corpora
from scar_moe.data._synthetic import PIECES

MESSAGES = [{"role": "user", "content": "hello there " * 12}, {"role": "assistant", "content": "hi back " * 12}]


def has_arabic(text: str) -> bool:
    return any("\u0600" <= character <= "\u06ff" for character in text)


@pytest.fixture
def offline(monkeypatch):
    def unreachable(repo, *args, **kwargs):
        raise _hub.HubUnavailable(f"{repo}: network is disabled in tests")

    monkeypatch.setattr(_hub, "stream_rows", unreachable)


def fake_hub(monkeypatch, rows_by_repo: dict[str, list[dict]]) -> list[str]:
    """Serve fabricated rows for some repositories and fail for all others; returns the call log."""
    calls: list[str] = []

    def stream_rows(repo, config, split, limit, *, transform, timeout):
        calls.append(repo)
        if repo not in rows_by_repo:
            raise _hub.HubUnavailable(f"{repo}: not served by the fake hub")
        return [value for value in map(transform, rows_by_repo[repo]) if value is not None][:limit]

    monkeypatch.setattr(_hub, "stream_rows", stream_rows)
    return calls


# --------------------------------------------------------------------------- synthetic shards


def test_domains_constant():
    assert corpora.DOMAINS == ("logic", "code", "science", "chat", "general")
    assert set(corpora._PARTS) == set(corpora.DOMAINS)
    assert {part.name for parts in corpora._PARTS.values() for part in parts} == set(PIECES)


@pytest.mark.parametrize("domain", corpora.DOMAINS)
def test_synthetic_texts_are_exact_in_number_bounded_deterministic_and_varied(domain):
    texts = corpora.load_domain_texts(domain, 200, seed=0, source="synthetic")
    assert len(texts) == 200
    assert all(isinstance(text, str) and 200 <= len(text) <= 2000 for text in texts)
    assert len(set(texts)) >= 180
    assert corpora.load_domain_texts(domain, 200, seed=0, source="synthetic") == texts
    assert corpora.load_domain_texts(domain, 200, seed=1, source="synthetic") != texts


def test_chat_shard_carries_an_iraqi_arabic_share():
    texts = corpora.load_domain_texts("chat", 100, seed=3, source="synthetic")
    arabic = [text for text in texts if has_arabic(text)]
    assert len(arabic) == 50
    assert any("شلونك" in text for text in arabic) and any("هواية" in text for text in arabic)
    assert all(text.count("\n") >= 5 for text in texts)


def test_logic_shard_mixes_mathematics_and_formal_arguments():
    texts = corpora.load_domain_texts("logic", 60, seed=1, source="synthetic")
    assert sum("Proposed conclusion:" in text for text in texts) == 30
    assert sum("Answer:" in text for text in texts) == 30
    assert all("def " in text for text in corpora.load_domain_texts("code", 20, source="synthetic"))


def test_length_limits_are_respected():
    short = corpora.load_domain_texts("general", 40, source="synthetic", min_chars=100, max_chars=260)
    assert all(100 <= len(text) <= 260 for text in short)
    long = corpora.load_domain_texts("chat", 8, source="synthetic", min_chars=3000, max_chars=6000)
    assert all(3000 <= len(text) <= 6000 for text in long)
    exact = corpora.load_domain_texts("science", 10, source="synthetic", min_chars=500, max_chars=500)
    assert all(len(text) == 500 for text in exact)


def test_small_requests_and_bad_arguments():
    assert corpora.load_domain_texts("code", 0, source="synthetic") == []
    assert len(corpora.load_domain_texts("chat", 1, source="synthetic")) == 1
    assert len(corpora.load_domain_texts("chat", 3, source="synthetic")) == 3
    for bad in (
        {"domain": "poetry", "n": 1},
        {"domain": "code", "n": -1},
        {"domain": "code", "n": 1, "source": "web"},
        {"domain": "code", "n": 1, "min_chars": 300, "max_chars": 200},
        {"domain": "code", "n": 1, "min_chars": 0},
    ):
        with pytest.raises(ValueError):
            corpora.load_domain_texts(**bad)


def test_domain_shards_cover_every_domain():
    shards = corpora.domain_shards(12, seed=2, source="synthetic")
    assert list(shards) == list(corpora.DOMAINS)
    assert all(len(texts) == 12 for texts in shards.values())
    assert shards["science"] == corpora.load_domain_texts("science", 12, seed=2, source="synthetic")


def test_allocation_and_packing_helpers():
    assert corpora._allocate(5, [0.5, 0.5]) == [3, 2]
    assert corpora._allocate(0, [0.5, 0.5]) == [0, 0]
    assert corpora._allocate(7, [1.0]) == [7]
    assert sum(corpora._allocate(101, [0.2, 0.3, 0.5])) == 101
    packer = corpora._Packer(20, 30)
    assert packer.add("short") is None and packer.add("") is None and packer.add(None) is None
    assert packer.add("another piece of text") == "short\nanother piece of text"
    assert packer.add("x" * 12 + " " + "y" * 40) == "x" * 12 + " " + "y" * 17
    assert corpora._clip("aaaa bbbb cccc dddd", 5, 12) == "aaaa bbbb"
    assert list(corpora._packed(["ab", "cd", "efgh", "ij"], 4, 10)) == ["ab\ncd", "efgh"]


# --------------------------------------------------------------------------- offline behaviour


@pytest.mark.parametrize("domain", corpora.DOMAINS)
def test_auto_falls_back_to_synthetic_when_the_network_is_down(offline, domain, caplog):
    with caplog.at_level(logging.WARNING, logger="scar_moe.data.corpora"):
        texts = corpora.load_domain_texts(domain, 30, seed=5, source="auto")
    assert texts == corpora.load_domain_texts(domain, 30, seed=5, source="synthetic")
    assert "falling back to synthetic" in caplog.text


def test_auto_survives_arbitrary_loader_errors(monkeypatch):
    def broken(*args, **kwargs):
        raise OSError("connection reset by peer")

    monkeypatch.setattr(_hub, "stream_rows", broken)
    shards = corpora.domain_shards(6, source="auto")
    assert all(len(texts) == 6 for texts in shards.values())


def test_hf_source_reports_every_failed_candidate(offline):
    with pytest.raises(corpora.CorpusUnavailable) as failure:
        corpora.load_domain_texts("science", 5, source="hf")
    for repo in corpora.hub_candidates()["science"]["science"]:
        assert repo in str(failure.value)


# --------------------------------------------------------------------------- Hub wiring (faked)


def test_candidates_are_declared_for_every_part():
    candidates = corpora.hub_candidates()
    assert list(candidates) == list(corpora.DOMAINS)
    assert all(len(repos) >= 2 for parts in candidates.values() for repos in parts.values())
    assert set(candidates["chat"]) == {"chat_english", "chat_iraqi"}
    assert all("iraqi" in repo.lower() for repo in candidates["chat"]["chat_iraqi"])
    assert candidates["logic"]["math"][0] == "openai/gsm8k"


def test_hub_texts_are_selected_by_seed_and_never_exceed_the_limits(monkeypatch):
    rows = [{"text": f"Article {index}. " + "lorem ipsum dolor sit amet " * 120} for index in range(300)]
    calls = fake_hub(monkeypatch, {"wikimedia/wikipedia": rows})
    texts = corpora.load_domain_texts("general", 50, seed=0, source="hf")
    assert calls == ["wikimedia/wikipedia"]
    assert len(texts) == len(set(texts)) == 50
    assert all(text.startswith("Article ") and 200 <= len(text) <= 2000 for text in texts)
    assert corpora.load_domain_texts("general", 50, seed=0, source="hf") == texts
    assert corpora.load_domain_texts("general", 50, seed=1, source="hf") != texts


def test_candidates_are_tried_in_order(monkeypatch):
    rows = [{"text": f"Headline {index}: " + "markets moved today " * 15} for index in range(40)]
    calls = fake_hub(monkeypatch, {"fancyzhx/ag_news": rows})
    texts = corpora.load_domain_texts("general", 10, source="hf")
    assert calls == ["wikimedia/wikipedia", "Salesforce/wikitext", "fancyzhx/ag_news"]
    assert len(texts) == 10 and all(text.startswith("Headline") for text in texts)


def test_too_few_hub_texts_are_repeated_in_order(monkeypatch):
    rows = [{"text": f"Entry {index} " + "z" * 300} for index in range(3)]
    fake_hub(monkeypatch, {"wikimedia/wikipedia": rows})
    texts = corpora.load_domain_texts("general", 8, source="hf")
    assert len(texts) == 8 and len(set(texts)) == 3


def test_short_rows_are_merged_and_unusable_rows_skipped(monkeypatch):
    rows = [{"Question": f"سؤال {index}؟", "Answer": "جواب قصير."} for index in range(200)]
    rows.insert(0, {"Question": "", "Answer": "orphan"})
    fake_hub(monkeypatch, {"Pangeanic/Iraqi-Arabic-multidomain-QA-text": rows, "HuggingFaceH4/ultrachat_200k": []})
    with pytest.raises(corpora.CorpusUnavailable):
        corpora.load_domain_texts("chat", 6, source="hf")  # the English half has no usable source
    texts = corpora.load_domain_texts("chat", 6, seed=1, source="auto", min_chars=120, max_chars=400)
    arabic = [text for text in texts if has_arabic(text)]
    assert len(texts) == 6 and len(arabic) == 3
    assert all(text.startswith("- سؤال") and "orphan" not in text and 120 <= len(text) <= 400 for text in arabic)
    assert all(text.count("\n") >= 3 for text in arabic)


def test_iraqi_share_falls_back_alone_when_only_english_chat_loads(monkeypatch):
    calls = fake_hub(monkeypatch, {"HuggingFaceH4/ultrachat_200k": [{"messages": MESSAGES}] * 3})
    texts = corpora.load_domain_texts("chat", 10, seed=4, source="auto")
    english = [text for text in texts if text.startswith("User: hello there")]
    arabic = [text for text in texts if has_arabic(text)]
    assert len(english) == 5 and len(arabic) == 5
    assert calls == [
        "HuggingFaceH4/ultrachat_200k",
        "ameer4wisam/iraqi-arabic-sales-dialogue-dataset",
        "Pangeanic/Iraqi-Arabic-multidomain-QA-text",
    ]


def test_row_formatters():
    gsm8k = {"question": "How many?", "answer": "2+2 = <<2+2=4>>4 apples.\n#### 4"}
    assert corpora._gsm8k(gsm8k) == "How many?\n2+2 = 4 apples.\nAnswer: 4"
    assert corpora._gsm8k({"question": "How many?", "answer": "unfinished"}) is None
    turns = corpora._turns({"user": "User", "assistant": "Assistant"})
    lines = turns({"messages": [*MESSAGES, {"role": "system", "content": "x"}]}).split("\n")
    assert len(lines) == 2 and lines[1].startswith("Assistant: hi")
    assert turns({"messages": MESSAGES[:1]}) is None and turns({}) is None
    columns = corpora._columns("{a} | {b}", "a", "b")
    assert columns({"a": " x ", "b": 3}) == "x | 3" and columns({"a": "x", "b": None}) is None
    assert corpora._encyclopedia_line({"text": " = Heading = "}) is None
    assert corpora._encyclopedia_line({"text": " Body text. "}) == "Body text."
    assert corpora._english_message({"text": "hi", "lang": "ar"}) is None
    assert corpora._pubmed({"context": {"contexts": ["one", "two"]}}) == "one two"
    assert corpora._pubmed({}) is None
