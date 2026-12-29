from types import SimpleNamespace

import pytest
from qdrant_client import QdrantClient

from support_assistant import data, rag, search
from support_assistant.chunks import chunk_article, clean, split_text
from support_assistant.llm import Reply
from support_assistant.metrics import search_metrics


def test_clean_separates_glued_sentences():
    assert clean("your campaign.How Facebook\u00a0Decides") == "your campaign.\nHow Facebook Decides"
    assert clean("Go to wix.com or v2.1") == "Go to wix.com or v2.1"


def test_split_keeps_all_words_and_the_size_limit():
    text = clean(max((a["contents"] for a in data.load("kb")), key=len))
    chunks = split_text(text, 160, 0)
    assert " ".join(chunks).split() == text.split()
    assert max(len(c.split()) for c in split_text(text, 160, 30)) <= 160


def test_split_repeats_the_overlap():
    assert split_text("One two. Three four. Five six.", 4, 2) == ["One two. Three four.", "Three four. Five six."]


def test_chunk_starts_with_title():
    article = {"id": "1", "url": "u", "article_type": "article", "contents": "My title\nBody text."}
    assert [c["text"] for c in chunk_article(article)] == ["My title\nBody text."]


def test_terms_removes_plural_s_only():
    assert set(search.terms("domains pages address status DNS")) == {"domain", "page", "address", "status", "dns"}


@pytest.fixture
def small_index(monkeypatch):
    """Three chunks in an in-memory database. The fake embedding puts "refund" texts together."""
    monkeypatch.setattr(search, "embed", lambda texts, model, is_query=False:
                        [[1.0, 0.1] if "refund" in t.lower() or "money" in t.lower() else [0.1, 1.0] for t in texts])
    client = QdrantClient(":memory:")
    texts = {"a": "Get a refund for your plan", "b": "Connect a domain", "c": "Change the site language"}
    search.index(client, rag.COLLECTION, [
        {"article_id": i, "url": f"https://x/{i}", "title": t, "type": "article", "text": t} for i, t in texts.items()], "fake")
    return client


def test_dense_finds_meaning_and_bm25_finds_words(small_index):
    find = lambda q, mode: search.search(small_index, rag.COLLECTION, q, "fake", 1, mode)
    assert find("I want my money back", "dense")[0]["article_id"] == "a"
    assert find("domains", "bm25")[0]["article_id"] == "b"
    assert find("refund", "hybrid")[0]["article_id"] == "a"


def test_rag_returns_answer_and_sources(small_index):
    prompts = []
    fake = SimpleNamespace(generate=lambda s, u: prompts.append(u) or Reply("Hi", "fake", 5, 1, 0.1, 0.2, 0.0, "stop"))
    out = rag.answer(small_index, fake, "refund")
    assert out["text"] == "Hi" and out["sources"][0] == {"title": "Get a refund for your plan", "url": "https://x/a"}
    assert "Get a refund" in prompts[0] and prompts[0].endswith("Question: refund")


def test_search_metrics():
    assert search_metrics(["x", "a", "y", "b"], ["a", "b"], 3) == {"hit": 1.0, "recall": 0.5, "rr": 0.5}
    assert search_metrics(["x", "y"], ["a"], 2) == {"hit": 0.0, "recall": 0.0, "rr": 0.0}
