"""Embeddings, the vector database and the search."""

import re
import zlib
from collections import Counter

import httpx
from qdrant_client import QdrantClient, models

from support_assistant.llm import OLLAMA_URL, TIMEOUT
from support_assistant.metrics import words

# Each model was trained with its own form of a question and of a document. If a document has two gaps, the first is for its title.
FORMATS = {
    "all-minilm": ("{}", "{}"),
    "snowflake-arctic-embed:33m": ("Represent this sentence for searching relevant passages: {}", "{}"),
    "nomic-embed-text": ("search_query: {}", "search_document: {}"),
    "embeddinggemma:300m": ("task: search result | query: {}", "title: {} | text: {}"),
}
K1, B = 1.2, 0.75  # usual BM25 parameters


def embed(texts: list[str], model: str, is_query: bool = False) -> list[list[float]]:
    form = FORMATS[model][0 if is_query else 1]
    gaps = form.count("{}")
    texts = [form.format(*(t.split("\n", gaps - 1) + [""])[:gaps]) for t in texts]
    # The index needs the graphics card. A question is short, so the processor is enough, and the card stays free for the language model.
    options = {"num_gpu": 0} if is_query else {}
    response = httpx.post(f"{OLLAMA_URL}/api/embed", timeout=TIMEOUT, json={"model": model, "input": texts, "options": options})
    response.raise_for_status()
    return response.json()["embeddings"]


def terms(text: str) -> Counter:
    """Count the words for BM25. Remove the plural -s, so that "domains" matches "domain"."""
    return Counter(re.sub(r"(?<=[a-z]{2}[^su\W])s$", "", w) for w in words(text))


def sparse(counts: Counter, avg_len: float | None = None) -> models.SparseVector:
    """BM25 weights without the IDF part, which Qdrant adds. Without avg_len: a question."""
    if avg_len is None:
        weights = [1.0] * len(counts)
    else:
        norm = K1 * (1 - B + B * sum(counts.values()) / avg_len)
        weights = [n * (K1 + 1) / (n + norm) for n in counts.values()]
    ids = {zlib.crc32(w.encode()): v for w, v in zip(counts, weights)}
    return models.SparseVector(indices=list(ids), values=list(ids.values()))


def index(client: QdrantClient, name: str, chunks: list[dict], model: str, batch: int = 64) -> None:
    """Create a collection with one dense and one sparse vector for each chunk."""
    counts = [terms(c["text"]) for c in chunks]
    avg_len = sum(sum(c.values()) for c in counts) / len(counts)
    dim = len(embed(["size"], model)[0])
    client.create_collection(
        name,
        vectors_config={"dense": models.VectorParams(size=dim, distance=models.Distance.COSINE)},
        sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)})
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        dense = embed([c["text"] for c in part], model)
        client.upsert(name, [
            models.PointStruct(id=i + j, payload=c, vector={"dense": d, "bm25": sparse(counts[i + j], avg_len)})
            for j, (c, d) in enumerate(zip(part, dense))])


def search(client: QdrantClient, name: str, question: str, model: str, k: int = 3,
           mode: str = "dense", types: list[str] | None = None) -> list[dict]:
    """Return the k best chunks. mode: dense, bm25 or hybrid (both lists joined with RRF)."""
    keep = types and models.Filter(must=[models.FieldCondition(key="type", match=models.MatchAny(any=types))])
    queries = {}
    if mode in ("dense", "hybrid"):
        queries["dense"] = embed([question], model, is_query=True)[0]
    if mode in ("bm25", "hybrid"):
        queries["bm25"] = sparse(terms(question))
    if mode == "hybrid":
        result = client.query_points(
            name, limit=k, query=models.FusionQuery(fusion=models.Fusion.RRF),
            prefetch=[models.Prefetch(query=q, using=u, limit=max(50, k), filter=keep) for u, q in queries.items()])
    else:
        result = client.query_points(name, limit=k, query=queries[mode], using=mode, query_filter=keep)
    return [p.payload | {"score": p.score} for p in result.points]
