"""RAG: find the best chunks, then answer from them.

Build the search index first: uv run python -m support_assistant.rag
"""

import os
from dataclasses import asdict

from qdrant_client import QdrantClient

from support_assistant import data
from support_assistant.chunks import chunk_article
from support_assistant.prompts import build_prompt
from support_assistant.search import index, search

QDRANT = os.getenv("QDRANT_URL", "http://localhost:6333")
EMBED_MODEL = "embeddinggemma:300m"
CHUNK_WORDS = 160
COLLECTION = f"full_{EMBED_MODEL.split(':')[0]}_{CHUNK_WORDS}"
TOP_K = 3


def answer(client: QdrantClient, llm, question: str, k: int = TOP_K) -> dict:
    """Return the reply of the model and the articles that it used."""
    hits = search(client, COLLECTION, question, EMBED_MODEL, k)
    reply = llm.generate(*build_prompt(question, "\n\n".join(h["text"] for h in hits)))
    sources = {h["url"]: h["title"] for h in hits}
    return asdict(reply) | {"sources": [{"title": t, "url": u} for u, t in sources.items()]}


if __name__ == "__main__":
    client = QdrantClient(QDRANT, timeout=120)
    if client.collection_exists(COLLECTION):
        print(f"{COLLECTION} exists: {client.count(COLLECTION).count} chunks")
    else:
        chunks = [c for a in data.load("kb") for c in chunk_article(a, CHUNK_WORDS, CHUNK_WORDS // 5)]
        index(client, COLLECTION, chunks, EMBED_MODEL)
        print(f"{COLLECTION} is ready: {len(chunks)} chunks")
