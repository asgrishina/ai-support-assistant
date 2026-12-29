"""Sprint 2 experiments. Each command adds rows to results/sprint2.

Usage: uv run python experiments/sprint2.py COMMAND
  pool MODEL SIZE        full MODEL SIZE        index and compare the search modes
  rerank NAME MODEL      ann NAME MODEL         reranker; exact search against HNSW
  confirm NAME MODEL     best variant against the simple one, on 300 new questions
  map NAME MODEL         2-D map of three topics for Figure 2
  answers LABEL K        complete answers for the 30 questions of Sprint 1
  wait                   time to the first token with 3 and 5 chunks, without the prompt cache

"pool" compares variants on a smaller, harder set of articles. "full" uses the whole help centre.
"""

import json
import random
import sys
import time
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

import numpy as np
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import QdrantClient, models

from support_assistant import data, rag
from support_assistant.chunks import chunk_article
from support_assistant.llm import OllamaLLM
from support_assistant.prompts import build_prompt
from support_assistant.search import embed, index, search, sparse, terms

OUT = Path(__file__).parents[1] / "results" / "sprint2"
client = QdrantClient("http://localhost:6333", timeout=120)
KB = data.load("kb")
rag.EMBED_MODEL, rag.COLLECTION = "snowflake-arctic-embed:33m", "full_snowflake-arctic-embed_160"  # Sprint 5 changed them
RERANKER = "Xenova/ms-marco-MiniLM-L-6-v2"


@cache
def reranker() -> TextCrossEncoder:
    return TextCrossEncoder(RERANKER, cache_dir=str(data.RAW.parent / "models"))


def rerank(question: str, hits: list[dict]) -> list[dict]:
    """Sort the hits again. The model reads the question and each chunk together."""
    scores = reranker().rerank(question, [h["text"] for h in hits])
    return sorted((h | {"score": s} for h, s in zip(hits, scores)), key=lambda h: -h["score"])


def questions() -> list[dict]:
    """The 100 simulated and the 100 expert dev questions."""
    return [q | {"set": s} for s in ("simulated", "expert") for q in data.split(s)[0]]


def pool_articles() -> list[dict]:
    """Correct articles, the 5 best keyword matches for each question, and 500 random articles."""
    counts = {a["id"]: terms(a["contents"]) for a in KB}
    avg = sum(sum(c.values()) for c in counts.values()) / len(counts)
    postings = defaultdict(list)
    for i, c in counts.items():
        vector = sparse(c, avg)
        for term, weight in zip(vector.indices, vector.values):
            postings[term].append((i, weight))
    keep = {i for q in questions() for i in q["article_ids"]}
    for q in questions():
        score = Counter()
        for term in sparse(terms(q["question"])).indices:
            for i, weight in postings[term]:
                score[i] += weight / len(postings[term]) ** 0.5  # rare words count more
        keep |= {i for i, _ in score.most_common(5)}
    keep |= {a["id"] for a in random.Random(0).sample(KB, 500)}
    return [a for a in KB if a["id"] in keep]


def build(name: str, articles: list[dict], model: str, size: int) -> None:
    chunks = [c for a in articles for c in chunk_article(a, size, size // 5)]
    if client.collection_exists(name):
        if client.count(name).count == len(chunks):
            return
        client.delete_collection(name)
    start = time.time()
    index(client, name, chunks, model)
    row = {"name": name, "articles": len(articles), "chunks": len(chunks), "seconds": time.time() - start}
    print(row, flush=True)
    with open(OUT / "index.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


def evaluate(name: str, model: str, modes: tuple[str, ...], types: list[str] | None = None) -> None:
    """Save the ranked articles for each question."""
    config = name + ("" if types is None else "_articles_only")
    path = OUT / "search.jsonl"
    done = {json.loads(line)["config"] for line in open(path)} if path.exists() else set()
    for mode in modes:
        if f"{config}|{mode}" in done:
            continue
        rows = []
        for q in questions():
            start = time.perf_counter()
            hits = search(client, name, q["question"], model, k=100, mode=mode, types=types)
            rows.append({"config": f"{config}|{mode}", "set": q["set"], "question": q["question"],
                         "gold": q["article_ids"], "seconds": time.perf_counter() - start,
                         "ranked": list(dict.fromkeys(h["article_id"] for h in hits))[:20]})
        with open(path, "a") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        hit = {k: sum(bool(set(r["gold"]) & set(r["ranked"][:k])) for r in rows) / len(rows) for k in (1, 3, 5, 10)}
        print(f"{config}|{mode}", hit, flush=True)


def rerank_test() -> None:
    """Rerank the first 10, 20 or 30 chunks of the dense and of the hybrid search."""
    name, model = sys.argv[2], sys.argv[3]
    path = OUT / "search.jsonl"
    rows = []
    rerank("warm up", [{"text": "warm up"}])
    for n, q in enumerate(questions()):
        lists = {m: search(client, name, q["question"], model, k=30, mode=m) for m in ("dense", "hybrid")}
        union = list({h["text"]: h for hits in lists.values() for h in hits}.values())
        start = time.perf_counter()
        score = {h["text"]: h["score"] for h in rerank(q["question"], union)}
        seconds = (time.perf_counter() - start) / len(union)
        for mode, hits in lists.items():
            for depth in (10, 20, 30):
                order = sorted(hits[:depth], key=lambda h: -score[h["text"]]) + hits[depth:]
                rows.append({"config": f"{name}|{mode}+rerank{depth}", "set": q["set"], "question": q["question"],
                             "gold": q["article_ids"], "seconds": seconds * depth,
                             "ranked": list(dict.fromkeys(h["article_id"] for h in order))[:20]})
        if n % 50 == 49:
            print(n + 1, "questions", flush=True)
    with open(path, "a") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def confirm() -> None:
    """Is a correct article in the first 3 and 5 chunks? 200 dev and 300 synthetic questions."""
    name, model = sys.argv[2], sys.argv[3]
    synthetic = random.Random(0).sample(data.load("synthetic"), 300)
    with open(OUT / "confirm.jsonl", "w") as f:
        for q in questions() + [q | {"set": "synthetic"} for q in synthetic]:
            lists = {"dense": search(client, name, q["question"], model, k=5, mode="dense"),
                     "hybrid+rerank10": rerank(q["question"], search(client, name, q["question"], model, k=10, mode="hybrid"))}
            for config, hits in lists.items():
                found = [h["article_id"] in q["article_ids"] for h in hits]
                f.write(json.dumps({"config": config, "set": q["set"], "question": q["question"],
                                    "in3": any(found[:3]), "in5": any(found[:5])}) + "\n")


def topic_map() -> None:
    """Project the vectors of three topics and two questions on their two main directions (PCA)."""
    name, model = sys.argv[2], sys.argv[3]
    topics = {"domain": "domain", "booking": "wix bookings", "refund": "refund"}
    rng = random.Random(0)
    points, _ = client.scroll(name, limit=30000, with_vectors=["dense"])
    picked = [(t, p) for t, word in topics.items()
              for p in rng.sample([p for p in points if word in p.payload["title"].lower()], 50)]
    asked = ["I want my money back", "How do I point my web address to my site?"]
    x = np.array([p.vector["dense"] for _, p in picked])
    center = x.mean(axis=0)
    axes = np.linalg.svd(x - center, full_matrices=False)[2][:2]
    out = [{"topic": t, "text": p.payload["title"], "xy": ((np.array(p.vector["dense"]) - center) @ axes.T).tolist()}
           for t, p in picked]
    out += [{"topic": "question", "text": q, "xy": ((np.array(embed([q], model, is_query=True)[0]) - center) @ axes.T).tolist()}
            for q in asked]
    (OUT / "map.json").write_text(json.dumps(out, indent=1))


def answers() -> None:
    """RAG answers for the 30 questions of Sprint 1, so that the results are comparable."""
    label, k = sys.argv[2], int(sys.argv[3])
    first = [json.loads(line)["key"]["question"] for line in open(OUT.parent / "sprint1" / "context.jsonl")][:30]
    gold = {q["question"]: q["article_ids"] for q in questions()}
    llm = OllamaLLM(max_tokens=250)
    llm.generate("", "Hi")
    with open(OUT / "answers.jsonl", "a") as f:
        for q in first:
            start = time.perf_counter()
            reply = rag.answer(client, llm, q, k)
            f.write(json.dumps({"label": label, "question": q, "gold": gold[q],
                                "seconds": time.perf_counter() - start, **reply}) + "\n")
            f.flush()


def wait() -> None:
    """A different first line in each prompt prevents that the server reads it from the prompt cache."""
    llm = OllamaLLM(max_tokens=1)
    llm.generate("", "Hi")
    first = list(dict.fromkeys(json.loads(line)["question"] for line in open(OUT / "answers.jsonl")))
    out = defaultdict(list)
    for i, q in enumerate(first):
        for k in random.Random(i).sample((3, 5), 2):
            hits = search(client, rag.COLLECTION, q, rag.EMBED_MODEL, k)
            system, user = build_prompt(q, "\n\n".join(h["text"] for h in hits))
            reply = llm.generate(f"Request {i}-{k}.\n{system}", user)
            out[k].append((reply.input_tokens, reply.ttft_s))
    (OUT / "wait.json").write_text(json.dumps(out))


def ann() -> None:
    """Exact search against the HNSW index: speed and agreement of the 10 best results."""
    name = sys.argv[2]
    model = sys.argv[3]
    vectors = [embed([q["question"]], model, is_query=True)[0] for q in questions()]

    def top10(params) -> tuple[list[set], float]:
        start = time.perf_counter()
        ids = [{p.id for p in client.query_points(name, query=v, using="dense", limit=10, search_params=params,
                                                  with_payload=False).points} for v in vectors]
        return ids, 1000 * (time.perf_counter() - start) / len(vectors)

    # Qdrant uses exact search for small segments. Force the HNSW index for this test.
    client.update_collection(name, optimizers_config=models.OptimizersConfigDiff(indexing_threshold=1000))
    while client.get_collection(name).status != models.CollectionStatus.GREEN:
        time.sleep(1)
    top10(models.SearchParams(exact=True))  # warm up
    exact, ms = top10(models.SearchParams(exact=True))
    out = [{"ef": "exact", "recall": 1.0, "ms": ms}]
    for ef in (10, 20, 40, 80, 160):
        ids, ms = top10(models.SearchParams(hnsw_ef=ef))
        out.append({"ef": ef, "recall": sum(len(a & b) for a, b in zip(ids, exact)) / (10 * len(exact)), "ms": ms})
    info = client.get_collection(name)
    out.append({"indexed_vectors": info.indexed_vectors_count, "points": info.points_count})
    print(*out, sep="\n")
    (OUT / "ann.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    command = sys.argv[1]
    commands = {"ann": ann, "answers": answers, "confirm": confirm, "map": topic_map, "rerank": rerank_test, "wait": wait}
    if command in commands:
        commands[command]()
    else:
        model, size = sys.argv[2], int(sys.argv[3])
        name = f"{command}_{model.split(':')[0]}_{size}"
        build(name, pool_articles() if command == "pool" else KB, model, size)
        evaluate(name, model, ("dense", "bm25", "hybrid"))
        if command == "full":
            evaluate(name, model, ("dense", "bm25", "hybrid"), types=["article", "known_issue"])
