"""Numbers for the worked examples in the theory part of the complete report. Result: results/theory.json

Usage: uv run python experiments/theory.py
"""

import json
import math
from pathlib import Path

from support_assistant import data
from support_assistant.chunks import chunk_article
from support_assistant.rag import CHUNK_WORDS, EMBED_MODEL
from support_assistant.search import B, K1, embed, terms

QUESTIONS = ["Can I get my money back?", "My web address shows an empty page.", "How can my colleague change the pages too?", "I want to write to all my customers."]
ARTICLES = ["Didn't Receive Refund After Request Was Approved", "Domain is Connected to Your Wix Site, but the Site is Not Live",
            "Roles & Permissions: Inviting People to Collaborate on Your Site", "Email Marketing: Sending Your Email Campaign"]
KEYWORDS = "How do I add MX records to my domain?"
KEYWORD_ARTICLE = "Adding or Updating MX Records in Your Wix Account"


def main() -> None:
    kb = data.load("kb")
    chunks = [c for a in kb for c in chunk_article(a, CHUNK_WORDS, CHUNK_WORDS // 5)]
    counts = [terms(c["text"]) for c in chunks]
    first = {}  # the first chunk of each article
    for c, n in zip(chunks, counts):
        first.setdefault(c["title"], (c, n))

    # 1. Vectors: compare each question with the first chunk of each article.
    q, t = embed(QUESTIONS, EMBED_MODEL, is_query=True), embed([first[a][0]["text"] for a in ARTICLES], EMBED_MODEL)
    cosine = lambda a, b: sum(x * y for x, y in zip(a, b)) / math.hypot(*a) / math.hypot(*b)
    shared = [[sorted(set(terms(x)) & set(first[a][1])) for a in ARTICLES] for x in QUESTIONS]

    # 2. BM25: the weight of each word of one question for one chunk.
    chunk, count = first[KEYWORD_ARTICLE]
    length, mean_length = sum(count.values()), sum(sum(c.values()) for c in counts) / len(counts)
    table = []
    for word in terms(KEYWORDS):
        n = sum(word in c for c in counts)
        idf = math.log(1 + (len(counts) - n + 0.5) / (n + 0.5))
        part = count[word] * (K1 + 1) / (count[word] + K1 * (1 - B + B * length / mean_length))
        table.append({"word": word, "chunks": n, "idf": idf, "count": count[word], "part": part, "score": idf * part})

    result = {"questions": QUESTIONS, "articles": ARTICLES, "similarity": [[cosine(a, b) for b in t] for a in q], "shared": shared, "dimensions": len(q[0]),
              "bm25": {"question": KEYWORDS, "article": KEYWORD_ARTICLE, "length": length, "mean_length": mean_length, "chunks": len(counts), "words": table}}
    (Path(__file__).parents[1] / "results" / "theory.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
