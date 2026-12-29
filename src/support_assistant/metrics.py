"""Quality metrics that need no language model."""

import random
import re
from collections import Counter

STOPWORDS = set(
    "a an and are as at be but by can do does for from has have how i if in into is it its my no not "
    "of on or our so that the their them then there these they this to us was we what when where "
    "which who will with you your".split()
)


def words(text: str) -> list[str]:
    text = re.sub(r"\]\([^)]*\)", "]", text)  # drop the URL part of Markdown links
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def token_f1(answer: str, reference: str) -> float:
    """Word overlap between answer and reference, 0 to 1. Stop words do not count."""
    a, r = Counter(words(answer)), Counter(words(reference))
    common = sum((a & r).values())
    if common == 0:
        return 0.0
    precision, recall = common / sum(a.values()), common / sum(r.values())
    return 2 * precision * recall / (precision + recall)


def mean_ci(values: list[float], n_boot: int = 2000) -> tuple[float, float, float]:
    """Mean and 95 % bootstrap confidence interval."""
    rng = random.Random(0)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_boot))
    return sum(values) / n, means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def search_metrics(ranked: list[str], gold: list[str], k: int) -> dict[str, float]:
    """Hit@k, Recall@k and reciprocal rank for one question. `ranked` holds article ids, best first."""
    found = [i for i in ranked[:k] if i in gold]
    first = next((n for n, i in enumerate(ranked, 1) if i in gold), None)
    return {"hit": float(bool(found)), "recall": len(found) / len(gold), "rr": 1 / first if first else 0.0}
