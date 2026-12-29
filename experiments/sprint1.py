"""Sprint 1 experiments. Each command writes one file to results/sprint1.

Usage: uv run python experiments/sprint1.py tokens|context|temperature|needle|needle5|load|claude

A run that stops early continues from the last saved answer.
"""

import json
import math
import random
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import httpx
from tokenizers import Tokenizer

from support_assistant import data
from support_assistant.llm import ClaudeLLM, OllamaLLM
from support_assistant.metrics import words
from support_assistant.prompts import build_prompt

OUT = Path(__file__).parents[1] / "results" / "sprint1"
TOKENIZER = Tokenizer.from_file(str(data.RAW / "qwen_tokenizer.json")).compile()
MAX_GOLD_TOKENS = 2500
KB = data.load("kb")
TEXT = {a["id"]: a["contents"] for a in KB}


def n_tokens(text: str) -> int:
    return len(TOKENIZER.encode(text).ids)


def gold(q: dict) -> str:
    return "\n\n".join(TEXT[i] for i in q["article_ids"])


def questions(n: int) -> list[dict]:
    """First n dev questions whose correct articles fit the token limit."""
    dev, _ = data.split("simulated")
    return [q for q in dev if n_tokens(gold(q)) <= MAX_GOLD_TOKENS][:n]


def free_memory(llm: OllamaLLM) -> None:
    """Ollama keeps the KV cache of old prompts in RAM. Unload the models before RAM runs out."""
    def available_gb() -> float:
        return int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) / 1e6

    loaded = [m["name"] for m in httpx.get(f"{llm.url}/api/ps").json()["models"]]
    if loaded == [llm.model] and available_gb() > 2:
        return
    for model in loaded:
        httpx.post(f"{llm.url}/api/generate", json={"model": model, "keep_alive": 0}, timeout=60)
    time.sleep(3)
    llm.generate("", "Hi")  # load the model now, so that the next measurement does not include it
    if available_gb() < 2:
        sys.exit(f"Only {available_gb():.1f} GB of memory is free. Close other programs and start again.")


def run(name: str, jobs: list[tuple[dict, object, str, str]]) -> None:
    """jobs: (key, llm, system, user). Append one JSON line per answer. Skip saved keys."""
    path = OUT / f"{name}.jsonl"
    done = {json.dumps(json.loads(line)["key"]) for line in open(path)} if path.exists() else set()
    with open(path, "a") as f:
        for i, (key, llm, system, user) in enumerate(jobs):
            if json.dumps(key) in done:
                continue
            if isinstance(llm, OllamaLLM):
                free_memory(llm)
            f.write(json.dumps({"key": key, **asdict(llm.generate(system, user))}) + "\n")
            f.flush()
            print(f"{name} {i + 1}/{len(jobs)}", flush=True)


def tokens() -> None:
    """Token statistics, and the real next-token distribution for the temperature figure."""
    kb = sorted(n_tokens(a["contents"]) for a in KB)
    out = {"kb_total": sum(kb), "kb_articles": len(kb), "kb_median": kb[len(kb) // 2],
           "kb_p90": kb[int(0.9 * len(kb))], "kb_max": kb[-1],
           "kb_hist": Counter(min(int(math.log2(max(t, 1))), 14) for t in kb)}
    dev, _ = data.split("simulated")
    out["gold_fit_share_dev"] = sum(n_tokens(gold(q)) <= MAX_GOLD_TOKENS for q in dev) / len(dev)
    out["examples"] = {}
    for text in ("How do I connect my domain?", "Как подключить мой домен?"):
        ids = TOKENIZER.encode(text).ids
        out["examples"][text] = [TOKENIZER.decode([i]) for i in ids]
    r = httpx.post("http://localhost:11434/api/generate", timeout=100, json={
        "model": "qwen2.5:1.5b", "raw": True, "stream": False, "logprobs": True, "top_logprobs": 8,
        "prompt": "The first step to build a website is to choose a", "options": {"num_predict": 1, "temperature": 0}})
    out["next_token"] = [(t["token"], t["logprob"]) for t in r.json()["logprobs"][0]["top_logprobs"]]
    (OUT / "tokens.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, ensure_ascii=False))


def similar_articles(q: dict, n: int = 4) -> list[str]:
    """Wrong articles that share rare words with the question, as a real search returns."""
    if not hasattr(similar_articles, "index"):
        sets = {a["id"]: set(words(a["contents"])) for a in KB if 150 <= n_tokens(a["contents"]) <= 1000}
        similar_articles.index = sets, Counter(w for s in sets.values() for w in s)
    sets, df = similar_articles.index
    terms = set(words(q["question"]))
    score = {i: sum(math.log(len(sets) / df[w]) for w in terms & s) for i, s in sets.items()
             if i not in q["article_ids"]}
    return [TEXT[i] for i in sorted(score, key=score.get, reverse=True)[:n]]


def context() -> None:
    """No article, the correct article, and the correct article after 4 similar wrong articles."""
    jobs = []
    for model in ("qwen2.5:0.5b", "qwen2.5:1.5b"):
        llm = OllamaLLM(model)
        for mode in ("none", "gold", "gold+4"):
            for q in questions(30):
                article = {"none": None, "gold": gold(q),
                           "gold+4": "\n\n".join(similar_articles(q) + [gold(q)])}[mode]
                key = {"model": model, "mode": mode, "question": q["question"]}
                jobs.append((key, llm, *build_prompt(q["question"], article)))
    run("context", jobs)


def temperature() -> None:
    """The same 12 questions, 3 random seeds, 3 temperatures."""
    jobs = []
    for q in questions(12):
        for t in (0.0, 0.7, 1.3):
            for seed in (1, 2, 3):
                key = {"temperature": t, "seed": seed, "question": q["question"]}
                llm = OllamaLLM(temperature=t, seed=seed)
                jobs.append((key, llm, *build_prompt(q["question"], gold(q))))
    run("temperature", jobs)


def needle() -> None:
    """Hide one fact at 5 depths of a long context. Ask for it. The check is exact."""
    rng = random.Random(1)
    pool = [a["contents"] for a in KB if 300 <= n_tokens(a["contents"]) <= 700]
    jobs = []
    for model in ("qwen2.5:0.5b", "qwen2.5:1.5b"):
        llm = OllamaLLM(model, max_tokens=30)
        for h in range(10):
            articles = rng.sample(pool, 8)  # about 4,000 tokens
            code = str(rng.randint(10000, 99999))
            for depth in (4, 3, 2, 1, 0):  # deep first: the model can use its cache again
                parts = list(articles)
                parts.insert(depth * 2, f"The refund approval code for the Lisbon office is {code}.")
                key = {"model": model, "haystack": h, "depth": depth * 25, "code": code}
                jobs.append((key, llm, *build_prompt(
                    "What is the refund approval code for the Lisbon office?", "\n\n".join(parts))))
    run("needle", jobs)


def needle5() -> None:
    """A harder test: 5 similar facts at 5 depths of one context. Ask for each of them."""
    rng = random.Random(2)
    pool = [a["contents"] for a in KB if 300 <= n_tokens(a["contents"]) <= 700]
    offices = ["Lisbon", "Porto", "Madrid", "Vienna", "Dublin"]
    jobs = []
    for model in ("qwen2.5:0.5b", "qwen2.5:1.5b"):
        llm = OllamaLLM(model, max_tokens=30)
        for h in range(20):
            articles = rng.sample(pool, 8)
            rng.shuffle(offices)
            codes = [str(rng.randint(10000, 99999)) for _ in offices]
            parts = []
            for i, (office, code) in enumerate(zip(offices, codes)):
                parts += [f"The refund approval code for the {office} office is {code}."] + articles[2 * i:2 * i + 2]
            for i, (office, code) in enumerate(zip(offices, codes)):
                key = {"model": model, "haystack": h, "depth": i * 25, "code": code}
                jobs.append((key, llm, *build_prompt(
                    f"What is the refund approval code for the {office} office?", "\n\n".join(parts))))
    run("needle5", jobs)


def load() -> None:
    """Send 1, 2 and 4 requests at the same time and record the latency."""
    qs = questions(4)
    out = []
    llm = OllamaLLM(max_tokens=60)
    llm.generate("", "Hi")  # load the model first
    for users in (1, 2, 4):
        start = time.perf_counter()
        with ThreadPoolExecutor(users) as pool:
            replies = list(pool.map(lambda q: llm.generate(*build_prompt(q["question"], f"Batch {users}\n{gold(q)}")), qs))
        wall = time.perf_counter() - start
        out.append({"users": users, "wall_s": wall, "output_tokens": sum(r.output_tokens for r in replies),
                    "total_s": [r.total_s for r in replies], "ttft_s": [r.ttft_s for r in replies]})
        print(out[-1], flush=True)
    (OUT / "load.json").write_text(json.dumps(out, indent=1))


def claude() -> None:
    """The context experiment with Claude. This command costs money."""
    llm = ClaudeLLM()
    jobs = []
    for mode in ("none", "gold"):
        for q in questions(30):
            key = {"model": llm.model, "mode": mode, "question": q["question"]}
            jobs.append((key, llm, *build_prompt(q["question"], gold(q) if mode == "gold" else None)))
    run("claude", jobs)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {f.__name__: f for f in (tokens, context, temperature, needle, needle5, load, claude)}[sys.argv[1]]()
