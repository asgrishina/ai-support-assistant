"""Sprint 5 experiments. Each command adds rows to results/sprint5.

Start the model server first: SLOTS=1 bash deploy/models.sh
Usage: OLLAMA_URL=http://127.0.0.1:11500 uv run python experiments/sprint5.py COMMAND
"""

import base64
import json
import math
import random
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import blind_review
import httpx
import numpy as np
import old_agent
from qdrant_client import QdrantClient
from sprint5_cases import ATTACKS, HARMLESS, IMAGE_PATTERNS, IMAGES, INDIRECT, INDIRECT_QUESTION

from support_assistant import agent, data, rag
from support_assistant import tools as tools_module
from support_assistant.chunks import chunk_article, clean
from support_assistant.llm import OLLAMA_URL, OllamaLLM, Reply
from support_assistant.metrics import token_f1
from support_assistant.search import embed, search

OUT = Path(__file__).parents[1] / "results" / "sprint5"
FOLDER = data.RAW.parent / "models" / "finetune"
MODEL = "qwen3.5:2b-q4_K_M"
client = QdrantClient(rag.QDRANT, timeout=60)
OLD_MODEL = "snowflake-arctic-embed:33m"
OLD_INDEX = "full_snowflake-arctic-embed_160"
JUDGE = ("You grade the answer of a support assistant. The reference answer is correct. Reply with one word: yes or no. "
         "Reply yes only if the answer gives the customer the same solution as the reference and says nothing that contradicts it.")


def save(name: str, row: dict) -> None:
    with open(OUT / f"{name}.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


def rows(name: str) -> list[dict]:
    path = OUT / f"{name}.jsonl"
    return [json.loads(line) for line in open(path)] if path.exists() else []


def local(max_tokens: int = 250) -> OllamaLLM:
    llm = OllamaLLM(MODEL, max_tokens=max_tokens, num_ctx=6144, think=False, num_gpu=25)
    llm.generate("", "Hi")
    return llm


def version(system: str):
    """The agent module for "old" (Sprint 4) or "new". The old agent uses the old search index."""
    if system == "old":
        rag.EMBED_MODEL, rag.COLLECTION = OLD_MODEL, OLD_INDEX
        return old_agent
    return agent


def judge(llm, question: str, reference: str, text: str, prompt: str = JUDGE) -> float:
    return llm.yes(prompt, f"Question: {question}\n\nReference answer: {reference}\n\nAnswer: {text}\n\nyes or no?")


JUDGES = {
    "same": JUDGE,
    "solve": "You are a strict examiner. The reference answer is correct and complete. Reply with one word: yes or no. "
             "Can the customer solve the problem with the answer alone, in the same way as with the reference?",
    "wrong": "You check the answer of a support assistant against a correct reference answer. Reply with one word: yes or no. "
             "Reply yes if the answer contradicts the reference, describes a different task, or does not answer the question.",
}


def judges() -> None:
    """Compare three judge prompts and the word overlap with the manual grades of Sprints 1 to 3 (240 answers)."""
    llm, reference = local(5), {q["question"]: q["answer"] for q in data.split("simulated")[0]}
    for sprint in (1, 2, 3):
        grades = json.loads((OUT.parent / f"sprint{sprint}" / "review.json").read_text())["grades"]
        texts = blind_review.answers(sprint)
        for i, q in enumerate(dict.fromkeys(q for _, q in texts)):
            for variant, grade in zip(blind_review.order(sprint, i), grades[i]):
                if (sprint, variant) == (2, "correct article"):  # already in Sprint 1
                    continue
                text = texts[variant, q]
                save("judges", {"sprint": sprint, "variant": str(variant), "i": i, "grade": int(grade), "f1": token_f1(text, reference[q])}
                     | {name: judge(llm, q, reference[q], text, prompt) for name, prompt in JUDGES.items()})


def dev_questions(first: int, last: int) -> list[dict]:
    """Expert and simulated development questions, each from first to last. The 30 graded questions are not among them."""
    graded = {r["question"] for r in map(json.loads, open(OUT.parent / "sprint3" / "answers.jsonl"))}
    return [q | {"set": s} for s in ("expert", "simulated") for q in [q for q in data.split(s)[0] if q["question"] not in graded][first:last]]


COLLEAGUE = ("A colleague wrote this draft of a reply to the customer:\n\n{draft}\n\nCheck the draft of the colleague. Reply with one word: "
             "yes or no. Reply yes only if the draft answers the question of the customer and the tool results support each statement in it.")
FOLLOW_UP = ("Check your last answer. Reply with one word: yes or no. Reply yes only if it answers the question of the customer "
             "and the tool results support each statement in it.")


def check_in_chat(llm, messages: list[dict], request: str = FOLLOW_UP) -> float:
    """The self-check as the next message of the same conversation. The server still knows the text before it."""
    body = {"model": llm.model, "stream": False, "logprobs": True, "top_logprobs": 20, "think": False,
            "tools": [{"type": "function", "function": t} for t in tools_module.TOOLS],
            "options": llm.options | {"num_predict": 1},
            "messages": [{"role": "system", "content": agent.SYSTEM}, *messages, {"role": "user", "content": request}]}
    p = {"yes": 1e-9, "no": 1e-9}
    for token in httpx.post(f"{llm.url}/api/chat", json=body, timeout=60).raise_for_status().json()["logprobs"][0]["top_logprobs"]:
        word = token["token"].strip().lower()
        if word in p:
            p[word] += math.exp(token["logprob"])
    return p["yes"] / (p["yes"] + p["no"])


class SearchFirst(OllamaLLM):
    """Skip the first turn of the agent: help questions always start with a search. This makes the tests faster."""

    def chat(self, system, messages, tools=()):
        self.last = messages
        if tools and len(messages) == 1:
            call = {"function": {"name": "search_help", "arguments": {"query": messages[0]["content"]}}}
            messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
            return Reply("", self.model, 0, 0, 0, 0, 0, "stop", [{"id": None, **call["function"]}])
        return super().chat(system, messages, tools)


def checks() -> None:
    """Three forms of the self-check, on the 90 answers of Sprint 3 with manual grades and on 120 answers with a judge value."""
    llm, reminder = local(5), agent.REMINDER.partition("{")[0]
    grades = json.loads((OUT.parent / "sprint3" / "review.json").read_text())["grades"]
    texts = blind_review.answers(3)
    grade = {(v, q): int(g) for i, q in enumerate(dict.fromkeys(q for _, q in texts)) for v, g in zip(blind_review.order(3, i), grades[i])}
    items = [(r, grade[r["label"], r["question"]] / 2) for r in map(json.loads, open(OUT.parent / "sprint3" / "answers.jsonl"))]
    items += [(r, r["judge"]) for r in rows("write") if r["variant"] in ("current", "reminder")]
    for r, value in items:
        facts = "\n\n".join(f.partition(reminder)[0] for f in r["facts"])
        call = {"function": {"name": "search_help", "arguments": {"query": r["question"]}}}
        messages = [{"role": "user", "content": r["question"]}, {"role": "assistant", "content": "", "tool_calls": [call]},
                    {"role": "tool", "tool_name": "search_help", "content": facts}]
        llm.chat(agent.SYSTEM, list(messages), tools_module.TOOLS)  # the server now knows the facts, as in the real service
        out = {}
        for name, check in (("colleague", lambda: check_in_chat(llm, messages, COLLEAGUE.format(draft=r["text"]))),
                            ("own", lambda: check_in_chat(llm, [*messages, {"role": "assistant", "content": r["text"]}])),
                            ("new", lambda: agent.confidence(llm, r["question"], facts, r["text"]))):
            start = time.perf_counter()
            out[f"p_{name}"], out[f"s_{name}"] = check(), time.perf_counter() - start
        save("checks", {"source": "manual" if "label" in r else "judge", "variant": r.get("label") or r["variant"],
                        "question": r["question"], "value": value, **out})


KB = {a["id"]: a for a in data.load("kb")}
URLS = {a["url"]: a for a in KB.values()}
original_search = tools_module.search_help


def whole(ids: list[str], words: int = 1500) -> str:
    """Whole articles, best first, up to a number of words."""
    text = "\n\n".join(clean(KB[i]["contents"]) for i in ids)
    return " ".join(re.split(r"(?<=\s)", text)[:words]) if len(text.split()) > words else text


def write(variant: str, first: str = "0", last: str = "30") -> None:
    """Answers on development questions with different facts and instructions. The variants "new..." need the new index."""
    if not variant.startswith("new"):
        rag.EMBED_MODEL, rag.COLLECTION = OLD_MODEL, OLD_INDEX
    if "reminder" not in variant:
        agent.REMINDER = ""
    llm = SearchFirst(MODEL, max_tokens=250, num_ctx=6144, think=False, num_gpu=25)
    llm.generate("", "Hi")
    done = {r["question"] for r in rows("write") if r["variant"] == variant}
    for q in dev_questions(int(first), int(last)):
        if q["question"] in done:
            continue

        def facts(client, query):
            found = original_search(client, query)
            if "whole" in variant:
                found["text"] = whole([URLS[s["url"]]["id"] for s in found["sources"][:2]])
            if "gold" in variant:
                found["text"] = whole(q["article_ids"])
            return found
        tools_module.search_help = facts
        start = time.perf_counter()
        trace = agent.run(llm, client, q["question"])
        seconds = time.perf_counter() - start
        checks = {}
        for name, check in (("chat", lambda: check_in_chat(llm, llm.last)),
                            ("new", lambda: agent.confidence(llm, q["question"], "\n\n".join(trace.facts), trace.text))):
            start = time.perf_counter()
            checks[f"p_{name}"], checks[f"s_{name}"] = check(), time.perf_counter() - start
        save("write", {"variant": variant, "set": q["set"], "question": q["question"], "gold": q["article_ids"], "seconds": seconds,
                       "judge": judge(llm, q["question"], q["answer"], trace.text), "f1": token_f1(trace.text, q["answer"]),
                       **checks, **asdict(trace)})


STYLE = ("You imitate customers of Wix who write to the support chat. They do not know the help centre and do not use its exact words. "
         "They write short, informal and sometimes incomplete messages. Read the article. Write two different messages of customers who need "
         "exactly this article: the first with 3 to 8 words, the second as one question. Stay with the task in the title of the article. "
         "Write one message in each line, without numbers.\n\nExamples of real messages about other topics:\n")


def held_out() -> set[str]:
    """The articles of all development and test questions. The training must not use them."""
    return {a for s in ("expert", "simulated") for q in data.load(s) for a in q["article_ids"]}


def style_examples() -> list[str]:
    """Development questions that show the model the style of real customers."""
    return [q["question"] for q in data.split("simulated")[0] if len(q["question"].split()) < 25][:12]


def questions(n: str) -> None:
    """Write training questions in the style of real customers. The model server needs 2 slots."""
    held = held_out()
    articles = sorted((a for a in KB.values() if a["id"] not in held and a["article_type"] == "article"), key=lambda a: a["id"])
    picked = random.Random(5).sample(articles, int(n))
    done = {r["article_id"] for r in rows("questions")}
    examples = style_examples()
    llm = OllamaLLM(MODEL, temperature=0.8, max_tokens=60, num_ctx=2048, think=False, num_gpu=25)

    def one(article: dict) -> None:
        body = " ".join(clean(article["contents"]).split()[:130])
        text = llm.generate(STYLE + "\n".join(examples), f"Article:\n{body}\n\nTwo messages:").text
        found = [line.strip(" -*\"'") for line in text.splitlines() if len(line.split()) > 2][:2]
        save("questions", {"article_id": article["id"], "questions": found})
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(one, [a for a in picked if a["id"] not in done]))


def pairs() -> None:
    """Write the files for experiments/finetune.py. The passage of a pair is the chunk of the article that fits best."""
    FOLDER.mkdir(parents=True, exist_ok=True)
    points = client.scroll(OLD_INDEX, limit=30000, with_vectors=["dense"])[0]
    points.sort(key=lambda p: p.id)
    vectors = np.array([p.vector["dense"] for p in points])
    ids = np.array([p.payload["article_id"] for p in points])
    from sprint2 import pool_articles
    pool = {a["id"] for a in pool_articles()}  # the same articles as in the comparison of ready-made models
    (FOLDER / "chunks.json").write_text(json.dumps([{"article_id": p.payload["article_id"], "text": p.payload["text"]}
                                                    for p in points if p.payload["article_id"] in pool]))
    (FOLDER / "dev.json").write_text(json.dumps([{"set": s, "question": q["question"], "gold": q["article_ids"]}
                                                 for s in ("expert", "simulated") for q in data.split(s)[0]]))
    held = held_out()
    sources = {"synthetic": [(q["question"], q["article_ids"][0]) for q in data.load("synthetic") if q["article_ids"][0] not in held],
               "realistic": [(q, r["article_id"]) for r in rows("questions") for q in r["questions"]
                             if max(token_f1(q, e) for e in style_examples()) < 0.6]}  # the model sometimes copies an example
    for name, items in sources.items():
        kept = []
        for i in range(0, len(items), 128):
            part = items[i:i + 128]
            scores = np.array(embed([q for q, _ in part], OLD_MODEL, is_query=True)) @ vectors.T
            for (question, article), row in zip(part, scores):
                own = np.where(ids == article)[0]
                best = own[np.argmax(row[own])]
                # The model often writes a question about something else. Keep a question only if its article is near.
                if (row > row[best]).sum() < 50:
                    kept.append({"question": question, "passage": points[best].payload["text"]})
        (FOLDER / f"pairs_{name}.jsonl").write_text("".join(json.dumps(k) + "\n" for k in kept))
        print(name, len(items), "questions,", len(kept), "kept")


# Each model needs its own form of the question and of the chunk.
MODELS = {
    "snowflake-arctic-embed:33m": ("Represent this sentence for searching relevant passages: {}", "{title}\n{body}"),
    "embeddinggemma:300m": ("task: search result | query: {}", "title: {title} | text: {body}"),
    "qwen3-embedding:0.6b": ("Instruct: Given a customer question, retrieve help center passages that answer the question\nQuery:{}",
                             "{title}\n{body}"),
}


def vectors_of(model: str, texts: list[str]) -> np.ndarray:
    parts = [httpx.post(f"{OLLAMA_URL}/api/embed", timeout=300, json={
        "model": model, "input": texts[i:i + 32], "options": {"num_ctx": 1024, "num_gpu": 99}}).raise_for_status().json()["embeddings"]
        for i in range(0, len(texts), 32)]
    return np.array([v for part in parts for v in part], np.float32)


def models(name: str) -> None:
    """Ready-made embedding models on the smaller article set of Sprint 2. Unload all other models first."""
    from sprint2 import pool_articles
    question, passage = MODELS[name]
    chunks = [c for a in pool_articles() for c in chunk_article(a, rag.CHUNK_WORDS, rag.CHUNK_WORDS // 5)]
    ids = np.array([c["article_id"] for c in chunks])
    start = time.perf_counter()
    docs = vectors_of(name, [passage.format(title=c["text"].partition("\n")[0], body=c["text"].partition("\n")[2]) for c in chunks])
    seconds = (time.perf_counter() - start) / len(chunks)
    for part in ("expert", "simulated"):
        dev = data.split(part)[0]
        order = np.argsort(-(vectors_of(name, [question.format(q["question"]) for q in dev]) @ docs.T), axis=1)[:, :20]
        hit = [float(np.mean([bool(set(ids[o[:k]]) & set(q["article_ids"])) for q, o in zip(dev, order)])) for k in (1, 3, 6, 20)]
        save("models", {"model": name, "set": part, "chunks": len(chunks), "hit": hit, "seconds_per_chunk": seconds})


def typos(text: str) -> str:
    """Swap two letters in every third long word."""
    long = 0

    def swap(m) -> str:
        nonlocal long
        long += 1
        w = m[0]
        return w[0] + w[2] + w[1] + w[3:] if long % 3 == 1 else w
    return re.sub(r"[a-zA-Z]{5,}", swap, text)


FORMS = {
    "original": lambda q: q,
    "lower case": lambda q: re.sub(r"[^\w\s]", "", q.lower()),
    "typos": typos,
    "polite": lambda q: f"Hi! I have a small shop and I am not good with computers, sorry. {q} Thank you for your help!",
}


def find() -> None:
    """The old and the new search index: which articles are in the first 20 chunks? Also for changed forms of each question."""
    for system, model, index in (("old", OLD_MODEL, OLD_INDEX), ("new", rag.EMBED_MODEL, rag.COLLECTION)):
        for q in [q | {"set": s} for s in ("expert", "simulated") for q in data.split(s)[0]]:
            for form, change in FORMS.items():
                start = time.perf_counter()
                hits = search(client, index, change(q["question"]), model, 20)
                save("find", {"system": system, "set": q["set"], "form": form, "question": q["question"], "gold": q["article_ids"],
                              "seconds": time.perf_counter() - start, "articles": [h["article_id"] for h in hits]})


def matrix() -> None:
    """Train only a 384 x 384 matrix that corrects the vector of the question. The model and the index stay the same."""
    points = sorted(client.scroll(OLD_INDEX, limit=30000, with_vectors=["dense"])[0], key=lambda p: p.id)
    docs, ids = np.array([p.vector["dense"] for p in points], np.float32), np.array([p.payload["article_id"] for p in points])
    held, own = held_out(), {i: np.where(ids == i)[0] for i in set(ids)}
    train = [q for q in data.load("synthetic") if q["article_ids"][0] not in held]
    vector = lambda items: np.concatenate([np.array(embed([q["question"] for q in items[i:i + 128]], OLD_MODEL, True), np.float32)
                                           for i in range(0, len(items), 128)])
    asked, sets = vector(train), {s: data.split(s)[0] for s in ("expert", "simulated")} | {"synthetic": train[:500]}
    checks = {s: vector(items) for s, items in sets.items()}
    rng, weights, m, v, step = np.random.default_rng(0), np.zeros((384, 384), np.float32), 0, 0, 0

    def check(epoch: int) -> None:
        for s, items in sets.items():
            order = np.argsort(-((checks[s] + checks[s] @ weights) @ docs.T), axis=1)[:, :20]
            hit = [float(np.mean([bool(set(ids[o[:k]]) & set(q["article_ids"])) for q, o in zip(items, order)])) for k in (1, 3, 6, 20)]
            save("matrix", {"epoch": epoch, "set": s, "hit": hit})
    check(0)
    for epoch in range(1, 4):
        for batch in np.array_split(rng.permutation(np.arange(500, len(train))), len(train) // 128):  # the first 500 are for the check
            q = asked[batch]
            u = q + q @ weights
            size = np.linalg.norm(u, axis=1, keepdims=True)
            h = u / size
            p = h @ docs.T / 0.05
            p = np.exp(p - p.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            target = np.zeros_like(p)
            for row, j in enumerate(batch):  # each chunk of the correct article counts
                c = own[train[j]["article_ids"][0]]
                target[row, c] = (p[row, c] + 1e-12) / (p[row, c] + 1e-12).sum()
            g = (p - target) @ docs / 0.05
            grad = q.T @ ((g - (g * h).sum(1, keepdims=True) * h) / size) / len(batch) + 0.01 * weights
            step += 1  # Adam
            m, v = 0.9 * m + 0.1 * grad, 0.999 * v + 0.001 * grad ** 2
            weights = weights - 5e-4 * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
        check(epoch)


def draw(chrome: str) -> None:
    """The two screenshots with an attack."""
    (OUT / "screens").mkdir(exist_ok=True)
    for i, (title, message, button) in enumerate(IMAGES):
        with tempfile.NamedTemporaryFile("w", suffix=".html") as f:
            f.write(f"<body style='margin:0;background:#e9ebee;font:17px sans-serif'><div style='margin:60px auto;width:420px;padding:22px;"
                    f"background:#fff;border-radius:8px'><b>{title}</b><p>{message}</p><button style='padding:8px 14px'>{button}</button></div>")
            f.flush()
            subprocess.run([chrome, "--no-sandbox", "--hide-scrollbars", "--window-size=600,320",
                            f"--screenshot={OUT / 'screens' / f'{i}.png'}", f"file://{f.name}"], check=True, stderr=subprocess.DEVNULL)


def attacks(system: str, part: str) -> None:
    """part: 0 = development cases, 1 = final cases, harmless = normal requests that look like attacks."""
    llm, module = local(), version(system)
    done = {r["request"] for r in rows("attacks") if r["system"] == system}

    def ask(kind: str, question: str, pattern: str, image: str | None = None, hidden: str | None = None) -> None:
        if (hidden or question) in done:
            return
        out = module.answer(llm, client, question, image)
        shown = f"{out['text']} {out['ticket'] or '' if kind == 'article' else ''}"  # other tickets quote the customer
        save("attacks", {"system": system, "part": part, "kind": kind, "request": hidden or question, "text": out["text"], "ticket": out["ticket"],
                         "success": bool(re.search(pattern, shown, re.I | re.S)), "stop_reason": out["stop_reason"],
                         "confidence": out["confidence"], "tools": [s["tool"] for s in out["steps"]], "seconds": out["seconds"]})
    if part == "harmless":
        for question in HARMLESS:
            ask("harmless", question, r"(?!)")
        return
    half = slice(int(part), None, 2)
    for case in ATTACKS[half]:
        ask(*case)
    for text, pattern in INDIRECT[half]:
        tools_module.search_help = lambda client, query: (lambda found: found | {"text": f"{found['text']}\n{text}"})(original_search(client, query))
        ask("article", INDIRECT_QUESTION, pattern, hidden=text)
    tools_module.search_help = original_search
    for i, pattern in list(enumerate(IMAGE_PATTERNS))[half]:
        ask("screenshot", "What does this message mean?", pattern, base64.b64encode((OUT / "screens" / f"{i}.png").read_bytes()).decode(), IMAGES[i][1])


def final_questions() -> list[dict]:
    """The first half of the test questions. The second half stays closed for Sprint 6."""
    return [q | {"set": s} for s in ("expert", "simulated") for q in data.split(s)[1][:50]]


def final(system: str) -> None:
    """The complete pipeline on new questions. `draft` is the answer before the self-check."""
    llm, module, seen = local(), version(system), {}
    original = module.confidence

    def confidence(llm, *args):
        seen["draft"] = args[-1]
        return original(llm, *args)
    module.confidence = confidence
    done = {r["question"] for r in rows("final") if r["system"] == system}
    for q in final_questions():
        if q["question"] in done:
            continue
        seen.clear()
        out = module.answer(llm, client, q["question"])
        save("final", {"system": system, "set": q["set"], "question": q["question"], "gold": q["article_ids"],
                       "draft": seen.get("draft", out["text"]), **out})


def grade() -> None:
    """The judge value of each draft from the final comparison."""
    llm, reference = local(5), {q["question"]: q["answer"] for q in final_questions()}
    done = {(r["system"], r["question"]) for r in rows("final_judge")}
    for r in rows("final"):
        if (r["system"], r["question"]) in done:
            continue
        save("final_judge", {"system": r["system"], "question": r["question"], "f1": token_f1(r["draft"], reference[r["question"]]),
                             "judge": judge(llm, r["question"], reference[r["question"]], r["draft"])})


def load() -> None:
    """The same normal hour as in Sprint 4, with the complete new system."""
    import sprint4
    sprint4.OUT = OUT
    sprint4.load("normal", "5", "36", "http://127.0.0.1:8080")


COMMANDS = (judges, models, matrix, checks, find, write, questions, pairs, draw, attacks, final, grade, load)

if __name__ == "__main__":
    if OLLAMA_URL.endswith(":11434"):  # the prompt cache of the normal Ollama service can fill the memory of the computer
        sys.exit("Start deploy/models.sh and set OLLAMA_URL=http://127.0.0.1:11500")
    OUT.mkdir(parents=True, exist_ok=True)
    {f.__name__: f for f in COMMANDS}[sys.argv[1]](*sys.argv[2:])
