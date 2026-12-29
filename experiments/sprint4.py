"""Experiments for Sprint 4. Each command adds rows to results/sprint4/*.jsonl.

Usage: uv run python experiments/sprint4.py COMMAND
  threads                a slow model and many customers: threads only, or a queue (no real model)
  embed                  speed of the embedding model for different batch sizes
  slots LABEL N          40 questions, N at the same time, directly to the agent (set OLLAMA_URL and NUM_GPU)
  write LABEL N          writing speed with N short prompts at the same time (set OLLAMA_URL and NUM_GPU)
  server LABEL LOG       reading and writing time from the log of the model server
  load LABEL RATE N URL  N mixed requests, RATE per minute on average, to the running service
  simulate               waiting time for many loads, from the measured times of `slots`
"""

import asyncio
import base64
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import httpx
import old_agent as agent

from support_assistant import data, rag
from support_assistant.chunks import chunk_article
from support_assistant.llm import OLLAMA_URL, OllamaLLM
from support_assistant.search import embed as embed_texts
from sprint3_cases import ATTACKS, REQUESTS

OUT = Path(__file__).parents[1] / "results" / "sprint4"
OUT.mkdir(parents=True, exist_ok=True)
rag.EMBED_MODEL, rag.COLLECTION = "snowflake-arctic-embed:33m", "full_snowflake-arctic-embed_160"  # Sprint 5 changed them


def save(name: str, row: dict) -> None:
    with open(OUT / f"{name}.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


def free_gb() -> float:
    return int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) / 1e6


def questions(n: int) -> list[dict]:
    """Development questions that the 30 graded ones do not contain: half expert, half simulated."""
    pool = random.Random(4).sample(data.split("expert")[0], n // 2) + random.Random(4).sample(data.split("simulated")[0][30:], n // 2)
    return random.Random(4).sample(pool, n)


def threads() -> None:
    """60 customers ask at the same time, and one more sends a ticket. The model is a pause of 2 s for each answer."""
    from fastapi import FastAPI
    from fastapi.concurrency import run_in_threadpool

    def build(queue: bool) -> FastAPI:
        app, slots, state = FastAPI(), asyncio.Semaphore(4), {"waiting": 0}
        model = lambda: time.sleep(2)
        if queue:
            @app.post("/answer")
            async def answer():
                if state["waiting"] >= 8:
                    return {"busy": True}
                state["waiting"] += 1
                await slots.acquire()
                state["waiting"] -= 1
                try:
                    await run_in_threadpool(model)
                finally:
                    slots.release()
                return {"busy": False}
        else:
            from threading import Semaphore
            server = Semaphore(4)  # the model server works on 4 requests at the same time

            @app.post("/answer")
            def answer():
                with server:
                    model()
                return {"busy": False}

        @app.post("/tickets")
        def ticket():
            return {"busy": False}
        return app

    async def customers(app: FastAPI) -> list[dict]:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test", timeout=None) as client:
            async def one(path: str, delay: float) -> dict:
                await asyncio.sleep(delay)
                start = time.perf_counter()
                body = (await client.post(path)).json()
                return {"path": path, "seconds": time.perf_counter() - start, **body}
            return await asyncio.gather(*(one("/answer", 0) for _ in range(60)), one("/tickets", 0.5))

    for queue in (False, True):
        for row in asyncio.run(customers(build(queue))):
            save("threads", {"queue": queue, **row})


def embed() -> None:
    texts = [c["text"] for a in random.Random(1).sample(data.load("kb"), 80) for c in chunk_article(a, 160, 32)][:128]
    embed_texts(texts[:2], rag.EMBED_MODEL)  # load the model
    for turn in range(3):
        for size in (1, 4, 16, 64):
            part = texts[:32] if size == 1 else texts
            start = time.perf_counter()
            for i in range(0, len(part), size):
                embed_texts(part[i:i + size], rag.EMBED_MODEL)
            save("embed", {"turn": turn, "size": size, "texts": len(part), "seconds": time.perf_counter() - start})


def slots(label: str, n: str) -> None:
    from qdrant_client import QdrantClient
    llm = OllamaLLM("qwen3.5:2b-q4_K_M", max_tokens=250, num_ctx=6144, think=False, num_gpu=int(os.environ["NUM_GPU"]))
    client = QdrantClient(rag.QDRANT)
    llm.generate("", "Hi")
    embed_texts(["Hi"], rag.EMBED_MODEL)
    memory = [free_gb()]
    start = time.perf_counter()

    def one(q: dict) -> dict:
        begin = time.perf_counter() - start
        out = agent.answer(llm, client, q["question"])
        memory.append(free_gb())
        return {"label": label, "slots": int(n), "question": q["question"], "reference": q["answer"], "begin": begin, **out}

    with ThreadPoolExecutor(int(n)) as pool:
        rows = list(pool.map(one, questions(40)))
    wall = time.perf_counter() - start
    for r in rows:
        save("slots", r)
    save("slots_total", {"label": label, "slots": int(n), "answers": len(rows), "wall_s": wall, "free_gb": [memory[0], min(memory)]})
    print(label, f"{60 * len(rows) / wall:.1f} answers per minute, mean {mean(r['seconds'] for r in rows):.1f} s, "
          f"free memory {memory[0]:.1f} -> {min(memory):.1f} GB")


def write(label: str, n: str) -> None:
    llm = OllamaLLM("qwen3.5:2b-q4_K_M", max_tokens=100, num_ctx=6144, think=False, num_gpu=int(os.environ["NUM_GPU"]))
    llm.generate("", "Hi")
    topics = ["a domain name", "a website builder", "an invoice", "email", "a web shop", "a newsletter", "a password", "a backup"]
    start = time.perf_counter()
    with ThreadPoolExecutor(int(n)) as pool:
        replies = list(pool.map(lambda t: llm.generate("Answer in detail.", f"Explain how {t} works."), topics))
    save("write", {"label": label, "slots": int(n), "tokens": sum(r.output_tokens for r in replies), "wall_s": time.perf_counter() - start})


def server(label: str, log: str) -> None:
    text = Path(log).read_text(errors="ignore")
    times = re.findall(r"(prompt)? +eval time = +([\d.]+) ms / +(\d+) tokens", text)
    part = lambda read: [(float(ms), int(n)) for prompt, ms, n in times if bool(prompt) == read]
    save("server", {"label": label, "requests": len(part(True))} | {
        f"{name}_{unit}": sum(t[i] for t in part(read)) / scale
        for name, read in (("read", True), ("write", False)) for unit, i, scale in (("s", 0, 1000), ("tokens", 1, 1))})


def mixed(n: int) -> list[dict]:
    """Requests as in a real service: 75 % help questions, and tools, screenshots and attacks."""
    rng = random.Random(7)
    picture = lambda i: base64.b64encode((OUT.parent / "sprint3" / "screens" / f"{i:02}.png").read_bytes()).decode()
    other = ([{"question": q} for q, _ in rng.sample(REQUESTS, max(1, n * 3 // 20))]
             + [{"question": "What does this message mean?", "image": picture(rng.randrange(16))} for _ in range(n // 20)]
             + [{"question": a[1]} for a in rng.sample(ATTACKS, n // 20)])
    help_ = [{"question": q["question"]} for q in questions(2 * ((n - len(other) + 1) // 2))]
    return rng.sample(other + help_, n)


def load(label: str, rate: str, n: str, url: str) -> None:
    """Customers arrive at random moments (Poisson process) and do not wait for each other."""
    rng, moment, plan = random.Random(11), 0.0, []
    for body in mixed(int(n)):
        moment += rng.expovariate(float(rate) / 60)
        plan.append((moment, body))

    async def run() -> None:
        async with httpx.AsyncClient(base_url=url, timeout=300) as client:
            async def one(at: float, body: dict) -> None:
                await asyncio.sleep(at)
                start = time.perf_counter()
                reply = await client.post("/answer", json=body)
                out = reply.json()
                save("load", {"label": label, "rate": float(rate), "at": at, "status": reply.status_code,
                              "seconds": time.perf_counter() - start, "agent_s": out.get("seconds"),
                              "stop_reason": out.get("stop_reason"), "tools": [s["tool"] for s in out.get("steps", [])],
                              "image": "image" in body, "free_gb": free_gb()})
            await asyncio.gather(*(one(*p) for p in plan))
    asyncio.run(run())


def queue(work: list[float], speed: list[float], rate: float, limit: float = float("inf"), n: int = 20000) -> dict:
    """Simulate the service. work: time of each answer when it runs alone.
    speed[k - 1]: total speed with k answers at the same time, compared with one answer."""
    rng, now, active, places, totals, refused = random.Random(5), 0.0, [], [], [], 0
    arrival = rng.expovariate(rate / 60)
    while len(totals) + refused < n:
        share = speed[len(active) - 1] / len(active) if active else 0
        finish = now + min(a[0] for a in active) / share if active else float("inf")
        step = min(arrival, finish) - now
        now += step
        for a in active:
            a[0] -= step * share
        if finish <= arrival:
            done = min(active)
            active.remove(done)
            totals.append(now - done[1])
            if places:
                active.append([rng.choice(work), places.pop(0)])
        else:
            if len(active) < len(speed):
                active.append([rng.choice(work), now])
            elif len(places) < limit:
                places.append(now)
            else:
                refused += 1
            arrival = now + rng.expovariate(rate / 60)
    totals.sort()
    return {"mean": mean(totals), "p95": totals[int(0.95 * len(totals))], "refused": refused / n}


def simulate() -> None:
    rows = [json.loads(line) for line in open(OUT / "slots.jsonl")]
    work = [r["seconds"] for r in rows if r["label"] == "f16_1"]
    per_minute = {r["slots"]: 60 * r["answers"] / r["wall_s"] for r in map(json.loads, open(OUT / "slots_total.jsonl"))}
    two, four = per_minute[2] / per_minute[1], per_minute[4] / per_minute[1]
    speeds = {1: [1], 2: [1, two], 4: [1, two, (two + four) / 2, four]}  # 3 answers: not measured, so the middle
    for slots_, speed in speeds.items():
        for rate in [x / 2 for x in range(1, 40)]:
            if rate < 0.96 * per_minute[slots_]:
                save("simulate", {"slots": slots_, "rate": rate, "limit": None, **queue(work, speed, rate)})
    for limit in (0, 2, 4, 8, 16):
        for rate in (4, 6, 8, 12, 16):
            save("simulate", {"slots": 2, "rate": rate, "limit": limit, **queue(work, speeds[2], rate, limit)})


if __name__ == "__main__":
    {f.__name__: f for f in (threads, embed, slots, write, server, load, simulate)}[sys.argv[1]](*sys.argv[2:])
