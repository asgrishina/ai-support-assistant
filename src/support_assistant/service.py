"""The support service: a web page, answers from the agent, confirmed tickets, feedback and monitoring.

Run: uv run uvicorn support_assistant.service:app
Use one process only, because the queue is in the memory of the process.

Settings from the environment:
SLOTS        answers at the same time. Use the value of OLLAMA_NUM_PARALLEL of the model server.
MAX_WAITING  requests in the queue. The service refuses more requests at once.
LLM_BACKEND  "claude" selects the Claude API. The default is the local model.
NUM_GPU      25 puts all layers of the local model on the GPU, if they fit (about 1.3 GB).
OLLAMA_URL, QDRANT_URL  addresses of the model server and the database.
"""

import asyncio
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ApiException

from support_assistant import agent, guard, monitor, rag
from support_assistant.llm import OLLAMA_URL, ClaudeLLM, OllamaLLM
from support_assistant.search import embed

SLOTS = int(os.getenv("SLOTS", "1"))
MAX_WAITING = int(os.getenv("MAX_WAITING", "4"))
UNAVAILABLE = "The assistant is not available now. You can send your question to a support agent."
BUSY = "Many customers are asking questions now. Please try again in a minute, or send your question to a support agent."


def warm_up() -> None:
    """Load the local models now, so that the first customer does not wait for this."""
    try:
        if isinstance(llm, OllamaLLM):  # first the language model: the model server removes other models before it loads a large one
            llm.generate("", "Hi")
        embed(["Hi"], rag.EMBED_MODEL, is_query=True)
    except httpx.HTTPError:
        logging.getLogger("uvicorn.error").warning("The model server does not reply yet")


@asynccontextmanager
async def lifespan(app: FastAPI):
    monitor.open_log()
    task = asyncio.create_task(run_in_threadpool(warm_up))  # the service can already reply to /health
    yield
    task.cancel()


app = FastAPI(title="Support assistant", lifespan=lifespan)
if os.getenv("LLM_BACKEND") == "claude":
    llm = ClaudeLLM()
else:
    # One small model selects the tools, writes the answer and reads the images.
    llm = OllamaLLM("qwen3.5:2b-q4_K_M", max_tokens=250, num_ctx=6144, think=False,
                    num_gpu=int(os.environ["NUM_GPU"]) if "NUM_GPU" in os.environ else None)
client = QdrantClient(rag.QDRANT, timeout=5, check_compatibility=False)
slots = asyncio.Semaphore(SLOTS)
waiting = 0


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    image: str | None = Field(None, max_length=7_000_000, pattern="^(iVBOR|/9j/)", description="A PNG or JPEG file as base64")


class Ticket(BaseModel):
    summary: str = Field(min_length=1, max_length=5000)


class Feedback(BaseModel):
    id: str = Field(pattern="^[0-9a-f]{8}$")
    helpful: bool


@app.get("/", include_in_schema=False)
async def page() -> FileResponse:
    return FileResponse(Path(__file__).with_name("page.html"))


@app.post("/answer")
async def answer(q: Question, request: Request) -> dict:
    """If the reply contains `ticket`, ask the customer. After a yes, send the text to /tickets."""
    global waiting
    question, start = guard.hide_cards(q.question), time.perf_counter()
    if waiting >= MAX_WAITING:
        monitor.REQUESTS.labels("busy").inc()
        monitor.log("busy", question=question)
        raise HTTPException(503, BUSY, {"Retry-After": "60"})
    waiting += 1
    monitor.WAITING.set(waiting)
    try:
        await slots.acquire()  # here a waiting request needs no thread
    finally:
        waiting -= 1
        monitor.WAITING.set(waiting)
    try:
        wait = time.perf_counter() - start
        if await request.is_disconnected():
            monitor.REQUESTS.labels("left").inc()
            monitor.log("left", question=question, wait=wait)
            raise HTTPException(499)
        with monitor.RUNNING.track_inprogress():
            out = await run_in_threadpool(agent.answer, llm, client, q.question, q.image)
    except HTTPException:
        raise
    except Exception as error:  # the last border: the customer always gets a useful reply
        logging.getLogger("uvicorn.error").exception("The agent failed")
        monitor.REQUESTS.labels("error").inc()
        monitor.log("error", question=question, error=repr(error)[:300])
        raise HTTPException(503, UNAVAILABLE) from error
    finally:
        slots.release()
    return {"id": monitor.record(question, q.image is not None, out, wait), **out}


@app.post("/tickets", status_code=201)
def create_ticket(t: Ticket) -> dict:
    ticket = {"id": uuid.uuid4().hex[:8], "created": datetime.now(UTC).isoformat(timespec="seconds"),
              "summary": guard.hide_cards(t.summary)}
    with open(monitor.FOLDER / "tickets.jsonl", "a") as f:
        f.write(json.dumps(ticket) + "\n")
    monitor.TICKETS.inc()
    return ticket


@app.post("/feedback", status_code=204)
async def feedback(f: Feedback) -> None:
    monitor.FEEDBACK.labels(str(f.helpful).lower()).inc()
    monitor.log("feedback", id=f.id, helpful=f.helpful)


@app.get("/health")
def health() -> dict:
    """Can the service answer now? Docker calls this every 30 seconds."""
    def replies(check) -> bool:
        try:
            return bool(check())
        except (httpx.HTTPError, ApiException):
            return False

    state = {"models": replies(lambda: httpx.get(f"{OLLAMA_URL}/api/version", timeout=3).is_success),
             "search": replies(lambda: client.collection_exists(rag.COLLECTION))}
    monitor.READY.set(all(state.values()))
    if not all(state.values()):
        raise HTTPException(503, state)
    return state


@app.get("/metrics", include_in_schema=False)
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
