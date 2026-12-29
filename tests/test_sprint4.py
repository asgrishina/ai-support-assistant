import asyncio
import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from qdrant_client.http.exceptions import ResponseHandlingException

from support_assistant import agent, monitor, service, tools
from support_assistant.llm import Reply


def reply(text):
    return Reply(text, "fake", 10, 5, 0.1, 0.2, 0.0, "stop")


class FakeLLM:
    def __init__(self, seconds=0.0, error=None):
        self.seconds, self.error, self.running, self.most = seconds, error, 0, 0

    def chat(self, system, messages, tools=()):
        self.running += 1
        self.most = max(self.most, self.running)
        time.sleep(self.seconds)
        self.running -= 1
        if self.error:
            raise self.error
        return reply("Hello!")


@pytest.fixture
def web(monkeypatch, tmp_path):
    """The service with one slot, one place in the queue and an empty log."""
    monkeypatch.setattr(monitor, "FOLDER", tmp_path)
    monkeypatch.setattr(service, "slots", asyncio.Semaphore(1))
    monkeypatch.setattr(service, "MAX_WAITING", 1)
    monitor.open_log()
    return tmp_path


def send(*requests):
    """Send all requests at the same time. Return (status, seconds, body) for each."""
    async def one(client, delay, path, body):
        await asyncio.sleep(delay)
        start = time.perf_counter()
        response = await client.post(path, json=body)
        return response.status_code, time.perf_counter() - start, response.json()

    async def run():
        transport = httpx.ASGITransport(service.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await asyncio.gather(*(one(client, *r) for r in requests))
    return asyncio.run(run())


def count(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0


def log(folder):
    return [json.loads(line) for line in open(folder / "requests.jsonl")]


def test_queue_limits_the_load(web, monkeypatch):
    llm = FakeLLM(seconds=0.4)
    monkeypatch.setattr(service, "llm", llm)
    question = {"question": "Why?"}
    first, second, third, ticket = send((0, "/answer", question), (0.1, "/answer", question), (0.2, "/answer", question),
                                        (0.2, "/tickets", {"summary": "Help me"}))
    assert first[0] == second[0] == 200 and llm.most == 1  # one after the other
    assert third[0] == 503 and third[1] < 0.2 and third[2]["detail"] == service.BUSY  # refused at once
    assert ticket[0] == 201 and ticket[1] < 0.2  # a full queue does not stop the tickets
    assert [line["event"] for line in log(web)] == ["busy", "answer", "answer"] and log(web)[2]["wait"] > 0.2
    assert service.waiting == 0


def test_failure_gives_a_clear_reply_and_frees_the_slot(web, monkeypatch):
    before = count("support_requests_total", outcome="error")
    monkeypatch.setattr(service, "llm", FakeLLM(error=httpx.ConnectError("offline")))
    status, _, body = send((0, "/answer", {"question": "Why?"}))[0]
    assert status == 503 and body["detail"] == service.UNAVAILABLE and "offline" in log(web)[0]["error"]
    assert count("support_requests_total", outcome="error") == before + 1
    monkeypatch.setattr(service, "llm", FakeLLM())
    assert send((0, "/answer", {"question": "Why?"}))[0][0] == 200


def test_broken_search_gives_the_question_to_a_person(monkeypatch):
    def fail(*args):
        raise ResponseHandlingException(ConnectionError("offline"))
    monkeypatch.setattr(tools, "search", fail)
    assert "not available" in tools.run_tool(None, "search_help", {"query": "a"})["text"]


def test_log_and_metrics(web, monkeypatch):
    monkeypatch.setattr(service, "llm", FakeLLM())
    before = count("support_requests_total", outcome="chat"), count("support_tokens_total", kind="input")
    web_client = TestClient(service.app)
    answer = web_client.post("/answer", json={"question": "My card 4111 1111 1111 1111"}).json()
    assert web_client.post("/feedback", json={"id": answer["id"], "helpful": False}).status_code == 204
    assert web_client.post("/feedback", json={"id": "../../x", "helpful": False}).status_code == 422
    first, second = log(web)
    assert first["question"] == "My card [card number removed]" and first["outcome"] == "chat"
    assert [s["name"] for s in first["spans"]] == ["model"] and second == second | {"event": "feedback", "id": answer["id"]}
    assert count("support_requests_total", outcome="chat") == before[0] + 1
    assert count("support_tokens_total", kind="input") == before[1] + 10
    assert "support_request_seconds_bucket" in web_client.get("/metrics").text


@pytest.mark.parametrize("stop, ticket, name", [
    ("stop", None, "answered"), ("end_turn", "Call me", "ticket"), ("not supported", "Why?", "not supported"),
    ("chat", None, "chat"), ("length", "Why?", "limit")])
def test_outcome(stop, ticket, name):
    assert monitor.outcome({"stop_reason": stop, "ticket": ticket}) == name


def test_health_names_the_broken_part(web, monkeypatch):
    monkeypatch.setattr(service.httpx, "get", lambda *a, **k: httpx.Response(200))
    monkeypatch.setattr(service.client, "collection_exists", lambda name: True)
    web_client = TestClient(service.app)
    assert web_client.get("/health").status_code == 200 and count("support_ready") == 1

    def fail(name):
        raise ResponseHandlingException(ConnectionError("offline"))
    monkeypatch.setattr(service.client, "collection_exists", fail)
    broken = web_client.get("/health")
    assert broken.status_code == 503 and broken.json()["detail"] == {"models": True, "search": False}
    assert count("support_ready") == 0


def test_greeting_needs_no_model():
    out = agent.answer(None, None, "Hello!")
    assert out["stop_reason"] == "chat" and out["spans"] == [] and out["input_tokens"] == 0


def test_page_never_uses_html_from_the_model(web):
    page = TestClient(service.app).get("/").text
    assert "Ask support" in page and "innerHTML" not in page


def test_start_works_without_the_model_server(web, monkeypatch):
    def fail(*args):
        raise httpx.ConnectError("offline")
    monkeypatch.setattr(service, "embed", fail)
    with TestClient(service.app) as web_client:  # runs the start of the service
        assert web_client.get("/metrics").status_code == 200
