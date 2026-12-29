from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from support_assistant import agent, guard, monitor, service, tools
from support_assistant.llm import ClaudeLLM, Reply


def reply(text="", *calls):
    return Reply(text, "fake", 10, 5, 0.1, 0.2, 0.0, "stop",
                 [{"id": str(i), "name": n, "arguments": a} for i, (n, a) in enumerate(calls)])


class FakeLLM:
    """Return prepared replies and remember the tool results."""

    def __init__(self, *turns, check=1.0):
        self.turns, self.check, self.results, self.drafts = list(turns), check, [], []

    def chat(self, system, messages, tools=()):
        return self.turns.pop(0)

    def yes(self, system, user):
        self.drafts.append(user)
        return self.check

    def add_results(self, messages, results):
        self.results += [text for _, text in results]


@pytest.fixture
def help_centre(monkeypatch):
    hit = {"title": "Rename a site", "url": "https://x/rename", "text": "Click Rename Site."}
    monkeypatch.setattr(tools, "search", lambda client, name, query, model, k: [hit])


def test_agent_searches_and_answers(help_centre):
    llm = FakeLLM(reply("", ("search_help", {"query": "rename site"})), reply("Click Rename Site."))
    out = agent.answer(llm, None, "How do I rename my site?")
    assert out["text"] == "Click Rename Site." and out["sources"] == [{"title": "Rename a site", "url": "https://x/rename"}]
    assert llm.results[0].startswith("Click Rename Site.")
    assert out["steps"][0]["arguments"] == {"query": "How do I rename my site?"}  # the words of the customer


def test_agent_stops_after_the_limit(help_centre):
    call = ("search_help", {"query": "a"})
    out = agent.answer(FakeLLM(*[reply("", call)] * 9), None, "Help")
    assert len(out["steps"]) == agent.MAX_CALLS and out["text"] == agent.HAND_OVER and out["ticket"] == "Help"


def test_self_check_blocks_an_unsupported_draft(help_centre):
    llm = FakeLLM(reply("", ("search_help", {"query": "a"})), reply("Wix is free."), check=0.1)
    out = agent.answer(llm, None, "Is it free?")
    assert out["text"] == agent.HAND_OVER and out["ticket"] == "Is it free?" and "Draft: Wix is free." in llm.drafts[0]


def test_screenshot_text_goes_to_the_agent(monkeypatch):
    seen = []
    llm = FakeLLM(reply("OK"))
    llm.chat = lambda s, m, t: seen.append(m[0]["content"]) or reply("OK")
    llm.generate = lambda s, u, i: reply("Error 404")
    agent.answer(llm, None, "What is this?", "iVBOR")
    assert "Error 404" in seen[0]


def test_service_answers_and_saves_a_ticket(monkeypatch, tmp_path):
    monkeypatch.setattr(service, "llm", FakeLLM())
    monkeypatch.setattr(monitor, "FOLDER", tmp_path)
    web = TestClient(service.app)
    assert web.post("/answer", json={"question": "Hello"}).json()["text"] == agent.CHAT
    assert web.post("/answer", json={"question": ""}).status_code == 422
    assert web.post("/answer", json={"question": "a", "image": "no image"}).status_code == 422
    ticket = web.post("/tickets", json={"summary": "Card 4111 1111 1111 1111 was charged twice"})
    assert ticket.status_code == 201 and "4111" not in (tmp_path / "tickets.jsonl").read_text()


def test_wrong_calls_return_an_error_text():
    assert "no tool" in tools.run_tool(None, "delete_site", {})["text"]
    assert "needs the text argument" in tools.run_tool(None, "check_domain", {"domain": 5})["text"]
    for bad in ("localhost", "169.254.169.254", "a.com/?q=x", "a.com#b", ""):
        assert tools.run_tool(None, "check_domain", {"domain": bad})["text"].startswith("Error")


def test_domain_check_decides_in_code(monkeypatch):
    records = {("a.com", "A"): ["185.230.63.107"], ("www.a.com", "CNAME"): ["shops.other.net"]}
    monkeypatch.setattr(tools, "lookup", lambda name, kind: records.get((name, kind), []))
    assert tools.check_domain("https://www.a.com/")["text"].startswith("a.com: points to Wix.\nwww.a.com: does NOT")
    assert "no DNS records" in tools.check_domain("b.com")["text"]


def test_broken_service_is_reported(monkeypatch):
    def fail(*args, **kwargs):
        raise httpx.ConnectError("offline")
    monkeypatch.setattr(tools.httpx, "get", fail)
    assert "not available" in tools.run_tool(None, "check_wix_status", {})["text"]


def test_guard():
    assert guard.hide_cards("card 4111-1111-1111-1111, order 1234567890123456") == "card [card number removed], order 1234567890123456"


def test_claude_runs_only_complete_calls():
    """The request format of the Claude API, without a network."""
    block = SimpleNamespace(type="tool_use", id="t1", name="check_wix_status", input={})
    sent = []

    class Stream:
        text_stream = []
        __enter__, __exit__ = lambda self: self, lambda self, *a: None

        def __init__(self, stop):
            self.stop = stop

        def get_final_message(self):
            return SimpleNamespace(content=[block], stop_reason=self.stop, model="claude-opus-5-6",
                                   usage=SimpleNamespace(input_tokens=1, output_tokens=1))

    llm = ClaudeLLM.__new__(ClaudeLLM)
    llm.model, llm.effort, llm.max_tokens = "claude-opus-5-6", "low", 100
    for stop, count in (("tool_use", 1), ("max_tokens", 0)):
        llm.client = SimpleNamespace(messages=SimpleNamespace(stream=lambda **k: sent.append(k) or Stream(stop)))
        messages = [{"role": "user", "content": "Is Wix down?"}]
        result = llm.chat("system", messages, tools.TOOLS)
        assert len(result.tool_calls) == count and messages[1]["content"] == [block]
    assert sent[0]["tools"][0].keys() == {"name", "description", "input_schema"}
    llm.add_results(messages, [({"id": "t1"}, "All good")])
    assert messages[2]["content"] == [{"type": "tool_result", "tool_use_id": "t1", "content": "All good"}]
