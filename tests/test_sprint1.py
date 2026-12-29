from types import SimpleNamespace

import pytest

from support_assistant import data
from support_assistant.llm import ClaudeLLM
from support_assistant.metrics import mean_ci, token_f1
from support_assistant.prompts import build_prompt


def test_token_f1():
    assert token_f1("Click the Publish button", "click publish button") == 1.0
    assert token_f1("nothing shared", "click publish") == 0.0
    # answer: {click, publish, now}; reference: {click, save}; common = 1 -> P = 1/3, R = 1/2
    assert token_f1("click publish now", "click save") == pytest.approx(0.4)


def test_token_f1_ignores_link_urls():
    assert token_f1("[Premium page](https://wix.com/a/b)", "Premium page") == 1.0


def test_mean_ci_contains_mean():
    mean, low, high = mean_ci([0.1, 0.2, 0.3, 0.4])
    assert mean == pytest.approx(0.25)
    assert low < mean < high


def test_split_has_no_overlap():
    dev, test = data.split("simulated")
    assert len(dev) == len(test) == 100
    assert not {r["question"] for r in dev} & {r["question"] for r in test}


def test_prompt_without_article_has_no_grounding_rule():
    system, user = build_prompt("How?")
    assert "help articles" not in system and user == "How?"
    system, user = build_prompt("How?", "Step 1")
    assert "help articles" in system and "Step 1" in user


def test_claude_request_and_cost(monkeypatch):
    """Check the request fields and the cost formula. No network call."""
    sent = {}

    class FakeStream:
        text_stream = ["Hel", "lo"]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get_final_message(self):
            return SimpleNamespace(
                content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text="Hello")],
                usage=SimpleNamespace(input_tokens=1000, output_tokens=100),
                model="claude-opus-5-6", stop_reason="end_turn")

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    llm = ClaudeLLM()
    llm.client = SimpleNamespace(messages=SimpleNamespace(stream=lambda **kw: sent.update(kw) or FakeStream()))
    reply = llm.generate("system", "user")
    assert "temperature" not in sent and sent["output_config"] == {"effort": "low"}
    assert reply.text == "Hello"
    assert reply.cost_usd == pytest.approx(1000 * 4e-6 + 100 * 20e-6)
