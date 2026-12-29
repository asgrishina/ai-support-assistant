"""One interface for two model back ends: a local Ollama model and the Claude API.

`generate` answers one prompt. `chat` continues a conversation and can request tools: it adds the
turn of the model to `messages`. `add_results` then adds the tool results. Each back end keeps
`messages` in its own format, so do not mix them.
"""

import json
import math
import os
import time
from dataclasses import dataclass, field

import anthropic
import httpx

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
TIMEOUT = httpx.Timeout(60, connect=5)  # seconds without any data

# USD per 1 million tokens (input, output). First-party API prices, December 2026.
PRICES = {
    "claude-opus-5-6": (4.00, 20.00),
    "claude-sonnet-5-6": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


@dataclass
class Reply:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    ttft_s: float  # time to first token
    total_s: float
    cost_usd: float  # API fee only; 0 for a local model
    stop_reason: str
    tool_calls: list[dict] = field(default_factory=list)  # [{"id", "name", "arguments"}]


class OllamaLLM:
    def __init__(self, model="qwen2.5:1.5b", temperature=0.0, top_p=1.0, max_tokens=160,
                 num_ctx=8192, seed=0, url=OLLAMA_URL, think=None, num_gpu=None):
        self.model = model
        self.think = think  # False stops the hidden reasoning of models such as Qwen3
        self.url = url
        self.options = {"temperature": temperature, "top_p": top_p, "num_predict": max_tokens,
                        "num_ctx": num_ctx, "seed": seed}
        if num_gpu is not None:  # layers on the GPU; the automatic value of Ollama can be too careful
            self.options["num_gpu"] = num_gpu

    def generate(self, system: str, user: str, image: str | None = None) -> Reply:
        """image: a PNG or JPEG file as base64 text."""
        return self.chat(system, [{"role": "user", "content": user} | ({"images": [image]} if image else {})])

    def chat(self, system: str, messages: list[dict], tools: list[dict] = ()) -> Reply:
        body = {"model": self.model, "stream": True, "options": self.options,
                "messages": [{"role": "system", "content": system}, *messages]}
        if tools:
            body["tools"] = [{"type": "function", "function": t} for t in tools]
        if self.think is not None:
            body["think"] = self.think
        parts, calls, ttft = [], [], None
        start = time.perf_counter()
        with httpx.stream("POST", f"{self.url}/api/chat", json=body, timeout=TIMEOUT) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                chunk = json.loads(line)
                if chunk["message"]["content"] or chunk["message"].get("tool_calls"):
                    ttft = ttft or time.perf_counter() - start
                    parts.append(chunk["message"]["content"])
                    calls += chunk["message"].get("tool_calls", [])
        total = time.perf_counter() - start
        text = "".join(parts).strip()
        messages.append({"role": "assistant", "content": text} | ({"tool_calls": calls} if calls else {}))
        return Reply(text, self.model, chunk["prompt_eval_count"], chunk["eval_count"], ttft or total, total, 0.0,
                     chunk["done_reason"], [{"id": c.get("id"), **c["function"]} for c in calls])

    def yes(self, system: str, user: str) -> float:
        """The probability of "yes" against "no" as the first word of the answer."""
        body = {"model": self.model, "stream": False, "logprobs": True, "top_logprobs": 20,
                "options": self.options | {"num_predict": 1},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if self.think is not None:
            body["think"] = self.think
        response = httpx.post(f"{self.url}/api/chat", json=body, timeout=TIMEOUT).raise_for_status()
        p = {"yes": 1e-9, "no": 1e-9}
        for token in response.json()["logprobs"][0]["top_logprobs"]:
            word = token["token"].strip().lower()
            if word in p:
                p[word] += math.exp(token["logprob"])
        return p["yes"] / (p["yes"] + p["no"])

    def add_results(self, messages: list[dict], results: list[tuple[dict, str]]) -> None:
        """results: pairs of a tool call and its result text."""
        messages += [{"role": "tool", "tool_name": call["name"], "content": text} for call, text in results]


class ClaudeLLM:
    """Claude Opus 5.6 rejects temperature and top_p. The `effort` value controls it instead."""

    def __init__(self, model="claude-opus-5-6", effort="low", max_tokens=4000):
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens  # includes thinking tokens
        self.client = anthropic.Anthropic()

    def generate(self, system: str, user: str, image: str | None = None) -> Reply:
        """image: a PNG or JPEG file as base64 text."""
        content = user
        if image:
            kind = "image/png" if image.startswith("iVBOR") else "image/jpeg"
            content = [{"type": "image", "source": {"type": "base64", "media_type": kind, "data": image}},
                       {"type": "text", "text": user}]
        return self.chat(system, [{"role": "user", "content": content}])

    def chat(self, system: str, messages: list[dict], tools: list[dict] = ()) -> Reply:
        start, ttft = time.perf_counter(), None
        extra = {"tools": [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
                           for t in tools]} if tools else {}
        with self.client.messages.stream(
            model=self.model, max_tokens=self.max_tokens, system=system,
            output_config={"effort": self.effort}, messages=messages, **extra,
        ) as stream:
            for _ in stream.text_stream:
                ttft = ttft or time.perf_counter() - start
            message = stream.get_final_message()
        total = time.perf_counter() - start
        # Send the complete content back in the next request, because it can contain thinking blocks.
        messages.append({"role": "assistant", "content": message.content})
        text = "".join(b.text for b in message.content if b.type == "text").strip()
        # A different stop reason can leave an incomplete call, which must not run.
        calls = [{"id": b.id, "name": b.name, "arguments": b.input} for b in message.content
                 if b.type == "tool_use" and message.stop_reason == "tool_use"]
        usage = message.usage
        price_in, price_out = PRICES[self.model]
        cost = (usage.input_tokens * price_in + usage.output_tokens * price_out) / 1e6
        return Reply(text, message.model, usage.input_tokens, usage.output_tokens,
                     ttft or total, total, cost, message.stop_reason, calls)

    def yes(self, system: str, user: str) -> float:
        """The API gives no probabilities, so the result is 0 or 1."""
        return float(self.generate(system, user).text.lower().startswith("yes"))

    def add_results(self, messages: list[dict], results: list[tuple[dict, str]]) -> None:
        """results: pairs of a tool call and its result text."""
        messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": call["id"], "content": text} for call, text in results]})
