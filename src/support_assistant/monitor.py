"""Monitoring: numbers for Prometheus, and one line in the request log for each request."""

import json
import logging
import uuid
from datetime import UTC, datetime
from logging.handlers import TimedRotatingFileHandler

from prometheus_client import Counter, Gauge, Histogram, Summary

from support_assistant import data, guard

FOLDER = data.RAW.parent / "service"  # tickets and the request log
KEEP_DAYS = 30  # the log contains texts of customers, so delete old files

REQUESTS = Counter("support_requests", "Finished requests", ["outcome"])
SECONDS = Histogram("support_request_seconds", "Time from the request to the answer, with the queue",
                    buckets=(1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 128))
WAIT = Histogram("support_wait_seconds", "Time in the queue", buckets=(0.1, 1, 2, 4, 8, 16, 32, 64))
WAITING = Gauge("support_waiting", "Requests in the queue now")
RUNNING = Gauge("support_running", "Requests that the agent processes now")
PHASE = Summary("support_phase_seconds", "Time of each phase of the agent", ["phase"])
TOKENS = Counter("support_tokens", "Tokens of the language model", ["kind"])
COST = Counter("support_cost_usd", "Fees for a cloud model")
CONFIDENCE = Histogram("support_confidence", "Result of the self-check", buckets=[i / 10 for i in range(1, 11)])
FEEDBACK = Counter("support_feedback", "Replies to: did this help?", ["helpful"])
TICKETS = Counter("support_tickets", "Tickets that a customer confirmed")
READY = Gauge("support_ready", "1 if the model server and the database reply")

_log = logging.getLogger("support_assistant.requests")
_log.setLevel(logging.INFO)
_log.propagate = False


def open_log() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    handler = TimedRotatingFileHandler(FOLDER / "requests.jsonl", when="midnight", backupCount=KEEP_DAYS)
    handler.setFormatter(logging.Formatter("%(message)s"))
    _log.handlers = [handler]


def log(event: str, **fields) -> str:
    """Write one line without contact data, and return its id."""
    fields = {"id": uuid.uuid4().hex[:8], **fields}
    line = json.dumps({"time": datetime.now(UTC).isoformat(timespec="seconds"), "event": event, **fields}, ensure_ascii=False)
    _log.info(guard.hide_contacts(line))
    return fields["id"]


def outcome(out: dict) -> str:
    """Join the many ways to end into a few names."""
    if out["stop_reason"] in ("chat", "not supported"):
        return out["stop_reason"]
    if out["stop_reason"] not in ("stop", "end_turn"):
        return "limit"
    return "ticket" if out["ticket"] else "answered"


def record(question: str, image: bool, out: dict, wait: float) -> str:
    """Count one processed request and write it to the log. Return its id."""
    result = outcome(out)
    REQUESTS.labels(result).inc()
    SECONDS.observe(wait + out["seconds"])
    WAIT.observe(wait)
    for span in out["spans"]:
        PHASE.labels(span["name"]).observe(span["seconds"])
    TOKENS.labels("input").inc(out["input_tokens"])
    TOKENS.labels("output").inc(out["output_tokens"])
    COST.inc(out["cost_usd"])
    if out["confidence"] is not None:
        CONFIDENCE.observe(out["confidence"])
    return log("answer", outcome=result, question=question, image=image, wait=wait, **out)
