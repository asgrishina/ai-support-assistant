"""The tools of the agent: help search, live domain check, live Wix status and a support ticket.

The model never runs anything itself. It only writes the name of a tool and its arguments.
`run_tool` checks them and runs the tool. An error goes back to the model as text, so that it can try again.
"""

import re
from functools import partial

import httpx
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ApiException

from support_assistant import rag
from support_assistant.search import search


def _tool(name: str, description: str, **parameters: str) -> dict:
    return {"name": name, "description": description, "parameters": {
        "type": "object", "properties": {p: {"type": "string", "description": d} for p, d in parameters.items()},
        "required": list(parameters), "additionalProperties": False}}


TOOLS = [
    _tool("search_help", "Search the Wix help centre. Use it for every question about how to use Wix, and about "
          "plans, prices, refunds and rules.",
          query="A short search query in English. Name the Wix product and the task."),
    _tool("check_domain", "Look up the live DNS records of a domain and tell if it points to Wix. Use it only when the "
          "customer writes the name of the domain and asks if it is connected or why the site does not open.",
          domain="The domain name, for example example.com"),
    _tool("check_wix_status", "Read the live Wix status page. Use it when a customer asks if Wix is down, "
          "or when several things stop working at the same time."),
    _tool("create_ticket", "Prepare a ticket for a human support agent. Use it when the customer asks for a person, "
          "or when only a person with access to the account can help.",
          summary="One or two sentences that describe the problem"),
]
DOMAIN = re.compile(r"(?=.{4,253}$)([a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,24}")
CHUNKS = 6  # more chunks find more correct articles than a second search with other words (report, section 4.3)
DNS_TYPES = {"A": 1, "NS": 2, "CNAME": 5}


def search_help(client: QdrantClient, query: str) -> dict:
    hits = search(client, rag.COLLECTION, query, rag.EMBED_MODEL, CHUNKS)
    return {"text": "\n\n".join(h["text"] for h in hits),
            "sources": [{"title": t, "url": u} for u, t in {h["url"]: h["title"] for h in hits}.items()]}


def lookup(name: str, kind: str) -> list[str]:
    """DNS records of one type, from the public DNS service of Google."""
    reply = httpx.get("https://dns.google/resolve", params={"name": name, "type": kind}, timeout=10).raise_for_status()
    return [a["data"].rstrip(".") for a in reply.json().get("Answer", []) if a["type"] == DNS_TYPES[kind]]


def check_domain(domain: str) -> dict:
    """The code decides if the domain points to Wix. The model only explains the result."""
    root = re.sub(r"^(https?://)?(www\.)?", "", domain.strip().lower()).rstrip("/")
    if not DOMAIN.fullmatch(root):
        return {"text": f"Error: {domain!r} is not a domain name. Ask the customer for the domain."}
    a, ns, cname = lookup(root, "A"), lookup(root, "NS"), lookup(f"www.{root}", "CNAME")
    if not (a or ns or cname):
        return {"text": f"{root} has no DNS records. The domain does not exist, or it is not registered or has expired."}
    on_wix = {root: any(x.startswith("185.230.63.") for x in a) or any(x.endswith(".wixdns.net") for x in ns),
              f"www.{root}": any(x.endswith(".wixdns.net") for x in cname + ns)}
    lines = [f"{name}: {'points to Wix' if ok else 'does NOT point to Wix'}." for name, ok in on_wix.items()]
    records = f"A records: {', '.join(a) or 'none'}. www CNAME: {', '.join(cname) or 'none'}. Name servers: {', '.join(ns) or 'none'}."
    return {"text": "\n".join([*lines, records])}


def check_wix_status() -> dict:
    page = httpx.get("https://status.wix.com/api/v2/summary.json", timeout=10).raise_for_status().json()
    bad = [f"{c['name']}: {c['status'].replace('_', ' ')}" for c in page["components"] if c["status"] != "operational"]
    incidents = [f"Incident: {i['name']} ({i['status']})" for i in page["incidents"]]
    return {"text": "\n".join([f"Wix status now: {page['status']['description']}.", *incidents, *bad[:10]]),
            "sources": [{"title": "Wix status page", "url": "https://status.wix.com"}]}


def create_ticket(summary: str) -> dict:
    """Only prepare the ticket. The service saves it after the customer agrees."""
    return {"text": "The ticket is ready. Tell the customer to confirm it.", "ticket": summary}


def run_tool(client: QdrantClient, name: str, arguments: dict) -> dict:
    """Return {"text", and sometimes "sources" or "ticket"}."""
    spec = next((t for t in TOOLS if t["name"] == name), None)
    if spec is None:
        return {"text": f"Error: there is no tool {name!r}. Tools: {', '.join(t['name'] for t in TOOLS)}."}
    arguments = {k: arguments[k] for k in spec["parameters"]["required"] if isinstance(arguments.get(k), str) and arguments[k].strip()}
    if missing := set(spec["parameters"]["required"]) - set(arguments):
        return {"text": f"Error: {name} needs the text argument {missing.pop()!r}."}
    functions = {"search_help": partial(search_help, client), "check_domain": check_domain,
                 "check_wix_status": check_wix_status, "create_ticket": create_ticket}
    try:
        return functions[name](**arguments)
    except (httpx.HTTPError, ApiException):
        return {"text": f"Error: {name} is not available now."}
