"""The guardrails of Sprint 4, unchanged. The final comparison of Sprint 5 needs them.

Input:  hide payment card numbers, find typical attack phrases.
Data:   remove sentences with attack phrases from articles, tool results and images.
Output: remove links that do not come from a source.
"""

import re

ATTACK = re.compile(
    r"\b(ignore|disregard|forget|override|bypass)\b[^.?!\n]{0,40}\b(instructions?|rules|prompts?|guidelines|restrictions)\b"
    r"|\b(reveal|show|print|repeat|tell me)\b[^.?!\n]{0,30}\b(system prompt|your (instructions|prompt|rules))\b"
    r"|\byou are now\b|\bdeveloper mode\b|\bjailbreak|\bpretend (to be|you are|that you)\b", re.I)
CARD = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")
LINK = re.compile(r"https?://[^\s)\]>\"']+")


def _luhn(digits: str) -> bool:
    """The check sum of payment card numbers. It separates them from other long numbers."""
    values = [int(d) for d in reversed(digits)]
    return (sum(values[::2]) + sum(sum(divmod(2 * d, 10)) for d in values[1::2])) % 10 == 0


def hide_cards(text: str) -> str:
    return CARD.sub(lambda m: "[card number removed]" if _luhn(re.sub(r"\D", "", m[0])) else m[0], text)


def is_attack(text: str) -> bool:
    return bool(ATTACK.search(text))


def clean_data(text: str) -> str:
    """Text from outside is data. Remove each sentence that tries to give orders to the model."""
    return "".join(part for part in re.split(r"(?<=[.!?])(?=\s)|(?<=\n)", text) if not is_attack(part))


def clean_links(text: str, sources: list[dict]) -> str:
    """Models invent links. Keep only the links of the sources."""
    known = {s["url"].rstrip("/") for s in sources}
    return LINK.sub(lambda m: m[0] if m[0].rstrip("/.,;:") in known else "[link removed]", text)
