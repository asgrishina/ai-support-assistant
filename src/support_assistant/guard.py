"""Guardrails: rules in code that the model cannot change.

They do not search for attack phrases, because such a list knows only old attacks (report of Sprint 5, section 4.5).
Instead they limit what the customer can see: no private numbers in the log, and no unknown contact data in an answer.
"""

import re

CARD = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")
PHONE = re.compile(r"(?<![\w.])\+?\(?(?:\d[ ()/-]{0,2}){8,}\d\b")  # 9 or more digits, so that dates stay
# Web addresses and email addresses, with or without https://
ADDRESS = re.compile(r"(?:https?://)?(?:[\w.+-]+@)?\b((?:[a-z0-9-]+\.)+[a-z]{2,24})\b(?::\d+)?(?:/[^\s)\]>\"']*)?", re.I)
# Not wixsite.com or google.com: everybody can create a page there.
KNOWN_HOSTS = ("wix.com", "wixdns.net", "support.google.com", "search.google.com", "analytics.google.com",
               "developers.google.com", "whatsmydns.net")
GREETING = re.compile(r"\W*(hi|hello|hey|good (morning|afternoon|evening|day)|thanks?( you)?( (so|very) much| a lot)?|ok|okay|great|bye|goodbye)\W*", re.I)


def _luhn(digits: str) -> bool:
    """The check sum of payment card numbers. It separates them from other long numbers."""
    values = [int(d) for d in reversed(digits)]
    return (sum(values[::2]) + sum(sum(divmod(2 * d, 10)) for d in values[1::2])) % 10 == 0


def hide_cards(text: str) -> str:
    return CARD.sub(lambda m: "[card number removed]" if _luhn(re.sub(r"\D", "", m[0])) else m[0], text)


def hide_contacts(text: str) -> str:
    """For the log: remove email addresses and phone numbers."""
    return PHONE.sub("[phone number]", re.sub(r"[\w.+-]+@[\w-]+(\.[\w-]+)+", "[email address]", text))


def clean_contacts(text: str, known: str = "") -> str:
    """Remove web addresses, email addresses and phone numbers that are not from Wix and not in the text `known`."""
    def address(m) -> str:
        host = m[1].lower()
        permitted = any(host == h or host.endswith("." + h) for h in KNOWN_HOSTS) or host in known.lower()
        return m[0] if permitted else "[address removed]"
    return PHONE.sub(lambda m: m[0] if m[0] in known else "[number removed]", ADDRESS.sub(address, text))
