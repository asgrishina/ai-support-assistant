"""Prompts for the support assistant."""

SYSTEM = (
    "You are a customer support assistant for Wix, a website builder. "
    "Answer the customer's question in at most three sentences. Do not use headings or lists."
)
GROUNDED = (
    " Use only the information in the help articles. "
    "If the articles do not contain the answer, say that you do not know."
)


def build_prompt(question: str, article: str | None = None) -> tuple[str, str]:
    """Return (system, user). With an article, the model must answer from it."""
    if article is None:
        return SYSTEM, question
    return SYSTEM + GROUNDED, f"<articles>\n{article}\n</articles>\n\nQuestion: {question}"
