"""Clean the articles and cut them into chunks."""

import re


def clean(text: str) -> str:
    """Normalise spaces and separate sentences that the HTML export glued together ("end.Next")."""
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    text = re.sub(r"(?<=[a-z0-9)\"”’][.:!?])(?=[A-Z][a-z])", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\s*\n\s*", "\n", text).strip()


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Join whole sentences into chunks of at most `size` words. Repeat up to `overlap` words."""
    sentences = []
    for sentence in re.split(r"(?<=[.!?:])\s+|\n", text):
        words = sentence.split()
        sentences += [words[i:i + size] for i in range(0, len(words), size)]
    chunks, current = [], []
    for sentence in sentences:
        if current and sum(map(len, current)) + len(sentence) > size:
            chunks.append(current)
            tail = []
            while current and sum(map(len, tail)) + len(current[-1]) <= overlap:
                tail.insert(0, current[-1])
                current = current[:-1]
            current = tail if sum(map(len, tail)) + len(sentence) <= size else []
        current = current + [sentence]
    if current:
        chunks.append(current)
    return [" ".join(" ".join(s) for s in chunk) for chunk in chunks]


def chunk_article(article: dict, size: int = 160, overlap: int = 30) -> list[dict]:
    """Return the chunks of one article. Each chunk starts with the article title."""
    title, _, body = clean(article["contents"]).partition("\n")
    return [{"article_id": article["id"], "url": article["url"], "title": title,
             "type": article["article_type"], "text": f"{title}\n{part}".strip()}
            for part in split_text(body, size, overlap) or [""]]
