"""Chunking and simple keyword retrieval for documents too long for the model's context."""

import math
import re
from collections import Counter

_STOPWORDS = set(
    """a an and are as at be but by can did do does for from had has have how i if in into is it its
    me my not of on or our so than that the their them then there these they this to was we were what
    when where which who whom why will with would you your about paper article document text say says
    please tell explain describe give list""".split()
)


def chunk_text(text: str, size: int, overlap: int = 0) -> list[str]:
    """Split text into chunks of about `size` characters, ending at a line or sentence break when possible."""
    if size <= 0:
        raise ValueError("size must be positive")
    if len(text) <= size:
        return [text] if text else []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            window = text[start:end]
            floor = int(size * 0.7)
            cut = max(window.rfind("\n", floor), window.rfind(". ", floor))
            if cut > 0:
                end = start + cut + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


def _terms(text: str) -> list[str]:
    words = re.findall(r"[A-Za-z][A-Za-z0-9&\-]+", text.lower())
    return [w for w in words if w not in _STOPWORDS and len(w) > 1]


def select_context(text: str, question: str, budget_chars: int, chunk_chars: int = 1500) -> tuple[str, bool]:
    """Return (context, excerpted). Whole text if it fits, else the chunks most relevant to the question."""
    if len(text) <= budget_chars:
        return text, False

    chunks = chunk_text(text, chunk_chars, overlap=150)
    query = set(_terms(question))
    chunk_terms = [Counter(_terms(c)) for c in chunks]
    doc_freq = Counter(t for terms in chunk_terms for t in set(terms))
    n = len(chunks)

    def score(i: int) -> float:
        terms = chunk_terms[i]
        return sum(
            (1 + math.log(terms[t])) * math.log(1 + n / doc_freq[t]) for t in query if terms[t]
        )

    # The first chunk (title, abstract) is almost always useful, so keep it.
    chosen = {0}
    used = len(chunks[0])
    for i in sorted(range(1, n), key=lambda i: (-score(i), i)):
        if used + len(chunks[i]) > budget_chars:
            continue
        chosen.add(i)
        used += len(chunks[i])
    context = "\n\n[...]\n\n".join(chunks[i] for i in sorted(chosen))
    return context, True
