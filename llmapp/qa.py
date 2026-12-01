"""Question answering over an optional uploaded document (Question 1)."""

from .backends import Backend
from .text import select_context

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions. When the user provides a document, "
    "use it as the main source for your answer and quote or point to the relevant parts. If the "
    "document doesn't contain the answer, say so plainly before adding anything from general "
    "knowledge, and keep the two apart. If no document is provided, answer the question directly."
)


def build_messages(question: str, document: str | None, budget_chars: int) -> tuple[list[dict], bool]:
    """Return (messages, excerpted). `excerpted` is True when only parts of a long document were sent."""
    if not document:
        user = f"Context: (no document provided)\n\nQuestion: {question}"
        return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}], False

    context, excerpted = select_context(document, question, budget_chars)
    note = (
        "The document is long, so only the excerpts most relevant to the question are included below."
        if excerpted
        else "The full document is included below."
    )
    user = f"{note}\n\n<document>\n{context}\n</document>\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}], excerpted


def answer(question: str, document: str | None, backend: Backend) -> tuple[str, bool]:
    messages, excerpted = build_messages(question, document, backend.context_chars)
    return backend.chat(messages).strip(), excerpted
