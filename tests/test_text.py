from llmapp.qa import build_messages
from llmapp.text import chunk_text, select_context


def test_chunk_text_covers_everything():
    text = "\n".join(f"Sentence number {i} is here." for i in range(300))
    chunks = chunk_text(text, 500, overlap=50)
    assert all(len(c) <= 500 for c in chunks)
    assert chunks[0].startswith("Sentence number 0")
    assert chunks[-1].endswith("Sentence number 299 is here.")


def test_chunk_text_short_and_empty():
    assert chunk_text("short", 100) == ["short"]
    assert chunk_text("", 100) == []


def test_select_context_returns_whole_text_when_it_fits():
    assert select_context("small document", "anything", 1000) == ("small document", False)


def test_select_context_picks_relevant_chunks():
    filler = "Nothing to see in this paragraph about weather and gardens. " * 30
    target = "The arbitrage between Palm and 3Com was limited by short-sale constraints. "
    text = "Title and abstract.\n\n" + filler + "\n\n" + target * 3 + "\n\n" + filler * 3
    context, excerpted = select_context(text, "Why was arbitrage between Palm and 3Com limited?", 2500, chunk_chars=600)
    assert excerpted
    assert "short-sale constraints" in context
    assert context.startswith("Title and abstract.")
    assert len(context) <= 2500 + 100


def test_build_messages_without_document():
    messages, excerpted = build_messages("Who are you?", None, 1000)
    assert not excerpted
    assert "no document provided" in messages[1]["content"]
