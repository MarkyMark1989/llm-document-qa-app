"""Streamlit interface shared by the open-source app (app.py) and the Gemini app (app_gemini.py)."""

import hashlib
import time
from typing import Callable

import streamlit as st

from .abbreviations import build_index, format_index, sort_index
from .backends import Backend, LLMError
from .documents import SUPPORTED_TYPES, UnsupportedFileType, extract_text
from .qa import answer

ASK = "Ask a question"
INDEX = "Abbreviation index"


@st.cache_data(show_spinner=False)
def _read_upload(data: bytes, name: str) -> str:
    return extract_text(data, name)


def run_app(make_backend: Callable[[], Backend], page_title: str = "Input to AI") -> None:
    st.set_page_config(page_title=page_title, page_icon="💬")

    try:
        backend = make_backend()
    except LLMError as exc:
        backend = None
        setup_error = str(exc)
    else:
        setup_error = None

    with st.sidebar:
        mode = st.radio("Task", [ASK, INDEX], help="Abbreviation index lists every abbreviation the document defines.")
        order = "alphabetical"
        if mode == INDEX:
            order_label = st.radio("Sort the index", ["Alphabetically", "In order of appearance"])
            order = "alphabetical" if order_label == "Alphabetically" else "appearance"
        st.divider()
        st.caption(f"Model: {backend.label}" if backend else "Model: not configured")

    st.title("Input to AI")
    if setup_error:
        st.error(setup_error)

    question = st.text_input("Enter your question:") if mode == ASK else ""
    upload = st.file_uploader("Upload attachment:", type=SUPPORTED_TYPES + ["doc"])
    label = "Submit" if mode == ASK else "Generate abbreviation index"
    submitted = st.button(label, type="primary", disabled=backend is None)

    upload_key = (upload.name, hashlib.sha1(upload.getvalue()).hexdigest()) if upload is not None else None
    request_key = (mode, upload_key, question.strip() if mode == ASK else None)
    if submitted:
        result = _run(mode, question, upload, backend)
        if result is not None:
            st.session_state["result"] = {"key": request_key, **result}

    # Results live in session state so they survive reruns (downloading, changing the sort order).
    result = st.session_state.get("result")
    if result and result["key"] == request_key:
        _show(result, order, upload)


def _run(mode: str, question: str, upload, backend: Backend) -> dict | None:
    """Do the work for one submit. Shows problems in the page and returns None if there is no result."""
    document = None
    if upload is not None:
        try:
            document = _read_upload(upload.getvalue(), upload.name)
        except UnsupportedFileType as exc:
            st.error(str(exc))
            return None
        except Exception as exc:  # corrupt or encrypted files
            st.error(f"Couldn't read {upload.name}: {exc}")
            return None
        if not document.strip():
            st.warning(
                f"No text could be extracted from {upload.name}. "
                "If it's a scanned PDF, it needs OCR before it can be used."
            )
            document = None

    if mode == ASK:
        if not question.strip():
            st.warning("Type a question first.")
            return None
        with st.spinner("Thinking..."):
            try:
                reply, excerpted = answer(question.strip(), document, backend)
            except LLMError as exc:
                st.error(str(exc))
                return None
        return {"reply": reply, "excerpted": excerpted}

    if document is None:
        st.warning("Upload a document to build its abbreviation index.")
        return None

    bar = st.progress(0.0, text="Reading the document...")

    def progress(done: int, total: int) -> None:
        bar.progress(done / total if total else 1.0, text=f"Scanning part {min(done + 1, total)} of {total}...")

    started = time.time()
    try:
        items = build_index(document, backend, progress=progress)
    except LLMError as exc:
        st.error(str(exc))
        return None
    finally:
        bar.empty()
    return {"items": items, "seconds": time.time() - started}


def _show(result: dict, order: str, upload) -> None:
    st.header("AI Response:")
    if "reply" in result:
        st.markdown(result["reply"])
        if result["excerpted"]:
            st.caption("The document was too long to send in full, so the parts most relevant to the question were used.")
        return

    items = sort_index(result["items"], order)
    if not items:
        st.info("No abbreviations defined in the form “full term (abbreviation)” were found.")
        return
    st.markdown("\n".join(f"- **{a.abbreviation}**: {a.full_term}" for a in items))
    st.caption(f"{len(items)} abbreviations found in {result['seconds']:.0f} seconds.")
    stem = upload.name.rsplit(".", 1)[0]
    st.download_button(
        "Download index (.txt)",
        format_index(items) + "\n",
        file_name=f"{stem}_abbreviations.txt",
        mime="text/plain",
        on_click="ignore",
    )
