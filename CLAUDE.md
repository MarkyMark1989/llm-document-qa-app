# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Coursework, "Project 2: Build Your Own Web-Based LLM App" (spec in `Project 2.docx`; read it with `textutil -convert txt -stdout "Project 2.docx"`). A Streamlit app answers a question using an optional uploaded document (txt, PDF, .docx, HTML) as context, and can build an abbreviation index of a document. `app.py` covers Q1–Q3 with an open-source LLM; `app_gemini.py` is the Q4 version on a closed-source LLM (Gemini). The report and screenshots live in `report/`, and the case-study inputs are in `articles/` (from `articles.zip`).

## Commands

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt pytest
.venv/bin/streamlit run app.py                 # open-source app (needs `ollama serve` + qwen2.5:14b, or GROQ_API_KEY)
.venv/bin/streamlit run app_gemini.py          # Q4 app (needs GEMINI_API_KEY)
.venv/bin/python -m pytest                     # unit tests; no network or model needed
.venv/bin/python -m pytest tests/test_abbreviations.py::test_follow_up_pass_recovers_skipped_acronym
.venv/bin/python -m llmapp.cli articles/*.pdf --out outputs          # Q2 indexes via the same pipeline as the UI
.venv/bin/python scripts/evaluate_index.py outputs                   # score against scripts/reference_abbreviations.json
# Project2_walkthrough.ipynb (kernel "project2") is the grader-facing run of Q1/Q2/Q4; re-execute it after pipeline changes
.venv/bin/python scripts/screenshot.py --out shot.png --index --file articles/Article1.pdf   # needs a running app
```

Settings come from env vars or `.streamlit/secrets.toml` (template: `.streamlit/secrets.toml.example`): `LLM_BACKEND` (`auto`|`ollama`), `OLLAMA_MODEL`, `OLLAMA_HOST`, `GROQ_API_KEY`, `GROQ_MODEL`, `GEMINI_API_KEY`, `GEMINI_MODEL`.

## Architecture

- Both apps are thin: they pass a backend factory to `llmapp/ui.py:run_app`, which owns the whole UI (labels mirror the spec's sample: "Input to AI", "Enter your question:", "Upload attachment:", "AI Response:"). Change UI behavior there, not in the entry points.
- `llmapp/backends.py`: every model sits behind `Backend.chat(messages, json_mode, temperature)`. Each backend also carries `context_chars` (Q&A document budget) and `chunk_chars` (abbreviation chunk size), sized to the model: Ollama 36k/4k, Groq 14k/5k (free-tier token-per-minute limits), Gemini 400k/120k (whole article per call). `open_source_backend()` picks Ollama if it responds on localhost, otherwise Groq (`openai/gpt-oss-20b`; Groq retired `llama-3.1-8b-instant` in Aug 2026); that's how the same `app.py` runs locally and on Streamlit Cloud. Model IDs go stale fast: `gemini_backend()` without `GEMINI_MODEL` walks `GEMINI_FREE_TIER_MODELS`, moving on when a model returns 404 or a 429 with `limit: 0` (no free quota). Re-check both providers' deprecation pages before relying on a default.
- `llmapp/qa.py` + `llmapp/text.py`: a document that fits the budget is sent whole; otherwise it is chunked and the chunks are ranked by TF-IDF-style keyword overlap with the question (the first chunk is always kept).
- `llmapp/abbreviations.py` is the Q2 pipeline, and most of its rules exist because of specific failures seen on the three articles:
  - The reference list is stripped, and regex-found parenthesized candidates are passed to the LLM as hints.
  - The LLM must return an `evidence` quote. An entry survives only if the quote is in the chunk and contains the abbreviation plus most full-term words, or failing that, if the two sit within 120 characters of each other in the chunk.
  - A follow-up call re-asks about acronym-like candidates the model skipped (this recovered SIPO).
  - `is_plausible` rejects full terms over 8 words and pairs whose first letter doesn't start a word of the full term (UBID → a date range).
  - The written form from the evidence keeps subscripts (`CPTEj`), and plurals become singular (`PRIs` → `PRI`).
  When changing prompts or filters, rerun the CLI and `evaluate_index.py`. Recall and precision against the hand-built reference are the regression check, and unit tests use a `FakeBackend` with canned JSON.

## Deployment

Streamlit Community Cloud, main file `app.py`, secret `GROQ_API_KEY`. `.gitignore` keeps `articles/`, the zip, the assignment docx and `report/` out of the public repo, because the PDFs are copyrighted.
