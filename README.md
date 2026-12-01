# Input to AI: a document Q&A app on open-source and closed-source LLMs

A Streamlit web app that answers a question, optionally using an uploaded document (plain text, PDF, Word .docx, or HTML) as context. A second task, **Abbreviation index**, lists every abbreviation a document defines, in the form `WDC: weighted degree centrality`.

| App | Model | Question |
|---|---|---|
| `app.py` | Open source: **qwen2.5:14b** via Ollama when it runs locally, otherwise OpenAI's open-source **gpt-oss-20b** (Apache 2.0) through Groq's free API (used for the public deployment) | Q1–Q3 |
| `app_gemini.py` | Closed source: a **Google Gemini Flash** model through the free Gemini API tier. Set `GEMINI_MODEL` to pick one; otherwise the app tries current free-tier models in turn (`gemini-3.5-flash-lite` first) | Q4 |

## Where to look

- `Project2_walkthrough.ipynb`: runs the code on the assignment's inputs with saved outputs: Q1 questions, the Q2 abbreviation indexes with an accuracy check, and the Q4 Gemini version.
- `app.py` / `app_gemini.py` and `llmapp/`: the web app's source.
- `outputs/`: the three abbreviation indexes in the assignment's format.

## Run locally

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
ollama pull qwen2.5:14b                      # open-source model, ~9 GB
.venv/bin/streamlit run app.py               # Q1: http://localhost:8501

cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then add GEMINI_API_KEY
.venv/bin/streamlit run app_gemini.py        # Q4
```

Settings are read from environment variables or `.streamlit/secrets.toml`: `LLM_BACKEND` (`auto`, `ollama`), `OLLAMA_MODEL`, `OLLAMA_HOST`, `GROQ_API_KEY`, `GROQ_MODEL`, `GEMINI_API_KEY`, `GEMINI_MODEL`.

## Build abbreviation indexes from the command line

```bash
.venv/bin/python -m llmapp.cli articles/Article1.pdf articles/Article2.pdf articles/Article3.pdf --out outputs
.venv/bin/python -m llmapp.cli articles/*.pdf --backend gemini --out outputs/gemini
```

Each run writes `<name>_abbreviations.txt` (the index) and `<name>_abbreviations.json` (with positions and timing).

## Tests

```bash
.venv/bin/python -m pytest            # all tests (no network or model needed)
.venv/bin/python -m pytest tests/test_abbreviations.py -k evidence
```

## How it works

- `llmapp/documents.py` extracts text from each file type and repairs PDF artifacts (ligatures, words hyphenated across lines).
- `llmapp/qa.py` builds the prompt. Short documents go in whole; long ones are split into chunks and the chunks that best match the question's keywords are sent, within each model's context budget.
- `llmapp/abbreviations.py` drops the reference list, chunks the article, and asks the LLM for the abbreviations each chunk defines, passing regex-found parenthesized candidates as hints. The model must quote its evidence; answers whose quote isn't in the text, or whose full term isn't next to the abbreviation, are discarded. Duplicates are merged and the list is sorted.
- `llmapp/backends.py` holds the three model backends (Ollama, Groq, Gemini) behind one `chat()` call, so the two apps share all other code.

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub (the course PDFs and assignment are excluded by `.gitignore`).
2. On share.streamlit.io, create an app from the repo with main file `app.py` and Python 3.12.
3. Under **Advanced settings → Secrets**, add `GROQ_API_KEY = "..."`. Ollama isn't available in the cloud, so the app uses Groq automatically.
