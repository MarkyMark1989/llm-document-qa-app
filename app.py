"""Questions 1-3: web app that answers questions about an uploaded document with an open-source LLM.

Runs qwen2.5:14b through Ollama when Ollama is running locally; otherwise (e.g. on Streamlit
Community Cloud) it uses OpenAI's open-source gpt-oss-20b through Groq's free API. Run with: streamlit run app.py
"""

from llmapp.backends import open_source_backend
from llmapp.ui import run_app

run_app(open_source_backend)
