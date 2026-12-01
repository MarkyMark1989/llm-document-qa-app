"""Question 4: the same app redeveloped on a closed-source LLM, Google Gemini (free API tier).

Needs GEMINI_API_KEY. Run with: streamlit run app_gemini.py
"""

from llmapp.backends import gemini_backend
from llmapp.ui import run_app

run_app(gemini_backend, page_title="Input to AI (Gemini)")
