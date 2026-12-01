"""LLM backends. Each one takes chat messages and returns the model's reply as text.

- OllamaBackend: open-source model running locally (default qwen2.5:14b).
- GroqBackend: open-source model (gpt-oss-20b) through Groq's free hosted API, used for the public deployment.
- GeminiBackend: Google's closed-source Gemini through its free API tier (Question 4).
"""

import os
import time
from dataclasses import dataclass, field

import requests


class LLMError(RuntimeError):
    pass


class LLMHTTPError(LLMError):
    """An error response from a model API, with the status code and body kept for callers to inspect."""

    def __init__(self, service: str, status: int, body: str):
        super().__init__(f"{service} returned HTTP {status}: {body[:300]}")
        self.status = status
        self.body = body


def _no_free_quota(status: int, body: str) -> bool:
    """Google answers 429 with 'limit: 0' when a model has no free-tier quota; retrying can't help."""
    return status == 429 and "limit: 0" in body


def get_setting(name: str, default: str | None = None) -> str | None:
    """Read a setting from the environment, then from Streamlit secrets if running under Streamlit."""
    value = os.environ.get(name)
    if value:
        return value
    try:
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return default


@dataclass
class Backend:
    model: str
    # How much document text (in characters) fits in one Q&A prompt.
    context_chars: int = 12000
    # Chunk size (characters) for the abbreviation index pipeline.
    chunk_chars: int = 4000
    label: str = field(default="", init=False)

    def chat(self, messages: list[dict], json_mode: bool = False, temperature: float = 0.2) -> str:
        raise NotImplementedError


def _post_with_retry(url: str, *, headers: dict, payload: dict, timeout: int, service: str) -> dict:
    """POST JSON, retrying on rate limits (429) and temporary server errors."""
    delay = 5.0
    for attempt in range(6):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=timeout)
        except requests.ConnectionError as exc:
            raise LLMError(f"Couldn't reach {service}. Check the network connection.") from exc
        except requests.Timeout as exc:
            raise LLMError(f"{service} took longer than {timeout} seconds to answer.") from exc
        if response.status_code in (429, 500, 502, 503) and attempt < 5 and not _no_free_quota(
            response.status_code, response.text
        ):
            retry_after = response.headers.get("retry-after")
            try:
                wait = float(retry_after) if retry_after else delay
            except ValueError:
                wait = delay
            time.sleep(min(wait, 60))
            delay *= 2
            continue
        if response.status_code >= 400:
            raise LLMHTTPError(service, response.status_code, response.text)
        return response.json()
    raise LLMError(f"{service} is still rate limiting after several retries. Try again in a minute.")


@dataclass
class OllamaBackend(Backend):
    host: str = "http://localhost:11434"
    num_ctx: int = 16384

    def __post_init__(self):
        self.label = f"{self.model} (open source, local via Ollama)"

    def chat(self, messages, json_mode=False, temperature=0.2):
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_ctx": self.num_ctx},
        }
        if json_mode:
            payload["format"] = "json"
        try:
            response = requests.post(f"{self.host}/api/chat", json=payload, timeout=900)
        except requests.Timeout as exc:
            raise LLMError("Ollama took longer than 15 minutes to answer. Try a shorter document.") from exc
        except requests.ConnectionError as exc:
            raise LLMError(
                f"Couldn't reach Ollama at {self.host}. Start it with `ollama serve`, "
                f"then make sure the model is pulled: `ollama pull {self.model}`."
            ) from exc
        if response.status_code >= 400:
            raise LLMError(f"Ollama returned HTTP {response.status_code}: {response.text[:300]}")
        return response.json()["message"]["content"]

    def is_available(self) -> bool:
        try:
            return requests.get(f"{self.host}/api/version", timeout=2).ok
        except requests.RequestException:
            return False


@dataclass
class GroqBackend(Backend):
    api_key: str = ""

    def __post_init__(self):
        self.label = f"{self.model} (open source, hosted by Groq)"

    def chat(self, messages, json_mode=False, temperature=0.2):
        payload = {"model": self.model, "messages": messages, "temperature": temperature}
        if self.model.startswith("openai/gpt-oss"):
            # gpt-oss reasons before answering; low effort keeps within the free tier's tokens per minute.
            payload["reasoning_effort"] = "low"
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        try:
            data = self._post(payload)
        except LLMHTTPError as exc:
            # Groq answers 400 json_validate_failed when the model's output isn't valid JSON.
            # Ask again without JSON mode; parse_llm_json copes with stray text around the JSON.
            if not json_mode or "json_validate_failed" not in exc.body:
                raise
            payload.pop("response_format")
            data = self._post(payload)
        return data["choices"][0]["message"]["content"]

    def _post(self, payload: dict) -> dict:
        return _post_with_retry(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            payload=payload,
            timeout=120,
            service="Groq",
        )


# Google retires Gemini models often (gemini-2.5-flash is closed to new users as of 1 Dec 2026), and the
# free tier's larger Flash models are often overloaded (HTTP 503). Without GEMINI_MODEL set, try these in
# order and keep the first that answers. Checked on 1 Dec 2026: both Flash-Lite models answered.
GEMINI_FREE_TIER_MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.6-flash"]


@dataclass
class GeminiBackend(Backend):
    api_key: str = ""
    fallbacks: list[str] = field(default_factory=list)

    def __post_init__(self):
        self._set_label()

    def _set_label(self):
        self.label = f"{self.model} (closed source, Google Gemini API)"

    def chat(self, messages, json_mode=False, temperature=0.2):
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        contents = [
            {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
            for m in messages
            if m["role"] != "system"
        ]
        payload = {"contents": contents, "generationConfig": {"temperature": temperature}}
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        if json_mode:
            payload["generationConfig"]["responseMimeType"] = "application/json"
        while True:
            try:
                data = _post_with_retry(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
                    headers={"x-goog-api-key": self.api_key},
                    payload=payload,
                    timeout=300,
                    service="Gemini",
                )
                break
            except LLMHTTPError as exc:
                # 404: model retired or closed to new users. 429 with limit 0: no free quota for this
                # model. 503 after all retries: the model is overloaded. Try the next model instead.
                if self.fallbacks and (exc.status in (404, 503) or _no_free_quota(exc.status, exc.body)):
                    self.model = self.fallbacks.pop(0)
                    self._set_label()
                    continue
                raise
        try:
            parts = data["candidates"][0]["content"]["parts"]
        except (KeyError, IndexError, TypeError) as exc:
            candidates = data.get("candidates") or [{}]
            reason = data.get("promptFeedback") or candidates[0].get("finishReason") or "unknown"
            raise LLMError(f"Gemini returned no text (reason: {reason}).") from exc
        return "".join(p.get("text", "") for p in parts if not p.get("thought"))


def open_source_backend() -> Backend:
    """Ollama when it's running locally (or LLM_BACKEND=ollama); otherwise Groq. Raises LLMError if neither is set up."""
    choice = (get_setting("LLM_BACKEND", "auto") or "auto").lower()
    ollama = OllamaBackend(
        model=get_setting("OLLAMA_MODEL", "qwen2.5:14b"),
        host=get_setting("OLLAMA_HOST", "http://localhost:11434"),
        context_chars=36000,
        chunk_chars=4000,
    )
    if choice == "ollama" or (choice == "auto" and ollama.is_available()):
        return ollama
    api_key = get_setting("GROQ_API_KEY")
    if not api_key:
        raise LLMError(
            "No open-source model is available. Start Ollama locally, or set GROQ_API_KEY "
            "(free at console.groq.com) in the environment or in .streamlit/secrets.toml."
        )
    # Groq's free tier allows only a few thousand tokens per minute, so keep prompts small.
    # openai/gpt-oss-20b is open source (Apache 2.0); Groq retired llama-3.1-8b-instant in Aug 2026.
    return GroqBackend(
        model=get_setting("GROQ_MODEL", "openai/gpt-oss-20b"),
        api_key=api_key,
        context_chars=14000,
        chunk_chars=5000,
    )


def gemini_backend() -> Backend:
    api_key = get_setting("GEMINI_API_KEY") or get_setting("GOOGLE_API_KEY")
    if not api_key:
        raise LLMError(
            "Set GEMINI_API_KEY (free at aistudio.google.com/apikey) in the environment "
            "or in .streamlit/secrets.toml."
        )
    # Gemini's context window holds a whole article, so the abbreviation index runs in one or two calls.
    chosen = get_setting("GEMINI_MODEL")
    candidates = [chosen] if chosen else list(GEMINI_FREE_TIER_MODELS)
    return GeminiBackend(
        model=candidates[0],
        fallbacks=candidates[1:],
        api_key=api_key,
        context_chars=400000,
        chunk_chars=120000,
    )
