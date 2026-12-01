import pytest

from llmapp import backends
from llmapp.backends import GeminiBackend, GroqBackend, LLMError, OllamaBackend


class FakeResponse:
    def __init__(self, status, payload=None, headers=None, text=""):
        self.status_code = status
        self._payload = payload or {}
        self.headers = headers or {}
        self.text = text
        self.ok = status < 400

    def json(self):
        return self._payload


def test_ollama_payload(monkeypatch):
    seen = {}

    def fake_post(url, json, timeout):
        seen.update(url=url, body=json)
        return FakeResponse(200, {"message": {"content": "hi"}})

    monkeypatch.setattr(backends.requests, "post", fake_post)
    reply = OllamaBackend(model="qwen2.5:14b").chat([{"role": "user", "content": "x"}], json_mode=True)
    assert reply == "hi"
    assert seen["url"].endswith("/api/chat")
    assert seen["body"]["format"] == "json"
    assert seen["body"]["options"]["num_ctx"] == 16384


def test_groq_retries_on_rate_limit(monkeypatch):
    responses = [
        FakeResponse(429, headers={"retry-after": "0"}),
        FakeResponse(200, {"choices": [{"message": {"content": "ok"}}]}),
    ]
    monkeypatch.setattr(backends.requests, "post", lambda *a, **k: responses.pop(0))
    monkeypatch.setattr(backends.time, "sleep", lambda s: None)
    assert GroqBackend(model="m", api_key="k").chat([{"role": "user", "content": "x"}]) == "ok"


def test_gemini_maps_roles_and_system(monkeypatch):
    seen = {}

    def fake_post(url, headers, json, timeout):
        seen.update(url=url, headers=headers, body=json)
        return FakeResponse(200, {"candidates": [{"content": {"parts": [{"text": "answer"}]}}]})

    monkeypatch.setattr(backends.requests, "post", fake_post)
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]
    reply = GeminiBackend(model="gemini-2.5-flash", api_key="k").chat(messages, json_mode=True)
    assert reply == "answer"
    assert "gemini-2.5-flash:generateContent" in seen["url"]
    assert seen["headers"]["x-goog-api-key"] == "k"
    assert seen["body"]["systemInstruction"]["parts"][0]["text"] == "sys"
    assert seen["body"]["contents"] == [{"role": "user", "parts": [{"text": "q"}]}]
    assert seen["body"]["generationConfig"]["responseMimeType"] == "application/json"


def test_http_error_raises(monkeypatch):
    monkeypatch.setattr(backends.requests, "post", lambda *a, **k: FakeResponse(401, text="bad key"))
    with pytest.raises(LLMError, match="401"):
        GroqBackend(model="m", api_key="k").chat([{"role": "user", "content": "x"}])


def test_open_source_backend_falls_back_to_groq(monkeypatch):
    monkeypatch.setenv("LLM_BACKEND", "auto")
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setattr(OllamaBackend, "is_available", lambda self: False)
    assert isinstance(backends.open_source_backend(), GroqBackend)


def test_missing_keys_give_clear_errors(monkeypatch):
    for name in ("GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(backends, "get_setting", lambda name, default=None: default)
    monkeypatch.setattr(OllamaBackend, "is_available", lambda self: False)
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        backends.open_source_backend()
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        backends.gemini_backend()


def test_groq_retries_without_json_mode_when_output_is_not_json(monkeypatch):
    bodies = []

    def fake_post(url, headers, json, timeout):
        bodies.append(dict(json))
        if "response_format" in json:
            return FakeResponse(400, text='{"error":{"code":"json_validate_failed"}}')
        return FakeResponse(200, {"choices": [{"message": {"content": 'Here: {"abbreviations": []}'}}]})

    monkeypatch.setattr(backends.requests, "post", fake_post)
    reply = GroqBackend(model="m", api_key="k").chat([{"role": "user", "content": "JSON please"}], json_mode=True)
    assert "abbreviations" in reply
    assert "response_format" in bodies[0] and "response_format" not in bodies[1]


def test_gemini_empty_candidates_is_a_clean_error(monkeypatch):
    monkeypatch.setattr(backends.requests, "post", lambda *a, **k: FakeResponse(200, {"candidates": []}))
    with pytest.raises(LLMError, match="no text"):
        GeminiBackend(model="g", api_key="k").chat([{"role": "user", "content": "x"}])


def test_ollama_timeout_is_a_clean_error(monkeypatch):
    def slow(*a, **k):
        raise backends.requests.ReadTimeout()

    monkeypatch.setattr(backends.requests, "post", slow)
    with pytest.raises(LLMError, match="longer than"):
        OllamaBackend(model="m").chat([{"role": "user", "content": "x"}])


def test_gemini_falls_back_when_model_is_retired_or_has_no_free_quota(monkeypatch):
    urls = []

    def fake_post(url, headers, json, timeout):
        urls.append(url)
        if "model-a" in url:
            return FakeResponse(404, text="models/model-a is not found")
        if "model-b" in url:
            return FakeResponse(429, text='{"error": {"message": "Quota exceeded ... limit: 0, model: model-b"}}')
        if "model-c" in url:
            return FakeResponse(503, text="high demand")
        return FakeResponse(200, {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})

    monkeypatch.setattr(backends.requests, "post", fake_post)
    monkeypatch.setattr(backends.time, "sleep", lambda s: (_ for _ in ()).throw(AssertionError("should not wait")))
    monkeypatch.setattr(backends.time, "sleep", lambda s: None)  # 503 is retried before falling back
    backend = GeminiBackend(model="model-a", fallbacks=["model-b", "model-c", "model-d"], api_key="k")
    assert backend.chat([{"role": "user", "content": "x"}]) == "ok"
    assert backend.model == "model-d" and "model-d" in backend.label
    assert urls[-1].endswith("model-d:generateContent")


def test_groq_gpt_oss_uses_low_reasoning_effort(monkeypatch):
    seen = {}

    def fake_post(url, headers, json, timeout):
        seen.update(json)
        return FakeResponse(200, {"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(backends.requests, "post", fake_post)
    GroqBackend(model="openai/gpt-oss-20b", api_key="k").chat([{"role": "user", "content": "x"}])
    assert seen["reasoning_effort"] == "low"
