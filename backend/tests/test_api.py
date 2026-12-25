import json

import httpx
import pytest
from conftest import FakeLLM
from fastapi.testclient import TestClient

from app.config import Settings
from app.llm import Gemini, LLMUnavailable
from app.main import create_app


@pytest.fixture
def client(settings):
    llm = FakeLLM({"status": "answered", "answer": "It is 3%.", "citations": [1]})
    with TestClient(create_app(settings, llm)) as client:
        yield client


def test_chat(client):
    body = client.post("/api/chat", json={"message": "Loan foreclosure charge?"}).json()
    assert body["status"] == "answered"
    assert {"document", "section", "page", "excerpt"} <= body["sources"][0].keys()


@pytest.mark.parametrize("message", ["", "   ", "x" * 501])
def test_bad_messages_are_rejected(client, message):
    assert client.post("/api/chat", json={"message": message}).status_code == 422


def test_health_and_documents(client):
    assert client.get("/api/health").json()["status"] == "ok"
    assert len(client.get("/api/documents").json()) == 6


def test_rate_limit(settings):
    limited = settings.model_copy(update={"requests_per_minute": 1})
    with TestClient(create_app(limited, FakeLLM())) as client:
        assert client.post("/api/chat", json={"message": "hello"}).status_code == 200
        assert client.post("/api/chat", json={"message": "hello"}).status_code == 429


def gemini(handler):
    settings = Settings(_env_file=None, gemini_api_key="test-key", gemini_models="first,second")
    return Gemini(settings, httpx.Client(transport=httpx.MockTransport(handler)))


def test_gemini_moves_to_the_next_model_when_rate_limited():
    def handler(request):
        assert request.headers["x-goog-api-key"] == "test-key"
        if "first" in request.url.path:
            return httpx.Response(429)
        text = json.dumps({"question": "ok"})
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": text}]}}]})

    assert gemini(handler).json("system", "prompt", {}) == {"question": "ok"}


def test_gemini_tries_again_after_a_temporary_failure(monkeypatch):
    monkeypatch.setattr("app.llm.RETRY_AFTER", 0)
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) < 3:
            return httpx.Response(503)
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "{}"}]}}]})

    assert gemini(handler).json("system", "prompt", {}) == {}


def test_gemini_does_not_retry_a_rejected_key():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(403, json={"error": {"message": "API key not valid"}})

    with pytest.raises(LLMUnavailable, match="API key not valid"):
        gemini(handler).json("system", "prompt", {})
    assert len(calls) == 2


def test_gemini_reports_when_every_model_fails(monkeypatch):
    monkeypatch.setattr("app.llm.RETRY_AFTER", 0)
    with pytest.raises(LLMUnavailable, match="HTTP 503"):
        gemini(lambda request: httpx.Response(503)).json("system", "prompt", {})
