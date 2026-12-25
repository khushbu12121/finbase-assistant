"""Small Gemini REST client that returns validated JSON."""
import json
import logging
import time

import httpx

from .config import Settings

log = logging.getLogger("finbase.llm")

TEMPORARY = {429, 500, 502, 503, 504}
RETRY_AFTER = 2.0  # seconds


class LLMUnavailable(Exception):
    """No model could answer: missing key, quota used up, or network trouble."""


def error_message(response: httpx.Response) -> str:
    try:
        return str(response.json()["error"]["message"]).split("\n")[0][:200]
    except (KeyError, TypeError, ValueError):
        return ""


class Gemini:
    def __init__(self, settings: Settings, client: httpx.Client | None = None):
        self.key = settings.gemini_api_key
        self.models = [m.strip() for m in settings.gemini_models.split(",") if m.strip()]
        self.base_url = settings.gemini_base_url.rstrip("/")
        self.client = client or httpx.Client(
            timeout=40, limits=httpx.Limits(keepalive_expiry=120)  # avoids a new TLS handshake
        )

    @property
    def available(self) -> bool:
        return bool(self.key)

    def json(self, system: str, prompt: str, schema: dict) -> dict:
        if not self.available:
            raise LLMUnavailable("GEMINI_API_KEY is not set")
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseSchema": schema,
                "maxOutputTokens": 4096,
            },
        }
        reasons, temporary = [], False
        for attempt, model in enumerate(self.models * 2):
            if attempt == len(self.models):  # every model failed once
                if not temporary:
                    break
                time.sleep(RETRY_AFTER)
            started = time.perf_counter()
            try:
                response = self.client.post(
                    f"{self.base_url}/models/{model}:generateContent",
                    headers={"x-goog-api-key": self.key},  # header, so it never lands in URL logs
                    json=body,
                )
                response.raise_for_status()
                data = response.json()
                parts = data["candidates"][0]["content"]["parts"]
                result = json.loads("".join(p.get("text", "") for p in parts if not p.get("thought")))
            except httpx.HTTPStatusError as error:
                temporary = temporary or error.response.status_code in TEMPORARY
                reasons.append(f"{model}: HTTP {error.response.status_code} {error_message(error.response)}")
            except httpx.HTTPError as error:
                temporary = True
                reasons.append(f"{model}: {type(error).__name__}")
            except (KeyError, IndexError, ValueError):
                reasons.append(f"{model}: empty or invalid response")
            else:
                tokens = data.get("usageMetadata", {}).get("totalTokenCount")
                log.info("%s answered in %.1fs, %s tokens", model, time.perf_counter() - started, tokens)
                return result
        log.warning("LLM unavailable: %s", "; ".join(reasons))
        raise LLMUnavailable("; ".join(reasons))
