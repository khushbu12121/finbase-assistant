import logging
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .assistant import Assistant, Turn
from .config import Settings
from .index import Index
from .llm import Gemini

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    text: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=500, pattern=r"\S")
    history: list[Message] = Field(default=[], max_length=20)


class Source(BaseModel):
    id: str
    document: str
    file: str
    section: str
    title: str
    page: int
    excerpt: str


class ChatResponse(BaseModel):
    status: Literal["answered", "partial", "not_found", "greeting", "unavailable"]
    answer: str
    sources: list[Source]
    search_question: str
    similarity: float
    unverified_numbers: list[str]
    timings_ms: dict[str, int]


class RateLimiter:
    """Protects the Gemini quota behind a public URL. Per process, which is enough here."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self.calls: dict[str, deque] = defaultdict(deque)

    def check(self, client: str) -> None:
        now = time.monotonic()
        calls = self.calls[client]
        while calls and now - calls[0] > 60:
            calls.popleft()
        if len(calls) >= self.per_minute:
            raise HTTPException(429, "Too many questions. Please wait a minute and try again.")
        calls.append(now)


def create_app(settings: Settings | None = None, llm: Gemini | None = None) -> FastAPI:
    settings = settings or Settings()
    limiter = RateLimiter(settings.requests_per_minute)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.assistant = Assistant(settings, Index.open(settings), llm or Gemini(settings))
        yield

    app = FastAPI(title="FinBase Support Assistant", version="1.0.0", lifespan=lifespan)

    def assistant(request: Request) -> Assistant:
        return request.app.state.assistant

    @app.get("/api/health")
    def health(bot: Assistant = Depends(assistant)) -> dict:
        return {"status": "ok", "chunks": len(bot.index.chunks), "llm": bot.llm.available}

    @app.get("/api/documents")
    def documents(bot: Assistant = Depends(assistant)) -> list[dict]:
        """The documents the assistant can answer from."""
        names = {chunk.file: chunk.doc for chunk in bot.index.chunks}
        return [{"file": file, "title": title} for file, title in sorted(names.items())]

    @app.post("/api/chat")
    def chat(body: ChatRequest, request: Request, bot: Assistant = Depends(assistant)) -> ChatResponse:
        client = request.headers.get("x-forwarded-for", request.client.host).split(",")[0]
        limiter.check(client)
        result = bot.ask(body.message, [Turn(m.role, m.text) for m in body.history])
        return ChatResponse.model_validate(result, from_attributes=True)

    if settings.static_dir.exists():  # one server for API and interface, so no CORS setup
        app.mount("/", StaticFiles(directory=settings.static_dir, html=True))
    return app


app = create_app()
