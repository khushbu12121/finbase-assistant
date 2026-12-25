from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """All settings can be overridden by environment variables or a .env file."""

    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    gemini_api_key: str = ""
    # Tried in order: if one is rate limited or retired, the next is used.
    gemini_models: str = "gemini-3.6-flash,gemini-3.5-flash-lite"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"

    data_dir: Path = ROOT / "data"
    storage_dir: Path = ROOT / "storage"
    static_dir: Path = ROOT / "frontend" / "dist"

    embedding: str = "minilm"  # "hashing" is a small offline stand-in used by the tests
    top_k: int = 6
    candidates: int = 20  # taken from each retriever before fusion
    # Best cosine similarity below which nothing is sent to the LLM.
    min_similarity: float = 0.20
    # Below this the question is rewritten once in plain English and searched again.
    weak_similarity: float = 0.45

    requests_per_minute: int = 15
