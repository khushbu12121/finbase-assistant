import pytest

from app.config import Settings
from app.index import Index


class FakeLLM:
    """Returns prepared replies in order and records the prompts it was given."""

    available = True

    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def json(self, system, prompt, schema):
        self.prompts.append(prompt)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture(scope="session")
def settings(tmp_path_factory):
    return Settings(
        _env_file=None, gemini_api_key="", embedding="hashing", weak_similarity=0.0,
        min_similarity=0.05, storage_dir=tmp_path_factory.mktemp("storage"), requests_per_minute=1000,
    )


@pytest.fixture(scope="session")
def index(settings):
    return Index.open(settings)
