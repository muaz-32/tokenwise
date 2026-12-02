import pytest

from app.config import Settings
from app.db import Database
from app.embeddings import HashEmbedder
from app.gateway import Gateway


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path, embedder="hash", groq_api_key="", gemini_api_key="",
                    anthropic_api_key="", preload_repos="", rate_limit_per_minute=1000, rate_limit_per_day=1000, mock_delay_scale=0,
                    _env_file=None)


@pytest.fixture
def embedder():
    return HashEmbedder()


@pytest.fixture
def db(tmp_path):
    return Database(tmp_path / "test.db")


@pytest.fixture
def gateway(settings, db, embedder):
    return Gateway(settings, db, embedder)
