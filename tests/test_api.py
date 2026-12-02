import pytest
from fastapi.testclient import TestClient

from app import config as config_mod
from app import main as main_mod


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("EMBEDDER", "hash")
    monkeypatch.setenv("PRELOAD_REPOS", "")
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "3")
    monkeypatch.setenv("MOCK_DELAY_SCALE", "0")
    config_mod.get_settings.cache_clear()
    with TestClient(main_mod.app) as c:
        yield c
    config_mod.get_settings.cache_clear()


def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "TokenWise" in r.text
    assert r.headers["cache-control"] == "no-cache"  # so redeploys' new ?v= asset URLs are fetched


def test_config_reports_demo_mode(client):
    cfg = client.get("/api/config").json()
    assert cfg["demo_mode"] is True and cfg["baseline"]["id"] == "claude-opus-5-5"


def test_ask_and_stats(client):
    r = client.post("/api/ask", json={"question": "What is 2 + 2?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] and body["trace"]["route"]["tier"] in {"small", "medium", "large"}
    stats = client.get("/api/stats").json()
    assert stats["requests"] == 1


def test_rate_limit_returns_429(client):
    for i in range(3):
        assert client.post("/api/ask", json={"question": f"question number {i}"}).status_code == 200
    r = client.post("/api/ask", json={"question": "one too many"})
    assert r.status_code == 429 and "Retry-After" in r.headers


def test_bad_inputs(client):
    assert client.post("/api/ask", json={"question": ""}).status_code == 400
    assert client.post("/api/repos", json={"url": "https://example.com/x/y"}).status_code == 400
    assert client.get("/api/repos/nobody/nothing").status_code == 404
