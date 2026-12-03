import asyncio
import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from app import config as config_mod
from app import main as main_mod
from app.cache import SemanticCache
from app.cache_guard import conflict
from app.db import Database
from app.providers import LLMResult, ProviderError
from app.ratelimit import RateLimited


# ---------------------------------------------------------------- cache guard
@pytest.mark.parametrize("a,b", [
    ("What is 2+2?", "What is 2+3?"),
    ("What is 10 - 3?", "What is 3 - 10?"),
    ("How do I enable dark mode in VS Code?", "How do I disable dark mode in VS Code?"),
    ("What is the capital of Austria?", "What is the capital of Australia?"),
    ("Why is my code not working?", "Why is my code working?"),
    ("How does get_lr work?", "How does get_batch work?"),
    ("Explain closures in JavaScript", "Explain closures in Python"),
])
def test_guard_rejects_hard_negatives(a, b):
    assert conflict(a, b) is not None


@pytest.mark.parametrize("a,b", [
    ("What's the capital city of Australia", "What is the capital of Australia?"),
    ("how do i reverse a list in python", "How do I reverse a Python list?"),
    ("Explain the train loop", "Can you explain the training loop?"),
    ("whats the difference between TCP and UDP", "What is the difference between UDP and TCP?"),
])
def test_guard_keeps_paraphrases(a, b):
    assert conflict(a, b) is None


def test_cache_reports_guard_rejection(db, embedder):
    cache = SemanticCache(db, threshold=0.5, ttl_hours=1, dim=embedder.dim)
    q = "How do I enable logging in Django?"
    cache.store("ns", q, embedder.embed_one(q), "set LOGGING", "m", 1, 1, 0.0, {})
    other = "How do I disable logging in Django?"
    look = cache.lookup("ns", other, embedder.embed_one(other))
    assert look.hit is None
    assert look.rejected and "opposite" in look.rejected[0]["reason"]
    cache.guard = False  # without the guard this would have been a (wrong) hit
    assert cache.lookup("ns", other, embedder.embed_one(other)).hit is not None


# ---------------------------------------------------------------- streaming
async def _collect(agen):
    return [ev async for ev in agen]


def test_stream_event_order(gateway):
    events = asyncio.run(_collect(gateway.ask_stream("Explain how a hash map works")))
    types = [e["type"] for e in events]
    stages = [e["stage"] for e in events if e["type"] == "stage"]
    assert stages == ["cache", "route", "model"]
    assert types[-1] == "done" and "delta" in types
    answer = "".join(e["text"] for e in events if e["type"] == "delta")
    assert answer.strip() == events[-1]["answer"]
    assert events[-1]["trace"]["ttft_ms"] <= events[-1]["trace"]["latency_ms"]


def test_cache_hit_streams_without_model_stage(gateway):
    asyncio.run(gateway.ask("What is the capital of France?"))
    events = asyncio.run(_collect(gateway.ask_stream("what is the capital of france")))
    assert [e.get("stage") for e in events if e["type"] == "stage"] == ["cache"]
    assert events[-1]["trace"]["cache"]["status"] == "exact"


def test_cache_scope_isolates_namespaces(gateway):
    asyncio.run(gateway.ask("What is the capital of Peru?"))
    scoped = asyncio.run(gateway.ask("What is the capital of Peru?", cache_scope="exp-1"))
    assert scoped["trace"]["cache"]["status"] == "miss"  # a fresh scope starts empty
    again = asyncio.run(gateway.ask("what is the capital of peru", cache_scope="exp-1"))
    assert again["trace"]["cache"]["status"] == "exact"  # ...and caches within itself
    with pytest.raises(ValueError):
        asyncio.run(gateway.ask("hi", cache_scope="no spaces allowed"))


class FlakyProvider:
    """Streams half an answer, then dies — the classic mid-stream failure."""

    name = "mock"
    available = True

    def __init__(self, inner):
        self.inner = inner
        self.calls = 0

    async def stream(self, model, system, user, max_tokens):
        self.calls += 1
        if self.calls == 1:
            yield "partial "
            raise ProviderError("connection reset mid-stream")
        async for item in self.inner.stream(model, system, user, max_tokens):
            yield item


def test_mid_stream_failure_resets_and_falls_back(gateway):
    gateway.providers["mock"] = FlakyProvider(gateway.providers["mock"])
    events = asyncio.run(_collect(gateway.ask_stream("hello there")))
    types = [e["type"] for e in events]
    assert "reset" in types and types[-1] == "done"
    # Everything after the reset is the real answer; the partial text was discarded.
    after = types.index("reset")
    answer = "".join(e["text"] for e in events[after:] if e["type"] == "delta")
    assert "partial" not in answer and answer.strip() == events[-1]["answer"]
    attempts = events[-1]["trace"]["attempts"]
    assert attempts[0]["ok"] is False and attempts[-1]["ok"] is True


def test_all_models_failing_yields_error_event(gateway):
    class Dead:
        name, available = "mock", True

        async def stream(self, *a):
            raise ProviderError("down", retryable=True)
            yield  # pragma: no cover

    gateway.providers["mock"] = Dead()
    events = asyncio.run(_collect(gateway.ask_stream("hello again")))
    assert events[-1]["type"] == "error" and events[-1]["status"] == 503


def test_preview_is_rate_limited(gateway):
    gateway.preview_limit.limit = 2
    gateway.estimate_preview("a question", "ip")
    gateway.estimate_preview("a question", "ip")
    with pytest.raises(RateLimited):
        gateway.estimate_preview("a question", "ip")


# ---------------------------------------------------------------- db migration
def test_old_database_is_migrated(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE requests (id INTEGER PRIMARY KEY, ts REAL, mode TEXT, repo TEXT, tier TEXT,"
                 " model_id TEXT, cache TEXT, input_tokens INT, output_tokens INT, naive_input_tokens INT,"
                 " cost REAL, baseline_cost REAL, saved_cache REAL, saved_routing REAL, saved_compression REAL,"
                 " latency_ms INT, ok INT)")
    conn.commit()
    conn.close()
    db = Database(path)
    cols = {r[1] for r in db.query("PRAGMA table_info(requests)")}
    assert "ttft_ms" in cols


# ---------------------------------------------------------------- SSE endpoint
@pytest.fixture
def client(tmp_path, monkeypatch):
    for k, v in {"DATA_DIR": str(tmp_path), "EMBEDDER": "hash", "PRELOAD_REPOS": "", "GROQ_API_KEY": "",
                 "GEMINI_API_KEY": "", "ANTHROPIC_API_KEY": "", "MOCK_DELAY_SCALE": "0"}.items():
        monkeypatch.setenv(k, v)
    config_mod.get_settings.cache_clear()
    with TestClient(main_mod.app) as c:
        yield c
    config_mod.get_settings.cache_clear()


def test_sse_endpoint_streams_events(client):
    with client.stream("POST", "/api/ask/stream", json={"question": "What is a linked list?"}) as r:
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        events = [json.loads(line[5:]) for line in r.iter_lines() if line.startswith("data:")]
    assert events[0]["type"] == "stage" and events[0]["stage"] == "cache"
    assert events[-1]["type"] == "done" and events[-1]["trace"]["model"]["tier"]


def test_sse_endpoint_validation_is_plain_http_error(client):
    assert client.post("/api/ask/stream", json={"question": "  "}).status_code == 400
    assert client.post("/api/ask/stream", json={"question": "hi", "mode": "turbo"}).status_code == 400
