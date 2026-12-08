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
    monkeypatch.setenv("UPSTASH_REDIS_REST_URL", "")
    monkeypatch.setenv("UPSTASH_REDIS_REST_TOKEN", "")
    monkeypatch.setenv("GOOGLE_SITE_VERIFICATION", "abc123")
    config_mod.get_settings.cache_clear()
    main_mod.render_page.cache_clear()
    with TestClient(main_mod.app) as c:
        yield c
    config_mod.get_settings.cache_clear()
    main_mod.render_page.cache_clear()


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


def test_usage_counts_views_and_questions(client):
    browser = {"user-agent": "Mozilla/5.0 (X11; Linux x86_64) Chrome/130"}
    client.get("/", headers=browser)
    client.get("/how-it-works", headers=browser)
    client.get("/", headers={"user-agent": "Googlebot/2.1 (+http://www.google.com/bot.html)"})  # not a visitor
    client.post("/api/ask", json={"question": "What is 2 + 2?"})
    client.post("/api/ask", json={"question": "What is 2 + 2?"})  # exact cache hit
    r = client.get("/api/usage")
    assert r.headers["access-control-allow-origin"] == "*"
    u = r.json()
    assert u["page_views"] == 2 and u["visitors"] == 1
    assert u["questions"] == 2 and u["cache_hits"] == 1 and u["llm_calls"] == 1
    assert u["saved_usd"] > 0 and u["storage"] == "sqlite" and len(u["daily"]) == 30
    assert u["daily"][-1]["questions"] == 2


def test_seo_pages_and_files(client):
    home = client.get("/").text
    assert "{{" not in home
    assert '<link rel="canonical" href="https://tokenwise-a6nh.onrender.com/"' in home
    assert 'name="google-site-verification" content="abc123"' in home
    assert '"@type": "FAQPage"' in home
    how = client.get("/how-it-works")
    assert how.status_code == 200 and "{{" not in how.text and "Llama 3.1 8B" in how.text
    robots = client.get("/robots.txt").text
    assert "Disallow: /api/" in robots and "Sitemap: https://tokenwise-a6nh.onrender.com/sitemap.xml" in robots
    sm = client.get("/sitemap.xml")
    assert sm.headers["content-type"].startswith("application/xml") and "/how-it-works</loc>" in sm.text
    assert "TokenWise" in client.get("/llms.txt").text
    assert client.get("/favicon.ico").status_code == 200
