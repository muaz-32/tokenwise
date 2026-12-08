"""Runtime configuration, read from environment variables (or a .env file)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Provider keys. Every one is optional: with none set the app runs in demo
    # mode against a deterministic mock model, so the UI and pipeline still work.
    groq_api_key: str = ""
    gemini_api_key: str = ""
    anthropic_api_key: str = ""

    data_dir: Path = Path("data")

    # "fastembed" = real local ONNX embeddings (no API cost). "hash" = tiny
    # deterministic embedder used by the test-suite and offline CI.
    embedder: str = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    # Lower both on small hosts (the Docker image uses 1 and 1 to fit in 512 MB).
    embed_batch_size: int = 32
    embed_threads: int | None = None

    # Model used as the "what if we sent everything to a frontier model" baseline.
    baseline_model: str = "claude-opus-5-5"

    # Semantic cache
    # Chosen by evals/cache_eval.py (dev split: lowest threshold with precision >= 98% when the
    # lexical guard is on was 0.89); one step higher for margin.
    cache_similarity_threshold: float = 0.90
    cache_ttl_hours: int = 24 * 7

    # RAG
    retrieval_top_k: int = 8
    context_token_budget: int = 2200
    max_repo_files: int = 400
    max_repo_bytes: int = 3_000_000
    max_file_bytes: int = 120_000
    max_zip_bytes: int = 40_000_000

    # Abuse / budget protection for the public demo
    rate_limit_per_minute: int = 8
    rate_limit_per_day: int = 120
    index_limit_per_hour: int = 4
    preview_limit_per_minute: int = 60
    global_daily_llm_calls: int = 3000
    max_question_chars: int = 2000
    trust_proxy_headers: bool = True

    request_timeout_s: float = 45.0
    mock_delay_scale: float = 1.0  # tests set 0 so the mock model streams instantly

    # Repos indexed at startup so first-time visitors can try RAG immediately.
    preload_repos: str = "karpathy/nanoGPT,karpathy/micrograd"

    # Shown as the "Source on GitHub" link in the UI footer.
    source_url: str = "https://github.com/muaz-32/tokenwise"

    # Public address of the site, used for canonical links, Open Graph tags and the
    # sitemap. Change it if you move to a custom domain.
    public_url: str = "https://tokenwise-a6nh.onrender.com"
    author_name: str = "Muazul Islam"
    author_url: str = "https://github.com/muaz-32"
    # Search-console ownership tokens (just the content="..." value of the meta tag).
    google_site_verification: str = ""
    bing_site_verification: str = ""

    # Lifetime usage counters. With both Upstash values set they survive redeploys;
    # otherwise they live in local SQLite and reset with the disk.
    upstash_redis_rest_url: str = ""
    upstash_redis_rest_token: str = ""
    usage_salt: str = "tokenwise"


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.data_dir.mkdir(parents=True, exist_ok=True)
    return s
