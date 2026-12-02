import asyncio

import numpy as np
import pytest

from app.cache import SemanticCache
from app.catalog import get_model
from app.compress import compress
from app.rag.bm25 import BM25, tokenize
from app.rag.chunker import chunk_file, should_index
from app.rag.github import RepoError, parse_repo
from app.rag.index import Hit
from app.ratelimit import DailyBudget, SlidingWindow
from app.router import ComplexityRouter

PY_SRC = '''
import os

LIMIT = 3


def add(a, b):
    """Add two numbers."""
    return a + b


class Greeter:
    def __init__(self, name):
        self.name = name

    def greet(self):
        return f"hi {self.name}"
'''


# ---------------------------------------------------------------- chunking
def test_python_chunks_follow_ast_boundaries():
    chunks = chunk_file("pkg/mod.py", PY_SRC)
    symbols = {c.symbol for c in chunks}
    assert {"add", "Greeter", "<module>"} <= symbols
    add = next(c for c in chunks if c.symbol == "add")
    assert add.text.startswith("def add") and "return a + b" in add.text
    assert PY_SRC.splitlines()[add.start_line - 1].startswith("def add")


def test_large_python_class_split_per_method():
    methods = "\n".join(f"    def m{i}(self):\n" + "        x = 1\n" * 12 for i in range(10))
    chunks = chunk_file("big.py", f"class Big:\n    '''doc'''\n{methods}\n")
    assert any(c.symbol == "Big.m3" for c in chunks)


def test_invalid_python_falls_back_to_windows():
    chunks = chunk_file("broken.py", "def oops(:\n" * 5)
    assert chunks and all(c.text for c in chunks)


def test_should_index_filters_vendor_and_binaries():
    assert should_index("src/app.py", 100, 10_000)
    assert not should_index("node_modules/x/index.js", 100, 10_000)
    assert not should_index("assets/logo.png", 100, 10_000)
    assert not should_index("src/huge.py", 50_000, 10_000)
    assert not should_index("package-lock.json", 100, 10_000)


# ---------------------------------------------------------------- bm25
def test_tokenize_splits_identifiers():
    toks = tokenize("getLearningRate(learning_rate)")
    assert {"getlearningrate", "learning", "rate"} <= set(toks)


def test_bm25_ranks_identifier_match_first():
    docs = ["def get_learning_rate(it): return lr", "def save_checkpoint(path): ...", "print('hello')"]
    scores = BM25(docs).scores("where is the learning rate computed")
    assert int(np.argmax(scores)) == 0


# ---------------------------------------------------------------- github url parsing
@pytest.mark.parametrize("url,expected", [
    ("https://github.com/karpathy/nanoGPT", "karpathy/nanogpt"),
    ("github.com/karpathy/micrograd.git", "karpathy/micrograd"),
    ("karpathy/minGPT", "karpathy/mingpt"),
])
def test_parse_repo_ok(url, expected):
    assert parse_repo(url) == expected


@pytest.mark.parametrize("url", ["https://evil.com/a/b", "github.com/a", "../../etc/passwd", "github.com/../x"])
def test_parse_repo_rejects(url):
    with pytest.raises(RepoError):
        parse_repo(url)


# ---------------------------------------------------------------- cache
def test_cache_exact_and_semantic(db, embedder):
    cache = SemanticCache(db, threshold=0.8, ttl_hours=1, dim=embedder.dim)
    q = "How do I reverse a list in Python?"
    cache.store("ns", q, embedder.embed_one(q), "use reversed()", "m", 10, 5, 0.01, {})
    exact = cache.lookup("ns", "how do i reverse a list in python", embedder.embed_one("how do i reverse a list in python")).hit
    assert exact and exact.kind == "exact"
    para = "How do I reverse a Python list?"
    hit = cache.lookup("ns", para, embedder.embed_one(para)).hit
    assert hit and hit.kind == "semantic" and hit.answer == "use reversed()"
    other = "What is the capital of France?"
    assert cache.lookup("ns", other, embedder.embed_one(other)).hit is None
    assert cache.lookup("other-ns", q, embedder.embed_one(q)).hit is None  # namespaces are isolated


def test_cache_persists_across_instances(db, embedder):
    q = "persist me"
    SemanticCache(db, 0.9, 1, embedder.dim).store("ns", q, embedder.embed_one(q), "a", "m", 1, 1, 0.0, {})
    again = SemanticCache(db, 0.9, 1, embedder.dim)
    assert again.size() == 1


# ---------------------------------------------------------------- router
def test_router_orders_difficulty(embedder):
    r = ComplexityRouter(embedder)
    easy = r.route("hi there")
    hard = r.route("Design a distributed rate limiter across regions and analyse the trade-offs; "
                   "compare token bucket and sliding window approaches in detail")
    assert easy.tier == "small"
    assert hard.tier == "large"
    assert hard.score > easy.score and hard.reasons


# ---------------------------------------------------------------- compression
def _hit(path, s, e, text, score):
    return Hit(0, path, "sym", s, e, text, score, 0, 0)


def test_compress_merges_overlaps_and_respects_budget():
    body = "\n".join(f"line {i}" for i in range(1, 41))
    hits = [_hit("a.py", 1, 30, "\n".join(body.splitlines()[0:30]), 0.03),
            _hit("a.py", 20, 40, "\n".join(body.splitlines()[19:40]), 0.029),
            _hit("b.py", 1, 5, "x = 1\n\n\n\ny = 2", 0.028),
            _hit("c.py", 1, 3, "irrelevant", 0.001)]
    cc = compress(hits, budget_tokens=10_000)
    assert cc.merged == 1 and cc.dropped == 1
    assert cc.text.count("line 25") == 1  # overlapping lines not duplicated
    assert cc.tokens <= cc.naive_tokens
    tight = compress(hits, budget_tokens=40)
    assert tight.tokens <= 40


# ---------------------------------------------------------------- pricing & limits
def test_model_cost():
    m = get_model("claude-opus-5-5")
    assert m.cost(1_000_000, 0) == pytest.approx(4.0)
    assert m.cost(0, 1_000_000) == pytest.approx(20.0)


def test_sliding_window():
    w = SlidingWindow(2, 60)
    assert w.check("ip", now=0) == 0 and w.check("ip", now=1) == 0
    assert w.check("ip", now=2) > 0
    assert w.check("ip", now=61) == 0  # window slid


def test_daily_budget():
    b = DailyBudget(2)
    assert b.take() and b.take() and not b.take()


# ---------------------------------------------------------------- full pipeline (mock provider)
def test_gateway_end_to_end_with_cache(gateway):
    first = asyncio.run(gateway.ask("What is the capital of France?"))
    t = first["trace"]
    assert t["cache"]["status"] == "miss" and t["route"]["tier"] == "small"
    assert t["cost"]["actual"] < t["cost"]["baseline"]
    again = asyncio.run(gateway.ask("what is the capital of france"))
    assert again["trace"]["cache"]["status"] == "exact"
    assert again["trace"]["cost"]["actual"] == 0
    stats = gateway.metrics.summary()
    assert stats["requests"] == 2 and stats["cache_hit_rate"] == 50.0 and stats["saved_pct"] > 90


def test_gateway_rag(gateway):
    asyncio.run(gateway.index_files("me/demo", {"mod.py": PY_SRC, "README.md": "# Demo\nA greeter library."}))
    res = asyncio.run(gateway.ask("How does the Greeter greet someone?", repo_id="me/demo"))
    assert res["trace"]["retrieval"]["hits"]
    assert any(c["path"] == "mod.py" for c in res["citations"])


def test_gateway_modes_and_validation(gateway):
    res = asyncio.run(gateway.ask("Design a scalable chat system with trade-offs", mode="cheap"))
    assert res["trace"]["route"]["tier"] == "small"
    with pytest.raises(ValueError):
        asyncio.run(gateway.ask("   "))
    with pytest.raises(ValueError):
        asyncio.run(gateway.ask("hi", mode="turbo"))
    with pytest.raises(ValueError):
        asyncio.run(gateway.ask("hi", repo_id="nobody/missing"))
