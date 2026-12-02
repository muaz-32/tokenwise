"""Retrieval evaluation: BM25 vs dense vs hybrid (RRF), no LLM calls.

Corpus: karpathy/nanoGPT and karpathy/micrograd at pinned commits, so the
numbers are reproducible and don't drift as this project's own code changes.
Each question is labelled with the file (and, where meaningful, the function
or class) that answers it. We report:

* file recall@k    — the right file is among the top-k chunks
* symbol recall@k  — the exact function/class chunk is among the top-k
* MRR              — how high the first correct file ranks
* compression      — context tokens after compress() vs naive top-8

Downloads ~0.5 MB from GitHub on first run (cached in evals/.cache/).

Usage:  python -m evals.retrieval_eval [--k 5] [--embedder fastembed|hash]
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import httpx

from app.compress import compress
from app.config import Settings
from app.db import Database
from app.embeddings import make_embedder
from app.rag.github import read_text_files
from app.rag.index import RepoIndex, build_index

HERE = Path(__file__).parent
CACHE = HERE / ".cache"
PINNED = {
    "karpathy/nanoGPT": "3adf61e154c3fe3fca428ad6bc3818b27a3b8291",
    "karpathy/micrograd": "7bc720e951fe422b8f8814aa5aa1b64121d26b4c",
}


def fetch(repo: str, sha: str) -> bytes:
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"{repo.replace('/', '__')}-{sha[:12]}.zip"
    if not path.exists():
        r = httpx.get(f"https://codeload.github.com/{repo}/zip/{sha}", follow_redirects=True, timeout=60)
        r.raise_for_status()
        path.write_bytes(r.content)
    return path.read_bytes()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--embedder", default="fastembed")
    args = ap.parse_args()

    s = Settings(embedder=args.embedder)
    embedder = make_embedder(s.embedder, s.embedding_model)
    db = Database(Path(tempfile.mkdtemp()) / "eval.db")
    indexes, stats = {}, {}
    for repo, sha in PINNED.items():
        files = read_text_files(fetch(repo, sha), s.max_repo_files, s.max_repo_bytes, s.max_file_bytes)
        t0 = time.time()
        n_files, n_chunks = build_index(db, embedder, repo, files)
        stats[repo] = {"sha": sha, "files": n_files, "chunks": n_chunks, "index_seconds": round(time.time() - t0, 2)}
        indexes[repo] = RepoIndex.load(db, repo)

    rows = [json.loads(line) for line in (HERE / "data" / "retrieval_qs.jsonl").read_text().splitlines() if line]
    qvecs = embedder.embed([r["q"] for r in rows])
    modes = {}
    naive_tokens = compressed_tokens = 0
    for mode in ("bm25", "dense", "hybrid"):
        file_hits = sym_hits = sym_total = 0
        rr = 0.0
        misses = []
        for r, qv in zip(rows, qvecs):
            hits = indexes[r["repo"]].search(r["q"], qv, k=max(args.k, 10), mode=mode)
            want = r["file"] if isinstance(r["file"], list) else [r["file"]]
            first = next((i for i, h in enumerate(hits) if h.path in want), None)
            if first is not None and first < args.k:
                file_hits += 1
            else:
                misses.append({"q": r["q"], "want": want, "got": [h.path for h in hits[:3]]})
            if first is not None:
                rr += 1 / (first + 1)
            if r.get("symbol"):
                sym_total += 1
                if any(h.path in want and h.symbol == r["symbol"] for h in hits[: args.k]):
                    sym_hits += 1
            if mode == "hybrid":
                cc = compress(indexes[r["repo"]].search(r["q"], qv, k=s.retrieval_top_k), s.context_token_budget)
                naive_tokens += cc.naive_tokens
                compressed_tokens += cc.tokens
        modes[mode] = {"recall": file_hits / len(rows), "symbol_recall": sym_hits / sym_total if sym_total else 0,
                       "mrr": rr / len(rows), "misses": misses}

    res = {
        "n": len(rows), "k": args.k, "corpus": stats, "embedder": args.embedder, "modes": modes,
        "compression": {"naive_tokens": naive_tokens, "compressed_tokens": compressed_tokens,
                        "reduction": 1 - compressed_tokens / naive_tokens if naive_tokens else 0},
    }
    out = HERE / "results" / "retrieval.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    for repo, st in stats.items():
        print(f"{repo}@{st['sha'][:7]}: {st['files']} files -> {st['chunks']} chunks in {st['index_seconds']}s")
    for m, v in modes.items():
        print(f"{m:7s} file recall@{args.k} {v['recall']:.1%}   symbol recall@{args.k} {v['symbol_recall']:.1%}"
              f"   MRR {v['mrr']:.3f}")
    c = res["compression"]
    print(f"context compression: {c['naive_tokens']} -> {c['compressed_tokens']} tokens ({c['reduction']:.0%} fewer)")
    for miss in modes["hybrid"]["misses"]:
        print(f"  hybrid miss: {miss['q'][:70]}  want {miss['want']}  got {miss['got']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
