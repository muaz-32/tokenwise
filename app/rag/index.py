"""Hybrid retrieval over an indexed repository.

dense (embeddings, semantic matches)  ─┐
                                       ├─ weighted Reciprocal Rank Fusion ─> top-k chunks
BM25  (exact identifiers, keywords)   ─┘   (BM25 weight depends on whether the query names code)

RRF needs no score calibration between the two retrievers, which is why it is
the usual default for hybrid search. Indexes are persisted in SQLite so each
repo is embedded once and reused by every later visitor.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass

import numpy as np

from ..db import Database
from ..embeddings import Embedder
from .bm25 import BM25
from .chunker import Chunk, chunk_file

RRF_K = 60
# Query-adaptive fusion: BM25 is decisive when the question names an exact
# identifier (get_lr, CausalSelfAttention, n_embd) but mostly noise for plain
# English, where embeddings understand intent better. Tuned with evals/retrieval_eval.py.
BM25_WEIGHT_IDENT = 1.0
BM25_WEIGHT_PLAIN = 0.0
_IDENT = re.compile(r"\b\w*_\w+\b|\b[a-z]+[A-Z]\w*\b|\b[A-Z][a-z]+[A-Z]\w*\b|\w+\(\)|\b\w+\.\w+\b")


def bm25_weight(query: str) -> float:
    return BM25_WEIGHT_IDENT if _IDENT.search(query) else BM25_WEIGHT_PLAIN


@dataclass
class Hit:
    chunk_id: int
    path: str
    symbol: str
    start_line: int
    end_line: int
    text: str
    score: float
    dense_rank: int | None
    bm25_rank: int | None


def chunk_header(c: Chunk) -> str:
    return f"{c.path} :: {c.symbol}"


class RepoIndex:
    def __init__(self, repo_id: str, rows: list, embeddings: np.ndarray):
        self.repo_id = repo_id
        self.rows = rows
        self.emb = embeddings
        self.bm25 = BM25([f"{r['path']} {r['symbol']}\n{r['text']}" for r in rows])

    @classmethod
    def load(cls, db: Database, repo_id: str) -> "RepoIndex | None":
        rows = db.query("SELECT * FROM chunks WHERE repo_id = ? ORDER BY id", (repo_id,))
        if not rows:
            return None
        emb = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        return cls(repo_id, rows, emb)

    def search(self, query: str, qvec: np.ndarray, k: int = 8, mode: str = "hybrid") -> list[Hit]:
        n = len(self.rows)
        pool = min(n, 50)
        dense_order = np.argsort(-(self.emb @ qvec))[:pool]
        bm_scores = self.bm25.scores(query)
        bm_order = [i for i in np.argsort(-bm_scores)[:pool] if bm_scores[i] > 0]

        dense_rank = {int(i): r for r, i in enumerate(dense_order)}
        bm_rank = {int(i): r for r, i in enumerate(bm_order)}
        if mode == "dense":
            fused = {i: 1 / (RRF_K + r) for i, r in dense_rank.items()}
        elif mode == "bm25":
            fused = {i: 1 / (RRF_K + r) for i, r in bm_rank.items()}
        else:
            fused: dict[int, float] = {}
            for ranks, w in ((dense_rank, 1.0), (bm_rank, bm25_weight(query))):
                for i, r in ranks.items():
                    fused[i] = fused.get(i, 0.0) + w / (RRF_K + r)
        top = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        out = []
        for i, s in top:
            r = self.rows[i]
            out.append(Hit(r["id"], r["path"], r["symbol"], r["start_line"], r["end_line"], r["text"],
                           round(s, 5), dense_rank.get(i), bm_rank.get(i)))
        return out


def build_index(db: Database, embedder: Embedder, repo_id: str, files: dict[str, str]) -> tuple[int, int]:
    chunks: list[Chunk] = []
    for path, text in files.items():
        chunks += chunk_file(path, text)
    if not chunks:
        raise ValueError("No indexable source files found")
    # Embed "path :: symbol" + body so file and function names carry meaning too.
    vecs = embedder.embed([f"{chunk_header(c)}\n{c.text[:2000]}" for c in chunks])
    db.execute("DELETE FROM chunks WHERE repo_id = ?", (repo_id,))
    db.executemany(
        "INSERT INTO chunks (repo_id, path, symbol, start_line, end_line, text, embedding) VALUES (?,?,?,?,?,?,?)",
        [(repo_id, c.path, c.symbol, c.start_line, c.end_line, c.text, v.tobytes()) for c, v in zip(chunks, vecs)],
    )
    return len(files), len(chunks)


def set_repo_status(db: Database, repo_id: str, url: str, status: str, detail: str = "",
                    files: int = 0, chunks: int = 0) -> None:
    db.execute(
        "INSERT INTO repos (id, url, status, detail, files, chunks, created_at) VALUES (?,?,?,?,?,?,?) "
        "ON CONFLICT(id) DO UPDATE SET status=excluded.status, detail=excluded.detail, files=excluded.files,"
        " chunks=excluded.chunks",
        (repo_id, url, status, detail, files, chunks, time.time()),
    )
