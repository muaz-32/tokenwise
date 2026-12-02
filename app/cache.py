"""Two-level response cache.

L1 exact: normalised-text hash, O(1).
L2 semantic: cosine similarity over question embeddings, held as one numpy
   matrix per namespace (a namespace = repo + mode, so an answer about repo A is
   never served for repo B). A vectorised matmul over a few thousand rows takes
   microseconds, so no vector DB is needed at this scale.
   Semantic matches must also pass `cache_guard.conflict` (numbers, negation,
   antonyms, entities) so near-identical wording with a different meaning is
   never served the wrong answer.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field

import numpy as np

from .cache_guard import conflict
from .db import Database


def normalise(q: str) -> str:
    q = q.lower().strip()
    q = re.sub(r"\s+", " ", q)
    return re.sub(r"[?!.\s]+$", "", q)


@dataclass
class CacheHit:
    kind: str  # "exact" | "semantic"
    similarity: float
    question: str
    answer: str
    model_id: str
    input_tokens: int
    output_tokens: int
    baseline_cost: float
    meta: dict


@dataclass
class Lookup:
    hit: CacheHit | None
    nearest: float | None  # similarity of the closest cached question (for the trace)
    rejected: list[dict] = field(default_factory=list)  # semantic matches vetoed by the guard


class SemanticCache:
    def __init__(self, db: Database, threshold: float, ttl_hours: int, dim: int, guard: bool = True):
        self.db = db
        self.guard = guard
        self.threshold = threshold
        self.ttl_s = ttl_hours * 3600
        self.dim = dim
        self._ns: dict[str, tuple[np.ndarray, list[int]]] = {}
        self._load()

    def _load(self) -> None:
        cutoff = time.time() - self.ttl_s
        self.db.execute("DELETE FROM cache WHERE created_at < ?", (cutoff,))
        groups: dict[str, tuple[list[np.ndarray], list[int]]] = {}
        for row in self.db.query("SELECT id, ns, embedding FROM cache"):
            vec = np.frombuffer(row["embedding"], dtype=np.float32)
            if vec.shape[0] != self.dim:
                continue  # embedder changed; stale row
            vs, ids = groups.setdefault(row["ns"], ([], []))
            vs.append(vec)
            ids.append(row["id"])
        self._ns = {ns: (np.vstack(vs), ids) for ns, (vs, ids) in groups.items()}

    def _row_to_hit(self, row, kind: str, sim: float) -> CacheHit:
        self.db.execute("UPDATE cache SET hits = hits + 1 WHERE id = ?", (row["id"],))
        return CacheHit(kind, sim, row["question"], row["answer"], row["model_id"], row["input_tokens"],
                        row["output_tokens"], row["baseline_cost"], json.loads(row["meta"]))

    def lookup(self, ns: str, question: str, vec: np.ndarray) -> Lookup:
        cutoff = time.time() - self.ttl_s
        qhash = hashlib.sha256(normalise(question).encode()).hexdigest()
        rows = self.db.query(
            "SELECT * FROM cache WHERE ns = ? AND qhash = ? AND created_at >= ? LIMIT 1", (ns, qhash, cutoff))
        if rows:
            return Lookup(self._row_to_hit(rows[0], "exact", 1.0), 1.0)
        if ns not in self._ns:
            return Lookup(None, None)
        mat, ids = self._ns[ns]
        sims = mat @ vec
        order = np.argsort(-sims)[:3]  # a few candidates, in case the closest is rejected by the guard
        nearest = float(sims[order[0]])
        rejected: list[dict] = []
        for i in order:
            if sims[i] < self.threshold:
                break
            rows = self.db.query("SELECT * FROM cache WHERE id = ? AND created_at >= ?", (ids[i], cutoff))
            if not rows:
                continue
            reason = conflict(question, rows[0]["question"]) if self.guard else None
            if reason:
                rejected.append({"question": rows[0]["question"], "similarity": round(float(sims[i]), 4),
                                 "reason": reason})
                continue
            return Lookup(self._row_to_hit(rows[0], "semantic", float(sims[i])), nearest, rejected)
        return Lookup(None, nearest, rejected)

    def store(self, ns: str, question: str, vec: np.ndarray, answer: str, model_id: str,
              input_tokens: int, output_tokens: int, baseline_cost: float, meta: dict) -> None:
        qhash = hashlib.sha256(normalise(question).encode()).hexdigest()
        cur = self.db.execute(
            "INSERT INTO cache (ns, qhash, question, embedding, answer, model_id, input_tokens, output_tokens,"
            " baseline_cost, meta, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (ns, qhash, question, vec.astype(np.float32).tobytes(), answer, model_id, input_tokens,
             output_tokens, baseline_cost, json.dumps(meta), time.time()),
        )
        mat, ids = self._ns.get(ns, (np.zeros((0, self.dim), dtype=np.float32), []))
        self._ns[ns] = (np.vstack([mat, vec[None, :]]), ids + [cur.lastrowid])

    def size(self) -> int:
        return sum(len(ids) for _, ids in self._ns.values())
