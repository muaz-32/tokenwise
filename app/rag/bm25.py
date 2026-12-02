"""BM25 keyword search with code-aware tokenisation.

Identifiers are split on snake_case and camelCase, so a query for "learning rate"
matches `learning_rate` and `getLearningRate`, while the full identifier is
kept as a token too for exact matches.
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_CAMEL = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+")
STOP = {
    "the", "a", "an", "is", "are", "of", "to", "in", "and", "or", "for", "on", "it", "this", "that", "with",
    "how", "what", "where", "does", "do", "be", "as", "by", "at", "from", "i", "you", "self", "return",
    "which", "when", "why", "can", "used", "use",
}


def tokenize(text: str) -> list[str]:
    out = []
    for ident in _IDENT.findall(text):
        low = ident.lower()
        parts = [p.lower() for piece in ident.split("_") for p in _CAMEL.findall(piece)]
        if low not in STOP:
            out.append(low)
        if len(parts) > 1:
            out += [p for p in parts if p not in STOP and len(p) > 1]
    return out


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.4, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = np.array([sum(tf.values()) for tf in self.tfs], dtype=np.float32)
        self.avg = float(self.lens.mean()) if len(docs) else 0.0
        df: Counter = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        q = set(tokenize(query))
        out = np.zeros(len(self.tfs), dtype=np.float32)
        if not q or not self.tfs:
            return out
        norm = self.k1 * (1 - self.b + self.b * self.lens / max(self.avg, 1e-9))
        for i, tf in enumerate(self.tfs):
            s = 0.0
            for t in q:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + norm[i])
            out[i] = s
        return out
