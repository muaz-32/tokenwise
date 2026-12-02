"""Text embeddings.

Embeddings run locally (fastembed / ONNX, BGE-small, 384-d) so they cost $0 per
call — important because both the semantic cache and the router embed every
incoming question. All vectors are L2-normalised, so dot product == cosine.
"""
from __future__ import annotations

import hashlib
import re
import threading

import numpy as np


class Embedder:
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray:  # (n, dim) float32, unit-norm
        raise NotImplementedError

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class FastEmbedder(Embedder):
    def __init__(self, model_name: str):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name)
        self._lock = threading.Lock()  # ONNX session is shared; keep calls serialised
        self.dim = int(self.embed(["warmup"]).shape[1])

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, getattr(self, "dim", 384)), dtype=np.float32)
        with self._lock:
            vecs = np.array(list(self._model.embed(texts, batch_size=32)), dtype=np.float32)
        return _normalise(vecs)


class HashEmbedder(Embedder):
    """Feature-hashing bag of words + char trigrams. Deterministic, no download.

    Good enough to make paraphrases with shared words similar; used by tests.
    """

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        words = re.findall(r"[a-z0-9]+", text.lower())
        grams = [w[i : i + 3] for w in words for i in range(max(1, len(w) - 2))]
        return words + grams

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for f in self._features(t):
                h = int.from_bytes(hashlib.md5(f.encode()).digest()[:4], "little")
                out[i, h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
        return _normalise(out)


def make_embedder(kind: str, model_name: str) -> Embedder:
    if kind == "hash":
        return HashEmbedder()
    return FastEmbedder(model_name)
