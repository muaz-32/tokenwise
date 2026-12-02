"""Complexity router: decide the cheapest model tier likely to answer well.

Two signals, both free (no LLM call):
1. Semantic kNN over labelled exemplar prompts (local embeddings).
2. Structural heuristics: length, code, reasoning verbs, multi-part asks.

They are blended into a 0..2 difficulty score, then thresholded into a tier.
Every decision returns human-readable reasons, which the UI shows.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .catalog import TIERS
from .embeddings import Embedder
from .router_data import EXEMPLARS
from .tokens import estimate_tokens

_REASONING = re.compile(
    r"\b(design|architect\w*|prove|proof|derive|trade-?offs?|optimi[sz]e|debug|deadlock|race condition|"
    r"refactor|step by step|complexity|scalab\w*|bottleneck|vulnerab\w*|migrat\w*|compare|analy[sz]e)\b",
    re.I,
)
_CODE = re.compile(r"```|\bdef |\bclass |=>|\{\s*$|;\s*$|\bimport \w|#include|\bfunc ", re.M)
_SMALLTALK = re.compile(r"^(hi|hello|hey|thanks|thank you|ok|okay|cool|great)\b", re.I)
# Fact lookups ("where is X defined?", "what port does Y use?") are short and closed-form.
_LOOKUP = re.compile(
    r"^(what is|what's|what are|who|when|where|which|how many|how much|is|are|does|do|can|translate|convert|"
    r"spell|define|give me an? (synonym|antonym))\b", re.I)
_OPEN = re.compile(r"\b(explain|why|how (does|do|is|are|would|could|should)|difference|summari[sz]e|write|"
                   r"example|walk me through|describe)\b", re.I)
_SIMPLE = re.compile(r"\b(simple terms|simply|briefly|in one sentence|eli5|tl;?dr|quick(ly)?)\b", re.I)

# Weights for the blended difficulty score; thresholds are tuned by
# `python -m evals.router_eval --sweep` on the dev split.
W_KNN = 0.6
SMALL_MAX = 0.45
MEDIUM_MAX = 1.3


@dataclass
class RouteDecision:
    tier: str
    score: float
    confidence: float
    knn: dict[str, float]
    reasons: list[str] = field(default_factory=list)


class ComplexityRouter:
    def __init__(self, embedder: Embedder, k: int = 7):
        self.embedder = embedder
        self.k = k
        texts, labels = [], []
        for tier, prompts in EXEMPLARS.items():
            texts += prompts
            labels += [TIERS.index(tier)] * len(prompts)
        self._ex_vecs = embedder.embed(texts)
        self._ex_labels = np.array(labels)

    def _knn(self, vec: np.ndarray) -> np.ndarray:
        sims = self._ex_vecs @ vec
        idx = np.argsort(-sims)[: self.k]
        weights = np.exp((sims[idx] - sims[idx].max()) * 10)  # sharpen toward closest
        probs = np.zeros(len(TIERS))
        for i, w in zip(idx, weights):
            probs[self._ex_labels[i]] += w
        return probs / probs.sum()

    def route(self, question: str, has_context: bool = False, vec: np.ndarray | None = None) -> RouteDecision:
        vec = self.embedder.embed_one(question) if vec is None else vec
        probs = self._knn(vec)
        knn_score = float(probs @ np.arange(len(TIERS)))
        score = 0.5 + W_KNN * (knn_score - 1.0)  # start mid-scale, nudged by nearest exemplars
        reasons = [f"nearest examples look {TIERS[int(probs.argmax())]} ({probs.max():.0%})"]

        q = question.strip()
        words = len(q.split())
        tokens = estimate_tokens(q)
        reasoning = {m.lower() for m in _REASONING.findall(q)}
        is_open = bool(_OPEN.search(q))

        if _SMALLTALK.match(q) and words <= 6:
            score -= 0.6
            reasons.append("small talk")
        elif _LOOKUP.match(q) and words <= 12 and not is_open and not reasoning:
            score -= 0.4
            reasons.append("short factual lookup")
        elif is_open:
            score += 0.3
            reasons.append("open-ended explanation / generation")
        if reasoning:
            score += 0.6
            reasons.append("reasoning keywords: " + ", ".join(sorted(reasoning)[:3]))
        if words > 25:
            score += 0.3
            reasons.append(f"detailed request ({words} words)")
        if tokens > 800:
            score += 0.6
            reasons.append(f"very long prompt (~{tokens} tokens)")
        if _CODE.search(q):
            score += 0.3
            reasons.append("contains code")
        if q.count("?") >= 2 or re.search(r"^\s*\d+[.)]\s", q, re.M) or ";" in q:
            score += 0.2
            reasons.append("multi-part question")
        if _SIMPLE.search(q):
            score -= 0.3
            reasons.append("asks for a simple answer")
        if has_context and is_open:
            score += 0.1
            reasons.append("must synthesise retrieved code")

        score = float(np.clip(score, 0, 2))
        if score < SMALL_MAX:
            tier, margin = "small", SMALL_MAX - score
        elif score < MEDIUM_MAX:
            tier, margin = "medium", min(score - SMALL_MAX, MEDIUM_MAX - score)
        else:
            tier, margin = "large", score - MEDIUM_MAX
        confidence = float(min(1.0, 0.5 + margin))
        return RouteDecision(tier, round(score, 3), round(confidence, 2),
                             {t: round(float(p), 3) for t, p in zip(TIERS, probs)}, reasons)
