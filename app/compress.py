"""Context compression for RAG prompts.

Input tokens dominate the cost of retrieval-augmented answers, so before the
prompt is built we:
1. drop low-relevance hits (fused score far below the best hit),
2. merge overlapping / adjacent chunks from the same file (no duplicated lines),
3. squeeze whitespace (blank-line runs, trailing spaces, common indentation),
4. fill a hard token budget in rank order; hits that don't fit in full are
   reduced to their signature line so the model still knows they exist.
"""
from __future__ import annotations

import textwrap
from dataclasses import dataclass

from .rag.index import Hit
from .tokens import estimate_tokens

RELEVANCE_FLOOR = 0.4


@dataclass
class Span:
    path: str
    symbol: str
    start: int
    end: int
    lines: list[str]
    rank: int


@dataclass
class CompressedContext:
    text: str
    citations: list[dict]
    naive_tokens: int
    tokens: int
    dropped: int
    merged: int
    signatures_only: int


def _naive(hits: list[Hit]) -> str:
    return "\n\n".join(f"### {h.path} (lines {h.start_line}-{h.end_line})\n{h.text}" for h in hits)


def _squeeze(lines: list[str]) -> str:
    out, blank = [], 0
    for ln in lines:
        ln = ln.rstrip()
        blank = blank + 1 if not ln else 0
        if blank <= 1:
            out.append(ln)
    return textwrap.dedent("\n".join(out)).strip("\n")


def compress(hits: list[Hit], budget_tokens: int) -> CompressedContext:
    naive_tokens = estimate_tokens(_naive(hits))
    if not hits:
        return CompressedContext("", [], 0, 0, 0, 0, 0)

    top = hits[0].score
    kept = [h for h in hits if h.score >= top * RELEVANCE_FLOOR]
    dropped = len(hits) - len(kept)

    # Merge overlapping/adjacent spans per file, remembering the best rank.
    spans: list[Span] = []
    merged = 0
    for rank, h in enumerate(kept):
        lines = h.text.splitlines()
        for s in spans:
            if s.path == h.path and h.start_line <= s.end + 2 and h.end_line >= s.start - 2:
                if h.start_line < s.start:
                    s.lines = lines[: s.start - h.start_line] + s.lines
                    s.start = h.start_line
                if h.end_line > s.end:
                    s.lines = s.lines + lines[len(lines) - (h.end_line - s.end):]
                    s.end = h.end_line
                if s.symbol != h.symbol and h.symbol not in s.symbol:
                    s.symbol = f"{s.symbol}, {h.symbol}"
                merged += 1
                break
        else:
            spans.append(Span(h.path, h.symbol, h.start_line, h.end_line, lines, rank))

    parts, citations, used, sig_only = [], [], 0, 0
    for s in sorted(spans, key=lambda s: s.rank):
        header = f"### {s.path}:{s.start}-{s.end} ({s.symbol[:60]})"
        body = _squeeze(s.lines)
        block = f"{header}\n{body}"
        cost = estimate_tokens(block)
        if used + cost <= budget_tokens:
            parts.append(block)
            used += cost
            citations.append({"path": s.path, "symbol": s.symbol, "start": s.start, "end": s.end, "full": True})
            continue
        first = next((ln.strip() for ln in s.lines if ln.strip()), "")
        stub = f"{header}\n{first[:160]}  # … (truncated to save tokens)"
        stub_cost = estimate_tokens(stub)
        if used + stub_cost <= budget_tokens:
            parts.append(stub)
            used += stub_cost
            sig_only += 1
            citations.append({"path": s.path, "symbol": s.symbol, "start": s.start, "end": s.end, "full": False})

    text = "\n\n".join(parts)
    return CompressedContext(text, citations, naive_tokens, estimate_tokens(text), dropped, merged, sig_only)
