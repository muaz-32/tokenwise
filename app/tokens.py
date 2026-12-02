"""Cheap, dependency-free token estimation.

Providers report exact usage after a call; this estimator is used *before* a
call (budgeting context, choosing a tier) and for the "uncompressed baseline".
~4 chars/token is the usual rule of thumb for English and code with BPE
tokenizers; we count whitespace-separated runs too so dense code isn't undercounted.
"""
from __future__ import annotations

import re

_PIECE = re.compile(r"\w+|[^\w\s]")


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    by_chars = len(text) / 4
    by_pieces = len(_PIECE.findall(text)) * 0.75
    return max(1, int(round(max(by_chars, by_pieces))))
