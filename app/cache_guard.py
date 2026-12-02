"""Guard against semantic-cache false hits.

Sentence embeddings are great at "same meaning, different words" but weak at
"same words, different meaning": "What is 2+2?" vs "What is 2+3?", "how to
enable X" vs "how to disable X", "capital of Austria" vs "capital of Australia"
can all score above a cosine threshold. Serving a cached answer there is a
correctness bug, so before accepting a semantic hit we check, cheaply:

* numbers must match
* negation must match (one side says "not"/"never"/"without", the other doesn't)
* no antonym swap (enable/disable, add/remove, min/max, ...)
* no direction swap (same words, different order: "string to int" vs "int to string")
* named entities / code identifiers must appear on both sides (acronyms like ML count)
"""
from __future__ import annotations

import re

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*|\d+(?:\.\d+)?")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_NEGATION = {"not", "no", "never", "without", "cannot", "cant", "dont", "doesnt", "isnt", "arent", "wont",
             "shouldnt", "neither", "nor", "except", "avoid", "prevent", "stop"}
_ANTONYMS = [
    ("enable", "disable"), ("add", "remove"), ("increase", "decrease"), ("min", "max"), ("minimum", "maximum"),
    ("start", "stop"), ("install", "uninstall"), ("encrypt", "decrypt"), ("encode", "decode"), ("before", "after"),
    ("true", "false"), ("upload", "download"), ("import", "export"), ("open", "close"), ("push", "pull"),
    ("read", "write"), ("first", "last"), ("largest", "smallest"), ("fastest", "slowest"), ("best", "worst"),
    ("more", "less"), ("higher", "lower"), ("lock", "unlock"), ("show", "hide"), ("ascending", "descending"),
    ("sync", "async"), ("synchronous", "asynchronous"), ("input", "output"), ("server", "client"),
    ("advantages", "disadvantages"), ("pros", "cons"), ("inner", "outer"), ("left", "right"), ("serialize", "deserialize"),
    ("compress", "decompress"), ("zip", "unzip"), ("insert", "delete"), ("create", "delete"), ("buy", "sell"),
]
_ANTONYM_MAP: dict[str, set[str]] = {}
for _a, _b in _ANTONYMS:
    _ANTONYM_MAP.setdefault(_a, set()).add(_b)
    _ANTONYM_MAP.setdefault(_b, set()).add(_a)

_STOP_CAPS = {"i", "what", "how", "why", "where", "when", "which", "who", "is", "are", "can", "does", "do",
              "the", "a", "an", "in", "explain", "give", "write", "tell", "show", "list", "compare", "describe"}


_DIRECTIONAL = {"to", "from", "into", "than", "vs", "versus", "over", "before", "after"}


def _clean(text: str) -> str:
    text = re.sub(r"['’]s\b", "", text)  # possessive: "Java's" -> "Java"
    return re.sub(r"['’]", "", text)  # contractions: "don't" -> "dont"


def _words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(_clean(text))]


def _acronym_in(acr: str, words: list[str]) -> bool:
    """'ml' matches 'machine learning', 'k8s'-style tokens are left alone."""
    n = len(acr)
    return n >= 2 and any("".join(w[0] for w in words[i:i + n]) == acr for i in range(len(words) - n + 1))


def _entities(text: str) -> set[str]:
    """Proper nouns (capitalised, not sentence-initial), identifiers and code-ish tokens."""
    out = set()
    tokens = _WORD.findall(_clean(text))
    for i, tok in enumerate(tokens):
        low = tok.lower()
        if low in _STOP_CAPS:
            continue
        is_ident = "_" in tok or "." in tok.strip(".") or re.search(r"[a-z][A-Z]", tok)
        is_proper = tok[0].isupper() and i > 0
        if is_ident or is_proper or (tok.isupper() and len(tok) > 1):
            out.add(low.strip("."))
    return out


def conflict(new_q: str, cached_q: str) -> str | None:
    """Return a human-readable reason if the two questions must not share an answer."""
    nums_a, nums_b = _NUMBER.findall(new_q), _NUMBER.findall(cached_q)
    if nums_a != nums_b:  # order matters: "10 - 3" is not "3 - 10"
        return f"numbers differ ({', '.join(nums_a) or '–'} vs {', '.join(nums_b) or '–'})"

    wa, wb = _words(new_q), _words(cached_q)
    sa, sb = set(wa), set(wb)
    neg_a, neg_b = sa & _NEGATION, sb & _NEGATION
    if bool(neg_a) != bool(neg_b):
        return f"negation differs ('{next(iter(neg_a or neg_b))}')"

    for w in sa - sb:
        clash = _ANTONYM_MAP.get(w, set()) & (sb - sa)
        if clash:
            return f"opposite meaning ('{w}' vs '{next(iter(clash))}')"

    # Same words, different order around a directional word: "string to int" vs "int to string".
    if sorted(wa) == sorted(wb) and wa != wb and sa & _DIRECTIONAL:
        return "same words in a different order (direction differs)"

    for ents, other, side in ((_entities(new_q), wb, "new"), (_entities(cached_q), wa, "cached")):
        missing = sorted(e for e in ents if e not in other and not _acronym_in(e, other))
        if missing:
            return f"different subject ('{missing[0]}' only in the {side} question)"
    return None
