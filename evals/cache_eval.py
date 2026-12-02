"""Offline semantic-cache evaluation (no API calls).

A cache hit is only good if the cached answer is right for the new question.
The labelled set has paraphrases (should hit) and hard negatives that look
almost identical but need a different answer (must NOT hit): different numbers,
negation, opposite verbs, swapped entities.

For each similarity threshold we measure, with and without the lexical guard:
* precision: of the hits served, how many were correct  (a false hit = wrong answer)
* recall:    of the true paraphrases, how many were served from cache  (= savings)

The threshold is chosen on a dev split as the lowest one with precision >= 0.98
(false hits are much worse than misses), then reported on the held-out test split.

Usage:  python -m evals.cache_eval [--embedder fastembed|hash]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from app.cache_guard import conflict
from app.config import Settings
from app.embeddings import make_embedder

HERE = Path(__file__).parent
MIN_PRECISION = 0.98


def score(rows: list[dict], sims: np.ndarray, threshold: float, guard: bool) -> dict:
    tp = fp = fn = 0
    false_hits = []
    for r, s in zip(rows, sims):
        hit = s >= threshold and (not guard or conflict(r["a"], r["b"]) is None)
        if hit and r["same"]:
            tp += 1
        elif hit:
            fp += 1
            false_hits.append({"a": r["a"], "b": r["b"], "similarity": round(float(s), 3)})
        elif r["same"]:
            fn += 1
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": precision, "recall": recall, "false_hits": false_hits, "tp": tp, "fp": fp, "fn": fn}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default="fastembed")
    args = ap.parse_args()

    s = Settings(embedder=args.embedder)
    emb = make_embedder(s.embedder, s.embedding_model)
    rows = [json.loads(line) for line in (HERE / "data" / "cache_pairs.jsonl").read_text().splitlines() if line]
    va, vb = emb.embed([r["a"] for r in rows]), emb.embed([r["b"] for r in rows])
    sims = np.sum(va * vb, axis=1)

    # Stratified split: alternate within each class so dev and test both get positives and negatives.
    dev_idx, test_idx = [], []
    for label in (True, False):
        idx = [i for i, r in enumerate(rows) if r["same"] is label]
        dev_idx += idx[0::2]
        test_idx += idx[1::2]
    pick = lambda ix: ([rows[i] for i in ix], sims[ix])  # noqa: E731

    thresholds = [round(t, 3) for t in np.arange(0.80, 0.991, 0.01)]
    sweep = []
    for t in thresholds:
        sweep.append({"threshold": t,
                      "no_guard": {k: v for k, v in score(rows, sims, t, False).items() if k != "false_hits"},
                      "guard": {k: v for k, v in score(rows, sims, t, True).items() if k != "false_hits"}})

    def choose(guard: bool) -> float:
        dev_rows, dev_sims = pick(dev_idx)
        ok = [t for t in thresholds if score(dev_rows, dev_sims, t, guard)["precision"] >= MIN_PRECISION]
        return min(ok) if ok else max(thresholds)

    test_rows, test_sims = pick(test_idx)
    result = {"n": len(rows), "positives": sum(r["same"] for r in rows), "min_precision": MIN_PRECISION,
              "embedder": args.embedder, "sweep": sweep}
    for name, guard in (("no_guard", False), ("guard", True)):
        t = choose(guard)
        result[name] = {"threshold": t, "test": score(test_rows, test_sims, t, guard),
                        "all": score(rows, sims, t, guard)}

    # Also report the configured production threshold on the full set.
    prod = s.cache_similarity_threshold
    result["configured"] = {"threshold": prod, "no_guard": score(rows, sims, prod, False),
                            "guard": score(rows, sims, prod, True)}

    out = HERE / "results" / "cache.json"
    out.write_text(json.dumps(result, indent=2))
    neg = sims[[i for i, r in enumerate(rows) if not r["same"]]]
    pos = sims[[i for i, r in enumerate(rows) if r["same"]]]
    print(f"pairs: {len(rows)}  paraphrase cosine median {np.median(pos):.3f}  "
          f"hard-negative cosine median {np.median(neg):.3f} (max {neg.max():.3f})")
    for name in ("no_guard", "guard"):
        r = result[name]
        print(f"{name:9s} chosen threshold {r['threshold']:.2f} -> test precision {r['test']['precision']:.1%}  "
              f"recall {r['test']['recall']:.1%}")
    c = result["configured"]
    print(f"configured threshold {prod}: precision {c['no_guard']['precision']:.1%} -> {c['guard']['precision']:.1%} "
          f"with guard; recall {c['no_guard']['recall']:.1%} -> {c['guard']['recall']:.1%}")
    for fh in c["guard"]["false_hits"]:
        print(f"  remaining false hit ({fh['similarity']}): {fh['a']}  ||  {fh['b']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
