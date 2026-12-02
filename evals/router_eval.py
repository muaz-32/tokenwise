"""Offline router evaluation (no API calls, no cost).

Scores the complexity router on a held-out labelled set and reports:
* accuracy and a confusion matrix
* under-routing rate: sent to a cheaper tier than needed (quality risk)
* over-routing rate: sent to a pricier tier than needed (wasted money)
* blended price per 1M tokens vs. always using the large tier

Usage:  python -m evals.router_eval [--embedder hash|fastembed] [--sweep]
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

from app import router as router_mod
from app.catalog import TIERS, models_for_tier
from app.config import Settings
from app.embeddings import make_embedder
from app.router import ComplexityRouter

HERE = Path(__file__).parent
CONTEXT_HINTS = ("this repo", "this code", "this project", "this model", "this autograd", "in this", "here",
                 "this codebase", "training loop", "defined", "which file", "which function", "where is")


def blended_price(tiers: list[str]) -> float:
    """Average $/1M tokens (input+output averaged) for the routed tiers' first model."""
    price = {t: (models_for_tier(t)[0].input_per_m + models_for_tier(t)[0].output_per_m) / 2 for t in TIERS}
    return sum(price[t] for t in tiers) / len(tiers)


def evaluate(router: ComplexityRouter, rows: list[dict]) -> dict:
    preds = []
    for r in rows:
        has_ctx = any(h in r["q"].lower() for h in CONTEXT_HINTS)
        preds.append(router.route(r["q"], has_context=has_ctx).tier)
    gold = [r["tier"] for r in rows]
    n = len(rows)
    correct = sum(p == g for p, g in zip(preds, gold))
    under = sum(TIERS.index(p) < TIERS.index(g) for p, g in zip(preds, gold))
    over = sum(TIERS.index(p) > TIERS.index(g) for p, g in zip(preds, gold))
    confusion = {g: {p: 0 for p in TIERS} for g in TIERS}
    for p, g in zip(preds, gold):
        confusion[g][p] += 1
    routed, always_large = blended_price(preds), blended_price(["large"] * n)
    return {
        "n": n,
        "accuracy": correct / n,
        "under_routing": under / n,
        "over_routing": over / n,
        "confusion": confusion,
        "blended_price_per_m": routed,
        "always_large_price_per_m": always_large,
        "price_reduction_vs_large": 1 - routed / always_large,
        "errors": [{"q": r["q"], "gold": g, "pred": p} for r, p, g in zip(rows, preds, gold) if p != g],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default="fastembed")
    ap.add_argument("--sweep", action="store_true", help="grid-search the tier thresholds")
    args = ap.parse_args()

    s = Settings(embedder=args.embedder)
    rows = [json.loads(line) for line in (HERE / "data" / "router_labels.jsonl").read_text().splitlines() if line]
    # Deterministic split: thresholds are tuned on dev, the headline number is test.
    dev, test = rows[0::2], rows[1::2]
    t0 = time.time()
    router = ComplexityRouter(make_embedder(s.embedder, s.embedding_model))

    if args.sweep:
        grid = []
        for lo, hi in itertools.product([x / 20 for x in range(0, 24)], [x / 20 for x in range(16, 40)]):
            if hi <= lo + 0.2:
                continue
            router_mod.SMALL_MAX, router_mod.MEDIUM_MAX = lo, hi
            m = evaluate(router, dev)
            # Prefer accuracy, then penalise under-routing (quality risk) twice as much as over-routing.
            grid.append(((round(m["accuracy"] - 0.5 * m["under_routing"], 4), -m["over_routing"]), lo, hi, m))
        best_key = max(g[0] for g in grid)
        plateau = [g for g in grid if g[0] == best_key]
        # Many threshold pairs tie on a small dev set; take the centre of the plateau
        # (largest margin either side) instead of its edge, which generalises better.
        c_lo = sorted(g[1] for g in plateau)[len(plateau) // 2]
        c_hi = sorted(g[2] for g in plateau)[len(plateau) // 2]
        _, lo, hi, m = min(plateau, key=lambda g: (g[1] - c_lo) ** 2 + (g[2] - c_hi) ** 2)
        print(f"plateau of {len(plateau)} equally good pairs; centre: SMALL_MAX={lo} MEDIUM_MAX={hi} "
              f"dev accuracy={m['accuracy']:.1%} under={m['under_routing']:.1%}")
        return

    res = evaluate(router, test)
    res["dev_accuracy"] = evaluate(router, dev)["accuracy"]
    res["split"] = "test (held-out half; thresholds tuned on the other half)"
    res["embedder"] = args.embedder
    res["seconds"] = round(time.time() - t0, 2)
    out = HERE / "results" / "router.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"router accuracy      test {res['accuracy']:.1%} (n={res['n']})   dev {res['dev_accuracy']:.1%}")
    print(f"under-routing        {res['under_routing']:.1%}   over-routing {res['over_routing']:.1%}")
    print(f"blended $/1M tokens  {res['blended_price_per_m']:.3f} vs always-large "
          f"{res['always_large_price_per_m']:.3f}  ->  {res['price_reduction_vs_large']:.0%} cheaper")
    for e in res["errors"]:
        print(f"  miss: [{e['gold']}->{e['pred']}] {e['q'][:90]}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
