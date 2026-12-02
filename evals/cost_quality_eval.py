"""Live cost-vs-quality evaluation (needs at least one provider API key).

For each prompt in the router test split:
  A = answer via the router ("auto" mode)
  B = answer via the strongest available model ("premium" mode)
A judge model (the strongest available) scores both answers 1-10, blind and in
random order. Reports quality retention = mean(A) / mean(B) and the cost
reduction of A vs B, measured from real token usage.

Usage:  python -m evals.cost_quality_eval [--limit 20]
Cost: roughly 3 model calls per prompt; on free tiers this is $0.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import tempfile
from pathlib import Path

from app.config import Settings
from app.db import Database
from app.embeddings import make_embedder
from app.gateway import Gateway

HERE = Path(__file__).parent

JUDGE_SYSTEM = (
    "You are a strict grader. Score each answer to the user's question from 1 (useless or wrong) to 10 "
    "(correct, complete, clear). Judge correctness first, then completeness. Length alone is not quality. "
    'Reply with JSON only: {"answer_1": <int>, "answer_2": <int>}'
)


async def judge(gw: Gateway, question: str, a: str, b: str, flip: bool) -> tuple[int, int] | None:
    first, second = (b, a) if flip else (a, b)
    user = f"Question:\n{question}\n\nAnswer 1:\n{first}\n\nAnswer 2:\n{second}"
    _, res, _ = await gw._call("premium", JUDGE_SYSTEM, user)
    m = re.search(r"\{.*?\}", res.text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        s1, s2 = int(d["answer_1"]), int(d["answer_2"])
    except (ValueError, KeyError, TypeError):
        return None
    return (s2, s1) if flip else (s1, s2)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=20)
    args = ap.parse_args()

    s = Settings(data_dir=Path(tempfile.mkdtemp()), preload_repos="",
                 rate_limit_per_minute=10_000, rate_limit_per_day=10_000)
    gw = Gateway(s, Database(s.data_dir / "eval.db"), make_embedder(s.embedder, s.embedding_model))
    if gw.demo_mode:
        raise SystemExit("No provider API key configured; set GROQ_API_KEY (free) and retry.")

    rows = [json.loads(line) for line in (HERE / "data" / "router_labels.jsonl").read_text().splitlines() if line]
    rows = rows[1::2][: args.limit]  # router test split
    rng = random.Random(0)
    results = []
    for i, r in enumerate(rows, 1):
        q = r["q"]
        a = await gw.ask(q, mode="auto", client_ip=f"eval-a-{i}")
        b = await gw.ask(q, mode="premium", client_ip=f"eval-b-{i}")
        scores = await judge(gw, q, a["answer"], b["answer"], flip=rng.random() < 0.5)
        if scores is None:
            print(f"[{i}] judge output unparseable, skipped")
            continue
        results.append({"q": q, "label": r["tier"], "auto_tier": a["trace"]["model"]["tier"],
                        "auto_model": a["trace"]["model"]["id"], "premium_model": b["trace"]["model"]["id"],
                        "auto_score": scores[0], "premium_score": scores[1],
                        "auto_cost": a["trace"]["cost"]["actual"], "premium_cost": b["trace"]["cost"]["actual"]})
        print(f"[{i}/{len(rows)}] {scores[0]:>2} vs {scores[1]:>2}  {a['trace']['model']['id']:<24} {q[:60]}")
        await asyncio.sleep(1.0)  # stay polite with free-tier rate limits

    if not results:
        raise SystemExit("No results")
    auto_q = sum(x["auto_score"] for x in results) / len(results)
    prem_q = sum(x["premium_score"] for x in results) / len(results)
    auto_c = sum(x["auto_cost"] for x in results)
    prem_c = sum(x["premium_cost"] for x in results)
    summary = {
        "n": len(results), "auto_mean_score": auto_q, "premium_mean_score": prem_q,
        "quality_retention": auto_q / prem_q if prem_q else 0, "auto_cost": auto_c, "premium_cost": prem_c,
        "cost_reduction": 1 - auto_c / prem_c if prem_c else 0,
        "win_or_tie_rate": sum(x["auto_score"] >= x["premium_score"] for x in results) / len(results),
        "rows": results,
    }
    out = HERE / "results" / "cost_quality.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"\nquality retention {summary['quality_retention']:.1%}  (auto {auto_q:.2f} vs premium {prem_q:.2f})")
    print(f"cost reduction    {summary['cost_reduction']:.1%}  (${auto_c:.5f} vs ${prem_c:.5f})")
    print(f"auto >= premium on {summary['win_or_tie_rate']:.0%} of prompts\nwrote {out}")


if __name__ == "__main__":
    asyncio.run(main())
