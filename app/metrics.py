"""Per-request cost/latency log and the aggregates behind the savings dashboard."""
from __future__ import annotations

import time

from .db import Database


class Metrics:
    def __init__(self, db: Database):
        self.db = db

    def record(self, **r) -> None:
        self.db.execute(
            "INSERT INTO requests (ts, mode, repo, tier, model_id, cache, input_tokens, output_tokens,"
            " naive_input_tokens, cost, baseline_cost, saved_cache, saved_routing, saved_compression,"
            " latency_ms, ttft_ms, ok) VALUES (:ts,:mode,:repo,:tier,:model_id,:cache,:input_tokens,:output_tokens,"
            " :naive_input_tokens,:cost,:baseline_cost,:saved_cache,:saved_routing,:saved_compression,"
            " :latency_ms,:ttft_ms,:ok)",
            {"ts": time.time(), **r},
        )

    def summary(self) -> dict:
        t = self.db.query(
            "SELECT COUNT(*) n, COALESCE(SUM(cost),0) cost, COALESCE(SUM(baseline_cost),0) base,"
            " COALESCE(SUM(saved_cache),0) sc, COALESCE(SUM(saved_routing),0) sr,"
            " COALESCE(SUM(saved_compression),0) sp, COALESCE(SUM(cache != 'miss'),0) hits,"
            " COALESCE(SUM(input_tokens),0) tin, COALESCE(SUM(output_tokens),0) tout,"
            " COALESCE(SUM(naive_input_tokens),0) nin, COALESCE(AVG(latency_ms),0) lat"
            " FROM requests WHERE ok = 1"
        )[0]
        n = t["n"]
        lat_rows = [r["latency_ms"] for r in self.db.query(
            "SELECT latency_ms FROM requests WHERE ok = 1 ORDER BY latency_ms")]
        ttft_rows = [r["ttft_ms"] for r in self.db.query(
            "SELECT ttft_ms FROM requests WHERE ok = 1 AND cache = 'miss' AND ttft_ms > 0 ORDER BY ttft_ms")]
        cache_lat = self.db.query("SELECT AVG(latency_ms) v FROM requests WHERE ok=1 AND cache != 'miss'")[0]["v"]
        miss_lat = self.db.query("SELECT AVG(latency_ms) v FROM requests WHERE ok=1 AND cache = 'miss'")[0]["v"]
        tiers = {r["tier"] or "cache": r["c"] for r in self.db.query(
            "SELECT CASE WHEN cache != 'miss' THEN 'cache' ELSE tier END tier, COUNT(*) c"
            " FROM requests WHERE ok = 1 GROUP BY 1")}
        models = [dict(r) for r in self.db.query(
            "SELECT model_id, COUNT(*) calls, SUM(cost) cost FROM requests WHERE ok=1 AND cache='miss'"
            " GROUP BY model_id ORDER BY calls DESC")]
        last = self.db.query(
            "SELECT cost, baseline_cost FROM (SELECT id, cost, baseline_cost FROM requests WHERE ok=1"
            " ORDER BY id DESC LIMIT 300) ORDER BY id")
        series, ca, cb = [], 0.0, 0.0
        for r in last:
            ca += r["cost"]
            cb += r["baseline_cost"]
            series.append({"actual": ca, "baseline": cb})
        recent = [dict(r) for r in self.db.query(
            "SELECT ts, mode, repo, tier, model_id, cache, input_tokens, output_tokens, cost, baseline_cost,"
            " latency_ms, ttft_ms FROM requests WHERE ok=1 ORDER BY id DESC LIMIT 15")]
        saved = t["base"] - t["cost"]
        return {
            "requests": n,
            "cost": t["cost"],
            "baseline_cost": t["base"],
            "saved": saved,
            "saved_pct": (saved / t["base"] * 100) if t["base"] else 0.0,
            "saved_by": {"cache": t["sc"], "routing": t["sr"], "compression": t["sp"]},
            "cache_hit_rate": (t["hits"] / n * 100) if n else 0.0,
            "tokens": {"input": t["tin"], "output": t["tout"], "naive_input": t["nin"]},
            "latency": {
                "avg": t["lat"],
                "p50": lat_rows[len(lat_rows) // 2] if lat_rows else 0,
                "p95": lat_rows[min(len(lat_rows) - 1, int(len(lat_rows) * 0.95))] if lat_rows else 0,
                "cache_avg": cache_lat or 0,
                "miss_avg": miss_lat or 0,
                "ttft_p50": ttft_rows[len(ttft_rows) // 2] if ttft_rows else 0,
            },
            "tiers": tiers,
            "models": models,
            "series": series,
            "recent": recent,
        }
