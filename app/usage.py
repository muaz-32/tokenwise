"""Lifetime usage counters: page views, visitors, questions, money saved.

These are the numbers that prove the demo is used (for the landing page and a
portfolio). They differ from `metrics.py` in two ways:

* They survive redeploys when an Upstash Redis database is configured (free
  tier, HTTP API). Free hosts like Render wipe local disk on every deploy, so
  the SQLite fallback only counts since the last restart.
* They are aggregates only: no questions, no IPs. A visitor is counted as a
  salted hash of IP + user agent, stored in a HyperLogLog on Redis (which
  cannot be reversed or listed) or as a truncated hash in local SQLite.

Writes are buffered in memory and flushed in one batch every `flush_every`
seconds, so a page view or question never waits on the network and the free
Redis quota (500K commands a month) goes a long way.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import threading
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone

import httpx

from .db import Database

log = logging.getLogger("tokenwise")

# Crawlers, link previews, uptime monitors and scripts are not visitors.
_BOT = re.compile(
    r"bot|crawl|spider|slurp|preview|facebookexternalhit|embedly|monitor|uptime|pingdom|lighthouse|"
    r"headless|curl|wget|python|httpx|aiohttp|go-http|java/|okhttp|node-fetch|axios|scrapy|render", re.I)

COUNT_FIELDS = ("page_views", "page_views_home", "page_views_how", "questions", "llm_calls", "cache_hits",
                "guard_rejections", "experiment_questions", "repo_questions", "repos_indexed",
                "tier_small", "tier_medium", "tier_large", "tier_premium",
                "input_tokens", "output_tokens", "naive_input_tokens")
MONEY_FIELDS = ("cost", "baseline_cost", "saved_cache", "saved_routing", "saved_compression")


def is_bot(user_agent: str | None) -> bool:
    return not user_agent or bool(_BOT.search(user_agent))


def today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


# --------------------------------------------------------------------- stores
class SQLiteUsageStore:
    """Fallback store in the app's own database (resets when the disk does)."""

    kind = "sqlite"
    durable = False

    def __init__(self, db: Database):
        self.db = db
        db.execute("CREATE TABLE IF NOT EXISTS usage_totals (key TEXT PRIMARY KEY, value REAL NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS usage_daily (day TEXT NOT NULL, key TEXT NOT NULL, "
                   "value REAL NOT NULL, PRIMARY KEY (day, key))")
        db.execute("CREATE TABLE IF NOT EXISTS usage_visitors (day TEXT NOT NULL, h TEXT NOT NULL, "
                   "PRIMARY KEY (day, h))")
        db.execute("CREATE TABLE IF NOT EXISTS usage_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")

    async def apply(self, totals: dict, daily: dict, visitors: dict, since: str) -> None:
        db = self.db
        db.execute("INSERT OR IGNORE INTO usage_meta VALUES ('since', ?)", (since,))
        if totals:
            db.executemany("INSERT INTO usage_totals VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = value + "
                           "excluded.value", list(totals.items()))
        rows = [(d, k, v) for d, c in daily.items() for k, v in c.items()]
        if rows:
            db.executemany("INSERT INTO usage_daily VALUES (?, ?, ?) ON CONFLICT(day, key) DO UPDATE SET "
                           "value = value + excluded.value", rows)
        vrows = [(d, h) for d, hs in visitors.items() for h in hs]
        if vrows:
            db.executemany("INSERT OR IGNORE INTO usage_visitors VALUES (?, ?)", vrows)

    async def read(self, days: list[str]) -> dict:
        db = self.db
        since = db.query("SELECT value FROM usage_meta WHERE key = 'since'")
        totals = {r["key"]: r["value"] for r in db.query("SELECT key, value FROM usage_totals")}
        visitors = db.query("SELECT COUNT(DISTINCT h) n FROM usage_visitors")[0]["n"]
        marks = ",".join("?" * len(days))
        daily: dict[str, dict] = {d: {} for d in days}
        for r in db.query(f"SELECT day, key, value FROM usage_daily WHERE day IN ({marks})", tuple(days)):
            daily[r["day"]][r["key"]] = r["value"]
        for r in db.query(f"SELECT day, COUNT(*) n FROM usage_visitors WHERE day IN ({marks}) GROUP BY day",
                          tuple(days)):
            daily[r["day"]]["visitors"] = r["n"]
        return {"since": since[0]["value"] if since else None, "totals": totals, "visitors": visitors,
                "daily": daily}


class UpstashUsageStore:
    """Durable store on Upstash Redis via its REST API (no Redis client needed).

    Layout: hash `tw:totals`, hash `tw:day:<date>` (kept ~400 days),
    HyperLogLogs `tw:visitors` and `tw:visitors:<date>`, string `tw:since`.
    """

    kind = "upstash"
    durable = True

    def __init__(self, url: str, token: str, prefix: str = "tw", timeout_s: float = 8.0,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.url = url.rstrip("/")
        self.p = prefix
        self._client = httpx.AsyncClient(timeout=timeout_s, transport=transport,
                                         headers={"Authorization": f"Bearer {token}"})

    async def _pipeline(self, commands: list[list]) -> list:
        r = await self._client.post(f"{self.url}/pipeline", json=commands)
        r.raise_for_status()
        out = r.json()
        errors = [x["error"] for x in out if isinstance(x, dict) and x.get("error")]
        if errors:
            raise RuntimeError(f"Upstash error: {errors[0]}")
        return [x.get("result") if isinstance(x, dict) else x for x in out]

    async def apply(self, totals: dict, daily: dict, visitors: dict, since: str) -> None:
        p = self.p
        cmds: list[list] = [["SET", f"{p}:since", since, "NX"]]
        cmds += [["HINCRBYFLOAT", f"{p}:totals", k, repr(float(v))] for k, v in totals.items()]
        for d, c in daily.items():
            cmds += [["HINCRBYFLOAT", f"{p}:day:{d}", k, repr(float(v))] for k, v in c.items()]
            cmds.append(["EXPIRE", f"{p}:day:{d}", 400 * 86400])
        for d, hs in visitors.items():
            if hs:
                cmds.append(["PFADD", f"{p}:visitors", *hs])
                cmds.append(["PFADD", f"{p}:visitors:{d}", *hs])
                cmds.append(["EXPIRE", f"{p}:visitors:{d}", 400 * 86400])
        await self._pipeline(cmds)

    async def read(self, days: list[str]) -> dict:
        p = self.p
        cmds: list[list] = [["GET", f"{p}:since"], ["HGETALL", f"{p}:totals"], ["PFCOUNT", f"{p}:visitors"]]
        for d in days:
            cmds += [["HGETALL", f"{p}:day:{d}"], ["PFCOUNT", f"{p}:visitors:{d}"]]
        res = await self._pipeline(cmds)

        def as_dict(flat) -> dict:
            flat = flat or []
            return {flat[i]: float(flat[i + 1]) for i in range(0, len(flat) - 1, 2)}

        daily = {}
        for i, d in enumerate(days):
            row = as_dict(res[3 + 2 * i])
            row["visitors"] = int(res[4 + 2 * i] or 0)
            daily[d] = row
        return {"since": res[0], "totals": as_dict(res[1]), "visitors": int(res[2] or 0), "daily": daily}

    async def aclose(self) -> None:
        await self._client.aclose()


# --------------------------------------------------------------------- tracker
class UsageTracker:
    def __init__(self, store, salt: str = "tokenwise", flush_every: float = 30.0, cache_ttl: float = 60.0):
        self.store = store
        self.salt = salt
        self.flush_every = flush_every
        self.cache_ttl = cache_ttl
        self._lock = threading.Lock()
        self._totals: Counter = Counter()
        self._daily: dict[str, Counter] = defaultdict(Counter)
        self._visitors: dict[str, set] = defaultdict(set)
        self._raw: dict | None = None  # last read from the store
        self._raw_at = 0.0
        self._delta: Counter = Counter()  # flushed since that read, so totals stay live between reads
        self._since = today()
        self._task: asyncio.Task | None = None

    # -- recording (sync, never blocks on I/O) --------------------------------
    def add(self, **fields: float) -> None:
        day = today()
        with self._lock:
            for k, v in fields.items():
                if v:
                    self._totals[k] += v
                    self._daily[day][k] += v

    def visit(self, client_ip: str, user_agent: str | None, page: str) -> bool:
        """Count a page view; returns False (and counts nothing) for bots."""
        if is_bot(user_agent):
            return False
        h = hashlib.sha256(f"{self.salt}|{client_ip}|{user_agent}".encode()).hexdigest()[:16]
        self.add(page_views=1, **{f"page_views_{page}": 1})
        with self._lock:
            self._visitors[today()].add(h)
        return True

    def request(self, r: dict, *, experiment: bool = False, guard_rejected: bool = False) -> None:
        """Called once per answered question with the same fields as `Metrics.record`."""
        hit = r["cache"] != "miss"
        self.add(questions=1, cache_hits=int(hit), llm_calls=int(not hit),
                 guard_rejections=int(guard_rejected), experiment_questions=int(experiment),
                 repo_questions=int(bool(r.get("repo"))),
                 **({f"tier_{r['tier']}": 1} if not hit and r.get("tier") else {}),
                 input_tokens=r["input_tokens"], output_tokens=r["output_tokens"],
                 naive_input_tokens=r["naive_input_tokens"],
                 **{k: r[k] for k in MONEY_FIELDS})

    # -- persistence ------------------------------------------------------------
    async def flush(self) -> None:
        with self._lock:
            if not (self._totals or self._visitors):
                return
            totals, daily, visitors = self._totals, self._daily, self._visitors
            self._totals, self._daily, self._visitors = Counter(), defaultdict(Counter), defaultdict(set)
        try:
            await self.store.apply(dict(totals), {d: dict(c) for d, c in daily.items()},
                                   {d: sorted(v) for d, v in visitors.items()}, self._since)
            self._delta.update(totals)
        except Exception:
            log.warning("usage flush failed; will retry", exc_info=True)
            with self._lock:  # put the batch back so nothing is lost
                self._totals.update(totals)
                for d, c in daily.items():
                    self._daily[d].update(c)
                for d, v in visitors.items():
                    self._visitors[d] |= v

    async def run(self) -> None:
        while True:
            await asyncio.sleep(self.flush_every)
            await self.flush()

    def start(self) -> None:
        self._task = asyncio.get_running_loop().create_task(self.run())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
        await self.flush()
        if hasattr(self.store, "aclose"):
            await self.store.aclose()

    # -- reading ----------------------------------------------------------------
    async def snapshot(self, days: int = 30) -> dict:
        """Totals are live (store + anything recorded since); visitors and the daily series lag by <= cache_ttl."""
        now = time.monotonic()
        if self._raw is None or now - self._raw_at >= self.cache_ttl:
            await self.flush()
            end = date.fromisoformat(today())
            day_list = [(end - timedelta(days=i)).isoformat() for i in range(days - 1, -1, -1)]
            self._delta = Counter()
            self._raw, self._raw_at = await self.store.read(day_list), now
        with self._lock:
            totals = Counter(self._raw["totals"])
            totals.update(self._delta)
            totals.update(self._totals)
        return summarise({**self._raw, "totals": dict(totals)}, self.store)


def summarise(raw: dict, store) -> dict:
    t = raw["totals"]
    g = lambda k: t.get(k, 0.0)  # noqa: E731
    count = lambda k: int(round(g(k)))  # noqa: E731
    base, cost = g("baseline_cost"), g("cost")
    questions = count("questions")
    return {
        "since": raw.get("since") or today(),
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "storage": store.kind,
        "durable": store.durable,
        "page_views": count("page_views"),
        "visitors": int(raw["visitors"]),
        "questions": questions,
        "llm_calls": count("llm_calls"),
        "cache_hits": count("cache_hits"),
        "cache_hit_rate": round(count("cache_hits") / questions * 100, 1) if questions else 0.0,
        "guard_rejections": count("guard_rejections"),
        "experiment_questions": count("experiment_questions"),
        "repo_questions": count("repo_questions"),
        "repos_indexed": count("repos_indexed"),
        "spent_usd": round(cost, 6),
        "baseline_usd": round(base, 6),
        "saved_usd": round(base - cost, 6),
        "saved_pct": round((base - cost) / base * 100, 1) if base else 0.0,
        "saved_by": {k: round(g(f"saved_{k}"), 6) for k in ("cache", "routing", "compression")},
        "tiers": {k: count(f"tier_{k}") for k in ("small", "medium", "large", "premium")},
        "tokens": {"input": count("input_tokens"), "output": count("output_tokens"),
                   "naive_input": count("naive_input_tokens")},
        "daily": [{"date": d, "page_views": int(round(v.get("page_views", 0))), "visitors": int(v.get("visitors", 0)),
                   "questions": int(round(v.get("questions", 0))),
                   "saved_usd": round(v.get("baseline_cost", 0) - v.get("cost", 0), 6)}
                  for d, v in raw["daily"].items()],
    }


def make_tracker(settings, db: Database) -> UsageTracker:
    if settings.upstash_redis_rest_url and settings.upstash_redis_rest_token:
        store = UpstashUsageStore(settings.upstash_redis_rest_url, settings.upstash_redis_rest_token)
        log.info("usage counters: Upstash Redis (durable)")
    else:
        store = SQLiteUsageStore(db)
        log.info("usage counters: local SQLite (reset on redeploy; set UPSTASH_REDIS_REST_URL/TOKEN to keep them)")
    return UsageTracker(store, settings.usage_salt)
