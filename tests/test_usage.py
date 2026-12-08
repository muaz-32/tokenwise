import asyncio
import json

import httpx

from app.usage import SQLiteUsageStore, UpstashUsageStore, UsageTracker, is_bot

CHROME = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/130.0"


def test_bot_filter():
    assert is_bot("Googlebot/2.1") and is_bot("curl/8.5") and is_bot(None) and is_bot("Render/1.0")
    assert not is_bot(CHROME)


def _exercise(tracker: UsageTracker) -> dict:
    async def go():
        assert tracker.visit("1.1.1.1", CHROME, "home")
        tracker.visit("1.1.1.1", CHROME, "how")  # same visitor, second page
        tracker.visit("2.2.2.2", CHROME, "home")
        assert not tracker.visit("3.3.3.3", "Googlebot", "home")
        tracker.request({"cache": "miss", "tier": "small", "repo": None, "input_tokens": 100, "output_tokens": 50,
                         "naive_input_tokens": 100, "cost": 0.001, "baseline_cost": 0.01, "saved_cache": 0.0,
                         "saved_routing": 0.009, "saved_compression": 0.0}, guard_rejected=True)
        await tracker.flush()
        tracker.request({"cache": "semantic", "tier": None, "repo": "a/b", "input_tokens": 0, "output_tokens": 0,
                         "naive_input_tokens": 0, "cost": 0.0, "baseline_cost": 0.01, "saved_cache": 0.01,
                         "saved_routing": 0.0, "saved_compression": 0.0}, experiment=True)
        return await tracker.snapshot()
    return asyncio.run(go())


def _check(u: dict):
    assert u["page_views"] == 3 and u["visitors"] == 2
    assert u["questions"] == 2 and u["cache_hits"] == 1 and u["llm_calls"] == 1 and u["cache_hit_rate"] == 50.0
    assert u["guard_rejections"] == 1 and u["experiment_questions"] == 1 and u["repo_questions"] == 1
    assert u["tiers"]["small"] == 1
    assert abs(u["saved_usd"] - 0.019) < 1e-9 and u["saved_pct"] == 95.0
    assert u["daily"][-1]["questions"] == 2 and u["daily"][-1]["visitors"] == 2


def test_sqlite_tracker(db):
    _check(_exercise(UsageTracker(SQLiteUsageStore(db))))


class FakeUpstash:
    """Just enough of the Upstash REST pipeline API, with sets standing in for HyperLogLogs."""

    def __init__(self):
        self.data: dict = {}
        self.calls = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/pipeline" and request.headers["authorization"] == "Bearer tok"
        self.calls += 1
        out = []
        for cmd, *args in json.loads(request.content):
            d = self.data
            if cmd == "SET":
                if not (args[-1] == "NX" and args[0] in d):
                    d[args[0]] = args[1]
                out.append({"result": "OK"})
            elif cmd == "GET":
                out.append({"result": d.get(args[0])})
            elif cmd == "HINCRBYFLOAT":
                h = d.setdefault(args[0], {})
                h[args[1]] = h.get(args[1], 0.0) + float(args[2])
                out.append({"result": str(h[args[1]])})
            elif cmd == "HGETALL":
                flat = []
                for k, v in d.get(args[0], {}).items():
                    flat += [k, str(v)]
                out.append({"result": flat})
            elif cmd == "PFADD":
                d.setdefault(args[0], set()).update(args[1:])
                out.append({"result": 1})
            elif cmd == "PFCOUNT":
                out.append({"result": len(d.get(args[0], set()))})
            elif cmd == "EXPIRE":
                out.append({"result": 1})
            else:
                out.append({"error": f"unknown {cmd}"})
        return httpx.Response(200, json=out)


def test_upstash_tracker_and_durability():
    fake = FakeUpstash()
    store = UpstashUsageStore("https://example.upstash.io", "tok", transport=httpx.MockTransport(fake.handler))
    u = _exercise(UsageTracker(store))
    _check(u)
    assert u["storage"] == "upstash" and u["durable"]
    # A fresh tracker (a redeploy) still sees everything.
    again = UsageTracker(UpstashUsageStore("https://example.upstash.io", "tok",
                                           transport=httpx.MockTransport(fake.handler)))
    assert asyncio.run(again.snapshot())["questions"] == 2


def test_failed_flush_keeps_the_batch(db):
    class Flaky(SQLiteUsageStore):
        fail = True

        async def apply(self, *a):
            if self.fail:
                raise RuntimeError("network down")
            await super().apply(*a)

    store = Flaky(db)
    t = UsageTracker(store)
    t.add(questions=3)
    asyncio.run(t.flush())
    store.fail = False
    assert asyncio.run(t.snapshot())["questions"] == 3


def test_snapshot_outputs():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("usage_snapshot", Path(__file__).parent.parent / "scripts" / "usage_snapshot.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    u = {"questions": 1520, "visitors": 310, "page_views": 2048, "saved_pct": 97.6, "cache_hit_rate": 31.2,
         "since": "2026-12-09", "updated_at": "2026-12-20T03:17:00Z", "spent_usd": 0.000041, "baseline_usd": 3.5}
    b = mod.badges(u)
    assert b["questions"]["message"] == "1.5k" and b["saved"]["message"] == "98%" and b["visitors"]["schemaVersion"] == 1
    svg = mod.card(u)
    assert svg.startswith("<svg") and "1.5k" in svg and "$0.000041 spent vs $3.50" in svg
