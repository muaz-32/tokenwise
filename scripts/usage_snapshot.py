"""Snapshot the live site's usage counters into static files for a portfolio or README.

Run daily by .github/workflows/usage-snapshot.yml, which commits the output to the
`metrics` branch. Static files load instantly and never wake the (free, sleeping)
host, unlike calling /api/usage from every portfolio visit.

Writes into --out:
  usage.json          the full /api/usage response
  history.csv         one row per day (appended)
  badges/*.json       shields.io endpoint badges
  card.svg            a summary card to embed as an image

Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.request
from html import escape
from pathlib import Path


def fetch(url: str, attempts: int = 4, timeout: float = 100) -> dict:
    """The free host sleeps when idle and takes about a minute to wake, so allow for that."""
    last = None
    for i in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "tokenwise-usage-snapshot"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001 - retry anything; report the last error
            last = e
            print(f"attempt {i + 1} failed: {e}", file=sys.stderr)
            time.sleep(15)
    raise SystemExit(f"could not fetch {url}: {last}")


def compact(n: float) -> str:
    for size, suffix in ((1e6, "M"), (1e3, "k")):
        if n >= size:
            v = n / size
            return f"{v:.1f}".rstrip("0").rstrip(".") + suffix
    return str(int(n))


def money(v: float) -> str:
    if v >= 100:
        return f"${v:,.0f}"
    if v >= 1:
        return f"${v:,.2f}"
    if v >= 0.01:
        return f"${v:.3f}"
    return f"${v:.6f}".rstrip("0") if v else "$0"


def badges(u: dict) -> dict[str, dict]:
    def b(label: str, message: str, color: str = "f5a524") -> dict:
        return {"schemaVersion": 1, "label": label, "message": message, "color": color, "labelColor": "111419"}
    return {
        "questions": b("questions answered", compact(u["questions"])),
        "visitors": b("visitors", compact(u["visitors"])),
        "page-views": b("page views", compact(u["page_views"])),
        "saved": b("saved vs claude opus", f"{u['saved_pct']:.0f}%"),
        "cache": b("answered from cache", f"{u['cache_hit_rate']:.0f}%"),
    }


def card(u: dict) -> str:
    """A 760x200 summary card in the site's console style (dark)."""
    stats = [
        (compact(u["visitors"]), "visitors"),
        (compact(u["questions"]), "questions answered"),
        (f"{u['saved_pct']:.0f}%", "saved vs claude opus"),
        (f"{u['cache_hit_rate']:.0f}%", "answered from cache"),
    ]
    cells = []
    for i, (value, label) in enumerate(stats):
        x = 32 + i * 180
        color = "#f5a524" if i == 2 else "#e4e8ee"
        cells.append(f'<text x="{x}" y="118" font-size="34" font-weight="700" fill="{color}">{escape(value)}</text>'
                     f'<text x="{x}" y="146" font-size="13" fill="#808a98">{escape(label)}</text>')
    foot = (f"since {u['since']} · {money(u['spent_usd'])} spent vs {money(u['baseline_usd'])} at list prices"
            f" · updated {u['updated_at'][:10]}")
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="760" height="200" viewBox="0 0 760 200" role="img" aria-label="TokenWise usage: {escape(', '.join(f'{v} {l}' for v, l in stats))}">
  <rect x="0.5" y="0.5" width="759" height="199" rx="12" fill="#0b0d10" stroke="#252a33"/>
  <g font-family="JetBrains Mono, ui-monospace, SFMono-Regular, Menlo, monospace">
    <text x="32" y="48" font-size="17" font-weight="700" fill="#e4e8ee"><tspan fill="#f5a524">❯ </tspan>tokenwise</text>
    <text x="728" y="48" font-size="12" fill="#808a98" text-anchor="end">// live usage</text>
    {''.join(cells)}
    <text x="32" y="180" font-size="11.5" fill="#808a98">{escape(foot)}</text>
  </g>
</svg>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="https://tokenwise-a6nh.onrender.com")
    ap.add_argument("--out", type=Path, default=Path("metrics-out"))
    args = ap.parse_args()

    u = fetch(args.url.rstrip("/") + "/api/usage")
    out: Path = args.out
    (out / "badges").mkdir(parents=True, exist_ok=True)
    (out / "usage.json").write_text(json.dumps(u, indent=2) + "\n")
    for name, data in badges(u).items():
        (out / "badges" / f"{name}.json").write_text(json.dumps(data) + "\n")
    (out / "card.svg").write_text(card(u))

    hist = out / "history.csv"
    fields = ["date", "page_views", "visitors", "questions", "cache_hits", "saved_usd", "saved_pct"]
    rows = list(csv.DictReader(hist.open())) if hist.exists() else []
    row = {"date": u["updated_at"][:10], **{k: u[k] for k in fields[1:]}}
    rows = [r for r in rows if r["date"] != row["date"]] + [row]
    with hist.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"snapshot: {u['questions']} questions, {u['visitors']} visitors, {u['saved_pct']}% saved "
          f"(storage: {u['storage']})")


if __name__ == "__main__":
    main()
