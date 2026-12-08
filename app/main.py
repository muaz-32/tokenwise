"""FastAPI app: JSON API + the single-page UI."""
from __future__ import annotations

import html
import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .catalog import CATALOG, get_model
from .config import get_settings
from .db import Database
from .embeddings import make_embedder
from .gateway import MODES, Gateway, StreamFailed
from .rag.github import RepoError, parse_repo
from .ratelimit import RateLimited
from .usage import make_tracker

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("tokenwise")

STATIC = Path(__file__).parent / "static"
EVAL_RESULTS = Path(__file__).parent.parent / "evals" / "results"


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    db = Database(s.data_dir / "tokenwise.db")
    usage = make_tracker(s, db)
    gw = Gateway(s, db, make_embedder(s.embedder, s.embedding_model, s.embed_batch_size, s.embed_threads), usage)
    app.state.gw = gw
    usage.start()
    log.info("gateway ready (demo_mode=%s, models=%s)", gw.demo_mode, [m.id for m in gw.available_models()])
    for repo in filter(None, (r.strip() for r in s.preload_repos.split(","))):
        try:
            gw.request_index(repo, client_ip="__preload__")
        except Exception:  # never block startup on a preload
            log.exception("preload of %s failed", repo)
    yield
    await usage.stop()  # flush buffered counters before the host shuts down


app = FastAPI(title="TokenWise", lifespan=lifespan)


def client_ip(request: Request) -> str:
    if get_settings().trust_proxy_headers:
        fwd = request.headers.get("x-forwarded-for")
        if fwd:
            return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


@app.exception_handler(RateLimited)
async def _rate_limited(_: Request, e: RateLimited):
    return JSONResponse({"detail": str(e), "retry_after": e.retry_after}, status_code=429,
                        headers={"Retry-After": str(int(e.retry_after) + 1)})


class AskBody(BaseModel):
    question: str = Field(..., max_length=8000)
    repo: str | None = None
    mode: str = "auto"
    cache_scope: str | None = Field(None, max_length=32)


class PreviewBody(BaseModel):
    question: str = Field(..., max_length=2000)


class RepoBody(BaseModel):
    url: str = Field(..., max_length=300)


@app.get("/api/health")
async def health():
    return {"ok": True}


@app.get("/api/config")
async def config(request: Request):
    gw: Gateway = request.app.state.gw
    s = get_settings()
    return {
        "demo_mode": gw.demo_mode,
        "modes": MODES,
        "baseline": {"id": gw.baseline.id, "label": gw.baseline.label, "input_per_m": gw.baseline.input_per_m,
                     "output_per_m": gw.baseline.output_per_m},
        "models": [{"id": m.id, "label": m.label, "tier": m.tier, "provider": m.provider,
                    "input_per_m": m.input_per_m, "output_per_m": m.output_per_m} for m in gw.available_models()],
        "featured_repos": [r.strip() for r in s.preload_repos.split(",") if r.strip()],
        "limits": {"per_minute": s.rate_limit_per_minute, "per_day": s.rate_limit_per_day},
        "cache_threshold": s.cache_similarity_threshold,
        "source_url": s.source_url,
    }


@app.post("/api/ask")
async def ask(body: AskBody, request: Request):
    """One JSON response (for scripts/curl). The UI uses /api/ask/stream."""
    gw: Gateway = request.app.state.gw
    try:
        return await gw.ask(body.question, body.repo or None, body.mode, client_ip(request), body.cache_scope)
    except (ValueError, RepoError) as e:
        raise HTTPException(400, str(e))
    except StreamFailed as e:
        raise HTTPException(e.status, str(e))


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, separators=(',', ':'))}\n\n"


@app.post("/api/ask/stream")
async def ask_stream(body: AskBody, request: Request):
    """Server-Sent Events: pipeline stages, answer tokens, then the full trace."""
    gw: Gateway = request.app.state.gw
    events = gw.ask_stream(body.question, body.repo or None, body.mode, client_ip(request), body.cache_scope)
    try:
        # Prime the generator: validation and rate limits raise before the first
        # event, so they still become normal 400/429 responses instead of a stream.
        first = await events.__anext__()
    except (ValueError, RepoError) as e:
        raise HTTPException(400, str(e))

    async def gen():
        yield _sse(first)
        try:
            async for ev in events:
                if await request.is_disconnected():
                    break
                yield _sse(ev)
        except Exception:  # never leave the client hanging on an internal error
            log.exception("stream failed")
            yield _sse({"type": "error", "status": 500, "message": "Internal error"})
        finally:
            await events.aclose()

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/route-preview")
async def route_preview(body: PreviewBody, request: Request):
    return request.app.state.gw.estimate_preview(body.question, client_ip(request))


@app.post("/api/repos")
async def add_repo(body: RepoBody, request: Request):
    try:
        return request.app.state.gw.request_index(body.url, client_ip(request))
    except RepoError as e:
        raise HTTPException(400, str(e))


@app.get("/api/repos")
async def list_repos(request: Request):
    return request.app.state.gw.list_repos()


@app.get("/api/repos/{owner}/{name}")
async def repo_status(owner: str, name: str, request: Request):
    try:
        repo_id = parse_repo(f"{owner}/{name}")
    except RepoError as e:
        raise HTTPException(400, str(e))
    status = request.app.state.gw.repo_status(repo_id)
    if not status:
        raise HTTPException(404, "Unknown repo")
    return status


@app.get("/api/stats")
async def stats(request: Request):
    gw: Gateway = request.app.state.gw
    out = gw.metrics.summary()
    out["cache_entries"] = gw.cache.size()
    out["baseline_model"] = gw.baseline.label
    return out


@app.get("/api/evals")
async def evals():
    out = {}
    for name in ("router", "cache", "retrieval", "cost_quality"):
        p = EVAL_RESULTS / f"{name}.json"
        if p.exists():
            out[name] = json.loads(p.read_text())
    return out


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/api/usage")
async def usage(request: Request):
    """Public lifetime usage totals (no questions, no IPs). CORS-open so a portfolio can read it."""
    data = await request.app.state.gw.usage.snapshot()
    return JSONResponse(data, headers={"Access-Control-Allow-Origin": "*", "Cache-Control": "no-cache"})


# ---------------------------------------------------------------- pages & SEO
PAGES = {"home": "index.html", "how": "how-it-works.html"}
BUILT = datetime.now(timezone.utc).date().isoformat()


def _models_rows() -> str:
    rows = []
    for m in [*CATALOG[:-1], get_model(get_settings().baseline_model)]:
        tier = "baseline" if m.tier == "premium" else m.tier
        rows.append(f'<tr><td><span class="tag {tier}">{tier}</span></td><td>{html.escape(m.label)}</td>'
                    f'<td class="num">{m.input_per_m:.2f}</td><td class="num">{m.output_per_m:.2f}</td></tr>')
    return "\n".join(rows)


@lru_cache
def render_page(name: str) -> str:
    """Fill the few server-side placeholders, so crawlers get complete HTML without running JS."""
    s = get_settings()
    meta = []
    if s.google_site_verification:
        meta.append(f'<meta name="google-site-verification" content="{html.escape(s.google_site_verification)}" />')
    if s.bing_site_verification:
        meta.append(f'<meta name="msvalidate.01" content="{html.escape(s.bing_site_verification)}" />')
    out = (STATIC / PAGES[name]).read_text()
    for key, value in {
        "{{BASE_URL}}": s.public_url.rstrip("/"),
        "{{SOURCE_URL}}": s.source_url,
        "{{AUTHOR_NAME}}": html.escape(s.author_name),
        "{{AUTHOR_URL}}": s.author_url,
        "{{VERIFY_META}}": "\n  ".join(meta),
        "{{MODELS_ROWS}}": _models_rows(),
        "{{CACHE_THRESHOLD}}": f"{s.cache_similarity_threshold:.2f}",
        "{{UPDATED}}": BUILT,
    }.items():
        out = out.replace(key, value)
    return out


def _page(request: Request, name: str) -> HTMLResponse:
    request.app.state.gw.usage.visit(client_ip(request), request.headers.get("user-agent"), name)
    # Always revalidate the page so a redeploy's new ?v= asset URLs are picked up.
    return HTMLResponse(render_page(name), headers={"Cache-Control": "no-cache"})


@app.get("/")
async def index(request: Request):
    return _page(request, "home")


@app.get("/how-it-works")
async def how_it_works(request: Request):
    return _page(request, "how")


@app.get("/robots.txt")
async def robots():
    base = get_settings().public_url.rstrip("/")
    # AI answer engines are welcome: being cited by them is the point of GEO.
    return PlainTextResponse(f"User-agent: *\nAllow: /\nDisallow: /api/\n\nSitemap: {base}/sitemap.xml\n")


@app.get("/sitemap.xml")
async def sitemap():
    base = get_settings().public_url.rstrip("/")
    urls = "".join(f"<url><loc>{base}{path}</loc><lastmod>{BUILT}</lastmod><priority>{pr}</priority></url>"
                   for path, pr in (("/", "1.0"), ("/how-it-works", "0.8")))
    xml = f'<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{urls}</urlset>'
    return Response(xml, media_type="application/xml")


@app.get("/llms.txt")
async def llms_txt():
    s = get_settings()
    text = (STATIC / "llms.txt").read_text().replace("{{BASE_URL}}", s.public_url.rstrip("/"))
    return PlainTextResponse(text.replace("{{SOURCE_URL}}", s.source_url), media_type="text/markdown")


@app.get("/favicon.ico")
async def favicon():
    return FileResponse(STATIC / "img" / "favicon-48.png", media_type="image/png",
                        headers={"Cache-Control": "public, max-age=604800"})
