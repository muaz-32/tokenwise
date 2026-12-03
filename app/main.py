"""FastAPI app: JSON API + the single-page UI."""
from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import get_settings
from .db import Database
from .embeddings import make_embedder
from .gateway import MODES, Gateway, StreamFailed
from .rag.github import RepoError, parse_repo
from .ratelimit import RateLimited

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("tokenwise")

STATIC = Path(__file__).parent / "static"
EVAL_RESULTS = Path(__file__).parent.parent / "evals" / "results"


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    db = Database(s.data_dir / "tokenwise.db")
    gw = Gateway(s, db, make_embedder(s.embedder, s.embedding_model, s.embed_batch_size, s.embed_threads))
    app.state.gw = gw
    log.info("gateway ready (demo_mode=%s, models=%s)", gw.demo_mode, [m.id for m in gw.available_models()])
    for repo in filter(None, (r.strip() for r in s.preload_repos.split(","))):
        try:
            gw.request_index(repo, client_ip="__preload__")
        except Exception:  # never block startup on a preload
            log.exception("preload of %s failed", repo)
    yield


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


@app.get("/")
async def index():
    # Always revalidate the page so a redeploy's new ?v= asset URLs are picked up.
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})
