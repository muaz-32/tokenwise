---
title: TokenWise
emoji: 💸
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
short_description: Cost-aware LLM gateway with semantic cache and code RAG
---

# TokenWise: a cost-aware LLM gateway with code RAG

[![visitors](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/muaz-32/tokenwise/metrics/badges/visitors.json)](https://tokenwise-a6nh.onrender.com/api/usage)
[![questions answered](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/muaz-32/tokenwise/metrics/badges/questions.json)](https://tokenwise-a6nh.onrender.com/api/usage)
[![saved vs claude opus](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/muaz-32/tokenwise/metrics/badges/saved.json)](https://tokenwise-a6nh.onrender.com/api/usage)
[![license: MIT](https://img.shields.io/badge/license-MIT-f5a524?labelColor=111419)](LICENSE)

**[Live demo](https://tokenwise-a6nh.onrender.com)** · **[How it works](https://tokenwise-a6nh.onrender.com/how-it-works)** · [Usage data](https://tokenwise-a6nh.onrender.com/api/usage)

Apps that call LLM APIs pay for every token, and most send every request to an expensive frontier model. TokenWise sits in front of several LLMs and makes every request as cheap as it can without losing quality. Each answer comes with a trace showing how it was handled:

- **Streaming with a live pipeline view.** Tokens stream as they're generated while the trace panel fills in stage by stage. If a model fails mid-answer, the next one takes over.
- **Semantic cache with a guard.** Repeated or paraphrased questions are answered from cache, with no model call and a $0 cost. A lexical guard stops look-alike questions ("enable" vs "disable", "2+2" vs "2+3") from getting each other's answers.
- **Complexity router.** Each prompt goes to the cheapest model tier likely to handle it (small, medium or large). The router itself never calls an LLM.
- **Chat with any GitHub repo.** Answers are grounded in the repo's code, using embedding search (plus BM25 when the question names code) with `file:line` citations.
- **Context compression.** Retrieved code is trimmed before the prompt is sent, so you pay for fewer input tokens.
- **Live savings dashboard.** Shows the actual spend against sending everything to a frontier model (Claude Opus 5.5), split by which optimisation saved the money.
- **One-click experiments.** Scripted question pairs show each technique at work: a reworded question served from cache, the guard rejecting "string to int" vs "int to string", trivia vs system design routed to different tiers, and a cited answer about nanoGPT. Each run uses its own empty cache scope, so the effect shows every time.

It's for software that pays per token (support bots, internal assistants, coding tools), not for flat-fee chat subscriptions like ChatGPT Plus.

The demo runs entirely on **free tiers**, using Groq for inference and local ONNX embeddings. Every request is still costed at the providers' **paid list prices**, so the dashboard numbers reflect what a real production bill would be.

> **Live demo:** https://tokenwise-a6nh.onrender.com (free tier: the first visit after 15 idle minutes takes about a minute to wake up)

![TokenWise demo: the landing page and live usage counters, the semantic-cache experiment answering a reworded question from cache for $0, the cache guard rejecting a 0.99-similar look-alike, then the How it works page](docs/demo.gif)

## Results

All numbers below are reproducible with the scripts in [`evals/`](evals/).

| What | How it's measured | Result |
|---|---|---|
| Router accuracy | 60 labelled prompts, thresholds tuned on a dev half, scored on the **held-out** half | **83.3%** (under-routing 6.7%, over-routing 10%) |
| Routing price cut | Blended $/1M tokens of routed tiers vs always using the large tier | **44% cheaper** |
| Cache precision | 60 labelled question pairs (paraphrases vs look-alikes that need a different answer); threshold picked on a dev half, scored on the **held-out** half | **100%** with the guard (recall 93%) vs **67%** for embeddings alone at their best threshold (recall 13%) |
| Cache at the shipped threshold (0.90) | Same 60 pairs | precision **73% → 100%** with the guard, recall **90%** |
| Retrieval: right file in top 5 | 38 questions about nanoGPT + micrograd at pinned commits | **100%** (BM25 alone 94.7%) |
| Retrieval: exact function in top 5 | Same set, questions with a known function/class | **88.9%** (BM25 alone 77.8%) |
| Retrieval MRR | Same set | **0.921** (BM25 alone 0.745; equal-weight hybrid 0.904) |
| Context compression | Tokens after compression vs naive top-8 retrieval | **30% fewer input tokens** |
| Quality retained vs premium | LLM-as-judge, blind and order-randomised ([`cost_quality_eval.py`](evals/cost_quality_eval.py)) | _run with an API key_ |

Under-routing (sending a prompt to a weaker model than it needs) risks quality. Over-routing (sending it to a stronger model than needed) only wastes money. The two are tracked separately, and the threshold search penalises under-routing twice as hard.

### What the evals changed

- **Embedding similarity alone can't make a safe cache.** "Convert a string to an int" and "convert an int to a string" score 0.991 cosine, higher than the median true paraphrase (0.942). Every threshold that keeps the cache useful also serves wrong answers. The fix is a cheap lexical guard that vetoes a match when numbers, negation, opposite verbs, word order or named entities differ. With it, a *lower* threshold is safe, so more traffic is served from cache.
- **Textbook hybrid search lost to plain embeddings.** Equal-weight BM25 + dense fusion ranked worse than dense alone on plain-English questions (MRR 0.904 vs 0.921). BM25 now joins the fusion only when the question names a code identifier (`get_lr`, `CausalSelfAttention.forward`).
- **Rerankers didn't pay for themselves.** Three cross-encoder rerankers (`ms-marco-MiniLM-L-6`, `jina-reranker-v1-tiny`, `-turbo`) all ranked worse (MRR 0.77–0.83) and added 0.5–0.7 s per question, so none shipped.

## How a request flows

```mermaid
flowchart LR
    Q[Question] --> G[Guard<br/>rate limits + daily budget]
    G --> E[Embed<br/>local BGE-small]
    E --> C{Semantic cache<br/>cosine ≥ 0.90 + guard}
    C -- hit --> A[Answer · $0]
    C -- miss --> R[Retrieval<br/>dense + BM25 for identifiers]
    R --> Z[Compress<br/>merge · floor · budget]
    Z --> RT[Router<br/>kNN + features]
    RT --> M[Streamed model call<br/>fallback + escalation]
    M --> L[Cost accounting<br/>vs baseline]
    L --> A
```

| Stage | What it does | Why it's done this way |
|---|---|---|
| **Guard** | Per-IP sliding-window limits and a global daily cap on LLM calls | A public demo on free API tiers must not be drained by one visitor or a traffic spike. |
| **Embed** | `fastembed` ONNX BGE-small (384-d), run locally | The cache and router embed every question, so a paid embedding API would add a cost to every request. |
| **Cache** | Exact match on a hash of the normalised text, then cosine similarity over a numpy matrix per namespace (repo + mode). Semantic matches must pass a lexical guard (numbers, negation, antonyms, word order, entities) | At demo scale, a vectorised matmul over thousands of rows takes microseconds, so a separate vector database isn't needed. The guard exists because embeddings can't tell "enable" from "disable". |
| **Retrieve** | Dense search; when the question names a code identifier, fused with BM25 (splits `snake_case` and `camelCase`) via weighted Reciprocal Rank Fusion | Embeddings understand plain-English intent best; BM25 adds exact identifier matches. Both choices come from the retrieval eval. |
| **Chunk** | Python split on AST nodes (functions, classes, methods); other languages split at definition lines; Markdown split at headings | Retrieved chunks are complete units with exact line spans for citations. |
| **Compress** | Drops low-relevance hits, merges overlapping spans, squeezes whitespace, enforces a token budget, and reduces overflow hits to their signature line | In RAG, input tokens are most of the cost. |
| **Route** | Similarity-weighted kNN over labelled exemplar prompts, plus structural features (lookup vs. open-ended, reasoning verbs, length, code, multi-part), blended into a 0–2 difficulty score | It's free, it runs in under a millisecond, and every decision comes with readable reasons. |
| **Call** | Streams tokens over Server-Sent Events. Tries the preferred model first, then fallbacks in the same tier, then escalates on 429/5xx, even mid-answer (the client is told to discard the partial text). Claude calls use server-side refusal fallbacks | First words appear in a fraction of the total time, and free-tier rate limits degrade gracefully instead of failing. |
| **Account** | Costs each request at list price against a baseline (frontier model + naive RAG) and attributes the savings to cache, routing or compression | Every optimisation's effect is measurable. |

## Model tiers

| Tier | Primary (Groq, free tier) | Fallback (Gemini, free tier) |
|---|---|---|
| small | `llama-3.1-8b-instant` | `gemini-2.5-flash-lite` |
| medium | `openai/gpt-oss-20b` (low reasoning effort) | `gemini-3.1-flash-lite` |
| large | `openai/gpt-oss-120b` | `gemini-3.8-flash` |
| premium (optional) | `claude-opus-5-5` via the Anthropic SDK | — |

Model IDs and prices live in [`app/catalog.py`](app/catalog.py).

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env            # add a free GROQ_API_KEY for real answers
uvicorn app.main:app --port 7860
```

Without any API key the app runs in **demo mode**: answers come from a mock model, but caching, routing, retrieval and cost accounting are all real.

The UI uses `POST /api/ask/stream` (Server-Sent Events: `stage`, `delta`, `reset`, `done`, `error`). `POST /api/ask` returns the same result as one JSON object for scripts. Both accept an optional `cache_scope` (1–32 letters, digits or dashes) that gives the caller a separate cache namespace.

```bash
pytest -q                               # 56 tests, offline
python -m evals.router_eval             # router accuracy (held-out split)
python -m evals.router_eval --sweep     # re-tune thresholds on the dev split
python -m evals.cache_eval              # cache precision/recall, with and without the guard
python -m evals.retrieval_eval          # BM25 vs dense vs hybrid (downloads pinned repos once)
python -m evals.cost_quality_eval       # live: quality retained vs premium (needs a key)
```

## Deploy

The app is one Docker image that fits in **512 MB of RAM** (peak 344 MB measured with both demo repos indexed), so it runs on free container tiers.

**Render (free):** in the Render dashboard choose **New → Blueprint** and pick this repo. [`render.yaml`](render.yaml) configures a free Docker web service; Render asks for `GROQ_API_KEY` (and optionally `GEMINI_API_KEY`) when you apply it. Free services sleep after 15 minutes idle, so the first visit after a quiet spell takes about a minute.

**Hugging Face Spaces:** Docker Spaces now need a PRO account. Create a Space with **SDK: Docker**, push this repo to it (the front-matter at the top of this README configures it), and add `GROQ_API_KEY` under **Settings → Variables and secrets**.

**Optional settings** (Render → Environment):

| Variable | What it does |
|---|---|
| `UPSTASH_REDIS_REST_URL`, `UPSTASH_REDIS_REST_TOKEN` | Keeps the lifetime usage counters (views, visitors, questions, savings) across redeploys, in a free [Upstash](https://upstash.com) Redis database. Without them the counters live in local SQLite and reset on every deploy. |
| `GOOGLE_SITE_VERIFICATION`, `BING_SITE_VERIFICATION` | Adds the Search Console / Bing Webmaster Tools ownership meta tag (paste only the `content` value). |
| `PUBLIC_URL` | The site's address for canonical links, Open Graph tags and the sitemap, if you move to a custom domain. |

The image includes the embedding model, so it isn't downloaded on startup, and it embeds one chunk at a time (`EMBED_BATCH_SIZE=1`) to keep peak memory low. Batch 32 peaks near 1 GB, and on a single vCPU batching buys almost no speed. SQLite lives in `/tmp`, so the cache and per-request stats reset on every restart (the lifetime counters survive if Upstash is set). Point `DATA_DIR` at persistent storage to keep everything.

## Usage data

`GET /api/usage` returns lifetime aggregates (CORS-open, no questions or IP addresses stored): page views, unique visitors, questions answered, cache hits, guard rejections, money spent and saved, and a 30-day daily series. Bots and uptime monitors aren't counted, and a visitor is a salted hash of IP and browser, kept in a HyperLogLog.

Because the free host sleeps, a portfolio shouldn't call the API on every visit. Instead, [`usage-snapshot.yml`](.github/workflows/usage-snapshot.yml) copies the numbers once a day to the [`metrics` branch](https://github.com/muaz-32/tokenwise/tree/metrics) as static files:

- `usage.json`: the full snapshot, for a portfolio to `fetch()` from `https://raw.githubusercontent.com/muaz-32/tokenwise/metrics/usage.json`
- `history.csv`: one row per day
- `badges/*.json`: shields.io badges (`visitors`, `questions`, `page-views`, `saved`, `cache`), as at the top of this README
- `card.svg`: a summary card to drop into a page as an image

## Search and AI discoverability

Pages are server-rendered HTML with a canonical URL, Open Graph and Twitter cards, and JSON-LD (`SoftwareApplication`, `FAQPage`, `TechArticle`, `BreadcrumbList`). The site also serves `/robots.txt`, `/sitemap.xml` and [`/llms.txt`](https://tokenwise-a6nh.onrender.com/llms.txt), a plain-Markdown summary for AI answer engines. The FAQ sections answer the questions people actually search for in a sentence or two.

## Project layout

```
app/
  gateway.py      request pipeline + cost attribution
  router.py       complexity router (kNN + features)
  cache.py        exact + semantic cache
  cache_guard.py  vetoes look-alike semantic matches (numbers, negation, antonyms, entities)
  compress.py     RAG context compression
  providers.py    streaming adapters: Groq/Gemini (OpenAI-compatible), Claude (Anthropic SDK), mock
  embeddings.py   local ONNX embeddings
  usage.py        lifetime usage counters (Upstash Redis or SQLite)
  rag/            GitHub download, code-aware chunking, BM25, hybrid index
  static/         landing page + playground, How it works page, llms.txt (vanilla JS, Chart.js)
scripts/          daily usage snapshot for the metrics branch
evals/            offline + live evaluations and their data
tests/            unit + API tests (mock provider, hash embedder)
```

## Limitations and next steps

- The router's label set is small (60 prompts). A logistic-regression head trained on logged traffic would be the next step.
- The cache guard is rule-based. It was refined while looking at the same 60 labelled pairs it is scored on, so its precision is optimistic; a larger, separately collected pair set is the honest next step. Look-alikes it has no rule for (e.g. "quicksort" vs "mergesort", lowercase and not antonyms) rely on the similarity threshold alone.
- Eval sets are small (60 router prompts, 60 cache pairs, 38 retrieval questions), so differences of a few points aren't significant.
- Savings assume the same number of output tokens for every model, which is an approximation.
- Questions are answered independently; there's no multi-turn conversation memory yet.

## Contributing

Issues are welcome: bug reports, questions and ideas. Pull requests aren't accepted, because this is a personal portfolio project; see [CONTRIBUTING.md](CONTRIBUTING.md). The code is [MIT licensed](LICENSE), so you're free to fork it.
