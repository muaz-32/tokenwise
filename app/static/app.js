"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const el = (tag, props = {}, ...children) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") n.className = v;
    else if (k === "text") n.textContent = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v);
  }
  for (const c of children) if (c != null) n.append(c);
  return n;
};

const state = { config: null, traces: new Map(), selected: null, charts: {}, busy: false, running: false, tracePlaceholder: "" };

// ------------------------------------------------------------------ helpers
async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...opts,
    body: opts.body ? JSON.stringify(opts.body) : undefined,
  });
  let data = null;
  try { data = await res.json(); } catch { /* non-JSON */ }
  if (!res.ok) {
    const msg = (data && (data.detail || data.message)) || `HTTP ${res.status}`;
    throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
  }
  return data;
}

function usd(v) {
  if (!v) return "$0";
  if (v < 0.001) return "$" + v.toFixed(6);
  if (v < 1) return "$" + v.toFixed(4);
  return "$" + v.toFixed(2);
}
// Never round a paid request up to "100%": 99.53% shows as 99.5%, only $0 shows 100%.
function savedPct(cost) {
  if (!cost.baseline) return "0%";
  const p = ((cost.baseline - cost.actual) / cost.baseline) * 100;
  if (cost.actual > 0 && p >= 99) return `${Math.floor(p * 10) / 10}%`;
  return `${Math.round(p)}%`;
}
const pct = (v) => (v == null ? "–" : `${v.toFixed(v >= 10 ? 0 : 1)}%`);
const num = (v) => (v ?? 0).toLocaleString();
const ms = (v) => (v >= 1000 ? `${(v / 1000).toFixed(1)} s` : `${Math.round(v)} ms`);

function renderMarkdown(text) {
  if (window.marked && window.DOMPurify) {
    const div = el("div", { class: "answer" });
    div.innerHTML = DOMPurify.sanitize(marked.parse(text));
    div.querySelectorAll("a").forEach((a) => { a.target = "_blank"; a.rel = "noopener noreferrer"; });
    return div;
  }
  return el("div", { class: "answer", text });
}

function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

// ------------------------------------------------------------------ theme
function initTheme() {
  let saved = null;
  try { saved = localStorage.getItem("tw-theme"); } catch { /* storage blocked */ }
  if (saved) document.documentElement.dataset.theme = saved;
  $("#theme-toggle").addEventListener("click", () => {
    // Dark is the designed default; light is opt-in via this toggle.
    const dark = document.documentElement.dataset.theme !== "light";
    const next = dark ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("tw-theme", next); } catch { /* ignore */ }
    if (!$("#tab-savings").hidden) loadStats(true);
  });
}

// ------------------------------------------------------------------ tabs
function showTab(name) {
  const btn = document.querySelector(`.tab[data-tab="${name}"]`);
  if (!btn) return;
  document.querySelectorAll(".tab[data-tab]").forEach((b) => b.setAttribute("aria-selected", String(b === btn)));
  document.querySelectorAll(".tabpanel").forEach((p) => (p.hidden = p.id !== `tab-${name}`));
  if (name === "savings") { loadStats(true); loadEvals(); }
}

function initTabs() {
  document.querySelectorAll(".tab[data-tab]").forEach((btn) =>
    btn.addEventListener("click", () => {
      showTab(btn.dataset.tab);
      // Keep a shareable URL (/#savings) without adding history entries.
      history.replaceState(null, "", btn.dataset.tab === "savings" ? "#savings" : location.pathname);
      window.scrollTo({ top: 0 });
    }),
  );
  const fromHash = () => showTab(location.hash === "#savings" ? "savings" : "playground");
  if (location.hash === "#savings") fromHash();
  window.addEventListener("hashchange", fromHash);
}

// ------------------------------------------------------------------ config & repos
const GENERAL_EXAMPLES = [
  "What is the capital of Australia?",
  "what's the capital city of australia",
  "Explain the difference between a process and a thread",
  "Design a rate limiter for a public API serving 50k requests/second; discuss the trade-offs",
];
const REPO_EXAMPLES = [
  "Where is the learning rate schedule defined?",
  "How does the model generate text at inference time?",
  "How does backward() compute gradients?",
  "How would you add a KV cache to the attention implementation? Show code",
];

// Guided experiments: each runs a scripted pair of questions in its own fresh
// cache scope, so the effect it demonstrates shows up on every run.
const EXPERIMENTS = [
  {
    title: "The semantic cache",
    blurb: "Ask a question, then the same thing in other words. The second answer comes from cache, for $0.",
    source: "",
    steps: [
      { q: "How do I undo my last git commit?", note: "A fresh question. The cache misses, so the router picks a model and the call is paid for." },
      { q: "how can I undo the last commit in git", note: "The same question, reworded. Watch the trace for a semantic cache hit: no model call, $0." },
    ],
  },
  {
    title: "The cache guard",
    blurb: "To embeddings, “string to int” and “int to string” are 99% alike. The guard refuses to let them share an answer.",
    source: "",
    steps: [
      { q: "How do I convert a string to an int in Python?", note: "This question gets answered and cached." },
      { q: "How do I convert an int to a string in Python?", note: "Its mirror image scores 0.99 similarity, above the cache threshold. Watch the guard reject the match." },
    ],
  },
  {
    title: "Complexity routing",
    blurb: "A trivia question and a system-design question go to different model tiers, and are priced accordingly.",
    source: "",
    steps: [
      { q: "What is the capital of Australia?", note: "An easy lookup. Expect the small, cheapest tier." },
      { q: "Design a rate limiter for a public API serving 50k requests/second; discuss the trade-offs", note: "Open-ended design with trade-offs. Expect the large tier." },
    ],
  },
  {
    title: "Chat with a codebase",
    blurb: "Ask about Karpathy's nanoGPT. The answer cites exact files and lines, found by hybrid retrieval.",
    source: "karpathy/nanogpt",
    steps: [
      { q: "How is the learning rate warmup and cosine decay scheduled?", note: "Retrieval finds the relevant code, compression trims it, and the answer cites file:line." },
    ],
  },
];

function renderExperiments() {
  const box = $("#experiments");
  if (box) {
    box.replaceChildren(...EXPERIMENTS.map((x, i) => el("button", { class: "experiment", type: "button", onclick: () => runExperiment(x) },
      el("span", { class: "n", text: String(i + 1).padStart(2, "0") }),
      el("span", { class: "t", text: x.title }),
      el("span", { class: "d", text: x.blurb }),
      el("span", { class: "go", text: x.steps.length > 1 ? `Run · ${x.steps.length} questions →` : "Run →" }))));
  }
  $("#exp-strip-links").replaceChildren(...EXPERIMENTS.map((x) =>
    el("button", { type: "button", text: x.title.replace(/^The /, "").replace(/^./, (c) => c.toUpperCase()), onclick: () => runExperiment(x) })));
}

function setExperimentsDisabled(off) {
  document.querySelectorAll(".experiment, #exp-strip-links button").forEach((b) => (b.disabled = off));
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function runExperiment(x) {
  if (state.busy || state.running) return;
  const sel = $("#source");
  if (x.source && ![...sel.options].some((o) => o.value === x.source && !o.disabled)) {
    $("#empty-state")?.remove();
    $("#messages").append(el("div", { class: "msg bot error", text: `${x.source} is still being indexed. Try again in a minute.` }));
    return;
  }
  state.running = true;
  setExperimentsDisabled(true);
  sel.value = x.source;
  renderExamples();
  document.querySelector('input[name="mode"][value="auto"]').checked = true;
  const scope = `exp-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
  try {
    for (const [i, s] of x.steps.entries()) {
      $("#empty-state")?.remove();
      $("#messages").append(el("div", { class: "msg note" },
        el("b", { text: x.steps.length > 1 ? `${x.title} · step ${i + 1} of ${x.steps.length}` : x.title }), s.note));
      $("#question").value = s.q;
      const ok = await ask({ scope });
      if (!ok) break;
      if (i < x.steps.length - 1) await sleep(900);
    }
  } finally {
    state.running = false;
    setExperimentsDisabled(false);
  }
}

function renderExamples() {
  const box = $("#examples");
  if (!box) return;
  box.replaceChildren();
  const list = $("#source").value ? REPO_EXAMPLES : GENERAL_EXAMPLES;
  for (const q of list) {
    box.append(el("button", { class: "chip", type: "button", text: q, onclick: () => { $("#question").value = q; ask(); } }));
  }
}

async function loadConfig() {
  const cfg = await api("/api/config");
  state.config = cfg;
  const badge = $("#mode-badge");
  if (cfg.demo_mode) {
    badge.replaceChildren("Demo", el("span", { class: "badge-detail", text: " mode · mock models" }));
    badge.className = "badge demo";
    badge.title = "No provider API key configured: answers come from a mock model, but routing, caching, retrieval and cost accounting are real.";
  } else {
    const providers = [...new Set(cfg.models.map((m) => m.provider))];
    badge.replaceChildren("Live", el("span", { class: "badge-detail", text: ` · ${providers.join(" + ")}` }));
    badge.className = "badge live";
  }
  document.querySelectorAll(".baseline-name").forEach((n) => (n.textContent = cfg.baseline.label));
  const link = $("#repo-link");
  if (cfg.source_url && /^https:\/\//.test(cfg.source_url)) link.href = cfg.source_url;
  else link.hidden = true;
}

async function loadRepos(selectId) {
  const repos = await api("/api/repos");
  const sel = $("#source");
  const current = selectId ?? sel.value;
  sel.replaceChildren(el("option", { value: "", text: "General knowledge (no repo)" }));
  for (const r of repos) {
    const label = r.status === "ready" ? `${r.id}  ·  ${r.chunks} chunks` : `${r.id}  ·  ${r.status}…`;
    const opt = el("option", { value: r.id, text: label });
    if (r.status !== "ready") opt.disabled = true;
    sel.append(opt);
  }
  if ([...sel.options].some((o) => o.value === current && !o.disabled)) sel.value = current;
  renderExamples();
  return repos;
}

function initRepoForm() {
  $("#source").addEventListener("change", renderExamples);
  $("#repo-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const url = $("#repo-url").value.trim();
    if (!url) return;
    const status = $("#repo-status");
    status.textContent = "Starting…";
    try {
      let r = await api("/api/repos", { method: "POST", body: { url } });
      while (r.status === "indexing" || r.status === "queued") {
        status.textContent = `Indexing ${r.id}: ${r.detail || "working"}…`;
        await new Promise((res) => setTimeout(res, 1500));
        r = await api(`/api/repos/${r.id}`);
      }
      if (r.status === "ready") {
        status.textContent = `Ready: ${r.files} files → ${r.chunks} chunks. Ask away.`;
        await loadRepos(r.id);
        $("#repo-url").value = "";
      } else {
        status.textContent = `Failed: ${r.detail}`;
        await loadRepos();
      }
    } catch (err) {
      status.textContent = err.message;
    }
  });
}

// ------------------------------------------------------------------ chat
let previewTimer = null;
function initComposer() {
  const q = $("#question");
  q.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); ask(); }
  });
  q.addEventListener("input", () => {
    clearTimeout(previewTimer);
    const text = q.value.trim();
    if (text.length < 4) { $("#route-preview").textContent = ""; return; }
    previewTimer = setTimeout(async () => {
      try {
        const p = await api("/api/route-preview", { method: "POST", body: { question: text } });
        const preview = $("#route-preview");
        preview.replaceChildren("Likely route: ", el("span", { class: `tag ${p.tier}`, text: p.tier }), ` · ~${p.tokens} tokens`);
      } catch { /* preview is best-effort */ }
    }, 350);
  });
  $("#ask-form").addEventListener("submit", (e) => { e.preventDefault(); ask(); });
  document.addEventListener("keydown", (e) => {
    if (e.key !== "/" || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.target.closest("input, textarea, select, [contenteditable]")) return;
    if ($("#tab-playground").hidden) return;
    e.preventDefault();
    q.focus();
  });
}

function selectMessage(id) {
  state.selected = id;
  document.querySelectorAll(".msg.bot").forEach((m) => m.classList.toggle("selected", m.dataset.id === id));
  renderTrace(state.traces.get(id));
}

function costTag(trace) {
  if (!trace) return null;
  if (trace.cache && trace.cache.status !== "miss") return el("span", { class: "tag cache", text: `${trace.cache.status} cache` });
  const tier = trace.model?.tier || trace.route?.tier;
  return tier ? el("span", { class: `tag ${tier}`, text: tier }) : null;
}

// POST + Server-Sent Events (EventSource only supports GET, so read the body stream).
async function streamAsk(body, onEvent) {
  const res = await fetch("/api/ask/stream", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  if (!res.ok || !res.body) {
    let msg = `HTTP ${res.status}`;
    try { const d = await res.json(); msg = d.detail || msg; } catch { /* non-JSON */ }
    throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let sep;
    while ((sep = buf.indexOf("\n\n")) >= 0) {
      const chunk = buf.slice(0, sep);
      buf = buf.slice(sep + 2);
      for (const line of chunk.split("\n")) {
        if (line.startsWith("data:")) onEvent(JSON.parse(line.slice(5)));
      }
    }
  }
}

function citeLinks(repo, citations) {
  if (!citations?.length) return null;
  return el("div", { class: "cites" }, ...citations.map((c) =>
    el("a", { class: "cite", href: `https://github.com/${repo}/blob/HEAD/${c.path}#L${c.start}-L${c.end}`,
      target: "_blank", rel: "noopener noreferrer", text: `${c.path}:${c.start}` })));
}

async function ask(opts = {}) {
  if (state.busy) return false;
  const q = $("#question");
  const question = q.value.trim();
  if (!question) return false;
  const repo = $("#source").value;
  const mode = document.querySelector('input[name="mode"]:checked').value;
  $("#empty-state")?.remove();
  $("#exp-strip").hidden = false;
  const box = $("#messages");
  box.append(el("div", { class: "msg user", text: question }));
  const id = String(Date.now());
  const answerBox = el("div", { class: "answer streaming" }, el("span", { class: "typing" }, el("i"), el("i"), el("i")));
  const notice = el("div", { class: "notice", hidden: "" });
  const pending = el("div", { class: "msg bot", "data-id": id }, notice, answerBox);
  pending.addEventListener("click", (e) => { if (!e.target.closest("a")) selectMessage(id); });
  box.append(pending);
  box.scrollTop = box.scrollHeight;
  q.value = "";
  $("#route-preview").textContent = "";
  state.busy = true;
  $("#send").disabled = true;
  setExperimentsDisabled(true);
  let ok = false;

  // Live trace: filled stage by stage as events arrive.
  const live = { mode, repo: repo || null, live: true };
  state.traces.set(id, live);
  selectMessage(id);
  let text = "";
  let frame = 0;
  const paint = () => {
    frame = 0;
    answerBox.replaceChildren(...renderMarkdown(text).childNodes);
    const nearBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 120;
    if (nearBottom) box.scrollTop = box.scrollHeight;
  };
  const refreshTrace = () => { if (state.selected === id) renderTrace(state.traces.get(id)); };

  try {
    await streamAsk({ question, repo: repo || null, mode, cache_scope: opts.scope || null }, (ev) => {
      if (ev.type === "stage") {
        if (ev.stage === "model") live.model = ev.data;
        else live[ev.stage] = ev.data;
        refreshTrace();
      } else if (ev.type === "delta") {
        if (!text) live.firstTokenAt = performance.now();
        text += ev.text;
        if (!frame) frame = requestAnimationFrame(paint);
      } else if (ev.type === "reset") {
        text = "";
        notice.hidden = false;
        notice.textContent = `↻ ${ev.reason}`;
        answerBox.replaceChildren(el("span", { class: "typing" }, el("i"), el("i"), el("i")));
      } else if (ev.type === "done") {
        const t = ev.trace;
        text = ev.answer;
        state.traces.set(id, t);
        answerBox.classList.remove("streaming");
        paint();
        const saved = t.cost.baseline - t.cost.actual;
        const meta = el("div", { class: "meta" }, costTag(t),
          el("span", { text: t.model?.label || "" }),
          el("span", { text: usd(t.cost.actual) }),
          el("span", { class: "saved", text: `saved ${savedPct(t.cost)}` }),
          el("span", { text: `first token ${ms(t.ttft_ms)}` }),
          el("span", { text: `total ${ms(t.latency_ms)}` }));
        pending.append(...[citeLinks(t.repo, ev.citations), meta].filter(Boolean));
        refreshTrace();
        loadStats(); loadUsage();
        ok = true;
      } else if (ev.type === "error") {
        throw new Error(ev.message);
      }
    });
  } catch (err) {
    pending.classList.add("error");
    pending.replaceChildren(el("span", { text: err.message }));
    state.traces.delete(id);
    if (state.selected === id) renderTrace(null);
  } finally {
    if (frame) cancelAnimationFrame(frame);
    state.busy = false;
    $("#send").disabled = false;
    if (!state.running) setExperimentsDisabled(false);
    box.scrollTop = box.scrollHeight;
  }
  return ok;
}

// ------------------------------------------------------------------ trace panel
function step(title, on, ...body) {
  return el("div", { class: `step ${on ? "on" : ""}` },
    el("div", { class: "step-title" }, ...[].concat(title)), el("div", { class: "step-body" }, ...body.filter((b) => b != null)));
}
function kv(pairs) {
  const dl = el("dl", { class: "kv" });
  for (const [k, v] of pairs) if (v != null) dl.append(el("dt", { text: k }), el("dd", {}, v));
  return dl;
}

function waiting(title) {
  return el("div", { class: "step pending" }, el("div", { class: "step-title" }, title, el("span", { class: "typing" }, el("i"), el("i"), el("i"))));
}

function renderTrace(t) {
  const root = $("#trace");
  if (!t) { root.innerHTML = state.tracePlaceholder; return; }
  root.replaceChildren(el("h3", { text: "Under the hood" }));
  if (!t.cache) { root.append(waiting("Semantic cache")); return; }
  const hit = t.cache.status !== "miss";

  // 1. cache
  const c0 = t.cache;
  const rejected = (c0.rejected || []).map((r) => el("li", { class: "guarded",
    text: `Rejected a ${r.similarity.toFixed(3)} match “${r.question}”: ${r.reason}` }));
  root.append(step(["Semantic cache", el("span", { class: `tag ${hit ? "cache" : "miss"}`, text: hit ? c0.status + " hit" : "miss" })], hit,
    hit
      ? kv([["similarity", c0.similarity.toFixed(3)], ["matched", `“${c0.matched}”`], ["model calls", "0"]])
      : el("span", { text: c0.nearest == null
        ? `Cache is empty for this source (lookup ${c0.lookup_ms} ms).`
        : `Closest cached question: cosine ${c0.nearest.toFixed(3)} (needs ≥ ${c0.threshold}).` }),
    rejected.length ? el("div", {}, el("div", { class: "guard-note", text: "Guard blocked a false hit:" }), el("ul", {}, ...rejected)) : null));
  if (t.live && !hit && !t.route) {
    if (t.repo && !t.retrieval) root.append(waiting("Hybrid retrieval"));
    root.append(waiting("Complexity router"));
    return;
  }

  // 2. retrieval
  if (t.retrieval) {
    const r = t.retrieval;
    const table = el("table", { class: "mini-table" }, el("tr", {}, el("th", { text: "chunk" }), el("th", { text: "dense" }), el("th", { text: "bm25" })));
    for (const h of r.hits.slice(0, 6)) {
      table.append(el("tr", {}, el("td", { class: "mono", text: `${h.path}:${h.lines} ${h.symbol}` }),
        el("td", { text: h.dense_rank == null ? "–" : `#${h.dense_rank + 1}` }), el("td", { text: h.bm25_rank == null ? "–" : `#${h.bm25_rank + 1}` })));
    }
    const saved = r.naive_tokens ? Math.round((1 - r.tokens / r.naive_tokens) * 100) : 0;
    root.append(step(["Hybrid retrieval + compression", el("span", { class: "hint", text: `${r.ms} ms` })], !hit,
      kv([["context tokens", `${num(r.naive_tokens)} → ${num(r.tokens)} (${saved > 0 ? "−" + saved : 0}%)`],
        ["merged / dropped", `${r.merged} merged, ${r.dropped} low-relevance dropped`]]), table));
  }

  // 3. route
  if (t.route) {
    const ro = t.route;
    const needle = el("span", { class: "needle" });
    needle.style.left = `${Math.min(100, Math.max(0, (ro.score / 2) * 100))}%`;
    const forced = t.mode !== "auto" ? ` (mode “${t.mode}” overrides router: ${ro.router_tier})` : "";
    root.append(step(["Complexity router", el("span", { class: `tag ${ro.tier}`, text: ro.tier })], !hit,
      el("div", { class: "scale" }, needle),
      el("div", { class: "scale-labels" }, el("span", { text: "small" }), el("span", { text: "medium" }), el("span", { text: "large" })),
      kv([["difficulty", `${ro.score} / 2${forced}`], ["confidence", `${Math.round(ro.confidence * 100)}%`]]),
      el("ul", {}, ...ro.reasons.map((x) => el("li", { text: x })))));
  }

  // 4. model call (while streaming: show which model is answering)
  if (t.live && t.model) {
    root.append(step(["Model call", el("span", { class: "hint", text: `attempt ${t.model.attempt}` })], true,
      kv([["model", t.model.label], ["provider", t.model.provider], ["status", "streaming…"]])));
    root.append(waiting("Cost accounting"));
    return;
  }
  if (t.live) { root.append(waiting("Model call")); return; }
  if (t.model) {
    const attempts = (t.attempts || []).map((a) => el("li", { class: a.ok ? "ok" : "fail", text: `${a.ok ? "✓" : "✗"} ${a.model}${a.error ? " — " + a.error : ""}` }));
    root.append(step(["Model call", el("span", { class: "hint", text: hit ? "(original request)" : "" })], !hit,
      kv([["model", `${t.model.label}`], ["provider", t.model.provider],
        ["tokens", hit ? `${num(t.usage.original_input)} in / ${num(t.usage.original_output)} out (original)` : `${num(t.usage.input)} in / ${num(t.usage.output)} out${t.usage.estimated ? " (est.)" : ""}`],
        ["model latency", t.llm_ms != null ? ms(t.llm_ms) : null]]),
      attempts.length > 1 ? el("ul", {}, ...attempts) : null));
  }

  // 5. cost
  const c = t.cost;
  const saved = c.baseline - c.actual;
  const total = c.baseline || 1;
  const bar = el("div", { class: "costbar" });
  const parts = [["--cache", c.saved_cache, "cache"], ["--medium", c.saved_routing, "routing"], ["--small", c.saved_compression, "compression"], ["--muted", c.actual, "spent"]];
  for (const [v, amount] of parts) {
    const s = el("span"); s.style.width = `${(amount / total) * 100}%`; s.style.background = `var(${v})`; bar.append(s);
  }
  const legend = el("div", { class: "legend" }, ...parts.filter((p) => p[1] > 0).map(([v, amount, name]) => {
    const i = el("i"); i.style.background = `var(${v})`; return el("span", {}, i, `${name} ${usd(amount)}`);
  }));
  root.append(step(["Cost accounting"], true,
    el("div", { class: "big-save", text: `${savedPct(c)} cheaper` }),
    kv([["this request", usd(c.actual)], [`${t.baseline_model} + naive RAG`, usd(c.baseline)],
      ["per 1M such requests", `${usd(c.actual * 1e6)} vs ${usd(c.baseline * 1e6)}`], ["total latency", ms(t.latency_ms)]]),
    bar, legend));
  if (t.demo_mode) root.append(el("p", { class: "hint", text: "Demo mode: answers are mocked, but token counts, routing, retrieval and caching are real." }));
}

// ------------------------------------------------------------------ stats
let statsInFlight = false;
async function loadStats(redrawCharts = false) {
  if (statsInFlight) return;
  statsInFlight = true;
  try {
    if ($("#tab-savings").hidden) return;
    renderSavings(await api("/api/stats"), redrawCharts);
  } catch { /* keep last values */ } finally { statsInFlight = false; }
}

// Lifetime totals for the KPI strip (all visitors; survives redeploys when Redis is configured).
let usageInFlight = false;
async function loadUsage() {
  if (usageInFlight) return;
  usageInFlight = true;
  try {
    const u = await api("/api/usage");
    $("#kpi-saved-pct").textContent = u.questions ? pct(u.saved_pct) : "–";
    $("#kpi-requests").textContent = num(u.questions);
    $("#kpi-visitors").textContent = num(u.visitors);
    $("#kpi-cache").textContent = u.questions ? pct(u.cache_hit_rate) : "–";
    const since = new Date(`${u.since}T00:00:00Z`).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
    const baseline = state.config ? state.config.baseline.label : "a frontier model";
    $("#ledger-note").textContent = `${u.durable ? "Lifetime totals since" : "Totals since the last restart on"} ${since}: ` +
      `${usd(u.spent_usd)} spent vs ${usd(u.baseline_usd)} on ${baseline}, at list prices.`;
  } catch { /* keep last values */ } finally { usageInFlight = false; }
}

function renderSavings(s, redraw) {
  // levers
  const levers = $("#levers");
  levers.replaceChildren();
  const max = Math.max(s.saved_by.cache, s.saved_by.routing, s.saved_by.compression, 1e-12);
  for (const [name, v, color] of [["Semantic cache", s.saved_by.cache, "--cache"], ["Model routing", s.saved_by.routing, "--medium"], ["Compression", s.saved_by.compression, "--small"]]) {
    const fill = el("div", { class: "lever-fill" });
    fill.style.width = `${(v / max) * 100}%`;
    fill.style.background = `var(${color})`;
    levers.append(el("div", { class: "lever-row" }, el("span", { text: name }), el("div", { class: "lever-track" }, fill), el("span", { class: "mono", text: usd(v) })));
  }
  // latency
  $("#latency").replaceChildren(
    el("div", { class: "stat" }, el("b", { text: ms(s.latency.ttft_p50) }), el("span", { text: "p50 time to first token" })),
    el("div", { class: "stat" }, el("b", { text: ms(s.latency.p50) }), el("span", { text: "p50 full answer" })),
    el("div", { class: "stat" }, el("b", { text: ms(s.latency.p95) }), el("span", { text: "p95 full answer" })),
    el("div", { class: "stat" }, el("b", { text: ms(s.latency.cache_avg) }), el("span", { text: "avg on cache hit" })),
    el("div", { class: "stat" }, el("b", { text: ms(s.latency.miss_avg) }), el("span", { text: "avg on cache miss" })),
    el("div", { class: "stat" }, el("b", { text: num(s.cache_entries) }), el("span", { text: "cached answers" })),
  );
  // recent table
  const tb = $("#recent tbody");
  tb.replaceChildren();
  for (const r of s.recent) {
    const route = r.cache !== "miss" ? el("span", { class: "tag cache", text: r.cache }) : el("span", { class: `tag ${r.tier}`, text: r.tier });
    tb.append(el("tr", {}, el("td", { text: new Date(r.ts * 1000).toLocaleTimeString() }), el("td", { text: r.repo || "general" }),
      el("td", {}, route), el("td", { text: r.model_id || "" }), el("td", { class: "num", text: `${r.input_tokens}/${r.output_tokens}` }),
      el("td", { class: "num", text: usd(r.cost) }), el("td", { class: "num", text: usd(r.baseline_cost) }), el("td", { class: "num", text: ms(r.latency_ms) })));
  }
  drawCharts(s, redraw);
}

function drawCharts(s, redraw) {
  if (!window.Chart) return;
  const text = cssVar("--muted"), grid = cssVar("--border");
  Chart.defaults.color = text;
  Chart.defaults.font.family = cssVar("--mono");
  Chart.defaults.font.size = 12;
  if (redraw) { Object.values(state.charts).forEach((c) => c.destroy()); state.charts = {}; }

  const labels = s.series.map((_, i) => i + 1);
  const actual = s.series.map((p) => p.actual);
  const base = s.series.map((p) => p.baseline);
  const costData = {
    labels,
    datasets: [
      { label: `Baseline (${s.baseline_model})`, data: base, borderColor: cssVar("--baseline"), backgroundColor: "transparent", borderDash: [5, 4], borderWidth: 1.5, tension: 0.25, pointRadius: 0 },
      { label: "TokenWise actual", data: actual, borderColor: cssVar("--accent"), backgroundColor: cssVar("--accent-soft"), fill: true, borderWidth: 2, tension: 0.25, pointRadius: 0 },
    ],
  };
  if (state.charts.cost) { state.charts.cost.data = costData; state.charts.cost.update(); }
  else {
    state.charts.cost = new Chart($("#chart-cost"), {
      type: "line", data: costData,
      options: { maintainAspectRatio: false, interaction: { mode: "index", intersect: false },
        scales: { y: { grid: { color: grid }, ticks: { callback: (v) => usd(v) } },
          x: { grid: { display: false }, title: { display: true, text: "request #" }, ticks: { maxTicksLimit: 10 } } },
        plugins: { tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${usd(c.parsed.y)}` } } } },
    });
  }

  const order = ["cache", "small", "medium", "large", "premium"];
  const present = order.filter((k) => s.tiers[k]);
  const tierData = { labels: present, datasets: [{ data: present.map((k) => s.tiers[k]), backgroundColor: present.map((k) => cssVar(`--${k}`)), borderColor: cssVar("--surface"), borderWidth: 2 }] };
  if (state.charts.tiers) { state.charts.tiers.data = tierData; state.charts.tiers.update(); }
  else {
    state.charts.tiers = new Chart($("#chart-tiers"), {
      type: "doughnut", data: tierData,
      options: { maintainAspectRatio: false, cutout: "68%", plugins: { legend: { position: "right", labels: { boxWidth: 10, boxHeight: 10 } } } },
    });
  }
}

async function loadEvals() {
  const box = $("#evals");
  try {
    const e = await api("/api/evals");
    box.replaceChildren();
    if (e.router) {
      box.append(el("div", { class: "eval" }, el("div", { class: "head", text: "Router accuracy (held-out)" }),
        el("div", { class: "num", text: pct(e.router.accuracy * 100) }),
        el("div", { class: "hint", text: `n=${e.router.n} · under-routing ${pct(e.router.under_routing * 100)} · over-routing ${pct(e.router.over_routing * 100)}` })));
    }
    if (e.cache) {
      const g = e.cache.guard, ng = e.cache.no_guard;
      box.append(el("div", { class: "eval" }, el("div", { class: "head", text: "Cache precision (held-out)" }),
        el("div", { class: "num", text: pct(g.test.precision * 100) }),
        el("div", { class: "hint", text: `with lexical guard at cosine ${g.threshold} · recall ${pct(g.test.recall * 100)} · ` +
          `embeddings alone need ${ng.threshold} for ${pct(ng.test.precision * 100)} precision · n=${e.cache.n} pairs` })));
    }
    if (e.retrieval) {
      const r = e.retrieval, h = r.modes.hybrid;
      box.append(el("div", { class: "eval" }, el("div", { class: "head", text: `Retrieval: exact function in top ${r.k}` }),
        el("div", { class: "num", text: pct(h.symbol_recall * 100) }),
        el("div", { class: "hint", text: `right file ${pct(h.recall * 100)} · MRR ${h.mrr.toFixed(2)} (BM25 alone ${r.modes.bm25.mrr.toFixed(2)}) · ` +
          `nanoGPT + micrograd, n=${r.n}` })));
    }
    if (e.cost_quality) {
      const c = e.cost_quality;
      box.append(el("div", { class: "eval" }, el("div", { class: "head", text: "Quality retained vs premium" }),
        el("div", { class: "num", text: pct(c.quality_retention * 100) }),
        el("div", { class: "hint", text: `LLM-judge, n=${c.n} · ${pct(c.cost_reduction * 100)} cheaper` })));
    }
    if (!box.children.length) box.append(el("p", { class: "hint", text: "No eval results yet — run the scripts in evals/." }));
  } catch {
    box.replaceChildren(el("p", { class: "hint", text: "Could not load eval results." }));
  }
}

// ------------------------------------------------------------------ boot
(async function boot() {
  state.tracePlaceholder = $("#trace").innerHTML;
  initTheme();
  initTabs();
  initComposer();
  initRepoForm();
  renderExamples();
  renderExperiments();
  try {
    await loadConfig();
    const repos = await loadRepos();
    if (repos.some((r) => r.status === "indexing" || r.status === "queued")) {
      const poll = setInterval(async () => {
        const rs = await loadRepos();
        if (!rs.some((r) => r.status === "indexing" || r.status === "queued")) clearInterval(poll);
      }, 3000);
    }
  } catch (err) {
    $("#mode-badge").textContent = "API unreachable";
  }
  loadUsage();
  setInterval(loadUsage, 30000);
  setInterval(loadStats, 20000);
})();
