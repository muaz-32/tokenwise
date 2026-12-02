"""Code-aware chunking.

Naive fixed-size windows cut functions in half, which hurts both retrieval and
the answer. Instead:
* Python  -> split on AST nodes (functions, classes; big classes per method).
* Other code -> split at lines that look like top-level definitions.
* Markdown -> split on headings.
* Anything left over -> overlapping line windows.
Every chunk keeps its file path, symbol name and line span for citations.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass

MAX_LINES = 80
WINDOW = 60
OVERLAP = 10

CODE_EXTS = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs", ".java", ".kt", ".c", ".h", ".cc", ".cpp", ".hpp",
    ".cs", ".rb", ".php", ".swift", ".scala", ".sh", ".sql", ".lua", ".r", ".jl", ".m", ".dart",
}
DOC_EXTS = {".md", ".rst", ".txt"}
CONFIG_EXTS = {".toml", ".yaml", ".yml", ".json", ".cfg", ".ini"}
INDEXABLE_EXTS = CODE_EXTS | DOC_EXTS | CONFIG_EXTS
SKIP_DIRS = {"node_modules", "vendor", "dist", "build", ".git", "__pycache__", "venv", ".venv", "site-packages",
             "third_party", "target", ".next", "coverage"}

_DEF_LINE = re.compile(
    r"^(export\s+)?(default\s+)?(async\s+)?(pub\s+)?(public\s+|private\s+|protected\s+|static\s+)*"
    r"(function|class|interface|type|enum|struct|impl|trait|func|fn|def|const\s+\w+\s*=\s*(async\s*)?\(|"
    r"module|namespace)\b"
)


@dataclass
class Chunk:
    path: str
    symbol: str
    start_line: int  # 1-based inclusive
    end_line: int
    text: str


def _windows(path: str, lines: list[str], start: int, end: int, symbol: str) -> list[Chunk]:
    """Split lines[start:end] (0-based) into overlapping windows."""
    out = []
    i = start
    while i < end:
        j = min(end, i + WINDOW)
        body = "\n".join(lines[i:j]).strip("\n")
        if body.strip():
            out.append(Chunk(path, symbol, i + 1, j, body))
        if j == end:
            break
        i = j - OVERLAP
    return out


def _span(path: str, lines: list[str], start: int, end: int, symbol: str) -> list[Chunk]:
    if end - start > MAX_LINES:
        return _windows(path, lines, start, end, symbol)
    body = "\n".join(lines[start:end]).strip("\n")
    return [Chunk(path, symbol, start + 1, end, body)] if body.strip() else []


def _chunk_python(path: str, src: str, lines: list[str]) -> list[Chunk]:
    tree = ast.parse(src)
    chunks: list[Chunk] = []
    covered_until = 0
    loose: list[tuple[int, int]] = []  # module-level code between definitions

    for node in tree.body:
        start = (node.decorator_list[0].lineno if getattr(node, "decorator_list", None) else node.lineno) - 1
        end = node.end_lineno or node.lineno
        if start > covered_until:
            loose.append((covered_until, start))
        covered_until = max(covered_until, end)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            chunks += _span(path, lines, start, end, node.name)
        elif isinstance(node, ast.ClassDef):
            if end - start <= MAX_LINES:
                chunks += _span(path, lines, start, end, node.name)
            else:
                methods = [n for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
                head_end = (methods[0].lineno - 1) if methods else end
                chunks += _span(path, lines, start, head_end, node.name)
                for m in methods:
                    m_start = (m.decorator_list[0].lineno if m.decorator_list else m.lineno) - 1
                    chunks += _span(path, lines, m_start, m.end_lineno or m.lineno, f"{node.name}.{m.name}")
        else:
            loose.append((start, end))
    if covered_until < len(lines):
        loose.append((covered_until, len(lines)))

    # Merge adjacent module-level fragments (imports, constants) into windows.
    merged: list[list[int]] = []
    for s, e in loose:
        if merged and s - merged[-1][1] <= 2:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    for s, e in merged:
        chunks += _span(path, lines, s, e, "<module>")
    return sorted(chunks, key=lambda c: c.start_line)


def _chunk_by_boundaries(path: str, lines: list[str], is_boundary) -> list[Chunk]:
    starts = [i for i, ln in enumerate(lines) if is_boundary(ln)]
    if not starts or starts[0] != 0:
        starts = [0] + starts
    chunks: list[Chunk] = []
    pending_start = starts[0]
    for idx, s in enumerate(starts):
        e = starts[idx + 1] if idx + 1 < len(starts) else len(lines)
        # Group tiny sections together so we don't emit 3-line chunks.
        if e - pending_start < 12 and idx + 1 < len(starts):
            continue
        first = lines[pending_start].strip()[:60] if pending_start < len(lines) else ""
        chunks += _span(path, lines, pending_start, e, first or "<section>")
        pending_start = e
    return chunks


def chunk_file(path: str, text: str) -> list[Chunk]:
    lines = text.splitlines()
    if not lines:
        return []
    ext = "." + path.rsplit(".", 1)[-1].lower() if "." in path else ""
    if ext == ".py":
        try:
            return _chunk_python(path, text, lines)
        except SyntaxError:
            pass
    if ext in DOC_EXTS:
        return _chunk_by_boundaries(path, lines, lambda ln: ln.startswith("#"))
    if ext in CODE_EXTS:
        return _chunk_by_boundaries(path, lines, lambda ln: bool(_DEF_LINE.match(ln)))
    return _windows(path, lines, 0, len(lines), "<file>")


def should_index(path: str, size: int, max_file_bytes: int) -> bool:
    parts = path.split("/")
    if any(p in SKIP_DIRS or p.startswith(".") for p in parts[:-1]):
        return False
    name = parts[-1].lower()
    if name.endswith((".min.js", ".lock", "-lock.json", ".map")) or name in {"package-lock.json"}:
        return False
    ext = "." + name.rsplit(".", 1)[-1] if "." in name else ""
    return ext in INDEXABLE_EXTS and 0 < size <= max_file_bytes
