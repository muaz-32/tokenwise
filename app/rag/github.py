"""Download a public GitHub repo as a zip and read its text files in memory.

Nothing is extracted to disk, sizes are checked before reading each member
(zip-bomb safe), and only `github.com/<owner>/<repo>` URLs are accepted.
"""
from __future__ import annotations

import io
import re
import zipfile

import httpx

from .chunker import should_index

_URL = re.compile(r"^(?:https?://)?(?:www\.)?github\.com/([A-Za-z0-9-]{1,39})/([A-Za-z0-9_.-]{1,100}?)(?:\.git)?/?$")
_SHORT = re.compile(r"^([A-Za-z0-9-]{1,39})/([A-Za-z0-9_.-]{1,100})$")


class RepoError(Exception):
    pass


def parse_repo(url: str) -> str:
    url = url.strip()
    m = _URL.match(url) or _SHORT.match(url)
    if not m or m.group(1) in {".", ".."} or m.group(2) in {".", ".."}:
        raise RepoError("Expected a public GitHub repo like github.com/karpathy/nanoGPT")
    return f"{m.group(1)}/{m.group(2)}".lower()


async def download_repo(repo_id: str, max_zip_bytes: int, timeout_s: float = 60) -> bytes:
    url = f"https://codeload.github.com/{repo_id}/zip/HEAD"
    buf = bytearray()
    async with httpx.AsyncClient(timeout=timeout_s, follow_redirects=True) as client:
        async with client.stream("GET", url) as r:
            if r.status_code == 404:
                raise RepoError("Repo not found (is it public?)")
            if r.status_code >= 400:
                raise RepoError(f"GitHub returned HTTP {r.status_code}")
            async for part in r.aiter_bytes():
                buf.extend(part)
                if len(buf) > max_zip_bytes:
                    raise RepoError(f"Repo archive is larger than {max_zip_bytes // 1_000_000} MB")
    return bytes(buf)


def read_text_files(zip_bytes: bytes, max_files: int, max_total_bytes: int, max_file_bytes: int) -> dict[str, str]:
    files: dict[str, str] = {}
    total = 0
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        infos = sorted((i for i in zf.infolist() if not i.is_dir()), key=lambda i: (i.filename.count("/"), i.filename))
        for info in infos:
            path = info.filename.split("/", 1)[-1]  # strip "<repo>-<sha>/" prefix
            if not path or not should_index(path, info.file_size, max_file_bytes):
                continue
            if total + info.file_size > max_total_bytes or len(files) >= max_files:
                break
            raw = zf.read(info)
            if b"\x00" in raw[:4096]:
                continue  # binary
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            files[path] = text
            total += info.file_size
    return files
