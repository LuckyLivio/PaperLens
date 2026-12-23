"""Fixed-origin, size-bounded public HTTP reads. No user documents or API keys."""
import asyncio
import hashlib
import os
from pathlib import Path
import sqlite3
import tempfile
import time
from urllib.parse import urlencode

import httpx


ROOT = Path(__file__).resolve().parents[2] / ".local" / "literature"
ORIGINS = {
    "arxiv": ("https://export.arxiv.org/api/", "arxiv", 3.1),
    "preprint": ("https://arxiv.org/pdf/", "arxiv", 3.1),
    "crossref": ("https://api.crossref.org/works", "crossref", 1.1),
    "pubmed": ("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/", "ncbi", 0.4),
    "pmc": ("https://pmc-oa-opendata.s3.amazonaws.com/", "ncbi", 0.4),
    "acl": ("https://aclanthology.org/", "acl", 1.1),
}
MAX_PDF = 48 * 1024**2


class Unavailable(ValueError):
    """A sanitized diagnostic that can be recorded in local traces."""


def valid_pdf(data: bytes) -> bool:
    return data.startswith(b"%PDF-") and b"%%EOF" in data[-1024:]


def publish(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(data)
    try:
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


async def acquire(db: sqlite3.Connection):
    # Separate databases allow independent providers to overlap. The SQLite
    # writer lock is OS-owned, including across concurrent stdio processes.
    while True:
        try:
            db.execute("BEGIN IMMEDIATE")
            return
        except sqlite3.OperationalError as exc:
            if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                raise
            await asyncio.sleep(0.08)


class Fetcher:
    def __init__(self):
        self.calls = self.cache_hits = 0

    async def get(self, source, path, params=None, *, pdf=False):
        base, bucket, interval = ORIGINS[source]
        url = base + path + ("?" + urlencode(params) if params else "")
        key = hashlib.sha256(url.encode()).hexdigest()
        ttl = 86400 if not pdf else 86400 * 7
        target = ROOT / ("pdfs" if pdf else "metadata") / (key + (".pdf" if pdf else ".bin"))
        maximum = MAX_PDF if pdf else 4 * 1024**2
        ROOT.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(ROOT / (bucket + ".sqlite"), timeout=0)
        try:
            await acquire(db)
            if target.is_file() and not target.is_symlink():
                info = target.stat()
                if info.st_size <= maximum and time.time() - info.st_mtime < ttl:
                    data = target.read_bytes()
                    if not pdf or valid_pdf(data):
                        self.cache_hits += 1
                        return target if pdf else data
            db.execute("CREATE TABLE IF NOT EXISTS rate (id INTEGER PRIMARY KEY, next REAL)")
            row = db.execute("SELECT next FROM rate WHERE id=1").fetchone()
            if row and row[0] > time.time():
                await asyncio.sleep(max(0, row[0] - time.time()))
            headers = {"User-Agent": "PaperLens/2.0 (local academic search)", "Accept-Encoding": "identity"}
            async with httpx.AsyncClient(headers=headers, trust_env=False, timeout=12) as client:
                self.calls += 1
                deadline = time.time() + interval
                try:
                    async with client.stream("GET", url) as response:
                        if response.status_code in (429, 503):
                            retry = response.headers.get("Retry-After", "")
                            deadline = time.time() + max(30, int(retry) if retry.isdigit() else 60)
                        if response.status_code != 200:
                            raise Unavailable(f"HTTP {response.status_code}")
                        if int(response.headers.get("Content-Length", 0)) > maximum:
                            raise Unavailable("File exceeds the allowed size")
                        body = bytearray()
                        async for part in response.aiter_raw():
                            if len(body) + len(part) > maximum:
                                raise Unavailable("Response exceeds the allowed size")
                            body.extend(part)
                        data = bytes(body)
                    if pdf and not valid_pdf(data):
                        raise Unavailable("Missing or truncated PDF")
                    if not pdf and not data.lstrip().startswith((b"{", b"<?xml", b"<feed", b"<PubmedArticleSet")):
                        raise Unavailable("Unexpected response format")
                    # Publish under the same lock as the request. Another
                    # process must see this entry before checking its cache.
                    publish(target, data)
                finally:
                    db.execute("INSERT OR REPLACE INTO rate VALUES(1, ?)", (deadline,))
                    db.commit()
            return target if pdf else data
        finally:
            db.close()
