"""Project-facing MCP client. In-process transport keeps user metadata local."""
import asyncio
import hashlib
from pathlib import Path
import re

from mcp import Client

from .catalog import DEFAULT
from . import transport


async def _call(tool, **arguments):
    from .server import server
    async with Client(server, read_timeout_seconds=33) as client:
        reply = await client.call_tool(tool, arguments)
    if reply.is_error or not isinstance(reply.structured_content, dict):
        raise ValueError(f"{tool} rejected the request. Check query, source and limits.")
    return reply.structured_content


async def asearch(query: str, limit=5, sources=DEFAULT) -> dict:
    return await _call("literature_search", query=query, limit=limit, sources=list(sources))


def search(query: str, limit=5, sources=DEFAULT) -> dict:
    return asyncio.run(asearch(query, limit, sources))


async def adownload(paper: dict) -> Path:
    result = await _call("open_pdf", **{key: paper.get(key) or "" for key in ("arxiv", "pmcid", "doi")})
    filename = result["filename"]
    if result["error"] or not re.fullmatch(r"[a-f0-9]{64}\.pdf", filename):
        raise ValueError(result["error"] or "Unexpected PDF name")
    path = transport.ROOT / "pdfs" / filename
    if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != result["sha256"]:
        raise ValueError("PDF integrity check failed")
    return path


def download(paper: dict) -> Path:
    return asyncio.run(adownload(paper))


async def asearch_local(query: str, papers: list[dict], limit=5) -> list[dict]:
    by_id = {str(p["id"]): p for p in papers}
    metadata = [dict(id=k, title=p.get("title") or "", abstract=p.get("abstract") or "")
                for k, p in by_id.items()]
    result = await _call("local_catalog", query=query, papers=metadata, limit=limit)
    return [by_id[k] for k in result["ids"]]


def search_local(query: str, papers: list[dict], limit=5) -> list[dict]:
    return asyncio.run(asearch_local(query, papers, limit))
