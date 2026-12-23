"""Read the local reader's completed MinerU blocks only for an explicitly selected digest."""

from hashlib import sha256
from pathlib import Path
from fastapi import HTTPException
import pymupdf
from .documents import PDF_LOCK, PDF_LIMIT, card, pdf_path, ingest
from paperlens.parsing import COORDINATE_SPACE


def list_ready(lib):
    available = []
    for r in lib.rows():
        if r["state"] != "ready" or r["sample"]:
            continue
        try:
            item = lib.summary(r)
            if item["parser"].get("name") != "MinerU" or not 1 <= item["page_count"] <= 150:
                continue
            available.append(
                dict(
                    id=r["id"],
                    name=r["name"],
                    pages=item["page_count"],
                    parser="MinerU " + item["parser"].get("version", ""),
                )
            )
        except (HTTPException, OSError, ValueError):
            continue
    return available


def load_blocks(doc, digest, paper, version, count):
    if not (
        doc["id"] == digest == doc["source"]["sha256"]
        and doc["parser"]["name"] == "MinerU"
        and doc["source"]["page_count"] == len(doc["pages"]) == count
        and doc["parser"]["pages"] == list(range(count))
    ):
        raise ValueError("Incomplete or mismatched parse")
    cards = {}
    for b in doc["blocks"]:
        if b.get("type") != "text":
            continue
        loc = b["location"]
        box = loc["bbox"]
        page = loc["page_index"] + 1
        if not (
            loc["coordinate_space"] == COORDINATE_SPACE
            and 1 <= page <= count
            and len(box) == 4
            and 0 <= box[0] < box[2] <= 1
            and 0 <= box[1] < box[3] <= 1
        ):
            continue
        text = " ".join(b["text"].replace("\x00", " ").split())
        if len(text) < 36:
            continue
        for i in range(0, len(text), 1500):
            e = card(
                paper,
                text[i : i + 1500],
                page,
                box,
                "text",
                version,
                parser="MinerU",
                reader_block=b["block_id"],
            )
            cards[e["id"]] = e
            if len(cards) > 3000:
                raise ValueError("Too many blocks")
    if not cards:
        raise ValueError("No anchored text")
    return list(cards.values())


def imported(lib, project, digest, meta=None):
    row = lib.row(digest)
    if row["state"] != "ready" or row["sample"] or not lib.usable_parse(digest, row["profile"]):
        raise HTTPException(409, "原件尚未完成同版本解析，请先在单篇工作台用 MinerU 打开")
    path = lib.pdf_path(digest)
    if not path.is_file() or path.is_symlink() or path.stat().st_size > PDF_LIMIT:
        raise ValueError("Invalid source file")
    data = path.read_bytes()
    if not data.startswith(b"%PDF-") or sha256(data).hexdigest() != digest:
        raise ValueError("Reader content hash changed")
    doc = lib.result(digest, row["profile"])
    meta = meta or {}
    pid, version = meta.get("id", digest[:24]), meta.get("version", 1)
    with PDF_LOCK, pymupdf.open(stream=data, filetype="pdf") as pdf:
        if pdf.needs_pass or not 1 <= len(pdf) <= 150:
            raise ValueError("Invalid PDF")
        blocks = load_blocks(doc, digest, pid, version, len(pdf))
        title = " ".join((pdf.metadata.get("title") or Path(row["name"]).stem).split())[:400]
    try:
        # Preserve page tables and cell-level links for mixed text/scan sources.
        embedded = ingest(project, data, "document.pdf", meta)
        blocks.extend(e for e in embedded["blocks"] if e.get("kind") == "table")
    except ValueError as exc:
        if "没有可提取的文本" not in str(exc):
            raise
        dest = pdf_path(project, digest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            dest.write_bytes(data)
    if len(blocks) > 3000:
        raise ValueError("Too many blocks")
    return dict(
        id=pid,
        title=title,
        version=version,
        source="local",
        digest=digest,
        year="",
        abstract="",
        access="fulltext",
        url="",
        has_pdf=True,
        blocks=blocks,
        parser=dict(name="MinerU", version=doc["parser"].get("version"), pages=len(doc["pages"])),
    )
