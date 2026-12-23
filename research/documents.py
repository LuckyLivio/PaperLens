"""Local document ingestion. PDF bytes never enter the literature client."""

import re
import threading
import unicodedata
from hashlib import sha256
from pathlib import Path

import pymupdf

from . import HOME

PDF_LIMIT = 48 * 1024**2
MAX_PAPERS = 24
PDF_LOCK = threading.RLock()


def key(*parts):
    return sha256("\0".join(map(str, parts)).encode()).hexdigest()[:24]


def pdf_path(project, digest):
    if not re.fullmatch("[a-f0-9]{32}", project) or not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError("Invalid document identity")
    return HOME / project / (digest + ".pdf")


def card(pid, text, page=0, bbox=None, kind="abstract", version=1, **extra):
    return dict(
        id=key(pid, page, bbox, text),
        paper_id=pid,
        text=text,
        page=page,
        bbox=bbox or [],
        kind=kind,
        version=version,
        score=0.0,
        **extra,
    )


def abstract_cards(p):
    return [
        card(p["id"], t.strip(), version=p.get("version", 1))
        for t in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9“])", p.get("abstract", "")[:16000])
        if len(t.strip()) >= 12
    ]


def box(page, coords):
    r = pymupdf.Rect(coords) * page.rotation_matrix
    return [round(min(1, max(0, x / y)), 6) for x, y in zip(r, (page.rect.width, page.rect.height) * 2)]


def ingest(project, data, name, meta=None):
    from .tables import aligned, captions, link_captions, nearby, overlaps

    if len(data) > PDF_LIMIT or not data.startswith(b"%PDF-") or not name.lower().endswith(".pdf"):
        raise ValueError("需要有效的 PDF，最大 48 MiB")
    digest = sha256(data).hexdigest()
    meta = meta or {}
    pid = meta.get("id") or digest[:24]
    version = meta.get("version", 1)
    rows, seen = [], set()
    references = []
    with PDF_LOCK, pymupdf.open(stream=data, filetype="pdf") as doc:
        if doc.needs_pass or not 1 <= len(doc) <= 150:
            raise ValueError("仅支持未加密 PDF，最多 150 页")
        title = meta.get("title") or doc.metadata.get("title") or Path(name).stem
        for page in doc:
            blocks = page.get_text("blocks", sort=True)
            titles = list(captions(page, blocks))
            references.extend(titles)
            for b in blocks:
                if b[6] != 0:
                    continue
                text = " ".join(
                    re.sub(
                        r"(?<=\w)-\n(?=[a-z])", "", unicodedata.normalize("NFKC", b[4].replace("\x00", " "))
                    ).split()
                )
                if len(text) < 36 or text in seen:
                    continue
                seen.add(text)
                for i in range(0, len(text), 1500):
                    rows.append(
                        card(pid, text[i : i + 1500], page.number + 1, box(page, b[:4]), "text", version)
                    )
                if len(rows) > 3000:
                    raise ValueError("超过 3000 个文本块，请缩小页码范围")
            if titles or (
                page.number < 35 and any(re.search(r"\bTable\s+\d", b[4], re.IGNORECASE) for b in blocks)
            ):
                try:
                    detected = list(aligned(page, pid, version, titles))
                    rows.extend(detected)
                    for t in page.find_tables(strategy="lines_strict").tables[:6]:
                        coords = box(page, t.bbox)
                        ref = nearby(t.bbox, titles)
                        if not ref or any(overlaps(coords, e["bbox"]) for e in detected):
                            continue
                        # A partial cell can change a measurement. Reject oversized tables as a unit.
                        cells = [[(v or "").replace("\x00", " ") for v in row] for row in t.extract()]
                        if (
                            2 <= len(cells) <= 50
                            and max(map(len, cells)) <= 16
                            and sum(len(v) for row in cells for v in row) <= 12000
                        ):
                            positions = [[box(page, c) if c else [] for c in r.cells] for r in t.rows]
                            rows.append(
                                card(
                                    pid,
                                    ref["text"] + "\n" + "\n".join(" | ".join(r) for r in cells),
                                    page.number + 1,
                                    coords,
                                    "table",
                                    version,
                                    cells=cells,
                                    aligned=False,
                                    cell_bboxes=positions,
                                    row_context={},
                                    header_bboxes=[[b] if b else [] for b in positions[0]],
                                    caption=ref["text"],
                                    caption_bbox=ref["bbox"],
                                    table_number=ref["table_number"],
                                )
                            )
                except (ValueError, RuntimeError, IndexError):
                    continue
    link_captions(rows, references)
    if not rows:
        raise ValueError("没有可提取的文本。扫描件请使用单篇工作台 MinerU OCR。")
    dest = pdf_path(project, digest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        dest.write_bytes(data)
    return (
        {"year": "", "url": "", "source": "local", "abstract": ""}
        | meta
        | {
            "id": pid,
            "title": " ".join(title.replace("\x00", " ").split())[:400],
            "has_pdf": True,
            "access": "fulltext",
            "digest": digest,
            "version": version,
            "blocks": list({r["id"]: r for r in rows}.values()),
        }
    )
