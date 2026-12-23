"""Build an audit-only PDF transcription. Never pass curated blocks to a product."""

import argparse
import json
import re
import unicodedata as ud

import pymupdf

from .sources import CACHE, PIDS, article, clean, require


def normalize(text):
    """Normalize ligatures and wrapped prose. Keep printed number signs and units."""
    text = ud.normalize("NFKC", text)
    text = re.sub(r"\S+@\w+(?:\.\w+)+", "[contact omitted]", text)
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)
    text = re.sub(r"[\x00-\x08\x0b-\x1f]", " ", text)
    text = re.sub(r'[A-Za-z0-9+/=">]{150,}</latexit>', "", text)
    return clean(text)


def split(text):
    """Keep sentence boundaries when possible, retaining the entire page."""
    while len(text) > 700:
        candidates = [
            m.end()
            for m in re.finditer(r"[.!?](?=\s+[A-Z0-9])", text[:700])
            if m.end() >= 180
        ]
        cut = candidates[-1] if candidates else text[:700].rfind(" ", 200)
        cut = cut if cut > 0 else 700
        yield text[:cut].strip()
        text = text[cut:].strip()
    if text:
        yield text


def grouped(blocks):
    current = ""
    spans = []
    for x0, y0, x1, y1, raw, index, block_type in blocks:
        if block_type != 0:
            continue
        for part in split(normalize(raw)):
            if current and (
                len(current) + len(part) >= 700
                or (len(current) >= 100 and len(part) >= 100)
            ):
                yield current, spans
                current, spans = "", []
            start = len(current) + int(bool(current))
            current = (current + " " + part).strip()
            spans.append(
                {
                    "raw_block": index,
                    "start": start,
                    "end": len(current),
                    "bbox": [round(v, 3) for v in (x0, y0, x1, y1)],
                }
            )
    if current:
        yield current, spans


def parse(pid, expected="", offline=True):
    meta, data = article(pid, expected, offline)
    return transcribe(meta, data)


def transcribe(meta, data):
    """Keep the text layer reproducible from frozen metadata and original PDFs."""
    pid = meta["id"]
    pages, blocks, coords = 0, [], []
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        require(not doc.needs_pass and 1 <= len(doc) <= 150, ("Invalid PDF", pid))
        pages = len(doc)
        if pid.startswith("joss-"):
            require(
                meta["doi"] in doc[0].get_text().replace(" ", ""),
                ("JOSS source mismatch", pid),
            )
        for page in doc:
            seen = set()
            for text, spans in grouped(page.get_text("blocks")):
                if text not in seen:
                    seen.add(text)
                    blocks.append(
                        {
                            "kind": "text",
                            "page": page.number + 1,
                            "text": text,
                            "part": "pdf",
                        }
                    )
                    coords.append(spans)
        require(blocks and blocks[0]["page"] == 1, ("No text layer", pid))
    # The frozen index includes the page count. Recompute it from the PDF before
    # comparing it with that pin. Publisher metadata during curation omitted it.
    return meta | {"pages": pages, "blocks": blocks}, coords


def save_draft(pid):
    """Local reading aid used during source-first annotation."""
    p, coords = parse(pid)
    path = CACHE / "transcripts"
    path.mkdir(parents=True, exist_ok=True)
    (path / (pid + ".json")).write_text(
        json.dumps([p, coords], ensure_ascii=False), "utf8"
    )
    print(pid, p["pages"], len(coords), flush=True)


def draft(pid):
    require(pid in PIDS, "Not selected")
    return json.loads((CACHE / "transcripts" / (pid + ".json")).read_text("utf8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="*")
    for pid in parser.parse_args().ids or PIDS:
        save_draft(pid)
