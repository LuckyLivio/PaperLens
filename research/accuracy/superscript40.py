"""Separate a named citation from its host only when physical and bibliographic evidence agree.

Call index(doc) once per open document. blocks(page, index) preserves the block
tuple layout consumed by paragraphs. Index.marks retains the source offsets
before any Unicode normalization and both rectangles in native PDF points.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

import pymupdf

_HEADING = re.compile(
    r"(?:\d+\.?\s+)?(?:references|bibliography|literature cited)", re.IGNORECASE
)
_START = re.compile(r"(?:\d+\.?\s+)?(?:abstract|introduction)\b", re.IGNORECASE)
_ENTRY = re.compile(r"(?:\[(\d{1,4})\]|(\d{1,4})[.)])\s+(.{24,})")
_WORD = re.compile(r"(?<![\w-])([A-Za-z]{3,}(?:-[A-Za-z]{2,})?)$")
_NAME = re.compile(
    r"(?<![\w-])([A-Z][A-Za-z]{2,}(?:-[A-Za-z]{2,})?(?: [A-Z][A-Za-z]{2,})?)$"
)
_EXPR = re.compile(r"[=+\-−×*/^±<>≤≥∑∫]")


@dataclass(frozen=True)
class Mark:
    page: int
    block: int
    offset: int
    name: str
    digits: str
    bbox: tuple
    reference_page: int
    reference_bbox: tuple


@dataclass
class Index:
    owner: pymupdf.Document
    entries: dict
    marks: dict


def _references(doc):
    """Accept a contiguous, consistently numbered run after a standalone heading."""
    tail = []
    for page_id in reversed(range(len(doc))):
        page = doc[page_id]
        rows = [b for b in page.get_text("blocks") if b[6] == 0]
        title = next(
            (i for i, b in enumerate(rows) if _HEADING.fullmatch(b[4].strip())), None
        )
        if title is None:
            tail.append((page_id, rows))
            continue
        tail.append((page_id, rows[title + 1 :]))
        entries = {}
        bracket = None
        for p, group in reversed(tail):
            for b in group:
                m = _ENTRY.fullmatch(" ".join(b[4].split()))
                if not m:
                    continue
                n = int(m[1] or m[2])
                if n != len(entries) + 1 or bracket not in (None, bool(m[1])):
                    return {}, 0
                bracket = bool(m[1])
                entries[n] = (m[3], p + 1, tuple(b[:4]))
        if len(entries) >= 3:
            return entries, page_id
        break
    return {}, 0


def _text(s):
    return "".join(c["c"] for c in s["chars"])


def _geometry(base, span):
    """Compare the last base glyph to every digit, in local em units."""
    em = base["size"]
    if em <= 0 or base["flags"] & 3 or not span["flags"] & 1:
        return
    if not 0.54 <= span["size"] / em <= 0.84:
        return
    left = base["chars"][-1]
    gap = (span["chars"][0]["bbox"][0] - left["bbox"][2]) / em
    if not -0.05 <= gap <= 0.18:
        return
    rises = [(left["origin"][1] - c["origin"][1]) / em for c in span["chars"]]
    if min(rises) < 0.22 or max(rises) > 0.58 or max(rises) - min(rises) > 0.04:
        return
    return span["font"], round(span["size"], 1), round(rises[0], 1), round(gap, 1)


def _line(line, entries):
    spans = line["spans"]
    tokens = [_text(s) for s in spans]
    text = "".join(tokens)
    if tuple(line["dir"]) != (1, 0) or len(text) > 2400:
        return
    offset = 0
    for i, (span, digits) in enumerate(zip(spans, tokens, strict=True)):
        start = offset
        offset += len(digits)
        if (
            not i
            or not re.fullmatch(r"[1-9]\d{0,3}", digits)
            or int(digits) not in entries
        ):
            continue
        before, after = text[:start], text[offset:]
        word = _WORD.search(before)
        if not word or not tokens[i - 1] or after and after[0] not in " ,.;:)]":
            continue
        if (
            i + 1 < len(spans) and spans[i + 1]["flags"] & 1 and tokens[i + 1].strip()
        ) or re.match(r"[.,]\d", after):
            continue
        if _EXPR.match(after.lstrip()) or _EXPR.search(
            before[: word.start()].rstrip()[-1:]
        ):
            continue
        style = _geometry(spans[i - 1], span)
        if not style:
            continue
        if word[1].islower() and after.startswith((".", ",", ";")):
            yield style, digits, "", start, span["bbox"]
            continue
        match = _NAME.search(before)
        if not match or len(match[1]) < 4:
            continue
        name = match[1]
        entry = entries[int(digits)][0]
        if re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", entry, re.IGNORECASE):
            yield style, digits, name, start, span["bbox"]


def index(doc):
    """No global cache or cross-document lookup. Refuse unresolved style or provenance."""
    entries, stop = _references(doc)
    styles, candidates = defaultdict(set), []
    for p in range(stop):
        page = doc[p]
        rows = page.get_text("blocks")
        if not any(re.search(r"[A-Za-z]{3}\d", b[4]) for b in rows if b[6] == 0):
            continue
        if not p:
            first = next((b for b in rows if _START.match(b[4].strip())), None)
            if first is None:
                continue
            rows = [b for b in rows if b[1] >= first[1]]
        originals = {b[5]: b[4] for b in rows if b[6] == 0}
        for block in page.get_text("rawdict", flags=pymupdf.TEXTFLAGS_BLOCKS)["blocks"]:
            k = block["number"]
            if k not in originals or block["type"] != 0:
                continue
            lines = block["lines"]
            texts = ["".join(_text(s) for s in line["spans"]) + "\n" for line in lines]
            if "".join(texts) != originals[k]:
                continue
            offset = 0
            for line, text in zip(lines, texts, strict=True):
                for style, digits, name, start, rect in _line(line, entries):
                    if not name:
                        styles[style].add(digits)
                        continue
                    _, rp, rb = entries[int(digits)]
                    candidates.append(
                        (
                            style,
                            Mark(
                                p + 1,
                                k,
                                offset + start,
                                name,
                                digits,
                                tuple(rect),
                                rp,
                                rb,
                            ),
                        )
                    )
                offset += len(text)
    marks = defaultdict(list)
    for style, m in candidates:
        if len(styles[style] - {m.digits}) >= 2:
            marks[m.page, m.block].append(m)
    return Index(doc, entries, dict(marks))


def blocks(page, citations=None):
    """Only the matched digit run is removed. Preserve sources and all other glyphs."""
    rows = page.get_text("blocks", sort=True)
    if citations is None or citations.owner is not page.parent:
        return rows
    for i, b in enumerate(rows):
        text = b[4]
        for m in reversed(citations.marks.get((page.number + 1, b[5]), ())):
            end = m.offset + len(m.digits)
            if text[m.offset - len(m.name) : end] == m.name + m.digits:
                text = text[: m.offset] + text[end:]
        if text != b[4]:
            rows[i] = (*b[:4], text, *b[5:])
    return rows
