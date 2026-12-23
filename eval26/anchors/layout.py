"""Read table fragments from PDF glyphs, preserving all measured values."""

from __future__ import annotations

import hashlib
import unicodedata
from functools import lru_cache
from itertools import pairwise

import pymupdf

from .api import SOURCE, sealed_rows
from .regions import TABLES


def characters(page):
    # Word extraction can merge adjoining table columns. Clip the individual
    # glyphs by centre before joining text, including the decimal points.
    for block in page.get_text("rawdict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:
        for line in block.get("lines", []):
            cells = []
            for span in line["spans"]:
                for char in span["chars"]:
                    x0, y0, x1, y1 = char["bbox"]
                    cells.append(((x0 + x1) / 2, (y0 + y1) / 2, char["c"]))
            if cells:
                yield cells


def clip(lines, rect):
    left, top, right, bottom = rect
    selected = (
        "".join(c for x, y, c in line if left <= x < right and top <= y < bottom)
        for line in lines
    )
    return " ".join(unicodedata.normalize("NFKC", " ".join(selected)).split())


def read_grid(lines, g):
    bounds = list(pairwise(g.columns))
    heights = list(pairwise(g.data))
    if sum(n for _, n in g.blocks) != len(heights):
        raise ValueError(g)
    caption = clip(lines, g.caption)
    if not caption.startswith("Table "):
        raise ValueError(caption)
    if g.section:
        caption += " / " + clip(lines, (g.columns[0], g.section[0], g.columns[-1], g.section[1]))
    labels, header_boxes = [], []
    for col, (left, right) in enumerate(bounds):
        grouped = [
            (g.columns[a], top, g.columns[b], bottom)
            for a, b, top, bottom in g.groups
            if a <= col < b
        ]
        y0, y1 = next(
            ((top, bottom) for a, b, top, bottom in g.header_bands if a <= col < b), g.head
        )
        grouped.append((left, y0, right, y1))
        header_boxes.append(grouped)
        labels.append(" / ".join(label for rect in grouped if (label := clip(lines, rect))))
    rows, boxes = [], []
    for j, (top, bottom) in enumerate(heights):
        locations = []
        for col, (left, right) in enumerate(bounds):
            if col == 0 and g.shared_first > 1:
                start = j - j % g.shared_first
                rect = (left, g.data[start], right, g.data[start + g.shared_first])
            else:
                rect = (left, top, right, bottom)
            locations.append(rect)
        boxes.append(locations)
        rows.append([clip(lines, rect) for rect in locations])
    i = 0
    for block, n in g.blocks:
        yield block, {
            "page": g.page,
            "caption": caption,
            "labels": labels,
            "header_boxes": header_boxes,
            "rows": rows[i : i + n],
            "boxes": boxes[i : i + n],
            "row_offset": i,
        }
        i += n


@lru_cache(maxsize=16)
def read_tables(pid):
    papers = {p["id"]: p for p in sealed_rows("papers.jsonl")}
    raw = (SOURCE / f"{pid}.pdf").read_bytes()
    if hashlib.sha256(raw).hexdigest() != papers[pid]["sha256"]:
        raise ValueError(pid)
    fragments = {}
    with pymupdf.open(stream=raw, filetype="pdf") as doc:
        for grid in TABLES[pid]:
            lines = list(characters(doc[grid.page - 1]))
            for block, table in read_grid(lines, grid):
                if block in fragments:
                    raise ValueError((pid, block))
                fragments[block] = table
    return fragments


def linearize(table):
    # Explicit delimiters survive strong_answer.safe(), which folds whitespace.
    return " || ".join(
        [table["caption"], " | ".join(table["labels"])]
        + [" | ".join(values) for values in table["rows"]]
    )
