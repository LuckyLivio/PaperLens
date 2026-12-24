"""Conservative repairs for source-linked tables, opt-in after the 31D parser.

Keep the caption, page transform and physical cells. The fallback accepts only
one-to-one column matches over a continuous band of measured rows.
"""

from __future__ import annotations

import re
from statistics import median

from . import geometry
from . import layout_regions as regions
from .layout_values import measurement
from .sources import union

# Keep compound measurements in their literal printed scale. A mass qualified
# by a chemical formula cannot be converted as if it were an unqualified mass.
_SPECIES = r"(?:[A-Z][a-z]?[0-9₀-₉]*){1,5}e?"
_RATE = r"(?:\s+(?:yr|year|day|h|s|m)[−-][12]|\s*/\s*(?:yr|year|day|h|s|m2))"
_COMPOUND = re.compile(
    rf"[\[(]\s*([kMGTmµμ]?(?:[gt]\s*{_SPECIES}{_RATE}?|(?:g|t|W|J|m|mol){_RATE}))\s*[\])]"
)
_AXIS = re.compile(
    r"\b(?:probabilit(?:y|ies)|likelihood|percentiles?|quantiles?)\b", re.IGNORECASE
)


def _percent_axis(cells):
    """A shared parent above a labeled probability axis is not a % measurement."""
    heads = {c["c"]: c for c in cells if c["r"] == 0}
    if (
        len(heads) < 3
        or len({c["column"] for c in cells}) != 1
        or len({tuple(c["column_bbox"]) for c in cells}) != 1
        or len({c["row"] for c in heads.values()}) != 1
        or not _AXIS.search(cells[0]["row"])
        or any(c["unit"] != "%" or c["uncertainty_text"] for c in heads.values())
    ):
        return cells
    body = [c for c in cells if c["r"] > 0]
    if len(body) < 2 * len(heads) or any(
        c["unit"] == "%" or c["c"] not in heads for c in body
    ):
        return cells
    levels = [
        float(c["number_text"].replace("−", "-").replace(",", ""))
        for c in heads.values()
    ]
    if not (
        0 <= min(levels)
        and max(levels) <= 100
        and len(set(levels)) == len(levels)
        and (levels == sorted(levels) or levels == sorted(levels, reverse=True))
    ):
        return cells
    for cell in body:
        head = heads[cell["c"]]
        cell["column_headers"].extend(head["row_headers"])
        cell["column_headers"].append({"text": head["value"], "bbox": head["bbox"]})
        cell["column"] += " / " + head["row"] + " / " + head["value"]
        cell["column_bbox"] = union([h["bbox"] for h in cell["column_headers"]])
        cell["r"] -= 1
    return body


def _labels(table):
    cells = _percent_axis(table["cells"])
    table["cells"] = cells
    # A detached subscript in the *previous* label sometimes becomes a
    # group heading for every subsequent row. Check both physical axes.
    orphaned = set()
    parents = {
        tuple(h["bbox"])
        for cell in cells
        for h in cell["column_headers"][:-1]
        if _COMPOUND.search(h["text"])
    }
    prior = None
    for cell in cells:
        row = cell["row_headers"]
        if (
            prior
            and prior != cell["row_bbox"]
            and len(row) > 1
            and row[0]["text"].isdigit()
        ):
            left, top, right, bottom = row[0]["bbox"]
            x0, y0, x1, y1 = prior
            if (
                x0 < (left + right) / 2 < x1
                and y0 < (top + bottom) / 2 < y1
                and (right - left) * (bottom - top) < 0.2 * (x1 - x0) * (y1 - y0)
            ):
                orphaned.add(tuple(row[0]["bbox"]))
        if len(row) > 1 and tuple(row[0]["bbox"]) in orphaned:
            cell["row_headers"] = row[1:]
            cell["row"] = " / ".join(h["text"] for h in row[1:])
        prior = cell["row_headers"][-1]["bbox"]
        # A wrapped parent heading can have children in adjacent columns
        # while the stub column has its own physically separate label.
        headers = cell["column_headers"]
        if len(headers) > 1 and tuple(headers[-1]["bbox"]) in parents:
            a, b = (h["bbox"] for h in headers[-2:])
            if (a[2] < b[0] or b[2] < a[0]) and (a[3] < b[1] or b[3] < a[1]):
                cell["column_headers"] = headers[:-1]
                cell["column"] = " / ".join(h["text"] for h in headers[:-1])
                cell["column_bbox"] = union([h["bbox"] for h in headers[:-1]])
        if not cell["unit"] and not cell["unit_source"]:
            labels = set(_COMPOUND.findall(cell["column"]))
            if len(labels) == 1:
                cell["unit"] = labels.pop()
                cell["unit_source"] = "column"


def _physical_band(frame, words, left, right, lo, hi, title):
    """Look across segmented rails or an open top for one aligned text header."""
    low = max(lo - 42, title.y1 if title.y1 <= lo else 0)
    high = min(hi + 32, title.y0 if title.y0 >= hi else frame.height)
    rows = regions.lines(
        [w for w in words if left - 1 <= w.x <= right + 1 and low < w.y < high]
    )
    if not 4 <= len(rows) <= 150:
        return
    slots = [geometry._slots(row) for row in rows]
    core = [i for i, row in enumerate(rows) if lo < row[0].y < hi]
    if len(core) < 3:
        return
    width = len(slots[core[0]][1])
    if not 2 <= width <= 32 or any(len(slots[i][1]) != width for i in core):
        return
    centers = [median(slots[i][1][j].x for i in core) for j in range(width)]
    height = median(slots[i][1][0].height for i in core)

    def aligned(i):
        names, values = slots[i]
        return (
            len(values) == width
            and len(regions.phrases(names)) == 1
            and all(
                measurement(w.text) and abs(w.x - x) <= height
                for w, x in zip(values, centers, strict=True)
            )
        )

    if not all(aligned(i) for i in core):
        return
    start, end = core[0], core[-1]
    while start > 0 and aligned(start - 1):
        start -= 1
    while end + 1 < len(rows) and aligned(end + 1):
        end += 1
    if not start or any(
        rows[i][0].y - rows[i - 1][0].y > 2 * height for i in range(start, end + 1)
    ):
        return
    headings = regions.phrases(rows[start - 1])
    if len(headings) not in (width, width + 1) or any(
        not re.search(r"[a-zA-Z]", w.text) or abs(w.x - x) > 1.35 * height
        for w, x in zip(headings[-width:], centers, strict=True)
    ):
        return
    if len({w.text for w in headings[-width:]}) != width:
        return
    keep = rows[start - 1 : end + 1]
    return [w for row in keep for w in row]


def _fallback(frame, paper_id, version, original):
    labels = [(n, t) for n, t in regions._labels(frame, []) if n]
    if len(labels) != 1:
        return
    number, title = labels[0]
    bands, _ = regions._rulings(frame)
    if not bands or len(bands) > 128:
        return
    tokens = frame.tp.extractWORDS()
    if len(tokens) > 6000:
        return
    spans = [frame.span(w[:4], w[4]) for w in tokens if w[4].strip()]
    for (left, right), ys in bands.items():
        if not 2 <= len(ys) <= 140 or not regions._overlap(title, left, right):
            continue
        lo, hi = min(ys), max(ys)
        distance = max(lo - title.y1, title.y0 - hi)
        if not 0 <= distance <= 42:
            continue
        words = _physical_band(frame, spans, left, right, lo, hi, title)
        if not words:
            continue
        area = (left, min(w.y0 for w in words), right, max(w.y1 for w in words))
        grid = regions.Region(
            title,
            number,
            area,
            distance,
            sorted({area[1], *ys, area[3]}),
            [],
            [],
            [],
            words,
            [],
            [],
        )
        cells, panel = geometry._cells(frame, grid, "candidate")
        if not cells or panel or any(not c["column"] for c in cells):
            continue
        # Replacing an existing partial extraction must preserve every one
        # of its physical values, with at least one additional observed row.
        if original:
            if number != original["number"] or title.text != original["caption"]:
                continue
            previous = {(tuple(c["bbox"]), c["value"]) for c in original["cells"]}
            if not previous < {(tuple(c["bbox"]), c["value"]) for c in cells}:
                continue
        return {
            "paper_id": paper_id,
            "page": frame.page.number + 1,
            "version": version,
            "layout_angle": frame.angle,
            "number": number,
            "caption": title.text,
            "caption_bbox": frame.box(title.rect),
            "panel": "",
            "bbox": frame.box(area),
            "notes": original["notes"] if original else "",
            "note_bboxes": original["note_bboxes"] if original else [],
            "panel_bboxes": [],
            "cells": cells,
        }


def tables(page, paper_id, version=1, *, paired=False, bands=False):
    """Extract the same schema as geometry.tables without touching the PDF."""
    result = geometry.tables(page, paper_id, version, paired=paired, bands=bands)
    if not result or (
        len(result) == 1
        and not result[0]["panel"]
        and all(measurement(c["column"]) for c in result[0]["cells"])
    ):
        for frame in regions.frames(page):
            repaired = _fallback(
                frame, paper_id, version, result[0] if result else None
            )
            if repaired:
                result = [repaired]
                break
    for table in result:
        _labels(table)
    return result
