"""Extract intact vector grids drawn with a continuous top and thin filled strips."""

import re
from itertools import pairwise

import pymupdf

from research.accuracy import grid40
from research.accuracy import layout_regions as regions
from research.accuracy.layout_values import measurement

_EPS = 0.1  # PDF points. Joins come from the drawn rectangles, never word spacing.


def _rectangle(path):
    if path["type"] != "f" or path.get("fill_opacity", 0) < 0.9:
        return
    box = pymupdf.Rect(path["rect"])
    if not (
        0.05 <= min(box.width, box.height) <= 1.5 and max(box.width, box.height) > 5
    ):
        return
    items = path["items"]
    if len(items) == 1 and items[0][0] == "re":
        return box
    # A fill implicitly closes a three-edge path. Its bounding box alone is
    # not sufficient: require four distinct corners in perimeter order.
    if len(items) not in (3, 4) or any(e[0] != "l" for e in items):
        return
    if any(a[2] != b[1] for a, b in pairwise(items)):
        return
    points = [items[0][1], *(e[2] for e in items)]
    if len(points) == 4:
        points.append(points[0])
    if points[-1] != points[0] or set(points) != {
        (x, y) for x in (box.x0, box.x1) for y in (box.y0, box.y1)
    }:
        return
    if all(a == x or b == y for (a, b), (x, y) in pairwise(points)):
        return box


def _axes(title, horizontal, vertical):
    tops = [
        r
        for r in horizontal
        if 0 <= r.y0 - title.y1 <= title.height
        and abs(r.x0 - title.x0) < title.height
        and title.x1 <= r.x1 + _EPS
    ]
    if len(tops) != 1:
        return
    top = tops[0]
    left, right = top.x0, top.x1
    hs = [
        r for r in horizontal if r.x1 > left and r.x0 < right and r.y0 > top.y0 + _EPS
    ]
    vs = [r for r in vertical if r.x1 > left and r.x0 < right and r.y1 > top.y1 + _EPS]
    ys = [(top.y0 + top.y1) / 2]
    xs = []
    y = top.y1
    while len(ys) <= 150:
        bars = sorted((r for r in vs if abs(r.y0 - y) <= _EPS), key=lambda r: r.x0)
        if not bars:
            # Missing all dividers in a row must not silently truncate a table.
            if xs and any(
                y + _EPS < r.y1 <= y + 1.5 * (ys[-1] - ys[-2])
                and any(abs(r.x0 - x) < 1 for x in xs[:-1])
                for r in hs
            ):
                return
            break
        if not 2 <= len(bars) <= 33:
            return
        edge = bars[0].y1
        if not 5 < edge - y <= 50 or any(
            abs(v.y1 - edge) > _EPS or abs(v.width - top.height) > _EPS for v in bars
        ):
            return
        # No extra partial rulings may cross the interior of a row.
        if sum(v.y0 < edge - _EPS and v.y1 > y + _EPS for v in vs) != len(bars):
            return
        pieces = sorted(
            (r for r in hs if y + _EPS < r.y1 <= edge + _EPS), key=lambda r: r.x0
        )
        if len(pieces) != len(bars) + 1:
            return
        limits = zip(
            [left, *(v.x1 for v in bars)], [*(v.x0 for v in bars), right], strict=True
        )
        if any(
            abs(h.x0 - a) > _EPS
            or abs(h.x1 - b) > _EPS
            or abs(h.y1 - edge) > _EPS
            or abs(h.height - top.height) > _EPS
            for h, (a, b) in zip(pieces, limits, strict=True)
        ):
            return
        current = [left, *((v.x0 + v.x1) / 2 for v in bars), right]
        if xs and (
            len(current) != len(xs)
            or any(abs(a - b) > _EPS for a, b in zip(current, xs, strict=True))
        ):
            return
        xs = current
        ys.append(edge - top.height / 2)
        y = edge
    if 4 <= len(ys) <= 151 and not any(abs(v.y0 - y) <= _EPS for v in vs):
        return xs, ys


def _complete(frame, title, words, xs, ys):
    dividers = [True] * (len(xs) - 2)
    rows = grid40._matrix(words, xs, ys, dividers)
    if not rows or not all(all(row) for row in rows):
        return
    if any(measurement(label.text) for label in rows[0]):
        return
    cells = grid40._cells(frame, title, rows, [False] * len(ys), dividers)
    if not cells:
        return
    n = len(rows[0]) - len(cells[0]["stub_headers"])
    if n < 2 or len(cells) != (len(rows) - 1) * n:
        return
    if len({tuple(c["bbox"]) for c in cells}) != len(cells):
        return
    if any(c["marks"] or c["uncertainty_text"] for c in cells):
        return
    if any(len({c["unit"] for c in cells if c["c"] == j}) != 1 for j in range(n)):
        return
    return cells


def recover(page, paper_id, version=1):
    """Call only if neither the ordinary tables nor grid40.recover found a table."""
    frame = next(regions.frames(page), None)
    if not frame or page.rotation or frame.angle:
        return []
    rotated = []
    labels = [
        (n, t)
        for n, t in regions._labels(frame, rotated)
        if n and not re.search(r"\bcont(?:inued|[.])", t.text, re.IGNORECASE)
    ]
    if not 1 <= len(labels) <= 12:
        return []
    paths = page.get_cdrawings()
    if len(paths) > 16000:
        return []
    strips = [r for path in paths if (r := _rectangle(path)) is not None]
    horizontal = [r for r in strips if r.width > r.height]
    vertical = [r for r in strips if r.width < r.height]
    if len(horizontal) < 10 or len(vertical) < 6:
        return []
    tokens = frame.tp.extractWORDS()
    if len(tokens) > 6000:
        return []
    words = [frame.span(w[:4], w[4].strip()) for w in tokens if w[4].strip()]
    result = []
    for number, title in labels:
        axes = _axes(title, horizontal, vertical)
        if not axes:
            continue
        xs, ys = axes
        if any(xs[0] < w.x < xs[-1] and ys[0] < w.y < ys[-1] for w in rotated):
            continue
        cells = _complete(frame, title, words, xs, ys)
        if not cells:
            continue
        result.append(
            {
                "paper_id": paper_id,
                "page": page.number + 1,
                "version": version,
                "layout_angle": 0,
                "number": number,
                "caption": title.text,
                "caption_bbox": frame.box(title.rect),
                "panel": "",
                "bbox": frame.box((xs[0], ys[0], xs[-1], ys[-1])),
                "notes": "",
                "note_bboxes": [],
                "panel_bboxes": [],
                "cells": cells,
            }
        )
    result.sort(key=lambda t: t["bbox"][1])
    if len({t["number"] for t in result}) != len(result) or any(
        a["bbox"][3] >= b["bbox"][1] for a, b in pairwise(result)
    ):
        return []
    return result
