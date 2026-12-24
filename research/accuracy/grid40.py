"""Candidate for pages without earlier results. Only intact segmented vector grids."""

import re
from bisect import bisect_right
from collections import defaultdict
from itertools import pairwise

from research.accuracy import layout_regions as regions
from research.accuracy.layout_values import BLANK, measurement, resolve_unit


def _rules(page):
    horizontal, vertical = defaultdict(list), defaultdict(list)
    for path in page.get_cdrawings():
        if path["type"] != "s" or (path["width"] or 0) > 1.5:
            continue
        for part in path["items"]:
            if part[0] != "l":
                continue
            _, (a, b), (x, y) = part
            if abs(b - y) < 0.05 and abs(a - x) > 4:
                horizontal[round(y, 1)].append((min(x, a), max(x, a)))
            elif abs(a - x) < 0.05 and abs(b - y) > 4:
                vertical[round(x, 1)].append((min(y, b), max(y, b)))
    return horizontal, vertical


def _grid(title, horizontal, vertical):
    # Each horizontal segment is one physical column, even under a merged heading.
    tops = [y for y in horizontal if 0 <= y - title.y1 <= title.height]
    if len(tops) != 1:
        return
    top = tops[0]
    segments = sorted(horizontal[top])
    if not 3 <= len(segments) <= 34 or any(
        abs(a[1] - b[0]) > 0.6 for a, b in pairwise(segments)
    ):
        return
    xs = [a for a, _ in segments] + [segments[-1][1]]
    if abs(title.x0 - xs[0]) > title.height or title.x1 > xs[-1] + title.height:
        return
    # Only the leading stub may span multiple rows. All body dividers must end
    # on the adjacent rails. Do not infer absent separators from text alignment.
    bars = [
        next((vertical[k] for k in vertical if abs(k - x) < 0.2), []) for x in xs[1:-1]
    ]
    if any(not bar for bar in bars):
        return
    ys, carry, junctions = [top], [False], []
    for y in sorted(h for h in horizontal if h > top):
        if not 5 < y - ys[-1] < 50:
            break
        row = sorted(horizontal[y])
        if len(row) not in (len(segments), len(segments) - 1):
            break
        if any(
            abs(a - c) > 0.6 or abs(b - d) > 0.6
            for (a, b), (c, d) in zip(row, segments[-len(row) :], strict=True)
        ):
            break
        dividers = [
            any(abs(a - ys[-1]) < 0.75 and abs(b - y) < 0.75 for a, b in bar)
            for bar in bars
        ]
        if not any(dividers):
            break
        if junctions and not all(dividers):
            return
        junctions.append(dividers)
        carry.append(len(row) < len(segments))
        ys.append(y)
    if not 4 <= len(ys) <= 151 or carry[-1] or carry[1]:
        return
    if any(abs(a - ys[-1]) < 0.75 for bar in bars for a, _ in bar):
        return  # truncated grid
    return xs, ys, carry, junctions[0]


def _matrix(words, xs, ys, dividers):
    # Assign words by centre, then verify the entire native box. Blank cells
    # remain blank. Only the top row may contain spanning column parents.
    top = [0] + [i for i, v in enumerate(dividers, 1) if v] + [len(xs) - 1]
    slots = defaultdict(list)
    for w in words:
        if not (xs[0] < w.x < xs[-1] and ys[0] < w.y < ys[-1]):
            continue
        i, j = bisect_right(ys, w.y) - 1, bisect_right(xs, w.x) - 1
        if i == 0:
            g = bisect_right(top, j) - 1
            j, right = top[g : g + 2]
        else:
            right = j + 1
        if (
            w.x0 < xs[j] - 0.5
            or w.x1 > xs[right] + 0.5
            or w.y0 < ys[i] - 0.5
            or w.y1 > ys[i + 1] + 0.5
        ):
            return
        slots[i, j].append(w)
    data = [[None] * (len(xs) - 1) for _ in ys[:-1]]
    for (i, j), parts in slots.items():
        lines = regions.lines(parts)
        if len(lines) != 1:
            return
        data[i][j] = regions.combine(lines[0])
    if not all(dividers):
        for a, b in pairwise(top):
            data[0][a:b] = [data[0][a]] * (b - a)
    return data


def _name(words):
    return " / ".join(w.text for w in words)


def _cells(frame, title, rows, carry, dividers):
    depth = 1 if all(dividers) else 2
    labels, body = rows[depth - 1], rows[depth:]
    width = len(labels)
    numeric = [
        j
        for j in range(width)
        if any(row[j] and measurement(row[j].text) for row in body)
    ]
    if not numeric:
        return
    start = numeric[0]
    if start not in (1, 2) or width - start < 2 or numeric != list(range(start, width)):
        return
    if not all(dividers[:start]) or any(carry[: depth + 1]):
        return
    stub = [w for w in labels[:start] if w]
    if not stub:
        return
    heads = [[row[j] for row in rows[:depth]] for j in numeric]
    if any(not w or measurement(w.text) for group in heads for w in group):
        return
    if len({_name(group).casefold() for group in heads}) != len(heads):
        return
    if depth == 2:
        # Repeated children need a complete, equally ordered set under every parent.
        groups = defaultdict(list)
        for parent, child in heads:
            groups[parent].append(child.text)
        if len(groups) < 2 or len(set(map(tuple, groups.values()))) != 1:
            return

    def refs(words):
        return [{"text": w.text, "bbox": frame.box(w.rect)} for w in words]

    result, seen, profiles = [], set(), defaultdict(set)
    parent = section = None
    for i, line in enumerate(body, depth):
        row, values = line[:start], line[start:]
        if carry[i]:
            if start != 2 or not parent or row[0]:
                return
            row = [parent, row[1]]
        else:
            parent = row[0]
            if start == 2:
                section = None
        if not all(row):
            return
        if not any(values):
            if start == 1 or not any(carry) or i == len(rows) - 1 or not carry[i + 1]:
                return
            section = row[-1]
            continue
        path = row[:-1] + ([section] if section else []) + row[-1:]
        name = _name(path)
        if name.casefold() in seen:
            return
        seen.add(name.casefold())
        local = row[1:] if carry[i] else row
        count = 0
        for col, (value, head) in enumerate(zip(values, heads, strict=True)):
            if not value or value.text in BLANK:
                continue
            parsed = measurement(value.text)
            if not parsed:
                return
            number, spread, literal, notation, marks = parsed
            column = _name(head)
            inherited, source = resolve_unit("", name, column, "", title.text)
            if source == "ambiguous" or literal and inherited and inherited != literal:
                return
            unit = literal or inherited
            profiles[head[-1].text].add(unit)
            count += 1
            result.append(
                {
                    "row": name,
                    "column": column,
                    "r": len(seen) - 1,
                    "c": col,
                    "value": value.text,
                    "unit": unit,
                    "unit_source": "value" if literal else source,
                    "number_text": number,
                    "uncertainty_text": spread,
                    "uncertainty_notation": notation,
                    "marks": marks,
                    "bbox": frame.box(value.rect),
                    "row_bbox": frame.box(regions.combine(local).rect),
                    "column_bbox": frame.box(regions.combine(head).rect),
                    "row_headers": refs(path),
                    "column_headers": refs(head),
                    "stub": _name(stub),
                    "stub_headers": refs(stub),
                }
            )
        if not count:
            return
    if len(seen) < 2 or depth == 2 and any(len(s) != 1 for s in profiles.values()):
        return
    return result


def recover(page, paper_id, version=1):
    """Call only on a page for which the primary parser returned no cells."""
    frame = next(regions.frames(page), None)
    if not frame or frame.angle or page.rotation:
        return []
    rotated = []
    labels = [
        (n, t)
        for n, t in regions._labels(frame, rotated)
        if n and not re.search(r"\bcont(?:inued|[.])", t.text, re.IGNORECASE)
    ]
    if not 1 <= len(labels) <= 12:
        return []
    horizontal, vertical = _rules(page)
    if not vertical or not 4 <= len(horizontal) <= 500:
        return []
    tokens = frame.tp.extractWORDS()
    if len(tokens) > 6000:
        return []
    words = [frame.span(w[:4], w[4].strip()) for w in tokens if w[4].strip()]
    result = []
    for number, title in labels:
        grid = _grid(title, horizontal, vertical)
        if not grid:
            continue
        xs, ys, carry, dividers = grid
        if any(xs[0] < w.x < xs[-1] and ys[0] < w.y < ys[-1] for w in rotated):
            continue
        rows = _matrix(words, xs, ys, dividers)
        if not rows:
            continue
        cells = _cells(frame, title, rows, carry, dividers)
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
    if len({t["number"] for t in result}) != len(result) or len(
        {tuple(t["bbox"]) for t in result}
    ) != len(result):
        return []
    return sorted(result, key=lambda t: t["bbox"][1])
