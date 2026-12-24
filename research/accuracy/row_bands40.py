"""Recover repeated row hierarchies from horizontal rails and centered labels."""

from __future__ import annotations

from dataclasses import replace
from itertools import pairwise
from statistics import median

from research.accuracy import geometry
from research.accuracy.layout_regions import combine, lines, phrases
from research.accuracy.layout_values import measurement


def _band(words, stubs):
    """Find a centered outer label and repeated, contiguous runs of leaf rows."""
    outer, groups, leaves = [], [], []
    for line in lines(words):
        prefix, values = geometry._slots(line)
        labels = phrases(prefix)
        slots = {}
        for label in labels:
            if measurement(label.text):
                return
            # A label must intersect its own printed stub horizontally. Long
            # left-aligned model names can extend past their header.
            owners = [
                i
                for i, s in enumerate(stubs)
                if min(label.x1, s.x1) > max(label.x0, s.x0)
            ]
            if len(owners) != 1 or owners[0] in slots:
                return
            slots[owners[0]] = label
        if any(not measurement(v.text) for v in values):
            return
        if 0 in slots:
            outer.append(slots[0])
        if len(stubs) == 3 and 1 in slots:
            groups.append((slots[1], values if 2 not in slots else []))
        if len(stubs) - 1 in slots:
            if not values:
                return
            leaves.append((slots[len(stubs) - 1], values))
        elif values and (len(stubs) != 3 or 1 not in slots):
            return
    if not 1 <= len(outer) <= 2 or len(leaves) < 2:
        return
    height = median(name.height for name, _ in leaves)
    step = median(b.y - a.y for (a, _), (b, _) in pairwise(leaves))
    if not 0.8 * height < step < 2.5 * height or any(
        abs(b.y - a.y - step) > 0.17 * height for (a, _), (b, _) in pairwise(leaves)
    ):
        return
    if len(outer) == 2 and (
        outer[1].y - outer[0].y > 1.4 * height
        or not outer[1].text.startswith(("(", "["))
    ):
        return
    root = combine(outer)
    if abs(root.y - (leaves[0][0].y + leaves[-1][0].y) / 2) > 0.26 * height:
        return
    if len(stubs) == 2:
        groups = [(None, [])]
    elif len(groups) < 2:
        return
    size, rem = divmod(len(leaves), len(groups))
    if rem or size < 2:
        return
    rows = []
    signature = []
    for i, (parent, shared) in enumerate(groups):
        chunk = leaves[i * size : (i + 1) * size]
        path = [root]
        if parent:
            mid = (chunk[0][0].y + chunk[-1][0].y) / 2
            # A top-aligned subheading is valid only for a matching repeated
            # sequence without measurements centered on this parent row.
            if abs(parent.y - mid) > 0.22 * height and (
                shared or abs(parent.y - chunk[0][0].y) > 0.2 * height
            ):
                return
            path.append(parent)
        names = tuple(w.text for w, _ in chunk)
        if len(set(names)) != size or signature and names != signature[0][1]:
            return
        signature.append((parent.text if parent else "", names, len(shared)))
        for leaf, values in chunk:
            rows.append(([*path, leaf], values))
        if shared:
            rows.append((path, shared))
    if (
        len({s[0] for s in signature}) != len(signature)
        or len({s[2] for s in signature}) != 1
    ):
        return
    return root.text, signature, rows


def _key(frame, word):
    return tuple(frame.box(word.rect)), word.text


def _cell_key(cell):
    return tuple(cell["bbox"]), cell["value"]


def _split(frame, region, stubs, rows, cells):
    """Parse two disjoint metric bands sharing a body but with distinct baselines."""
    leaf = [v for p, v in rows if len(p) == len(stubs)]
    shared = [v for p, v in rows if len(p) < len(stubs)]
    if len({len(v) for v in leaf}) != 1 or len({len(v) for v in shared}) > 1:
        return
    cut = region.area[2] + 1
    if shared:
        left = max(v[-1].x1 for v in leaf)
        right = min(v[0].x0 for v in shared)
        rails = [
            x
            for a, y, x in region.short_rules
            if region.rules[0] < y < region.rules[1]
            and a < min(v[0].x for v in leaf)
            and left < x < right
        ]
        if len(rails) != 1:
            return
        cut = rails[0]
    metric_start = stubs[-1].x1
    result = []
    for primary, targets, stub in ((True, leaf, stubs[-1]), (False, shared, stubs[-2])):
        if not targets:
            continue
        # Reuse the ordinary parser with the physical header and the body
        # tokens of one band. No synthesized or repeated measurements.
        words = [stub]
        for w in region.words:
            if w.y < region.rules[1] and w.x > metric_start and (w.x < cut) == primary:
                words.append(w)
        for path, values in rows:
            if (len(path) == len(stubs)) == primary:
                words.extend([path[-1], *values])
        group = replace(
            region, words=words, rules=[*region.rules[:2], region.rules[-1]]
        )
        parsed, panel = geometry._cells(frame, group, "candidate")
        if panel or not parsed or len(parsed) != sum(map(len, targets)):
            return
        if len({c["column"] for c in parsed}) != len(targets[0]):
            return
        # Match every column to the bottom-most original heading and reject
        # titles sliding onto adjacent axes or one missing heading being shared.
        indexes = {}
        axis = 1 if (frame.page.rotation + frame.angle) % 180 else 0
        for c in parsed:
            if not c["column"] or c["stub"] != stub.text:
                return
            head = c["column_headers"][-1]["bbox"]
            val = c["bbox"]
            if (
                min(head[axis + 2], val[axis + 2]) <= max(head[axis], val[axis])
                or indexes.setdefault(c["c"], head) != head
            ):
                return
            result.append(
                c
                | {
                    "c": c["c"] + (0 if primary else len(leaf[0])),
                    "stub": cells[0]["stub"],
                    "stub_headers": cells[0]["stub_headers"],
                }
            )
        if len({tuple(v) for v in indexes.values()}) != len(targets[0]):
            return
    return result


def enrich(frame, region, cells):
    """Return the original cells on ambiguity. Never change a physical value."""
    if (
        not cells
        or region.rotated
        or region.sections
        or len(region.rules) < 4
        or len(region.words) > 3000
        or not 2 <= len(cells[0].get("stub_headers", ())) <= 3
    ):
        return cells
    headers = cells[0]["stub_headers"]
    candidates = [
        s
        for row in lines([w for w in region.words if w.y < region.rules[1]])
        for s in phrases(row)
    ]
    stubs = [
        s for s in candidates if {"text": s.text, "bbox": frame.box(s.rect)} in headers
    ]
    if len(stubs) != len(headers) or any(
        a.x1 >= b.x0 or abs(a.y - b.y) > 0.32 * a.height for a, b in pairwise(stubs)
    ):
        return cells
    roots = set()
    signature = None
    rows = []
    for lo, hi in pairwise(region.rules[1:]):
        block = _band([w for w in region.words if lo < w.y < hi], stubs)
        if not block:
            return cells
        name, pattern, group = block
        if name in roots or signature is not None and signature != pattern:
            return cells
        signature = pattern
        roots.add(name)
        rows.extend(group)
    rows.sort(key=lambda row: row[0][-1].y)
    if len({tuple(label.text for label in path) for path, _ in rows}) != len(rows):
        return cells
    keys = {_key(frame, v) for _, values in rows for v in values}
    raw = {_cell_key(c) for c in cells}
    if (
        len(keys) != sum(len(v) for _, v in rows)
        or len(raw) != len(cells)
        or not raw <= keys
    ):
        return cells
    recovered = _split(frame, region, stubs, rows, cells)
    if (
        not recovered
        or len(recovered) != len(keys)
        or {_cell_key(c) for c in recovered} != keys
    ):
        return cells
    by_key = {_cell_key(c): c for c in recovered}
    output = []
    for i, (path, values) in enumerate(rows):
        labels = [{"text": w.text, "bbox": frame.box(w.rect)} for w in path]
        name = " / ".join(w.text for w in path)
        for word in values:
            c = by_key[_key(frame, word)]
            if keys == raw and c["r"] != i:
                return cells
            output.append(
                c
                | {
                    "r": i,
                    "row": name,
                    "row_headers": labels,
                    "row_bbox": labels[-1]["bbox"],
                }
            )
    return cells if output == cells else output
