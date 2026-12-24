"""Recover source-linked numeric cells from a selectable PDF page.

Use the original (unrotated) coordinates for all layout calculations. Export the
same rotated, normalized boxes as the workbench. No model or answer text is used.
"""

import re
from collections import Counter
from statistics import median

from .layout_headers import condition_for, headings, right_conditions, row_names
from .layout_regions import combine, frames, lines, phrases, regions
from .layout_values import BLANK, UNIT_TOKEN, measurement, resolve_unit

_INTEGER_LIST = re.compile(r"\d+(?:,\d+)+")


def _slots(line):
    """Coalesce split uncertainty, thousands and unit tokens, never two plain numbers."""
    seq = []
    i = 0
    while i < len(line):
        word = line[i]
        end = i + 1
        if (
            measurement(word.text)
            or word.text.endswith(",")
            or word.text in {"−", "-", "+"}
        ):
            for j in range(i + 1, min(i + 5, len(line))):
                w = line[j]
                if w.x0 - line[j - 1].x1 > 0.45 * word.height or (
                    not UNIT_TOKEN.fullmatch(w.text)
                    and not w.text.startswith(("±", "("))
                    and line[j - 1].text not in {"−", "-", "+", "±"}
                    and not line[j - 1].text.endswith(",")
                ):
                    break
                temp = combine(line[i : j + 1])
                if measurement(temp.text):
                    word = temp
                    end = j + 1
        seq.append(word)
        i = end
    # Numeric cells usually form a contiguous suffix after all condition fields.
    start = len(seq)
    while start > 0 and (
        measurement(seq[start - 1].text)
        or seq[start - 1].text in BLANK
        or _INTEGER_LIST.fullmatch(seq[start - 1].text)
    ):
        start -= 1
    start = max(start, 1)
    return seq[:start], seq[start:]


def _anchor(words):
    return median(w.x for w in words)


def _sections(content, grid):
    """Separate header conditions from data and mid-table section labels."""
    rows = [_slots(row) for row in content]
    sizes = Counter(
        len(body) for _, body in rows if body and any(measurement(v.text) for v in body)
    )
    if not sizes:
        return
    width, support = sizes.most_common(1)[0]
    if support < 2 or width > 64:
        return
    regular = [i for i, (_, cells) in enumerate(rows) if len(cells) == width]
    centers = [_anchor([rows[i][1][j] for i in regular]) for j in range(width)]
    height = median(w.height for i in regular for w in rows[i][1])
    data = []
    for i in regular:
        _desc, cells = rows[i]
        if any(
            abs(x - w.x) > max(4, 1.35 * height)
            for x, w in zip(centers, cells, strict=True)
        ):
            continue
        # A row of repeated rates spanning the whole table can be the last header.
        if (
            width >= 3
            and (i == regular[0] or i - 1 not in regular)
            and len({w.text for w in cells}) <= width / 2
            and len({w.text for w in cells}) > 1
            and any(0 < y - cells[0].y < 1.15 * height for y in grid.rules[1:-1])
        ):
            continue
        if i == 0:
            continue
        data.append(i)
    if len(data) < 2:
        return
    cutoff = (
        max(rows[i][0][-1].x1 for i in data) + min(rows[i][1][0].x0 for i in data)
    ) / 2
    groups = []
    for i in data:
        if not groups or i != groups[-1][-1] + 1:
            groups.append([])
        groups[-1].append(i)
    start = 0
    last = None
    stub = []
    for indices in groups:
        above = content[start : indices[0]]
        start = indices[-1] + 1
        if not above or len(above) > 8:
            continue
        side = []
        if (
            len(above[-1]) == 1
            and (len(above) > 1 or last)
            and width > 1
            and (
                len(above) == 1
                or any(above[-2][0].y < y < above[-1][0].y for y in grid.rules)
            )
        ):
            side = above[-1]
            above = above[:-1]
        if above:
            # An irregular data row (e.g. a cell with an unseen annotation)
            # must never supply headers for the rows that follow it.
            if any(sum("±" in w.text for w in line) >= 2 for line in above):
                continue
            layers, titles = headings(above, centers, cutoff, grid)
            if titles:
                stub = titles
            if last and len(above) == 1 and len(phrases(above[0])) < width:
                layers = [
                    [*p, child[-1]] if child else p
                    for p, child in zip(layers, last, strict=True)
                ]
            last = layers
        if not last or not all(last):
            continue
        body = [rows[i] for i in indices]
        labels = row_names(body, stub, grid)
        yield (
            stub,
            side,
            last,
            [(lbl, cells) for lbl, (_, cells) in zip(labels, body, strict=True)],
        )


def _join(parts):
    return " / ".join(w.text for w in parts)


def _cells(frame, grid, mode):
    caption = grid.title.text
    vertical = [
        label
        for label in grid.rotated
        if label.x < grid.area[0] + 0.4 * (grid.area[2] - grid.area[0])
    ]
    content = lines(
        [
            w
            for w in grid.words
            if not any(
                label.x0 <= w.x <= label.x1 and label.y0 <= w.y <= label.y1
                for label in vertical
            )
        ]
    )
    if not 3 <= len(content) <= 150:
        return [], []
    content, conditions = right_conditions(content, grid)
    cells = []
    r = 0
    panel_parts = grid.sections
    for stub, side, layers, rows in _sections(content, grid):
        # A comma-delimited feature vector can look like a thousands-separated
        # integer in one row. Never consume that column as scalar measurements.
        vector = {
            i
            for _, values in rows
            for i, w in enumerate(values)
            if _INTEGER_LIST.fullmatch(w.text) and not measurement(w.text)
        }
        if (
            len(stub) > 1
            and len({round(w.y) for w in stub}) > 1
            and all(w.x < rows[0][1][0].x0 for w in stub)
        ):
            panel_parts = grid.sections + stub
        panel = _join(panel_parts)
        stub_headers = [{"text": w.text, "bbox": frame.box(w.rect)} for w in stub]
        for parts, values in rows:
            if not parts:
                continue
            extras = condition_for(values[0].y, conditions, grid)
            row = [*side, *parts, *extras]
            qualified_row = _join(row)
            if len(parts) == len(stub) == 1 and measurement(parts[0].text):
                # An experimental setting is not a unit for the measured value.
                row = [*side, *stub, *parts, *extras]
            if mode == "flat":
                row = parts[-1:]
            row_name = _join(row)
            # Keep the primary row highlight local. Remote grouping conditions
            # have their own rectangles in row_headers.
            local = [
                w
                for w in parts
                if w not in stub
                and w not in vertical
                and abs(w.y - values[0].y) < 0.55 * values[0].height
            ]
            if not local:
                continue
            row_box = frame.box(combine(local).rect)
            row_headers = [{"text": w.text, "bbox": frame.box(w.rect)} for w in row]
            for c, (value, heads) in enumerate(zip(values, layers, strict=True)):
                parsed = measurement(value.text)
                if not parsed or c in vector:
                    continue
                number, spread, unit, kind, marks = parsed
                unit, origin = resolve_unit(
                    unit, qualified_row, _join(heads), panel, caption
                )
                if mode == "flat":
                    heads = heads[-1:]
                column = _join(heads)
                cells.append(
                    {
                        "row": row_name,
                        "column": column,
                        "r": r,
                        "c": c,
                        "value": value.text,
                        "unit": unit,
                        "unit_source": origin,
                        "number_text": number,
                        "uncertainty_text": spread,
                        "uncertainty_notation": kind,
                        "marks": marks,
                        "bbox": frame.box(value.rect),
                        "row_bbox": row_box,
                        "column_bbox": frame.box(combine(heads).rect),
                        "row_headers": row_headers,
                        "column_headers": [
                            {"text": w.text, "bbox": frame.box(w.rect)} for w in heads
                        ],
                        "stub": _join(stub),
                        "stub_headers": stub_headers,
                    }
                )
            r += 1
    return cells, panel_parts


def _parse(page, pid, version, mode, *, paired=False, bands=False):
    def candidates(view):
        if bands:
            from .bands40 import candidates as expanded

            return expanded(view)
        if paired:
            from .pairs40 import resolve

            return resolve(regions(view))
        return regions(view)

    results = []
    occupied = []
    for candidate, frame in sorted(
        ((region, view) for view in frames(page) for region in candidates(view)),
        key=lambda pair: pair[0].distance,
    ):
        rect = frame.source(candidate.area)
        if any(
            (rect & prior).get_area() > 0.6 * min(rect.get_area(), prior.get_area())
            for prior in occupied
        ):
            continue
        cells, panel = _cells(frame, candidate, mode)
        if bands and cells:
            from .row_bands40 import enrich

            cells = enrich(frame, candidate, cells)
        if not cells:
            continue
        occupied.append(rect)
        notes = [w.text for w in candidate.notes]
        note_boxes = [frame.box(w.rect) for w in candidate.notes]
        markers = {m for c in cells for m in c["marks"]}
        for sentence in re.split(r"(?<=[.!?])\s+", candidate.title.text):
            if markers.intersection(sentence):
                notes.append(sentence)
                note_boxes.append(frame.box(candidate.title.rect))
        results.append(
            {
                "paper_id": pid,
                "page": page.number + 1,
                "version": version,
                "layout_angle": frame.angle,
                "number": candidate.number,
                "caption": candidate.title.text,
                "caption_bbox": frame.box(candidate.title.rect),
                "panel": _join(panel),
                "bbox": frame.box(candidate.area),
                "notes": " / ".join(notes),
                "note_bboxes": note_boxes,
                "panel_bboxes": [frame.box(w.rect) for w in panel],
                "cells": cells,
            }
        )
    return sorted(results, key=lambda item: (item["bbox"][1], item["bbox"][0]))


def tables(page, pid, version=1, *, paired=False, bands=False):
    """Extract numeric tables. r and c are zero-based within a physical panel."""
    return _parse(page, pid, version, "candidate", paired=paired, bands=bands)


def development(page, pid, variant):
    if variant not in {"flat"}:
        raise ValueError("Unknown development variant")
    return _parse(page, pid, 1, variant)
