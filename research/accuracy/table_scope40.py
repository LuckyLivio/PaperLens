"""Opt-in, table-local corrections between physical extraction and card creation.

normalize() returns the same table. It copies changed cells so a second page
that reuses a table number or a dictionary stays independent.
display() returns the value token only. Preserve the original token in the
coordinate, raw grid, physical binding and cell ID.
"""

from __future__ import annotations

import itertools
import re
from collections import defaultdict
from math import isfinite

from research.accuracy.layout_values import UNIT_TOKEN, measurement, resolve_unit

_GROUP = re.compile(r"(?<=\d),[^\S\r\n]+(?=\d{3}(?!\d))")
_COUNT = re.compile(
    r"^(?:#|(?:number|no\.?)\s+of\b|count\b)|\bcount$|^n$", re.IGNORECASE
)
_SCOPE = re.compile(
    r"\b(?:each|every|all|both|only|except|unless|given|shown|reported|measured|expressed)\b",
    re.IGNORECASE,
)
_IDENTIFIER = re.compile(r"([A-Za-z][\w .-]*?)[\s_\-–]+(\d+)$")


def _box(box):
    return (
        isinstance(box, (list, tuple))
        and len(box) == 4
        and all(type(x) in (float, int) and isfinite(x) for x in box)
        and 0 <= box[0] < box[2] <= 1
        and 0 <= box[1] < box[3] <= 1
    )


def _scalar(cell):
    """Only a measured scalar with a physically matching row and column."""
    raw = cell.get("value")
    parsed = measurement(raw) if isinstance(raw, str) else None
    if not parsed or parsed[0] != cell.get("number_text"):
        return False
    value, row, col = (cell.get(k) for k in ("bbox", "row_bbox", "column_bbox"))
    return (
        all(_box(b) for b in (value, row, col))
        and row[2] <= value[0]
        and max(value[1], row[1]) < min(value[3], row[3])
        and col[3] <= value[1]
        and max(value[0], col[0]) < min(value[2], col[2])
    )


def display(cell):
    """Join PDF-inserted gaps only inside a recognized thousands group."""
    raw = cell["value"]
    if (
        not isinstance(raw, str)
        or not _GROUP.search(raw)
        or not _scalar(cell)
        or not _axis(cell, "row")
        or not _axis(cell, "column")
    ):
        return raw
    joined = _GROUP.sub(",", raw)
    return joined if measurement(joined) == measurement(raw) else raw


def _axis(cell, name):
    parts = cell.get(name + "_headers")
    if not isinstance(parts, list) or len(parts) != 1 or not isinstance(parts[0], dict):
        return None
    label = cell.get(name)
    box = cell[name + "_bbox"]
    if (
        isinstance(label, str)
        and label.strip()
        and parts[0].get("text") == label
        and parts[0].get("bbox") == box
    ):
        return label, tuple(box)
    return None


def _columns(table):
    """One regular panel with stable physical axes. Missing entries are fine."""
    outer = table.get("bbox")
    if (
        not _box(outer)
        or not table.get("paper_id")
        or type(table.get("page")) is not int
        or table["page"] < 1
    ):
        return
    rows, columns, groups = {}, {}, defaultdict(dict)
    for cell in table["cells"]:
        if not isinstance(cell, dict) or not _scalar(cell):
            return
        if any(
            cell[k] != table.get(k)
            for k in ("paper_id", "page", "version")
            if k in cell
        ):
            return
        r, c = cell.get("r"), cell.get("c")
        if any(type(x) is not int or x < 0 for x in (r, c)) or r in groups[c]:
            return
        for axis, key, field in ((rows, r, "row"), (columns, c, "column")):
            physical = _axis(cell, field)
            if not physical or axis.setdefault(key, physical) != physical:
                return
        for box in (cell["bbox"], cell["column_bbox"], cell["row_bbox"]):
            if not (
                outer[0] <= box[0]
                and box[2] <= outer[2]
                and outer[1] <= box[1]
                and box[3] <= outer[3]
            ):
                return
        groups[c][r] = cell
    if len(rows) < 3 or len(columns) < 3:
        return
    for axes, dim, index in ((rows, 1, "r"), (columns, 0, "c")):
        spans = {i: [box[dim], box[dim + 2]] for i, (_, box) in axes.items()}
        for cell in table["cells"]:
            span = spans[cell[index]]
            span[0] = min(span[0], cell["bbox"][dim])
            span[1] = max(span[1], cell["bbox"][dim + 2])
        boxes = [spans[i] for i in sorted(axes)]
        if any(a[1] > b[0] for a, b in itertools.pairwise(boxes)):
            return
    if len(groups[min(groups)]) != len(rows):
        return
    return [list(groups[c].values()) for c in sorted(groups)]


def _count_axis(group, caption):
    name = group[0]["column"].strip()
    if (
        UNIT_TOKEN.fullmatch(name.lower())
        or re.search(rf"(?<!\w){re.escape(name)}(?!\w)", caption, re.IGNORECASE)
        or any(not re.fullmatch(r"\d+", cell["number_text"]) for cell in group)
    ):
        return False
    if _COUNT.search(name):
        return True
    # A plural noun alone or a column of integers is too weak. Require
    # corroboration from two distinct counts encoded by one row-name family.
    if not re.fullmatch(r"[A-Za-z][a-z]{2,}s", name) or name.endswith(
        ("us", "is", "ss")
    ):
        return False
    matches = defaultdict(set)
    for cell in group:
        m = _IDENTIFIER.fullmatch(cell["row"].strip())
        if m and m[2] == cell["number_text"]:
            matches[m[1].casefold()].add(m[2])
    return any(len(nums) >= 2 for nums in matches.values())


def normalize(table):
    """Suppress only a weak time-unit fallback on a corroborated leading count."""
    caption = table.get("caption")
    if (
        not isinstance(caption, str)
        or not table.get("cells")
        or table.get("panel")
        or _SCOPE.search(caption)
    ):
        return table
    unit, source = resolve_unit("", "", "", "", caption)
    if source != "caption" or unit not in {"s", "min", "h", "day", "days"}:
        return table
    if any(
        not isinstance(x, dict)
        or x.get("unit_source") != "caption"
        or x.get("unit") != unit
        for x in table["cells"]
    ):
        return table
    groups = _columns(table)
    if not groups or not _count_axis(groups[0], caption):
        return table
    for cell in groups[0]:
        parsed = measurement(cell["value"])
        if (
            parsed[1]
            or parsed[2]
            or resolve_unit("", cell["row"], cell["column"], "", "")[1]
        ):
            return table
    # Time columns may themselves contain integral observations.
    fractional = sum(
        len(group) >= 2 and any("." in x["number_text"] for x in group)
        for group in groups[1:]
    )
    if fractional < 2:
        return table
    target = groups[0][0]["c"]
    table["cells"] = [
        x | {"unit": "", "unit_source": "ambiguous"} if x["c"] == target else x
        for x in table["cells"]
    ]
    return table


def scoped_views(table):
    """Project corrections onto existing physical cards without repartitioning rows."""
    from research.accuracy import sources

    # Each map belongs to just this physical table, including page, panel and version.
    # Render the original cards once so the raw table, card IDs and bindings survive.
    corrected = normalize(dict(table))
    overrides = {}
    for raw, cell in zip(table["cells"], corrected["cells"], strict=True):
        surface = display(cell)
        if surface != cell["value"]:
            cell = cell | {"display_value": surface}
        if cell != raw:
            overrides[tuple(cell["bbox"]), cell["value"]] = cell
    for view in sources.cell_views(table):
        if overrides:
            cells = [
                c | overrides.get((tuple(c["bbox"]), c["value"]), {})
                for c in view["observations"]
            ]
            text = sources.header(view) + "\n" + sources.matrix_text(cells)
            if view.get("notes"):
                text += "\n" + view["notes"]
            view = view | {"observations": cells, "text": text}
        yield view
