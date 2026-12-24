"""Document-order passages, geometry-backed table views, and physical source provenance."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from math import isfinite

import pymupdf

from research import documents
from research.documents import card, key

MAX_TABLE_CELLS = 12000
MAX_CARDS = 4200


def valid_box(box):
    return (
        isinstance(box, (list, tuple))
        and len(box) == 4
        and all(type(v) in (float, int) and isfinite(v) for v in box)
        and 0 <= box[0] < box[2] <= 1
        and 0 <= box[1] < box[3] <= 1
    )


def union(boxes):
    items = [x for x in boxes if valid_box(x)]
    return (
        [
            min(b[0] for b in items),
            min(b[1] for b in items),
            max(b[2] for b in items),
            max(b[3] for b in items),
        ]
        if items
        else []
    )


def grid_rows(cells):
    rows = defaultdict(list)
    for cell in cells:
        rows[cell["r"]].append(cell)
    return [sorted(cells, key=lambda c: c["c"]) for _, cells in sorted(rows.items())]


def header(table):
    base = table.get("caption") or (
        "Table " + str(table.get("number") or table.get("table_number") or "")
    )
    return " | ".join(x.strip() for x in (base, table.get("panel", "")) if x)


def matrix_text(cells, code=None):
    """Keep explicit labels for irregular panels. Cell codes exist only in a prompted view."""
    rows = grid_rows(cells)
    cols = {}
    for cell in cells:
        cols.setdefault(cell["c"], set()).add(cell["column"])
    regular = all(len(labels) == 1 for labels in cols.values()) and all(
        len({x["row"] for x in row}) == 1 for row in rows
    )

    def value(x):
        suffix = (
            f" {x['unit']}" if x.get("unit") and x["unit"] not in x["value"] else ""
        )
        return (
            (("[" + code(x) + "] ") if code else "")
            + x.get("display_value", x["value"])
            + suffix
        )

    if regular:
        ids = sorted(cols)
        lines = ["Row | " + " | ".join(next(iter(cols[c])) for c in ids)]
        for row in rows:
            by_col = {x["c"]: value(x) for x in row}
            lines.append(
                row[0]["row"] + " | " + " | ".join(by_col.get(c, "—") for c in ids)
            )
        return "\n".join(lines)
    return "\n".join(f"{x['row']} | {x['column']} = {value(x)}" for x in cells)


def grid(cells, *, panel_boxes=()):
    """Map stable physical cells to the existing table inspector without inventing empty values."""
    by_col = {}
    for cell in cells:
        by_col.setdefault(cell["c"], {})[cell["column"]] = cell
    rows = grid_rows(cells)
    if not all(len(col) == 1 for col in by_col.values()) or any(
        len({cell["row"] for cell in row}) != 1 for row in rows
    ):
        return {
            "cells": [["Row", "Column", "Value"]]
            + [[x["row"], x["column"], x["value"]] for x in cells],
            "cell_bboxes": [[[], [], []]]
            + [[x["row_bbox"], x["column_bbox"], x["bbox"]] for x in cells],
            "header_bboxes": [[], [], list(panel_boxes)],
        }
    cols = sorted(by_col)
    examples = [next(iter(by_col[i].values())) for i in cols]
    data = [["Row"] + [x["column"] for x in examples]]
    boxes = [[[]] + [x["column_bbox"] for x in examples]]
    headers = [[]] + [
        [w["bbox"] for w in x.get("column_headers", [])] + list(panel_boxes)
        for x in examples
    ]
    for row in rows:
        here = {x["c"]: x for x in row}
        data.append(
            [row[0]["row"]] + [here[i]["value"] if i in here else "" for i in cols]
        )
        boxes.append(
            [row[0]["row_bbox"]] + [here[i]["bbox"] if i in here else [] for i in cols]
        )
    return {"cells": data, "cell_bboxes": boxes, "header_bboxes": headers}


def cell_views(table):
    """Partition only between rows. Each partition preserves the complete header and caption."""
    raw = table["cells"]
    if not raw or not valid_box(table["bbox"]):
        return
    pid, pg = table["paper_id"], table["page"]
    gid = key(
        "table26", pid, pg, table["number"], table["bbox"], table.get("panel", "")
    )
    cells = []
    seen = set()
    for x in raw:
        if not x.get("number_text") or not valid_box(x["bbox"]):
            continue
        k = key("value26", gid, x["bbox"], x["value"])
        if k in seen:
            continue
        seen.add(k)
        cells.append(x | {"cell_id": k})
    parts = []
    group = []
    for row in grid_rows(cells):
        if group and (
            len(group) + len(row) > 40 or len(matrix_text(group + row)) > 1200
        ):
            parts.append(group)
            group = []
        group.extend(row)
    if group:
        parts.append(group)
    for i, subset in enumerate(parts):
        text = header(table) + "\n" + matrix_text(subset)
        if notes := table.get("notes"):
            text += "\n" + notes[:480]
        if len(text) > 6800 or len(subset) > 180:
            continue
        bbox = union([x["bbox"] for x in subset] + [x["row_bbox"] for x in subset])
        item = card(
            pid,
            text,
            pg,
            bbox,
            "table",
            table.get("version", 1),
            table_number=str(table["number"]),
            caption=table["caption"],
            caption_bbox=table.get("caption_bbox", []),
            panel=table.get("panel", ""),
            panel_bboxes=table.get("panel_bboxes", []),
            note_bboxes=table.get("note_bboxes", []),
            notes=table.get("notes", "")[:480],
            table_id=gid,
            table_bbox=table["bbox"],
            part=i,
            parts=len(parts),
            observations=subset,
            source_format="table26",
            **grid(subset, panel_boxes=table.get("panel_bboxes", [])),
        )
        yield item


def measurement(view, cell):
    """Materialize a precise one-cell citation from a previous view. No text from a model."""
    original = next(
        (x for x in view["observations"] if x["cell_id"] == cell["cell_id"]), None
    )
    if original != cell:
        raise ValueError("Foreign or changed cell")
    row = [
        x
        for x in view["observations"]
        if x["r"] == cell["r"] and x["row"] == cell["row"]
    ]
    text = header(view) + "\n" + matrix_text(row)
    if view.get("notes"):
        text += "\n" + view["notes"]
    return view | {
        "id": key("cell26", view["id"], cell["cell_id"]),
        "parent_id": view["id"],
        "observations": [cell],
        "context_cells": [x for x in row if x != cell],
        **grid(row, panel_boxes=view.get("panel_bboxes", [])),
        "text": text,
        "bbox": cell["bbox"],
        "row_bbox": cell["row_bbox"],
        "column_bbox": cell["column_bbox"],
    }


def physical(e):
    data = {
        "paper_id": e["paper_id"],
        "evidence_id": e["id"],
        "page": e.get("page", 0),
        "bbox": e.get("bbox", []),
        "version": e.get("version", 1),
    }
    if e.get("observations"):
        data.update(
            table=e["table_number"],
            caption_bbox=e.get("caption_bbox", []),
            cells=[
                {
                    k: cell[k]
                    for k in (
                        "cell_id",
                        "r",
                        "c",
                        "row",
                        "column",
                        "value",
                        "bbox",
                        "row_bbox",
                        "column_bbox",
                    )
                    if k in cell
                }
                for cell in e["observations"]
            ],
        )
    return data


def recover(
    project,
    paper,
    *,
    narrative=None,
    focus=False,
    scoped=False,
    separate_refs=False,
    mark_refs=False,
    paired=False,
    bands=False,
    segmented=False,
    contrast=False,
):
    """Recreate a structured view from the exact bytes owned by this project, on demand."""
    if narrative is None:
        from .geometry import tables
    else:
        from .tables40 import tables

        if paired or bands:
            from functools import partial

            tables = partial(tables, paired=paired, bands=bands)

    if scoped:
        from .table_scope40 import scoped_views as render_views
    else:
        render_views = cell_views

    if not paper.get("has_pdf") or not paper.get("digest"):
        return [], []
    path = documents.pdf_path(project, paper["digest"])
    if not path.is_file():
        raise FileNotFoundError("PDF needed for table anchors")
    if path.stat().st_size > documents.PDF_LIMIT or path.is_symlink():
        raise ValueError("Invalid document file")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != paper["digest"]:
            raise ValueError("Document no longer matches the catalog")
    rows, notes = [], []
    remaining = MAX_TABLE_CELLS
    with documents.PDF_LOCK, pymupdf.open(path) as doc:
        if doc.needs_pass or not 1 <= len(doc) <= 150:
            raise ValueError("Invalid PDF")
        citations = None
        if (separate_refs or mark_refs) and narrative is not None:
            from .superscript40 import index

            try:
                citations = index(doc)
            except (RuntimeError, ValueError, KeyError, IndexError, ArithmeticError):
                notes.append("上标引文位置不确定，保留原始文字。")
        section, seen = "", set()
        for page in doc:
            if narrative is not None:
                from .paragraphs import paragraphs

                parts, section = paragraphs(
                    page, paper, section, seen, citations=citations, preserve=mark_refs
                )
                narrative.extend(parts)
                if len(narrative) > MAX_CARDS:
                    raise ValueError("Too many paragraphs")
            if focus and remaining < 0:
                continue
            try:
                grids = tables(page, paper["id"], paper.get("version", 1))
                extra = segmented and not grids
                if extra:
                    from . import grid40

                    grids = grid40.recover(page, paper["id"], paper.get("version", 1))
                    if contrast and not grids:
                        from . import filled40

                        grids = filled40.recover(
                            page, paper["id"], paper.get("version", 1)
                        )
                for grid in grids:
                    if contrast and extra:
                        from .conditions40 import percent_scale

                        percent_scale(grid)
                    remaining -= len(grid["cells"])
                    if remaining < 0:
                        notes.append("结构化表格达到容量上限，后续页面仅使用正文。")
                        if focus:
                            break
                        return rows, notes
                    for view in render_views(grid):
                        if narrative is not None:
                            view["axis_version"] = 41 if focus else 40
                        if contrast and extra:
                            view["contrast40"] = True
                        rows.append(view)
            except (
                ValueError,
                RuntimeError,
                IndexError,
                KeyError,
                ArithmeticError,
            ) as exc:
                notes.append(
                    f"第 {page.number + 1} 页表格结构未确认，保留正文 · {type(exc).__name__}"
                )
    return rows, notes


def in_page(rows):
    """Restore two-column page order where both columns contain substantial prose."""

    def rect(e):
        return e["bbox"] if valid_box(e.get("bbox")) else [0.0, 0.0, 1.0, 1.0]

    def lane(e):
        x, _, right, _ = rect(e)
        if right <= 0.535 and x < 0.42:
            return "left"
        if x >= 0.445 and right > 0.595:
            return "right"
        return "wide"

    def sequential(e):
        b = rect(e)
        return b[1], b[0]

    flow = sorted(rows, key=sequential)
    if not all(
        sum(len(e["text"]) for e in rows if lane(e) == k and e["kind"] == "text") > 180
        for k in ("left", "right")
    ):
        return flow
    result = []
    region = []
    for item in flow:
        if lane(item) == "wide":
            result.extend(sorted(region, key=lane))
            region.clear()
            result.append(item)
        else:
            region.append(item)
    return result + sorted(region, key=lane)


def passages(
    project,
    paper,
    *,
    structured=True,
    semantic_blocks=False,
    focus=False,
    scoped=False,
    separate_refs=False,
    mark_refs=False,
    paired=False,
    bands=False,
    segmented=False,
    contrast=False,
):
    narrative = [] if semantic_blocks and structured else None
    if narrative is not None:
        views, notes = recover(
            project,
            paper,
            narrative=narrative,
            focus=focus,
            scoped=scoped,
            separate_refs=separate_refs,
            mark_refs=mark_refs,
            paired=paired,
            bands=bands,
            segmented=segmented,
            contrast=contrast,
        )
    else:
        views, notes = recover(project, paper) if structured else ([], [])
    replaced = {(e["page"], e["table_number"]) for e in views}
    pages = defaultdict(list)
    blocks = paper.get("blocks") or documents.abstract_cards(paper)
    if focus and narrative:
        from .focus40 import running_matter

        dropped = running_matter(narrative)
        narrative = [r for r in narrative if r["id"] not in dropped]
    if narrative and (focus or not notes):
        blocks = narrative + [e for e in blocks if e["kind"] != "text"]
    for e in blocks:
        if e["paper_id"] != paper["id"] or e.get("version", 1) != paper.get(
            "version", 1
        ):
            raise ValueError("Stale evidence")
        if (
            e["kind"] == "table"
            and (e["page"], str(e.get("table_number", ""))) in replaced
        ):
            continue
        pages[e.get("page", 0)].append(e)
    for e in views:
        pages[e["page"]].append(e)
    ordered = {e["id"]: e for page in sorted(pages) for e in in_page(pages[page])}
    if len(ordered) > MAX_CARDS:
        raise ValueError("Document has too many evidence cards")
    return list(ordered.values()), notes
