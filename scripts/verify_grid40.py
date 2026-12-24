"""CPU-only replay of published development PDFs. No prompts or scoring inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter

import pymupdf

from eval26.ledger import ROOT
from research.accuracy.grid40 import recover
from research.accuracy.layout_values import measurement
from research.accuracy.sources import cell_views
from research.accuracy.sources import measurement as bind_cell
from research.accuracy.tables40 import tables

HOME = ROOT / ".local/agent40"
SIZES = {
    "reading": 2,
    "field": 2,
    "transfer": 3,
    "development": 9,
    "historical": 14,
    "byline": 2,
}


def sources(group):
    if group == "historical":
        catalogs = [
            (ROOT / f"eval{v}/dev/papers.jsonl", ROOT / f".local/agent{v}/dev")
            for v in ("24", "25")
        ]
    else:
        folder = HOME / ("dev" if group == "development" else group)
        catalogs = [(folder / "sources.jsonl", folder)]
    files = []
    for catalog, directory in catalogs:
        for line in catalog.read_text(encoding="utf8").splitlines():
            source = json.loads(line)
            path = (directory / (source["id"] + ".pdf")).resolve()
            if (
                path.parent != directory.resolve()
                or hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]
            ):
                raise ValueError(f"Changed development PDF {source['id']}")
            files.append(path)
    assert len(set(files)) == len(files) == SIZES[group]
    return files


def physical(page, table):
    """Check new readings with an independent vector grid and text extraction."""
    width, height = page.rect.width, page.rect.height

    def rect(box):
        return pymupdf.Rect(
            [a * b for a, b in zip(box, (width, height) * 2, strict=True)]
        )

    def inside(tag, cell):
        # Source boxes were normalized to six decimal places.
        eps = max(width, height) * 1e-6
        return tag in (pymupdf.Rect(cell) + (-eps, -eps, eps, eps))

    boundary = rect(table["bbox"])
    candidates = [
        t
        for t in page.find_tables(strategy="lines_strict").tables
        if max(abs(a - b) for a, b in zip(t.bbox, boundary, strict=True)) < 1
    ]
    assert len(candidates) == 1
    native = candidates[0]
    words = page.get_text("words")

    def contents(box):
        r = rect(box)
        return " ".join(
            w[4].strip()
            for w in sorted(words, key=lambda w: w[0])
            if ((w[0] + w[2]) / 2, (w[1] + w[3]) / 2) in r
        )

    positions = {}
    grid = native.extract()
    for i, line in enumerate(grid):
        for j, value in enumerate(line):
            if value and measurement(value):
                positions[i, j] = (value, pymupdf.Rect(native.rows[i].cells[j]))
    cells = table["cells"]
    assert len({(c["row"], c["column"]) for c in cells}) == len(cells)
    assert len({(c["r"], c["c"]) for c in cells}) == len(cells)
    for c in cells:
        r = rect(c["bbox"])
        matched = [
            k
            for k, (value, slot) in positions.items()
            if "".join(value.split()) == "".join(c["value"].split())
            and measurement(value) == measurement(c["value"])
            and inside(r, slot)
        ]
        assert len(matched) == 1 and contents(c["bbox"]) == c["value"], c
        i, j = matched[0]
        _, slot = positions.pop(matched[0])
        x, y = (slot.x0 + slot.x1) / 2, (slot.y0 + slot.y1) / 2
        # Each level must actually span this column, including merged parents
        # whose label alone could be off to one side.
        for level, h in enumerate(c["column_headers"]):
            owners = [
                pymupdf.Rect(cell)
                for cell in native.rows[level].cells
                if cell and inside(rect(h["bbox"]), cell)
            ]
            assert len(owners) == 1 and owners[0].x0 < x < owners[0].x1
        leaf = rect(c["row_headers"][-1]["bbox"])
        assert slot.y0 <= leaf.y0 < leaf.y1 <= slot.y1 and leaf.x1 < slot.x0
        for h in c["row_headers"][:-1]:
            tag = rect(h["bbox"])
            assert tag.x1 < slot.x0
            owners = [
                (k, pymupdf.Rect(cell))
                for k in range(i + 1)
                for cell in native.rows[k].cells[:j]
                if cell and inside(tag, cell)
            ]
            assert len(owners) == 1
            k, owner = owners[0]
            if not owner.y0 <= y <= owner.y1:
                # An intermediate row label must be the last empty data row
                # preceding this entry, in the same stub as its leaf.
                assert leaf.x0 >= owner.x0 and leaf.x1 <= owner.x1
                assert not any(grid[k][j:]) and all(
                    any(row[j:]) for row in grid[k + 1 : i]
                )
        assert c["number_text"] == measurement(c["value"])[0]
        for key in ("row", "column", "stub"):
            headers = c[key + "_headers"]
            assert c[key] == " / ".join(contents(h["bbox"]) for h in headers)
        assert not measurement(c["value"])[2] or c["unit"] == measurement(c["value"])[2]
    assert not positions, positions
    views = list(cell_views(table))
    assert sum(len(v["observations"]) for v in views) == len(cells)
    for v in views:
        for cell in v["observations"]:
            bound = bind_cell(v, cell)
            for name in ("row_bbox", "column_bbox", "bbox"):
                assert bound[name] == cell[name]


def scan(group):
    totals = Counter()
    added = []
    for path in sources(group):
        totals["papers"] += 1
        with pymupdf.open(path) as doc:
            for page in doc:
                totals["pages"] += 1
                old = tables(page, path.stem, paired=True, bands=True)
                result = tables(page, path.stem, paired=True, bands=True)
                if not result:
                    result = recover(page, path.stem)
                totals["old_tables"] += len(old)
                totals["old_cells"] += sum(len(t["cells"]) for t in old)
                totals["old_changed_pages"] += int(bool(old) and old != result)
                assert not old or old == result
                if not old:
                    for t in result:
                        assert (
                            t["paper_id"] == path.stem and t["page"] == page.number + 1
                        )
                        physical(page, t)
                        added.append(
                            [path.stem, t["page"], t["number"], len(t["cells"])]
                        )
                        totals["new_cells"] += len(t["cells"])
    return {**totals, "new_tables": added}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=[*SIZES, "all"], default="all", nargs="?")
    opt = parser.parse_args()
    for group in SIZES if opt.group == "all" else [opt.group]:
        print(json.dumps({group: scan(group)}), flush=True)
