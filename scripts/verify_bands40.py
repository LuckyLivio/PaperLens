"""Local CPU comparison. Read only the public development PDFs."""

from collections import Counter
from copy import deepcopy
from dataclasses import replace

import pymupdf

from eval26 import ledger
from eval26.devset import base_files
from research.accuracy import geometry
from research.accuracy.layout_regions import lines, phrases
from research.accuracy.row_bands40 import enrich
from research.accuracy.sources import valid_box
from research.accuracy.tables40 import tables
from scripts.eval40 import development_root, inputs


def check_negative(frame, region, cells):
    """Break the physical group structure in one place. Reject the whole repair."""
    words = region.words
    stub = cells[0]["stub_headers"][0]
    outer = next(
        s
        for ln in lines([w for w in words if w.y < region.rules[1]])
        for s in phrases(ln)
        if frame.box(s.rect) == stub["bbox"]
    )
    first = [
        w for w in words if region.rules[1] < w.y < region.rules[2] and w.x0 < outer.x1
    ]
    neg = [
        replace(region, words=[w for w in words if w not in first]),
        replace(
            region,
            words=[
                replace(w, y0=w.y0 + w.height * 0.42, y1=w.y1 + w.height * 0.42)
                if w in first
                else w
                for w in words
            ],
        ),
        replace(region, rules=[*region.rules[:2], *region.rules[3:]]),
    ]
    # Only interleaved parent/child metrics use a unique partial rail as
    # the boundary between the two sets of columns.
    if (
        region.short_rules
        and len({len(c["row_headers"]) for c in enrich(frame, region, cells)}) > 1
    ):
        neg.append(replace(region, short_rules=region.short_rules + region.short_rules))
    for broken in neg:
        assert enrich(frame, broken, cells) is cells
    return len(neg)


def key(cell):
    return tuple(cell["bbox"]), cell["value"]


def check(files):
    stats = Counter()
    for name, (file, digest) in files.items():
        if ledger.sha(file) != digest:
            raise ValueError("Development file changed")
        stats["pdfs"] += 1
        with pymupdf.open(file) as doc:
            stats["pages"] += len(doc)
            for page in doc:
                old = tables(page, name, paired=True)
                new = tables(page, name, paired=True, bands=True)
                if old != new:
                    stats["changed_pages"] += 1
                    old_keys = {key(c) for t in old for c in t["cells"]}
                    new_keys = {key(c) for t in new for c in t["cells"]}
                    assert old_keys <= new_keys
                    stats["added_physical_cells"] += len(new_keys - old_keys)
                    previous = {key(c): t["number"] for t in old for c in t["cells"]}
                    stats["renumbered"] += sum(
                        key(c) in previous and previous[key(c)] != t["number"]
                        for t in new
                        for c in t["cells"]
                    )
                for frame in geometry.frames(page):
                    for region in geometry.regions(frame):
                        stats["candidates"] += 1
                        cells, _ = geometry._cells(frame, region, "candidate")
                        stats["with_cells"] += bool(cells)
                        before = deepcopy(cells)
                        after = enrich(frame, region, cells)
                        assert before == cells
                        if before == after:
                            assert after is cells
                            continue
                        stats["negative_controls"] += check_negative(
                            frame, region, cells
                        )
                        assert enrich(frame, region, after) == after
                        assert set(map(key, cells)) <= set(map(key, after))
                        assert len(set(map(key, after))) == len(after)
                        assert len({(c["r"], c["c"]) for c in after}) == len(after)
                        assert len({(c["row"], c["column"]) for c in after}) == len(
                            after
                        )
                        assert all(
                            valid_box(c[k])
                            for c in after
                            for k in ["row_bbox", "column_bbox", "bbox"]
                        )
                        assert all(
                            c["row_headers"][-1]["bbox"] == c["row_bbox"] for c in after
                        )
                        if not (frame.angle or page.rotation):
                            assert all(
                                c["row_bbox"][2] < c["bbox"][0]
                                and c["column_bbox"][3] < c["bbox"][1]
                                for c in after
                            )
                        print(
                            file.stem,
                            page.number + 1,
                            region.number,
                            len(cells),
                            len(after),
                            len({c["row"] for c in cells}),
                            len({c["row"] for c in after}),
                        )
                        stats["changed"] += 1
                        stats["added"] += len(after) - len(cells)
    print(dict(stats))


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Run with assertions enabled")
    for group in ("development", "transfer", "field", "historical"):
        print(group)
        check(
            base_files()
            if group == "historical"
            else inputs(development_root(group))[1]
        )
