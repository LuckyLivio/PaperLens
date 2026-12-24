"""Physical CPU replay only. No question, answer or scoring material."""

import argparse
import json
from collections import Counter
from dataclasses import replace

import pymupdf

from research.accuracy import filled40, grid40
from research.accuracy import layout_regions as regions
from research.accuracy.tables40 import tables
from scripts.verify_grid40 import SIZES, physical, sources


def baseline(page, pid):
    return tables(page, pid, paired=True, bands=True) or grid40.recover(page, pid)


def rejection_checks(page, t):
    """Corrupt geometry or labels in memory only. No edits to the input PDF."""
    frame = next(regions.frames(page))
    (title,) = [s for n, s in regions._labels(frame, []) if n == t["number"]]
    strips = [
        r for p in page.get_cdrawings() if (r := filled40._rectangle(p)) is not None
    ]
    hs = [r for r in strips if r.width > r.height]
    vs = [r for r in strips if r.width < r.height]
    xs, ys = filled40._axes(title, hs, vs)
    mid = (ys[1] + ys[2]) / 2
    inner = [v for v in vs if v.y0 < mid < v.y1 and xs[0] < v.x0 < xs[-1]]
    assert inner
    assert not filled40._axes(title, hs, [r for r in vs if r is not inner[0]])
    assert not filled40._axes(title, hs, [r for r in vs if r not in inner])
    segment = next(h for h in hs if h.y0 < ys[2] < h.y1 and abs(h.x0 - xs[0]) < 0.1)
    assert not filled40._axes(title, [r for r in hs if r is not segment], vs)
    words = [
        frame.span(w[:4], w[4].strip()) for w in frame.tp.extractWORDS() if w[4].strip()
    ]

    def parse(tokens):
        return filled40._complete(frame, title, tokens, xs, ys)

    assert parse(words) == t["cells"]
    # Duplicating a complete row path must fail even if the values differ.
    cut = xs[len(t["cells"][0]["stub_headers"])]
    stub1 = [w for w in words if xs[0] < w.x < cut and ys[1] < w.y < ys[2]]
    stub2 = [w for w in words if xs[0] < w.x < cut and ys[2] < w.y < ys[3]]
    assert stub1 and stub2
    dy = ys[2] - ys[1]
    duplicate = [replace(w, y0=w.y0 + dy, y1=w.y1 + dy) for w in stub1]
    assert not parse([w for w in words if w not in stub2] + duplicate)
    value = next(w for w in words if cut < w.x < xs[-1] and ys[1] < w.y < ys[2])
    assert not parse([w for w in words if w is not value])
    assert not parse(
        [replace(w, text=w.text + "%") if w is value else w for w in words]
    )
    return 6


def scan(group):
    counts = Counter()
    added = []
    for path in sources(group):
        counts["papers"] += 1
        with pymupdf.open(path) as doc:
            for page in doc:
                counts["pages"] += 1
                old = baseline(page, path.stem)
                new = baseline(page, path.stem) or filled40.recover(page, path.stem)
                counts["old_tables"] += len(old)
                counts["old_cells"] += sum(len(t["cells"]) for t in old)
                counts["old_changed_pages"] += int(bool(old) and old != new)
                assert not old or old == new
                if old:
                    continue
                for t in new:
                    physical(page, t)
                    counts["negative_checks"] += rejection_checks(page, t)
                    counts["new_cells"] += len(t["cells"])
                    added.append((path.stem, t["page"], t["number"], len(t["cells"])))
    return {**counts, "new_tables": added}


if __name__ == "__main__":
    groups = list(SIZES)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=[*groups, "all"], default="all", nargs="?")
    opts = parser.parse_args()
    for name in groups if opts.group == "all" else [opts.group]:
        print(json.dumps({name: scan(name)}), flush=True)
