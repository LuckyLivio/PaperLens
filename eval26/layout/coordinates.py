"""Read source PDF words independently at exported normalized positions."""

import json
import re
import sys
from collections import Counter, defaultdict

import pymupdf

from .labels import CACHE, files

# Two entirely sideways tables. Desired numerators are observed error bars,
# not accuracy percentages to be renormalized.
SIDEWAYS = {
    28: [
        ("CoraML", "GCN", "Random", "62.51±4.31"),
        ("CoraML", "SGC", "GEEM", "71.39†±3.37"),
        ("Citeseer", "GCN", "SEAL", "79.19±4.86"),
        ("Pubmed", "GCN", "Random", "61.56±4.52"),
        ("AmazonPhotos", "GCN", "Random", "79.06±3.86"),
        ("AmazonComputers", "GCN", "Random", "69.80±3.43"),
    ],
    29: [
        ("CoraML", "GCN", "Random", "72.80±3.74"),
        ("Citeseer", "GCN", "SEAL", "87.69±2.00"),
        ("Pubmed", "GCN", "Random", "67.60±5.10"),
        ("AmazonPhotos", "GCN", "Random", "85.76±3.16"),
        ("AmazonComputers", "GCN", "Random", "77.25±3.74"),
        ("AmazonComputers", "SGC", "Inputs", "81.19†±2.25"),
    ],
}


def check(trial):
    pdfs = files()
    root = CACHE / trial
    by_source = defaultdict(list)
    stats = Counter()
    failures = []
    for row in (root / "tables.jsonl").read_bytes().splitlines():
        t = json.loads(row)
        by_source[(t["paper_id"], t["page"])].append(t)
    for (pid, n), tables in by_source.items():
        with pymupdf.open(pdfs[pid]) as doc:
            source = doc[n - 1]
            width, height = source.rect.width, source.rect.height
            assert not source.rotation
            words = [
                ((x0 + x1) / 2 / width, (y0 + y1) / 2 / height, text)
                for x0, y0, x1, y1, text, *_ in source.get_text("words")
            ]
        for t in tables:
            found = {}
            assert t["caption"] and t["paper_id"] == pid
            rotated = bool(t["layout_angle"])
            if rotated:
                stats["sideways_tables"] += 1
            rc = set()
            for c in t["cells"]:
                assert (c["r"], c["c"]) not in rc
                rc.add((c["r"], c["c"]))
                for field in ("bbox", "row_bbox", "column_bbox"):
                    a, b, d, e = c[field]
                    assert 0 <= a < d <= 1 and 0 <= b < e <= 1
                a, b, d, e = c["bbox"]
                inside = [
                    (x, y, word) for x, y, word in words if a <= x <= d and b <= y <= e
                ]
                order = {
                    0: lambda w: w[0],
                    90: lambda w: -w[1],
                    180: lambda w: -w[0],
                    270: lambda w: w[1],
                }
                raw = "".join(
                    q[2] for q in sorted(inside, key=order[t["layout_angle"]])
                )
                exact = raw == "".join(c["value"].split())
                if not exact:
                    failures.append((pid, n, t["number"], c["value"], raw))
                stats["value_boxes"] += 1
                stats["value_boxes_exact"] += exact
                stats["sideways_cells"] += rotated
                stats["sideways_exact"] += int(rotated and exact)
                stats["numeric_spread_in_header"] += int(
                    "±" in c["column"] and bool(re.search(r"\d±\d", c["column"]))
                )
                for item in [*c["row_headers"], *c["column_headers"]]:
                    key = (tuple(item["bbox"]), item["text"])
                    if key not in found:
                        a, b, d, e = item["bbox"]
                        target = Counter(item["text"].split())
                        actual = Counter(
                            word for x, y, word in words if a <= x <= d and b <= y <= e
                        )
                        found[key] = target <= actual
                        stats["header_boxes"] += 1
                        stats["header_boxes_contain_words"] += int(found[key])
    for n, probes in SIDEWAYS.items():
        for dataset, method, column, value in probes:
            cells = [
                c
                for t in by_source["fuchsgruber24a", n]
                if t["number"] == str(n - 23)
                for c in t["cells"]
                if c["row"] == dataset + " / " + method
                and column in c["column"]
                and c["value"] == value
            ]
            stats["sideways_probes"] += 1
            stats["sideways_probe_hits"] += int(len(cells) == 1)
            if len(cells) != 1:
                failures.append(("sideways", n, dataset, method, column, value))
    print(json.dumps(stats, sort_keys=True))
    if failures:
        print(failures[:15])
    return dict(stats), failures


if __name__ == "__main__":
    check(sys.argv[1])
