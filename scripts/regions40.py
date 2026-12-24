"""Read-only development check of every cell and the gate for answer forms."""

from __future__ import annotations

import argparse
import json
from collections import Counter

import pymupdf

from eval26 import ledger
from research.accuracy.tables40 import tables
from scripts.eval40 import HOME, development_root, inputs


def shape(table):
    """Include row and column labels, geometry and every original value."""
    return sorted(
        (
            tuple(c["bbox"]),
            tuple(c["row_bbox"]),
            tuple(c["column_bbox"]),
            c["value"],
            c["row"],
            c["column"],
            c.get("unit", ""),
        )
        for c in table["cells"]
    )


def compare(cohort):
    tag = {"development": "G", "transfer": "TG", "field": "XG2"}[cohort]
    questions, files = inputs(development_root(cohort))
    run = "26-DEV40-" + tag
    archive = HOME / "runs" / (run + ".jsonl.gz")
    published = json.loads((ledger.ROOT / "eval40" / (run + ".json")).read_bytes())
    manifest = json.loads((HOME / "runs" / (run + "-manifest.json")).read_bytes())
    if (
        published["policy"]["revision"] != "accuracy-40g"
        or ledger.sha(archive) != published["summary"]["archive_sha256"]
        or manifest["files"] != {k: pair[1] for k, pair in files.items()}
    ):
        raise ValueError("Not a verified G archive")
    counts = Counter()
    for q, row in zip(questions, ledger.read(archive), strict=True):
        if (
            row["error"]
            or row["id"] != q["id"]
            or row["topic"] != q["topic"]
            or list(row["mapping"].values()) != q["paper_ids"]
        ):
            raise ValueError("Incomplete or changed development input")
        counts["questions"] += 1
        counts["form_checks"] += row["audit"]["plan"]["kind"] == "measurement"
    return scan(files, counts)


def scan(files, counts):
    for key, (path, expected) in files.items():
        if ledger.sha(path) != expected:
            raise ValueError("Local development PDF changed")
        counts["papers"] += 1
        with pymupdf.open(path) as doc:
            for page in doc:
                baseline = tables(page, key)
                paired = tables(page, key, paired=True)
                counts["pages"] += 1
                counts["tables"] += len(baseline)
                counts["cells"] += sum(len(t["cells"]) for t in baseline)
                counts["changed_pages"] += baseline != paired
                counts["changed_cell_pages"] += list(map(shape, baseline)) != list(
                    map(shape, paired)
                )
                counts["reassigned_cells"] += sum(
                    len(a["cells"])
                    for a, b in zip(baseline, paired, strict=True)
                    if a["number"] != b["number"] and shape(a) == shape(b)
                )
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cohort", choices=["development", "transfer", "field", "historical"]
    )
    source = parser.parse_args().cohort
    if source == "historical":
        from eval26.devset import base_files

        data = scan(base_files(), Counter())
    else:
        data = compare(source)
    print(json.dumps({source: data}, indent=2))
