"""Pair development counts. Re-grade pre-digest archives locally before comparison."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from statistics import mean

HOME = Path(__file__).resolve().parents[1] / "eval40"


def load(tag):
    if not re.fullmatch(r"26-DEV40-[A-Z0-9]+", tag):
        raise ValueError("Only exported development counts may be compared")
    run, review = [
        json.loads((HOME / (tag + ext)).read_bytes())
        for ext in (".json", "-review.json")
    ]
    ids = [x["id"] for x in run["records"]]
    if (
        not ids
        or len(ids) != len(set(ids))
        or [x["id"] for x in review["records"]] != ids
        or not len(ids) == review["questions"] == run["summary"]["total"]["questions"]
        or not run["run"] == review["run"] == tag
    ):
        raise ValueError("Mismatched or missing records")
    return run, [
        row
        | {
            "reviewed": mark["complete"],
            "both": int(bool(row["complete"] and mark["complete"])),
            "claims": mark["claims"],
            "supported": mark["supported"],
            "extra_errors": mark["extra_errors"],
            "false_rejections": mark["false_rejections"],
        }
        for row, mark in zip(run["records"], review["records"], strict=True)
    ]


def materials(run):
    summary = run["summary"]
    if "scoring_materials_sha256" not in summary:
        from scripts.audit40 import regrade_legacy

        return regrade_legacy(run)
    digest = summary["scoring_materials_sha256"]
    if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("Invalid scoring materials digest")
    return digest


def compare(before, after):
    base, a = load(before)
    candidate, b = load(after)
    for k in ("input", "pdfs"):
        if base[k] != candidate[k]:
            raise ValueError("Run inputs or PDFs differ")
    if base["summary"]["scoring"] != candidate["summary"]["scoring"]:
        raise ValueError("Scoring implementation changed")
    for x, y in zip(a, b, strict=True):
        if any(x[k] != y[k] for k in ("id", "kind", "facts", "calculations")):
            raise ValueError("Unpaired questions or changed denominators")
    digest = materials(base)
    if digest != materials(candidate):
        raise ValueError("Development scoring materials differ")

    # A paired strategy comparison may change the implementation, not the model
    # or its context, search and inference budgets.
    def controls(run):
        values = dict(run["policy"])
        values.pop("revision")
        return values

    if controls(base) != controls(candidate):
        raise ValueError("Different model or runtime controls")

    def counts(rows):
        return {
            "n": len(rows),
            **{
                k: sum(row[k] for row in rows)
                for k in (
                    "complete",
                    "reviewed",
                    "both",
                    "hits",
                    "facts",
                    "calculation_hits",
                    "calculations",
                    "supported",
                    "claims",
                    "false_rejections",
                    "extra_errors",
                    "failure",
                )
            },
            "mean_seconds": round(mean(row["seconds"] for row in rows), 3),
        }

    def change(pairs, metric):
        return {
            key: [y["id"] for x, y in pairs if y[metric] - x[metric] == direction]
            for key, direction in (("gained", 1), ("lost", -1))
        }

    def report(pairs):
        return {
            "before": counts([x for x, _ in pairs]),
            "after": counts([y for _, y in pairs]),
            "strict": change(pairs, "complete"),
            "semantic": change(pairs, "reviewed"),
            "both": change(pairs, "both"),
        }

    pairs = list(zip(a, b, strict=True))
    return {
        "before": before,
        "after": after,
        "scoring_materials_sha256": digest,
        "regraded": [
            r["run"]
            for r in (base, candidate)
            if "scoring_materials_sha256" not in r["summary"]
        ],
        "total": report(pairs),
        "by_kind": {
            k: report([pair for pair in pairs if pair[0]["kind"] == k])
            for k in sorted({x["kind"] for x in a})
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before")
    parser.add_argument("after")
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
