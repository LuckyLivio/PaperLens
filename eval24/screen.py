"""Offline, serial verification. Includes untouched answers, pre-check and published scores."""

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter

from eval22.trial import grade
from research.strong_answer import parse
from research.strong_verify import verify, with_gaps

from .trial import OUT, benchmark, rows


def screen(q, docs, score, row):
    if row["arm"] == "matrix":
        return row
    start = perf_counter()
    ev = row["evidence"]
    items, gaps, rejected = parse(row["raw"], ev, docs, row["slot_plan"], row["local_name"])
    draft = [i | {"status": "supported"} for i in items]
    old = score(q, ev, with_gaps(q["topic"], draft, gaps) if draft or gaps else [])
    checks = verify(items, ev, docs, row["usage"].get("decisions"))
    published = with_gaps(q["topic"], checks, gaps) if checks or gaps else []
    elapsed = perf_counter() - start
    row = row | dict(
        insights=published,
        before=old,
        rejected=rejected,
        verification_seconds=elapsed,
        seconds=row["seconds"] + elapsed,
    )
    return grade(q, row, score)


def screen_all(split, tracks, dest):
    seal = None
    if split == "heldout":
        from .seal import check

        seal = check()
    data = []
    with benchmark(split) as (qs, docs, _, score):
        questions = {q["id"]: q for q in qs}
        for track in tracks:
            for row in rows(OUT / f"{split}-{track}.jsonl.gz"):
                if seal and row["seal"] != seal:
                    raise ValueError("Different freeze")
                q = questions[row["id"]]
                assert row["topic"] == q["topic"]
                data.append(screen(q, docs, score, row))
    with gzip.open(OUT / dest, "xt", encoding="utf8", newline="\n") as f:
        for r in data:
            print(json.dumps(r, ensure_ascii=False, allow_nan=False), file=f)
    for arm in dict.fromkeys(d["arm"] for d in data):
        subset = [d for d in data if d["arm"] == arm]
        for name in ("before", "metrics", "model_score"):
            if name not in subset[0]:
                continue
            m = [d[name] for d in subset]
            print(
                arm,
                name,
                len(m),
                "complete",
                sum(x["complete"] for x in m),
                "grounded",
                sum(x["counts"]["grounded"] for x in m),
                "of",
                sum(x["counts"]["refs"] for x in m),
                "retrieved",
                sum(x["counts"]["retrieved"] for x in m),
                "claims",
                sum(x["counts"]["asserted"] for x in m),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["dev", "heldout"])
    p.add_argument("dest", type=Path)
    p.add_argument(
        "tracks",
        nargs="+",
        choices=["matrix", "small", "large", "large-context", "oss", "oss-read", "oss-focus", "oss-low"],
    )
    args = p.parse_args()
    screen_all(args.split, args.tracks, args.dest)
