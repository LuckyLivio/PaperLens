"""Post-hoc grading of the public development data only. No generation imports."""

from __future__ import annotations

import argparse

from .devset import base_files, questions
from .ledger import OUT, ROOT, event, pack, read, sha
from .scoring import Scorer, with_geometry


def scoring_version():
    return {p.name: sha(p) for p in sorted((ROOT / "eval26/scoring").glob("*.py"))}


def score_engine():
    q = questions("all")
    docs = [p for v in (24, 25, 26) for p in read(ROOT / f"eval{v}/dev/papers.jsonl")]
    loc = [r for v in (24, 25, 26) for r in read(ROOT / f"eval{v}/dev/locators.jsonl")]
    g = with_geometry(docs, {pid: path for pid, (path, _) in base_files().items()})
    return Scorer(q, g, loc)


def label(row, engine):
    q = engine.questions[row["id"]]
    judged = engine.score(row)
    return {
        "id": row["id"],
        "kind": q["kind"],
        "cluster": q["cluster"],
        "facts": len(q["refs"]),
        "n_calc": len(q.get("calculations", [])),
        "published": sum(
            i.get("status") == "supported" for i in row.get("insights", [])
        ),
        "seconds": row.get("seconds", 0),
        "error": row.get("error"),
        "warnings": row.get("warnings", []),
        **judged,
    }


def aggregate(labels):
    def counts(data):
        return {
            "questions": len(data),
            "complete": sum(x["complete"] for x in data),
            "legacy": sum(x["legacy_complete"] for x in data),
            "refs": sum(x["facts"] for x in data),
            "hits": sum(len(x["hits"]) for x in data),
            "calculations": sum(x["n_calc"] for x in data),
            "correct_calculations": sum(len(x["calculation_hits"]) for x in data),
            "published": sum(x["published"] for x in data),
            "failures": sum(bool(x.get("error")) for x in data),
        }

    return {
        "total": counts(labels),
        "answerable": counts([x for x in labels if x["facts"]]),
        "types": {
            k: counts([x for x in labels if x["kind"] == k])
            for k in sorted({x["kind"] for x in labels})
        },
        "mean_seconds": round(sum(x["seconds"] for x in labels) / len(labels), 3),
    }


def grade(tag, engine, suffix="scores", *, rows=None, echo=True):
    if rows is None:
        rows = read(OUT / (tag + ".jsonl.gz"))
    labels = [label(row, engine) for row in rows]
    summary = aggregate(labels)
    path = OUT / (tag + "-" + suffix + ".jsonl")
    payload = "".join(pack(x) + "\n" for x in labels)
    if not path.exists():
        with path.open("x", encoding="utf8", newline="\n") as out:
            out.write(payload)
        event(
            tag,
            "scored",
            role="development",
            output=path.name,
            code=scoring_version(),
            **summary,
        )
    elif path.read_text("utf8") != payload:
        raise ValueError("Scores changed. Use a new suffix.")
    if echo:
        for r in labels:
            print(
                r["id"],
                r["complete"],
                len(r["hits"]),
                "/",
                r["facts"],
                r["calculation_hits"],
                r["reasons"],
                r["error"],
            )
    print(tag, suffix, summary["total"], "seconds", summary["mean_seconds"])
    return labels


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tags", nargs="+")
    p.add_argument("--suffix", default="scores")
    args = p.parse_args()
    scorer = score_engine()
    for tag in args.tags:
        grade(tag, scorer, args.suffix)
