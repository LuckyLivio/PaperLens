"""Read-only decomposition of retrieved, selected, verbalized and linked reference atoms."""

import csv
import gzip
import json
from collections import Counter
from statistics import mean

from .sealed import OUT, benchmark


def targets(metric):
    return frozenset(metric["hits"]["cited"])


def phrases(row):
    return [
        dict(status="supported", text=t["premise"], evidence_ids=[t["evidence_id"]])
        for t in row["phase"]["ledger"]
    ]


def drafts(row):
    result = []
    for item in row["insights"]:
        if not item.get("evidence_ids") or item["origin"] == "gap" or item.get("temporary"):
            continue
        result.append(
            dict(status="supported", text=item.get("draft", item["text"]), evidence_ids=item["evidence_ids"])
        )
    return result


def failure_order(q, retrieved, selected, written, final):
    for i, r in enumerate(q["refs"]):
        yield dict(
            id=q["id"],
            kind=q["kind"],
            domain=q["domain"],
            target=i,
            source=r["paper_id"],
            page=r["page"],
            retrieved=int(i in retrieved),
            selected=int(i in selected),
            draft=int(i in written),
            final=int(i in final),
            first_break=(
                "linked"
                if i in final
                else "retrieval"
                if i not in retrieved
                else "selection"
                if i not in selected
                else "writing"
                if i not in written
                else "verification"
            ),
        )


def decompose(q, row, scorer):
    metric = row["metrics"]
    ev = row["evidence"]
    selected = targets(scorer(q, ev, phrases(row)))
    written = targets(scorer(q, ev, drafts(row)))
    retrieved = {int(i) for i in metric["hits"]["ranks"]}
    final = targets(metric)
    if not (selected | written | final) <= retrieved:
        raise ValueError("A reported link has no retrieved witness")
    return list(failure_order(q, retrieved, selected, written, final))


def delta(a, b):
    items = lambda r: {i["id"]: i["text"] for i in r["insights"] if i["status"] == "supported"}
    old = items(a)
    new = items(b)
    bm = b["budget"]
    frames = b["rounds"]
    stats = {
        "id": b["id"],
        "rounds": len(frames),
        "tokens": bm["tokens"],
        "tokens_extra": frames[-1]["tokens"] - frames[0]["tokens"],
        "seconds_diff": round(b["seconds"] - a["seconds"], 4),
        "surface_coverage_diff": frames[-1]["covered"] - frames[0]["covered"],
        "new_statements": sum(old.get(k) != v for k, v in new.items()),
        "lost_statements": sum(new.get(k) != v for k, v in old.items()),
        "new_targets": len(targets(b["metrics"]) - targets(a["metrics"])),
        "lost_targets": len(targets(a["metrics"]) - targets(b["metrics"])),
        "retrieval_diff": b["metrics"]["counts"]["retrieved"] - a["metrics"]["counts"]["retrieved"],
        "complete_diff": b["metrics"]["complete"] - a["metrics"]["complete"],
        "additional_ids": " ".join(
            sorted({e["id"] for e in b["evidence"]} - {e["id"] for e in a["evidence"]})
        ),
    }
    return stats


def csv_file(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    directory = OUT / "heldout"
    with gzip.open(OUT / "heldout.jsonl.gz", "rt", encoding="utf8") as src:
        data = [json.loads(line) for line in src]
    result = {}
    with benchmark("heldout") as (questions, _, _, scorer):
        by_id = {q["id"]: q for q in questions}
        for arm in ("v21", "single", "fixed", "full"):
            rows = [r for r in data if r["arm"] == arm]
            if len(rows) != len(questions):
                raise ValueError("Incomplete comparison")
            claims = [i for r in rows for i in r["insights"] if i["status"] == "supported"]
            lengths = [
                len(" ".join(i["text"] for i in r["insights"] if i["status"] == "supported").split())
                for r in rows
            ]
            result[arm] = dict(
                supported_by_origin=dict(Counter(i["origin"] for i in claims)),
                warnings=sum(bool(r["warnings"]) for r in rows),
                words_per_query=round(mean(lengths), 1),
                output_tokens=sum(r["budget"].get("completion_tokens", 0) for r in rows),
                all_tokens=sum(r["budget"]["tokens"] for r in rows),
                total_seconds=round(sum(r["seconds"] for r in rows), 2),
                max_charged_tokens=max(r["budget"]["tokens"] for r in rows),
                max_calls=max(r["budget"]["calls"] for r in rows),
                answers_with_assertions=sum(bool(n) for n in lengths),
            )
            if arm not in ("fixed", "full"):
                continue
            detail = [x for r in rows for x in decompose(by_id[r["id"]], r, scorer)]
            csv_file(directory / ("flow-" + arm + ".csv"), detail)
            result[arm]["retained_counts"] = {
                k: sum(r[k] for r in detail) for k in ("retrieved", "selected", "draft", "final")
            }
            result[arm]["first_break"] = dict(Counter(x["first_break"] for x in detail))
            result[arm]["rejected_rewrites"] = sum(bool(i.get("draft")) for i in claims)
            result[arm]["verbatim"] = sum(bool(i.get("verbatim")) for i in claims)
    base = {r["id"]: r for r in data if r["arm"] == "fixed"}
    rows = [delta(base[r["id"]], r) for r in data if r["arm"] == "full"]
    csv_file(directory / "feedback.csv", rows)
    changes = [r for r in rows if r["rounds"] > 1]
    result["feedback"] = dict(
        n=len(changes),
        wins=sum(r["complete_diff"] > 0 for r in changes),
        losses=sum(r["complete_diff"] < 0 for r in changes),
        **{
            k: sum(x[k] for x in changes)
            for k in (
                "retrieval_diff",
                "new_targets",
                "lost_targets",
                "new_statements",
                "lost_statements",
                "tokens_extra",
            )
        },
    )
    (directory / "flow.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
