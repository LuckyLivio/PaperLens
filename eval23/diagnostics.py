"""Read-only fact, cost and alert breakdown, additional to the prespecified paired score."""

import gzip
import json
from collections import Counter
from statistics import median

from .corpus import BASE, OUT, records


def counts(rows):
    total = Counter()
    for r in rows:
        total.update(r["metrics"]["counts"])
    return dict(
        questions=len(rows),
        passes=sum(x["metrics"]["complete"] for x in rows),
        **total,
        model_targets=sum(r["model_score"]["counts"]["grounded"] for r in rows),
    )


def main():
    qs = {x["id"]: x for x in records(BASE / "heldout/questions.jsonl")}
    with gzip.open(OUT / "heldout.jsonl.gz", "rt", encoding="utf8") as src:
        rows = list(map(json.loads, src))
    arms = {}
    for a in ("v22", "single", "one", "matrix"):
        r = [x for x in rows if x["arm"] == a]
        assert len(r) == len(qs) == len({x["id"] for x in r})
        assert all(
            x["budget"]["calls"] <= 64 and x["budget"]["tokens"] <= 12288 and not x["budget"]["retries"]
            for x in r
        )
        kinds = sorted({x["kind"] for x in qs.values()})
        costs = dict(
            total_tokens=sum(x["budget"]["tokens"] for x in r),
            generated_tokens=sum(x["budget"].get("completion_tokens", 0) for x in r),
            seconds=sum(x["seconds"] for x in r),
            median_seconds=median(x["seconds"] for x in r),
            first_cold=[x["seconds"] for x in r if x["cold"]],
            warm_median=median(x["seconds"] for x in r if not x["cold"]),
            warnings=sum(bool(x["warnings"]) for x in r),
        )
        arms[a] = dict(
            total=counts(r),
            costs=costs,
            by_kind={k: counts([x for x in r if qs[x["id"]]["kind"] == k]) for k in kinds},
        )
    cases = []
    for r in rows:
        if r["arm"] != "matrix":
            continue
        alerts = r["matrix"]["alerts"]
        q = qs[r["id"]]
        if not alerts and q["kind"] != "conflict":
            continue
        lookup = {x["id"]: x for x in r["insights"]}
        cases.append(
            dict(
                id=q["id"],
                question=q["topic"],
                kind=q["kind"],
                rubric=q["rubric"],
                signal=r["matrix"]["assessment"],
                linked=[a | dict(quote=lookup[a["claim_id"]]["passages"][0]) for a in alerts],
            )
        )
    result = dict(arms=arms, peak_process_allocated_MiB=max(x["peak_MiB"] for x in rows), premise_audit=cases)
    (OUT / "diagnostics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
