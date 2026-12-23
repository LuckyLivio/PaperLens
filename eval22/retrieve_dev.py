"""Rank the same development pool; report recall before any generation."""

import json
from statistics import mean
from time import perf_counter

from research import slots

from .diagnose import BASE, OUT, corpus, ranking, score


def main():
    papers, pool = corpus("dev")
    outcomes = []
    for s in (BASE / "dev.jsonl").read_text("utf8").splitlines():
        q = json.loads(s)
        spec = slots.plan(q["topic"])
        pr = ranking.rank(q["topic"], pool, "paperrank")
        for arm, cross in [("paper", None), ("slots", False), ("cross", True)]:
            start = perf_counter()
            ev = pr[:12] if cross is None else slots.select(spec, papers, pr, cross=cross)
            secs = perf_counter() - start
            m = score(q, ev, [])
            outcomes.append(dict(id=q["id"], arm=arm, seconds=secs, plan=spec, metrics=m, evidence=ev))
    name = "retrieval-dev"
    target = OUT / (name + ".jsonl")
    n = 0
    while target.exists():
        n += 1
        target = OUT / (name + str(n) + ".jsonl")
    with target.open("x", encoding="utf8") as f:
        for r in outcomes:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for arm in ("paper", "slots", "cross"):
        rows = [r["metrics"] for r in outcomes if r["arm"] == arm and r["metrics"]["counts"]["refs"]]
        print(
            arm,
            {
                k: round(mean(r[k] for r in rows), 4)
                for k in ("mrr", "recall_at_5", "recall_at_10", "paper_recall", "evidence_recall")
            },
        )
    print(target.name)


if __name__ == "__main__":
    main()
