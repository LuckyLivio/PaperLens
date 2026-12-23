"""Exploratory checks on the already recorded blind decisions. No selection or rewriting."""

import gzip
import json
from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from .corpus import BASE, OUT, records


def paired(values):
    delta = np.asarray(values)
    gen = np.random.default_rng(20260222)
    means = delta[gen.integers(0, len(delta), size=(10000, len(delta)))].mean(axis=1)
    return dict(
        mean=float(delta.mean()),
        wins=int(sum(delta > 0)),
        losses=int(sum(delta < 0)),
        ties=int(sum(delta == 0)),
        ci95=np.percentile(means, [2.5, 97.5]).tolist(),
    )


def main():
    grades = records(OUT / "masked-decisions.jsonl")
    key = json.loads((OUT / "audit-key.json").read_text("utf8"))
    q = {x["id"]: x for x in records(BASE / "heldout/questions.jsonl")}
    questions = defaultdict(dict)
    for r in grades:
        qid, arm = key[r["case"]]
        questions[qid][arm] = [
            (int(x["status"] == "supported"), int(x["status"] == "supported" and x["relevant"]))
            for x in r["judgments"]
        ]
    assert len(questions) == len({q[id]["cluster"] for id in questions}) == 13
    checks = {}
    for scope in ("all", "same_count_prefix"):
        measures = {}
        for col, label in enumerate(("supported", "supported_relevant")):
            vals = defaultdict(list)
            pooled = defaultdict(list)
            for id, methods in sorted(questions.items()):
                assert methods.keys() == {"v22", "matrix"}
                common = min(map(len, methods.values()))
                if common == 0:
                    raise ValueError("Not all paired samples contain a statement")
                for method, rows in methods.items():
                    x = [t[col] for t in (rows[:common] if scope == "same_count_prefix" else rows)]
                    pooled[method].extend(x)
                    vals[method].append(mean(x))
            score = {m: dict(macro=mean(v), hits=sum(pooled[m]), n=len(pooled[m])) for m, v in vals.items()}
            score["paired"] = paired(np.subtract(vals["matrix"], vals["v22"]))
            measures[label] = score
        checks[scope] = measures
    with gzip.open(OUT / "heldout.jsonl.gz", "rt", encoding="utf8") as f:
        data = list(map(json.loads, f))
    sizes = {}
    for arm in ("v22", "matrix", "single", "one"):
        counts = [
            sum(len(i["text"].split()) for i in r["insights"] if i["status"] == "supported")
            for r in data
            if r["arm"] == arm
        ]
        sizes[arm] = dict(average_words=mean(counts), total_words=sum(counts))
    results = dict(
        blind_task_mix=Counter(q[id]["kind"] for id in questions), checks=checks, answer_lengths_all60=sizes
    )
    (OUT / "review-stats.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
