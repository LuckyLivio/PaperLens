"""Audit the blinded review against the log, preserving all disagreements."""
import csv
from collections import Counter

from .run import OUTPUT, load, write


def csv_rows(name):
    with (OUTPUT/name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    key = load(OUTPUT/"review-key.json")
    gold = {(r["id"], r["method"]):int(r["complete"])+int(r["correct_refusal"])
            for r in csv_rows("per-question.csv")}
    blind, graded = csv_rows("blind-review.csv"), csv_rows("ai-review.csv")
    ids = [r["sample"] for r in blind]
    assert len(ids) == len(set(ids)) == len(key)
    assert [r["sample"] for r in graded] == ids
    mismatch, per_method = [], {}
    for r in graded:
        cid, method = key[r["sample"]]
        automatic = gold[cid, method]
        label = int(r["correct_both_or_right_to_abstain"])
        contextual = int(r["all_conditions_preserved"])
        assert label in (0, 1) and contextual in (0, 1)
        if automatic != label:
            mismatch.append(r["sample"])
        per_method.setdefault(method, Counter()).update(
            n=1, correct_ai=label, correct_auto=automatic, preserves_conditions=contextual,
            agree=int(automatic == label))
    data = dict(n=len(ids), agree=len(ids)-len(mismatch), mismatches=mismatch, by_method=per_method,
                type="AI review blinded to method. Not human annotation. Descriptive subset only.")
    write(OUTPUT/"ai-review-summary.json", data)
    print(data)


if __name__ == "__main__":
    main()
