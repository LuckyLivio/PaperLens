"""Join masked decisions only after the independent reviewer closes the judgments."""

import gzip
import json
from collections import Counter, defaultdict
from hashlib import sha256
from statistics import mean

from .sealed import LOCAL, OUT, records


def result(masked, review, mapping):
    inputs = {r["case"]: r["items"] for r in masked}
    grades = {r["case"]: r["judgments"] for r in review}
    if not (len(review) == len(grades) == len(inputs) and set(inputs) == set(grades) == set(mapping)):
        raise ValueError("Missing or duplicated case")
    detail = []
    for identifier, sentences in inputs.items():
        key, arm = mapping[identifier]
        items = grades[identifier]
        if len(items) != len(sentences):
            raise ValueError(identifier)
        for item in items:
            if (
                item["status"] not in {"supported", "partial", "contradicted", "insufficient"}
                or type(item["relevant"]) is not bool
                or not item["reason"].strip()
            ):
                raise ValueError(identifier)
        support = sum(item["status"] == "supported" for item in items)
        on_topic = sum(item["relevant"] for item in items)
        both = sum(item["relevant"] and item["status"] == "supported" for item in items)
        detail.append(
            dict(
                case=identifier,
                id=key,
                arm=arm,
                statements=len(items),
                supported=support,
                relevant=on_topic,
                both=both,
            )
        )
    totals = {}
    for arm in sorted({r["arm"] for r in detail}):
        selected = [r for r in detail if r["arm"] == arm]
        all_items = [item for r in selected for item in grades[r["case"]]]
        s = {k: sum(r[k] for r in selected) for k in ("statements", "supported", "relevant", "both")}
        totals[arm] = dict(
            n=len(selected),
            empty=sum(not r["statements"] for r in selected),
            by_status=dict(Counter(item["status"] for item in all_items)),
            fully_supported_nonempty=sum(0 < r["statements"] == r["supported"] for r in selected),
            at_least_one_pertinent_supported=sum(r["both"] > 0 for r in selected),
            pertinent_supported_per_question=mean(r["both"] for r in selected),
            **s,
        )
    return dict(totals=totals, samples=detail)


def main():
    path = LOCAL / "anonymous.jsonl"
    decisions = OUT / "masked-decisions.jsonl"
    data = result(records(path), records(decisions), json.loads((OUT / "audit-key.json").read_text("utf8")))
    with gzip.open(OUT / "heldout.jsonl.gz", "rt", encoding="utf8") as f:
        rows = {(r["id"], r["arm"]): r for r in map(json.loads, f)}
    ratings = {r["case"]: r["judgments"] for r in records(decisions)}
    groups = defaultdict(Counter)
    for entry in data["samples"]:
        row = rows[entry["id"], entry["arm"]]
        claims = [i for i in row["insights"] if i["status"] == "supported"]
        for claim, judgment in zip(claims, ratings[entry["case"]], strict=True):
            counts = groups[entry["arm"] + "-" + claim["origin"]]
            counts["n"] += 1
            counts[judgment["status"]] += 1
            counts["both"] += int(judgment["relevant"] and judgment["status"] == "supported")
    data["by_origin"] = dict(groups)
    data["input_sha256"] = sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    data["review_sha256"] = sha256(decisions.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    (OUT / "semantic-audit.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    print(json.dumps(data["totals"], indent=2))


if __name__ == "__main__":
    main()
