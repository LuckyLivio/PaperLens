"""Open the key only after judgments were recorded without method IDs."""

import gzip
import json
from collections import Counter, defaultdict
from hashlib import sha256

from eval22.sealed import records
from eval22.semantic_audit import result

from .corpus import LOCAL, OUT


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
