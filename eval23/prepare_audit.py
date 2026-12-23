"""Strip labels, scores and arm IDs before an independent semantic audit on predetermined questions."""

import gzip
import json
from random import Random

from eval22.sealed import records

from .corpus import BASE, LOCAL, OUT

DATA = BASE / "heldout"
DEFAULT = "matrix"


def main():
    papers = {p["id"]: p["title"] for p in records(DATA / "papers.jsonl")}
    index = {}
    for case in records(DATA / "questions.jsonl"):
        if case["refs"]:
            index.setdefault(case["cluster"], case["id"])
    assert len(index) == 13
    ids = set(index.values())
    rng = Random(230226)
    with gzip.open(OUT / "heldout.jsonl.gz", "rt", encoding="utf8") as f:
        cases = [row for row in map(json.loads, f) if row["id"] in ids and row["arm"] in ("v22", DEFAULT)]
    assert len(cases) == 26
    rng.shuffle(cases)
    table = {}
    with (LOCAL / "anonymous.jsonl").open("x", encoding="utf8") as f:
        for n, row in enumerate(cases):
            case = f"sample-{n + 1:02}"
            table[case] = [row["id"], row["arm"]]
            evidence = {e["id"]: e for e in row["evidence"]}
            items = []
            for claim in row["insights"]:
                if claim["status"] != "supported":
                    continue
                refs = []
                for eid in claim["evidence_ids"]:
                    e = evidence.get(eid)
                    if e:
                        refs.append(dict(source=papers[e["paper_id"]], page=e["page"], text=e["text"]))
                    else:
                        refs.append(dict(unresolved=eid))
                items.append(dict(statement=claim["text"], refs=refs))
            f.write(
                json.dumps(dict(case=case, question=row["topic"], items=items), ensure_ascii=False) + "\n"
            )
    (OUT / "audit-key.json").write_text(json.dumps(table, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
