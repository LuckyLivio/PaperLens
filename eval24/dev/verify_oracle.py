"""Reference integrity check only. Does not run any model or write predictions."""

from eval22.heldout.audit import require
from eval22.trial import grade
from eval24.corpus import benchmark


def main():
    with benchmark("dev") as (questions, papers, pool, scorer):
        checked = 0
        for q in questions:
            if not q["refs"]:
                require(q["kind"] == "unanswerable", q["id"])
                continue
            ids, claims = {}, []
            for ref in q["refs"]:
                matches = [
                    b
                    for b in pool
                    if b["paper_id"] == ref["paper_id"]
                    and b["page"] == ref["page"]
                    and ref["quote"] in b["text"]
                ]
                require(len(matches) == 1, (q["id"], ref["quote"]))
                b = matches[0]
                ids[b["id"]] = b
                claims.append(
                    {
                        "text": ref["atom"],
                        "status": "supported",
                        "origin": "reference",
                        "evidence_ids": [b["id"]],
                    }
                )
            probe = grade(q, {"evidence": list(ids.values()), "insights": claims}, scorer)
            require(probe["metrics"]["complete"] == 1, (q["id"], probe["metrics"]["hits"]))
            checked += len(claims)
        print(f"Validated {checked} annotation links across {len(papers)} papers using the original scorer.")


if __name__ == "__main__":
    main()
