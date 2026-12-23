"""Prepare public historical drafts for separate AI review without checker outputs."""

import random

from .ledger import LOCAL, ROOT, pack, read


def mask():
    meta = ROOT / "eval25/heldout"
    titles = {x["id"]: x["title"] for x in read(meta / "papers.jsonl")}
    questions = {x["id"]: x for x in read(meta / "questions.jsonl")}
    answers = [
        r
        for r in read(ROOT / "artifacts/agent25/heldout.jsonl.gz")
        if r["arm"] == "core"
    ]
    random.Random(260).shuffle(answers)
    cases, key = [], {}
    for j, r in enumerate(answers, 1):
        code = f"D{j:02}"
        key[code] = r["id"]
        q = questions[r["id"]]
        edges = {e["id"]: e for e in r["evidence"]}
        claims = []
        for item in r["insights"]:
            if item["origin"] == "gap":
                continue
            e = edges[item["evidence_ids"][0]]
            claims.append(
                {
                    "text": item["text"],
                    "paper": e["paper_id"],
                    "page": e["page"],
                    "title": titles[e["paper_id"]],
                    "citation": e["text"],
                }
            )
        cases.append(
            {
                "case": code,
                "question": q["topic"],
                "rubric": q["rubric"],
                "facts": [
                    {"paper": f["paper_id"], "fact": f["atom"], "quote": f["quote"]}
                    for f in q["refs"]
                ],
                "claims": claims,
                "gap": [x["text"] for x in r["insights"] if x["origin"] == "gap"],
            }
        )
    return cases, key


if __name__ == "__main__":
    cases, key = mask()
    dest = LOCAL / "review25"
    dest.mkdir(exist_ok=True)
    (dest / "input.jsonl").write_text(
        "".join(pack(c) + "\n" for c in cases), "utf8", newline="\n"
    )
    (dest / "key.json").write_text(pack(key) + "\n", "utf8", newline="\n")
    print(len(cases), sum(len(c["claims"]) for c in cases))
