"""Deterministic masking before independent semantic review. Never sends data off device."""

import json
import random
import sys
from collections import defaultdict

from .corpus import BASE
from .trial import LOCAL, OUT, rows


def selected(questions):
    first = {}
    groups = defaultdict(list)
    for q in questions:
        if q["refs"]:
            first.setdefault(q["cluster"], q["id"])
        groups[q["kind"]].append(q["id"])
    ids = set(first.values())
    for kind in ["survey", "comparison", "conflict", "unanswerable"]:
        ids.update(groups[kind][:2])
    return ids


def mask(source, questions, docs, primary):
    title = {p["id"]: p["title"] for p in docs}
    ids = selected(questions)
    qs = {q["id"]: q for q in questions}
    cases = [r for r in source if r["id"] in ids and r["arm"] in {"matrix", primary}]
    assert len(cases) == 2 * len(ids) == len({(r["id"], r["arm"]) for r in cases})
    random.Random(240).shuffle(cases)
    key = {}
    samples = []
    for j, row in enumerate(cases):
        q = qs[row["id"]]
        case = f"R{j + 1:02}"
        key[case] = [row["id"], row["arm"]]
        evidence = {e["id"]: e for e in row["evidence"]}
        entries = []
        gaps = []
        for claim in row["insights"]:
            if claim["origin"] == "gap":
                gaps.append(claim["text"])
            if claim["status"] != "supported":
                continue
            refs = []
            for eid in claim["evidence_ids"]:
                if eid in evidence:
                    e = evidence[eid]
                    refs.append(dict(title=title[e["paper_id"]], page=e["page"], text=e["text"]))
            entries.append(dict(statement=claim["text"], cites=refs))
        facts = [dict(title=title[x["paper_id"]], atom=x["atom"], quote=x["quote"]) for x in q["refs"]]
        samples.append(
            dict(case=case, question=q["topic"], rubric=q["rubric"], targets=facts, claims=entries, gaps=gaps)
        )
    return samples, key


def prepare():
    from .seal import PRIMARY, check

    check()
    samples, key = mask(
        rows(OUT / "heldout.jsonl.gz"),
        rows(BASE / "heldout/questions.jsonl"),
        rows(BASE / "heldout/papers.jsonl"),
        PRIMARY,
    )
    with (LOCAL / "anonymous.jsonl").open("x", encoding="utf8") as f:
        for s in samples:
            print(json.dumps(s, ensure_ascii=False), file=f)
    with (OUT / "audit-key.json").open("x", encoding="utf8") as f:
        print(json.dumps(key, indent=2), file=f)
    print(len(samples), "masked cases")


def audit():
    answers = rows(OUT / "anonymous-decisions.jsonl")
    cases = rows(LOCAL / "anonymous.jsonl")
    key = json.loads((OUT / "audit-key.json").read_text("utf8"))
    sums = defaultdict(lambda: defaultdict(int))
    records = []
    for q, r in zip(cases, answers, strict=True):
        assert q["case"] == r["case"]
        assert len(q["claims"]) == len(r["support"]) == len(r["relevant"])
        assert len(q["targets"]) == len(r["covered"])
        assert set(r["support"]) <= set("SCU")
        assert set(r["relevant"] + r["covered"] + [r["adequate"]]) <= {0, 1}
        assert isinstance(r["reason"], str) and r["reason"].strip()
        ident, arm = key[q["case"]]
        xs = sums[arm]
        supported = r["support"].count("S")
        good = supported == len(q["claims"]) and all(r["relevant"]) and all(r["covered"])
        complete = int(
            good and bool(r["adequate"]) and (bool(q["targets"]) or (not q["claims"] and bool(q["gaps"])))
        )
        records.append(dict(id=ident, arm=arm, case=q["case"], complete=complete))
        xs["questions"] += 1
        xs["complete"] += complete
        xs["claims"] += len(q["claims"])
        xs["supported"] += supported
        xs["contradicted"] += r["support"].count("C")
        xs["relevant"] += sum(r["relevant"])
        xs["covered"] += sum(r["covered"])
        xs["targets"] += len(q["targets"])
    print(dict(sums))
    (OUT / "semantic.json").write_text(
        json.dumps(dict(totals=sums, records=records), indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    {"prepare": prepare, "score": audit}[sys.argv[1]]()
