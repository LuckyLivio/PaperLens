"""Blind audit of displayed claims. Reconstruct masked cases locally from the paired archive."""

import json
import random
import sys
from collections import Counter, defaultdict

from eval24.report import paired

from .corpus import BASE, LOCAL, OUT, rows
from .seal import PRIMARY, check


def select(qs):
    ids = set()
    themes = set()
    quota = Counter(survey=4, comparison=4, conflict=3, numeric=3, unanswerable=3)
    for q in qs:
        if q["refs"] and q["cluster"] not in themes:
            ids.add(q["id"])
            themes.add(q["cluster"])
        if quota[q["kind"]] > 0:
            ids.add(q["id"])
            quota[q["kind"]] -= 1
    return ids


def mask():
    check()
    qs = rows(BASE / "heldout/questions.jsonl")
    docs = {p["id"]: p for p in rows(BASE / "heldout/papers.jsonl")}
    targets = select(qs)
    index = {q["id"]: q for q in qs}
    arms = {"v24", PRIMARY}
    answers = [r for r in rows(OUT / "heldout.jsonl.gz") if r["arm"] in arms and r["id"] in targets]
    assert len(answers) == len(targets) * 2 == len({(r["arm"], r["id"]) for r in answers})
    random.Random(250).shuffle(answers)
    cases = []
    key = {}
    for j, r in enumerate(answers, 1):
        code = f"X{j:02}"
        key[code] = [r["id"], r["arm"]]
        q = index[r["id"]]
        ev = {e["id"]: e for e in r["evidence"]}
        gold = []
        for ref in q["refs"]:
            article = docs[ref["paper_id"]]
            block = next(
                (
                    e["text"]
                    for e in article["blocks"]
                    if e["page"] == ref["page"] and ref["quote"] in e["text"]
                ),
                ref["quote"],
            )
            gold.append(
                dict(
                    title=article["title"],
                    atom=ref["atom"],
                    page=ref["page"],
                    quote=ref["quote"],
                    context=block,
                )
            )
        claims = []
        gaps = []
        for c in r["insights"]:
            if c["origin"] == "gap":
                gaps.append(c["text"])
            if c["status"] != "supported":
                continue
            cites = []
            for eid in c["evidence_ids"]:
                e = ev[eid]
                cites.append(dict(title=docs[e["paper_id"]]["title"], page=e["page"], text=e["text"]))
            claims.append(dict(statement=c["text"], cites=cites))
        cases.append(
            dict(case=code, question=q["topic"], rubric=q["rubric"], targets=gold, claims=claims, gaps=gaps)
        )
    return cases, key, index


def prepare():
    cases, key, _ = mask()
    with (LOCAL / "anonymous.jsonl").open("x", encoding="utf8", newline="\n") as f:
        for r in cases:
            print(json.dumps(r, ensure_ascii=False), file=f)
    with (OUT / "audit-key.json").open("x", encoding="utf8", newline="\n") as f:
        print(json.dumps(key, indent=2), file=f)
    print(len(cases), "anonymous reports")


def summarize():
    cases, key, qs = mask()
    assert key == json.loads((OUT / "audit-key.json").read_text("utf8"))
    decisions = rows(OUT / "anonymous-decisions.jsonl")
    records = defaultdict(dict)
    counts = defaultdict(Counter)
    kind = defaultdict(Counter)
    for q, d in zip(cases, decisions, strict=True):
        code = d["case"]
        assert q["case"] == code and d["reason"].strip()
        assert len(d["support"]) == len(d["relevant"]) == len(q["claims"])
        assert len(d["covered"]) == len(q["targets"])
        assert set(d["support"]) <= set("SCU")
        assert set(d["covered"] + d["relevant"] + [d["adequate"]]) <= {0, 1}
        qid, arm = key[code]
        yes = d["support"].count("S")
        good = yes == len(q["claims"]) and all(d["relevant"]) and all(d["covered"])
        done = int(bool(good and d["adequate"] and (q["targets"] or (not q["claims"] and q["gaps"]))))
        records[arm][qid] = dict(
            id=qid,
            cluster=qs[qid]["cluster"],
            kind=qs[qid]["kind"],
            case=code,
            complete=done,
            context_hash=None,
        )
        counts[arm].update(
            questions=1,
            complete=done,
            claims=len(q["claims"]),
            empty=int(not q["claims"]),
            supported=yes,
            contradictions=d["support"].count("C"),
            relevant=sum(d["relevant"]),
            supported_relevant=sum(s == "S" and r for s, r in zip(d["support"], d["relevant"], strict=True)),
            targets=len(d["covered"]),
            covered=sum(d["covered"]),
        )
        kind[arm][qs[qid]["kind"]] += done
    pair = paired(records[PRIMARY], records["v24"], "complete")
    pair.pop("same_ordered_context", None)
    return dict(
        totals=counts,
        by_kind=kind,
        denominators=Counter(qs[q]["kind"] for q in records[PRIMARY]),
        pair=pair,
        records=records,
    )


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        data = summarize()
        print(data["totals"], data["pair"])
        (OUT / "semantic.json").write_text(json.dumps(data, indent=2) + "\n", "utf8", newline="\n")
