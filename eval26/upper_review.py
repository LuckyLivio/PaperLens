"""Anonymize before evaluating same-source first drafts. No user or final study PDFs."""

from __future__ import annotations

import json
import random
from collections import Counter

from .ledger import LOCAL, OUT, ROOT, pack, read, sha

FOLDER = LOCAL / "upper"
ARMS = ["low", "medium", "gemma"]
ANSWERS = ROOT / "eval26/upper/ratings.jsonl"


def packets():
    from .oracle import documents, strong_answer

    src = read(OUT / "26-OA.jsonl.gz")
    docs = documents()
    titles = {p["id"]: p["title"] for p in docs}
    qs = {q["id"]: q for q in read(ROOT / "eval25/heldout/questions.jsonl")}
    cases = []
    for arm in ARMS:
        raws = read(OUT / f"26-OE-{arm}.jsonl.gz")
        for sample, entry in zip(src, raws, strict=True):
            qid = sample["id"]
            assert entry["id"] == qid
            q = qs[qid]
            ev = sample["evidence"]
            items, gaps, _ = strong_answer.parse(
                entry["raw"], ev, docs, sample["slot_plan"]
            )
            lookup = {item["id"]: i for i, item in enumerate(ev)}
            cases.append(
                (
                    qid,
                    arm,
                    {
                        "topic": q["topic"],
                        "rubric": q["rubric"],
                        "kind": q["kind"],
                        "facts": [
                            {
                                "index": j,
                                "paper": r["paper_id"],
                                "atom": r["atom"],
                                "quote": r["quote"],
                            }
                            for j, r in enumerate(q["refs"])
                        ],
                        "passages": [
                            {
                                "index": j,
                                "paper": e["paper_id"],
                                "title": titles[e["paper_id"]],
                                "page": e["page"],
                                "text": e["text"],
                            }
                            for j, e in enumerate(ev)
                        ],
                        "claims": [
                            {
                                "index": i,
                                "cites": lookup[x["evidence_ids"][0]],
                                "text": x["text"],
                            }
                            for i, x in enumerate(items)
                        ],
                        "gaps": gaps,
                    },
                )
            )
    random.Random(260531).shuffle(cases)
    key = {}
    packet = []
    for j, (qid, arm, payload) in enumerate(cases, 1):
        case = f"U{j:03}"
        key[case] = (qid, arm)
        packet.append({"case": case, **payload})
    return packet, key


def make():
    payload, _ = packets()
    FOLDER.mkdir(exist_ok=True, parents=True)
    path = FOLDER / "packets.jsonl"
    text = "".join(pack(x) + "\n" for x in payload)
    if not path.exists():
        path.write_text(text, "utf8", newline="\n")
    if path.read_text(encoding="utf8") != text:
        raise ValueError("Input changed")
    print(len(payload), sum(len(z["claims"]) for z in payload), sha(path))


def report():
    from .statistics import paired

    payload, key = packets()
    marks = read(ANSWERS)
    decisions = {x["case"]: x for x in marks}
    assert len(decisions) == len(marks) == len(payload)
    counts = {arm: Counter() for arm in ARMS}
    by_id = []
    for unit in payload:
        review = decisions[unit["case"]]
        qid, arm = key[unit["case"]]
        n = len(unit["facts"])
        label = review["support"]
        assert len(label) == len(unit["claims"]) and set(label) <= set("SPCU")
        refs = review["covers"]
        assert refs == sorted(set(refs)) and set(refs) <= set(range(n))
        strict = int(review["complete"])
        assert strict in (0, 1)
        if strict:
            assert len(refs) == n and set(label) == {"S"}
        c = counts[arm]
        c.update(
            questions=1,
            n=n,
            claims=len(label),
            covered=len(refs),
            complete=strict,
            all_facts=int(len(refs) == n),
        )
        c.update(label)
        by_id.append(
            {
                "id": qid,
                "arm": arm,
                "case": unit["case"],
                "kind": unit["kind"],
                "claims": len(label),
                "supported": label.count("S"),
                "hits": len(refs),
                "facts": n,
                "complete": strict,
            }
        )
    print(counts)
    labels = {
        x["id"]: x["cluster"] for x in read(ROOT / "eval25/heldout/questions.jsonl")
    }
    intervals = {}
    for arm in ARMS[1:]:
        by_arm = {
            a: sorted((i for i in by_id if i["arm"] == a), key=lambda i: i["id"])
            for a in ("low", arm)
        }
        assert [i["id"] for i in by_arm["low"]] == [i["id"] for i in by_arm[arm]]
        groups = [labels[i["id"]] for i in by_arm[arm]]
        for numerator, denominator in (
            ("complete", None),
            ("hits", "facts"),
            ("supported", "claims"),
        ):
            arms = [
                [
                    [i[numerator], i[denominator] if denominator else 1]
                    for i in by_arm[a]
                ]
                for a in ("low", arm)
            ]
            intervals[arm + "_" + numerator] = paired(groups, *arms, exact=True)
    (OUT / "upper_intervals.json").write_text(
        json.dumps(intervals, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    (OUT / "upper_review.json").write_text(
        json.dumps(
            {"results": counts, "cases": by_id, "sha256": sha(ANSWERS)}, indent=2
        )
        + "\n",
        encoding="utf8",
        newline="\n",
    )


if __name__ == "__main__":
    make()
    if ANSWERS.is_file():
        report()
