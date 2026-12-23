"""Interventions on the development set only, using the unchanged 2.2 code."""

import json
from collections import Counter

from eval22.trial import grade, invoke
from research import facts, grounding, inquiry, quality, semantics
from research.documents import key

from .corpus import OUT, benchmark, pointers


def intervention(q, docs, pool, score, row):
    plan, name = row["slot_plan"], row["local_name"]
    init = lambda: quality.initial(
        dict(topic=q["topic"], papers=docs),
        dict(
            generative=True,
            quality=True,
            ranker="paperrank",
            model=False,
            background=False,
            online=False,
            adaptive=False,
        ),
    )["budget"]
    blocks = {}
    orders = Counter()
    ledger = []
    for r in q["refs"]:
        pid = r["paper_id"]
        e = next(
            e for e in pool if e["paper_id"] == pid and e["page"] == r["page"] and r["quote"] in e["text"]
        )
        blocks[e["id"]] = e
        title = next(d["title"] for d in docs if d["id"] == pid)
        ledger.append(
            dict(
                id=key("oracle", e["id"], r["quote"]),
                paper_id=pid,
                title=title,
                version=1,
                evidence_id=e["id"],
                premise=r["quote"],
                slot_ids=[],
                fallback=False,
                order=orders[pid],
            )
        )
        orders[pid] += 1
    ev = list(blocks.values())

    def stats(items, src=ev):
        return score(q, src, items)["hits"]["cited"]

    b = init()
    phase = inquiry.selection(plan, docs, ev, b, name, {"picks": []})
    out = dict(
        id=q["id"],
        total=len(ledger),
        retrieved=sorted(map(int, row["metrics"]["hits"]["ranks"])),
        selected=stats(pointers(row["phase"]["ledger"]), row["evidence"]),
        final=row["metrics"]["hits"]["cited"],
        generated=row["model_score"]["hits"]["cited"],
        oracle_blocks=stats(pointers(phase["ledger"])),
        oracle_selected=phase,
        oracle_budget=b,
    )
    if not ledger:
        return out
    b = init()
    draft, warnings = facts.draft(plan, ledger, b, name)
    atom = [x | dict(text=r["atom"], origin="model") for x, r in zip(draft, q["refs"], strict=True)]
    for label, items in [("sentence", draft), ("atom", atom)]:
        checked = inquiry.validate(plan, items, ev, docs)
        out[label] = dict(
            before=stats([x | dict(status="supported") for x in items]),
            after=stats(checked),
            generated=stats([x for x in checked if x["origin"] == "model"]),
            checked=checked,
            raw=items,
        )
    out.update(warnings=warnings, writing_budget=b)
    return out


def calibrate(qs):
    cases = []
    for q in qs:
        for r in q["refs"]:
            other = next((x for x in q["refs"] if x["paper_id"] != r["paper_id"]), None)
            for case, claim, source in [
                ("positive", r["atom"], r),
                ("swapped", r["atom"], other),
                ("negated", "It is not true that " + r["atom"], r),
            ]:
                if not source:
                    continue
                pid = source["paper_id"]
                cases.append(
                    dict(
                        q=q["id"],
                        case=case,
                        paper_id=pid,
                        source_id=pid,
                        premise=source["quote"],
                        text=claim,
                        evidence_id=key(source["quote"]),
                    )
                )
    results = grounding.ground(cases)
    scores = semantics.predict([(x["premise"], x["text"]) for x in cases])
    rows = [c | dict(verdict=v, scores=s) for c, v, s in zip(cases, results, scores, strict=True)]
    with (OUT / "calibrate.json").open("x", encoding="utf8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)


def main():
    with (
        benchmark() as (qs, docs, pool, score),
        (OUT / "dev22.jsonl").open("x", encoding="utf8") as base,
        (OUT / "oracle.jsonl").open("x", encoding="utf8") as diag,
    ):
        for q in qs:
            row = grade(q, invoke(q["topic"], "fixed", docs, pool), score)
            print(json.dumps(row, ensure_ascii=False), file=base, flush=True)
            out = intervention(q, docs, pool, score, row)
            print(json.dumps(out, ensure_ascii=False), file=diag, flush=True)
            print(q["id"], out["total"], out["selected"], out["final"], out["oracle_blocks"], flush=True)
        calibrate(qs)


if __name__ == "__main__":
    main()
