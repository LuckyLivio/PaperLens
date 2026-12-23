"""Fact-by-fact audit of the historical, public 2.5 study. No model calls."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from math import log2
from statistics import fmean

from eval25.corpus import OUT as HISTORY
from eval25.corpus import benchmark
from general_eval.metrics import has, norm

from .anchors import api
from .ledger import OUT, ROOT, read, sha
from .mask25 import mask

ORDERS = [
    "bm25",
    "qwen",
    "paperrank",
    "lexical_dense",
    "slot_cross",
    "matrix_candidates",
    "sentence_candidates",
    "seed",
    "expanded",
    "context",
]
FLOW = [
    "reference",
    "pdf",
    "chunk",
    "full_pool",
    "slot_cross",
    "matrix_candidates",
    "seed",
    "expanded",
    "context",
    "draft_cited",
    "verified_cited",
    "published_cited",
]


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        output = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        output.writeheader()
        output.writerows(rows)


def ranks(ordered, targets):
    """Targets are one locator per required fact. Multiple facts may reside in one block."""
    pos = {x: i for i, x in enumerate(ordered, 1)}
    if len(ordered) != len(pos):
        raise ValueError("Duplicate rank")
    return [pos.get(t) for t in targets]


def retrieval_metrics(ordered, targets):
    rank = ranks(ordered, targets)
    distinct = {x for x in rank if x is not None}
    n = len(targets)
    report = {"mrr": 1 / min(distinct) if distinct else 0.0}
    for k in (5, 10, 20):
        dcg = sum(1 / log2(1 + i) for i in sorted(distinct) if i <= k)
        best = sum(1 / log2(1 + i) for i in range(1, 1 + min(len(set(targets)), k)))
        report[f"R@{k}"] = sum(x is not None and x <= k for x in rank) / n
        report[f"nDCG@{k}"] = dcg / best
    return report


def human_readable_audit():
    """Independent AI annotations are optional until that review has been completed."""
    path = ROOT / "eval26/anchors/review25.jsonl"
    if not path.exists():
        return {}
    cases, key = mask()
    labels = {x["case"]: x for x in read(path)}
    if set(labels) != set(key):
        raise ValueError("Unfinished review")
    for case in cases:
        entry = labels[case["case"]]
        assert len(entry["labels"]) == len(case["claims"])
        for vote in entry["labels"]:
            assert vote["s"] in {"S", "P", "U", "C"} and vote["r"] in {0, 1}
            assert (
                set(vote["covers"])
                <= set(vote["mentions"])
                <= set(range(len(case["facts"])))
            )
            assert vote["why"].strip()
        assert set(entry["correction"]) <= set(range(len(case["claims"])))
    return {qid: labels[k] for k, qid in key.items()}


def adjudicate(row, q, labels, group):
    items = [i for i in row["insights"] if i["origin"] != "gap"]
    published = [j for j, c in enumerate(items) if c["status"] == "supported"]
    ai = labels.get(q["id"])
    if ai is None:
        return {
            "ai_case": "",
            "ai_complete": "",
            "ai_reason": "",
            "fully_supported": "",
            "ai_covered": "",
        }
    votes = ai["labels"]
    covers = covered_by(votes, published)
    corrected = bool(set(ai["correction"]) & set(published))
    supported = sum(votes[j]["s"] == "S" for j in published)
    refusal = not published and any(c["origin"] == "gap" for c in row["insights"])
    adequate = (
        (
            len(covers) == len(group)
            and supported == len(published)
            and all(votes[j]["r"] for j in published)
            and (q["kind"] != "conflict" or corrected)
        )
        if group
        else refusal
    )
    for target in group:
        i = target["ref"]
        target["ai_mentions"] = int(any(i in v["mentions"] for v in votes))
        target["ai_draft_supported"] = int(any(i in v["covers"] for v in votes))
        target["ai_published_supported"] = int(i in covers)
        target["score_agrees"] = int((i in covers) == bool(target["published_cited"]))
        target["ai_supporting_indices"] = " ".join(
            str(j) for j, v in enumerate(votes) if i in v["covers"]
        )
    return {
        "ai_case": ai["case"],
        "ai_complete": int(adequate),
        "ai_reason": ai["reason"],
        "fully_supported": supported,
        "ai_covered": len(covers),
    }


def covered_by(votes, published):
    kept = set(published)
    complete = set()
    for j in kept:
        for i in votes[j]["covers"]:
            dependencies = votes[j].get("requires", [])
            if isinstance(dependencies, dict):
                dependencies = dependencies.get(str(i), [])
            if not set(dependencies) <= set(range(len(votes))):
                raise ValueError("Invalid claim dependency")
            if set(dependencies) <= kept:
                complete.add(i)
    return complete


def flow_report(rows, stages):
    counts = []
    prev = set(range(len(rows)))
    for stage in stages:
        now = {j for j, r in enumerate(rows) if r[stage]}
        counts.append(
            {
                "stage": stage,
                "count": len(now),
                "denominator": len(rows),
                "rate": len(now) / len(rows),
                "lost": len(prev - now),
                "recovered": len(now - prev),
            }
        )
        prev = now
    return counts


def diagnostic():
    originals = read(HISTORY / "heldout.jsonl.gz")
    data = [x for x in originals if x["arm"] == "core"]
    assert len(originals) == 455 and len(data) == 65
    retr = {r["id"]: r for r in read(OUT / "26-R01.jsonl.gz")}
    archived = {r["id"]: r["seed"] for r in read(HISTORY / "heldout-retrieve.jsonl.gz")}
    locs = api._locations()
    physical = {
        (x["id"], x["ref"]): x for x in read(ROOT / "eval26/anchors/index.jsonl")
    }
    pool = api._pool()
    block_ids = [x["id"] for x in pool.values()]
    assert len(block_ids) == 3141
    labels = human_readable_audit()
    fact_rows, q_rows, stats = [], [], []
    metrics = defaultdict(list)
    old_errors = {
        r["id"]: r["failure"]
        for r in csv.DictReader(
            (HISTORY / "report/failures.csv").read_text("utf-8-sig").splitlines()
        )
        if r["arm"] == "core"
    }
    with benchmark("heldout") as (qs, score):
        by_id = {q["id"]: q for q in qs}
        for row in data:
            qid = row["id"]
            q = by_id[qid]
            records = locs[qid]
            t = retr[qid]
            ids = [e["id"] for e in row["evidence"]]
            assert row["topic"] == q["topic"]
            assert t["matched"] == (t["seed"] == [e["id"] for e in archived[qid]])
            if not t["matched"]:
                raise ValueError(
                    f"Shortlist drift {qid}. Do not substitute replay for archived data."
                )
            assert t["expanded"][: len(ids)] == ids
            orders = {
                k: [block_ids[p] for p in t[k]] if k in ORDERS[:3] else t[k]
                for k in ORDERS[:-1]
            }
            orders["context"] = ids
            targets = [pool[r["paper_id"], r["block"]]["id"] for r in records]
            assert len(records) == len(q["refs"])
            rs = {k: ranks(v, targets) for k, v in orders.items()}
            for k in ORDERS:
                if targets:
                    m = retrieval_metrics(orders[k], targets)
                    metrics[k].append(m)
                    stats.append(dict(id=qid, stage=k, **m))
            assertions = [c for c in row["insights"] if c["origin"] != "gap"]
            visible = [c for c in assertions if c["status"] == "supported"]
            published = visible + [i for i in row["insights"] if i["origin"] == "gap"]
            out = score(q, row["evidence"], published)
            assert score(q, row["evidence"], row["insights"]) == row["metrics"]
            tags = {"id": qid, "cluster": q["cluster"], "kind": q["kind"]}
            # Isolate the question-independent checker decision from the historical scorer.
            draft_hits = [
                score(q, row["evidence"], [c | {"status": "supported"}])["hits"][
                    "cited"
                ]
                for c in assertions
            ]
            group = []
            for j, (ref, loc) in enumerate(zip(q["refs"], records, strict=True)):
                pid, page = ref["paper_id"], ref["page"]
                e = pool[pid, loc["block"]]
                trace = physical[qid, j]
                assert (
                    trace["block_id"] == e["id"]
                    and trace["quote_sha256"] == loc["quote_sha256"]
                )
                assert e["text"][loc["quote_start"] : loc["quote_end"]] == ref["quote"]
                assert e["page"] == page and loc["ref"] == j and loc["pdf_page"] == page
                assert norm(e["text"][loc["start"] : loc["end"]]) == norm(ref["answer"])
                is_table = "table" in loc
                needed = [
                    pool[pid, k]["id"]
                    for k in loc.get("context_blocks", [loc["block"]])
                ]
                draft_ids = [i for i, hits in enumerate(draft_hits) if j in hits]
                draft_cited = j in row["before"]["hits"]["cited"]
                assert draft_cited == bool(draft_ids)
                accepted = any(
                    assertions[i]["status"] == "supported" for i in draft_ids
                )
                assert accepted == (j in out["hits"]["cited"])
                terms = j in row["before"]["hits"]["answers"]
                presence = rs["context"][j] is not None
                assert presence == (str(j) in row["metrics"]["hits"]["ranks"])
                reasons = list(
                    dict.fromkeys(
                        assertions[i]["reason"]
                        for i in draft_ids
                        if assertions[i]["status"] != "supported"
                    )
                )
                lost = (
                    "published"
                    if accepted
                    else "checker"
                    if draft_cited
                    else "context_missing"
                    if not presence
                    else "wrong_link"
                    if terms
                    else "no_parsed_assertion"
                    if not assertions
                    else "no_lexical_match"
                )
                raw_text = row["raw_stages"][0] if row["raw_stages"] else ""
                item = tags | dict(
                    ref=j,
                    paper_id=pid,
                    page=page,
                    part=loc["part"],
                    table=loc.get("table", ""),
                    block=loc["block"],
                    block_id=e["id"],
                    quote_sha256=loc["quote_sha256"],
                    reference=1,
                    pdf=int(trace["pdf_verified"]),
                    chunk=int(trace["chunk_verified"]),
                    product_layout=trace["upload"]["condition"],
                    product_anchor_ids=" ".join(trace["upload"]["anchor_ids"]),
                    full_pool=int(rs["paperrank"][j] is not None),
                    **{k + "_rank": values[j] or "" for k, values in rs.items()},
                    **{k: int(rs[k][j] is not None) for k in ORDERS[3:]},
                    context_blocks_complete=int(set(needed) <= set(ids)),
                    required_blocks=len(needed),
                    same_block_context=int(len(needed) == 1),
                    table_target=int(is_table),
                    raw_mention=int(
                        any(
                            has(norm(raw_text), v)
                            for v in [ref["answer"], *ref["aliases"]]
                        )
                    ),
                    draft_term=int(terms),
                    draft_cited=int(draft_cited),
                    verified_cited=int(accepted),
                    published_cited=int(j in out["hits"]["cited"]),
                    original_credit=int(j in row["metrics"]["hits"]["cited"]),
                    cited_draft_indices=" ".join(map(str, draft_ids)),
                    loss=lost,
                    checker_reasons=" | ".join(reasons),
                    ai_mentions="",
                    ai_draft_supported="",
                    ai_published_supported="",
                    score_agrees="",
                    ai_supporting_indices="",
                )
                group.append(item)
            fact_rows.extend(group)
            n = len(targets)
            audited = adjudicate(row, q, labels, group)
            q_rows.append(
                tags
                | dict(
                    topic=q["topic"],
                    refs=n,
                    candidates=len(t["matrix_candidates"]),
                    contexts=len(ids),
                    annotated_contexts=len(set(targets) & set(ids)),
                    unmarked_contexts=len(set(ids) - set(targets)),
                    replay_exact=int(t["matched"]),
                    **{k: sum(x[k] for x in group) for k in FLOW[4:]},
                    sentences=len(assertions),
                    published=len(visible),
                    rejected=len(assertions) - len(visible),
                    gap=int(any(i["origin"] == "gap" for i in row["insights"])),
                    malformed_gap=int(
                        not row["raw"] and "[GAP:" in row["raw_stages"][0]
                    ),
                    before_complete=row["before"]["complete"],
                    original_complete=row["metrics"]["complete"],
                    published_complete=out["complete"],
                    failure=old_errors.get(qid, "pass"),
                    missing=" ".join(
                        str(x["ref"]) for x in group if not x["published_cited"]
                    ),
                    fact_path=" | ".join(f"{x['ref']}:{x['loss']}" for x in group),
                    reasons=" | ".join(
                        dict.fromkeys(
                            i["reason"]
                            for i in assertions
                            if i["status"] != "supported"
                        )
                    ),
                    **audited,
                )
            )
    assert len(fact_rows) == 182 and len(old_errors) == 49
    assert sum(x["published_cited"] for x in fact_rows) == 64
    assert (
        sum(x["original_complete"] for x in q_rows)
        == sum(x["published_complete"] for x in q_rows)
        == 16
    )
    write_csv("fact_funnel.csv", fact_rows)
    write_csv("error_analysis.csv", q_rows)
    write_csv("historical_retrieval.csv", stats)
    groups = {"all": fact_rows, "table": [r for r in fact_rows if r["table_target"]]}
    groups.update(
        {
            k: [r for r in fact_rows if r["kind"] == k]
            for k in sorted({r["kind"] for r in fact_rows})
        }
    )
    summary = {
        "source": sha(HISTORY / "heldout.jsonl.gz"),
        "replay": sha(OUT / "26-R01.jsonl.gz"),
        "matched": sum(r["matched"] for r in retr.values()),
        "losses": Counter(x["loss"] for x in fact_rows),
        "causes": Counter(
            x["checker_reasons"] for x in fact_rows if x["loss"] == "checker"
        ),
        "failure": Counter(x["failure"] for x in q_rows),
        "lexical": {k: flow_report(g, FLOW) for k, g in groups.items()},
        "layout": {
            k: sum(x[k] for x in groups["table"])
            for k in ("same_block_context", "context_blocks_complete")
        },
        "context": {
            k: sum(x[k] for x in q_rows if x["refs"])
            for k in ("contexts", "annotated_contexts", "unmarked_contexts")
        },
        "retrieval": {
            k: {name: fmean(item[name] for item in v) for name in v[0]}
            for k, v in metrics.items()
        },
    }
    if labels:
        summary["semantic"] = {
            k: flow_report(
                g,
                [
                    "reference",
                    "ai_mentions",
                    "ai_draft_supported",
                    "ai_published_supported",
                ],
            )
            for k, g in groups.items()
        }
        summary["semantic_completions"] = sum(x["ai_complete"] for x in q_rows)
        summary["agreement"] = Counter(
            f"{r['published_cited']}/{r['ai_published_supported']}" for r in fact_rows
        )
    (OUT / "diagnosis.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", "utf8", newline="\n"
    )
    print(
        summary["losses"],
        summary["causes"],
        summary["matched"],
        summary["layout"],
        summary["context"],
    )
    print([f"{r['stage']}={r['count']}" for r in summary["lexical"]["all"]])


if __name__ == "__main__":
    diagnostic()
