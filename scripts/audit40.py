"""Post-publication checkpoint audit. Never import in the generation process."""

from __future__ import annotations

import argparse
import json
import re

from eval26 import ledger, native
from eval26.development_scores import aggregate, label, score_engine, scoring_version
from eval26.scoring import Scorer, with_geometry
from scripts.eval40 import HOME, inputs


def engine(root):
    _, files = inputs(root)
    geometry = with_geometry(
        ledger.read(root / "papers.jsonl"), {k: v[0] for k, v in files.items()}
    )
    return Scorer(
        ledger.read(root / "questions.jsonl"),
        geometry,
        ledger.read(root / "locators.jsonl"),
    )


def audit(row, judge, graph):
    result = label(row, judge)
    cfg = {"configurable": {"thread_id": row["project"] + ":" + row["run_id"]}}
    final = graph.get_state(cfg).values
    writing = next(
        (s.values for s in graph.get_state_history(cfg) if s.next == ("verification",)),
        None,
    )
    evidence = final.get("evidence", [])
    trace = row.get("audit", {})
    if not row.get("error") and final["insights"] != row["insights"]:
        raise ValueError("Checkpoint differs from publication")
    targets = judge.targets(row["id"], evidence, row["mapping"])

    def hits(ids):
        return sorted({j for eid in ids for j in targets[eid]})

    shortlist = hits(trace.get("rank", {}).get("selected", []))
    context = hits(trace.get("context", []))
    initial = hits(trace.get("initial_context", trace.get("context", [])))
    drafting = hits(trace.get("draft_context", trace.get("context", [])))
    before = []
    if writing:
        before = [
            dict(i, status="supported") if i["origin"] != "gap" else i
            for i in writing["insights"]
        ]
    draft = judge.score(row | {"insights": before, "evidence": evidence})
    missing = lambda x, y: sorted(set(x) - set(y))
    return result | {
        "shortlist_hits": shortlist,
        "initial_context_hits": initial,
        "context_hits": context,
        **({"draft_context_hits": drafting} if "draft_context" in trace else {}),
        "draft_hits": draft["hits"],
        "draft_complete": draft["complete"],
        "missing_in_context": missing(range(result["facts"]), context),
        "not_in_draft": missing(context, draft["hits"]),
        "lost_at_review": missing(draft["hits"], result["hits"]),
        "rejected": [
            {"id": i["id"], "reason": i["reason"], "text": i["text"]}
            for i in row["insights"]
            if i["origin"] != "gap" and i["status"] != "supported"
        ],
        "visible": [
            i["text"]
            for i in row["insights"]
            if i["status"] == "supported" or i["origin"] == "gap"
        ],
        "device_MiB": row["device_MiB"],
        "fallback": row["fallback"],
        "run_id": row["run_id"],
    }


def run(tag):
    from langgraph.checkpoint.postgres import PostgresSaver

    if not re.fullmatch("26-[A-Z0-9_-]{1,24}", tag):
        raise ValueError(tag)
    runs = HOME / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    archive = runs / (tag + ".jsonl.gz")
    if not archive.exists():
        archive = ledger.OUT / archive.name
    rows = ledger.read(archive)
    meta = json.loads((ledger.LOCAL / (tag + ".json")).read_bytes())
    if (
        meta["config"]["role"] != "development"
        or [x["id"] for x in rows] != meta["keys"]
    ):
        raise ValueError("Incomplete or non-development run")
    manifest = runs / (tag + "-manifest.json")
    if manifest.exists():
        cohort = json.loads(manifest.read_bytes())["cohort"]
        if cohort not in ("pilot", "extension", "development"):
            raise ValueError("Not a development cohort")
        root = HOME / "dev" / ("pilot" if cohort == "pilot" else "")
        judge = engine(root)
        for row in rows:
            q = judge.questions[row["id"]]
            if q["topic"] != row["topic"] or q["paper_ids"] != list(
                row["mapping"].values()
            ):
                raise ValueError("Question changed")
    else:
        judge = score_engine()
    home = native.configure(meta["config"]["namespace"], "2.6")
    from research import desk26

    with (
        native.session(home) as (_, store),
        PostgresSaver.from_conn_string(store.url) as saver,
    ):
        graph = desk26.workflow(saver)
        labels = [audit(row, judge, graph) for row in rows]
    summary = aggregate(labels)
    summary.update(
        {
            k: sum(len(x[k]) for x in labels)
            for k in (
                "shortlist_hits",
                "initial_context_hits",
                "context_hits",
                "draft_hits",
                "lost_at_review",
            )
        }
    )
    if any("draft_context_hits" in x for x in labels):
        summary["draft_context_hits"] = sum(
            len(x.get("draft_context_hits", x["context_hits"])) for x in labels
        )
    summary.update(
        peak_MiB=max(x["device_MiB"] for x in labels),
        fallbacks=sum(x["fallback"] for x in labels),
        archive_sha256=ledger.sha(archive),
        scoring=scoring_version(),
    )
    for x in labels:
        print(x["id"], x["complete"], x["hits"], x["calculation_hits"], x["reasons"])
    print(summary["total"], summary["mean_seconds"])
    path = runs / f"{tag}-audit.json"
    payload = ledger.pack({"summary": summary, "items": labels})
    if path.exists() and path.read_text("utf8") == payload:
        return
    with path.open("x", encoding="utf8") as stream:
        stream.write(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    run(**vars(parser.parse_args()))
