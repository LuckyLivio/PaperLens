"""Manual actions on previously bound sources. No re-retrieval and no citation drift."""

from __future__ import annotations

from time import perf_counter

from . import claims, context, pipeline, verify
from .policy import selected


def review(project, item):
    started = perf_counter()
    papers = project["papers"]
    policy = selected(project["settings"])
    sources = {e["id"]: e for e in project["evidence"]}
    evs = [sources[eid] for eid in item["evidence_ids"]]
    if [claims.physical(e) for e in evs] != [
        {k: v for k, v in link.items() if k != "supporting_quote"}
        for link in item["bindings"]
    ] or any(
        next((p["version"] for p in papers if p["id"] == e["paper_id"]), None)
        != e.get("version", 1)
        for e in evs
    ):
        raise ValueError("Stale manual revision")
    ctx = context.Context(papers, evs, project["slot_plan"]["requirements"])
    # Keep the public claim identifier across versions. Only the exact revised text is judged.
    fresh = claims.bind(
        project["topic"],
        papers,
        item["text"],
        evs,
        kind=item["kind"],
        writer=item["writer"],
        dimensions=item.get("dimension_ids", []),
        condition=item.get("condition", ""),
    )
    updated = fresh | {
        k: item[k]
        for k in ("id", "claim_id", "atom_id", "version", "edited")
        if k in item
    }
    stages = []
    with pipeline.local(policy, stages) as client:
        data = verify.inspect(client, ctx, [updated], batch=1, repair=False)
    if data["warnings"] or not data["items"] or "vote" not in data["items"][0]:
        raise ValueError("Incomplete single-claim review")
    result = (
        pipeline.independent(data["items"], evs, papers)
        if policy.nli
        else data["items"]
    )[0]
    if (
        result["text"] != fresh["text"]
        or result["evidence_ids"] != item["evidence_ids"]
    ):
        raise ValueError("Manual revision changed the citation scope")
    cost = {
        "run_id": project["run_id"],
        "seconds": round(perf_counter() - started, 3),
        "tokens": sum(s["input"] + s["output"] for s in stages),
        "stage": stages[0],
        "valid": True,
        "vote": result["vote"] == "SUPPORTED",
        "previous": {
            k: item.get(k)
            for k in ("reason", "status", "version", "editor", "nli", "contradiction")
        },
    }
    return result, cost


def reread(project, item):
    result, cost = review(project, item)
    if (
        not cost["vote"]
        or (result.get("nli") or 0) < 0.8
        or result.get("contradiction", 1) >= 0.1
        or result["status"] != "supported"
    ):
        result = item | {"reason": "单句复核未同时通过原文和独立语义检查，保留原判。"}
    else:
        result = result | {
            "reason": "单句复核与独立语义检查均通过，原判仍在复核记录中。"
        }
    return result | {"version": item["version"] + 1, "second_opinion": cost}
