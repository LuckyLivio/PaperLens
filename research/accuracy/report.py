"""Render checked source memberships and study-by-requirement evidence matrices."""

from __future__ import annotations

from collections import defaultdict

from research import facts, matrix_report
from research.documents import key

from . import claims
from .retrieval import lexical


def requirements(topic, plan):
    return plan["facets"] or [
        {
            "id": "D1",
            "need": topic,
            "query": plan.get("query", topic),
            "condition": "",
            "papers": [],
        }
    ]


def attach(topic, plan, spec):
    facets = requirements(topic, plan)
    return spec | {
        "requirements": plan,
        "question": topic,
        "search": plan.get("query", topic),
        "slots": [{"id": f["id"], "query": f["need"]} for f in facets],
        "dimensions": [
            {
                "id": f["id"],
                "label": f["need"][:60],
                "query": f["query"],
                "scope": list(f["papers"]),
                "condition": f["condition"],
            }
            for f in facets
        ],
    }


def assign(item, facets):
    if item["origin"] == "gap":
        return item
    existing = [
        f["id"]
        for f in facets
        if f["id"] in item.get("dimension_ids", [])
        and (not f["papers"] or set(f["papers"]) & set(item["dependencies"]))
    ]
    if not existing:
        words = set(lexical(item["text"] + " " + item.get("condition", "")))
        matches = []
        for f in facets:
            if f["papers"] and not set(f["papers"]) & set(item["dependencies"]):
                continue
            want = set(lexical(f["need"] + " " + f["query"]))
            shared = len(words & want)
            if shared >= min(2, max(len(want), 1)):
                matches.append((shared / len(want), f["id"]))
        if matches:
            existing = [max(matches)[1]]
        elif len(facets) == 1 and not facets[0]["papers"]:
            existing = [facets[0]["id"]]
    return item | {
        "axes": existing or ["finding"],
        "dimension_ids": existing,
        "slot_ids": existing,
    }


def assemble(topic, plan, items):
    facets = requirements(topic, plan["requirements"])
    linked = [assign(it, facets) for it in items]
    pending = [it["text"] for it in linked if it["origin"] == "gap"]
    record = facts.coverage(plan, linked, pending)
    return linked, record


def aspect_links(spec, items):
    return [
        {"aspect": d["query"], "claim_ids": ids, "state": "linked" if ids else "open"}
        for d in spec["slots"]
        for ids in [
            [
                i["id"]
                for i in items
                if i["status"] == "supported" and d["id"] in i.get("slot_ids", [])
            ]
        ]
    ]


def checked(items, evidence, papers):
    lookup = {e["id"]: e for e in evidence}
    if len(lookup) != len(evidence):
        raise ValueError("Ambiguous source identity")
    result = []
    for item in items:
        if item["status"] == "supported" and not claims.intact(item, lookup, papers):
            item = claims.verdict(
                item,
                "INSUFFICIENT",
                "引文或论文版本已变更，需重新取证。",
                locator=False,
            )
        result.append(item)
    return result


def render(items, docs, lookup):
    labels = {p["id"]: f"P{j}" for j, p in enumerate(docs, 1)}
    lines = []
    for item in items:
        if item["status"] != "supported" or not claims.intact(item, lookup, docs):
            continue
        locators = []
        for eid in item["evidence_ids"]:
            e = lookup[eid]
            page = "p." + str(e["page"]) if e.get("page") else "摘要"
            ref = f"[{labels[e['paper_id']]} · {page}]"
            if ref not in locators:
                locators.append(ref)
        lines.append(item["text"] + " " + " ".join(locators))
    gaps = [x["text"] for x in items if x["origin"] == "gap"]
    return "\n".join(lines + gaps) or "暂无通过核验的陈述。请检查未通过项及原文。"


def materialize(spec, papers, items, evidence, prev=None):
    """Each cell references only that paper's sources, even for cross-paper claims."""
    prev = prev or {}
    docs = [p["id"] for p in papers]
    lookup = {e["id"]: e for e in evidence}
    dims = list(spec["dimensions"])
    if any("finding" in it.get("axes", []) for it in items):
        dims.append(
            {
                "id": "finding",
                "label": "补充依据",
                "query": spec["question"],
                "scope": [],
                "condition": "",
            }
        )
    groups = defaultdict(list)
    for item in items:
        for axis in item.get("axes", []):
            for pid in item["dependencies"]:
                links = [
                    eid
                    for eid in item["evidence_ids"]
                    if lookup.get(eid, {}).get("paper_id") == pid
                ]
                if links:
                    groups[axis, pid].append((item, links))
    previous = {cell["id"]: cell for cell in prev.get("cells", [])}
    cells = []
    for d in dims:
        for pid in docs:
            cid = key("cell26", d["id"], pid)
            before = previous.get(cid, {})
            pairs = groups[d["id"], pid]
            member = [item for item, _ in pairs]
            ids = [i["id"] for i in member]
            context = list(
                dict.fromkeys(
                    s
                    for s in [d["condition"], *(x.get("condition", "") for x in member)]
                    if s
                )
            )
            eid = list(dict.fromkeys(e for _, references in pairs for e in references))
            related = not d["scope"] or pid in d["scope"]
            reason = " / ".join(dict.fromkeys(i["reason"] for i in member)) or (
                "尚无本项直接证据" if related else "此项定位到其他论文"
            )
            fp = key(
                sorted(d.items()),
                [(i["id"], i["version"], i["status"], i["text"]) for i in member],
                eid,
                context,
            )
            cells.append(
                {
                    "id": cid,
                    "paper_id": pid,
                    "dimension": d["id"],
                    "status": matrix_report.status(member),
                    "claim_ids": ids,
                    "evidence_ids": eid,
                    "conditions": context,
                    "reason": reason,
                    "version": before.get("version", 0)
                    + int(before.get("fingerprint") != fp),
                    "fingerprint": fp,
                }
            )
    answer = render(items, papers, lookup)
    fp = key(spec["question"], docs, [c["fingerprint"] for c in cells], answer)
    matrix = {
        "id": key("matrix26", spec["question"], docs),
        "papers": docs,
        "dimensions": dims,
        "cells": cells,
        "fingerprint": fp,
        "leads": [],
        "lead_dimension": "",
        "alerts": [],
        "assessment": answer,
        "version": prev.get("version", 0) + int(fp != prev.get("fingerprint")),
    }
    return {"matrix": matrix, "synthesis": answer}


def charts(items):
    """Only plot inputs to compatible comparisons. Each bar opens its own original cell."""
    by_source = {
        i["evidence_id"]: i
        for i in items
        if i.get("coordinate") and i["status"] == "supported"
    }
    for it in items:
        formula = it.get("calculation") or {}
        if (
            it.get("status") != "supported"
            or it.get("kind") != "calculation"
            or formula.get("op") in {"multiply", "convert", "add", "rank"}
            or len(it["evidence_ids"]) < 2
        ):
            continue
        data = formula.get("inputs", [])
        if len(data) != len(it["evidence_ids"]) or len({r["unit"] for r in data}) != 1:
            continue
        values = []
        for operand in data:
            source = by_source.get(operand["source"])
            if not source:
                break
            address = source["coordinate"]
            values.append(
                {
                    "label": source["row"] + " · " + source["column"],
                    "value": address["values"][0],
                    "evidence_id": source["evidence_id"],
                    "row": address["rows"][0],
                    "col": address["column"],
                }
            )
        if len(values) == len(data) and len({v["label"] for v in values}) == len(data):
            yield {
                "id": key("chart26", it["id"]),
                "title": it["metric"][:90],
                "unit": data[0]["unit"] or "原表数值",
                "version": it["version"],
                "values": values,
            }


def update(project):
    """Use the same publication tests after a manual edit as at graph completion."""
    spec = project["slot_plan"]
    items = checked(project["insights"], project["evidence"], project["papers"])
    items, coverage = assemble(project["topic"], spec, items)
    project["insights"] = items
    project["coverage"] = coverage
    project["strong"]["coverage"] = aspect_links(spec, items)
    project["gaps"] = list(
        dict.fromkeys(it["reason"] for it in items if it["status"] != "supported")
    )
    project.update(
        materialize(
            spec, project["papers"], items, project["evidence"], project.get("matrix")
        )
    )
    project["charts"] = list(charts(items)) + project["charts"]
