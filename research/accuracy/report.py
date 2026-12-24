"""Render checked source memberships and study-by-requirement evidence matrices."""

from __future__ import annotations

import re
from collections import defaultdict

from research import facts, matrix_report
from research.documents import key

from . import arithmetic, claims, programs
from . import requests as req
from .policy import MODERN, PROGRAM_V3, PROGRAM_V4, selected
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


DIRECTION_REQUEST = re.compile(
    r"\b(?:same|opposite) directions?\b|\b(?:move|change) (?:in|the) (?:the )?same way\b|"
    r"\b(?:directions? (?:of|are)|changes?) (?:the )?(?:same|opposite)\b|"
    r"是否同向|是否反向|是否(?:朝|向)同一方向|(?:变化)?方向是否(?:相同|相反|一致)"
)
LOWER_TIME = r"(?:smaller|smallest|shorter|shortest|lower|lowest|less|least|fastest)"
TOTAL_TIME = (
    r"total(?:[- ](?:elapsed|wall[- ]clock|run(?:ning)?))?[- ](?:time|runtime|duration)"
)
TOTAL_TIME_ZH = r"总(?:耗时|用时|时间|运行时间)"
LOWER_TIME_ZH = r"[更最](?:短|少|低|快)"
METHOD_ZH = r"(?:哪个|哪种|哪一个|哪一(?:种|个)?方法|谁)"
TOTAL_REQUEST = re.compile(
    # A bare 'smaller total' can refer back to the requested time sum. Do not
    # interpret 'lowest total memory' (or another named metric) as elapsed time.
    rf"\bwhich\b[^.!?;]*\b{LOWER_TIME}\s+(?:{TOTAL_TIME}\b|total\b(?=\s*(?:[.!?,;]|$)))|"
    rf"\bwhich\b[^.!?;]*\b{TOTAL_TIME}\s+(?:is\s+)?{LOWER_TIME}\b|"
    rf"{METHOD_ZH}[^。！？；.!?;]*(?:{TOTAL_TIME_ZH}(?:上|是|为)?\s*{LOWER_TIME_ZH}|{LOWER_TIME_ZH}的{TOTAL_TIME_ZH})|"
    rf"{TOTAL_TIME_ZH}[^。！？；.!?;]*{METHOD_ZH}[^。！？；.!?;]*{LOWER_TIME_ZH}"
)


def comparison_inputs(topic, verified):
    """Use only intact calculations from this compiler; duplicate renders do not add votes."""
    seen = set()
    for item, refs in verified:
        calc = item.get("calculation") or {}
        binding = calc.get("binding") or {}
        inputs = calc.get("inputs", [])
        if (
            item.get("origin") != "calculation"
            or programs.NORM(item.get("question", "")) != programs.NORM(topic)
            or binding.get("version") not in (programs.VERSION_V3, programs.VERSION_V4)
            or len(inputs) != 2
            or len(item["dependencies"]) != 1
            or not all(i["source"] in item["evidence_ids"] for i in inputs)
            or not set(binding.get("scope_sources", [])) <= set(item["evidence_ids"])
        ):
            continue
        identity = (
            calc["op"],
            binding["metric"],
            tuple(i["source"] for i in inputs),
            calc["unit"],
        )
        if identity not in seen:
            seen.add(identity)
            yield calc, binding, refs


def direction_pair(topic, candidates):
    metrics = programs.explicit_metrics(topic)
    changes = []
    for calc, bind, refs in candidates:
        own = programs.explicit_metrics(bind["metric"])
        if (
            calc["op"]
            not in {
                "subtract",
                "absolute_change",
                "percentage_points",
                "relative_change",
            }
            or bind["axis"] not in {"row", "column"}
            or len(own) != 1
            or not own <= metrics
        ):
            continue
        # Mask only physical labels consisting entirely of this metric (+ unit).
        # Everything else, including cohort, statistic, rate and experiment, must match.
        metric = next(iter(own))
        metric_only = rf"(?:{programs.METRIC_NAMES[metric]})(?:\s*\(?%\)?)?"
        fixed = tuple(
            "<metric>"
            if re.fullmatch(metric_only, programs.NORM(f))
            else programs.NORM(f)
            for f in bind["fixed"]
        )
        if "<metric>" not in fixed:
            continue
        signature = (
            calc["op"],
            calc["unit"],
            bind["axis"],
            bind["level"],
            bind["variants"],
            bind["physical_scopes"],
            bind["requested_controls"],
            fixed,
            [i["unit"] for i in calc["inputs"]],
        )
        changes.append((metric, signature, arithmetic.decimal(calc["result"]), refs))
    if len(metrics) != 2 or len(changes) != 2:
        return None
    (left, a, av, ar), (right, b, bv, br) = changes
    if {left, right} != metrics or a != b or not av or not bv:
        return None
    labels = {"accuracy": "ACC"} | {
        m: m.upper() for m in ("nmi", "fid", "ece", "f1", "auroc", "mae", "rmse")
    }
    left, right = labels.get(left, left), labels.get(right, right)
    same = (av > 0) == (bv > 0)
    if req.zh(topic):
        sentence = f"{left}{'上升' if av > 0 else '下降'}，{right}{'上升' if bv > 0 else '下降'}，两者{'同向变化' if same else '变化方向相反'}。"
    else:
        sentence = f"{left} {'increased' if av > 0 else 'decreased'} and {right} {'increased' if bv > 0 else 'decreased'}; they changed in {'the same' if same else 'opposite'} directions."
    return sentence, ar + br


def shorter_total(topic, candidates):
    totals = []
    for calc, bind, refs in candidates:
        if calc["op"] != "add" or bind["axis"] != "cost_component":
            continue
        roles = dict(zip(bind["variants"], bind["operands"], strict=True))
        if roles.keys() != {"update", "inference"}:
            continue
        name = bind["fixed"][0]
        if not programs.phrase(name, topic):
            continue
        # Same tables, panel and rows per role, same requested settings and
        # same linked cost experiment. Column leaves name the compared methods.
        scopes = dict(zip(bind["variants"], bind["physical_scopes"], strict=True))
        signature = (
            [
                (scopes[r], roles[r]["row"], roles[r]["column"][:-1])
                for r in sorted(roles)
            ],
            bind["requested_controls"],
            set(bind["scope_sources"]),
            {
                r: {
                    k: vals
                    for k, vals in controls.items()
                    if k != "deletion" or r != "inference"
                }
                for r, controls in bind["component_controls"].items()
            },
        )

        # Recompute totals in a common unit before comparing. Also suppress an
        # ordering if different output precision makes the displayed totals tie
        # or reverse it.
        def seconds(value, unit):
            return arithmetic.convert(arithmetic.decimal(value), unit, "s")

        exact = sum(seconds(i["value"], i["unit"]) for i in calc["inputs"])
        visible = seconds(calc["result"], calc["unit"])
        display = re.sub(r"\s*\(.*\)$", "", roles["update"]["column"][-1])
        totals.append((name, signature, exact, visible, display, refs))
    if len(totals) != 2:
        return None
    a, b = totals
    # Only an explicitly named pair: do not choose from a partial list of totals.
    q = programs.NORM(topic)
    pairs = (
        f"{x}\\s*(?:and|versus|vs\\.?|与|和|及)\\s*{y}"
        for x, y in (
            (re.escape(a[0]), re.escape(b[0])),
            (re.escape(b[0]), re.escape(a[0])),
        )
    )
    match = re.search(r"(?<![a-z0-9+])(?:" + "|".join(pairs) + r")(?![a-z0-9+])", q)
    if (
        not match
        or q[: match.start()].rstrip().endswith((",", "、", "，"))
        or re.match(r"\s*(?:、|[,，]\s*(?:and|or)\b)", q[match.end() :])
    ):
        return None
    if (
        a[0] == b[0]
        or a[1] != b[1]
        or min(a[2], b[2], a[3], b[3]) <= 0
        or a[2] == b[2]
        or a[3] == b[3]
        or (a[2] < b[2]) != (a[3] < b[3])
    ):
        return None
    shorter, longer = sorted(totals, key=lambda t: t[2])
    sentence = (
        f"{shorter[4]} 的总耗时比 {longer[4]} 短。"
        if req.zh(topic)
        else f"{shorter[4]} has a shorter total time than {longer[4]}."
    )
    return sentence, a[5] + b[5]


def comparisons(topic, verified):
    q = programs.NORM(topic)
    rules = [(DIRECTION_REQUEST, direction_pair), (TOTAL_REQUEST, shorter_total)]
    candidates = list(comparison_inputs(topic, verified))
    for request, conclude in rules:
        if request.search(q):
            try:
                result = conclude(topic, candidates)
            except (arithmetic.Unavailable, ArithmeticError):
                continue
            if result:
                sentence, refs = result
                yield sentence + " " + " ".join(dict.fromkeys(refs))


def answer_gaps(topic, ledger):
    prefix = (
        "证据不足，未能完成："
        if req.zh(topic)
        else "Insufficient evidence to complete: "
    )
    result = [
        prefix + t["span"] for t in ledger.get("tasks", []) if t["status"] == "missing"
    ]
    if ledger.get("issues") or not ledger.get("tasks"):
        result.append(
            "无法确认已识别原问的所有要求。"
            if req.zh(topic)
            else "Could not verify that every part of the question was identified."
        )
    return result


def render(items, docs, lookup, *, comparison_topic="", answer_gaps=()):
    labels = {p["id"]: f"P{j}" for j, p in enumerate(docs, 1)}
    lines = []
    verified = []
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
        verified.append((item, locators))
    if comparison_topic:
        lines.extend(comparisons(comparison_topic, verified))
    gaps = [x["text"] for x in items if x["origin"] == "gap"]
    return (
        "\n".join(lines + gaps + list(answer_gaps))
        or "暂无通过核验的陈述。请检查未通过项及原文。"
    )


def materialize(
    spec, papers, items, evidence, prev=None, *, comparison_topic="", answer_gaps=()
):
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
            # Keep the full comparison in the synthesis, but only show this
            # dimension's own studies in the matrix.
            related = not d["scope"] or pid in d["scope"]
            pairs = groups[d["id"], pid] if related else ()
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
    answer = render(
        items,
        papers,
        lookup,
        comparison_topic=comparison_topic,
        answer_gaps=answer_gaps,
    )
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
    gaps, ledger = [], None
    if selected(project.get("settings", {})).revision == "accuracy-31e":
        from . import completeness, verify

        audit = project.setdefault("audit26", {})
        previous = audit.get("completeness", {}) or project.get("accuracy26", {}).get(
            "obligations", {}
        )
        proposal = previous.get("proposal", {})
        intent = audit.get("numbers", {}).get("intent") or previous.get("intent")
        topics = project["topic"]
        tasks, issues = completeness.grounded(topics, proposal)
        original = [i for i in items if i.get("writer") != "completeness-31e"]
        original, rejected = verify.guard_entity_roles(original, project["evidence"])
        audit["entity_roles_after_edit"] = rejected
        witnesses = previous.get("witnesses", [])
        ledger = completeness.assess(
            topics,
            tasks,
            original,
            project["evidence"],
            project["papers"],
            intent=intent,
            issues=issues,
            semantic=lambda t, valid: completeness.witnesses_for(
                t, valid, project["evidence"], witnesses
            ),
        )
        items = original + ledger.pop("conclusions")
        audit["completeness"] = ledger | {
            "proposal": proposal,
            "intent": intent,
            "witnesses": witnesses,
        }
        project.setdefault("accuracy26", {}).update(
            complete=ledger["complete"], obligations=audit["completeness"]
        )
        gaps = answer_gaps(topics, ledger)
    items, coverage = assemble(project["topic"], spec, items)
    if ledger is not None:
        coverage.update(
            answer_obligations=ledger["tasks"], answer_complete=ledger["complete"]
        )
    project["insights"] = items
    project["coverage"] = coverage
    project["strong"]["coverage"] = aspect_links(spec, items)
    project["gaps"] = list(
        dict.fromkeys(
            [it["reason"] for it in items if it["status"] != "supported"] + gaps
        )
    )
    project.update(
        materialize(
            spec,
            project["papers"],
            items,
            project["evidence"],
            project.get("matrix"),
            comparison_topic=project["topic"]
            if selected(project.get("settings", {})).revision
            in (PROGRAM_V3, PROGRAM_V4, *MODERN)
            else "",
            answer_gaps=gaps,
        )
    )
    project["charts"] = list(charts(items)) + project["charts"]
