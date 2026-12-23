"""Build the view and its dependencies strictly from checked, single-source items."""

import re
from collections import Counter, defaultdict

from . import semantics, slots
from .documents import key
from .matrix_select import CHALLENGE, dimensions


def premise(plan):
    q = re.split(r"[?？]", plan["question"])[0].strip()
    if not CHALLENGE.search(q) and not re.search(
        r"(?i)^(?:do|did|does|is|are|were|can|must|would|should|has|have)\b", q
    ):
        return ""
    parts = re.split(
        r"(?i)\b(?:claim|assertion|agree|imply|believe|true|correct|evidence|assume|say|mean|conclude|show|argue|premise|prove) that\b",
        q,
    )
    return re.sub(r"(?i)^(?:do|does|did|can we assume|is it true)\s+", "", parts[-1]).strip()


def assess(plan, items):
    hypothesis = premise(plan)
    claims = [x for x in items if x["status"] == "supported" and x.get("passages")]
    if not hypothesis or not claims:
        return []
    try:
        scores = semantics.predict([(i["passages"][0], hypothesis) for i in claims])
    except (RuntimeError, OSError, ImportError, ValueError):
        return []
    out = []
    for item, score in zip(claims, scores, strict=True):
        src = item["passages"][0]
        # Polarity alone and numerals from another experiment do not refute a premise.
        aligned = not (
            semantics.devices(hypothesis) - semantics.devices(src)
            or semantics.datasets(hypothesis) - semantics.datasets(src)
        )
        overlap = slots.terms(hypothesis) & slots.terms(src)
        if aligned and len(overlap) >= 2 and score[0] >= 0.85:
            out.append(
                dict(
                    claim_id=item["id"],
                    evidence_id=item["evidence_ids"][0],
                    hypothesis=hypothesis,
                    contradiction=round(score[0], 4),
                )
            )
    return out


def status(group):
    if any(x["status"] == "conflict" for x in group):
        return "conflict"
    if any(x["status"] == "supported" and x["origin"] != "extract" for x in group):
        return "supported"
    if any(x["status"] == "supported" for x in group):
        return "extract"
    return "insufficient"


def leads(plan, items):
    groups = {}
    counts = Counter(
        k
        for k, _ in sorted(
            {
                (k, x["dependencies"][0])
                for x in items
                if x["status"] == "supported" and x["dependencies"]
                for k in x.get("axes", [])
            }
        )
    )
    if not counts:
        return []
    axis = counts.most_common(1)[0][0]
    for i in items:
        if i["status"] == "supported" and i["dependencies"] and axis in i.get("axes", []):
            groups.setdefault(i["dependencies"][0], []).append(i)

    def utility(item):
        text = item["text"]
        return (
            min(4, len(slots.terms(plan["search"]) & slots.terms(text)))
            + 1.3
            * bool(
                re.search(
                    r"(?i)\b(?:via|using|uses?|based on|implements?|instead|achiev\w*|estimat\w*|by|allows?|through|turns?)\b",
                    text,
                )
            )
            + 0.8 * bool(item["origin"] == "model")
            + 0.5 * (plan["numeric"] and slots.measurement(text))
        )

    return [(axis, max(g, key=utility)) for g in groups.values()] if len(groups) >= 2 else []


def describe(plan, items, dim, pids, lookup, alerts):
    usable = [i for i in items if i["status"] == "supported" and i["dependencies"]]
    if not usable:
        return "未找到能直接回答问题的可核实证据。"
    grouped = defaultdict(list)
    for i in usable:
        grouped[i["dependencies"][0]].append(i)

    def cite(x):
        e = lookup.get(x["evidence_ids"][0], {})
        return f"P{pids.index(x['dependencies'][0]) + 1} · " + (f"p.{e['page']}" if e.get("page") else "摘要")

    parts = []
    if alerts:
        ids = {a["claim_id"] for a in alerts}
        where = "、".join(dict.fromkeys(cite(i) for i in usable if i["id"] in ids))
        parts.append("该前提有反证信号（" + where + "），不能直接采纳。请核对原文中的适用条件。")
    elif premise(plan):
        parts.append("现有片段不能单独证明整个前提，需分别核对各来源的限定。")
    if len(grouped) < 2:
        return "".join(parts) + "当前仅一篇来源有相关引文，跨文献推断仍缺证据。"
    aligned = [
        d["label"]
        for d in dim
        if sum(any(d["id"] in i.get("axes", []) for i in rows) for rows in grouped.values()) > 1
    ]
    parts.append(
        ("可对照" + "、".join(aligned) + "。" if aligned else "各篇覆盖的侧面不同，尚缺共同的对照维度。")
    )
    conditions = [(i, semantics.devices(i["text"]) | semantics.datasets(i["text"])) for i in usable]
    known = [(i, v) for i, v in conditions if v]
    if len({tuple(sorted(v)) for _, v in known}) > 1:
        parts.append(
            "记录的设备或数据条件不同，不能据此排名。"
            + "；".join(dict.fromkeys(cite(i) + " " + ", ".join(sorted(v)) for i, v in known))
            + "。"
        )
    elif plan["numeric"] or re.search(
        r"(?i)\b(?:best|better|superior|outperform|winner|rank|faster)\b|更好|更快|优于|排名",
        plan["question"],
    ):
        parts.append("尚未核实相同指标、单位与实验设置，不能按数值直接排名。")
    if len(grouped) < len(pids) and len(pids) <= 8:
        parts.append(
            "暂无直接依据的来源为"
            + "、".join("P" + str(j) for j, p in enumerate(pids, 1) if p not in grouped)
            + "。"
        )
    return "".join(parts)


def materialize(plan, docs, items, evidence, prev=None, alerts=()):
    prev = prev or {}
    requested = dimensions(plan)
    if any(x["dependencies"] and not x.get("axes") for x in items) and not any(
        d["id"] == "finding" for d in requested
    ):
        requested.append(dict(id="finding", label="补充发现", query=plan["question"]))
    pids = [d["id"] for d in docs]
    lookup = {e["id"]: e for e in evidence}
    cells = []
    old = {x["id"]: x for x in prev.get("cells", [])}
    for d in requested:
        for pid in pids:
            linked = [
                i
                for i in items
                if i["dependencies"] == [pid]
                and d["id"] in (i.get("axes") or ["finding"])
                and all(lookup.get(v, {}).get("paper_id") == pid for v in i["evidence_ids"])
            ]
            state = status(linked)
            rid = key("cell", d["id"], pid)
            before = old.get(rid, {})
            fp = key(d, [(i["id"], i["version"], i["status"], i["text"]) for i in linked])
            version = before.get("version", 0) + int(fp != before.get("fingerprint"))
            cells.append(
                dict(
                    id=rid,
                    paper_id=pid,
                    dimension=d["id"],
                    status=state,
                    claim_ids=[i["id"] for i in linked],
                    evidence_ids=list(dict.fromkeys(v for i in linked for v in i["evidence_ids"])),
                    reason=" / ".join(dict.fromkeys(i["reason"] for i in linked))
                    or "未定位到这一维度的直接证据",
                    fingerprint=fp,
                    version=version,
                )
            )
    summary = describe(plan, items, requested, pids, lookup, alerts)
    primary = leads(plan, items)
    fp = key(plan["question"], pids, [c["fingerprint"] for c in cells], alerts, summary)
    return dict(
        matrix=dict(
            dimensions=requested,
            leads=[x["id"] for _, x in primary],
            lead_dimension=primary[0][0] if primary else "",
            papers=pids,
            cells=cells,
            id=prev.get("id") or key("matrix", plan["question"], pids),
            version=prev.get("version", 0) + int(fp != prev.get("fingerprint")),
            assessment=summary,
            alerts=list(alerts),
            fingerprint=fp,
        ),
        synthesis=summary,
    )
