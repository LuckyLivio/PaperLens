"""Compare two exact row labels within a single column. Never join scores across devices."""

import re

from .documents import key
from .intent import QUALITY, SPEED, objective, similarity
from .semantics import canonical, datasets, devices, limits

VALUE = re.compile(r"([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*(%|ms|s|fps)?", re.IGNORECASE)
RATE = re.compile(r"\b(fps|throughput|qps|tokens/s|frames per second|images/s)\b", re.IGNORECASE)
DELAY = re.compile(r"\b(latency|runtime|time|ms)\b", re.IGNORECASE)
METRIC = re.compile(
    r"\b(mIoU|IoU|accuracy|precision|recall|(?:(?:macro|micro|weighted) )?F1|AUROC|AUC|BLEU|PSNR|SSIM|MRR|mAP)\b",
    re.IGNORECASE,
)
F1_MODE = re.compile(r"\b(?:micro|macro|weighted) f1\b")
UNIT = re.compile(r"(?<![\w/])(?:ms|s|fps|%)(?!\w)", re.IGNORECASE)


def metric(text):
    normal = canonical(text)
    # Preserve display case for literal metric names and normalize aggregation aliases.
    return F1_MODE.search(normal) or METRIC.search(text) or METRIC.search(normal)


def table_cards(topic, blocks):
    names = objective(topic)["entities"]
    tables = [e for e in blocks if e.get("cells") and e["kind"] == "table"]

    def salience(e):
        headers = " ".join(e["cells"][0])
        labels = [row[0].casefold() for row in e["cells"][1:]]
        return (
            len(devices(topic) & devices(headers)),
            sum(n.casefold() in labels for n in names),
            similarity(topic, headers + " " + e.get("caption", "") + " " + e["text"][:300]),
        )

    return sorted([e for e in tables if any(salience(e))], key=salience, reverse=True)[:5]


def columns(topic, e):
    if not e.get("aligned") or not e.get("cells"):
        return
    head, *rows = e["cells"]
    if not head or any(len(r) != len(head) for r in rows):
        return
    labels = [re.sub(r"\s*\[\d+\]$", "", r[0]).casefold() for r in rows]
    wanted = [n for n in objective(topic)["entities"] if labels.count(n.casefold()) == 1]
    if len(wanted) != 2:
        return
    indices = [1 + labels.index(n.lower()) for n in wanted]
    groups = e.get("row_context", {})
    contexts = {groups.get(str(i), groups.get(i, "")) for i in indices}
    if len(contexts) != 1:
        return
    group = contexts.pop()
    requested = canonical(topic)
    aggregation = set(F1_MODE.findall(requested))
    context = e.get("caption", "") + " " + " ".join(r["text"] for r in e.get("context_refs", []))
    for j, heading in enumerate(head[1:], 1):
        if head.count(heading) != 1:
            continue
        raw = [e["cells"][i][j].strip() for i in indices]
        hits = [VALUE.fullmatch(canonical(t)) for t in raw]
        if not all(hits) or hits[0][2] != hits[1][2]:
            continue
        unit = hits[0][2]
        units = set(UNIT.findall(canonical(heading)))
        if len(units) > 1 or (unit and units and unit not in units):
            continue
        which = RATE.search(heading) or DELAY.search(heading)
        higher = bool(RATE.search(heading))
        condition = group + " " + heading
        if limits(topic) and not limits(topic) <= limits(condition + " " + context):
            continue
        if which:
            if not SPEED.search(topic) or not devices(topic) <= devices(condition):
                continue
            if unit and unit not in ({"fps"} if higher else {"ms", "s"}):
                continue
            axis = "speed"
        else:
            if unit and unit != "%":
                continue
            which = metric(heading)
            if not which:
                metrics = set(METRIC.findall(canonical(context)))
                if len(metrics) != 1 or not (" / " in heading):
                    continue
                which = metric(context)
            if aggregation and canonical(which[0]) not in aggregation:
                continue
            if datasets(topic) and not datasets(topic).intersection(datasets(condition) or datasets(context)):
                continue
            if not QUALITY.search(requested) and canonical(which[0]) not in requested:
                continue
            axis = "quality"
            higher = True
        values = [float(m[1]) for m in hits]
        if any(abs(v) > 1e12 for v in values):
            continue
        winner = -1 if values[0] == values[1] else int((values[1] > values[0]) == higher)
        scope = heading if canonical(which[0]) in canonical(heading) else heading + " · " + which[0]
        if group:
            scope = group + " " + scope
        yield {
            "axis": axis,
            "metric": which[0],
            "scope": scope,
            "winner": winner,
            "names": wanted,
            "values": values,
            "raw": raw,
            "rows": indices,
            "column": j,
            "paper_id": e["paper_id"],
            "eid": e["id"],
            "page": e["page"],
            "table": e.get("table_number", ""),
            "unit": unit or next(iter(units - {"fps"}), which[0]),
        }


def analyze(topic, evidence):
    data = [v for e in evidence for v in columns(topic, e)]
    speeds = [v for v in data if v["axis"] == "speed"]
    quality = [v for v in data if v["axis"] == "quality"]
    best = max(speeds, key=lambda v: similarity(topic, v["scope"]), default=None)
    if best:
        quality = [q for q in quality if q["paper_id"] == best["paper_id"] and q["names"] == best["names"]]
    # An unqualified implication can be tested by one matched counterexample. Show a
    # contrasting condition as well and retain every matched column for inspection.
    universal = objective(topic)["universal"]

    def counter(v):
        return bool(universal and best and best["winner"] >= 0 and v["winner"] != best["winner"])

    quality.sort(key=lambda q: (similarity(topic, q["scope"]), counter(q)), reverse=True)
    chosen = ([best] if best else []) + quality[:1]
    if quality and universal:
        other = next((q for q in quality if q["winner"] != quality[0]["winner"]), None)
        if other:
            chosen.append(other)
    return chosen, data


def statements(topic, evidence):
    chosen, all_data = analyze(topic, evidence)
    rows = []
    for v in chosen:
        speed = v["axis"] == "speed"
        label = "速度" if speed else "效果"
        a, b = v["names"]
        x, y = v["raw"]
        winner = v["winner"]
        comparison = "两者相同" if winner == -1 else v["names"][winner] + (" 更快" if speed else " 得分更高")
        detail = f"{v['scope']} 条件下，{a} 为 {x}，{b} 为 {y}，{comparison}。"
        ids = [v["eid"]]
        if (
            not speed
            and chosen[0]["axis"] == "speed"
            and objective(topic)["universal"]
            and chosen[0]["winner"] >= 0
            and winner != chosen[0]["winner"]
        ):
            detail += "该条件提供了反例，速度优势不保证更高的精度。"
            ids.append(chosen[0]["eid"])
        for src in evidence:
            if src["id"] == v["eid"]:
                for ref in src.get("context_refs", []):
                    ids.extend(
                        x["id"]
                        for x in evidence
                        if x["paper_id"] == src["paper_id"]
                        and x.get("table_number") == ref["table_number"]
                        and x.get("page") == ref["page"]
                    )
        rows.append(
            {
                "slot": key("comparison", v["axis"], v["scope"], a, b),
                "title": label + "对照",
                "scope": v["scope"],
                "text": detail,
                "evidence_ids": list(dict.fromkeys(ids)),
                "coordinate": v,
                "origin": "calculation",
            }
        )
    return rows, all_data


def charts(insights):
    for r in insights:
        if r["origin"] != "calculation" or r["status"] != "supported":
            continue
        v = r["coordinate"]
        yield {
            "id": key("graph", r["id"]),
            "title": f"p.{v['page']} · Table {v['table']} · {v['scope']}",
            "unit": v["unit"],
            "version": r["version"],
            "values": [
                {"label": n, "value": x, "evidence_id": v["eid"], "row": i, "col": v["column"]}
                for n, x, i in zip(v["names"], v["values"], v["rows"])
            ],
        }
