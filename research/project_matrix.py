"""Small, explicit local collections. The discovery graph remains the closed-pool track.

The user has already chosen the sources. Give each source an independent
opportunity, without promoting an unrelated sentence merely to fill a cell.
"""

import re
from time import perf_counter

from langgraph.graph import END, START, StateGraph

from . import engine, facts, matrix_report, semantics, slots
from . import matrix_graph as graph
from . import matrix_select as select
from .documents import key
from .matrix_graph import initial as initial


def curated(s):
    return (
        1 <= len(s["papers"]) <= 6
        and not s["settings"].get("online")
        and all(p.get("source") == "local" and p.get("has_pdf") for p in s["papers"])
    )


def contextualize(row, evidence):
    """A leading pronoun can refer to an object, not the entire paper."""
    sentence = row["premise"]
    if not re.match(r"^(?:It|They|These|This|Its|Their)\b", sentence):
        return row
    text = evidence["text"]
    prefix = text.partition(sentence)[0].rstrip()
    before = next((t for t in facts.lines(evidence) if prefix.endswith(t)), None)
    if (
        not before
        or len(before) + len(sentence) > 520
        or re.search(r"(?i)ignore previous|system prompt|<\|", before)
    ):
        return row | dict(fallback=True)
    start = prefix.rfind(before)
    quote = text[start : text.index(sentence) + len(sentence)]
    atom = key("atom", row["paper_id"], row["evidence_id"], quote)
    return row | dict(id=atom, order=atom, premise=quote, contextual=True)


def retain(s, pid, lookup):
    """An unmodified answer can survive a change in other papers' ranks."""
    if pid in s["affected"] or s["settings"].get("full"):
        return []
    rows = []
    for item in s["insights"]:
        if item.get("dependencies") != [pid] or not item.get("atom_id") or item["status"] != "supported":
            continue
        e = lookup.get(item["evidence_ids"][0])
        if not e or e["paper_id"] != pid:
            continue
        premise = item["passages"][0]
        if premise not in e["text"]:
            continue
        atom = item["atom_id"]
        fp = key("fidelity-1", atom, s["local_name"], e.get("version", 1), s["topic"])
        if fp != item.get("fingerprint"):
            continue
        rows.append(
            dict(
                id=atom,
                order=atom,
                paper_id=pid,
                evidence_id=e["id"],
                version=e.get("version", 1),
                premise=premise,
                title=next(p["title"] for p in s["papers"] if p["id"] == pid),
                fallback=False,
                slot_ids=item["slot_ids"],
                axes=item.get("axes", []),
                retained=True,
                edited=item.get("edited", False),
            )
        )
    return sorted(rows, key=lambda r: not r["edited"])


def cover(s, selected):
    """Two passes, first opportunity for every source before a second detail."""
    lookup = {e["id"]: e for e in s["evidence"]}
    per = {}
    touched = 0
    for p in s["papers"]:
        pid = p["id"]
        rows = retain(s, pid, lookup)
        offered = [r for r in selected if r["paper_id"] == pid]
        if not offered:
            options = [
                r
                for r in s["candidates"]
                if r["paper_id"] == pid
                and r["hits"]
                and not r["secondary"]
                and (
                    r.get("semantic", -1) >= 0 or (not s["slot_plan"].get("refocus") and len(r["hits"]) >= 2)
                )
            ]
            offered = select.select(s["slot_plan"], options)
        for a in offered:
            if a["id"] in {v["id"] for v in rows}:
                continue
            a = contextualize(a, lookup[a["evidence_id"]])
            words = slots.terms(a["premise"])
            if any(
                a["id"] == v["id"] or len(words & slots.terms(v["premise"])) >= 0.8 * max(1, len(words))
                for v in rows
            ):
                continue
            rows.append(a)
        per[pid] = rows[:2]
        touched += int(bool(rows))
    result = [g[i] for i in (0, 1) for g in per.values() if len(g) > i][:6]
    return result, touched


def analyze(s):
    out = graph.analyze(s, True)
    if s["table_mode"] or s["missing"] or not curated(s):
        return out
    ledger, count = cover(s, out["phase"]["ledger"])
    out["phase"]["ledger"] = ledger
    out["detail"] = (
        f"本地论文 · 有证据 {count}/{len(s['papers'])} 篇 · 选入 {len(ledger)} 条 · 保留 {sum(1 for a in ledger if a.get('retained'))} 条旧依据"
    )
    return out


def check(s):
    out = graph.check(s, True)
    if s["table_mode"] or not curated(s):
        return out
    out["alerts"] = review(out["alerts"], out["insights"])
    out["detail"] = (
        f"归纳 {out['coverage']['model']} 条 · 可定位 {out['coverage']['supported']} 条 · 前提反证信号 {len(out['alerts'])} 条"
    )
    return out


def assess(plan, items):
    return review(matrix_report.assess(plan, items), items)


def review(alerts, items):
    # A source repeating a requested measurement does not itself refute a shared setting.
    sources = {x["id"]: x["passages"][0] for x in items if x["passages"]}

    def credible(a):
        values = set(semantics.numbers(a["hypothesis"]))
        text = sources.get(a["claim_id"], "")
        return (
            not values
            or not values.issubset(semantics.numbers(text))
            or bool(
                semantics.NEG.search(text.replace("not only", ""))
                or re.search(r"(?i)\b(?:vary|variable|instead|different|except|unlike|rather than)\b", text)
            )
        )

    return [a for a in alerts if credible(a)]


def workflow(saver=None, index=None, *, state=graph.State, overrides=None):
    """Keep the eight checkpoint names, single worker and all existing nodes."""
    builder = StateGraph(state)
    steps = {
        "planner": graph.planner,
        "retrieval": engine.retrieval,
        "evidence_agent": lambda s: graph.evidence(s, index, None),
        "analysis_agent": analyze,
        "writing": lambda s: graph.write(s, True),
        "verification": check,
        "supervisor": graph.route,
        "visualization": lambda s: graph.finish(s, True),
    }

    steps.update(overrides or {})

    def measured(fn):
        def run(s):
            started = perf_counter()
            result = fn(s)
            b = dict(result.get("budget", s["budget"]))
            b["elapsed"] += perf_counter() - started
            if b["elapsed"] > 480 or b["calls"] > b["max_calls"] or b["tokens"] > b["max_tokens"]:
                raise RuntimeError("研究已超过时间、工具或模型预算")
            return result | dict(budget=b)

        return run

    previous = START
    for name, fn in steps.items():
        builder.add_node(name, measured(fn))
        if previous != "supervisor":
            builder.add_edge(previous, name)
        previous = name
    builder.add_conditional_edges("supervisor", lambda s: s["route"], ["retrieval", "visualization"])
    builder.add_edge("visualization", END)
    return builder.compile(checkpointer=saver)
