"""Versioned 2.3 graph. Retain the previous graph for existing projects and checkpoints."""

from time import perf_counter

from langgraph.graph import END, START, StateGraph

from . import engine, facts, field_scan, inquiry, measures, quality, synthesis
from . import matrix_report as report
from . import matrix_scan as scan
from . import matrix_select as select
from . import matrix_write as writer


class State(quality.State, total=False):
    matrix: dict
    previous_matrix: dict
    candidates: list[dict]
    missing: list[str]
    alerts: list[dict]


def initial(project, settings, method="matrix"):
    return State(
        **quality.initial(project, settings, method),
        matrix={},
        previous_matrix=project.get("matrix", {}),
        alerts=[],
    )


def planner(s):
    out = quality.planner(s)
    dims = select.dimensions(out["slot_plan"])
    out["slot_plan"]["dimensions"] = dims
    out["plan"] = ["对照 · " + d["label"] for d in dims] + out["plan"]
    return out


def evidence(s, index, pool):
    result = quality.evidence(s, index, pool)
    plan = s["slot_plan"]
    local = pool is None
    if local and table(s, result["evidence"]):
        return result | dict(table_mode=True, candidates=[], missing=[])
    old = result["shortlist"]
    raw = pool if not local else [b for p in s["papers"] for b in p.get("blocks", [])]
    blocks = scan.extend(plan, old, raw)
    b = dict(result["budget"])
    choices, warnings = select.candidates(plan, s["papers"], blocks, b)
    short, top = scan.prune(plan, choices, blocks, old)
    if local:
        lookup = {e["id"]: e for e in result["evidence"]}
        for e in short:
            lookup.setdefault(e["id"], e)
        corpus = list(lookup.values())
    else:
        corpus = short
    return result | dict(
        budget=b,
        table_mode=False,
        shortlist=short,
        evidence=corpus,
        candidates=top,
        missing=select.missing(plan, short),
        warnings=result["warnings"] + warnings,
        detail=f"PaperRank 与分项召回 · {len(blocks)} 段初筛 · {len(short)} 段入选 · {len(top)} 条候选原句",
    )


def table(s, ev):
    if any(e["kind"] == "table" for e in ev) and measures.statements(s["topic"], ev)[0]:
        return True
    return bool(
        s["objectives"].get("devices")
        and quality.intent_speed(s["topic"])
        and synthesis.requirement(s["topic"], ev)
    )


def analyze(s, local):
    if s["table_mode"]:
        return quality.analyze(s, local)
    base = engine.analysis(quality.as_extract(s)) if local else dict(analysis={})
    plan = s["slot_plan"]
    rows = [] if s["missing"] else select.select(plan, s["candidates"], s["method"])
    phase = dict(ledger=rows, picks=[], warnings=[], missing=s["missing"])
    if local and s["method"] != "one":
        phase = field_scan.supplement(plan, phase, s["field_matches"], s["papers"])
        for a in phase["ledger"]:
            if a.get("parameter_excerpt"):
                a.update(order=a["id"], axes=select.focus(plan, a["premise"]))
    return base | dict(
        phase=phase,
        chosen_pointers=[],
        provider=s["local_name"],
        detail=f"按来源和维度选入 {len(rows)} 条，缺失硬条件 {len(s['missing'])} 项",
    )


def write(s, local):
    if s["table_mode"]:
        return quality.write(s, local)
    base = engine.writing(quality.as_extract(s)) if local else {}
    b = dict(s["budget"])
    previous = [] if s["settings"].get("full") else s["insights"]
    section = s["settings"].get("section")
    if section:
        previous = [
            x for x in previous if not any(engine.section_id(pid) == section for pid in x["dependencies"])
        ]
    items, warnings = writer.draft(s["slot_plan"], s["phase"]["ledger"], b, s["local_name"], previous)
    changed = sum(x["changed"] for x in items)
    return base | dict(
        insights=items,
        budget=b,
        warnings=s["warnings"] + warnings,
        detail=f"独立改写 {changed} 条，原样复用 {len(items) - changed} 条",
    )


def check(s, local):
    if s["table_mode"]:
        return quality.check(s, local)
    base = engine.verify(quality.as_extract(s)) if local else {}
    plan = s["slot_plan"]
    docs = s["papers"]
    checked = writer.validate(plan, s["insights"], s["evidence"], docs)
    coverage = inquiry.report(plan, checked, docs, s["missing"])
    alerts = report.assess(plan, checked)
    order = {d["id"]: i for i, d in enumerate(plan["dimensions"])}
    checked.sort(key=lambda x: min((order.get(v, 99) for v in x.get("axes", [])), default=99))
    items = facts.conclude(plan, checked, coverage)
    gaps = [r["reason"] for r in items if r["status"] != "supported"]
    snapshots = s["rounds"] + [inquiry.snapshot(plan, items, coverage, s["budget"])]
    return base | dict(
        insights=items,
        measurements=[],
        gaps=gaps,
        coverage=coverage,
        feedback=[],
        rounds=snapshots,
        alerts=alerts,
        detail=f"归纳 {coverage['model']} 条 · 可定位 {coverage['supported']} 条 · 前提反证信号 {len(alerts)} 条",
    )


def route(s):
    if s["table_mode"]:
        return engine.supervisor(s)
    # Only retry a named hard constraint when no existing answer would
    # be displaced. Online queries are built from the user's question.
    if (
        not s["coverage"]["supported"]
        and s["settings"]["adaptive"]
        and (s["missing"] or s["settings"]["online"])
    ):
        out = quality.route(s, project=True)
        if out["route"] == "retrieval":
            return out | dict(feedback=[p["id"] for p in s["papers"]])
    return dict(route="visualization", detail="有据项保留，缺项在矩阵中标出")


def finish(s, local):
    if s["table_mode"]:
        return quality.finish(s, local) | dict(matrix={})
    base = quality.finish(s, local)
    summary = report.materialize(
        s["slot_plan"], s["papers"], s["insights"], s["evidence"], s["previous_matrix"], s["alerts"]
    )
    return base | summary


def workflow(saver=None, index=None, *, pool=None, events=None):
    graph = StateGraph(State)
    local = pool is None
    steps = {
        "planner": planner,
        "retrieval": engine.retrieval,
        "evidence_agent": lambda s: evidence(s, index, pool),
        "analysis_agent": lambda s: analyze(s, local),
        "writing": lambda s: write(s, local),
        "verification": lambda s: check(s, local),
        "supervisor": route,
        "visualization": lambda s: finish(s, local),
    }

    def instrument(name, fn):
        def run(s):
            start = perf_counter()
            out = fn(s)
            b = dict(out.get("budget", s["budget"]))
            elapsed = perf_counter() - start
            b["elapsed"] += elapsed
            if b["elapsed"] > 480 or b["calls"] > b["max_calls"] or b["tokens"] > b["max_tokens"]:
                raise RuntimeError("研究已超过时间、工具或模型预算")
            if events is not None:
                events.append(
                    dict(
                        node=name,
                        ms=round(elapsed * 1000, 3),
                        tokens=b["tokens"] - s["budget"]["tokens"],
                        detail=out["detail"],
                    )
                )
            return out | dict(budget=b)

        return run

    prev = START
    for name, fn in steps.items():
        graph.add_node(name, instrument(name, fn))
        if prev != "supervisor":
            graph.add_edge(prev, name)
        prev = name
    graph.add_conditional_edges("supervisor", lambda s: s["route"], ["retrieval", "visualization"])
    graph.add_edge("visualization", END)
    return graph.compile(checkpointer=saver)
