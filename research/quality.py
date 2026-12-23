"""Versioned claim workflow. Legacy projects continue using engine.workflow."""

from time import perf_counter

from langgraph.graph import END, START, StateGraph

from . import (
    engine,
    fact_model,
    facts,
    field_scan,
    inquiry,
    measures,
    ranking,
    slots,
    synthesis,
)
from .documents import abstract_cards


class State(engine.State, total=False):
    slot_plan: dict
    phase: dict
    shortlist: list[dict]
    coverage: dict
    rounds: list[dict]
    field_matches: dict
    table_mode: bool
    local_name: str
    chosen_pointers: list[dict]


def initial(project, settings, method="quality"):
    return State(
        **engine.initial(project, settings, method),
        local_name=fact_model.active(),
        rounds=[],
        table_mode=False,
        chosen_pointers=[] if settings.get("full") else project.get("chosen_pointers", []),
    )


def planner(s):
    out = engine.plan(s)
    queries = out["queries"] if s["settings"].get("model") else ()
    spec = slots.plan(s["topic"], queries)
    if queries and any("\u3400" <= c <= "\u9fff" for c in s["topic"]):
        spec["search"] = "; ".join(queries)
    spec = inquiry.refine(spec)
    spec["refocus"] = s["settings"]["ranker"] == "paperrank"
    out["slot_plan"] = spec
    out["detail"] += f" · {len(spec['slots'])} 个事实检索项"
    out["plan"] = ["核对 · " + d["query"] for d in spec["slots"]] + out["plan"][-2:]
    return out


def evidence(s, index, pool):
    spec = s["slot_plan"]
    retry = bool(s["budget"]["retries"])
    focus = [x["id"] for x in s.get("coverage", {}).get("open", [])] if retry else []
    query = s["query_gap"] if retry else spec["search"]
    previous = s["shortlist"] if retry else []
    warnings = list(s["warnings"])
    if pool is None:
        # Reuse project-local per-paper ranking, exact PostgreSQL index and table coordinates.
        base = engine.evidence(s, index)
        b = base["budget"]
        rows = {e["id"]: e for e in base["evidence"]}
        fields = {}
        for p in s["papers"]:
            matched = field_scan.best(spec, p)
            if matched:
                fields[p["id"]] = matched
                e = matched["evidence"]
                rows.setdefault(e["id"], e)
            if p["id"] not in base["affected"]:
                continue
            blocks = p.get("blocks") or abstract_cards(p)
            # Each dimension can rescue material from anywhere in the accessible full text.
            for d in spec["slots"]:
                if focus and d["id"] not in focus:
                    continue
                for e in ranking.rank(d["query"], blocks, "bm25")[:4]:
                    if e["score"] > 0:
                        rows.setdefault(e["id"], e)
        # BM25 and cosine are on different scales. Preserve the per-paper order of
        # PaperRank candidates, then supply additional lexical matches to the facet lists.
        # A cache hit groups the extra lexical matches by paper, whereas fresh ones
        # were appended after all papers. Resolve ties in the same source order.
        source_order = {p["id"]: n for n, p in enumerate(s["papers"])}
        ordered = sorted(
            rows.values(),
            key=lambda r: (
                -r.get("cosine", -1.0) if spec["refocus"] else -r.get("score", 0.0),
                source_order[r["paper_id"]],
            ),
        )
        if retry:
            for e in s["evidence"]:
                rows.setdefault(e["id"], e)
        base["evidence"] = list(rows.values())
        base["field_matches"] = fields
    else:
        b = dict(s["budget"])
        ordered = ranking.rank(query, pool, "paperrank")
        b["calls"] += 1
        base = dict(budget=b, detail="全库检索")
    if s["method"] == "global":
        chosen = ordered[:12]
    else:
        try:
            use = spec["refocus"] and b["calls"] < b["max_calls"] - 3
            chosen = slots.select(
                spec, s["papers"], ordered, 12, cross=use, focus=focus, omit=[e["id"] for e in previous]
            )
            b["calls"] += int(use and bool(chosen))
        except (OSError, RuntimeError, ValueError, ImportError) as error:
            warnings.append("候选重排不可用，沿用检索顺序 · " + type(error).__name__)
            chosen = slots.select(
                spec, s["papers"], ordered, 12, focus=focus, omit=[e["id"] for e in previous]
            )
    if pool is None:
        for pid, field in base["field_matches"].items():
            matches = [j for j, r in enumerate(chosen) if r["paper_id"] == pid]
            if (
                matches
                and field["explicit"]
                and not any(r["id"] == field["evidence"]["id"] for r in chosen + previous)
            ):
                chosen[matches[-1]] = field["evidence"]
    short = previous + chosen
    if pool is not None:
        base["evidence"] = short
    return base | dict(
        shortlist=short,
        warnings=warnings,
        detail=base["detail"] + f" · 新增 {len(chosen)} 条 · 逐项候选 {len(short)} 条",
    )


def as_extract(s):
    return s | dict(settings=s["settings"] | dict(generative=False))


def intent_speed(topic):
    from .intent import SPEED

    return SPEED.search(topic)


def analyze(s, online):
    # Aligned numeric comparisons keep the independently tested cell-level path.
    result = engine.analysis(as_extract(s)) if online else dict(analysis={})
    if online and any(e["kind"] == "table" for e in s["evidence"]):
        calc, values = measures.statements(s["topic"], s["evidence"])
        if calc:
            result["analysis"]["synthesis_plan"] = synthesis.analyze(s)
            return result | dict(table_mode=True, detail=f"同表对照 · {len(calc)} 个同条件量值")
    if (
        online
        and s["objectives"].get("devices")
        and intent_speed(s["topic"])
        and synthesis.requirement(s["topic"], s["evidence"])
    ):
        result["analysis"]["synthesis_plan"] = synthesis.analyze(s)
        return result | dict(table_mode=True, detail="设备或度量条件不齐，单列方法背景")
    b = dict(s["budget"])
    phase = inquiry.selection(
        s["slot_plan"],
        s["papers"],
        s["shortlist"],
        b,
        s["local_name"],
        s.get("phase") or {"picks": s["chosen_pointers"]},
        repair=s.get("coverage") if b["retries"] else None,
        static=s["method"] == "no_plan",
    )
    if online:
        phase = field_scan.supplement(s["slot_plan"], phase, s["field_matches"], s["papers"])
    return result | dict(
        phase=phase,
        budget=b,
        chosen_pointers=phase["picks"],
        provider=s["local_name"],
        warnings=s["warnings"] + phase["warnings"],
        table_mode=False,
        detail=f"绑定原文 · {len(phase['ledger'])} 条独立事实 · 已复用 {sum(p.get('reused', False) for p in phase['picks'])} 组选择",
    )


def write(s, online):
    if s["table_mode"]:
        return engine.writing(s)
    base = engine.writing(as_extract(s)) if online else {}
    b = dict(s["budget"])
    previous = [] if s["settings"].get("full") and not b["retries"] else s["insights"]
    items, warnings = facts.draft(
        s["slot_plan"],
        s["phase"]["ledger"],
        b,
        s["local_name"],
        previous,
        style="aligned" if s["method"] == "aligned" else "brief",
    )
    return base | dict(
        insights=items,
        budget=b,
        warnings=s["warnings"] + warnings,
        detail=f"逐事实写作 · 更新 {sum(r['changed'] for r in items)} 条 · 复用 {sum(not r['changed'] for r in items)} 条",
    )


def check(s, online):
    if s["table_mode"]:
        return engine.verify(s)
    base = engine.verify(as_extract(s)) if online else {}
    opts = {"no_semantic": "off", "nli": "old"}
    plan = s["slot_plan"]
    checked = inquiry.validate(
        plan, s["insights"], s["evidence"], s["papers"], opts.get(s["method"], "atomic")
    )
    coverage = inquiry.report(plan, checked, s["papers"], s["phase"]["missing"])
    items = facts.conclude(plan, checked, coverage)
    snapshots = s["rounds"] + [inquiry.snapshot(plan, items, coverage, s["budget"])]
    gaps = [r["reason"] for r in items if r["status"] != "supported"]
    feedback = [p["id"] for p in s["papers"]] if gaps else []
    return base | dict(
        insights=items,
        measurements=[],
        gaps=gaps,
        feedback=feedback,
        coverage=coverage,
        rounds=snapshots,
        detail=f"已核验 {coverage['supported']} 条 · 问题词覆盖 {coverage['covered']}/{coverage['total']} 项 · 模型归纳 {coverage['model']} 条",
    )


def route(s, project=True):
    if s["table_mode"]:
        return engine.supervisor(s)
    b = dict(s["budget"])
    plan = s["slot_plan"]
    query = inquiry.repair_query(plan, s["coverage"])
    settings = s["settings"]
    if (
        query
        and settings["adaptive"]
        and b["retries"] == 0
        and b["tokens"] <= 6800
        and b["calls"] + (len(s["papers"]) if project else 1) + 12 <= b["max_calls"]
    ):
        b["retries"] += 1
        # Externally submitted queries only use the user's own topic and its search terms.
        if settings["online"]:
            query = intent_query(s)
        return dict(route="retrieval", query_gap=query, budget=b, detail="仅补未覆盖项 · " + query[:180])
    return dict(route="visualization", detail="停止 · 保留未解决项" if query else "停止 · 无待补检索项")


def intent_query(s):
    from .intent import gap_query

    return gap_query(s["topic"], s["papers"], s.get("attempted", [])) or s["topic"][:180]


def finish(s, online):
    result = engine.visualize(s) if online else dict(detail="完成")
    if s["table_mode"]:
        return result
    note = inquiry.explain(s["slot_plan"], s["insights"], s["coverage"])
    if online:
        result["synthesis"] = (note + " " + result["synthesis"]).strip()
    if len(s["rounds"]) > 1:
        a, b = s["rounds"]
        old = {t["digest"] for t in a["claims"]}
        new = sum(t["digest"] not in old and t["status"] == "supported" for t in b["claims"])
        result["detail"] += (
            f" · 补检覆盖 {a['covered']} → {b['covered']} · 新增或更新 {new} 条 · 额外 {b['tokens'] - a['tokens']} tokens"
        )
    return result


def workflow(saver=None, index=None, *, pool=None, events=None):
    graph = StateGraph(State)
    online = pool is None

    def add(name, fn):
        def run(s):
            start = perf_counter()
            if s["budget"]["elapsed"] > 480:
                raise TimeoutError("研究超过 480 秒")
            result = fn(s)
            b = dict(result.get("budget", s["budget"]))
            elapsed = perf_counter() - start
            b["elapsed"] += elapsed
            if b["calls"] > b["max_calls"] or b["tokens"] > b["max_tokens"]:
                raise RuntimeError("超出本轮预算")
            if events is not None:
                events.append(
                    dict(
                        node=name,
                        ms=round(elapsed * 1000, 3),
                        tokens=b["tokens"] - s["budget"]["tokens"],
                        detail=result["detail"],
                    )
                )
            return result | {"budget": b}

        graph.add_node(name, run)

    add("planner", planner)
    add("retrieval", engine.retrieval)
    add("evidence_agent", lambda s: evidence(s, index, pool))
    add("analysis_agent", lambda s: analyze(s, online))
    add("writing", lambda s: write(s, online))
    add("verification", lambda s: check(s, online))
    add("supervisor", lambda s: route(s, project=online))
    add("visualization", lambda s: finish(s, online))
    path = [
        START,
        "planner",
        "retrieval",
        "evidence_agent",
        "analysis_agent",
        "writing",
        "verification",
        "supervisor",
    ]
    for a, b in zip(path, path[1:]):
        graph.add_edge(a, b)
    graph.add_conditional_edges("supervisor", lambda s: s["route"], ["retrieval", "visualization"])
    graph.add_edge("visualization", END)
    return graph.compile(checkpointer=saver)
