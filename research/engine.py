"""Typed LangGraph workflow. Only the planner sees a generative model by default."""

from __future__ import annotations

import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph

from . import checks, ranking, reading, intent, measures, synthesis
from .documents import MAX_PAPERS, abstract_cards, ingest, key


class Budget(TypedDict):
    calls: int
    max_calls: int
    tokens: int
    max_tokens: int
    retries: int
    elapsed: float


class Claim(TypedDict):
    id: str
    text: str
    evidence_ids: list[str]
    status: str
    reason: str
    version: int
    paper_id: str
    facet: str


class State(TypedDict, total=False):
    id: str
    run_id: str
    topic: str
    settings: dict
    method: str
    plan: list[str]
    queries: list[str]
    attempted: list[str]
    papers: list[dict]
    evidence: list[dict]
    claims: list[Claim]
    sections: list[dict]
    charts: list[dict]
    comparison: list[dict]
    changed: list[str]
    affected: list[str]
    fingerprints: dict[str, str]
    analysis: dict
    budget: Budget
    warnings: list[str]
    synthesis: str
    feedback: list[str]
    route: str
    detail: str
    provider: str
    saved_plan: dict
    insights: list[dict]
    gaps: list[str]
    measurements: list[dict]
    objectives: dict
    query_gap: str


def initial(project, settings, method="full"):
    return State(
        insights=project.get("insights", []) if settings.get("generative") else [],
        gaps=[],
        measurements=[],
        query_gap="",
        saved_plan=project.get("saved_plan", {}),
        id=project.get("id", "eval"),
        run_id=project.get("run_id", uuid4().hex),
        topic=project["topic"],
        papers=project["papers"],
        settings=settings,
        method=method,
        **{k: project.get(k, []) for k in ("evidence", "claims", "sections", "charts")},
        fingerprints=project.get("fingerprints", {}),
        warnings=[],
        feedback=[],
        attempted=[],
        budget=Budget(
            calls=0,
            max_calls=64,
            tokens=0,
            max_tokens=12288 if settings.get("generative") else 2048,
            retries=0,
            elapsed=0.0,
        ),
    )


def section_id(pid):
    return key("section", pid)


def grouped(rows):
    by = defaultdict(list)
    for row in rows:
        by[row["paper_id"]].append(row)
    return by


def plan(s):
    topic = s["topic"]
    spec = intent.objective(topic) if s["settings"].get("generative") else {}
    names = [x.strip() for x in re.split(r"\s+(?:vs\.?|versus|and)\s+|[;；]", topic, flags=re.I) if x.strip()]
    rewritten = " ".join(
        dict.fromkeys(w for w in re.findall(r"[\w-]+", topic) if w.lower() not in checks.STOP)
    )[:200]
    queries = [topic] + ([rewritten] if rewritten and rewritten != topic else [])
    budget = dict(s["budget"])
    provider = "deterministic"
    saved = {}
    if s["settings"].get("model"):
        from .provider import identity, propose

        saved = s.get("saved_plan", {})
        if (
            not s["settings"].get("full")
            and saved.get("topic") == topic
            and saved.get("identity") == identity()
        ):
            return dict(
                objectives=spec,
                queries=saved["queries"],
                plan=saved["plan"],
                provider=saved["provider"],
                budget=budget,
                detail="沿用同一主题和模型的已核验检索计划",
            )
        result, used, provider = propose(topic)
        budget["tokens"] += used
        budget["calls"] += 1
        queries = result.queries
        names = result.facets
    plan_items = ["检索 · " + x for x in (names[:3] if len(names) > 1 else queries[:1])]
    if spec:
        plan_items.extend("核对 · " + f for f in spec["facets"])
    plan_items += ["对齐方法、数据集、结果与局限", "检查逐条引文、冲突及证据缺口"]
    if s["settings"].get("model"):
        saved = dict(plan=plan_items, queries=queries, topic=topic, provider=provider, identity=identity())
    return dict(
        objectives=spec,
        plan=plan_items,
        queries=queries,
        provider=provider,
        budget=budget,
        saved_plan=saved,
        detail=f"{provider} · {len(plan_items)} 项 · {s['settings']['ranker']}",
    )


def retrieval(s):
    if not s["settings"].get("online"):
        return dict(detail=f"仅使用项目内 {len(s['papers'])} 篇文献")
    from .literature import download, search

    papers = list(s["papers"])
    budget = dict(s["budget"])
    warnings = list(s["warnings"])
    attempted = list(s["attempted"])
    # Never build a public query from the text of an uploaded document.
    if s["settings"].get("generative") and papers and not budget["retries"] and s["settings"]["adaptive"]:
        return dict(detail="先核验已有来源，再对未解决的条件发起定向检索")
    queries = [q for q in s["queries"] if q not in attempted]
    if budget["retries"] and s.get("query_gap"):
        queries = [s["query_gap"]]
    elif s["settings"].get("generative") and not s["settings"].get("model"):
        entities = s.get("objectives", {}).get("entities", [])
        if entities:
            queries = entities + queries
    query = queries[0] if queries else s["topic"][:180] + " experimental results"
    if query in attempted or len(papers) >= MAX_PAPERS:
        return dict(detail="无新增检索式或项目容量已满")
    sources = tuple(s["settings"]["sources"])
    results = search(query[:500], limit=6, sources=sources)
    if not budget["retries"] and s["settings"].get("model") and len(queries) > 1:
        extra = search(queries[1], limit=4, sources=sources)
        attempted.append(queries[1])
        budget["calls"] += 1
        results["papers"] = results["papers"][:2] + extra["papers"] + results["papers"][2:]
        for field in ("calls", "cache_hits", "errors"):
            results[field] += extra[field]
    budget["calls"] += 1
    attempted.append(query)
    warnings.extend(results["errors"])
    existing = {p["id"] for p in papers}
    normalized = lambda title: re.sub(r"\W+", "", title.lower())
    titles = {normalized(p["title"]) for p in papers}
    fresh = []
    pool = results["papers"]
    if s.get("query_gap"):
        exact = [r for r in pool if query.lower() in r["title"].lower()]
        if exact:
            pool = exact
    for raw in sorted(pool, key=lambda p: (not p["pdf_available"], not p["abstract"])):
        pid = key(raw["id"])
        title = normalized(raw["title"])
        if pid in existing or title in titles:
            continue
        existing.add(pid)
        titles.add(title)
        fresh.append(raw | dict(id=pid, external_id=raw["id"], has_pdf=False, version=1))
        if len(fresh) >= min(4, MAX_PAPERS - len(papers)):
            break
    downloadable = [p for p in fresh if p["pdf_available"]][:2]

    def get_pdf(p):
        try:
            return download(p).read_bytes()
        except Exception:
            return None

    hashes = {p.get("digest") for p in papers}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for p, data in zip(downloadable, pool.map(get_pdf, downloadable)):
            budget["calls"] += 1
            if data:
                try:
                    p.update(ingest(s["id"], data, "source.pdf", p))
                    if p["digest"] in hashes:
                        fresh.remove(p)
                    hashes.add(p["digest"])
                    continue
                except Exception:
                    pass
            warnings.append(f"{p['title'][:72]} · 全文不可用，保留{p['access']}")
    if not fresh:
        warnings.append("没有检索到新文献，可调整研究范围或导入 PDF")
    return dict(
        papers=papers + fresh,
        budget=budget,
        warnings=warnings,
        attempted=attempted,
        detail=f"MCP literature_search · {query} · {results['calls']} 请求 · {results['cache_hits']} 缓存 · {len(fresh)} 新文献 · {len(downloadable)} 次 open_pdf",
    )


def evidence(s, index):
    opts = s["settings"]
    budget = dict(s["budget"])
    simple = s["method"] in ("single", "original")
    fingerprints = {}
    changed = []
    candidates = []
    previous = grouped(s["evidence"])
    for p in s["papers"]:
        pid = p["id"]
        fingerprint = key(
            s["topic"],
            pid,
            p["version"],
            opts.get("model"),
            opts.get("generative", False),
            s.get("queries"),
            p.get("digest") or p.get("abstract", ""),
            opts["ranker"],
            opts["adaptive"],
            s["method"],
        )
        fingerprints[pid] = fingerprint
        if budget["retries"]:
            dirty = pid in s["feedback"] or pid not in s["fingerprints"]
            if s.get("gaps") and not any(a["id"] not in s["fingerprints"] for a in s["papers"]):
                dirty = True
        else:
            dirty = (
                opts.get("full")
                or s["fingerprints"].get(pid) != fingerprint
                or opts.get("section") == section_id(pid)
            )
        if not dirty:
            candidates.extend(previous[pid])
            continue
        changed.append(pid)
        blocks = p.get("blocks") or abstract_cards(p)
        if not blocks:
            continue
        budget["calls"] += 1
        query = intent.searchable(s["topic"]) if opts.get("generative") else s["topic"]
        if opts.get("model") and s.get("queries"):
            query = " ".join(s["queries"])[:512]
        if budget["retries"]:
            query = (
                s.get("query_gap") or (s["queries"][1] if len(s["queries"]) > 1 else query)
            ) + " results measurements"
        ranked = ranking.rank(query, blocks, opts["ranker"], index)
        k = (4 if budget["retries"] else 2) if not p.get("has_pdf") else (16 if budget["retries"] else 8)
        chosen = (
            reading.passages(s["topic"], ranked, k)
            if p.get("has_pdf")
            else ranking.choose(s["topic"], ranked, k, simple)
        )
        if p.get("has_pdf"):
            from .tables import chartable

            table = next((b for b in blocks if chartable(b)), None)
            if table is None:
                table = next((b for b in blocks if b.get("aligned")), None)
            if table and not any(x["id"] == table["id"] for x in chosen):
                chosen = chosen[: k - 1] + [table]
        if opts.get("generative") and p.get("has_pdf"):
            extras = measures.table_cards(s["topic"], blocks)
            intro = next(
                (
                    b
                    for b in blocks
                    if b["kind"] == "text"
                    and b["page"] == 1
                    and re.search(r"\b(?:we|our)\b", b["text"], re.I)
                    and synthesis.extract(p["title"], b, True)
                ),
                None,
            )
            if intro:
                extras.append(intro)
            chosen = list({e["id"]: e for e in extras + chosen}.values())
        candidates.extend(chosen)
    return dict(
        evidence=candidates,
        affected=changed,
        fingerprints=fingerprints,
        budget=budget,
        detail=f"{opts['ranker']} · {len(candidates)} 条 · {len(changed)} 篇重排 · {len(s['papers']) - len(changed)} 篇复用",
    )


def analysis(s):
    pool = grouped(s["evidence"])
    conflicts = checks.contradictions(s["evidence"])
    simple = s["method"] in ("single", "original")
    picks = {}
    for pid in s["affected"]:
        picks[pid] = [e["id"] for e in ranking.analyze(s["topic"], pool[pid], simple)]
    quotes = {
        p["id"]: reading.select_quotes(s["topic"], pool[p["id"]])
        for p in s["papers"]
        if p.get("has_pdf") and p["id"] in s["affected"]
    }
    matrix = checks.table(s["papers"], pool)
    missing = {k: sum(not r[k] for r in matrix) for k in checks.FACETS}
    gaps = [
        pid
        for pid in s["affected"]
        if not pool[pid]
        or (checks.MEASURE.search(s["topic"]) and not any(checks.numeric(e["text"]) for e in pool[pid]))
    ]
    result = dict(picks=picks, quotes=quotes, conflicts=sorted(conflicts), missing=missing)
    if s["settings"].get("generative"):
        result["synthesis_plan"] = synthesis.analyze(s)
    return dict(
        analysis=result,
        comparison=matrix,
        feedback=gaps,
        detail=f"逐篇比对 5 个维度 · {len(conflicts)} 条潜在冲突 · {sum(missing.values())} 个维度缺少引文",
    )


def writing(s):
    old = {row["id"]: row for row in s["sections"]}
    previous = grouped(s["claims"])
    lookup = {e["id"]: e for e in s["evidence"]}
    sections, claims = [], []
    for p in s["papers"]:
        pid = p["id"]
        sid = section_id(pid)
        if pid not in s["affected"] and sid in old:
            sections.append(old[sid])
            claims.extend(previous[pid])
            continue
        rev = old.get(sid, {}).get("version", 0) + 1
        ids = []
        selected = s["analysis"]["quotes"].get(pid)
        if selected is None:
            selected = [
                dict(eid=eid, text=lookup[eid]["text"], facet="摘要") for eid in s["analysis"]["picks"][pid]
            ]
        for i, quote in enumerate(selected or [{}]):
            eid = quote.get("eid")
            cid = key(sid, quote.get("facet", i) if p.get("has_pdf") else i)
            ids.append(cid)
            claims.append(
                Claim(
                    id=cid,
                    paper_id=pid,
                    version=rev,
                    evidence_ids=[eid] if eid else [],
                    facet=quote.get("facet", ""),
                    text=quote["text"] if eid else "证据不足，当前来源没有可核对的引文。",
                    status="unchecked" if eid else "insufficient",
                    reason="待核验" if eid else "仅元数据或无可用段落",
                )
            )
        sections.append(dict(id=sid, title=p["title"], claim_ids=ids, version=rev))
    extra = synthesis.compose(s) if s["settings"].get("generative") else {}
    detail = extra.pop("detail", "")
    return dict(
        **extra,
        claims=claims,
        sections=sections,
        detail=detail or f"从原文生成 {len(s['affected'])} 节 · 总计 {len(claims)} 条陈述",
    )


def verify(s):
    lookup = {e["id"]: e for e in s["evidence"]}
    feedback = set()
    conflicts = set(s["analysis"]["conflicts"])
    claims = []
    for item in s["claims"]:
        c = item.copy()
        ids = c["evidence_ids"]
        if not ids:
            feedback.add(c["paper_id"])
        elif conflicts.intersection(ids) or c["paper_id"] in s["affected"] or c["status"] == "conflict":
            status, reason = checks.adjudicate(s["topic"], c["text"], ids, lookup, conflicts)
            c.update(status=status, reason=reason)
            if status != "supported":
                feedback.add(c["paper_id"])
        claims.append(c)
    if s["settings"].get("generative"):
        return dict(
            claims=claims, measurements=s["analysis"]["synthesis_plan"]["measurements"], **synthesis.verify(s)
        )
    return dict(
        claims=claims,
        feedback=sorted(feedback),
        detail=f"引用、数量与条件 · {len(feedback)} 篇存在缺口或冲突",
    )


def supervisor(s):
    budget = dict(s["budget"])
    options = s["settings"]
    missing = bool(s.get("gaps")) or bool(s["feedback"]) or (options["online"] and len(s["papers"]) < 2)
    retry = (
        missing
        and options["adaptive"]
        and budget["retries"] < 1
        and budget["calls"] + len(s["papers"]) + 7 <= budget["max_calls"]
    )
    if retry:
        budget["retries"] += 1
    route = "retrieval" if retry else "visualization"
    targeted = (
        intent.gap_query(s["topic"], s["papers"], s.get("attempted", []))
        if retry and options.get("generative")
        else ""
    )
    return dict(
        query_gap=targeted,
        route=route,
        budget=budget,
        detail=("补证 · " + " / ".join(s.get("gaps", []))[:180] + " · 查询 " + targeted)
        if targeted
        else "改写查询并扩大缺证文献的候选范围"
        if retry
        else "结束检索，保留未解决的核验状态",
    )


def summarize(s):
    claims = s["claims"]
    n = sum(c["status"] == "supported" for c in claims)
    m = len(s["papers"])
    if not m:
        return "当前没有可用文献。请导入 PDF，或启用公开检索。"
    counts = {k: sum(bool(r[k]) for r in s["comparison"]) for k in checks.FACETS}
    scope = f"共 {m} 篇，{n}/{len(claims)} 条陈述通过原文核验。"
    if not n:
        return scope + "证据不足，不能据此回答研究问题。"
    return (
        scope
        + reading.comparison_text(s["papers"], claims)
        + f"方法、数据集、结果与局限的候选引文分别覆盖 {counts['method']}、{counts['dataset']}、"
        f"{counts['result']}、{counts['limitation']} 篇。未确认各篇使用相同实验条件，不能直接比较数值高低。"
    )


def visualize(s):
    charts = checks.figures(s["papers"], s["evidence"], s["claims"], s["charts"])
    if s["settings"].get("generative"):
        charts = list(measures.charts(s.get("insights", []))) + charts
    detail = "已生成来源覆盖统计" if charts else "可比较的已核验来源不足，不生成图表"
    return dict(charts=charts, synthesis=summarize(s), detail=detail)


def workflow(saver=None, index=None):
    graph = StateGraph(State)

    def add(name, fn):
        def run(state: State):
            start = time.perf_counter()
            if state["budget"]["elapsed"] > 480:
                raise TimeoutError("本轮任务超过 480 秒")
            out = fn(state)
            budget = dict(out.get("budget", state["budget"]))
            budget["elapsed"] += time.perf_counter() - start
            if budget["tokens"] > budget["max_tokens"] or budget["calls"] > budget["max_calls"]:
                raise RuntimeError("研究预算已用尽")
            return out | dict(budget=budget)

        graph.add_node(name, run)

    add("planner", plan)
    add("retrieval", retrieval)
    add("evidence_agent", lambda s: evidence(s, index))
    add("analysis_agent", analysis)
    add("writing", writing)
    add("verification", verify)
    add("supervisor", supervisor)
    add("visualization", visualize)
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "retrieval")
    graph.add_edge("retrieval", "evidence_agent")
    graph.add_edge("evidence_agent", "analysis_agent")
    graph.add_edge("analysis_agent", "writing")
    graph.add_conditional_edges(
        "writing",
        lambda s: (
            "visualization"
            if s["method"] in ("original", "single", "fixed")
            else "supervisor"
            if s["method"] == "no_verify"
            else "verification"
        ),
    )
    graph.add_edge("verification", "supervisor")
    graph.add_conditional_edges("supervisor", lambda s: s["route"])
    graph.add_edge("visualization", END)
    return graph.compile(checkpointer=saver)


def evaluate_task(topic, papers, method, previous=None):
    if method not in {"original", "single", "fixed", "full", "no_rank", "no_adaptive", "no_verify"}:
        raise ValueError(method)
    data = (previous or {}) | dict(
        topic=topic, papers=[dict(version=1, access="abstract") | p for p in papers]
    )
    settings = dict(
        online=False,
        adaptive=method in ("full", "no_rank", "no_verify"),
        ranker="bm25" if method in ("single", "no_rank") else "paperrank",
    )
    state = initial(data, settings, method)
    result = workflow().invoke(state)
    prior = {sec["id"]: sec for sec in data.get("sections", [])}
    result["changed"] = [sec["id"] for sec in result["sections"] if sec != prior.get(sec["id"])]
    return result
