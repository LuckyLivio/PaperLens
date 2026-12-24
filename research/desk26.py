"""The eight checkpoint boundaries for local, source-grounded research in 2.6."""

from __future__ import annotations

from time import perf_counter

from . import (
    checks,
    engine,
    inquiry,
    matrix_graph,
    project_matrix,
    quality,
    strong_project,
)
from .accuracy import (
    claims,
    completeness,
    context,
    pipeline,
    reader,
    report,
    requests,
    verify,
)
from .accuracy.policy import (
    BANDS,
    MATRIX,
    MODERN,
    PAIRED,
    PREMISE,
    PROGRAM_V3,
    PROGRAM_V4,
    QUOTED,
    RECHECK,
    SCOPED,
    TARGETED,
    WITH_PARENTS,
    selected,
)
from .documents import key


class State(strong_project.State, total=False):
    accuracy26: dict
    audit26: dict
    reuse26: bool
    stages26: list[dict]
    seconds26: float
    kept26: list[dict]


def initial(project, settings):
    policy = selected(settings)
    state = matrix_graph.initial(
        project, settings | {"profile26": policy.payload()}, "accuracy"
    )
    state["budget"].update(max_tokens=policy.context * 24, max_calls=72)
    state.update(
        accuracy26=project.get("accuracy26", {}), stages26=[], seconds26=0.0, audit26={}
    )
    return state


def identity(s, policy, p):
    options = s["settings"]
    return key(
        "local-26",
        s["topic"],
        p["id"],
        p["version"],
        p["title"],
        p.get("digest") or p.get("abstract", ""),
        p.get("parser", {}).get("version") if isinstance(p.get("parser"), dict) else "",
        options["model"],
        options["adaptive"],
        tuple(policy.payload().items()),
    )


def scope(s, policy):
    fingerprints = {p["id"]: identity(s, policy, p) for p in s["papers"]}
    opts = s["settings"]
    affected = [
        pid
        for pid, f in fingerprints.items()
        if opts.get("full")
        or s["fingerprints"].get(pid) != f
        or opts.get("section") == engine.section_id(pid)
    ]
    previous = s.get("accuracy26") or {}
    unchanged = (
        bool(fingerprints)
        and not affected
        and fingerprints == s["fingerprints"]
        and previous.get("order") == list(fingerprints)
        and previous.get("complete") is True
        and previous.get("profile") == policy.payload()
        and bool(s["insights"])
        and not opts.get("reset_composer")
    )
    if unchanged:
        lookup = {e["id"]: e for e in s["evidence"]}
        unchanged = all(
            i["status"] != "supported" or claims.intact(i, lookup, s["papers"])
            for i in s["insights"]
        )
    return fingerprints, affected, unchanged


def evidence(s):
    start = perf_counter()
    policy = selected(s["settings"])
    papers = s["papers"]
    topic = s["topic"]
    fingerprints, affected, reuse = scope(s, policy)
    old = s.get("accuracy26") or {}
    if reuse:
        spec = report.attach(topic, old["plan"], s["slot_plan"])
        return {
            "reuse26": True,
            "affected": [],
            "slot_plan": spec,
            "missing": [],
            "shortlist": [],
            "warnings": s["warnings"] + old.get("limitations", []),
            "plan": ["核对 · " + d["query"] for d in spec["slots"]],
            "detail": "问题、文献版本和推理配置均未变，沿用原文定位和逐项核查结果",
        }
    by_paper, notes = pipeline.corpus(s["id"], papers, policy)
    if any(by_paper.values()):
        plan, stages, issues = pipeline.prepare(topic, papers, policy)
        if policy.revision == BANDS and plan.get("kind") == "measurement":
            by_paper, notes = pipeline.corpus(s["id"], papers, policy, read_tables=True)
        notes += issues
    else:
        plan, stages = requests.automatic(topic, papers), []
        notes.append("没有可用于逐项取证的论文正文或摘要。")
    shortlist, trace = pipeline.rank(plan, papers, by_paper, policy)
    spec = report.attach(topic, plan, s["slot_plan"])
    # Keep evidence required by the still-visible, unchanged per-paper sections.
    previous = {
        i["id"]: i
        for i in s["evidence"]
        if i["paper_id"] in fingerprints
        and i.get("version", 1)
        == next(p.get("version", 1) for p in papers if p["id"] == i["paper_id"])
    }
    retained = pipeline.carry(
        s["insights"], topic, affected, papers, previous, full=s["settings"].get("full")
    )
    old_ids = {
        eid
        for c in s["claims"]
        if c["paper_id"] not in affected
        for eid in c["evidence_ids"]
    }
    old_ids.update(eid for i in retained for eid in i["evidence_ids"])
    lookup = {eid: e for eid, e in previous.items() if eid in old_ids}
    lookup.update({e["id"]: e for e in shortlist})
    trace["selected"] = [e["id"] for e in shortlist]
    ranker = {
        "rank26": "PaperRank 2.6",
        "v2b": "PaperRank V2-B",
        "bm25": "BM25",
        "dense": "Dense",
    }[policy.ranker]
    detail = f"{ranker} · {len(papers)} 篇 · {trace['candidates']} 段 · 选入 {len(shortlist)} 段 · {len(affected)} 篇需更新"
    return {
        "reuse26": False,
        "table_mode": False,
        "shortlist": shortlist,
        "evidence": list(lookup.values()),
        "kept26": retained,
        "affected": affected,
        "fingerprints": fingerprints,
        "missing": [],
        "plan": ["核对 · " + d["query"] for d in spec["slots"]]
        + ["复核来源、行列、单位和实验条件"],
        "stages26": s["stages26"] + stages,
        "seconds26": s["seconds26"] + perf_counter() - start,
        "slot_plan": spec,
        "warnings": s["warnings"] + notes,
        "audit26": {"rank": trace, "plan": plan},
        "budget": pipeline.charge(
            s["budget"],
            stages,
            int(bool(shortlist)) + int(bool(trace["versions"].get("cross"))),
        ),
        "provider": policy.model if stages else ranker,
        "detail": detail,
    }


def analyze(s):
    # The original project chapters and their review remain separate from the synthesis.
    base = engine.analysis(quality.as_extract(s))
    return base | {
        "detail": base["detail"]
        + f" · 当前问题含 {len(s['slot_plan']['slots'])} 个检查项"
    }


def write(s):
    started = perf_counter()
    policy = selected(s["settings"])
    base = engine.writing(quality.as_extract(s))
    if s["reuse26"]:
        return base | {
            "insights": [i | {"changed": False} for i in s["insights"]],
            "provider": "本地复用",
            "detail": "沿用同一问题的已核验版本，不重复推理",
        }
    if not s["shortlist"]:
        return base | {
            "insights": [],
            "detail": "没有可读取的材料，未生成回答。",
            "provider": "未调用",
        }
    plan = s["slot_plan"]["requirements"]
    if policy.revision == BANDS and plan.get("kind") == "measurement":
        groups, _ = pipeline.corpus(s["id"], s["papers"], policy, read_tables=True)
    else:
        groups, _ = pipeline.corpus(s["id"], s["papers"], policy)
    all_rows = [e for group in groups.values() for e in group]
    stages = []
    kept = s["kept26"]
    with pipeline.local(policy, stages) as client:
        ctx, numbers, draft = pipeline.generate(
            client,
            s["topic"],
            s["papers"],
            all_rows,
            s["shortlist"],
            plan,
            policy,
            retained=[i for i in kept if i["status"] == "supported"],
        )
    lookup = {x["id"]: x for x in s["evidence"]}
    for row in ctx.cards + numbers["evidence"] + draft.get("initial_cards", []):
        lookup.setdefault(row["id"], row)
    if policy.revision in WITH_PARENTS:
        lookup.update({e["id"]: e for e in ctx.cards})
    notes = list(s["warnings"]) + numbers["issues"]
    if draft["invalid"]:
        notes.append(f"有 {len(draft['invalid'])} 项未能安全地绑定到原文，已排除。")
    payload = numbers["insights"] + draft["drafts"] + draft["gaps"]
    if not payload and not kept:
        notes.append("阅读器未给出可用的有据陈述或明确缺口。")
    debug = s["audit26"] | {
        "context": [e["id"] for e in ctx.cards],
        **draft.get("audit40", {}),
        "numbers": {
            k: v for k, v in numbers.items() if k not in ("evidence", "insights")
        },
        "draft": draft["raw"],
        "invalid": draft["invalid"],
    }
    return base | {
        "evidence": list(lookup.values()),
        "insights": payload,
        "stages26": s["stages26"] + stages,
        "seconds26": s["seconds26"] + perf_counter() - started,
        "audit26": debug,
        "warnings": notes,
        "provider": policy.model,
        "budget": pipeline.charge(s["budget"], stages),
        "detail": f"读取 {len(ctx.cards)} 段 · 新增 {len(draft['drafts'])} 个待核验断言 · 定位 {numbers['readings']} 个数值 · 复算 {numbers['computed']} 项",
    }


def resolved_supplement_gaps(items, facets, audit):
    """Follow one source rebinding and one verified edit back to the supplement."""
    rebound = {r["before"]: r["after"] for r in audit.get("scope_repairs", [])}
    supplements = {rebound.get(cid, cid) for cid in audit["supplement_added"]}
    covered = {}
    for item in items:
        if (
            item["origin"] == "model"
            and item["status"] == "supported"
            and item.get("repaired_from", item["id"]) in supplements
        ):
            for d in item["dimension_ids"]:
                covered.setdefault(d, set()).update(item["dependencies"])
    accepted = {
        f["id"]
        for f in facets
        if f["id"] in covered and set(f["papers"]) <= covered[f["id"]]
    }
    return {
        i["id"]
        for i in items
        if i["origin"] == "gap"
        and i["dimension_ids"]
        and set(i["dimension_ids"]) <= accepted
    }


def publication(s, items, budget, stages, elapsed, notes, audit):
    policy = selected(s["settings"])
    ordinary = report.checked(items, s["evidence"], s["papers"])
    if policy.revision in WITH_PARENTS and audit.get("supplement_added"):
        resolved = resolved_supplement_gaps(
            ordinary, s["slot_plan"]["requirements"]["facets"], audit
        )
        audit["resolved_gaps"] = sorted(resolved)
        ordinary = [i for i in ordinary if i["id"] not in resolved]
    linked, coverage = report.assemble(s["topic"], s["slot_plan"], ordinary)
    missing = [r["reason"] for r in linked if r["status"] != "supported"]
    if policy.revision == "accuracy-31e":
        ledger = audit.get("completeness", {})
        gaps = report.answer_gaps(s["topic"], ledger)
        missing.extend(gaps)
        coverage = coverage | {
            "answer_obligations": ledger.get("tasks", []),
            "answer_complete": bool(ledger.get("complete")),
        }
    else:
        ledger = None
    if not coverage["supported"] and any(r["origin"] != "gap" for r in linked):
        notes.append("没有陈述通过核验。请展开未通过项核对条件与原文。")
    usage = {
        "calls": len(stages),
        **{k: sum(r[k] for r in stages) for k in ("input", "output", "final_tokens")},
    }
    prefix = "复用上一版 · " if s["reuse26"] else ""
    info = (
        prefix
        + f"核验通过 {coverage['supported']} 条 · 引用 {coverage['sources']} 篇 · 输入 {usage['input']} · 输出 {usage['output']} tokens"
    )
    if not stages and not s["reuse26"]:
        info = "未调用阅读器 · 缺少可读取证据"
    nav = report.aspect_links(s["slot_plan"], linked)
    ready = bool(linked) or bool(stages)
    strong = {
        "model": policy.model if ready else "未调用",
        "status": "ready" if ready else "fallback",
        "policy": policy.revision,
        "seconds": round(elapsed, 3),
        "stages": stages,
        "usage": usage,
        "info": info,
        "aspects": [d["aspect"] for d in nav],
        "coverage": nav,
        "reused": s["reuse26"],
        "retained": sum(not r.get("changed", True) for r in linked),
    }
    memo = {
        "plan": s["slot_plan"]["requirements"],
        "profile": policy.payload(),
        "order": [p["id"] for p in s["papers"]],
        "complete": bool(ledger.get("complete"))
        if ledger is not None
        else bool(linked) and not audit.get("invalid"),
        "limitations": list(dict.fromkeys(notes)),
    }
    if ledger is not None:
        memo["obligations"] = ledger
    return {
        "insights": linked,
        "coverage": coverage,
        "gaps": list(dict.fromkeys(missing)),
        "budget": budget,
        "stages26": stages,
        "strong": strong,
        "feedback": [],
        "alerts": [],
        "measurements": [],
        "accuracy26": memo,
        "audit26": audit,
        "rounds": s["rounds"]
        + [inquiry.snapshot(s["slot_plan"], linked, coverage, budget)],
        "warnings": memo["limitations"],
        "detail": info,
    }


def check(s):
    started = perf_counter()
    base = engine.verify(quality.as_extract(s))
    audit = dict(s["audit26"])
    notes = list(s["warnings"])
    stages = []
    policy = selected(s["settings"])
    if not s["reuse26"] and s["shortlist"]:
        lookup = {e["id"]: e for e in s["evidence"]}
        ctx = context.Context(
            s["papers"], [lookup[eid] for eid in audit["context"]], audit["plan"]
        )
        prose = [i for i in s["insights"] if i["origin"] == "model"]
        if prose:
            with pipeline.local(policy, stages) as client:
                verdicts = pipeline.examine(client, ctx, prose, policy)
            audit["review"] = {k: v for k, v in verdicts.items() if k != "items"}
            notes.extend(verdicts["warnings"])
            prose = verdicts["items"]
            if policy.nli:
                try:
                    prose = pipeline.independent(
                        prose,
                        s["evidence"],
                        s["papers"],
                        precise=policy.revision in (TARGETED, RECHECK, SCOPED, PREMISE, QUOTED, PAIRED, BANDS),
                    )
                except (RuntimeError, ValueError, OSError, ImportError) as exc:
                    notes.append(
                        "独立语义模型不可用，保留逐项原文核验结果 · "
                        + type(exc).__name__
                    )
                    audit["nli_error"] = type(exc).__name__
                else:
                    if policy.revision in (SCOPED, QUOTED, PAIRED, BANDS):
                        if policy.revision in (QUOTED, PAIRED, BANDS):
                            from .accuracy.quote40 import retry
                        else:
                            from .accuracy.retake40 import retry

                        approved = {
                            it["id"] for it in verdicts["items"] if it["status"] == "supported"
                        }
                        prose, log = retry(prose, ctx, policy, stages, approved=approved)
                        if log:
                            audit["reread"] = log
        numeric = [
            i for i in s["insights"] if i["origin"] in ("extract", "calculation")
        ]
        gaps = [i for i in s["insights"] if i["origin"] == "gap"]
        items = strong_project.merge(s["kept26"], numeric + prose + gaps)
    else:
        items = s["insights"]
    if policy.revision in (MATRIX, *WITH_PARENTS):
        from .accuracy.citations40 import guard

        items, audit["citation_conflicts"] = guard(items, s["evidence"])
    if policy.revision == "accuracy-31e":
        items = [i for i in items if i.get("writer") != "completeness-31e"]
        items, rejected = verify.guard_entity_roles(items, s["evidence"])
        audit["entity_roles"] = rejected
        prior = s.get("accuracy26", {}).get("obligations", {}) if s["reuse26"] else {}
        proposal = prior.get("proposal", {})
        intent = audit.get("numbers", {}).get("intent") or prior.get("intent")
        reviews = list(prior.get("witnesses", []))
        if not s["reuse26"] and s["shortlist"]:
            try:
                with pipeline.local(policy, stages) as client:
                    draft_obligations = reader.obligations(client, s["topic"])
                    audit["obligation_draft"] = draft_obligations
                    proposal = reader.review_obligations(
                        client, s["topic"], draft_obligations
                    )
                    tasks, issues = completeness.grounded(s["topic"], proposal)
                    prelim = completeness.assess(
                        s["topic"],
                        tasks,
                        items,
                        s["evidence"],
                        s["papers"],
                        intent=intent,
                        issues=issues,
                    )
                    missing_tasks = [
                        t
                        for t in prelim["tasks"]
                        if t["status"] == "missing" and t["kind"] == "fact"
                    ][:6]
                    if missing_tasks:
                        patch = reader.supplement(
                            client, s["topic"], ctx, missing_tasks
                        )
                        review = pipeline.examine(client, ctx, patch["drafts"], policy)
                        eligible, rejected = verify.guard_entity_roles(
                            review["items"], s["evidence"]
                        )
                        audit["entity_roles"].extend(rejected)
                        audit["supplement"] = {
                            "invalid": patch["invalid"],
                            "review": review,
                        }
                    else:
                        eligible = []
                    for task in missing_tasks:
                        candidates = report.checked(
                            eligible + items, s["evidence"], s["papers"]
                        )
                        candidates = [
                            i for i in candidates if i["status"] == "supported"
                        ]
                        matched, witness = verify.check_obligation(
                            client, ctx, task, candidates
                        )
                        if matched:
                            reviews.append(
                                witness
                                | {
                                    "task_id": task["id"],
                                    "span": task["span"],
                                    "fingerprint": matched[0]["fingerprint"],
                                }
                            )
                            items = strong_project.merge(items, matched)
                    audit["obligation_witnesses"] = reviews
            except (TypeError, ValueError, RuntimeError) as exc:
                audit["obligation_error"] = str(exc)[:240]
        tasks, issues = completeness.grounded(s["topic"], proposal)
        if audit.get("obligation_error"):
            issues.append(audit["obligation_error"])
        ledger = completeness.assess(
            s["topic"],
            tasks,
            items,
            s["evidence"],
            s["papers"],
            intent=intent,
            issues=issues,
            semantic=lambda t, valid: completeness.witnesses_for(
                t, valid, s["evidence"], reviews
            ),
        )
        for conclusion in ledger.pop("conclusions"):
            if not any(i["id"] == conclusion["id"] for i in items):
                items.append(conclusion)
        audit["completeness"] = ledger | {
            "proposal": proposal,
            "intent": intent,
            "witnesses": reviews,
        }
    elapsed = s["seconds26"] + perf_counter() - started
    budget = pipeline.charge(s["budget"], stages)
    return base | publication(
        s, items, budget, s["stages26"] + stages, elapsed, notes, audit
    )


def route(s):
    if (
        s["settings"].get("online")
        and s["settings"].get("adaptive")
        and not s["budget"]["retries"]
        and not s["coverage"]["supported"]
        and s["papers"]
        and not s["attempted"]
    ):
        # Public search uses only the initial topic. Never send facets generated from the PDFs.
        return {
            "queries": [s["topic"]],
            "query_gap": "",
            "route": "retrieval",
            "budget": s["budget"] | {"retries": 1},
            "detail": "已启用联网补检，使用原问题检索公开资料",
        }
    return {
        "route": "visualization",
        "detail": f"有原文支持的检查项 {s['coverage']['covered']}/{s['coverage']['total']}，仍需核对是否答全",
    }


def finish(s):
    out = report.materialize(
        s["slot_plan"],
        s["papers"],
        s["insights"],
        s["evidence"],
        s["previous_matrix"],
        comparison_topic=s["topic"]
        if selected(s.get("settings", {})).revision in (PROGRAM_V3, PROGRAM_V4, *MODERN)
        else "",
        answer_gaps=report.answer_gaps(
            s["topic"], s.get("audit26", {}).get("completeness", {})
        )
        if selected(s.get("settings", {})).revision == "accuracy-31e"
        else (),
    )
    charts = list(report.charts(s["insights"]))
    charts.extend(checks.figures(s["papers"], s["evidence"], s["claims"], s["charts"]))
    return out | {
        "charts": charts,
        "detail": f"已保存 {len(out['matrix']['cells'])} 个矩阵单元和 {len(charts)} 张可追溯图表",
    }


def workflow(saver=None, index=None):
    return project_matrix.workflow(
        saver,
        index,
        state=State,
        overrides={
            "evidence_agent": evidence,
            "analysis_agent": analyze,
            "writing": write,
            "verification": check,
            "supervisor": route,
            "visualization": finish,
        },
    )
