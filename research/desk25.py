"""Versioned local 2.5 workflow. Historic threads keep their original executor."""

import os
import subprocess
from time import perf_counter

from . import (
    compose25,
    engine,
    inquiry,
    live_sources,
    matrix_graph,
    project_matrix,
    quality,
    ranking,
    reading25,
    referee25,
    slots,
)
from . import strong_project as v24
from . import strong_runtime as rt
from .strong_answer import parse
from .strong_project import initial as initial
from .strong_verify import with_gaps

MODES = {
    "core": "联合阅读",
    "classic": "同源定向修订",
    "edit": "正文扩展与定向修订",
    "anchor": "原句索引与综合",
    "pages": "正文扩展与原句索引",
    "layer": "分篇提取与跨篇合并",
}


def policy_name():
    mode = os.getenv("PAPERLENS_READING") or compose25.POLICY
    if mode not in MODES:
        raise ValueError("Invalid PAPERLENS_READING")
    return mode


def coverage(aspects, rows):
    """An overlap index for navigation. It never certifies completeness."""
    useful = [(r["id"], slots.terms(r["text"])) for r in rows if r["status"] == "supported"]
    output = []
    for aspect in aspects:
        terms = slots.terms(aspect)
        hits = [cid for cid, words in useful if len(terms & words) >= min(2, max(1, len(terms)))]
        output.append(dict(aspect=aspect, claim_ids=hits, state="linked" if hits else "open"))
    return output


def validate(plan, items, evidence, papers):
    revised = [
        {
            k: v
            for k, v in r.items()
            if k
            not in (
                "ambiguous_source",
                "editor",
                "first_verdict",
                "recheck",
                "contradiction",
                "term_overlap",
                "local_nli",
                "cell_match",
                "local_contradiction",
            )
        }
        for r in items
    ]
    return live_sources.guard(referee25.verify(revised, evidence, papers, extract=False), papers)


def write(s):
    if s["table_mode"] or not s["shortlist"] or not rt.capability()["available"]:
        return v24.write(s)
    started = perf_counter()
    budget = dict(s["budget"])

    def fallback(reason, stages):
        alt = matrix_graph.write(s, True)
        actual = (
            s["local_name"]
            if any(x["origin"] == "model" and x.get("changed") for x in alt.get("insights", []))
            else "原文与表格"
        )
        b = alt["budget"]
        for stage in stages:
            b["calls"] += 1
            b["tokens"] += stage["input"] + stage["output"]
            b["completion_tokens"] = b.get("completion_tokens", 0) + stage["output"]
        return alt | dict(
            strong=dict(
                status="fallback",
                model=actual,
                info=reason,
                stages=stages,
                seconds=round(perf_counter() - started, 2),
            ),
            provider=actual,
            detail=reason + " · " + alt["detail"],
            warnings=alt.get("warnings", s["warnings"]) + [reason],
        )

    if (
        budget["calls"] + compose25.MAX_CALLS > budget["max_calls"]
        or budget["tokens"] + compose25.TOTAL > budget["max_tokens"]
    ):
        return fallback("增强模式预算不足，回退 2.3", [])
    policy = s["settings"].get("reading", compose25.POLICY)
    if policy not in MODES:
        raise ValueError("Invalid saved reading policy")
    added = live_sources.added_cards(s)
    pool = [b for p in s["papers"] for b in p.get("blocks", [])]
    ev = reading25.allocate(s["slot_plan"], added or s["shortlist"], pool, policy)
    retained = v24.retain(s)
    stages = []
    try:
        with ranking.gpu:
            rt.release()
            with rt.server() as client:
                report = compose25.compose(
                    client, s["slot_plan"], s["papers"], ev, policy, retained, stages=stages
                )
        cards = report["evidence"]
        new, gaps, invalid = parse(report["raw"], cards, s["papers"], s["slot_plan"])
    except (
        OSError,
        RuntimeError,
        ValueError,
        MemoryError,
        KeyError,
        IndexError,
        subprocess.SubprocessError,
    ) as exc:
        return fallback("增强写作失败，回退 2.3 · " + type(exc).__name__, stages)
    if not new and not gaps:
        return fallback("未收到完整且有来源的回答，回退 2.3", stages)
    usage = report["usage"]
    budget["calls"] += usage["calls"]
    budget["tokens"] += usage["input"] + usage["output"]
    budget["completion_tokens"] = budget.get("completion_tokens", 0) + usage["output"]
    catalog = list(dict.fromkeys(e["paper_id"] for e in added))
    indexed = {e["id"]: e for e in s["evidence"]}
    for e in cards:
        indexed.setdefault(e["id"], e)
    items = with_gaps(s["topic"], v24.merge(retained, new), gaps)
    notes = s["warnings"] + report["warnings"]
    info = f"{MODES[policy]} · 输入 {usage['input']} · 输出 {usage['output']} tokens · 读取 {len(cards)} 段 · 保留 {len(retained)} 条 · 新写 {len(new)} 条"
    if catalog:
        info += f" · 增量取证 {len(catalog)} 篇"
        if missing := set(catalog) - {pid for row in new for pid in row["dependencies"]}:
            notes.append(f"新增资料中有 {len(missing)} 篇未形成可定位陈述，可调整问题或全量重跑。")
    if invalid:
        notes.append(f"{len(invalid)} 行未能明确定位，已排除")
    if any(r["id"] not in usage["decisions"] for r in new):
        notes.append("部分陈述无复读票，需查看独立核验结果")
    base = engine.writing(quality.as_extract(s))
    strong = dict(
        model=rt.MODEL,
        status="ready",
        policy=policy,
        info=info,
        seconds=round(perf_counter() - started, 2),
        usage=usage,
        stages=stages,
        aspects=report["aspects"],
        added_sources=catalog,
    )
    return base | dict(
        insights=items,
        evidence=list(indexed.values()),
        budget=budget,
        provider=rt.MODEL,
        warnings=notes,
        strong=strong,
        detail=rt.MODEL + " · " + info,
    )


def check(s):
    if s["strong"]["status"] != "ready":
        return project_matrix.check(s)
    base = engine.verify(quality.as_extract(s))
    plan = s["slot_plan"]
    strong = s["strong"]
    checked = referee25.verify(s["insights"], s["evidence"], s["papers"], strong["usage"]["decisions"])
    rows = live_sources.guard(checked, s["papers"], s["shortlist"])
    index = coverage(strong["aspects"], rows)
    summary = inquiry.report(plan, rows, s["papers"], [])
    detail = f"逐项核查出处与条件 · 可用 {summary['supported']}/{len(rows)} 条 · 涉及 {summary['sources']} 篇"
    warnings = list(s["warnings"])
    if not summary["supported"] and any(r["origin"] != "gap" for r in rows):
        warnings.append("没有陈述通过核验。请展开待核验项检查原文、条件与复读结果。")
    return base | dict(
        insights=rows,
        measurements=[],
        coverage=summary,
        strong=strong | dict(coverage=index),
        alerts=project_matrix.assess(plan, rows),
        feedback=[],
        warnings=warnings,
        rounds=s["rounds"] + [inquiry.snapshot(plan, rows, summary, s["budget"])],
        gaps=[r["reason"] for r in rows if r["status"] != "supported"],
        detail=detail,
    )


def workflow(saver=None, index=None):
    return project_matrix.workflow(
        saver,
        index,
        state=v24.State,
        overrides={"writing": write, "verification": check, "visualization": v24.finish},
    )
