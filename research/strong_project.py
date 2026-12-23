"""2.4 production graph. Scope changes keep only valid, independent source-local assertions."""

import re
import subprocess
from time import perf_counter

from . import (
    engine,
    inquiry,
    matrix_graph,
    project_matrix,
    quality,
    ranking,
    strong_focus,
    strong_read,
)
from . import strong_runtime as rt
from .strong_answer import fit, parse, sections
from .strong_verify import verify, with_gaps

POLICY = "focus"
EXPAND = True


class State(matrix_graph.State, total=False):
    strong: dict


def initial(project, settings):
    state = matrix_graph.initial(project, settings, "strong")
    state["budget"]["max_tokens"] = 3 * rt.CTX + 3072
    return state


def retain(s):
    if s["settings"].get("full"):
        return []
    lookup = {e["id"]: e for e in s["evidence"]}
    keep = []
    for row in s["insights"]:
        if row.get("writer") != rt.MODEL or row.get("question") != s["topic"] or row["status"] != "supported":
            continue
        if len(row["dependencies"]) != 1 or row["dependencies"][0] in s["affected"]:
            continue
        if re.search(
            r"(?i)\b(?:compared to|whereas|both|unlike|in contrast|together|across studies|other papers|respectively)\b",
            row["text"],
        ) and not row.get("edited"):
            continue
        e = lookup.get(row["evidence_ids"][0])
        if not e or e["paper_id"] != row["dependencies"][0] or row["passages"][0] not in e["text"]:
            continue
        keep.append(row | dict(changed=False))
    return keep


def merge(old, items):
    """Never replace a manually edited fact with another draft of the same citation."""
    result = list(old)
    for item in items:
        if any(
            o["id"] == item["id"]
            or (o.get("edited") and o["evidence_ids"] == item["evidence_ids"])
            or (o["dependencies"] == item["dependencies"] and o["text"].casefold() == item["text"].casefold())
            for o in result
        ):
            continue
        result.append(item)
    return result


def write(s):
    started = perf_counter()

    def fallback(reason):
        out = matrix_graph.write(s, True)
        actual = (
            s["local_name"]
            if any(x["origin"] == "model" and x.get("changed") for x in out.get("insights", []))
            else "原文与表格"
        )
        return out | dict(
            strong=dict(
                status="fallback", model=actual, info=reason, seconds=round(perf_counter() - started, 2)
            ),
            provider=actual,
            detail=reason + " · " + out["detail"],
            warnings=out.get("warnings", s["warnings"]) + [reason],
        )

    if s["table_mode"]:
        return fallback("该请求沿用原有同表复算或设备条件检查")
    if not s["shortlist"]:
        return fallback("缺少可读段落，未调用增强模型")
    if not rt.capability()["available"]:
        return fallback("本地增强未安装或已禁用，已回退到 2.3")
    budget = dict(s["budget"])
    allowance = 2 if POLICY in {"focus", "read"} else 1
    if (
        budget["calls"] + allowance > budget["max_calls"]
        or budget["tokens"] + allowance * rt.CTX > budget["max_tokens"]
    ):
        return fallback("本轮已无增强预算，已回退到 2.3")
    ev = s["shortlist"]
    if EXPAND:
        pool = [e for p in s["papers"] for e in p.get("blocks", [])]
        if POLICY == "focus":
            ev = strong_focus.compact(s["slot_plan"], ev, pool, 48)
        elif POLICY == "read":
            ev = strong_read.context(s["slot_plan"], ev, pool)
        else:
            ev = sections(ev, pool)
    old = retain(s)
    base = engine.writing(quality.as_extract(s))
    client = None
    first = None
    try:
        with ranking.gpu:
            rt.release()
            with rt.server() as client:
                # Live PDFs can spend unused space on a complete final answer.
                # Closed-pool experiments use the smaller fixed per-call cap.
                client.output_limit = 6144
                if POLICY in {"focus", "read"}:
                    params = (client, s["topic"], s["papers"], ev, s["slot_plan"], old)
                    try:
                        ev, answer, usage = strong_read.read(*params, focused=POLICY == "focus")
                    except ValueError:
                        # Only an unfinished final channel can retry. Never use partial text or reasoning.
                        if (
                            POLICY != "focus"
                            or client.last.get("finish") != "length"
                            or budget["tokens"] + 3 * rt.CTX > budget["max_tokens"]
                            or budget["calls"] + 3 > budget["max_calls"]
                        ):
                            raise
                        first, client.last = client.last, {}
                        ev, answer, usage = strong_read.read(*params, focused=True, effort="low")
                        usage["length_retry"] = first
                        usage["calls"] += 1
                        for k in ("input", "output", "seconds", "load_seconds"):
                            usage[k] += first[k]
                else:
                    ev, prompt, _ = fit(client, s["topic"], s["papers"], ev, POLICY, s["slot_plan"], old)
                    answer, usage = client.complete(prompt)
        new, gaps, invalid = parse(answer, ev, s["papers"], s["slot_plan"])
    except (
        OSError,
        RuntimeError,
        ValueError,
        MemoryError,
        KeyError,
        IndexError,
        subprocess.SubprocessError,
    ) as exc:
        alt = fallback("本地增强推理失败，已回退到 2.3 · " + type(exc).__name__)
        for cost in (first, getattr(client, "last", None)):
            if not cost:
                continue
            alt["budget"]["calls"] += 1
            alt["budget"]["tokens"] += cost["input"] + cost["output"]
            alt["budget"]["completion_tokens"] = alt["budget"].get("completion_tokens", 0) + cost["output"]
            alt["strong"].setdefault("attempts", []).append(cost)
        return alt
    budget["calls"] += usage.get("calls", 1)
    budget["tokens"] += usage["input"] + usage["output"]
    budget["completion_tokens"] = budget.get("completion_tokens", 0) + usage["output"]
    if not new and not gaps:
        alt = fallback("增强回复缺少可解析引用，已回退到 2.3")
        for k in ("calls", "tokens", "completion_tokens"):
            alt["budget"][k] = alt["budget"].get(k, 0) + budget[k] - s["budget"].get(k, 0)
        return alt
    items = with_gaps(s["topic"], merge(old, new), gaps)
    indexed = {e["id"]: e for e in s["evidence"]}
    for e in ev:
        indexed.setdefault(e["id"], e)
    info = f"输入 {usage['input']} · 输出 {usage['output']} tokens · 读取 {len(ev)} 段 · 保留 {len(old)} 条 · 新写 {len(new)} 条"
    warnings = s["warnings"] + ([f"{len(invalid)} 行无有效引用，未纳入回答"] if invalid else [])
    if first:
        info += " · 首次达到上限，已改用低推理强度重试一次"
        budget["length_retries"] = 1
    if usage.get("review", {}).get("error"):
        warnings = warnings + ["逐句模型复读失败，仅保留独立语义检查"]
    return base | dict(
        insights=items,
        evidence=list(indexed.values()),
        budget=budget,
        provider=rt.MODEL,
        warnings=warnings,
        strong=dict(
            model=rt.MODEL,
            status="ready",
            seconds=round(perf_counter() - started, 2),
            info=info,
            usage=usage,
            policy=POLICY,
        ),
        detail=rt.MODEL + " · " + info,
    )


def check(s):
    if s["strong"]["status"] != "ready":
        return project_matrix.check(s)
    base = engine.verify(quality.as_extract(s))
    plan = s["slot_plan"]
    checked = verify(s["insights"], s["evidence"], s["papers"], s["strong"]["usage"].get("decisions"))
    coverage = inquiry.report(plan, checked, s["papers"], [])
    alerts = project_matrix.assess(plan, checked)
    rounds = s["rounds"] + [inquiry.snapshot(plan, checked, coverage, s["budget"])]
    return base | dict(
        insights=checked,
        measurements=[],
        coverage=coverage,
        rounds=rounds,
        alerts=alerts,
        feedback=[],
        gaps=[r["reason"] for r in checked if r["status"] != "supported"],
        detail=f"出处、数字条件与独立语义核验 · 可用 {coverage['supported']}/{len(checked)} 条 · 涉及 {coverage['sources']} 篇",
    )


def render(s):
    docs = {p["id"]: i for i, p in enumerate(s["papers"], 1)}
    lookup = {e["id"]: e for e in s["evidence"]}
    result = []
    for row in s["insights"]:
        if row["status"] != "supported":
            continue
        e = lookup.get(row["evidence_ids"][0])
        if not e or e["paper_id"] not in docs or [e["paper_id"]] != row["dependencies"]:
            continue
        loc = "p." + str(e["page"]) if e.get("page") else "摘要"
        result.append(f"{row['text']} [P{docs[e['paper_id']]} · {loc}]")
    return "\n".join(result) or "暂无通过核验的综合结论。"


def finish(s):
    out = matrix_graph.finish(s, True)
    if s["strong"]["status"] == "ready":
        out["synthesis"] = render(s)
    return out


def workflow(saver=None, index=None):
    return project_matrix.workflow(
        saver,
        index,
        state=State,
        overrides={"writing": write, "verification": check, "visualization": finish},
    )
