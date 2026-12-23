"""Workbench-only source identity checks, including after a project paper is added or reordered.

The prompt numbers the ranked papers. The report numbers the project library.
An ephemeral label in an answer is not a stable paper ID.
"""

import re

from . import inquiry, project_matrix, strong_project, strong_verify
from .strong_project import initial as initial

CODE = re.compile(r"\bP([1-9]\d{0,2})\b")


def guard(rows, papers, shortlist=()):
    catalog = list(dict.fromkeys(e["paper_id"] for e in shortlist))
    library = [p["id"] for p in papers]
    output = []
    for row in rows:
        output.append(row)
        if row["status"] != "supported" or row["origin"] != "model":
            continue
        # P1, P2 etc can also be actual experimental labels. If a cited passage uses
        # the same term, don't infer an authorship mismatch from that token alone.
        labels = set(CODE.findall(row["text"])) - set(CODE.findall(" ".join(row["passages"])))
        if not labels:
            continue
        expected = row["dependencies"]
        orders = [library]
        if not row.get("edited") and row.get("changed", True):
            orders.append(catalog)
        if any(order[int(label) - 1 : int(label)] != expected for label in labels for order in orders):
            output[-1] = row | dict(
                status="insufficient",
                reason="正文中的论文编号无法同时对应原始出处与项目目录。请核对原文，改用具体方法或论文名称。",
                ambiguous_source=True,
            )
        elif row.get("ambiguous_source"):
            output[-1] = {k: v for k, v in row.items() if k != "ambiguous_source"}
    return output


def validate(plan, items, evidence, papers):
    # A user edits against the visible project library. Do not inherit a prior model warning.
    revised = [{k: v for k, v in r.items() if k != "ambiguous_source"} for r in items]
    return guard(strong_verify.validate(plan, revised, evidence, papers), papers)


def added_cards(s):
    """Reuse the old answers as context; allocate the citation budget to additions.

    Only pure additions qualify, and only if every original paper still has an
    independently supported statement. All other edits take the full candidate path.
    """
    if s["table_mode"] or s["settings"].get("full") or s["settings"].get("online"):
        return []
    old = set(s.get("previous_matrix", {}).get("papers", []))
    ids = [p["id"] for p in s["papers"]]
    added = [pid for pid in ids if pid not in old]
    if not old or not old.issubset(ids) or not added or set(added) != set(s["affected"]):
        return []
    retained = strong_project.retain(s)
    if not old.issubset(x["dependencies"][0] for x in retained):
        return []
    if any(x["status"] == "supported" and len(x["dependencies"]) > 1 for x in s["insights"]):
        return []
    pools = {pid: {} for pid in added}
    # Full per-paper retrieval includes the overview, field matches and ranked
    # paragraphs that were squeezed out of the cross-paper shortlist.
    for e in s["evidence"] + s["shortlist"]:
        if e["paper_id"] in pools:
            pools[e["paper_id"]].setdefault(e["id"], e)
    if not all(pools.values()) or len(added) > 12:
        return []
    groups = [list(g.values()) for g in pools.values()]
    return [g[i] for i in range(12) for g in groups if i < len(g)][:12]


def write(s):
    cards = added_cards(s)
    if not cards:
        return strong_project.write(s)
    out = strong_project.write(s | dict(shortlist=cards))
    if out["strong"]["status"] == "ready":
        catalog = list(dict.fromkeys(e["paper_id"] for e in cards))
        out["strong"]["added_sources"] = catalog
        out["strong"]["info"] += f" · 增量取证 {len(catalog)} 篇"
        out["detail"] += f" · 增量取证 {len(catalog)} 篇"
        cited = {p for i in out["insights"] for p in i["dependencies"]}
        if missing := set(catalog) - cited:
            out["warnings"] += [
                f"新增资料中有 {len(missing)} 篇未生成可定位的陈述，建议调整范围或全量重新生成。"
            ]
    return out


def check(s):
    out = strong_project.check(s)
    if s["strong"]["status"] != "ready":
        return out
    catalog = s["strong"].get("added_sources")
    order = [dict(paper_id=pid) for pid in catalog] if catalog else s["shortlist"]
    rows = guard(out["insights"], s["papers"], order)
    n = sum(r["status"] != o["status"] for r, o in zip(rows, out["insights"], strict=True))
    if n:
        plan = s["slot_plan"]
        coverage = inquiry.report(plan, rows, s["papers"], [])
        out.update(
            insights=rows,
            coverage=coverage,
            alerts=project_matrix.assess(plan, rows),
            rounds=s["rounds"] + [inquiry.snapshot(plan, rows, coverage, s["budget"])],
            gaps=[r["reason"] for r in rows if r["status"] != "supported"],
            detail=f"归属核查发现 {n} 条编号歧义 · 可用 {coverage['supported']}/{len(rows)} 条 · 涉及 {coverage['sources']} 篇",
        )
    if (
        rows
        and not any(r["status"] == "supported" for r in rows)
        and any(r.get("editor") is False for r in rows)
    ):
        out["warnings"] = s["warnings"] + [
            "本轮没有陈述通过核验。可展开待核验项，检查复读意见、引用段落及限定条件后再修订。"
        ]
    return out


def workflow(saver=None, index=None):
    return project_matrix.workflow(
        saver,
        index,
        state=strong_project.State,
        overrides={
            "writing": write,
            "verification": check,
            "visualization": strong_project.finish,
        },
    )
