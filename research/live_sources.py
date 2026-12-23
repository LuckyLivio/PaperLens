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
        if not row.get("edited"):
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


def check(s):
    out = strong_project.check(s)
    if s["strong"]["status"] != "ready":
        return out
    rows = guard(out["insights"], s["papers"], s["shortlist"])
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
            "writing": strong_project.write,
            "verification": check,
            "visualization": strong_project.finish,
        },
    )
