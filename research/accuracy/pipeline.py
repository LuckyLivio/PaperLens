"""Production research stages without evaluation, model answer keys or external services."""

from __future__ import annotations

from contextlib import contextmanager
from time import perf_counter

from research import ranking

from . import (
    alignment,
    claims,
    compute,
    context,
    programs,
    reader,
    requests,
    retrieval,
    runtime,
    sources,
    verify,
)
from .policy import (
    ATTRIBUTION,
    BYLINE,
    COMBINED,
    CONTRAST,
    COVERAGE,
    GRID,
    MATRIX,
    MODERN,
    NAME,
    PREMISE,
    PREVIOUS,
    PROGRAM_V2,
    PROGRAM_V3,
    PROGRAM_V4,
    SCOPED,
    WITH_BANDS,
    WITH_PAIRS,
    WITH_PARENTS,
    WITH_QUOTES,
    WITH_RECHECK,
    WITH_TARGETS,
    WITNESS,
)

STAGES = {
    "requirements": "问题分解",
    "answer form": "核对所需读数",
    "locate passages": "确认要点原文",
    "locate cells": "表格定位",
    "check cells": "操作数复核",
    "answer from evidence": "逐项作答",
    "answer missing parts": "补充未答项",
    "review claims": "核对原文",
    "verify repairs": "核对修订",
    "direct answer": "直接作答",
}


@contextmanager
def local(policy, stages):
    with ranking.gpu:
        runtime.release()
        with runtime.worker(policy.model, policy.context, policy.effort) as client:
            try:
                yield client
            finally:
                stages.extend(
                    c | {"name": STAGES.get(c["stage"], c["stage"])}
                    for c in client.calls
                )


def charge(budget, stages, extra=0):
    b = dict(budget)
    b["calls"] += len(stages) + extra
    b["tokens"] += sum(s["input"] + s["output"] for s in stages)
    b["completion_tokens"] = b.get("completion_tokens", 0) + sum(
        s["output"] for s in stages
    )
    return b


def prepare(topic, papers, policy):
    steps = []
    notes = []
    if policy.plan == "model" and papers:
        with local(policy, steps) as client:
            try:
                if policy.revision == BYLINE:
                    plan = requests.from_model(
                        client, topic, papers, atomic=True, byline=True
                    )
                elif policy.revision in (COVERAGE, MATRIX, *WITH_PARENTS):
                    plan = requests.from_model(client, topic, papers, atomic=True)
                else:
                    plan = requests.from_model(client, topic, papers)
            except (ValueError, TypeError) as e:
                notes.append(
                    "模型分解未完成，回退到原问题的子句检索 · " + type(e).__name__
                )
                plan = requests.automatic(topic, papers) | {"source": "fallback"}
            if policy.revision in WITH_PAIRS:
                from .pairs40 import check_form

                check_form(client, topic, plan)
    elif policy.plan == "plain":
        plan = retrieval.primary(topic)
    else:
        plan = requests.automatic(topic, papers)
    if policy.revision == ATTRIBUTION and plan.get("kind") not in (
        "measurement",
        "calculation",
    ):
        from .bylines40 import labels

        if authors := labels(topic, papers):
            plan["bylines40"] = authors
    if policy.revision in (MATRIX, *WITH_PARENTS):
        plan["matrix40"] = True
    if policy.revision in WITH_PARENTS:
        plan["focus40"] = True
    if policy.revision in WITH_TARGETS:
        plan["targeted40"] = True
    if policy.revision in WITH_RECHECK:
        plan["recheck40"] = True
    if policy.revision in (WITNESS, COMBINED):
        plan["witness40"] = True
    if plan.get("kind") == "correction":
        if policy.revision == PREMISE:
            plan["premise40"] = True
        elif policy.revision in WITH_QUOTES:
            from .premise40 import isolate

            isolate(topic, plan)
    return plan, steps, notes


def table_options(policy, plan):
    kind = plan.get("kind")
    return {
        "read_tables": policy.revision in WITH_BANDS and kind == "measurement",
        "segmented": policy.revision in (GRID, CONTRAST, COMBINED)
        and kind in ("measurement", "calculation"),
    }


def corpus(project, papers, policy, *, read_tables=False, segmented=False):
    by_paper = {}
    notes = []
    for p in papers:
        group, alerts = sources.passages(
            project,
            p,
            structured=policy.table_layout,
            semantic_blocks=policy.revision in MODERN,
            focus=policy.revision in WITH_PARENTS,
            scoped=policy.revision == SCOPED,
            separate_refs=policy.revision == PREMISE,
            mark_refs=policy.revision in WITH_QUOTES,
            paired=policy.revision in WITH_PAIRS,
            bands=policy.revision in WITH_BANDS and read_tables,
            segmented=segmented,
            contrast=segmented and policy.revision in (CONTRAST, COMBINED),
        )
        by_paper[p["id"]] = group
        notes.extend(alerts)
    return by_paper, notes


def rank(plan, papers, by_paper, policy):
    start = perf_counter()
    if not any(by_paper.values()):
        return [], {"orders": {}, "candidates": 0, "versions": {}}
    if policy.ranker == "bm25":
        rows = [r for group in by_paper.values() for r in group]
        ordered = ranking.rank(plan["query"], rows, "bm25")
        chosen = retrieval.balanced(range(len(ordered)), ordered, policy.top, 3)
        return [ordered[i] for i in chosen], {
            "orders": {"bm25": [e["id"] for e in ordered[:80]]},
            "candidates": len(rows),
            "versions": {"ranker": "bm25", "device": "cpu"},
            "seconds": round(perf_counter() - start, 4),
        }
    with ranking.gpu:
        index = retrieval.Index(
            papers, by_paper, "full" if policy.ranker == "rank26" else "v2b"
        )
        result = index.search(
            plan,
            cross=policy.cross,
            ranker=policy.ranker,
            semantic=policy.semantic,
            cover=policy.revision in (COVERAGE, MATRIX, *WITH_PARENTS),
        )
        if policy.revision in (COVERAGE, MATRIX, *WITH_PARENTS):
            from .coverage import select

            chosen = select(result, plan, policy.top)
        else:
            chosen = result.choose(limit=policy.top)
        trace = result.trace()
        # Compact, lossless orders for the trained head and its controls. IDs only, no text.
        trace["pool"] = [row["id"] for row in result.rows]
        trace["orders_full"] = {
            name: [int(i) for i in order] for name, order in result.orders.items()
        }
        trace["encoder"] = index.model.timing()
        trace["seconds"] = round(perf_counter() - start, 4)
    return chosen, trace


def select_numbers(client, topic, papers, rows, plan, policy):
    report = {
        "insights": [],
        "evidence": [],
        "issues": [],
        "missing": "",
        "readings": 0,
        "computed": 0,
        "trials": [],
    }
    use = plan.get("kind") in ("calculation", "measurement")
    if not policy.measures or not (
        use or plan.get("quantitative") and "kind" not in plan
    ):
        return report
    body, book = compute.make_input(
        topic, papers, rows, plan=plan, limit=policy.cell_limit
    )
    if not book:
        report["issues"].append("当前材料中没有可定位的原表标量")
        return report
    trials = []
    try:
        if policy.revision in (NAME, PROGRAM_V2, PROGRAM_V3, PROGRAM_V4, *MODERN):
            body += programs.source_hints(papers, book)
            return select_program(
                client,
                topic,
                papers,
                rows,
                plan,
                body,
                book,
                v2=policy.revision in (PROGRAM_V2, PROGRAM_V3),
                v3=policy.revision == PROGRAM_V3,
                v4=policy.revision in (PROGRAM_V4, *MODERN),
                targeted=policy.revision in (MATRIX, *WITH_PARENTS),
            )
        choice = compute.pick(client, body)
        trials.append(choice)
        if policy.cell_review:
            choice = compute.pick(client, body, previous=choice)
            trials.append(choice)
        if policy.revision == PREVIOUS:
            original = choice
            missing = compute.invalid_codes(choice, book)
            if missing:
                repaired = compute.pick(
                    client,
                    body
                    + "\nThe proposed calculation referenced undeclared or unavailable codes: "
                    + ", ".join(missing)
                    + ". Return a complete replacement selection using only declared V codes.",
                    previous=choice,
                )
                trials.append(repaired)
                choice = repaired
            choice = alignment.candidate(topic, book, choice)
            report["alignment"] = {
                "version": "physical-axis-v1",
                "changed": choice != original,
                "choice": choice,
            }
        report.update(compute.execute(topic, papers, book, choice, client.name))
    except (ValueError, TypeError, ArithmeticError) as exc:
        report["issues"].append("表格选择未完成 · " + type(exc).__name__)
    report["trials"] = trials
    report["addresses"] = {k: v.id for k, v in book.items()}
    return report


def select_program(
    client,
    topic,
    papers,
    rows,
    plan,
    body,
    book,
    *,
    v2=False,
    v3=False,
    v4=False,
    targeted=False,
):
    trials, attempts = [], []
    previous, best, feedback = None, None, ()
    for _ in range(2):
        try:
            previous = programs.plan(
                client,
                body,
                previous=previous,
                feedback=feedback,
                **(
                    {"v4": True}
                    if v4
                    else {"v3": True}
                    if v3
                    else {"v2": True}
                    if v2
                    else {}
                ),
            )
            trials.append(previous)
            out = programs.run(
                topic,
                papers,
                book,
                previous,
                client.name,
                rows=rows,
                query=plan.get("query", ""),
                expected_calculation=plan.get("kind") == "calculation",
                v2=v2,
                v3=v3,
                v4=v4,
            )
        except (ValueError, TypeError, ArithmeticError) as exc:
            feedback = ("Invalid structured plan: " + type(exc).__name__,)
            attempts.append({"issues": list(feedback), "alignment": None})
            continue
        feedback = tuple(out["issues"])
        if targeted and feedback:
            # Only offer a diagnosis. The next selection still has to pass every compiler check.
            feedback += programs.retry_hints(topic, previous)
        attempts.append({"issues": list(feedback), "alignment": out["alignment"]})

        def quality(report):
            # Unsolicited arithmetic does not add coverage; compiler issues are
            # explicit. Prefer a complete valid proposal before partial plans.
            return (
                not report["issues"] and not report["missing"],
                bool(
                    report["computed"]
                    if plan.get("kind") == "calculation"
                    else report["readings"]
                ),
                -len(report["issues"]),
                not report["missing"],
            )

        if best is None or quality(out) >= quality(best):
            best = out
        if not feedback and not out["missing"]:
            break
        if out["missing"] and not feedback:
            feedback = (
                "Recheck whether the stated gap can be answered by the available exact source coordinates.",
            )
    if best is None:
        best = {
            "insights": [],
            "evidence": [],
            "issues": list(feedback),
            "missing": "",
            "readings": 0,
            "computed": 0,
        }
    return best | {
        "trials": trials,
        "attempts": attempts,
        "addresses": {k: v.id for k, v in book.items()},
    }


def generate(client, topic, papers, rows, centers, plan, policy, *, retained=()):
    if plan.get("focus40"):
        from .focus40 import parents

        rows, centers = parents(rows, centers, plan)
    ctx = context.pack(
        client,
        topic,
        papers,
        rows,
        centers,
        plan,
        target=policy.budget,
        neighbors=policy.neighbors,
    )
    numbers = select_numbers(client, topic, papers, rows, plan, policy)
    audit = {}
    original = ctx
    if (
        plan.get("focus40")
        and not numbers["insights"]
        and plan.get("facets")
        and plan.get("kind") not in ("measurement", "calculation")
    ):
        if plan.get("targeted40"):
            from .targeted40 import enrich

            ctx = enrich(client, topic, ctx, rows, policy.budget)
            audit = {
                "initial_context": list(original.codes),
                "added_sources": [k for k in ctx.codes if k not in original.codes],
            }
        else:
            from .focus40 import narrow

            ctx, audit = narrow(client, topic, ctx, rows, policy.budget)
    result = reader.draft(
        client, topic, ctx, numbers=numbers["insights"], retained=retained
    )
    if plan.get("focus40"):
        audit["draft_context"] = list(ctx.codes)
        audit["narrowed"] = ctx is not original
    if plan.get("matrix40"):
        from .reader import complete_gaps

        ctx, result = complete_gaps(
            client, topic, ctx, rows, result, numbers["insights"], policy.budget
        )
    if plan.get("targeted40"):
        from .targeted40 import balance

        result["drafts"], audit["scope_repairs"] = balance(ctx, result["drafts"])
    if audit:
        result["audit40"].update(audit)
        result["initial_cards"] = original.cards
    return ctx, numbers, result


def examine(client, ctx, items, policy):
    return verify.inspect(client, ctx, items, batch=policy.batch, repair=policy.repair)


def independent(items, evidence, papers, *, precise=False):
    with ranking.gpu:
        scores = verify.nli(
            items, {e["id"]: e for e in evidence}, papers, precise=precise
        )
    output = []
    for item in scores:
        checked = verify.hybrid(item)
        if "vote" in checked:
            checked = checked | {
                "editor": checked["vote"] == "SUPPORTED",
                "contradiction": checked["nli_contradiction"],
            }
        output.append(checked)
    return output


def carry(items, topic, affected, papers, lookup, *, full=False):
    """Only unchanged, single-paper reported facts survive changing the comparison scope."""
    keep = []
    current = {p["id"] for p in papers}
    for i in items:
        if (
            i.get("question") != topic
            or i["origin"] == "gap"
            or not set(i["dependencies"]) <= current
            or any(eid not in lookup for eid in i["evidence_ids"])
        ):
            continue
        edited = i.get("edited")
        if edited:
            if set(i["dependencies"]) & set(affected):
                i = claims.verdict(
                    i, "INSUFFICIENT", "相关来源已更新，请重新核对人工修订。"
                )
            keep.append(i | {"changed": False})
        elif (
            not full
            and len(i["dependencies"]) == 1
            and i.get("kind") == "reported"
            and not set(i["dependencies"]) & set(affected)
            and claims.intact(i, lookup, papers)
        ):
            keep.append(i | {"changed": False})
    return keep
