"""Re-read the user's premise separately from retrieval assumptions."""

from __future__ import annotations

from .coverage import grid
from .runtime import clean

ROLE = """
Adjudicate the original premise before explaining it. Search notes can be wrong. Check the exact action, scope and qualifier challenged by the user, then find the paper's own sentence explaining THAT choice or rejecting it. Preserve the specific causal mechanism and any counterexample or consequence the authors give. A general motivation for the method does not explain why a particular decision was made. Include each requested reason once. Cite the passage giving the rationale, not just a similar background sentence. Match claims to every search label they resolve, including a label whose premise the source explicitly overturns. Report a gap only for an actual unanswered part of the original question."""


def isolate(topic, plan):
    """Keep stated conditions. Re-read only when the planner added a hypothesis."""
    from .claims import norm

    question = norm(topic).casefold()
    stated = {}
    inferred = False
    for f in plan.get("facets", []):
        condition = norm(f.get("condition") or "")
        if not condition:
            continue
        if condition.casefold() in question:
            stated[f["id"]] = condition
        else:
            inferred = True
    if inferred:
        plan.update(premise40=True, stated40=stated)


def describe(topic, ctx):
    """Keep each paper and need. Never show invented settings as constraints."""
    needs = [f["id"] + " | " + clean(f["need"], 350) for f in ctx.plan["facets"]]
    for i, facet in enumerate(ctx.plan["facets"]):
        stated = ctx.plan.get("stated40", {}).get(facet["id"])
        if stated:
            needs[i] += " | " + clean(stated, 350)
    question = clean(topic, 1500)
    return (
        f"Question: {question}\nSearch labels (fallible):\n"
        + "\n".join(needs)
        + "\nCandidate passages per label:\n"
        + grid(ctx)
        + "\nOriginal evidence:\n"
        + ctx.render()
        + f"\nEnd of sources. Adjudicate exactly this question: {question}"
    )
