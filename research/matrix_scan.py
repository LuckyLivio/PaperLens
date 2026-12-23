"""Source-balanced full-text passage proposal before the 12-block cut."""

import re
from collections import defaultdict

from . import facts, semantics, slots
from . import matrix_select as ms

MECHANISM = re.compile(
    r"(?i)\b(?:propos\w*|introduc\w*|algorithm|novel|core|designed|develop\w*|method|construct\w*|framework|approach|based on|define\w*|formulat\w*|present\w*|uses?|via|leverages?|works?|performs?|implements?)\b"
)
DENSE_NUMBERS = re.compile(r"(?:\b\d+(?:[,.]\d+)?[%]?\s+){4}")


def extend(plan, shortlist, pool):
    ranked = list(dict.fromkeys(e["paper_id"] for e in shortlist))
    if not ranked:
        return shortlist
    pids = ranked[:3]
    fixed = {e["id"] for e in shortlist}
    extra = defaultdict(list)
    q = slots.terms(plan["search"])
    names = slots.terms(" ".join(plan["entities"]))
    numeric = ms.QUANTITY.search(plan["question"])
    challenge = ms.CHALLENGE.search(plan["question"])
    for e in pool:
        pid = e["paper_id"]
        if pid not in pids or e["id"] in fixed or not e.get("page") or e["kind"] != "text":
            continue
        best = 0.0
        for t in facts.lines(e):
            ts = slots.terms(t)
            common = q & ts
            if not common or DENSE_NUMBERS.search(t):
                continue
            novel = bool(MECHANISM.search(t))
            score = (
                min(4, len(common - names))
                + 0.9 * bool(common & names)
                + 1.2 * bool(ms.AUTHOR.search(t))
                + 0.85 * novel
                + 0.7 * (e["page"] <= 2)
                - 1.5 * bool(ms.SECONDARY.search(t))
            )
            if numeric and slots.measurement(t):
                score += 2.4
            if challenge and semantics.NEG.search(t):
                score += 1.5
            if not numeric and novel and common & names:
                score += 1.4
            best = max(score, best)
        if best > 0:
            extra[pid].append((best, e))
    out = list(shortlist)
    for n, pid in enumerate(pids, 1):
        out.extend(
            e | dict(source_rank=n, rescue=True) for _, e in sorted(extra[pid], key=lambda x: -x[0])[:8]
        )
    return out


def prune(plan, candidates, blocks, shortlist):
    # Reserve up to two independent passages per source, then keep original
    # retrieval order for the remaining budget. Never pass the pool to a writer.
    keep = ms.select(plan, candidates, "matrix")
    lookup = {e["id"]: e for e in blocks}
    ids = list(dict.fromkeys([x["evidence_id"] for x in keep] + [e["id"] for e in shortlist]))[:12]
    selected = [lookup[i] for i in ids]
    return selected, [x for x in candidates if x["evidence_id"] in ids]
