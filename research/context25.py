"""Development alternative: spend most context on recurring, early ranked papers."""

import re
from collections import Counter, defaultdict

from . import reading25 as rd
from . import slots


def expand(plan, short, pool, limit=48):
    if not short:
        return []
    relevance = Counter()
    for n, e in enumerate(short):
        relevance[e["paper_id"]] += 1 / (1 + n / 4)
    papers = [p for i, (p, w) in enumerate(relevance.most_common()) if i < 2 or w >= 0.75][:5]
    grouped = defaultdict(list)
    for e in pool:
        if e["paper_id"] in papers:
            grouped[e["paper_id"]].append(e)
    result = list(short[:limit])
    seen = {e["id"] for e in result}
    queues = []
    terms = slots.terms(plan["search"])
    for p in papers:
        seeds = [e for e in short if e["paper_id"] == p]
        candidates = grouped[p]
        ranked = rd.fields(plan, seeds, candidates, limit)
        extra = ranked[len(seeds) :]
        around = []
        opening = []
        for i, e in enumerate(candidates):
            text = e["text"]
            if e["id"] in seen:
                for j in (i - 1, i + 1):
                    if not 0 <= j < len(candidates):
                        continue
                    adj = candidates[j]
                    if adj["page"] != e["page"]:
                        continue
                    content = adj["text"]
                    if not content or rd.BIB.search(content):
                        continue
                    dense = len(rd.DIGIT.findall(content)) >= 5
                    if dense or rd.TABLE.search(content) or terms & slots.terms(content):
                        around.append(
                            (int(dense and rd.table_like(e)) * 5 + len(terms & slots.terms(content)), adj)
                        )
            elif 0 < e["page"] <= 2 and len(text) > 80 and re.search(r"\b(?:we|our)\b", text, re.I):
                opening.append(e)
        around = [x for score, x in sorted(around, key=lambda a: -a[0])]
        queue = []
        for j in range(limit):
            for group in [extra[j * 2 : j * 2 + 2], around[j : j + 1], opening[j : j + 1]]:
                queue.extend(group)
        used = set(seen)
        pending = []
        for row in queue:
            if row["id"] not in used:
                used.add(row["id"])
                pending.append(row)
        queues.append(pending)
    for j in range(limit):
        for q in queues:
            if j < len(q) and len(result) < limit:
                result.append(q[j])
    return result
