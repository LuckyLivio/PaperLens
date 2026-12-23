"""Compact same-paper context: retain ranked cards, one neighbour on each side and complementary matches."""

from collections import defaultdict

from . import slots
from .strong_read import context


def compact(plan, short, pool, limit=36):
    result = short[:]
    seen = {e["id"] for e in result}
    indexed = defaultdict(list)
    positions = {}
    for e in pool:
        group = indexed[e["paper_id"]]
        positions[e["id"]] = len(group)
        group.append(e)
    words = slots.terms(plan["search"])
    neighbours = []
    for anchor in short:
        rows = indexed[anchor["paper_id"]]
        if anchor["id"] not in positions:
            continue
        for offset in (-1, 1):
            idx = positions[anchor["id"]] + offset
            if 0 <= idx < len(rows):
                e = rows[idx]
                if e["id"] not in seen and words & slots.terms(e["text"]):
                    neighbours.append(e)
    relevant = context(plan, short, pool)[len(short) :]
    for i in range(max(len(neighbours), len(relevant))):
        for group in (relevant, neighbours):
            if i < len(group) and group[i]["id"] not in seen and len(result) < limit:
                result.append(group[i])
                seen.add(group[i]["id"])
    return result
