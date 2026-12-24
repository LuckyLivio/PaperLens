"""Reserve scoped evidence before filling remaining slots by global relevance."""

from __future__ import annotations

from collections import Counter, defaultdict

from .retrieval import lexical


def select(result, plan, limit):
    global_order = result.orders["reranked"]
    local = result.provenance.get("by_facet", {})
    if not local or not global_order:
        return result.choose(limit=limit)
    index = {r["id"]: i for i, r in enumerate(result.rows)}
    scores = result.scores["reranked"]
    selected = []
    seen = set()
    used = set()
    parents = Counter()
    tags = defaultdict(list)
    for facet in plan["facets"]:
        for eid in local.get(facet["id"], ())[:6]:
            tags[eid].append(facet["id"])

    def add(i, *, diverse):
        if i in used or len(selected) >= limit:
            return False
        row = result.rows[i]
        body = " ".join(row["text"].casefold().split())
        parent = row.get("paragraph_id") or row.get("table_id") or row["id"]
        # Matching prose in a second study may be necessary for attribution.
        fingerprint = (row["paper_id"], body)
        if fingerprint in seen or (diverse and parents[parent] >= 2):
            return False
        seen.add(fingerprint)
        parents[parent] += 1
        selected.append(row | {"score": float(scores[i]), "facets": tags[row["id"]]})
        used.add(i)
        return True

    # Alternate scoped queues. A shared passage can cover several needs, but each
    # query also gets a chance to contribute an independent supporting paragraph.
    for n in range(min(3, max(1, limit // (2 * len(local))))):
        for ids in local.values():
            if sum(index[eid] in used for eid in ids[:6]) > n:
                continue
            for eid in ids[:6]:
                if add(index[eid], diverse=True):
                    break
    for i in global_order:
        add(i, diverse=True)
    for i in global_order:
        add(i, diverse=False)
    return selected


def grid(ctx):
    """The reader sees paper-scoped *candidates*, never a presumed fact or vote."""
    lines = []
    for f in ctx.plan["facets"]:
        cells = defaultdict(list)
        for code, card in ctx.book.items():
            if f["id"] in card.get("facets", []):
                cells[ctx.sources[card["paper_id"]]].append(code)
        entries = " | ".join(p + " " + ",".join(codes) for p, codes in cells.items())
        lines.append(f["id"] + " | " + (entries or "check all applicable sources"))
    return "\n".join(lines)


def gaps(plan, items):
    missing = []
    for f in plan["facets"]:
        studies = set(f["papers"])
        if not any(
            f["id"] in item.get("dimension_ids", ())
            and (not studies or studies.intersection(item["dependencies"]))
            for item in items
        ):
            missing.append(f)
    return missing


def additional(rows, ctx, missing, limit=8):
    """Search only unrepresented facets. Keep the original E codes stable."""
    selected = []
    used = set(ctx.codes)
    for f in missing:
        query = set(lexical(" ".join(f[k] for k in ("need", "query", "condition"))))
        pool = []
        for row in rows:
            if row["id"] in used or (
                f["papers"] and row["paper_id"] not in f["papers"]
            ):
                continue
            terms = set(lexical(row["text"]))
            shared = len(terms & query)
            if shared:
                pool.append((shared / (len(terms) + 10) ** 0.35, row))
        for _, r in sorted(pool, key=lambda x: -x[0])[: max(1, limit // len(missing))]:
            selected.append(r | {"facets": [f["id"]]})
            used.add(r["id"])
    return selected[:limit]
