"""Evidence allocation over original, independently citable PDF blocks."""

import re
from collections import Counter, defaultdict
from math import log

from . import matrix_select, slots, strong_focus

CAP = 48
TABLE = re.compile(r"(?i)\btable\s*[\dIVX]+|表\s*\d+")
HEADER = re.compile(
    r"(?i)^\s*(?:[A-Z0-9]{1,2}(?:\.\d+)*\.?\s+)?(?:methods?|approach|evaluation|experiments?|results?|discussion|implementation|conclusions?|limitations?)\b"
)
BIB = re.compile(r"(?i)\b(?:references|bibliography)\b|(?:\b[A-Z][a-z]+,\s+[A-Z]\.\s*){2,}")
DIGIT = re.compile(r"(?<!\w)[-+]?\d+(?:\.\d+)?%?")
BOUNDARY = re.compile(
    r"\s*(?:[?;；？。]|\b(?:and|but)\s+(?=how\b|what\b|which\b|under\b|where\b|why\b)|\.\s+(?=[A-Z]))\s*",
    re.I,
)


def aspects(plan):
    """Dimensions retain the original question clauses including their conditions."""
    chunks = [c.strip(" .,") for c in BOUNDARY.split(plan["search"]) if len(c.strip()) > 5]
    if len(chunks) == 1:
        parts = [
            p.strip()
            for p in re.split(
                r"\s+(?:whereas|while|versus)\s+|,\s+(?=and\b|how\b|which\b|what\b)", chunks[0], flags=re.I
            )
        ]
        if len(parts) > 1 and all(len(slots.terms(p)) >= 2 for p in parts):
            chunks = parts
    if len(chunks) > 4:
        chunks = chunks[:3] + [" ".join(chunks[3:])]
    return list(dict.fromkeys(chunks or [plan["question"]]))


def table_like(card):
    text = card["text"]
    return card.get("kind") == "table" or bool(TABLE.search(text) and len(DIGIT.findall(text)) >= 3)


def fields(plan, short, pool, limit=CAP):
    """Round-robin over ranked sources, then diversify page and query coverage.

    The original top-k stays as an ordered prefix. Never add evidence from
    outside the shortlisted papers. No question IDs or source labels are used.
    """
    result = short[:limit]
    if not result or len(result) >= limit:
        return result
    order = list(dict.fromkeys(e["paper_id"] for e in short))
    groups = {pid: [] for pid in order}
    seed = {e["id"] for e in short}
    for e in pool:
        if e["paper_id"] in groups:
            groups[e["paper_id"]].append(e)
    query = slots.terms(plan["search"])
    facets = [slots.terms(c) for c in aspects(plan)]
    df = Counter(t for g in groups.values() for e in g for t in query & slots.terms(e["text"]))
    n = sum(map(len, groups.values()))
    w = {t: log(1 + (n + 1) / (df[t] + 1)) for t in query}
    quant = plan["numeric"] or bool(
        plan.get("units")
        or TABLE.search(plan["search"])
        or re.search(
            r"\b(?:dataset|test set|score|rate|metric|values?|parameters?|benchmark|table)\b",
            plan["search"],
            re.I,
        )
    )
    explicit = {int(x) for x in re.findall(r"(?:table|表)\s*(\d+)", plan["search"], re.I)}
    # A caption may occupy a separate block. Let it guide retrieval, but it
    # cannot provide a value or unit on behalf of a different citation.
    lists = []
    for pid, items in groups.items():
        hits = {i for i, e in enumerate(items) if e["id"] in seed}
        table_pages = {
            e["page"]
            for e in items
            if TABLE.search(e["text"]) and (query & slots.terms(e["text"]) or not query)
        }
        scored = []
        for i, e in enumerate(items):
            if i in hits:
                continue
            text = e["text"]
            terms = slots.terms(text)
            overlap = query & terms
            adjacent = any(j in hits and abs(e["page"] - items[j]["page"]) <= 1 for j in (i - 1, i + 1))
            measures = len(DIGIT.findall(text)) >= 3
            table = table_like(e) or (measures and e["page"] in table_pages)
            intro = e.get("kind") == "abstract" or (e["page"] == 1 and len(text) >= 160)
            if not (overlap or adjacent or intro or (quant and table)):
                continue
            score = sum(w[t] for t in overlap) / (1 + len(terms) / 120)
            score += 1.8 * max((len(f & terms) / len(f) for f in facets if f), default=0)
            score += 1.8 * bool(matrix_select.AUTHOR.search(text)) + 1.0 * bool(HEADER.search(text))
            score += 1.6 * intro + 1.3 * adjacent
            score += float(quant) * (3.5 * table + 0.8 * measures)
            if explicit.intersection({int(v) for v in re.findall(r"(?i)\btable\s*(\d+)", text)}):
                score += 5
            if BIB.search(text) or len(text) < 35:
                score -= 6
            scored.append((score, overlap, e))
        picked = []
        used = Counter()
        pages = Counter()
        for _ in range(min(len(scored), limit - len(short))):

            def utility(row):
                value, shared, card = row
                return value + sum(w[t] / (1 + used[t]) for t in shared) - 0.85 * pages[card["page"]]

            chosen = max(scored, key=utility)
            scored.remove(chosen)
            score, overlap, e = chosen
            if score < 0:
                break
            picked.append(e)
            used.update(overlap)
            pages[e["page"]] += 1
        lists.append(picked)
    seen = set(seed)
    for i in range(max(map(len, lists), default=0)):
        for group in lists:
            if i < len(group) and len(result) < limit and group[i]["id"] not in seen:
                result.append(group[i])
                seen.add(group[i]["id"])
    return result


def select(plan, short, pool, enhanced):
    return fields(plan, short, pool) if enhanced else strong_focus.compact(plan, short, pool, CAP)


def allocate(plan, short, pool, arm):
    if arm in ("brief", "short", "edit", "draft", "pages", "solo-pages"):
        from .context25 import expand

        return expand(plan, short, pool)
    return select(
        plan, short, pool, arm not in ("v24", "rag", "plain", "base", "classic", "core", "anchor", "solo")
    )


def lanes(cards):
    """One reading per primary paper. Further candidates share the last lane."""
    groups = defaultdict(list)
    for i, e in enumerate(cards, 1):
        groups[e["paper_id"]].append(i)
    parts = list(groups.values())
    return parts[:2] + [sorted(sum(parts[2:], []))] if len(parts) > 3 else parts


def passage(card):
    """Expose complete rows with their header inside the same card only."""
    text = card["text"]
    cells = card.get("cells") or []
    if len(cells) < 2 or not all(len(row) == len(cells[0]) for row in cells):
        return text
    header = cells[0]
    caption = str(card.get("caption") or text.partition("\n")[0])
    if len(caption) > 600:
        caption = caption[:600]
    labels = [str(h or "").strip() for h in header]
    if len(labels) < 2 or not all(labels[1:]) or len(set(labels)) != len(labels):
        return text
    records = []
    for i, row in enumerate(cells[1:], 1):
        context = card.get("row_context", {}).get(str(i), "")
        records.append(
            (context + " " if context else "")
            + " | ".join(f"{name}={value}" for name, value in zip(labels, row, strict=True))
        )
    return caption + "\n" + "\n".join(records)
