"""Bound evidence by study, keep the original source matrix and tighten NLI windows."""

from __future__ import annotations

import re
from collections import defaultdict

from . import claims, context, focus40, verify
from .retrieval import lexical

ABSTRACT = re.compile(r"(?:^|\s)abstract\s*[:.—–-]\s*", re.IGNORECASE)


def enrich(client, topic, ctx, rows, budget):
    """Recover inline abstracts, close broken sentences and reserve one prose hit per facet."""
    wanted = set(ctx.plan.get("sources", []))
    cards = list(ctx.cards)
    present = set(ctx.codes)
    links = focus40.continuations(rows)
    extra = {}
    for row in rows:
        if (
            row["paper_id"] in wanted
            and row.get("page") in (1, 2)
            and row["kind"] == "text"
            and row["id"] not in present
            and len(row["text"]) >= 280
            and ABSTRACT.search(row["text"][:260])
        ):
            extra.setdefault(row["id"], row)
    for row in cards[:12]:
        for other in links.get(row["id"], ()):
            if other["id"] not in present:
                extra.setdefault(other["id"], other)
    # Queries for annotation procedures and other methods often retrieve only
    # captions. Look for an additional body sentence containing the search terms.
    if ctx.plan.get("kind") in ("synthesis", "comparison"):
        for f in ctx.plan["facets"]:
            terms = set(stems(f["query"]))
            if len(terms) < 2:
                continue

            def score(row, terms=terms):
                tokens = stems(row["text"])
                return max(
                    (
                        len(terms.intersection(tokens[i : i + 32]))
                        for i in range(0, len(tokens), 16)
                    ),
                    default=0,
                )

            pool = [
                r
                for r in rows
                if (not f["papers"] or r["paper_id"] in f["papers"])
                and r["kind"] == "text"
                and 150 <= len(r["text"]) <= 3000
                and not re.match(r"(?i)(?:fig(?:ure)?|table)\.?\s*\d", r["text"])
            ]
            if not pool:
                continue
            candidate = max(pool, key=score)
            if candidate["id"] not in present and score(candidate) >= 2:
                extra.setdefault(candidate["id"], candidate | {"facets": [f["id"]]})
    ordered = cards[:12] + list(extra.values())[:8] + cards[12:]
    linked = {r["id"] for r in ordered}
    for j, e in enumerate(ordered):
        pair = [x["id"] for x in links.get(e["id"], ()) if x["id"] in linked]
        if pair:
            ordered[j] = e | {"continues": pair}
    if ordered == cards:
        return ctx
    try:
        result = context.pack(
            client,
            topic,
            ctx.papers,
            rows,
            ordered,
            ctx.plan,
            target=budget,
            neighbors=0,
        )
    except ValueError:
        return ctx
    if not {e["id"] for e in cards[:12]} <= set(result.codes):
        return ctx
    return result


def stems(text):
    return [w[:-1] if len(w) > 4 and w.endswith("s") else w for w in lexical(text)]


def sentence_key(text, needed, words):
    values = set(verify.quantities(text))
    # Give distinctive measured values priority over publication dates.
    weight = sum(
        1 if 1800 <= x <= 2199 and x == int(x) else 3 for x, p in needed & values
    )
    return weight, len(words.intersection(lexical(text))), -len(values - needed)


def measurement_window(cards, item):
    """Use the shortest sufficient set of original sentences for a single-study value."""
    if (
        item["kind"] != "reported"
        or len({e["paper_id"] for e in cards}) != 1
        or any(e["kind"] != "text" for e in cards)
    ):
        return None
    needed = set(verify.quantities(item["text"]))
    if not needed or all(1800 <= x <= 2199 and x == int(x) for x, p in needed):
        return None
    words = set(lexical(item["text"]))
    lines = [s for e in cards for s in context.sentences(e["text"]) if len(s) >= 24]
    selected = []
    while needed and lines and len(selected) < 3:
        best = max(lines, key=lambda s: sentence_key(s, needed, words))
        if not needed.intersection(verify.quantities(best)):
            break
        selected.append(best)
        lines.remove(best)
        needed.difference_update(verify.quantities(best))
    window = "\n".join(selected)
    return window if not needed and len(window) <= 1000 else None


def balance(ctx, drafts):
    """A joint draft may exhaust the citation budget on one side. Rebind before review."""
    index = {f["id"]: f["papers"] for f in ctx.plan["facets"] if len(f["papers"]) == 1}
    by_aspect = defaultdict(list)
    for item in drafts:
        for d in item["dimension_ids"]:
            for eid in item["evidence_ids"]:
                e = ctx.book[ctx.codes[eid]]
                if e["paper_id"] in index.get(d, ()):
                    by_aspect[d].append(eid)
    output = []
    changes = []
    for item in drafts:
        expected = {p for d in item["dimension_ids"] for p in index.get(d, ())}
        missing = expected - set(item["dependencies"])
        original = item["evidence_ids"]
        preceding = []
        for eid in original:
            e = ctx.book[ctx.codes[eid]]
            if not re.match(r"^[a-z]{2,}\b", e["text"]):
                continue
            for pid in e.get("continues", []):
                if pid in ctx.codes and pid not in original:
                    prev = ctx.book[ctx.codes[pid]]
                    if prev["paper_id"] == e["paper_id"] and re.search(
                        r"[a-z,]$", prev["text"]
                    ):
                        preceding.append(pid)
        joint = 2 <= len(expected) <= 5 and bool(missing)
        if not joint and (not preceding or len(set(original + preceding)) > 5):
            output.append(item)
            continue
        if not joint:
            expected = set(item["dependencies"])
        candidates = dict.fromkeys(
            original
            + preceding
            + (
                [eid for d in item["dimension_ids"] for eid in by_aspect[d]]
                if joint
                else []
            )
        )
        cards = [ctx.book[ctx.codes[eid]] for eid in candidates]
        if not expected <= {e["paper_id"] for e in cards}:
            output.append(item)
            continue
        needed = set(verify.quantities(item["text"]))
        words = set(lexical(item["text"]))
        ranked = sorted(
            cards, key=lambda e: sentence_key(e["text"], needed, words), reverse=True
        )
        bound = {}
        for e in ranked:
            if e["paper_id"] in expected:
                bound.setdefault(e["paper_id"], e)
        selected = list(bound.values())
        for e in cards:
            if len(selected) < 5 and e not in selected:
                selected.append(e)
        if not set(item["dependencies"]) <= {e["paper_id"] for e in selected}:
            output.append(item)
            continue
        try:
            new = claims.bind(
                item["question"],
                ctx.papers,
                item["text"],
                selected,
                kind=item["kind"],
                writer=item["writer"],
                dimensions=item["dimension_ids"],
                condition=item["condition"],
                reason="补全比较各方引文后待核验",
            )
        except (TypeError, ValueError):
            output.append(item)
            continue
        changes.append(
            {"before": item["id"], "after": new["id"], "evidence": new["evidence_ids"]}
        )
        output.append(new)
    return output, changes
