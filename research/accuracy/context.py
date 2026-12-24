"""Pack intact source cards, preserving their physical identities and per-paper coverage."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

from . import requests as req
from .retrieval import lexical
from .runtime import clean

SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\d“])")


def sentences(text):
    """Every span is a substring. Do not reconstruct cross-column phrases."""
    spans = []
    for s in SPLIT.split(text):
        if not s.strip():
            continue
        if spans and (
            len(spans[-1]) < 28
            or re.search(r"(?i)(?:et al|e\.g|i\.e|eq|figs?|sec|refs?|cf)\.$", spans[-1])
        ):
            spans[-1] += " " + s
        else:
            spans.append(s)
    return spans


def adjacent(rows):
    """Paragraph neighbors in column order, excluding tables and running headers."""
    groups = defaultdict(list)
    for row in rows:
        if row["kind"] == "text" and len(row["text"]) > 55:
            groups[row["paper_id"]].append(row)
    lookup = {}
    for group in groups.values():
        for i, row in enumerate(group):
            found = []
            for j in (i + 1, i - 1):
                if j < 0 or j >= len(group):
                    continue
                other = group[j]
                if (
                    row.get("section")
                    and other.get("section")
                    and row["section"] != other["section"]
                ):
                    continue
                if abs(row["page"] - other["page"]) > 1:
                    continue
                if row["page"] == other["page"]:
                    a, b = row.get("bbox", []), other.get("bbox", [])
                    if a and b and (min(a[2], b[2]) - max(a[0], b[0])) < 0.04:
                        continue
                found.append(other)
            lookup[row["id"]] = found
    return lookup


def expand(rows, centers, amount=8):
    nearby = adjacent(rows)
    seen = {c["id"] for c in centers}
    extra = []
    # Prefer a continuation of a clipped sentence instead of arbitrary page neighbors.
    for required in (True, False):
        for c in centers:
            for other in nearby.get(c["id"], []):
                if other["id"] in seen:
                    continue
                if required and not (
                    re.search(r"[a-z,]$", c["text"]) or re.search(r"^[a-z]", c["text"])
                ):
                    continue
                seen.add(other["id"])
                extra.append(other)
                if len(extra) >= amount:
                    return extra
                break
    return extra


def pack_text(rows):
    # Preserve column and row boundaries in layout views, while escaping model delimiters.
    return "\n".join(clean(s, 6800) for s in rows.splitlines() if s.strip())


def reading_text(card):
    """Suppress proven citation suffixes in prompts only. Keep the PDF card intact."""
    text = card["text"]
    for ref in reversed(card.get("paragraph_reference_marks", ())):
        if "body_offset" not in ref or "span" not in card:
            continue
        pos = ref["body_offset"] - card["span"][0]
        name, digits = ref["name"], ref["digits"]
        end = pos + len(digits)
        if pos >= len(name) and text[pos - len(name) : end] == name + digits:
            text = text[:pos] + text[end:]
    return text


@dataclass
class Context:
    papers: list
    cards: list
    plan: dict

    def __post_init__(self):
        self.sources = {p["id"]: f"P{i}" for i, p in enumerate(self.papers, 1)}
        self.book = {f"E{i}": e for i, e in enumerate(self.cards, 1)}
        self.codes = {e["id"]: code for code, e in self.book.items()}
        if len(self.codes) != len(self.cards) or any(
            e["paper_id"] not in self.sources for e in self.cards
        ):
            raise ValueError("Ambiguous context")
        self.terms = {k: set(lexical(e["text"])) for k, e in self.book.items()}

    def render(self, codes=None):
        selected = set(codes) if codes is not None else set(self.book)
        by_paper = defaultdict(list)
        for code, e in self.book.items():
            if code not in selected:
                continue
            page = "p." + str(e["page"]) if e.get("page") else "abstract"
            section = " / " + clean(e["section"], 110) if e.get("section") else ""
            if self.plan.get("focus40") and e.get("continues"):
                pairs = [
                    self.codes[k]
                    for k in e["continues"]
                    if self.codes.get(k) in selected
                ]
                if pairs:
                    section += " / sentence continues across " + ", ".join(pairs)
            by_paper[e["paper_id"]].append(
                f"[{code}] {page}{section} | {pack_text(reading_text(e))}"
            )
        sections = []
        for p in self.papers:
            pid = p["id"]
            if pid in by_paper:
                title = (
                    req.display_title(p) if self.plan.get("matrix40") else p["title"]
                )
                head = f"Study {self.sources[pid]} — {clean(title, 250)}"
                if label := self.plan.get("bylines40", {}).get(pid):
                    head += " | " + clean(label, 250)
                sections.append(head + "\n" + "\n".join(by_paper[pid]))
        return "\n\n".join(sections)

    def resolve(self, codes, *, allowed=None):
        if not isinstance(codes, list) or not 1 <= len(codes) <= 5:
            raise ValueError("Missing, excessive or malformed evidence links")
        refs = []
        for c in codes:
            code = c.strip().strip("[]").upper() if isinstance(c, str) else ""
            if code not in self.book or (allowed is not None and code not in allowed):
                raise ValueError("Unknown source code")
            if code not in refs:
                refs.append(code)
        return refs

    def alternatives(self, statement, selected, limit=2):
        required = set(lexical(statement))
        permitted = {self.book[c]["paper_id"] for c in selected}
        candidates = [
            (len(required & terms) / max(1, len(required)), code)
            for code, terms in self.terms.items()
            if code not in selected and self.book[code]["paper_id"] in permitted
        ]
        return [
            code
            for score, code in sorted(candidates, reverse=True)[:limit]
            if score >= 0.15
        ]

    def describe(self, topic):
        asks = req.summary(self.plan, self.papers)
        return f"Question: {clean(topic, 1500)}\nPotential aspects (search aids only; resolve against the question):\n{asks}\n\nEvidence:\n{self.render()}\n\nEnd of sources. Question: {clean(topic, 1500)}"


def pack(client, topic, papers, rows, centers, plan, *, target=9800, neighbors=6):
    """Keep source order in the book. No answer text, coordinates or gold enter selection."""
    if not centers:
        raise ValueError("No ranked evidence")
    ordered = []
    seen = set()
    for item in centers:
        if item["id"] not in seen:
            seen.add(item["id"])
            ordered.append(item)
    if neighbors:
        adjacent_rows = expand(rows, ordered, neighbors)
        if any(row.get("paragraph_id") for row in ordered):
            # Insert siblings of strong hits ahead of the tail, while keeping the facet quota.
            parents = {
                c.get("paragraph_id") for c in ordered[:10] if c.get("paragraph_id")
            }
            siblings = [r for r in adjacent_rows if r.get("paragraph_id") in parents]
            ordered[12:12] = siblings
            ordered.extend(r for r in adjacent_rows if r not in siblings)
        else:
            ordered.extend(adjacent_rows)
    # Bound processing of an unusually large PDF before tokenization.
    while len(ordered) > 1 and sum(len(e["text"]) for e in ordered) > 55000:
        ordered.pop()
    while ordered:
        context = Context(papers, ordered, plan)
        tokens = client.count(
            req.messages("Research evidence", context.describe(topic))
        )
        if tokens <= target:
            return context
        trim = max(1, int(len(ordered) * (1 - target / tokens)))
        keep = len(ordered) - trim
        if keep < 1:
            break
        # Avoid sacrificing a whole paper when a single oversized table consumes most of the input.
        worst = max(range(len(ordered)), key=lambda i: len(ordered[i]["text"]))
        if len(ordered[worst]["text"]) > 3800:
            ordered.pop(worst)
        else:
            ordered = ordered[:keep]
    raise ValueError("No intact passage fits the evidence budget")
