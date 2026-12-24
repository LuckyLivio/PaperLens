"""Bounded second-pass evidence selection for cross-study and dated observations."""

from __future__ import annotations

import re
from datetime import date

from . import claims, context, verify
from .retrieval import lexical

MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
MONTH = "|".join(MONTHS)
CALENDAR = re.compile(
    rf"(?<!\d)(?:(?P<year>\d{{4}})\s*年\s*(?P<m>\d{{1,2}})\s*月\s*(?P<d>\d{{1,2}})\s*日"
    rf"|(?P<month>{MONTH})\s+(?P<day>\d{{1,2}}),?\s+(?P<y>\d{{4}})(?!\d)"
    rf"|(?P<dd>\d{{1,2}})\s+(?P<mm>{MONTH})\s+(?P<yy>\d{{4}})(?!\d))",
    re.IGNORECASE,
)


def calendar_dates(text):
    dates = set()

    def replace(match):
        try:
            month = match["month"] or match["mm"]
            value = date(
                int(match["year"] or match["y"] or match["yy"]),
                MONTHS.index(month.title()) + 1 if month else int(match["m"]),
                int(match["day"] or match["dd"] or match["d"]),
            )
        except ValueError:
            return match[0]
        dates.add(value)
        return " "

    return CALENDAR.sub(replace, text), dates


def align_dates(source, statement):
    """Compare complete dates atomically, never mix months and days across observations."""
    remaining, required = calendar_dates(statement)
    if not required:
        return source, statement, False
    prose, observed = calendar_dates(source)
    return prose, remaining, not required <= observed


def unique_measurement(cards, item):
    """Require a single directly cited passage with all quantities in one sentence."""
    if (
        item["kind"] != "reported"
        or len(cards) < 2
        or len({c["paper_id"] for c in cards}) != 1
        or any(c["kind"] != "text" for c in cards)
    ):
        return None
    required = set(verify.quantities(item["text"]))
    if not required or all(1800 <= x <= 2199 and x == int(x) for x, _ in required):
        return None
    matches = [
        c
        for c in cards
        if any(
            required <= set(verify.quantities(line))
            for line in context.sentences(c["text"])
        )
    ]
    return matches if len(matches) == 1 else None


def bridge(proposal, reviewed, ctx):
    """A proposed comparison edit can miss a qualifier already supported separately."""
    if (
        not proposal
        or len(proposal["dependencies"]) < 2
        or proposal["kind"] not in {"difference", "joint", "incomparable", "inference"}
    ):
        return proposal
    cards = [ctx.book[ctx.codes[eid]] for eid in proposal["evidence_ids"]]
    dimensions = set(proposal["dimension_ids"])
    wanted = set(lexical(proposal["text"]))
    original = len(cards)
    for sibling in reviewed:
        if (
            sibling["status"] != "supported"
            or sibling["kind"] != "reported"
            or len(sibling["dependencies"]) != 1
            or sibling["paper_id"] not in proposal["dependencies"]
            or not dimensions.intersection(sibling["dimension_ids"])
        ):
            continue
        terms = wanted.intersection(lexical(sibling["text"]))
        for c in cards:
            if c["paper_id"] == sibling["paper_id"]:
                terms.difference_update(lexical(c["text"]))
        for eid in sibling["evidence_ids"]:
            if len(cards) >= 5:
                break
            card = ctx.book[ctx.codes[eid]]
            added = terms.intersection(lexical(card["text"]))
            if added and card not in cards:
                cards.append(card)
                terms.difference_update(added)
    if len(cards) == original:
        return proposal
    try:
        return claims.bind(
            proposal["question"],
            ctx.papers,
            proposal["text"],
            cards,
            kind=proposal["kind"],
            writer=proposal["writer"],
            dimensions=proposal["dimension_ids"],
            condition=proposal["condition"],
            reason="对照同一要点各方的直接原文，待复核",
        )
    except (TypeError, ValueError):
        return proposal
