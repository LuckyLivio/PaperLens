"""Recover explicit parameter assignments from the live PDF blocks, keeping their exact locator."""

import re

from . import facts, slots
from .documents import key

SETTING = re.compile(
    r"\b(?:defaults?|standard|by convention|unless (?:otherwise|specified)|typically|normally)\b", re.I
)
ASSIGN = re.compile(
    r"\b(?:set|use[sd]?|fix(?:ed)?|choose|chosen|select(?:ed)?|adopt(?:ed)?|takes?|specified|equal(?:s)?|segmented)\b|=",
    re.I,
)


def best(plan, paper):
    if not plan["numeric"] or not paper.get("blocks"):
        return None
    question = slots.terms(plan["search"])
    names = slots.terms(" ".join(plan["entities"]))
    query = question - names
    focus = bool(SETTING.search(plan["search"]))
    found = []
    for e in paper["blocks"]:
        if not e.get("page") or e["kind"] != "text":
            continue
        for text in facts.lines(e):
            if not slots.measurement(text):
                continue
            matches = slots.terms(text) & question
            setup = bool(SETTING.search(text))
            if len(matches) < 2 or not matches & query or not (setup or ASSIGN.search(text)):
                continue
            score = len(matches) + 3 * (focus and setup) + int(bool(names & matches)) - len(text) / 280
            found.append((score, e, text, setup))
    if not found:
        return None
    _, block, text, explicit = max(found, key=lambda x: x[0])
    return dict(evidence=block, premise=text, explicit=focus and explicit)


def supplement(plan, phase, fields, papers):
    """Protect direct, explicitly requested defaults if a selector preferred background.
    A source quotation carries no inference about comparability or measured superiority.
    """
    if phase["missing"]:
        return phase
    rows = list(phase["ledger"])
    for p in papers:
        pid = p["id"]
        entry = fields.get(pid)
        if not entry or not entry["explicit"]:
            continue
        text = entry["premise"]
        e = entry["evidence"]
        candidates = [i for i, r in enumerate(rows) if pid == r["paper_id"]]
        if not candidates or any(rows[i]["premise"] == text for i in candidates):
            continue
        i = candidates[-1]
        rows[i] = dict(
            id=key("atom", pid, e["id"], text),
            paper_id=pid,
            title=p["title"],
            evidence_id=e["id"],
            premise=text,
            version=e.get("version", 1),
            slot_ids=[s["id"] for s in plan["slots"] if slots.terms(s["query"]) & slots.terms(text)],
            order=rows[i]["order"],
            fallback=True,
            parameter_excerpt=True,
        )
    return phase | dict(ledger=rows)
