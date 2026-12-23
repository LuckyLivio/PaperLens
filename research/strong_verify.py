"""Independent checks on individual attributed assertions, never a pool of several papers."""

import re

from . import facts, semantics, slots


def premise(row, card):
    """Keep the smallest local window that covers the named conditions and measurements."""
    text = card["text"]
    claim = row["text"]
    focus = slots.terms(claim)
    quantities = set(semantics.numbers(claim))
    pieces = [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", text) if s.strip()]
    if not pieces or card["kind"] == "table":
        return text[:1400]
    windows = []
    for i in range(len(pieces)):
        for n in (1, 2, 3):
            candidate = " ".join(pieces[i : i + n])
            if candidate not in text or len(candidate) > 1400:
                continue
            shared = focus & slots.terms(candidate)
            score = len(shared) + 4 * len(quantities & set(semantics.numbers(candidate))) - 0.25 * n
            windows.append((score, candidate))
    return max(windows, key=lambda x: x[0])[1] if windows else text[:1400]


def verify(items, cards, docs):
    lookup = {e["id"]: e for e in cards}
    titles = {p["id"]: p["title"] for p in docs}
    checked = []
    pairs = []
    queue = []
    for original in items:
        item = dict(original)
        checked.append(item)
        if item["origin"] == "gap":
            continue
        eid = item["evidence_ids"][0]
        e = lookup.get(eid)
        if not e or [e["paper_id"]] != item["dependencies"] or item["passages"][0] not in e["text"]:
            item.update(status="insufficient", locator=False, reason="引文或归属已失效")
            continue
        if item["origin"] == "extract" and semantics.canonical(item["text"]).strip(
            '“”" .'
        ) in semantics.canonical(e["text"]):
            item.update(status="supported", reason="仅确认原文位置和摘录")
            continue
        title = titles[e["paper_id"]][:180]
        assertion = item["text"]
        focus = premise(item, e)
        # Title identifies the author of 'we'; it cannot supply a missing measurement.
        item.update(passages=[focus])
        status, why = semantics.guard(focus, assertion)
        if status:
            item.update(status=status, reason=why)
            continue
        pairs.append((title + ". " + focus, assertion))
        queue.append(item)
    try:
        scores = semantics.predict(pairs)
    except (RuntimeError, ImportError, OSError, ValueError):
        scores = []
    for i, item in enumerate(queue):
        if i >= len(scores):
            item.update(status="insufficient", reason="未完成独立语义检查")
            continue
        s = scores[i]
        status, why = semantics.verdict(item["passages"][0], item["text"], s)
        item.update(status=status, reason=why, nli=round(s[1], 5), contradiction=round(s[0], 5))
    return checked


def validate(plan, items, ev, docs):
    return verify(items, ev, docs)


def with_gaps(topic, items, gaps):
    if gaps:
        return items + [facts.gap(topic, "证据不足 · " + " / ".join(gaps[:3]))]
    if not items:
        return [facts.gap(topic, "未获得可解析、可定位的回答。")]
    return items
