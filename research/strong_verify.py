"""Independent checks on individual attributed assertions, never a pool of several papers."""

import re

from . import facts, semantics, slots


def premise(row, card):
    """Keep a full short citation, including scopes after the matching sentence."""
    text = card["text"]
    if len(text) <= 1120:
        return text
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


def scope(premise, claim):
    # An ablation or control can be named after its description.
    for name in re.findall(
        r"(?i)we (?:call|name|denote) this (?:setting|variant|baseline|control|condition|method) ([\w-]+ [\w-]+)",
        premise,
    ):
        parts = slots.terms(name)
        overlap = parts & slots.terms(claim)
        if overlap and overlap != parts:
            return "insufficient", "引文定义了特定对照或变体，陈述没有保留完整名称"
    if re.search(
        r"(?i)\b(?:both|the two|all (?:two|three)) (?:[\w-]+ ){0,4}(?:studies|papers|works)\b", claim
    ):
        return "insufficient", "一处引文不能同时证明多篇研究的结论"

    # Thousands separators are not new decimal places.
    def number_format(t):
        return re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)

    return semantics.guard(number_format(premise), number_format(claim))


def verify(items, cards, docs, decisions=None):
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
        if item.get("edited"):
            item.pop("editor", None)
        elif decisions and item["id"] in decisions:
            item["editor"] = decisions[item["id"]]
        if item["origin"] == "extract" and semantics.canonical(item["text"]).strip(
            '“”" .'
        ) in semantics.canonical(e["text"]):
            if item.get("editor") is False:
                item.update(status="insufficient", reason="原文可查，复读未确认能回答问题")
            else:
                item.update(status="supported", reason="仅确认原文位置和摘录")
            continue
        title = titles[e["paper_id"]][:180]
        assertion = item["text"]
        focus = premise(item, e)
        # Title identifies the author of 'we'; it cannot supply a missing measurement.
        item.update(passages=[focus])
        status, why = scope(focus, assertion)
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
        body = item["passages"][0]
        words = slots.terms(item["text"])
        overlap = len(words & slots.terms(body)) / max(1, len(words))
        item["term_overlap"] = round(overlap, 4)
        if s[0] >= 0.82:
            status, why = "conflict", "独立蕴涵模型提示可能矛盾，需对照条件"
        elif item.get("editor") is False:
            status, why = "insufficient", "逐句复读无法确认引文切题且支持全部陈述"
        elif item.get("editor") and s[1] < 0.65 and s[0] < 0.20 and overlap >= 0.50 and len(words) >= 3:
            status, why = "supported", "来源条件及逐句模型复读通过，独立蕴涵不确定，建议核对原文"
        elif s[1] < 0.65:
            status, why = "insufficient", "原文可查，但语义支持未达到阈值"
        else:
            status, why = "supported", "通过独立语义、归属与数值条件检查"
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
