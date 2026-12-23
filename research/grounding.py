"""Check one attributed English statement against one precise source excerpt.

All deterministic checks are vetoes. The existing NLI threshold applies to the
whole sentence and to each separable assertion, against the same premise.
"""

import re
import unicodedata
from collections import Counter

from . import semantics as sem

_DATE = re.compile(r"\b(?:19|20)\d{2}\b")
_SPLIT = re.compile(r"\b(train(?:ing)?|validation|dev|test|held[- ]out)\s+(?:set|split|data(?:set)?)\b")
_WHEN = re.compile(r"\b(before|after|during)\s+(?:the\s+)?(training|evaluation|inference|deployment)\b")
_ENTITY = re.compile(r"\b(?:[A-Z][A-Z0-9]{1,}|[A-Za-z]*[a-z][A-Z][A-Za-z0-9]*|[A-Z][a-z]+\d+)\b")
_UNIT_NAMES = {"ms", "gb", "gib", "mb", "fps", "hz", "khz", "usd", "ai", "id", "f1", "miou", "iou"}
_DIMENSION = re.compile(r"\b(?:memory|energy|power|runtime|success rate|parameter count|loss)\b")
_DECREASE = re.compile(r"\b(?:decreas|reduc|lower|minimiz|drop)\w*\b")
_INCREASE = re.compile(r"\b(?:increas|improv|rais|maximiz|boost)\w*\b")
_APPROX = re.compile(r"\b(?:approximately|nearly|roughly|almost|about)\b")
_LABEL = re.compile(r"\b(?i:paper|source|study)\s+([A-Z]|\d+)\b")
_VERB = (
    r"(?:is|are|was|were|has|have|had|can|may|might|did|does|do|"
    r"(?:introduc|propos|demonstrat|decreas|reduc|increas|improv|us|achiev|"
    r"requir|reach|report|contain|outperform|train|predict|show|reach|yield|support|"
    r"produc|perform|run|record|assign|output|fail|result|lead)(?:e|es|s|d|ed)?)"
)
_PREDICATE = re.compile(r"\b" + _VERB + r"\b", re.IGNORECASE)
_SENTENCES = re.compile(r"(?<=[!?;])\s+|(?<=\.)\s+(?=[A-Z])")
_JOIN = re.compile(r"((?:,\s*|\s+)\b(?:and|but|whereas|while|yet)\s+)", re.IGNORECASE)


def _verdict(status, reason, nli=None):
    return {"status": status, "reason": reason, "nli": nli}


def _clean(value):
    return " ".join(unicodedata.normalize("NFKC", value).split())


def _facts(text):
    """Split only predicates, keeping shared subjects and never simplifying the full test."""
    facts = []
    for sentence in _SENTENCES.split(text):
        parts = _JOIN.split(sentence)
        current = parts[0]
        for join, part in zip(parts[1::2], parts[2::2], strict=True):
            left = _PREDICATE.search(current)
            right = _PREDICATE.search(part)
            if not left or not right:
                current += join + part
                continue
            facts.append(current.strip())
            current = part if right.start() else current[: left.start()] + part
        if current.strip():
            facts.append(current.strip())
    return list(dict.fromkeys([text, *facts])) if len(facts) > 1 else [text]


def _entities(text):
    # Aggregate F1 suffixes and device identifiers have their own comparisons.
    scrubbed = sem.DEVICE.sub(" ", text)
    return {
        sem.canonical(x)
        for x in _ENTITY.findall(scrubbed)
        if x.casefold() not in _UNIT_NAMES and not sem.METRICS.fullmatch(sem.canonical(x))
    }


def _metrics(text):
    return set(sem.METRICS.findall(text)) | set(_DIMENSION.findall(text))


def _negated(text):
    """Keep the immediate predicate bound to its negation."""
    return {
        m[1][:5]
        for m in re.finditer(
            r"\b(?:not|never|cannot|didn't|doesn't|failed to|fails to)\s+(?:always\s+)?([a-z]{4,})", text
        )
    }


def _numeric_change(p, c):
    a, b = sem.numbers(p), sem.numbers(c)
    if not b:
        return None
    if len(a) == len(b) and a != b and Counter(a) == Counter(b):
        # A restatement may legitimately reorder clauses. Only call it a
        # contradiction when values move between otherwise matching slots.
        def suffixes(text):
            text = sem.DEVICE.sub(" ", text)
            for match in sem.NUM.finditer(text):
                words = re.findall("[a-z]+", text[match.end() :])[:3]
                yield set(words) - {"and", "the", "of", "in"}

        same_roles = all(
            x == y or left & right for x, y, left, right in zip(a, b, suffixes(p), suffixes(c), strict=True)
        )
        if sem.NUM.sub("#", p) == sem.NUM.sub("#", c) or same_roles:
            return _verdict("conflict", "同一实验中数值与对应位置互换")
        return _verdict("insufficient", "多项数值顺序改变，无法逐项确认对应关系")
    if not set(b) <= set(a):
        if not a or len(b) > len(a):
            return _verdict("insufficient", "新增测量值没有对应原文")
        if _DATE.search(p) and not set(a) - set(_DATE.findall(p)):
            return _verdict("insufficient", "引文只有年份，缺少所述测量值")
    return None


def _veto(premise, claim):
    p, c = sem.canonical(premise), sem.canonical(claim)
    for pattern in (_DATE, _SPLIT, _WHEN):
        if not set(pattern.findall(c)) <= set(pattern.findall(p)):
            return _verdict("insufficient", "时间或实验阶段没有同条件依据")
    for scope in (sem.devices, sem.limits, sem.datasets):
        if not scope(c) <= scope(p):
            return _verdict("insufficient", "原文未给出相同设备、子任务或数据集条件")
    if not _metrics(c) <= _metrics(p):
        return _verdict("insufficient", "所述指标或聚合方式没有对应测量")
    if _APPROX.search(p) and not _APPROX.search(c) and re.search(r"\b(?:exact(?:ly)?|all|every)\b", c):
        return _verdict("insufficient", "近似或部分保证被改为精确或全称断言")
    changed = _numeric_change(p, c)
    if changed:
        return changed
    status, reason = sem.guard(premise, claim)
    if status:
        return _verdict(status, reason)
    opposite = (_INCREASE.search(p) and not _DECREASE.search(p) and _DECREASE.search(c)) or (
        _DECREASE.search(p) and not _INCREASE.search(p) and _INCREASE.search(c)
    )
    if opposite and not (sem.NEG.search(c) or sem.NEG.search(p)):
        return _verdict("conflict", "同一指标的变化方向相反")
    for negative, positive in ((p, c), (c, p)):
        for stem in _negated(negative) - _negated(positive):
            if re.search(r"\b" + re.escape(stem) + r"[a-z]*\b", positive):
                return _verdict("conflict", "谓词的否定极性相反")
    return None


def _prepare(row):
    if not all(
        isinstance(row.get(k), str) and row[k].strip()
        for k in ("paper_id", "source_id", "evidence_id", "premise", "text")
    ):
        return _verdict("insufficient", "缺少文献、引文标识、原句或结论"), []
    if row["paper_id"] != row["source_id"]:
        return _verdict("insufficient", "所引原文与被归因论文不一致"), []
    text, premise = row["text"].strip(), row["premise"].strip()
    if len(text) > 900 or len(premise) > 1600:
        return _verdict("insufficient", "请拆成短句并引用精确原文"), []
    if len(set(_LABEL.findall(text))) > 1:
        return _verdict("insufficient", "单条引文不能为多个来源共同背书"), []
    names = _entities(premise) | _entities(str(row.get("title") or ""))
    # A neighbouring sentence may disambiguate a name, not add a measurement.
    if re.search(r"\b(?:it|we|ours?|this|these)\b", premise, re.IGNORECASE):
        names |= _entities(str(row.get("context") or "")[:600])
    if not _entities(text) <= names:
        return _verdict("insufficient", "结论中的具名对象未在所属来源中确认"), []
    facts = _facts(text)
    if len(facts) > 8:
        return _verdict("insufficient", "断言过多，请拆分后逐条引用"), []
    for fact in facts:
        veto = _veto(premise, fact)
        if veto:
            return veto, []
    return None, [(premise, fact) for fact in facts]


def ground(rows: list[dict], *, nli=True) -> list[dict]:
    """Return one decision per row, in input order. No cross-source premise pooling."""
    prepared = [_prepare(r) for r in rows]
    pairs = list(dict.fromkeys(pair for _, group in prepared for pair in group))
    predictions = {}
    if nli and pairs:
        try:
            predictions = dict(zip(pairs, sem.predict(pairs), strict=True))
        except (OSError, RuntimeError, ValueError, ImportError):
            # Unavailable verification must not silently accept a paraphrase.
            predictions = {}
    results = []
    for decision, group in prepared:
        if decision:
            results.append(decision)
        elif not nli and _clean(group[0][0]) == _clean(group[0][1]):
            results.append(_verdict("supported", "同一来源的完整原句逐字一致，未运行语义模型"))
        elif not predictions:
            results.append(_verdict("insufficient", "未完成独立语义核验"))
        else:
            outcomes = [sem.verdict(p, c, predictions[p, c]) for p, c in group]
            score = min(float(predictions[pair][1]) for pair in group)
            status, reason = next(
                (v for v in outcomes if v[0] != "supported"),
                ("supported", "来源匹配，整句及各项事实均通过原文语义核验"),
            )
            results.append(_verdict(status, reason, score))
    return results
