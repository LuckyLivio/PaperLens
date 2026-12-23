"""Published-answer checks shared by both native evaluation arms."""

import re
from collections import defaultdict

from general_eval.metrics import NEGATION, has, norm

from .numbers import (
    NEGATED,
    SPREAD,
    amounts,
    anchor,
    clean,
    measure,
    result_mentions,
    validate_calculation,
)
from .source import SourcePool, parts

# Corrections must be made in evidence-linked prose. Explicit denial or a
# correction in the source language counts. A review status never does.
CORRECTION = re.compile(
    r"\b(?:no|not|never|false|incorrect|cannot|can't|doesn't|isn't|wasn't|didn't|"
    r"contradict\w*|reject\w*|refut\w*|inconsistent|disagree\w*|unsupported|misleading|"
    r"unjustified|invalid|wrong|mistaken|remains unclear|instead|rather than)\b|"
    r"并非|并不|不是|不对|不正确|不成立|不同意|不一致|不支持|不符合|不能|无法推出|错误|矛盾|相悖|尚不明确|没有证据|应为"
)
UNAVAILABLE = re.compile(
    r"\b(?:insufficient|unavailable|unreported|missing|no evidence|not (?:enough|reported|given|provided|available|measured)|"
    r"cannot (?:be )?(?:infer|determine|compute|derive|quantify|establish|estimate|answer)|"
    r"no (?:\w+[ -]){0,8}(?:data|report|evidence|result|comparison|measurement|information|figures?|numbers?)|"
    r"(?:do|does|did|is|are|was|were) not (?:\w+ ){0,3}(?:report|provide|support|include|contain|measure|specify|establish|permit|give)|"
    r"(?:lack|lacks|neither)\b)|"
    r"证据不足|依据不足|信息不足|数据不足|无法(?:据此|直接|可靠)?(?:算出|计算|回答|推断|推出|比较|确定|得出|估算|量化|判断|给出)|"
    r"缺[少乏失]|不足以|无从|没有(?:给出|报告|提供|列出|可供|足够|可比)|未(?:见|报告|给出|提供|列出|测量|披露)|不能(?:计算|推断|确定|比较)"
)
SCOPE = re.compile(
    r"\b(?:sources?|papers?|articles?|stud(?:y|ies)|evidence|documents?|corpus|reports?|provided|selected|available|supplied|materials?)\b"
    r"|文献|资料|证据|材料|论文|原文|研究|所选|给定|来源|文档|文章|语料"
)
FAILURE = re.compile(
    r"(?:parse|parsing|model|generation|loading|runtime|server|inference|review|verification) (?:failed|failure|error)|"
    r"\b(?:timeout|exception|truncated|empty output|out of memory|invalid json)\b|"
    r"无法解析|未获得可解析|未生成|没有生成|未通过核验|未能生成|生成失败|回退失败|核验失败|解析失败|超时|模型加载|输出为空|引文定位失败"
)


def visible_claims(row):
    return [
        x
        for x in row.get("insights", []) or []
        if str(x.get("text") or "").strip()
        and (
            (x.get("status") == "supported" and x.get("origin") != "gap")
            or (x.get("origin") == "gap" and x.get("status") == "insufficient")
        )
    ]


def explicit_refusal(gaps, assertions):
    if assertions or not gaps:
        return False
    lines = [clean(x["text"]) for x in gaps]
    if any(FAILURE.search(t) for t in lines):
        return False
    return any(
        len(t) >= 8
        and UNAVAILABLE.search(t)
        and SCOPE.search(t + " " + clean(g.get("scope", "")))
        for t, g in zip(lines, gaps, strict=True)
    )


def axis_words(label):
    return [x for x in parts(label) if len(x) >= 2 and not x[0].isdigit()]


def conflicting_labels(t, targets, content, value):
    """Conservative local check for a value attached to a sibling row or column."""
    prefix = content[: value.start]
    group = [
        other
        for other in targets
        if other.ref["paper_id"] == t.ref["paper_id"]
        and other.ref["page"] == t.ref["page"]
        and other.loc.get("table") == t.loc.get("table")
    ]
    for axis in ("row", "column"):
        wanted = set(axis_words(getattr(t, axis)))
        other = set().union(*(axis_words(getattr(x, axis)) for x in group)) - wanted
        if not other:
            continue
        matches = []
        for term in wanted | other:
            phrase = re.escape(clean(term)).replace(r"\ ", r"\s*")
            for match in re.finditer(
                r"(?<![a-z0-9_+])" + phrase + r"(?![a-z0-9_])", prefix
            ):
                matches.append((match.start(), match.end(), term))
        if matches:
            _, end, term = max(matches)
            tail = prefix[end:]
            if (
                term in other
                and not re.search(r"[,;。!?]|\.\s", tail)
                and len(tail) < 40
            ):
                return True
            if term in wanted:
                seen = {(v.number, v.unit) for v in amounts(tail)}
                if any(
                    getattr(x, axis) != getattr(t, axis)
                    and (prior := measure(x.ref))
                    and (prior.number, prior.unit) in seen
                    and (prior.number, prior.unit) != (value.number, value.unit)
                    for x in group
                ):
                    return True
    return False


ARITHMETIC_ONLY = re.compile(
    r"\b(?:the|a|an|of|is|are|was|were|to|and|for|table|answer|compute[ds]?|calculation|"
    r"result|input|value|equals?|difference|change|total|sum|ratio|mean|average|relative|"
    r"absolute|percentage|percent|improvement|speedup|product|quotient|faster|minus|plus|"
    r"divided|by|from|new|old|before|after|values|respectively|factor|increase|decrease)\b|"
    r"计算|算式|结果|数值|输入|原值|新值|旧值|分别|差值|变化量?|合计|总计|相对|绝对|"
    r"变化|占比|平均值?|均值|倍数|加速|减去|除以|乘以|乘积|提高|下降|降低|百分点|差异|等于|可得"
)


def has_subject(content, values):
    """A formula without an identified quantity cannot substitute for its premises."""
    residual = content
    for value in reversed(values):
        residual = residual[: value.start] + " " + residual[value.end :]
    residual = ARITHMETIC_ONLY.sub(" ", residual)
    return bool(re.search(r"[a-z\u4e00-\u9fff]{2}|[a-z]\s*[:=]", residual))


def raw_positions(target, targets, text):
    """Source measurements must be present in a visible statement in the right units."""
    expected = measure(target.ref)
    if expected is None:
        return []
    content = clean(text)
    results = []
    quantities = list(amounts(content))
    if not has_subject(content, quantities):
        return []
    for value in quantities:
        if value.number != expected.number or value.unit != expected.unit:
            continue
        left = content[: value.start]
        if (
            NEGATED.search(left)
            or SPREAD.search(left)
            or conflicting_labels(target, targets, content, value)
            or (
                target.axis_check
                and target.axis_check.contradicts(left, content[value.end :])
            )
        ):
            continue
        results.append(value)
    return results


def text_hit(target, text):
    content = clean(text)
    if not anchor(content, target.ref):
        return False
    # An isolated answer word, e.g. a list of numbers with no relation,
    # is not sufficient evidence of an answer in the published claim.
    return any(
        clean(key) != content.strip(".,:;。 ") and len(content) > len(clean(key)) + 2
        for key in (target.ref["answer"], *target.ref["aliases"])
        if clean(key) in content
    ) or bool(re.search(r"[\u4e00-\u9fff]{3,}", content))


class Scorer:
    """Attach evidence by stable document mapping and evaluate only visible text."""

    def __init__(self, questions, papers, locators):
        self.questions = {q["id"]: q for q in questions}
        if len(self.questions) != len(questions):
            raise ValueError("Duplicate question")
        self.pool = SourcePool(papers)
        lookup = {(l["id"], l["ref"]): l for l in locators}
        if len(lookup) != len(locators):
            raise ValueError("Duplicate locator")
        self.labels = {}
        self.exact = {}
        for qid, q in self.questions.items():
            refs = q["refs"]
            if (q["kind"] == "unanswerable") != (not refs):
                raise ValueError("Inconsistent reference count")
            if (
                not {r["paper_id"] for r in refs}
                <= set(q["paper_ids"])
                <= set(self.pool.papers)
            ):
                raise ValueError("Question outside paper group")
            self.labels[qid] = [
                self.pool.target(r, lookup[qid, i]) for i, r in enumerate(refs)
            ]
            self.exact[qid] = [
                validate_calculation(c, refs) for c in q.get("calculations", [])
            ]

    def targets(self, qid, evidence, mapping):
        """All card IDs, with sorted unique reference indices, including empty lists."""
        return self.pool.links(
            self.questions[qid], self.labels[qid], evidence, mapping
        )[0]

    def score(self, row):
        qid = row["id"]
        q = self.questions[qid]
        error = row.get("error")
        reason = []
        if error:
            reason.append("execution_error")
        if row.get("topic", q["topic"]) != q["topic"]:
            reason.append("question_mismatch")
        failed = bool(reason)
        evidence = [] if failed else row.get("evidence") or []
        mapping = row.get("mapping") or {}
        assertions = [] if failed else visible_claims(row)
        gaps = [c for c in assertions if c.get("origin") == "gap"]
        assertions = [c for c in assertions if c.get("origin") != "gap"]
        refusal = explicit_refusal(gaps, assertions)
        targets = self.labels[qid]
        links, legacy, valid = self.pool.links(q, targets, evidence, mapping)
        results = q.get("calculations", [])
        source_mentions = defaultdict(set)
        direct = []
        trace = []
        strict_hits = set()
        old_hits = set()
        correction = False
        old_correction = False
        bad_links = []
        for index, claim in enumerate(assertions):
            text = claim["text"]
            eids = tuple(dict.fromkeys(claim.get("evidence_ids") or []))
            legacy_ids = {j for eid in eids for j in legacy.get(eid, ())}
            old = {
                j
                for j in legacy_ids
                if any(
                    has(norm(text), key)
                    for key in [targets[j].ref["answer"], *targets[j].ref["aliases"]]
                )
            }
            old_hits.update(old)
            old_correction |= bool(old and NEGATION.search(norm(text)))
            linked = {j for eid in eids for j in links.get(eid, ())}
            direct.append(linked)
            if not eids or any(eid not in valid for eid in eids):
                bad_links.append(index)
            grounded = set()
            for j in linked:
                t = targets[j]
                if "table" in t.loc:
                    positions = raw_positions(t, targets, text)
                    if positions:
                        source_mentions[j].update(
                            (index, v.start, v.end) for v in positions
                        )
                        grounded.add(j)
                elif text_hit(t, text):
                    grounded.add(j)
                    source_mentions[j].add((index, -1, -1))
            correction |= bool(grounded and CORRECTION.search(clean(text)))
            strict_hits.update(grounded)
            trace.append(
                {
                    "claim": index,
                    "linked": sorted(linked),
                    "hits": sorted(grounded),
                    "legacy_hits": sorted(old),
                }
            )
        calc_hits = []
        used = set()
        for k, (c, exact) in enumerate(zip(results, self.exact[qid], strict=True)):
            needed = set(c["refs"])
            if not needed <= strict_hits:
                continue
            for index, claim in enumerate(assertions):
                if not needed <= direct[index]:
                    continue
                witnesses = [
                    (index, v.start, v.end)
                    for v in result_mentions(claim["text"], c, exact)
                ]
                witness = next(
                    (
                        w
                        for w in witnesses
                        if w not in used
                        and all(source_mentions[j] - {w} for j in needed)
                    ),
                    None,
                )
                if witness is not None:
                    used.add(witness)
                    calc_hits.append(k)
                    break
        if not targets:
            complete = refusal
            old_complete = bool(gaps and not assertions)
            if not refusal:
                reason.append("no_explicit_refusal")
        else:
            if not assertions:
                reason.append("no_supported_claim")
            if bad_links:
                reason.append("unresolved_citation")
            if len(strict_hits) != len(targets):
                reason.append("missing_fact")
            if len(calc_hits) != len(results):
                reason.append("missing_calculation")
            if q["kind"] == "conflict" and not correction:
                reason.append("no_explicit_correction")
            complete = not reason
            old_complete = len(old_hits) == len(targets) and (
                q["kind"] != "conflict" or old_correction
            )
        return {
            "complete": int(complete and not failed),
            "legacy_complete": int(old_complete and not failed),
            "hits": sorted(strict_hits),
            "legacy_hits": sorted(old_hits),
            "calculation_hits": calc_hits,
            "refusal": bool(refusal),
            "correction": bool(correction),
            "reasons": reason,
            "unresolved_claims": bad_links,
            "trace": trace,
        }
