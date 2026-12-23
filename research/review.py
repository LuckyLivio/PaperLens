"""Optional facet-specific writing plan, evaluated separately from the locked core."""

import itertools
import re
from collections import defaultdict

from langgraph.types import Command

from . import intent, reading, synthesis
from .checks import words

# Each comparison must have explicit evidence from two different publications.
AXES = {
    "method": (
        "方法与前提",
        reading.CATEGORIES["方法"] + r"|\b(?:uses?|via|construct\w*|based on)\b",
        "Contrast the actual techniques. Keep their inputs and assumptions distinct.",
    ),
    "setup": (
        "实验条件",
        reading.CATEGORIES["实验条件"] + r"|\b(?:participants|settings?|evaluated on)\b",
        "Describe the respective data or test conditions without assuming the studies used identical setups.",
    ),
    "results": (
        "主要发现",
        reading.CATEGORIES["实验结果"] + r"|\b(?:reduce\w*|demonstrate\w*|find|show\w*)\b",
        "Give the findings in their own experimental settings. Preserve exact figures. Do not rank methods across studies.",
    ),
    "limits": (
        "适用边界",
        reading.CATEGORIES["局限"] + r"|\b(?:limited|underperform\w*|except|only if)\b",
        "State the restrictions the authors explicitly report. Avoid implying a contradiction.",
    ),
}


def facets(topic):
    order = []
    if intent.LIMIT.search(topic) or intent.ALWAYS.search(topic) or intent.CONFLICT.search(topic):
        order.append("limits")
    if intent.NUMBER.search(topic) or intent.SPEED.search(topic) or intent.QUALITY.search(topic):
        order.append("results")
    if re.search("dataset|benchmark|condition|setup|setting|评测|条件|数据集", topic, re.IGNORECASE):
        order.append("setup")
    return list(dict.fromkeys(order + ["method", "results", "setup", "limits"]))


def eligible_lines(e):
    if e["kind"] != "abstract" and not reading.eligible(e):
        return
    for t in synthesis.sentences(e["text"]):
        if len(t) > 395 or len(words(t)) < 5 or not re.search(r"[.!?]$", t):
            continue
        if re.match(r"(?i)^(?:Figure|Table|In Fig|In Table|These|They|This|It|References)\b", t):
            continue
        if re.search(r"(?i)et al[.,]|arxiv:|doi.org|proceedings of|https?://", t):
            continue
        yield t


def extra_tasks(s):
    plan = s["analysis"]["synthesis_plan"]
    if plan["missing"] or plan["measurements"] or not plan["tasks"]:
        return []
    topic = s["topic"]
    if s["settings"].get("model") and s.get("queries"):
        topic = " ".join(s["queries"])[:400]
    papers = {p["id"]: p["title"] for p in s["papers"]}
    pool = defaultdict(list)
    for ix, e in enumerate(s["evidence"]):
        pid = e["paper_id"]
        title = papers[pid]
        for t in eligible_lines(e):
            score = intent.similarity(topic, t)
            relevance = score + 0.45 * intent.similarity(topic, title)
            if not relevance and e.get("cosine", 0) < 0.5:
                continue
            score = relevance + 1 / (ix + 1) + 3 * e.get("cosine", 0)
            if re.search(r"\b(?:our|we)\b", t, re.IGNORECASE):
                score += 2
            if e["kind"] == "abstract" or e.get("page") == 1:
                score += 1
            axes = {axis for axis, (_, rx, _) in AXES.items() if re.search(rx, t, re.IGNORECASE)}
            row = {"id": e["id"], "text": t, "paper": pid, "title": title[:105]}
            pool[pid].append((score, axes, row))

    for group in pool.values():
        group.sort(key=lambda item: -item[0])
    selected = sorted(pool, key=lambda pid: -pool[pid][0][0])[:3]
    if len(selected) < 2:
        return []
    out = []
    used = set()
    for axis in facets(topic):
        label, _, instruction = AXES[axis]
        groups = []
        for pid in selected:
            item = next(
                (r for _, tags, r in pool[pid] if axis in tags and r["text"] not in used),
                None,
            )
            if item:
                groups.append([item])
        if len(groups) < 2:
            continue
        used.update(g[0]["text"] for g in groups)
        scope = " / ".join(g[0]["title"][:47] for g in groups)
        task = synthesis.unit(
            "review-" + axis,
            label + "对照",
            groups,
            topic + "\nFocus only on this aspect. " + instruction,
            scope,
        )
        out.append(task)
        if len(out) == 2:
            break
    # Give each focal source its own short claim and a single, auditable premise.
    for pid in selected:
        best = next(
            (v for v in pool[pid] if v[2]["text"] not in used and v[0] >= pool[pid][0][0] * 0.75),
            pool[pid][0],
        )
        _, tags, row = best
        label = next((AXES[x][0] for x in facets(topic) if x in tags), "研究依据")
        out.append(
            synthesis.unit(
                "source-" + pid,
                label + " · 单篇归纳",
                [[row]],
                "Summarize this paper's contribution relevant to the following question. "
                "Use only this source. State one supported fact including exact figures if available. "
                "Do not answer for other studies.\n" + topic,
                row["title"],
            )
        )
    return out


def complete_excerpt(text):
    return bool(re.search(r"[.!?][’”\x22)]?$", text.strip())) and not re.search(
        r"(?i)(?:^|\s)(?:figure|table)\s+\d+\.", text
    )


def extend(s):
    plan = s["analysis"]["synthesis_plan"]
    tasks = plan["tasks"]
    extras = extra_tasks(s)
    if not extras:
        return {}
    # Partial PDF lines and headings have locators but are not self-contained findings.
    tasks = [t for t in tasks if t["origin"] != "extract" or complete_excerpt(t["text"])]
    total = dict(plan, tasks=tasks[:1] + extras + tasks[1:])
    return {"analysis": dict(s["analysis"], synthesis_plan=total)}


def prepare(s, node):
    """Submit a deterministic update on resume, before writing consumes a token."""
    if node == "supervisor" and s["settings"].get("review") and s["settings"].get("generative"):
        checked = attribution(s, s)
        return Command(update=checked) if checked else None
    if node == "writing" and s["settings"].get("review") and s["settings"].get("generative"):
        if s["budget"]["max_tokens"] - s["budget"]["tokens"] < 5700:
            return None
        changes = extend(s)
        if changes:
            return Command(update=changes)
    return None


def cross_assigned(row, owners):
    """Look for a repeated object carried across clauses into the wrong source."""
    texts = defaultdict(list)
    for eid, passage in zip(row["evidence_ids"], row.get("passages", [])):
        texts[owners[eid]].append(passage)
    if len(texts) < 2:
        return False
    fragments = re.split(r"(?i)\b(?:whereas|while|but|however)\b|[;.]\s+", row["text"])
    grouped = []
    for clause in fragments:
        labels = re.findall(r"(?i)\bpaper ([a-z])\b", clause)
        anchor = set(intent.names(clause))
        owners_mentioned = set()
        for index, (pid, context) in enumerate(texts.items()):
            if chr(97 + index) in [l.lower() for l in labels] or anchor.intersection(
                intent.names(" ".join(context))
            ):
                owners_mentioned.add(pid)
        if len(owners_mentioned) != 1:
            continue
        pid = next(iter(owners_mentioned))
        tokens = re.findall("[a-z]{4,}", clause.lower())
        pairs = set(itertools.pairwise(tokens))
        proof = words(" ".join(texts[pid]))
        for other, prev, context in grouped:
            if other == pid:
                continue
            for pair in pairs & prev:
                terms = set(pair) - {
                    "paper",
                    "reports",
                    "method",
                    "methods",
                    "using",
                    "model",
                    "models",
                    "data",
                    "based",
                }
                if len(terms) == 2 and (terms & (context ^ proof)):
                    return True
        grouped.append((pid, pairs, proof))
    return False


def attribution(s, result):
    owners = {e["id"]: e["paper_id"] for e in s["evidence"]}
    rows = []
    reasons = []
    feedback = set(result.get("feedback", []))
    for r in result["insights"]:
        if (
            r["origin"] == "model"
            and r["status"] == "supported"
            and r["scope"] != "同表对照"
            and cross_assigned(r, owners)
        ):
            reason = "不同来源被赋予相同的描述，逐篇无法确认归属"
            r = dict(r, status="insufficient", reason=reason)
            feedback.update(r["dependencies"])
            reasons.append(reason)
        rows.append(r)
    if not reasons:
        return {}
    return {
        "insights": rows,
        "feedback": sorted(feedback),
        "gaps": list(dict.fromkeys(result["gaps"] + reasons)),
    }
