"""Conservative, deterministic quotation checks and comparison constraints."""

import re
from collections import defaultdict

from .documents import key

NUMBER = re.compile(
    r"(?<![\w.])[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:\s?(?:%|ms|GB|GiB|seconds?|hours?|joules?|tokens?/s|times|×))?",
    re.I,
)
MEASURE = re.compile(
    r"\b(?:accuracy|accuracies|scores?|ratios?|correlations?|measurements?|how many|how much|throughput|latency|precision|recall|mrr|f1|numbers? of|percentage)\b",
    re.I,
)
STOP = set(
    "is as to are for this that the an or and of a in each with do does by how explain compare between what which cite report abstract task paper on using use results can from two their methods".split()
)
FACETS = {
    "method": r"\b(?:propos\w*|approach|architectur\w*|introduce|train\w*|method|framework|model|encoder)\b",
    "dataset": r"\b(?:datasets?|corpus|benchmark\w*|data|squad|glue|ms marco|nq|semeval|test set)\b",
    "result": r"\b(?:outperform\w*|achiev\w*|results?|scores?|evaluat\w*|improv\w*|accuracy|f1|mrr)\b|%",
    "limitation": r"\b(?:limit\w*|however|fail\w*|drawback|cannot|expensive|challenge\w*|restrict\w*)\b",
    "conclusion": r"\b(?:conclud\w*|demonstrat\w*|show\w*|suggest\w*|find|confirm\w*)\b",
}


def words(text):
    return set(re.findall(r"[a-z][a-z0-9]+", text.lower())) - STOP


def terms(topic):
    return words(re.split(r"\bdo\b", topic, 1, flags=re.I)[0]) or words(topic)


def numeric(text):
    text = re.sub(
        r"\b(?:(?:sub[- ]?)?task|track|section|table|figure|fig\.?|version)\s*[-:#]?\s*\d+\b",
        "",
        text,
        flags=re.I,
    )
    return [n.replace(" ", "") for n in NUMBER.findall(text) if not re.fullmatch(r"(19|20)\d\d", n)]


def relevant(topic, row):
    text = row["text"]
    if MEASURE.search(topic):
        if not numeric(text):
            return False
        # Require direct lexical evidence for the requested quantity.
        if not (
            terms(topic) & words(text)
            or (re.search("accurac", topic, re.I) and re.search("accurac", text, re.I))
            or (re.search("score|ratio", topic, re.I) and re.search(FACETS["result"], text, re.I))
        ):
            return False
    elif not (words(topic) & words(text) or row.get("cosine", 0) >= 0.45):
        return False
    return True


def check(text, ids, lookup):
    if not ids or any(i not in lookup for i in ids):
        return "insufficient", "缺少可追溯的原文引用"
    sources = [" ".join(lookup[i]["text"].split()) for i in ids]
    claim = " ".join(text.split())
    if not claim or len(words(claim)) < 2:
        return "insufficient", "缺少可核对的完整陈述"
    for src in sources:
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", src)
        if claim == src or claim in sentences:
            continue
        mask = lambda s: NUMBER.sub("#", s).lower()
        if any(
            mask(claim) == mask(t) and NUMBER.findall(claim) != NUMBER.findall(t) for t in [src, *sentences]
        ):
            return "conflict", "数字或单位与原文不一致"
        if any(
            re.sub(r"\b(?:not |never )", "", claim.lower()) == re.sub(r"\b(?:not |never )", "", t.lower())
            for t in [src, *sentences]
        ):
            if claim.lower() != src.lower():
                return "conflict", "否定关系与原文不一致"
        return "insufficient", "未能逐句确认语境或支持关系，请对照原文"
    return "supported", "与引用全文段或摘要逐字一致，保留原始数字、单位与限定条件"


def contradictions(rows):
    """Flag differing values only for the same literal statement with a named subject."""
    groups = defaultdict(list)
    for e in rows:
        t = e["text"]
        if (
            len(numeric(t)) == 1
            and re.search(r"\b[A-Z]{2,}\b", t)
            and not re.search(r"\b(we|our|ours)\b", t, re.I)
        ):
            groups[NUMBER.sub("#", t)].append(e)
    return {
        e["id"]
        for g in groups.values()
        if len({x["paper_id"] for x in g}) > 1 and len({tuple(numeric(x["text"])) for x in g}) > 1
        for e in g
    }


def table(papers, grouped):
    return [
        dict(
            paper_id=p["id"],
            **{
                name: next(
                    (e["id"] for e in grouped.get(p["id"], []) if re.search(pattern, e["text"], re.I)), ""
                )
                for name, pattern in FACETS.items()
            },
        )
        for p in papers
    ]


def figures(papers, evidence, claims, previous):
    """Count only verifiable, distinct quotations. Never compare arbitrary task scores."""
    valid = {i for c in claims if c["status"] == "supported" for i in c["evidence_ids"]}
    items = []
    for p in papers:
        ids = [e["id"] for e in evidence if e["id"] in valid and e["paper_id"] == p["id"]]
        if ids:
            items.append(
                dict(label=p["title"][:60], value=len(set(ids)), evidence_id=ids[0], evidence_ids=ids)
            )
    from .tables import plots

    extra = list(plots(papers, evidence, claims))
    if len(items) < 2:
        return extra
    chart = dict(id=key("coverage"), title="各文献已核验的引用数（非论文性能）", unit="条", values=items)
    old = previous[0] if previous else {}
    chart["version"] = old.get("version", 0) + int(old.get("values") != items)
    return [chart, *extra]


def adjudicate(topic, text, ids, lookup, conflicts):
    if conflicts.intersection(ids):
        return "conflict", "不同来源对相同陈述给出不同数值，请复核实验条件"
    status, reason = check(text, ids, lookup)
    if status == "supported" and not all(relevant(topic, lookup[i] | {"text": text}) for i in ids):
        return "insufficient", "引文不足以回答当前问题或缺少相应指标"
    return status, reason
