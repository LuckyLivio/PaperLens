"""Shared local fact workflow. The online and evaluation callers differ only in corpus access."""

import re

from . import facts, intent, semantics, slots
from .documents import key

QUALIFIERS = re.compile(
    r"\b(?:often|sometimes|generally|typically|occasionally|in some cases|in most cases|can|may|could|might)\b",
    re.I,
)
CONDITIONAL = re.compile(
    r"\b(?:always|necessarily|prove|imply|every|all|universally|guarantee|only|assume|assertion)\b|必然|总是|一定",
    re.I,
)


def refine(plan):
    # Attach conditions to the same request; they are not additional target answers.
    useful = [d for d in plan["slots"] if len(slots.terms(d["query"])) >= 2 or intent.names(d["query"])]
    return plan | dict(slots=useful or plan["slots"])


def check_missing(plan, ev):
    gaps = slots.shortfall(plan, ev)
    query = plan["search"]
    body = " ".join(e["text"] for e in ev)
    if plan["numeric"] or re.search(r"\b(?:same|common|shared|identical|joint|under)\b", query, re.I):
        required = set(semantics.METRICS.findall(semantics.canonical(query)))
        gaps.extend(sorted(required - set(semantics.METRICS.findall(semantics.canonical(body)))))
    return list(dict.fromkeys(gaps))


def missing_slots(plan, rows, papers):
    titles = {p["id"]: p["title"] for p in papers}
    words = set()
    snippets = []
    for r in rows:
        if r["status"] != "supported":
            continue
        pid = r["dependencies"][0]
        snippet = r["text"] + " " + titles.get(pid, "")
        snippets.append(snippet)
        words.update(slots.terms(snippet))
    corpus = " ".join(snippets).casefold()
    deficits = []
    for s in plan["slots"]:
        query = s["query"]
        terms = slots.terms(query)
        anchors = intent.names(query)
        missing = [n for n in anchors if n.casefold() not in corpus]
        if not terms or missing or len(words & terms) < max(1, 0.27 * len(terms)):
            deficits.append(s)
    return deficits


def report(plan, checked, papers, missing):
    r = facts.coverage(plan, checked, missing)
    r["open"] = missing_slots(plan, checked, papers)
    r["covered"] = r["total"] - len(r["open"])
    return r


def repair_query(plan, record):
    if record["missing"]:
        return (" ".join(plan["entities"] + record["missing"]) + " " + plan["search"])[:420]
    if record["open"]:
        return (" ".join(s["query"] for s in record["open"][:2]) + " " + " ".join(plan["entities"]))[
            :420
        ].strip()
    return ""


def merge(plan, past, phase, missing):
    """Lock supported independent facts. Only replace a weaker duplicate when a gap has a witness."""
    if not past or not past["ledger"]:
        return phase
    need = set().union(*(slots.terms(d["query"]) for d in missing)) if missing else set()
    previous = past["ledger"]
    existing = {e["id"] for e in previous}
    retained = list(previous)
    added = []

    def hits(e):
        return len(slots.terms(e["premise"]) & need)

    for atom in sorted(phase["ledger"], key=lambda e: -hits(e)):
        if len(added) >= 2 or atom["id"] in existing or hits(atom) == 0:
            continue
        pid = atom["paper_id"]
        others = [x for x in retained if x["paper_id"] == pid]
        if any(semantics.canonical(x["premise"]) == semantics.canonical(atom["premise"]) for x in others):
            continue
        occupied = {x["order"] for x in others}
        if len(retained) >= 4 or len(others) >= 2:
            candidates = [
                x
                for x in retained
                if x["order"] == 1 and x["id"] not in added and (len(others) < 2 or x["paper_id"] == pid)
            ]
            if not candidates:
                continue
            least = min(candidates, key=hits)
            if hits(least) >= hits(atom):
                continue
            retained.remove(least)
            if least["paper_id"] == pid:
                occupied.remove(least["order"])
        order = 0 if 0 not in occupied else 1
        retained.append(atom | dict(order=order))
        added.append(atom["id"])
    return phase | dict(ledger=retained, picks=past["picks"] + phase["picks"], added=added)


def selection(plan, papers, ev, budget, name, prior, *, repair=None, static=False):
    absent = check_missing(plan, ev)
    if absent:
        return dict(ledger=[], picks=[], missing=absent, warnings=[])
    focus = repair_query(plan, repair) if repair else ""
    use = plan
    if focus:
        use = plan | dict(search=focus)
    stage = facts.extract(use, papers, ev, budget, name, prior["picks"] if prior else [], fixed=static)
    if repair:
        return merge(plan, prior, stage, repair["open"])
    return stage


def title_for(plan, item, papers):
    title = next((p["title"] for p in papers if p["id"] in item["dependencies"]), "")
    text = item["text"]
    if CONDITIONAL.search(plan["question"]) and (semantics.NEG.search(text) or QUALIFIERS.search(text)):
        facet = "条件与限定"
    elif re.search(r"\b\d+(?:[.,]\d+|[%×])", text):
        facet = "定量结果"
    elif re.search(r"\b(?:data set|dataset|corpus|benchmark)\b", text, re.I):
        facet = "实验条件"
    elif re.search(r"method|propos|model|system|framework|using|approach|algorithm", text, re.I):
        facet = "方法"
    else:
        facet = "研究发现"
    return facet + " · " + title[:58]


def validate(plan, items, ev, papers, method="atomic"):
    rows = facts.verify(items, ev, papers, method=method)
    for row in rows:
        if row["origin"] == "model" and row["status"] == "supported" and method == "atomic":
            premise = row["passages"][0]
            # Retain the actual quotation if the local writer makes an occasional result absolute.
            if QUALIFIERS.search(premise) and not QUALIFIERS.search(row["text"]):
                if row.get("edited"):
                    row.update(status="insufficient", reason="原句中的可能性或频率限定未保留")
                else:
                    row.update(
                        draft=row["text"],
                        text=premise,
                        origin="extract",
                        nli=None,
                        reason="未保留可能性或频率限定，显示原句",
                    )
        row["title"] = title_for(plan, row, papers)
    return rows


def explain(plan, rows, record):
    if not record["supported"] or record["missing"]:
        return "缺少可核对的直接证据，暂不能给出所问结论。"
    if CONDITIONAL.search(plan["question"]):
        if any("条件与限定" in i["title"] for i in rows):
            return "部分引文有适用条件或否定限定。现有材料不足以把这一前提推广到所有研究。"
    if record["sources"] < 2:
        return "目前仅一篇来源直接涉及问题，跨论文比较仍缺少独立证据。"
    if plan["numeric"]:
        return "以下数字按各自来源列出。只有相同指标、实验条件和计量单位之间才可直接比较。"
    return ""


def snapshot(plan, rows, record, budget):
    return dict(
        covered=record["covered"],
        slots=record["total"],
        gaps=record["missing"],
        uncovered=[s["id"] for s in record["open"]],
        claims=[
            dict(id=i["id"], evidence_ids=i["evidence_ids"], digest=key(i["text"]), status=i["status"])
            for i in rows
        ],
        tokens=budget["tokens"],
        calls=budget["calls"],
    )
