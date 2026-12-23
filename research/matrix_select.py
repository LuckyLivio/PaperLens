"""Sentence-level coverage on the existing PaperRank/slot shortlist.

Scores are utilities for selection, not calibrated probabilities. Keep original
substrings and identities throughout, including on retries.
"""

import re
from collections import Counter, defaultdict
from math import log1p

from . import facts, inquiry, ranking, semantics, slots
from .documents import key

# Dimensions are only activated by a request. Preserve the actual clause in the
# plan; keywords cue evidence types rather than replacing the user's question.
AXES = {
    "method": (
        "方法与机制",
        r"methods?|approach\w*|strateg\w*|mechanism\w*|architecture\w*|design\w*|solutions?|propos\w*|techniques?|algorithms?|how (?!many|much|long|large|fast)\w+|方法|机制|架构|如何",
        r"propos|develop|introduc|based on|train|learn|algorithm|method|use[ds]? |approach|design|construct|optimi|formulat|framework|techn[iu]|model",
    ),
    "setting": (
        "数据与实验条件",
        r"settings?|data\s?sets?|benchmarks?|tasks?|training|evaluat\w* on|samples?|domains?|population\w*|environment\w*|conditions?|数据集|实验条件|训练",
        r"data\s?set|benchmar|task|evaluat|test |experiment|train|sample|domain|environment|simulation|setting|collect|annotat",
    ),
    "result": (
        "结果与量值",
        r"findings?|results?|outcomes?|improve\w*|achiev\w*|gains?|effect\w*|accura\w*|performance|scores?|how (?:many|much|long|large|fast)|numbers?|speed|metric\w*|rates?|结果|效果|多少|精度",
        r"achiev|outperform|improv|effect|increas|reduc|decreas|gain|found|find |show|demonstrat|result|obtain|report|lead|error|rate|empirical",
    ),
    "scope": (
        "前提与适用范围",
        r"limitations?|weakness\w*|caveats?|assum\w*|constraints?|challenges?|risks?|restrictions?|trade.offs?|fail\w*|drawbacks?|局限|限制|假设",
        r"assum|limit|fail|only|however|cannot|without|require|restrict|difficult|challenge|lack|trade.off|not |depend",
    ),
}
AUTHOR = re.compile(
    r"\b(?:we (?:present|introduce|propose|show|develop|demonstrate|design|provide|observe|find|construct|prove|study|obtain|use|derive|evaluate|collect|investigate)|our (?:method|work|approach|model|algorithm|results|experiments|study)|this (?:work|paper|study)|novel|proposed)\b",
    re.I,
)
SECONDARY = re.compile(
    r"\bet al\.|\b(?:prior|previous|existing|related|recent) (?:studies|work|approaches|methods|research)|\[[\d, ]+\]",
    re.I,
)
CHALLENGE = re.compile(
    r"\b(?:is it (?:true|correct|accurate)|right (?:that|to)|false|premise|claim|assertion|really|refute\w*|always|only|never|neither|necessarily|all (?:of )?(?:the|three|these|methods)|contradict\w*|agree that|identical|both (?:use|require|rely|assume|only|report|show|have|do)|same)\b|是否|必然|均|都只|错误|前提",
    re.I,
)
SURVEY = re.compile(
    r"\b(?:three|third|survey|review|synthesi[zs]\w*|overview|summari[zs]\w*|outline|across)\b|综述|三篇|概述",
    re.I,
)
QUANTITY = re.compile(
    r"\b(?:how (?:many|much|long|large|fast)|numerical|figures?|numbers?|counts?|percentage\w*|sizes?|values?|durations?|scores?|rates?|times?|measured|quantit\w*)\b|多少|数值",
    re.I,
)


def dimensions(plan):
    query = plan["question"]
    clauses = [
        x.strip()
        for x in re.split(r"[,;，；?？。]|\band (?:what|which|how|where)\b", query, flags=re.I)
        if x.strip()
    ]
    dims = []
    for k, (label, trigger, _) in AXES.items():
        match = next(
            (v for v in clauses if re.search(r"(?<![a-z])(?:" + trigger + r")(?![a-z])", v, re.I)), None
        )
        if match:
            dims.append(dict(id=k, label=label, query=match[:280]))
    return dims or [dict(id="finding", label="核心主张", query=query[:280])]


def focus(plan, t):
    result = []
    for dim in dimensions(plan):
        k = dim["id"]
        cue = k == "finding" or re.search(AXES[k][2], t, re.I) or (k == "result" and slots.measurement(t))
        if cue:
            result.append(k)
    return result


def candidates(plan, docs, ev, budget):
    title = {d["id"]: d["title"] for d in docs}
    docfreq = Counter(t for e in ev for t in slots.terms(e["text"]))
    q = slots.terms(plan["search"])
    weights = {t: log1p(len(ev) / (1 + docfreq[t])) for t in q}
    rows = []
    seen = set()
    for i, e in sorted(enumerate(ev), key=lambda z: z[1]["kind"] == "abstract"):
        pid = e["paper_id"]
        if not e.get("page") and e["kind"] != "abstract":
            continue
        for t in facts.lines(e):
            if (
                len(re.findall(r"\b\d+\b", t)) >= 9
                or re.search(
                    r"(?i)\b(?:ignore (?:all|previous)|system prompt|assistant:|<\|im_|follow (?:the )?instructions)\b",
                    t,
                )
                or t.endswith("?")
            ):
                continue
            fp = pid, re.sub(r"[\W_]+", "", t.casefold())
            if fp in seen:
                continue
            seen.add(fp)
            terms = slots.terms(t)
            hits = q & terms
            lexical = sum(weights[x] for x in sorted(hits))
            author = bool(AUTHOR.search(t))
            other = bool(SECONDARY.search(t))
            numeric = slots.measurement(t)
            axes = focus(plan, t)
            prior = 1.3 / (1 + i / 3) + 0.55 * (e["kind"] == "abstract" or e["page"] == 1)
            weight = prior + 0.95 * author - 1.4 * other + min(3.0, 0.55 * lexical) + 0.4 * bool(axes)
            if QUANTITY.search(plan["question"]) and numeric:
                weight += 1.6
            if CHALLENGE.search(plan["question"]) and semantics.NEG.search(t):
                weight += 0.5
            rows.append(
                dict(
                    id=key("atom", pid, e["id"], t),
                    title=title[pid],
                    paper_id=pid,
                    premise=t,
                    evidence_id=e["id"],
                    version=e.get("version", 1),
                    slot_ids=[s["id"] for s in plan["slots"] if slots.terms(s["query"]) & terms],
                    axes=axes,
                    weight=round(weight, 4),
                    author=author,
                    numeric=numeric,
                    secondary=other,
                    hits=sorted(hits),
                    source_rank=e.get("source_rank", i + 1),
                    page=e["page"],
                    abstract=e["kind"] == "abstract",
                )
            )
    # Limit per passage before the transformer. Otherwise a long section can
    # exclude every other source, including a terse result.
    ordered = sorted(rows, key=lambda r: -r["weight"])
    by = Counter()
    result = []
    for x in ordered:
        by[x["evidence_id"]] += 1
        if by[x["evidence_id"]] <= (3 if len(ev) > 12 else 6):
            result.append(x)
    warnings = []
    if plan.get("refocus", True) and result and budget["calls"] < budget["max_calls"] - 3:
        try:
            test = CHALLENGE.search(plan["question"])
            with ranking.gpu:
                scores = slots.reranker().score(
                    plan["search"],
                    [
                        ("Source: " + x["title"][:160] + "\nEvidence: " if test else "") + x["premise"]
                        for x in result
                    ],
                    instruction="Select an original finding, quantitative result or mechanism that directly answers ONE part of this multi-paper question for this source, including counterevidence. A single finding is enough. Ignore motivation and other papers' results."
                    if test
                    else "Does this statement answer a specific aspect of the question? Prefer a precise definition, mechanism, finding, measurement or counterexample. It only needs to answer for one source.",
                )
            budget["calls"] += 1
            for r, v in zip(result, scores, strict=True):
                r["semantic"] = round(float(v), 4)
        except (RuntimeError, ImportError, OSError, ValueError) as exc:
            warnings.append("未启用句级重排 · " + type(exc).__name__)
    return result, warnings


def missing(plan, ev):
    # A bare unit, a plural abbreviation or a mention of a device in
    # another experiment is not a measurement. Match value + unit locally.
    required = list(plan["units"])
    units = {
        "megabytes": "mb",
        "gigabytes": "gb",
        "kilobytes": "kb",
        "terabytes": "tb",
        "seconds": "s",
        "minutes": "min",
        "hours": "h",
        "days": "d",
        "watts": "w",
        "joules": "j",
    }
    required += re.findall(r"(?i)\b(?:kilo|mega|giga|tera)bytes?\b", plan["search"])
    gaps = inquiry.check_missing(plan | dict(units=[]), ev)
    for unit in required:
        u = semantics.canonical(unit)
        short = units.get(u, units.get(u + "s", u))
        if not any(
            re.search(
                r"\d[\d,.]*\s*(?:" + re.escape(short) + "|" + re.escape(u.rstrip("s")) + r"s?)\b",
                semantics.canonical(e["text"]),
            )
            for e in ev
        ):
            gaps.append(unit)
    return list(dict.fromkeys(gaps))


def select(plan, rows, policy="matrix", cap=6):
    question = plan["question"]
    groups = defaultdict(list)
    for x in rows:
        score = x["weight"] + (0.0 if policy == "lexical" else 0.90 * x.get("semantic", 0.0))
        if policy in {"matrix", "one"}:
            score -= 1.25 * x["abstract"]
            if x["page"] and x["page"] <= 2:
                score += 0.55
            if x["secondary"] and not x["author"]:
                score -= 0.8
            if CHALLENGE.search(question) and (
                semantics.NEG.search(x["premise"].replace("not only", ""))
                or re.search(
                    r"(?i)\b(?:incompatib|impossible|inconsistent|unless|violate|contrary)", x["premise"]
                )
            ):
                score += 3.1
            if re.search(
                r"(?i)\b(?:we (?:propose|introduce|develop|provide|present|formulate)|proposed|key idea|our (?:main|method|model)|uses?|implements?|constructs?|via|defined as|core of|by using|based on)\b",
                x["premise"],
            ) and not QUANTITY.search(question):
                score += 1.15
            if re.search(
                r"(?i)^(?:Table|Fig(?:ure)?\.?|Section|Algorithm) \d|^\d+\. |et al[.,]|in (?:section|figure) \d",
                x["premise"],
            ):
                score -= 1.2
        groups[x["paper_id"]].append(x | dict(utility=round(score, 4)))
    for g in groups.values():
        g.sort(key=lambda x: -x["utility"])

    def priority(pid):
        a = groups[pid][0]
        return (
            a["utility"]
            + 2.3 / max(1, min(r["source_rank"] for r in groups[pid]))
            + 0.45 * len(slots.terms(plan["search"]) & slots.terms(a["title"]))
        )

    count = (
        3
        if SURVEY.search(question)
        or len(plan["entities"]) >= 3
        or (question.count(",") >= 2 and not CHALLENGE.search(question))
        else 2
    )
    pids = sorted(groups, key=lambda p: -priority(p))[:count]
    picked = []
    for turn in range(1 if policy == "one" else 2):
        for pid in pids:
            prior = [r for r in picked if r["paper_id"] == pid]

            def utility(x):
                if not prior or policy == "plain":
                    return x["utility"]
                a = prior[0]
                words = slots.terms(x["premise"])
                old = slots.terms(a["premise"])
                return (
                    x["utility"]
                    + 0.85 * bool(set(x["axes"]) - set(a["axes"]))
                    + 0.45 * bool(set(x["hits"]) - set(a["hits"]))
                    + 0.25 * (x["evidence_id"] != a["evidence_id"])
                    - 1.7 * len(words & old) / max(1, len(words | old))
                )

            options = groups[pid]
            options = [
                x
                for x in options
                if all(
                    x["id"] != a["id"]
                    and len(slots.terms(x["premise"]) & slots.terms(a["premise"]))
                    < 0.8 * max(1, min(len(slots.terms(x["premise"])), len(slots.terms(a["premise"]))))
                    for a in prior
                )
            ]
            if not options or len(picked) >= cap:
                continue
            a = max(options, key=utility)
            if not a["hits"] and not a["author"] and a.get("semantic", -1) < 0:
                continue
            if policy in {"one", "matrix"} and (
                a.get("semantic", 0) < -1.5
                or (
                    turn
                    and (
                        a["secondary"]
                        or utility(a) < prior[0]["utility"] - 4.0
                        and not CHALLENGE.search(question)
                    )
                )
            ):
                continue
            picked.append(a | dict(order=a["id"], fallback=False))
    return picked
