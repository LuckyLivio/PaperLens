"""Question-conditioned retrieval. No access to document annotations or expected answers."""

import re
from collections import Counter, defaultdict
from functools import lru_cache
from math import log

from . import intent, ranking, semantics
from .checks import STOP
from .documents import key

IGNORE = STOP | set(
    "study studies work articles results three compare their which while both describe reported each respectively different same these those provide papers following among there across based main would could first second given findings identify outline authors examples please list evidence research common explain briefly summarize according show versus between distinctions found support".split()
)
QUANT = re.compile(
    r"\b(?:quantit\w*|how (?:much|many|long|fast)|what (?:figures|amount|values|percent\w*)|numeric\w*|measure\w*|speedup\w*|costs?|faster|rates?|ratios?|number|counts?|sizes?|lengths?|windows?|epochs?|dimensions?|durations?|percent\w*|scores?|speed)\b|多少|几倍|数值",
    re.I,
)
UNIT = re.compile(
    r"(?<![\w-])(?:[kmgt]?i?b|[cmuµ]?s|[km]?wh|[km]?w|[km]?j|fps|watts?|joules?|dollars?|hours?|seconds?|minutes?|days?|years?|[mk]?watt[ -]hours?|gigabytes?|milliseconds?)\b",
    re.I,
)
SPLIT = re.compile(
    r"(?i)\s+(?:vs\.?|versus|or|and|whereas|while|compared (?:to|with))\s+|[,;?？。；，]|(?<=\.)\s+"
)
CLAIM = re.compile(
    r"\b(?:necessarily|prove|imply|always|all|every|only|never|claim|assertion|justify|enough to|guarantee|true that|same|equivalent|contradict)\b|是否|必然|所有",
    re.I,
)


@lru_cache(32768)
def terms(text):
    raw = re.findall(r"[a-z][a-z0-9]+(?:[-+][a-z0-9]+)*", semantics.canonical(text))
    return frozenset(
        t[:-1] if t.endswith("s") and len(t) > 4 and not t.endswith("ss") else t
        for w in raw
        for t in w.split("-")
        if t not in IGNORE and len(t) > 1
    )


def plan(topic, queries=()):
    en = intent.searchable(topic) if re.search(r"[\u3400-\u9fff]", topic) else topic
    pieces = [v.strip(" .:") for v in SPLIT.split(en) if terms(v)]
    dims = list(dict.fromkeys(pieces + list(queries)))[:6] or [en]
    used = []
    for part in dims:
        if not any(terms(part) == terms(p) for p in used):
            used.append(part)
    # Elliptical comparisons share the requested field across the named entities.
    parts = intent.names(topic)
    if len(parts) >= 2 and QUANT.search(topic):
        frame = en
        for name in parts:
            frame = re.sub(r"(?<!\w)" + re.escape(name) + r"(?!\w)", " ", frame)
        fields = [w for w in re.findall(r"[\w.+-]+", frame) if terms(w)]
        if fields:
            shared = " ".join(dict.fromkeys(fields))[:130]
            used = list(dict.fromkeys([name + " " + shared for name in parts[:3]] + used))[:6]
    return dict(
        question=topic,
        search=en,
        slots=[dict(id=key("slot", d), query=d) for d in used],
        entities=intent.names(topic),
        numeric=bool(QUANT.search(topic)),
        scopes=sorted(semantics.devices(topic) | semantics.limits(topic) | semantics.datasets(topic)),
        units=[m[0] for m in UNIT.finditer(en) if len(m[0]) > 1],
        conditions=re.findall(r"(?i)(?<!\w)\d+(?:\.\d+)?(?:\s+(?:[a-z-]+s|[a-z-]*gpu|[a-z-]*cpu))?\b", topic),
        challenge=bool(CLAIM.search(topic)),
    )


@lru_cache(1)
def reranker():
    from paperlens.ranking.cross_encoder import REVISION, QwenReranker

    import os

    return QwenReranker(os.environ.get("PAPERLENS_RERANKER_DIR") or ranking.CACHE / "models" / ("Qwen3-Reranker-0.6B-" + REVISION))


def shortfall(plan, rows):
    """Require explicit conditions in the evidence for quantitative comparisons."""
    query = plan["question"]
    content = semantics.canonical(" ".join(e["text"] for e in rows))
    if not rows:
        return ["没有可定位的证据"]
    missing = sorted(semantics.devices(query) - semantics.devices(content))
    if (
        plan["numeric"]
        or plan["units"]
        or re.search(r"(?i)\b(?:per|under|same|shared|joint|identical)\b", query)
    ):
        for condition in plan["conditions"] + plan["units"]:
            if re.search(r"^\d+ (?:is|was|has|as)$", condition, re.I):
                continue
            if not re.search(
                r"(?<![\w.])" + re.escape(semantics.canonical(condition)) + r"(?!\w|\.\d)", content
            ):
                missing.append(condition)
    return list(dict.fromkeys(missing))


def measurement(t):
    return bool(re.search(r"(?<![\w\[])(?!(?:19|20)\d\d\b)\d+(?:\.\d+|%|[×x]|\b)", t))


def select(plan, papers, ordered, limit=12, *, cross=False, omit=(), focus=()):
    """Use a separate lexical ordering per requested facet and interleave sources."""
    if not ordered:
        return []
    excluded = set(omit)
    query = plan["search"]
    titles = {p["id"]: p["title"] for p in papers}
    groups = defaultdict(list)
    for e in ordered:
        if e["id"] not in excluded:
            groups[e["paper_id"]].append(e)
    if not groups:
        return []
    slots = [x for x in plan["slots"] if not focus or x["id"] in focus] or plan["slots"]
    q = terms(query)
    keys = [terms(s["query"]) for s in slots]
    text = {e["id"]: terms(e["text"]) for e in ordered}
    df = Counter(t for s in text.values() for t in s & q)
    weights = {t: log(1 + len(ordered) / (1 + df[t])) for t in q}

    def mass(ts):
        return sum(weights.get(t, 1.0) for t in sorted(ts))

    pos = {e["id"]: i for i, e in enumerate(ordered, 1)}
    dense = {e["id"]: i for i, e in enumerate(sorted(ordered, key=lambda e: -e.get("cosine", 0)), 1)}
    names = [t.lower() for t in plan["entities"] if len(t) > 1]
    slotrank = []
    for dim in keys:

        def lexical(e):
            tokens = text[e["id"]]
            if not tokens:
                return 0
            return mass(tokens & dim) / (1 + len(tokens) / 85)

        sorted_entries = sorted(ordered, key=lambda e: -lexical(e))
        slotrank.append({e["id"]: i for i, e in enumerate(sorted_entries, 1) if dim & text[e["id"]]})
    scores = {}
    title_weight = {}
    for pid, rows in groups.items():
        title = titles[pid].lower()
        intro = " ".join(x["text"] for x in rows if x.get("page", 0) <= 1)[:3000].lower()
        title_weight[pid] = 0.36 * mass(terms(title) & q) + sum(
            3
            if re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", title)
            else 0.85
            if re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", intro)
            else 0
            for n in names
        )
        for e in rows:
            eid = e["id"]
            prior = 3 / (1 + pos[eid] / 8) + 1.8 / (1 + dense[eid] / 8)
            related = [2.6 / (1 + r[eid] / 5) if eid in r else 0.0 for r in slotrank]
            value = prior + max(related) + 0.15 * sum(related)
            if plan["numeric"] and measurement(e["text"]):
                value += 0.95
            if plan["challenge"] and semantics.NEG.search(e["text"]):
                value += 0.45
            if e.get("kind") == "abstract":
                value += 0.30
            scores[eid] = value
    for pool in groups.values():
        pool.sort(key=lambda e: -scores[e["id"]])

    def priority(pid):
        return title_weight[pid] + scores[groups[pid][0]["id"]]

    sources = sorted(groups, key=lambda pid: -priority(pid))
    if cross:
        short = [e for pid in sources[:6] for e in groups[pid][:5]]
        with ranking.gpu:
            rr = reranker().score(query, [e["text"] for e in short])
        for r, (e, _) in enumerate(sorted(zip(short, rr), key=lambda pair: -pair[1])):
            scores[e["id"]] += 3 / (1 + r / 5)
        for pool in groups.values():
            pool.sort(key=lambda e: -scores[e["id"]])
        sources.sort(key=lambda pid: -priority(pid))
    found = []
    covered = Counter()
    source_count = Counter()
    used = set()
    candidates = [e for pid in sources[: max(6, limit // 2)] for e in groups[pid][:limit]]
    while len(found) < limit and candidates:

        def value(e):
            eid = e["id"]
            pid = e["paper_id"]
            gain = max(
                (2.5 / (1 + sr[eid] / 6) / (1 + covered[i]) for i, sr in enumerate(slotrank) if eid in sr),
                default=0.0,
            )
            return (scores[eid] + min(4.0, title_weight[pid]) * 0.65 + gain) / (1 + source_count[pid] * 0.24)

        e = max(candidates, key=value)
        candidates.remove(e)
        clean = " ".join(e["text"].casefold().split())
        if clean in used:
            continue
        used.add(clean)
        pid = e["paper_id"]
        eid = e["id"]
        hits = [i for i, sr in enumerate(slotrank) if sr.get(eid, 100) > 0 and sr.get(eid, 100) <= 12]
        found.append(
            e
            | dict(
                slot_ids=[slots[i]["id"] for i in hits],
                fusion=round(scores[eid], 5),
                source_rank=sources.index(pid) + 1,
            )
        )
        covered.update(hits)
        source_count[pid] += 1
    return found
