"""Independent source checks for the paired numeric extractive task."""
from collections import Counter
from math import comb
import re
from statistics import mean, median
from unicodedata import normalize


def norm(text):
    return " ".join(normalize("NFKC", text).split()).replace(" %", "%")


def contains(text, value):
    # Never accept e.g. 0.8 in 0.81, 87% in 187%, or 43 for 43%.
    pattern = r"(?<![\d.])" + re.escape(value) + r"(?![\d%]|\.\d)"
    return re.search(pattern, norm(text)) is not None


def score(case, record):
    """Evaluate what was asserted, ignoring the system's claims of correctness."""
    gold = {r["paper_id"]: r["value"] for r in case["refs"]}
    source = {p["id"]: norm(p["abstract"]) for p in case["papers"]}
    result = record.get("result", {})
    cards = {e["id"]: e for e in result.get("evidence", [])}
    hits = set()
    claims = cited = links = copied = relevant = 0
    for claim in result.get("claims", []):
        if claim["status"] not in {"supported", "unchecked"}:
            continue
        text = norm(claim["text"])
        claims += 1
        resolved = False
        for eid in claim["evidence_ids"]:
            links += 1
            card = cards.get(eid)
            if not card:
                continue
            pid, quotation = card["paper_id"], norm(card["text"])
            if pid != claim["paper_id"] or not quotation or pid not in source or quotation not in source[pid]:
                continue
            resolved = True
            if not text or text not in quotation:
                continue
            copied += 1
            if pid in gold and contains(text, gold[pid]):
                hits.add(pid)
                relevant += 1
        cited += int(resolved)
    good = bool(result) and not record.get("error")
    refused = good and claims == 0
    return dict(complete=int(good and bool(gold) and len(hits) == len(gold)),
                correct_refusal=int(not gold and refused), false_refusal=int(bool(gold) and refused),
                hits=sorted(hits), claims=claims, cited=cited, links=links, copied=copied,
                relevant=relevant, failures=int(not good))


def canonical(record):
    """Compare assertions independently of row ordering and timing metadata."""
    if not record.get("result"):
        return None
    data = record["result"]
    links = {e["id"]: (e["paper_id"], norm(e["text"])) for e in data["evidence"]}
    return sorted((c["id"], c["paper_id"], c["status"], norm(c["text"]),
                   sorted((eid, links.get(eid)) for eid in c["evidence_ids"])) for c in data["claims"])


def ratio(a, b):
    return round(a/b, 6) if b else None


def summarize(rows, cases):
    counts = Counter()
    elapsed = []
    sections = []
    for r in rows:
        case = cases[r["id"]]
        scores = score(case, r)
        counts["slots"] += len(case["refs"])
        counts["positives" if case["refs"] else "negatives"] += 1
        counts["found"] += len(scores.pop("hits"))
        counts.update(scores)
        if not r.get("result"):
            continue
        res = r["result"]
        elapsed.append(r["seconds"])
        for k in ("calls", "tokens", "retries"):
            counts[k] += res["budget"][k]
        sections.append(len(res["changed"]))
    return dict(counts=dict(counts),
                paired_completion=ratio(counts["complete"], counts["positives"]),
                reference_recall=ratio(counts["found"], counts["slots"]),
                quote_support=ratio(counts["copied"], counts["links"]),
                citation_coverage=ratio(counts["cited"], counts["claims"]),
                target_precision=ratio(counts["relevant"], counts["links"]),
                correct_refusal=ratio(counts["correct_refusal"], counts["negatives"]),
                false_refusal=ratio(counts["false_refusal"], counts["positives"]),
                mean_seconds=round(mean(elapsed), 6) if elapsed else None,
                median_seconds=round(median(elapsed), 6) if elapsed else None,
                mean_changed=round(mean(sections), 4) if sections else None)


def paired(cases, left, right):
    """Two-sided exact sign test on discordant paired task completions."""
    delta = [score(c, left[k])["complete"] - score(c, right[k])["complete"]
             for k, c in cases.items() if c["refs"]]
    w, l = delta.count(1), delta.count(-1)
    p = min(1.0, 2*sum(comb(w+l, i) for i in range(min(w, l)+1)) / 2**(w+l))
    return dict(wins=w, ties=delta.count(0), losses=l, p=p)


def incremental(cases, full, added):
    pos = {k: c for k, c in cases.items() if c["refs"]}
    lost = gained = same = valid = 0
    for key, case in pos.items():
        a, b = full[key], added[key]
        x, y = canonical(a), canonical(b)
        if x is not None and y is not None:
            valid += 1
            same += int(x == y)
        old, new = [set(score(case, row)["hits"]) for row in [a, b]]
        lost += len(old - new)
        gained += len(new - old)
    return dict(pairs=len(pos), valid=valid, identical=same, lost=lost, gained=gained,
                full=summarize([full[k] for k in pos], pos),
                update=summarize([added[k] for k in pos], pos))
