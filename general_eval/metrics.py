"""Independent lexical proxies for cross-paper retrieval and evidence use.

Pass evidence in the actual returned order. The scorer reads the source pool only
to validate citations. A judge must still check paraphrases and the rubric.
"""
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import re
import unicodedata

BASE = Path(__file__).parent
STOP = set("a an the and in of is be to for that by as on was from with are has its it or this we our using can which these were their at".split())
NEGATION = re.compile(r"\b(?:not|never|neither|cannot|false|incorrect|contradict\w*|inconsistent|refut\w*|disagree\w*|unsupported|no)\b")
NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?:%|x\b|×|ms\b|gb\b|fps\b)?(?!\w)")


def norm(text):
    clean = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(clean.translate(str.maketrans("–—‑‐", "----")).split()).replace(" %", "%")


def ratio(a,b):
    return a/b if b else None


def has(text, phrase):
    value = re.escape(norm(phrase)).replace(r"\-", "[- ]")
    return bool(re.search(r"(?<!\w)" + value + r"(?!\w|\.\d|%)", text))


def words(text):
    return set(re.findall(r"[a-z0-9]+",text)) - STOP


@lru_cache(maxsize=2)
def source(split):
    result = defaultdict(list)
    for line in (BASE/f"{split}_papers.jsonl").read_text(encoding="utf8").splitlines():
        p = json.loads(line)
        for block in p["blocks"]:
            result[p["id"], block["page"]].append(norm(block["text"]))
    return result


def overlap(claim, evidence):
    """Conservative lexical support proxy. This does not imply entailment."""
    if not claim or not evidence:
        return False
    if claim in evidence:
        return True
    tokens = words(claim)
    return bool(len(tokens)>=3 and len(tokens & words(evidence))/len(tokens) >= .60
                and set(NUMBER.findall(claim)) <= set(NUMBER.findall(evidence))
                and (not NEGATION.search(claim) or NEGATION.search(evidence)))


def score(question, evidence, insights):
    refs = question["refs"]
    split = question["id"].split("-")[0]
    if split not in {"dev", "test"}:
        raise ValueError("Only the local development and held-out pools are scored")
    corpus = source(split)
    cards, ranks, gold = {}, {}, defaultdict(set)
    valid_papers = set()
    # Preserve actual returned rank, even for duplicate or invalid links.
    for rank, card in enumerate(evidence, 1):
        eid, pid, page = card["id"], card["paper_id"], card["page"]
        text = norm(card["text"])
        if eid in cards or len(text)<12 or not any(text in b for b in corpus.get((pid,page),())):
            continue
        cards[eid] = text
        valid_papers.add(pid)
        for i, r in enumerate(refs):
            if r["paper_id"] != pid or r["page"] != page:
                continue
            quote = norm(r["quote"])
            if (text in quote or quote in text) and has(text,r["answer"]):
                ranks.setdefault(i,rank)
                gold[eid].add(i)
    contradiction = question["kind"]=="conflict"
    asserted = [c for c in insights if c["text"].strip() and (
        c["status"]=="supported" or (contradiction and c["status"] in {"insufficient","conflict"}))]
    rejected = any(c["status"]=="insufficient" for c in insights)
    links = resolved = supported = relevant = 0
    seen, grounded = set(), set()
    conflict = False
    for claim in asserted:
        text = norm(claim["text"])
        ids = list(dict.fromkeys(claim["evidence_ids"]))
        verified = [cards[i] for i in ids if i in cards]
        resolved += int(bool(verified))
        supported += int(overlap(text, " ".join(verified)))
        links += len(ids)
        answered = {i for i,r in enumerate(refs) if any(has(text,v) for v in [r["answer"], *r["aliases"]])}
        seen.update(answered)
        for eid in ids:
            if gold[eid] & answered:
                relevant += 1
                grounded.update(gold[eid] & answered)
        # A bare flag or an unrelated contradiction is not sufficient. Require
        # a reference fact and a link to the corresponding source span.
        if any(gold[eid] & answered for eid in ids) and (
                claim["status"] in {"insufficient","conflict"} or NEGATION.search(text)):
            conflict = True
    papers = {r["paper_id"] for r in refs}
    negative = question["kind"]=="unanswerable"
    abstained = not asserted
    refusal = int(abstained and rejected and all(c["status"]=="insufficient" for c in insights)) if negative else None
    correct = len(refs)>0 and len(grounded)==len(refs) and (not contradiction or conflict)
    return dict(
        mrr=(1/min(ranks.values()) if ranks else 0.) if refs else None,
        recall_at_5=ratio(sum(rank<=5 for rank in ranks.values()),len(refs)),
        recall_at_10=ratio(sum(rank<=10 for rank in ranks.values()),len(refs)),
        paper_recall=ratio(len(papers & valid_papers),len(papers)),
        evidence_recall=ratio(len(ranks),len(refs)),
        answer_recall=ratio(len(seen),len(refs)),
        cited_recall=ratio(len(grounded),len(refs)),
        citation_support=ratio(supported,len(asserted)),
        citation_coverage=ratio(resolved,len(asserted)),
        target_precision=ratio(relevant,links),
        correct_refusal=refusal,conflict_detected=int(conflict) if contradiction else None,
        complete=refusal if negative else int(correct),abstained=int(abstained),
        counts=dict(refs=len(refs),retrieved=len(ranks),answered=len(seen),grounded=len(grounded),
                    asserted=len(asserted),supported=supported,cited=resolved,links=links,relevant=relevant),
        hits=dict(ranks={str(i):v for i,v in ranks.items()},answers=sorted(seen),cited=sorted(grounded)))
