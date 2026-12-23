"""Re-check localized evidence with the frozen verifier and explicit condition guards."""

import re
import unicodedata

from . import semantics as sem
from . import slots
from . import strong_verify as prior
from .documents import key

MEASURE = re.compile(
    r"(?i)(?<![\w.])([+-]?\d+(?:\.\d+)?)\s*(%|ms|seconds?|minutes?|s|hours?|Hz|kHz|[kmg]i?b|fps|joules?|watts?|mm|cm|km|kg|°[cf]|dB)(?!\w)"
)
SEPARATOR = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\u201c])")
ENTITY = re.compile(r"\b[A-Z][a-zA-Z0-9_+]*(?:[-‐‑][A-Za-z0-9]+)*\b")
ORDINAL = re.compile(r"\bP[1-9]\d{0,2}\b")
COMPARISON = re.compile(
    r"\b(?:faster|more accurate|higher|better|lower|superior|slower|worse|larger|outperforms?)\b", re.I
)


def normalize(t):
    return " ".join(unicodedata.normalize("NFKC", t).translate(str.maketrans("‐‑–—−", "-----")).split())


def local_piece(citation, claim):
    parts = [s for s in SEPARATOR.split(citation) if len(s) > 15]
    if len(parts) < 2:
        return citation
    terms = slots.terms(claim)
    values = set(sem.numbers(claim))

    def quality(s):
        return (len(values & set(sem.numbers(s))), len(terms & slots.terms(s)), -abs(len(s) - len(claim)))

    return max(parts, key=quality)


def entity_terms(t):
    return {
        s.lower() for s in ENTITY.findall(normalize(t)) if len(s) > 2 and (not s.istitle() or s.isupper())
    }


def table_check(card, claim):
    cells = card.get("cells", [])
    if len(cells) < 2 or not cells[0] or not all(len(r) == len(cells[0]) for r in cells):
        return None
    labels = [slots.terms(str(x)) for x in cells[0]]
    values = set(sem.numbers(claim))
    if not values:
        return None
    words = slots.terms(claim)
    hits = []
    for i, row in enumerate(cells[1:], 1):
        label = slots.terms(str(row[0]))
        if not label or not label <= words:
            continue
        for j, c in enumerate(row[1:], 1):
            if not labels[j] or not labels[j] <= words:
                continue
            if len(str(c)) > 40:
                continue
            nums = sem.numbers(str(c))
            if len(nums) == 1:
                hits.append((i, j, nums[0]))
    if len(hits) != 1:
        return None
    i, j, value = hits[0]
    if value not in values:
        # A unit in a column header may bind a bare cell value.
        amount = re.match(r"[-+]?\d+(?:\.\d+)?", value)
        if not amount or not any(
            re.fullmatch(re.escape(amount.group()) + r"(?:%|ms|fps|s)", v) for v in values
        ):
            return "conflict", "数值与同一表格的指定行列不符", i, j
    return "match", "正文指标与原表行列中的值对应", i, j


def extra_guard(item, card, titles):
    text = normalize(item["text"])
    body = normalize(card["text"])
    pid = card["paper_id"]
    if ORDINAL.search(text) and not set(ORDINAL.findall(text)) <= set(ORDINAL.findall(body)):
        return "insufficient", "句中的论文编号缺少稳定对应关系"
    own = normalize(titles[pid]) + " " + body
    others = set().union(*(entity_terms(t) for p, t in titles.items() if p != pid))
    if (entity_terms(text) - entity_terms(own)) & others:
        return "insufficient", "句中出现的专名仅由另一篇的标题支持"
    if COMPARISON.search(text) and not COMPARISON.search(body):
        return "insufficient", "引用没有给出该方向的比较或排名"
    units = lambda t: {(v, u.lower()) for v, u in MEASURE.findall(sem.canonical(t))}
    if not units(text) <= units(body) and not card.get("cells"):
        return "conflict", "测量值与单位无法同时对应"
    cell = table_check(card, text)
    if cell:
        result, why, i, j = cell
        item["cell_match"] = dict(row=i, column=j, reason=why)
        if result == "conflict":
            return result, why
    return "", ""


def verify(items, cards, docs, decisions=None, *, extract=True):
    checked = prior.verify(items, cards, docs, decisions)
    lookup = {e["id"]: e for e in cards}
    titles = {p["id"]: p["title"] for p in docs}
    work = []
    for row in checked:
        if row["origin"] != "model" or not row.get("locator") or not row["evidence_ids"]:
            continue
        e = lookup[row["evidence_ids"][0]]
        row["first_verdict"] = dict(status=row["status"], reason=row["reason"], nli=row.get("nli"))
        status, reason = extra_guard(row, e, titles)
        if status:
            row.update(status=status, reason=reason)
            continue
        if row["status"] == "supported" or row.get("nli") is None:
            continue
        # Exclude contradictions, failed reviewer votes, and all hard guards.
        if row["status"] == "conflict" or row.get("editor") is False:
            continue
        passage = row["passages"][0]
        piece = local_piece(passage, row["text"])
        if prior.scope(piece, row["text"])[0]:
            continue
        work.append((row, piece))
    try:
        predictions = sem.predict([(normalize(piece), normalize(r["text"])) for r, piece in work])
    except (RuntimeError, OSError, ImportError, ValueError):
        predictions = []
    existing = {sem.canonical(r["text"]) for r in checked}
    for (row, piece), score in zip(work, predictions):
        words = slots.terms(row["text"])
        common = words & slots.terms(piece)
        row["local_nli"] = round(score[1], 5)
        row["local_contradiction"] = round(score[0], 5)
        if score[1] >= 0.80 and score[0] < 0.10 and len(common) >= 2 and len(common) >= 0.5 * len(words):
            row.update(
                status="supported", reason="引文中对应原句独立复核通过，已核对限定条件", passages=[piece]
            )
            continue
        if not extract or row.get("edited") or not row.get("editor") or score[0] >= 0.20:
            continue
        if not (36 <= len(piece) <= 320 and piece.endswith((".", "?", "!"))):
            continue
        if not (len(common) >= 4 and len(common) >= 0.75 * len(words)):
            continue
        if len(slots.terms(piece) & slots.terms(row["question"])) < 2 or sem.canonical(piece) in existing:
            continue
        if re.match(r"(?i)^(?:this|it|they|these|that|such|the latter)\b", piece):
            continue
        existing.add(sem.canonical(piece))
        row.update(
            proposed=row["text"],
            origin="extract",
            text=piece,
            passages=[piece],
            id=key("extract25", row["id"], piece),
            status="supported",
            reason="改写未通过，展示同一引文的原句。仅确认位置，需核对原意",
        )
    return checked
