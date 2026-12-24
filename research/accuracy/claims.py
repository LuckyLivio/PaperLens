"""Source-bound statements, with a reversible mapping to every contributing passage."""

from __future__ import annotations

import re
import unicodedata

from research.documents import key

from .runtime import clean
from .sources import physical

STATUSES = {
    "SUPPORTED": "supported",
    "PARTIALLY_SUPPORTED": "insufficient",
    "CONTRADICTED": "conflict",
    "INSUFFICIENT": "insufficient",
}
KINDS = {
    "reported": "文献报告",
    "joint": "共同结果",
    "difference": "研究差异",
    "inference": "据原文推断",
    "incomparable": "不可直接比较",
    "correction": "前提核对",
    "calculation": "原文复算",
    "measurement": "原表数值",
}
INVALID = re.compile(
    r"(?i)<\||</?\w+\b[^>]*>|(?:javascript|data|https?|file):/{1,2}|\[E\d+\]|\[V\d+\]"
)


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", str(text)).split())


def bind(
    topic,
    papers,
    statement,
    evidence,
    *,
    quotes=None,
    kind="reported",
    status="INSUFFICIENT",
    reason="",
    writer="",
    dimensions=(),
    origin="model",
    condition="",
    numbers=None,
):
    """Only source text already present in the passed-in immutable evidence may be quoted."""
    titles = {p["id"]: p["title"] for p in papers}
    if (
        kind not in KINDS
        or status not in STATUSES
        or origin not in {"model", "extract", "calculation"}
    ):
        raise ValueError("Unexpected statement type")
    if not statement.strip() or len(statement) > 1800 or INVALID.search(statement):
        raise ValueError("Unsafe or excessively long statement")
    evidence = list(evidence)
    if (
        not evidence
        or len(evidence) > 128
        or len({e["id"] for e in evidence}) != len(evidence)
    ):
        raise ValueError("Missing or duplicated source")
    text = norm(statement)
    if not text or len(text) > 1800 or INVALID.search(text):
        raise ValueError("Unsafe normalized statement")
    deps = list(dict.fromkeys(e["paper_id"] for e in evidence))
    if any(p not in titles for p in deps):
        raise ValueError("Unknown paper")
    if quotes is None:
        quotes = [e["text"] for e in evidence]
    links = []
    for e, quote in zip(evidence, quotes, strict=True):
        if not norm(quote) or norm(quote) not in norm(e["text"]):
            raise ValueError("The quoted span must belong to its own citation")
        links.append(physical(e) | {"supporting_quote": norm(quote)})
    identity = key("atom26", topic, text, *(e["id"] for e in evidence))
    scope = " / ".join(titles[pid][:96] for pid in deps)
    ids = [e["id"] for e in evidence]
    return {
        "id": identity,
        "claim_id": identity,
        "atom_id": identity,
        "version": 1,
        "changed": True,
        "locator": True,
        "kind": kind,
        "origin": origin,
        "title": KINDS[kind] + " · " + scope[:88],
        "scope": scope,
        "text": text,
        "statement": text,
        "evidence_ids": ids,
        "paper_id": deps[0],
        "evidence_id": ids[0],
        "supporting_quote": links[0]["supporting_quote"],
        "page": links[0]["page"],
        "source_coordinates": links[0]["bbox"],
        "bindings": links,
        "passages": [e["text"] for e in evidence],
        "dependencies": deps,
        "condition": clean(condition, 300),
        "dimension_ids": list(dict.fromkeys(dimensions)),
        "axes": [],
        "slot_ids": [],
        "status": STATUSES[status],
        "verification_status": status,
        "reason": reason,
        "writer": writer,
        "question": topic,
        "nli": None,
        "calculation": numbers,
        "fingerprint": key(
            "claim26", identity, writer, *(e.get("version", 1) for e in evidence)
        ),
    }


def verdict(claim, status, reason, **extras):
    return claim | {
        "status": STATUSES[status],
        "verification_status": status,
        "reason": reason,
        **extras,
    }


def intact(item, lookup, papers):
    """Fail closed if an incremental run or a manual edit broke a citation binding."""
    versions = {p["id"]: p.get("version", 1) for p in papers}
    if (
        item.get("statement") != item.get("text")
        or item.get("verification_status") != "SUPPORTED"
    ):
        return False
    links = item.get("bindings", [])
    if (
        not links
        or item.get("evidence_ids") != [link.get("evidence_id") for link in links]
        or item.get("dependencies")
        != list(dict.fromkeys(link.get("paper_id") for link in links))
        or item.get("evidence_id") != links[0].get("evidence_id")
        or item.get("paper_id") != links[0].get("paper_id")
    ):
        return False
    for link in links:
        e = lookup.get(link["evidence_id"])
        if (
            not e
            or not link.get("supporting_quote")
            or e.get("version", 1) != versions.get(link.get("paper_id"))
            or physical(e) | {"supporting_quote": link["supporting_quote"]} != link
            or norm(link["supporting_quote"]) not in norm(e["text"])
        ):
            return False
    return True
