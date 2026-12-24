"""Recover a direct quotation when a reviewed paraphrase fails independent NLI."""

from __future__ import annotations

import re

from . import claims, context, pipeline, verify
from . import requests as req
from .retrieval import lexical


def anchors(text):
    return {word for word in lexical(text) if len(word) >= 4}


def extract(item, source, published):
    """Select a unique source sentence, retaining the previous sentence for NLI."""
    original = source["text"]
    words = anchors(item["text"])
    candidates = []
    lines = context.sentences(original)
    for j, line in enumerate(lines):
        matched = words & anchors(line)
        if (
            len(matched) < 4
            or len(matched) * 2 < len(words)
            or not matched.intersection(anchors(item["question"]))
            or not 38 <= len(line) <= 380
            or not re.fullmatch(r"[A-Z].+[.!?]", line)
            or original.count(line) != 1
            or verify.quantities(line)
            or re.search(r"\[\d+(?:[-,]\s*\d+)*\]", line)
        ):
            continue
        if not matched - published:
            continue
        # Keep a contiguous context window, never compare a quote only to itself.
        window = " ".join(lines[j - 1 : j + 1] if j else lines[:2])
        if window != line and window in original and len(window) <= 950:
            candidates.append((line, window))
    if len(candidates) == 1:
        return candidates[0]


def select(items, ctx, approved):
    for index, old in enumerate(items):
        if (
            old["id"] not in approved
            or old["status"] != "insufficient"
            or old["kind"] != "reported"
            or old.get("issue") != "none"
            or old.get("vote") != "SUPPORTED"
            or old.get("checks", {}).get("hard")
            or (old.get("nli_contradiction") or 0) < 0.90
            or req.zh(old["question"])
            or req.zh(old["text"])
            or len(old["evidence_ids"]) != 1
            or not old["dimension_ids"]
            or verify.quantities(old["text"])
        ):
            continue
        source = ctx.book.get(ctx.codes.get(old["evidence_id"]))
        if (
            not source
            or source.get("source_format") != "paragraph40"
            or source["paper_id"] != old["paper_id"]
            or source.get("paragraph_reference_marks")
        ):
            continue
        known = {
            w
            for it in items
            if it["status"] == "supported" and old["paper_id"] in it["dependencies"]
            for w in anchors(it["text"])
        }
        pair = extract(old, source, known)
        if pair:
            return index, source, pair


def retry(items, ctx, policy, stages, *, approved):
    """Reject the paraphrase permanently. Check at most one new extract separately."""
    job = select(items, ctx, approved)
    if job is None:
        return items, None
    idx, source, (quote, window) = job
    old = items[idx]
    log = {
        "previous": old,
        "quote": quote,
        "window": window,
        "accepted": False,
    }
    try:
        candidate = claims.bind(
            old["question"],
            ctx.papers,
            f"“{quote}”",
            [source],
            quotes=[quote],
            dimensions=old["dimension_ids"],
            writer=old["writer"],
            reason="同一出处的逐字引文，待复核。",
        )
        if any(i["id"] == candidate["id"] for i in items):
            return items, log
        with pipeline.local(policy, stages) as client:
            report = verify.inspect(client, ctx, [candidate], repair=False)
        log["review"] = report
        [reviewed] = report["items"]
        if reviewed["status"] != "supported":
            return items, log
        [checked] = pipeline.independent([reviewed], [source], ctx.papers)
        log["original_scope"] = checked
        if checked["status"] != "supported":
            return items, log
        [local] = pipeline.independent(
            [reviewed], [source | {"text": window}], ctx.papers
        )
        log["adjacent_scope"] = local
        if (
            local["status"] != "supported"
            or local["nli"] < 0.8
            or not claims.intact(checked, {source["id"]: source}, ctx.papers)
        ):
            return items, log
        result = list(items)
        result[idx] = checked | {
            "origin": "extract",
            "repaired_from": old.get("repaired_from", old["id"]),
            "reason": "转述存在语义分歧，改引原句，已复核段落及相邻句。",
        }
        log["accepted"] = True
        return result, log
    except (ValueError, TypeError, RuntimeError, KeyError, OSError, ImportError) as exc:
        log["error"] = type(exc).__name__
        return items, log
