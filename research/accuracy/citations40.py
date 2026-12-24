"""Conservative source checks after semantic review. Never create a positive vote."""

from __future__ import annotations

import re

from . import claims

# NUM's alphanumeric exclusion can backtrack from "2.75ms" to the integer 2.
# Separate measured values from known suffixes without splitting part numbers.
_UNIT = re.compile(
    r"(?<![a-zA-Z0-9_.])([+-]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"(?=(?:ns|[μµum]?s|sec|min|hr|h|pp|[KMGT]i?B|[kMGT]?Hz|[mk]?[WJg]|[cmk]?m|x)"
    r"(?![a-zA-Z0-9_]))"
)


def normalize_units(text):
    """Make attached measurement units visible to the existing quantity check."""
    return _UNIT.sub(r"\1 ", text)


_ROLES = {
    "dataset": "dataset",
    "data set": "dataset",
    "数据集": "dataset",
    "method": "method",
    "algorithm": "method",
    "方法": "method",
    "算法": "method",
    "metric": "metric",
    "指标": "metric",
}
_NAME = r"(?<![A-Za-z0-9_.+-])([A-Za-z][A-Za-z0-9_.+-]*)"
_ROLE = r"(dataset|data set|method|algorithm|metric)\b"
_LABEL = re.compile(_NAME + r"\s+(?:(?:is|was)\s+(?:an?\s+)?)?" + _ROLE, re.IGNORECASE)
_PREFIX = re.compile(r"\b" + _ROLE + r"\s+" + _NAME, re.IGNORECASE)
_ZH_LABEL = re.compile(
    _NAME + r"\s*(?:是(?:一种|一个)?|作为)?\s*(方法|算法|数据集|指标)"
)
_GENERIC = {"an", "the", "this", "that", "each", "our", "it", "which", "both"}
_DECLARATION = re.compile(
    _NAME + r"\s+(?:is|was)\s+(not\s+)?(?:an?\s+)?" + _ROLE, re.IGNORECASE
)
_HEADING = re.compile(
    r"(?:^|(?<=[.!?])\s+)\((?:[ivxlcdm]+|\d+)\)\s+([^.!?\n]{1,80})\.\s+", re.IGNORECASE
)


def _labels(text):
    # Ordinary modifiers such as "statistical" or "proposed" aren't names.
    labels = _LABEL.findall(text) + _ZH_LABEL.findall(text)
    labels.extend((name, role) for role, name in _PREFIX.findall(text))
    return {
        (name.rstrip(".").casefold(), _ROLES[role.casefold()])
        for name, role in labels
        if name.casefold() not in _GENERIC
        and any(c.isupper() or c.isdigit() for c in name)
    }


def _box(entry):
    box = entry.get("bbox")
    if (
        isinstance(box, (list, tuple))
        and len(box) == 4
        and all(isinstance(v, (float, int)) for v in box)
        and box[0] < box[2]
        and box[1] < box[3]
    ):
        return tuple(box)
    return None


def _table_roles(table, evidence):
    """Only a typed column or its exact, geometrically matching transcription."""
    cells = table.get("cells") or []
    if cells and isinstance(cells[0], list):
        for j, label in enumerate(cells[0]):
            role = _ROLES.get(str(label).strip().casefold().removesuffix("s"))
            if role:
                for row in cells[1:]:
                    if isinstance(row, list) and len(row) == len(cells[0]):
                        yield str(row[j]).strip().casefold(), role, table["id"]

    # A synthesized "Row" heading doesn't identify the outer column band.
    # Require an actual PDF header containing every label in physical order.
    heads = {}
    for cell in table.get("observations") or []:
        headers = cell.get("column_headers") or []
        if headers and (box := _box(headers[0])):
            heads[box] = headers[0]["text"]
    if len(heads) < 2 or not table.get("paper_id") or not table.get("page"):
        return
    labels = [heads[b] for b in sorted(heads)]
    prefix = " ".join(labels) + " "
    for card in evidence:
        if (
            card.get("kind") != "text"
            or card.get("page") != table["page"]
            or card.get("paper_id") != table["paper_id"]
            or card.get("version", 1) != table.get("version", 1)
        ):
            continue
        first, _, names = card["text"].strip().partition(" ")
        role = _ROLES.get(first.casefold().removesuffix("s"))
        if not role or not (names + " ").startswith(prefix):
            continue
        band = _box(card)
        if band and all(
            band[0] <= x0 and band[1] <= y0 and x1 <= band[2] and y1 <= band[3]
            for x0, y0, x1, y1 in heads
        ):
            for name in labels:
                yield name.casefold(), role, card["id"]


def _phrases(text):
    phrases = set()
    for line in re.split(r"[.!?;\n]", text.casefold()):
        words = re.findall(r"[a-z0-9]+", line)
        phrases.update(tuple(words[i : i + 5]) for i in range(len(words) - 4))
    return phrases


def _sibling(entity, statement, cards):
    """Require a copied phrase under a different numbered heading.

    Absence of shared vocabulary alone says nothing about a paraphrase.
    """
    phrases = _phrases(statement)
    if not phrases:
        return None
    suspect = {}
    corroborated = set()
    for card in cards:
        if card.get("kind") != "text":
            continue
        text = card["text"]
        marks = list(_HEADING.finditer(text))
        matches = [m for m in marks if m[1].casefold() == entity]
        if len(matches) != 1 or len(marks) < 2:
            if re.search(rf"(?<![\w-]){re.escape(entity)}(?![\w-])", text.casefold()):
                corroborated.update(phrases & _phrases(text))
            continue
        local = matches[0]
        sections = [
            (m, text[m.end() : n.start() if n else None])
            for m, n in zip(marks, marks[1:] + [None], strict=True)
        ]
        body = next(s for m, s in sections if m == local)
        corroborated.update(phrases & _phrases(body))
        local_words = set(re.findall(r"[a-z]+", body.casefold()))
        for m, passage in sections:
            if m != local:
                for phrase in sorted(phrases & _phrases(passage)):
                    if len({w for w in phrase if len(w) >= 4} - local_words) >= 2:
                        suspect[phrase] = {
                            "source": card["id"],
                            "section": m[1],
                            "phrase": " ".join(phrase),
                        }
    return next(
        (hit for phrase, hit in suspect.items() if phrase not in corroborated), None
    )


def _conflicts(statement, cards, evidence):
    labels = _labels(statement)
    if not labels:
        return []
    typed, denied = set(), set()
    for card in cards:
        if card.get("kind") == "table":
            typed.update(_table_roles(card, evidence))
        else:
            for name, negative, role in _DECLARATION.findall(card["text"]):
                target = denied if negative else typed
                target.add((name.casefold(), _ROLES[role.casefold()], card["id"]))
    errors = []
    for entity, role in sorted(labels):
        known = {r for name, r, _ in typed if name == entity}
        contrary = {k for name, r, k in denied if (name, r) == (entity, role)}
        if known and role not in known:
            contrary.update(k for name, _, k in typed if name == entity)
        if contrary:
            errors.append({"entity": entity, "role": role, "sources": sorted(contrary)})
        if (
            role == "dataset"
            and len(labels) == 1
            and (hit := _sibling(entity, statement, cards))
        ):
            errors.append({"entity": entity, **hit})
    return errors


def guard(items, evidence):
    """Keep prior rejections, extracts, and calculations. Leave untyped names alone."""
    lookup = {e["id"]: e for e in evidence}
    output, audit = [], []
    for item in items:
        if item.get("origin") == "model" and item.get("status") == "supported":
            cards = [lookup[k] for k in item["evidence_ids"] if k in lookup]
            conflicts = _conflicts(item["text"], cards, evidence)
            if conflicts:
                audit.append({"claim_id": item["id"], "conflicts": conflicts})
                item = claims.verdict(
                    item,
                    "INSUFFICIENT",
                    "所述实体类型或实验分组与引文不符。",
                    citation_conflicts=conflicts,
                )
        output.append(item)
    return output, audit
