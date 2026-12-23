"""Narrow validation repairs. Never change the physical passage or borrow another source."""

import re

from . import semantics as sem
from . import strong_verify as prior

LOCATION = re.compile(
    r"\bresults? in (?=(?:the )?(?:appendix|figure|table|section|supplement|chapter)\b)", re.I
)
TIME_HEADER = re.compile(
    r"\b(?:latency|time|runtime|duration)\s*[\[(](ms|s|seconds?)[\])]\s*(?:\([↓↑]\)|[↓↑])?", re.I
)
NUM = r"\d+(?:\.\d+)?"
LABEL = r"[a-zA-Z][a-zA-Z0-9._+-]*"
ROWS = re.compile(rf"(?<!\S)({LABEL})((?:\s+{NUM}(?=\s|$)){{2,10}})")
METHODS = re.compile(r"\b(?:methods?|models?|approaches?)\s+((?:[\w.+-]+\s+){2,10})", re.I)


def flat_column(premise, claim):
    """Check simple rectangular numeric text tables with an unambiguous row and labelled headers."""
    if not sem.numbers(claim):
        return None
    for head in METHODS.finditer(premise):
        body = premise[head.start(1) :]
        rows = list(ROWS.finditer(body))
        if len(rows) < 2:
            continue
        headers = body[: rows[0].start()].split()
        labels = [m[1] for m in rows]
        if (
            len(headers) < 2
            or len(headers) > 10
            or len(set(headers)) != len(headers)
            or len(set(labels)) != len(rows)
        ):
            continue
        if any(len(m[2].split()) != len(headers) for m in rows):
            continue

        def named(values):
            return [
                i
                for i, v in enumerate(values)
                if re.search(r"(?<![\w-])" + re.escape(v) + r"(?![\w-])", claim, re.I)
            ]

        r, c = named(labels), named(headers)
        if len(r) != 1 or len(c) != 1:
            continue
        cell = rows[r[0]][2].split()[c[0]]
        values = sem.numbers(claim)
        if cell not in values and any(set(values).intersection(row[2].split()) for row in rows):
            return "conflict", "测量值出现在表中另一行或另一列"
    return None


def labelled_time(premise, claim):
    """Recognize a repeated final time column. Require explicit row name and unit, unique value and matching width."""
    match = list(re.finditer(r"(?<![\w.])(" + NUM + r")\s*(ms|s|seconds?)\b", claim, re.I))
    if len(match) != 1 or not re.search(r"\btable\s+\d+", premise, re.I):
        return None
    value, unit = match[0].groups()

    def canon(u):
        return "ms" if u.lower() == "ms" else "s"

    headers = list(TIME_HEADER.finditer(premise))
    for j, header in enumerate(headers):
        if canon(header[1]) != canon(unit):
            continue
        body = premise[header.end() : headers[j + 1].start() if j + 1 < len(headers) else None].strip()
        rows = list(ROWS.finditer(body))
        if len(rows) < 2 or rows[0].start() != 0:
            continue
        width = len(rows[0][2].split())
        if any(len(m[2].split()) != width for m in rows):
            continue
        if any(body[a.end() : b.start()].strip() for a, b in zip(rows, rows[1:])):
            continue
        labels = [m[1] for m in rows]
        if len(set(labels)) != len(labels) or sum(m[2].split().count(value) for m in rows) != 1:
            continue
        target = [m for m in rows if re.search(r"(?<![\w-])" + re.escape(m[1]) + r"(?![\w-])", claim, re.I)]
        if len(target) != 1:
            continue
        if target[0][2].split()[-1] != value:
            return ("conflict", "行名或时间列与原表不一致")
        # Admit only one unqualified cell, with the entire condition descriptor
        # present in this header. A second fact needs its own independent check.
        left = claim[: match[0].start()] + " " + claim[match[0].end() :]
        if sem.NEG.search(left) or sem.STRONG.search(left) or sem.CAUSE.search(left):
            return None
        prefix = premise[max(headers[j - 1].end() if j else 0, header.start() - 140) : header.end()]
        prefix = re.split(r"(?<=[.!?])\s+|(?<=\d)\s+(?=\()", prefix)[-1]
        left = re.sub(r"(?i)\btable\s+\d+\b", "", left)
        left = re.sub(re.escape(target[0][1]), "", left, flags=re.I)
        left = re.sub(
            r"(?i)\b(?:is|was|has|with|the|for|at|on|in|of|it|took|reported|elapsed|takes|records|reports|a|an)\b",
            " ",
            left,
        )
        if any(token not in prefix.lower() for token in re.findall(r"[\w-]+", left.lower())):
            return None
        if not re.search(r"(?i)\b(?:time|duration|latency|runtime|takes|took|elapsed)\b", claim):
            return None
        # An equivalent surface form only for guard and NLI. Keep the source text intact.
        return ("header", claim[: match[0].start()] + value + claim[match[0].end() :])
    return None


def candidate(row, body, claim):
    if row.get("editor") is not True or row.get("nli") is not None or row.get("edited"):
        return None
    binding = labelled_time(body, claim)
    cleaned = LOCATION.sub("results recorded in ", claim)
    if binding and binding[0] == "header":
        cleaned = binding[1]
        role = "同表时间列单位、行名与唯一数值"
    elif cleaned != claim:
        role = "章节位置用语"
    else:
        return None
    if prior.scope(body, cleaned)[0]:
        return None
    return cleaned, role
