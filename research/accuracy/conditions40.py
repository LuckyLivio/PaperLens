"""Compile contrasts explicitly requested on measured axes of physical grids."""

from __future__ import annotations

import re
from collections import defaultdict
from decimal import Decimal

from .arithmetic import Unavailable, normalized
from .programs import PP, caption, explicit_metrics, label, path, phrase, scope

_PERCENT = re.compile(r"([a-z]+(?:[ -][a-z]+){0,3})\s+%")
_BY = re.compile(r"([a-z]+(?:[ -][a-z]+){0,4}) by ([a-z]+(?:[ -][a-z]+){0,2})[.]?")
_TABLE = re.compile(r"(?:\btable|表)\s*([0-9]{1,3})(?![a-z0-9])")
_METHOD = re.compile(r"([a-z]+)[-‐‑]based ([a-z]+(?: [a-z]+){1,6})[.]?")


def percent_scale(table):
    """Only uniform percentage columns with an explicit common outcome by condition."""
    headers = set()
    for cell in table["cells"]:
        name = _PERCENT.fullmatch(normalized(cell["column"]))
        if (
            not name
            or len(cell["column_headers"]) != 1
            or cell["unit"] not in ("", "%")
            or not re.fullmatch(r"\d+(?:\.\d+)?", cell["number_text"])
            or Decimal(cell["number_text"]) > 100
        ):
            return
        headers.add(name[1])
    if len(headers) < 2:
        return
    for cell in table["cells"]:
        if not cell["unit"]:
            cell.update(unit="%", unit_source="column")


def percent_axis(topic, entries, metric, raw):
    """The row is fixed. The two requested column labels must be conditions."""
    if (
        len(entries) != 2
        or not PP.search(topic)
        or raw.get("op") not in ("percentage_points", "subtract")
    ):
        return
    a, b = entries
    if (
        scope(a) != scope(b)
        or a.cell["r"] != b.cell["r"]
        or a.cell["c"] == b.cell["c"]
        or path(a, "row") != path(b, "row")
        or any(e.cell["unit"] != "%" or len(path(e, "column")) != 1 for e in entries)
    ):
        return
    group = _BY.fullmatch(caption(a))
    if not group or caption(a) != caption(b):
        return
    headers = [normalized(e.cell["column"]) for e in entries]
    names = [m[1] for s in headers if (m := _PERCENT.fullmatch(s))]
    if (
        len(set(names)) != 2
        or explicit_metrics(" ".join(names))
        or label(metric) not in (*headers, *names, group[1])
        or not all(
            re.search(
                r"(?<![a-z0-9])" + re.escape(normalized(s)) + r"(?![a-z0-9])",
                normalized(topic),
            )
            for s in (*names, *path(a, "row"), *group[1].split())
        )
    ):
        return
    # Percentage columns headed by two metrics are not interchangeable. Require
    # the actual caption's outcome and an explicitly ordered comparison.
    q = normalized(topic)

    def ordered(first, second):
        x, y = (r"\b" + re.escape(s) + r"\b" for s in (first, second))
        return any(
            re.search(s, q)
            for s in (
                x + r"(?: value)?\s+minus\s+(?:the\s+)?" + y,
                r"\bsubtract\s+(?:the\s+)?"
                + y
                + r"(?: value)?\s+from\s+(?:the\s+)?"
                + x,
                x + r"\s*减(?:去)?\s*" + y,
            )
        )

    if not ordered(*names) or ordered(*reversed(names)):
        raise Unavailable("Missing or conflicting minuend for percentage contrast")
    return {
        "axis": "column",
        "fixed": [*path(a, "row"), group[1]],
        "variants": names,
        "measure": group[1],
        "condition": group[2],
    }


def _signature(view):
    matrix = defaultdict(dict)
    for c in view["observations"]:
        if c["column"] in matrix[c["row"]]:
            return
        matrix[c["row"]][c["column"]] = c["unit"]
    if not matrix or view.get("parts", 1) != 1 or view.get("panel"):
        return
    if len({tuple(cols) for cols in matrix.values()}) != 1:
        return
    return dict(matrix)


def method_axis(topic, entries, raw, rows):
    """Bind a named reference table and one alternative with an identical metric grid."""
    if len(entries) != 2 or raw.get("op") not in (
        "relative_change",
        "relative_improvement",
    ):
        return
    a, b = entries
    if not re.search(
        r"relative (?:change|increase|improvement|decrease)|percent(?:age)? (?:change|increase|decrease|improvement)|相对.{0,20}(?:提高|提升|降低|减少|变化|百分)",
        normalized(topic),
    ):
        return
    if (
        a.paper != b.paper
        or a.view["table_id"] == b.view["table_id"]
        or any(path(a, k) != path(b, k) for k in ("row", "column"))
        or any(not phrase(x, topic) for x in (*path(a, "row"), *path(a, "column")))
    ):
        return
    signature = _signature(a.view)
    if not signature or signature != _signature(b.view):
        return
    methods = [_METHOD.fullmatch(caption(e)) for e in entries]
    if (
        not all(methods)
        or methods[0][2] != methods[1][2]
        or methods[0][1] == methods[1][1]
    ):
        return
    q = normalized(topic)
    numbers = [str(e.view.get("table_number")) for e in entries]
    if (
        len(set(numbers)) != 2
        or set(_TABLE.findall(q)) != set(numbers)
        or not re.search(r"method|approach|strateg|model|方法|模型|策略", q)
    ):
        return
    for number, entry in zip(numbers, entries, strict=True):
        matches = {
            r.get("table_id")
            for r in rows
            if r.get("paper_id") == a.paper
            and str(r.get("table_number")) == number
            and r.get("observations")
        }
        if matches != {entry.view["table_id"]}:
            return
    refs = {
        m[1]
        for m in _TABLE.finditer(q)
        if re.search(
            r"(?:以|用|相对于?|relative to|compared (?:with|to)|from|baseline(?: in)?)\s*$",
            q[: m.start()],
        )
        or re.match(
            r"[^。？；，,.!?;]{0,55}(?:为基准|为基数|为参照|作为基线|as (?:a |the )?(?:baseline|reference))",
            q[m.end() :],
        )
    }
    if refs != {numbers[1]} or raw.get("lower_is_better"):
        raise Unavailable("Explicit reference table must be the denominator")
    return {
        "axis": "table",
        "fixed": [*path(a, "row"), *path(a, "column"), methods[0][2]],
        "variants": ["table " + n for n in numbers],
        "baseline_table": numbers[1],
    }
