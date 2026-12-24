"""Physical labels are immutable. These helpers build comparison keys only."""

from __future__ import annotations

import re
import unicodedata

from .arithmetic import Unavailable, normalized

REFERENCE = re.compile(r"\s*\[\d+(?:\s*[,–-]\s*\d+)*\]$")
YEAR = re.compile(r"(?<![\w.])(?:1[5-9]\d\d|20\d\d|21\d\d)(?![\w.])")
TOKEN = re.compile(r"[a-z]+[0-9]*|[0-9]+(?:\.[0-9]+)?|[+%↑↓]|[^\W\d_]", re.IGNORECASE)


def terms(text):
    return TOKEN.findall(normalized(text))


def checked_metric(metric, group, book):
    """Allow one trailing coordinate from the same group, never a free citation."""
    if not re.search(r"\[\s*(?:[Vv]|[A-Za-z]\s*\d)", metric):
        return metric, None
    match = re.fullmatch(r"([^\[\]]+?)\s*\[(V[1-9]\d{0,3})\]", metric)
    refs = list(group["lookup_codes"])
    for op in group["operations"]:
        if isinstance(op, dict) and isinstance(op.get("codes"), list):
            refs.extend(op["codes"])
    if not match or match[2] not in book or match[2] not in refs:
        raise Unavailable("Metric coordinate must name a single V code in this group")
    return match[1].strip(), match[2]


def split_unit_matches(metric, row, headers, unit):
    """Match a separate physical unit line, preserving SI case and exponent signs.

    None delegates to ordinary checks for metrics without a separate unit.
    """
    if len(headers) < 2 or not unit:
        return None

    def key(value):
        return " ".join(unicodedata.normalize("NFKC", value).replace("−", "-").split())

    leaf = re.fullmatch(r"\(([^()]+)\)", headers[-1])
    suffix = re.search(r"\s*/?\s*\(([^()]+)\)$", metric)
    if not leaf or not suffix:
        return None
    if key(suffix[1]) != key(leaf[1]):
        # A parenthesized method or species can be part of the row name.
        if f"({suffix[1]})" in " ".join([row, *headers[:-1]]):
            return None
        return False
    return key(leaf[1]) == key(unit) and metric_matches(
        metric[: suffix.start()], row, headers[:-1]
    )


def count_label(caption):
    """Extract one count and its object. A mixed-measure caption is ambiguous."""
    if re.search(r"[%/;]|(?:\band\b|\bor\b)(?!\s+(?:per|by|for|in|across)\b)", caption):
        return None
    noun = r"[a-z-]+(?: [a-z-]+){0,2}?"
    matches = list(
        re.finditer(
            rf"\b(?:(?:number of|counts? of) ({noun})|({noun}) counts?)"
            r"(?=$|[.:,]| (?:per|by|in|on|for|at|across|within)\b)",
            caption,
        )
    )
    if len(matches) == 1:
        m = matches[0]
        return m[0], m[1] or m[2]
    return None


def metric_matches(metric, row, column):
    """A contiguous row label plus the column measure, optionally year-qualified.

    Only remove years from column text when the requested metric has no year.
    Neither a table caption nor another cell can supply missing words.
    """
    wanted = terms(metric)
    label = terms(row)
    if not wanted or not label or len(wanted) <= len(label):
        return False
    for header in column:
        measure = terms(header)
        if not measure:
            continue
        sequences = [measure]
        years = YEAR.findall(header)
        if len(years) == 1:
            remaining = terms(YEAR.sub("", header))
            if remaining:
                sequences += [remaining, remaining + years]
        for part in sequences:
            if wanted in (label + part, part + label):
                return True
    return False


def variants(names, topic):
    """Strip reference markers, or factor a shared label out of dated columns."""
    clean = [REFERENCE.sub("", s).strip() for s in names]
    if not all(clean):
        return names
    stamps = [YEAR.findall(s) for s in clean]
    if all(len(ys) == 1 for ys in stamps) and len({ys[0] for ys in stamps}) == len(
        names
    ):
        fixed = {normalized(YEAR.sub("", s)) for s in clean}
        if len(fixed) == 1 and all(ys[0] in YEAR.findall(topic) for ys in stamps):
            return [ys[0] for ys in stamps]
    return clean
