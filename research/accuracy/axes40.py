"""Physical labels are immutable. These helpers build comparison keys only."""

from __future__ import annotations

import re

from .arithmetic import normalized

REFERENCE = re.compile(r"\s*\[\d+(?:\s*[,–-]\s*\d+)*\]$")
YEAR = re.compile(r"(?<![\w.])(?:1[5-9]\d\d|20\d\d|21\d\d)(?![\w.])")
TOKEN = re.compile(r"[a-z]+[0-9]*|[0-9]+(?:\.[0-9]+)?|[+%↑↓]|[^\W\d_]", re.IGNORECASE)


def terms(text):
    return TOKEN.findall(normalized(text))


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
