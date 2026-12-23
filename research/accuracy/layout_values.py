"""Literal measurements in PDF tables. No extrapolation or arithmetic."""

import re
import unicodedata
from functools import lru_cache

_NUMBER = r"[+\-−]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:[Ee][+\-−]?\d+)?"
_UNIT = (
    r"%|‰|×|x|[kMGTPE]?i?[Bb]|[kmnμµ]?s|sec(?:onds?)?|min(?:ute)?s?|h(?:ours?)?|"
    r"hrs?|days?|[kMG]?Hz|[kM]?W|[mk]?J|[kmcμ]?m|kg|g|fps|dB|[μm]?mol|°(?:C|F)?|K|"
    r"[kmMGT]?(?:FLOPs?|MACs?)|(?:images|frames|tokens|samples)/s"
)
# Only complete cells. In particular do not read the first number of a tuple,
# an interval, an inequality, a citation, a resolution or a scientific formula.
_SCALAR = re.compile(
    rf"(?P<value>{_NUMBER})(?P<pre>%?)(?P<between>[†‡*]*)"
    rf"(?:(?:±|\+/-)(?P<sd>{_NUMBER})|\((?P<paren>{_NUMBER})\))?"
    rf"(?P<unit>{_UNIT})?(?P<marks>[†‡*]*)"
)
UNIT_TOKEN = re.compile(_UNIT)
_UNIT_LABEL = re.compile(
    rf"[\[(]\s*(?:[Ii]n\s+)?({_UNIT})\s*[\])]|(?:^|\s)[Ii]n\s+({_UNIT})(?!\w)"
)
_TIME_LABEL = re.compile(
    r"\bin\s+(seconds?|minutes?|hours?|days?|secs?|mins?|hrs?)\b", re.IGNORECASE
)
_UNIT_SCOPE = re.compile(
    rf"(\w+)\s+(?:is|are)\s+(?:given|shown|reported|measured|expressed)\s+in\s+({_UNIT})(?!\w)",
    re.IGNORECASE,
)
_GENERIC_SUBJECTS = {"results", "times", "values", "measurements", "numbers"}
_TIME_NAMES = {
    "secs": "s",
    "sec": "s",
    "second": "s",
    "seconds": "s",
    "mins": "min",
    "minute": "min",
    "minutes": "min",
    "hr": "h",
    "hrs": "h",
    "hour": "h",
    "hours": "h",
}
BLANK = frozenset(
    {
        "-",
        "–",
        "—",
        "−",
        "--",
        "/",
        "\\",
        "n/a",
        "N/A",
        "NA",
        "n/a.",
        "N/A.",
        "n/f",
        "N/F",
    }
)
FLAGS = frozenset({"×", "✓", "✔", "✗", "✘", "☑", "☐", "✕"})


def compact(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def canonical(unit):
    return _TIME_NAMES.get(unit, unit)


@lru_cache(maxsize=2048)
def measurement(text):
    """Return (number, uncertainty, unit, separator, note markers) for a scalar."""
    if len(text) > 96 or re.search(r"\d\s+\d", text):
        return None
    match = _SCALAR.fullmatch(compact(text))
    if not match:
        return None
    unit = match["unit"] or match["pre"]
    if match["pre"] and (
        unit != "%" or match["unit"] and not (match["sd"] or match["paren"])
    ):
        return None
    return (
        match["value"],
        match["sd"] or match["paren"] or "",
        canonical(unit),
        "±" if match["sd"] else "()" if match["paren"] else "",
        match["between"] + match["marks"],
    )


@lru_cache(maxsize=512)
def _labels(text, context):
    found = {
        canonical(m[1] or m[2])
        for m in _UNIT_LABEL.finditer(text)
        if not context
        or m[1]
        or m[2]
        and re.search(
            r"\b(?:measured|shown|given|reported|expressed)\s*$",
            text[: m.start()],
            re.IGNORECASE,
        )
    }
    found.update(canonical(m[1].lower()) for m in _TIME_LABEL.finditer(text))
    if text.strip() == "%":
        found.add("%")
    return found


def resolve_unit(unit, row, column, panel, caption):
    """Do not turn a setting like 25% noise, or a missing unit, into a scale."""
    if unit:
        return unit, "value"
    for field, text in (
        ("column", column),
        ("row", row),
        ("panel", panel),
        ("caption", caption),
    ):
        if field in {"panel", "caption"}:
            text = re.sub(r"(^|[.:]\s+)\([a-z]\)\s+", r"\1", text)
        matches = _labels(text, field in {"caption", "panel"})
        if field in {"caption", "panel"}:
            for match in _UNIT_SCOPE.finditer(text):
                subject = match[1].lower()
                scope = row + " " + column + (" " + panel if field == "caption" else "")
                if subject not in _GENERIC_SUBJECTS and not re.search(
                    rf"\b{re.escape(subject)}\b", scope, re.IGNORECASE
                ):
                    matches = matches - {
                        canonical(match[2]),
                        canonical(match[2].lower()),
                    }
        if matches:
            if len(matches) > 1:
                return "", "ambiguous"
            return next(iter(matches)), field
    return "", ""
