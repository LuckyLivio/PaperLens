"""Decimal arithmetic over immutable, addressable source measurements. No expression interpreter."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation, localcontext

D = Decimal
PERCENT = "%"
POINT = "pp"
FACTOR = "×"
OPS = {
    "add",
    "subtract",
    "multiply",
    "divide",
    "maximum",
    "minimum",
    "rank",
    "mean",
    "relative_change",
    "absolute_change",
    "percentage",
    "percentage_points",
    "convert",
    "absolute_improvement",
    "relative_improvement",
}

# Exact conversion scale relative to each dimension's base unit. SI and IEC differ.
_UNITS = {
    "s": ("time", "1", ["second", "seconds", "sec", "secs", "秒"]),
    "ms": ("time", "0.001", ["millisecond", "milliseconds", "msec", "毫秒"]),
    "µs": ("time", "0.000001", ["μs", "us", "microsecond", "microseconds", "微秒"]),
    "ns": ("time", "1e-9", ["nanosecond", "nanoseconds", "纳秒"]),
    "min": ("time", "60", ["mins", "minute", "minutes", "分钟"]),
    "h": ("time", "3600", ["hr", "hrs", "hour", "hours", "小时"]),
    "d": ("time", "86400", ["days", "day", "天"]),
    "m": ("length", "1", ["meters", "meter", "metres", "metre", "米"]),
    "mm": ("length", ".001", ["millimeter", "millimeters", "毫米"]),
    "cm": ("length", ".01", ["centimeter", "centimeters", "厘米"]),
    "km": ("length", "1000", ["kilometers", "kilometer", "千米"]),
    "W": ("power", "1", ["watt", "watts", "瓦"]),
    "mW": ("power", "0.001", ["milliwatt", "milliwatts"]),
    "kW": ("power", "1000", ["kilowatt", "kilowatts"]),
    "J": ("energy", "1", ["joule", "joules", "焦耳"]),
    "kJ": ("energy", "1000", ["kilojoule", "kilojoules"]),
    "Wh": ("energy", "3600", ["watt-hour", "watt-hours"]),
    "kWh": ("energy", "3600000", ["kilowatt-hour", "kilowatt-hours"]),
    "Hz": ("frequency", "1", ["hertz"]),
    "kHz": ("frequency", "1000", ["kilohertz"]),
    "MHz": ("frequency", "1e6", ["megahertz"]),
    "GHz": ("frequency", "1e9", ["gigahertz"]),
    "g": ("mass", "1", ["grams", "gram", "克"]),
    "mg": ("mass", "0.001", ["milligram", "milligrams", "毫克"]),
    "kg": ("mass", "1000", ["kilogram", "kilograms", "千克"]),
    "B": ("bytes", "1", ["byte", "bytes"]),
    "kB": ("bytes", "1000", ["KB", "kilobyte", "kilobytes"]),
    "MB": ("bytes", "1e6", ["megabytes", "megabyte"]),
    "GB": ("bytes", "1e9", ["gigabytes", "gigabyte"]),
    "TB": ("bytes", "1e12", ["terabyte", "terabytes"]),
    "KiB": ("bytes", "1024", ["kibibyte", "kibibytes"]),
    "MiB": ("bytes", "1048576", ["mebibyte", "mebibytes"]),
    "GiB": ("bytes", "1073741824", ["gibibyte", "gibibytes"]),
    PERCENT: ("percentage", "1", ["percent", "per cent", "percentage", "百分比"]),
    POINT: ("points", "1", ["percentage point", "percentage points", "p.p.", "百分点"]),
    FACTOR: ("factor", "1", ["x", "fold", "times", "倍", "ratio"]),
}
_ALIAS = {
    unicodedata.normalize("NFKC", k): code
    for code, v in _UNITS.items()
    for k in [code, *v[2]]
}
_LONG_ALIAS = {k.casefold(): v for k, v in _ALIAS.items() if len(k) > 4}


class Unavailable(ValueError):
    """The supplied sources are insufficient or incommensurate."""


class OutputUnitUnavailable(Unavailable):
    """The requested result unit, not the source operands, failed validation."""


def mentioned_units(text):
    """Literal unit cues for retrieval only. They cannot assign a unit to an unlabeled cell."""
    text = unicodedata.normalize("NFKC", text)
    result = set()
    for alias, canonical in _ALIAS.items():
        if len(alias) == 1 and alias.islower():
            continue
        if alias.isascii() and alias.isalpha():
            seen = re.search(
                r"(?<![a-zA-Z])" + re.escape(alias) + r"(?![a-zA-Z])",
                text,
                flags=re.IGNORECASE if len(alias) > 4 else 0,
            )
        else:
            seen = alias in text
        if seen:
            result.add(canonical)
    return result


def unit(value):
    u = " ".join(unicodedata.normalize("NFKC", str(value)).split())
    if len(u) > 60 or any(c in u for c in "<>[]{}|\x60"):
        raise Unavailable("Unsafe unit")
    return _ALIAS.get(u, _LONG_ALIAS.get(u.casefold(), u))


def decimal(value):
    if isinstance(value, (float, bool)) or not isinstance(value, (str, int, D)):
        raise Unavailable("Expected a printed decimal")
    text = (
        unicodedata.normalize("NFKC", str(value))
        .strip()
        .replace("−", "-")
        .replace("﹣", "-")
    )
    if len(text) > 48 or not re.fullmatch(
        r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,2})?",
        text,
    ):
        raise Unavailable("Ambiguous or missing scalar")
    try:
        n = D(text.replace(",", ""))
    except InvalidOperation as exc:
        raise Unavailable("Malformed decimal") from exc
    if not n.is_finite() or abs(n.adjusted()) > 36 or len(n.as_tuple().digits) > 26:
        raise Unavailable("Quantity out of bounds")
    return n


def convert(n, source, target):
    a, b = unit(source), unit(target)
    if a == b:
        return n
    if a not in _UNITS or b not in _UNITS or _UNITS[a][0] != _UNITS[b][0]:
        raise Unavailable("Units are not compatible")
    return n * D(_UNITS[a][1]) / D(_UNITS[b][1])


def normalized(s):
    return " ".join(unicodedata.normalize("NFKC", str(s)).casefold().split())


@dataclass(frozen=True)
class Observation:
    key: str
    number: str
    unit: str
    metric: str
    setting: str
    paper_id: str
    evidence_id: str
    entity: str = ""


def checked(operands, op):
    if not operands or len(operands) > 128:
        raise Unavailable("Missing or excessive operands")
    if len({x.key for x in operands}) != len(operands):
        raise Unavailable("Duplicate operand")
    if not all(x.key and x.evidence_id and x.paper_id for x in operands):
        raise Unavailable("No source")
    if len(operands) > 1:
        if not all(normalized(x.metric) and normalized(x.setting) for x in operands):
            raise Unavailable("Unspecified condition or metric")
        if len({normalized(x.setting) for x in operands}) > 1:
            raise Unavailable("Different measurement contexts")
        if (
            op not in ("multiply", "percentage")
            and len({normalized(x.metric) for x in operands}) > 1
        ):
            raise Unavailable("Different metrics")
    return [decimal(x.number) for x in operands]


def fmt(n, digits=None):
    if digits is not None:
        if type(digits) is not int or not 0 <= digits <= 12:
            raise Unavailable("Invalid result precision")
        n = n.quantize(D(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    if n.is_zero():
        n = n.copy_abs()
    s = format(n, "f")
    return s.rstrip("0").rstrip(".") if "." in s and digits is None else s


def calculate(op, operands, *, output_unit="", digits=None, lower_is_better=False):
    """Binary operations use the first source as minuend/numerator/new measurement."""
    if op not in OPS:
        raise Unavailable("Unknown operation")
    if op == "convert":
        if len(operands) != 1:
            raise Unavailable("Conversion requires a target and exactly one source")
        if not output_unit:
            raise OutputUnitUnavailable(
                "Conversion requires a target and exactly one source"
            )
    elif op in ("mean", "minimum", "maximum", "rank"):
        if len(operands) < 2:
            raise Unavailable("Need at least two observations")
    elif len(operands) != 2:
        raise Unavailable("Expected two observations")
    with localcontext() as context:
        context.prec = 100
        original = checked(operands, op)
        units = [unit(x.unit) for x in operands]
        try:
            requested = unit(output_unit)
        except Unavailable as exc:
            raise OutputUnitUnavailable(str(exc)) from exc
        use = units[0]
        if op == "multiply":
            if all(units):
                raise Unavailable("Multiplication requires a dimensionless operand")
            use = next((u for u in units if u), "")
            values = original
        else:
            values = [convert(n, u, use) for n, u in zip(original, units, strict=True)]
        first, last = values[0], values[-1]
        increasing = D(-1 if lower_is_better else 1)
        if (
            op in ("divide", "relative_change", "percentage", "relative_improvement")
            and last == 0
        ):
            raise Unavailable("Zero denominator")
        if op in ("relative_change", "relative_improvement") and last < 0:
            raise Unavailable("Negative reference needs an explicit convention")
        if op == "add":
            answer = first + last
        elif op in (
            "subtract",
            "absolute_change",
            "absolute_improvement",
            "percentage_points",
        ):
            answer = first - last
            if op == "absolute_improvement":
                answer *= increasing
            if op == "percentage_points" or use == PERCENT:
                if use not in (POINT, PERCENT):
                    raise Unavailable("Percentage points require percentages")
                use = POINT
        elif op == "multiply":
            answer = first * last
        elif op == "divide":
            answer = first / last
            use = FACTOR
        elif op == "percentage":
            answer = 100 * first / last
            use = PERCENT
        elif op in ("relative_change", "relative_improvement"):
            answer = 100 * (first - last) / last
            if op == "relative_improvement":
                answer *= increasing
            use = PERCENT
        elif op == "maximum":
            answer = max(values)
        elif op == "minimum":
            answer = min(values)
        elif op == "mean":
            answer = sum(values) / len(values)
        elif op == "convert":
            answer = first
        else:
            if requested:
                raise OutputUnitUnavailable("A rank is unitless")
            # Competition ranking with equal positions for tied observations.
            result = {
                x.key: 1 + sum(v * increasing > n * increasing for v in values)
                for x, n in zip(operands, values, strict=True)
            }
            return {
                "op": op,
                "ranks": result,
                "operands": [x.key for x in operands],
                "lower_is_better": lower_is_better,
            }
        if requested and requested != use:
            try:
                answer = convert(answer, use, requested)
            except Unavailable as exc:
                raise OutputUnitUnavailable(str(exc)) from exc
            use = requested
        if abs(answer.adjusted()) > 80:
            raise Unavailable("Result out of bounds")
        rounded = fmt(answer, 12 if digits is None else digits)
        if digits is None:
            rounded = fmt(D(rounded))
            if not D(rounded) and answer:
                raise Unavailable("Precision insufficient to express result")
        out = {
            "op": op,
            "result": rounded,
            "unit": use,
            "digits": digits,
            "operands": [x.key for x in operands],
            "inputs": [
                {
                    "value": str(n),
                    "unit": u,
                    "source": x.evidence_id,
                    "paper_id": x.paper_id,
                }
                for x, n, u in zip(operands, original, units, strict=True)
            ],
            "lower_is_better": lower_is_better,
        }
        if op in ("minimum", "maximum"):
            out["ties"] = [
                x.key
                for x, n in zip(operands, values, strict=True)
                if n == (min(values) if op == "minimum" else max(values))
            ]
        return out
