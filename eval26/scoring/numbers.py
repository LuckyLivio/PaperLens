"""Check published decimal tokens. No product calculator or model metadata is used."""

import re
import unicodedata
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, localcontext
from functools import lru_cache
from itertools import pairwise


def clean(text):
    value = unicodedata.normalize("NFKC", str(text)).casefold()
    value = value.translate(str.maketrans("−‐‑‒–—﹣", "-------")).replace("\u00ad", "")
    return " ".join(value.split())


# Result units are strict. Percent and percentage points must never be interchangeable.
UNITS = {
    "percentage points": (
        "percentage point",
        "percent points",
        "percent point",
        "pp",
        "p.p.",
        "个百分点",
        "百分点",
    ),
    "%": ("percent", "per cent", "percentage"),
    "x": ("×", "times", "fold", "倍"),
    "s": ("sec", "secs", "seconds", "second", "秒"),
    "ms": ("msec", "milliseconds", "millisecond", "毫秒"),
    "min": ("minutes", "minute", "mins", "分钟"),
    "h": ("hours", "hour", "hrs", "hr", "小时"),
    "GB": ("gigabytes", "gigabyte"),
    "MB": ("megabytes", "megabyte"),
    "KB": ("kilobytes", "kilobyte"),
    "GiB": ("gibibytes", "gibibyte"),
    "MiB": ("mebibytes", "mebibyte"),
    "dB": ("decibels", "decibel", "分贝"),
    "points": ("point", "分"),
    "samples": ("sample", "样本", "个样本"),
    "parameters": ("parameter", "参数", "个参数"),
    "items": ("item", "条目"),
    "users": ("user", "用户"),
    "events": ("event", "事件"),
    "entities": ("entity", "实体"),
    "sentences": ("sentence", "句子"),
    "tokens": ("token", "词元"),
    "steps": ("step", "步"),
    "epochs": ("epoch",),
    "fps": ("frames per second",),
    "kg": ("kilograms", "kilogram"),
    "m": ("meters", "meter"),
    "km": ("kilometers", "kilometer"),
    "mm": ("millimeters", "millimeter"),
    "Hz": ("hertz",),
    "J": ("joules", "joule"),
    "W": ("watts", "watt"),
}

# ASCII token boundaries keep adjacent CJK predicates visible. Retain negative
# signs, but a binary subtraction operator belongs to the expression, not a cell.
NUMBER = re.compile(
    r"(?<![a-z0-9_.])([+-]?)\s*((?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)(?![0-9]|\.[0-9])"
)
RESULT = re.compile(
    r"(?:=|≈|≃|→|=>)\s*(?:[+$¥~(]*\s*)$|"
    r"\b(?:result|total|sum|difference|change|ratio|mean|average|increase|decrease|drop|reduction|"
    r"decreased?|increased?|differs?|drops?|reduced?|saves?|saved|savings|speedup|speed-up|"
    r"relative|improvement|faster|gain|gap|delta|equals?|yield[s]?|represents?|share|"
    r"amounts? to|accounts? for|takes? up|fraction|product|quotient|multiplied|remaining|combined)\b|"
    r"计算|结果|合计|共计|总计|总耗时|总时间|均值|平均|之和|相差|差额|差值|变化|减少|降低|下降|增加|上升|"
    r"相对|提升|提高|节约|节省|省时|加速|比例|占|比值|倍数|得出|等于"
)
POST_RESULT = re.compile(
    r"^\s*(?:faster|slower|(?:percent(?:age)? )?(?:less|more)|of (?:the )?(?:baseline|original)|"
    r"speedup|speed-up|saved|savings|improvement|reduction|change|increase|decrease|difference|gap|gain|"
    r"的(?:差异|差值|增幅|降幅|加速|提升|变化))"
)
NEGATED = re.compile(
    r"(?:\b(?:not|never|incorrectly|neither|isn't|wasn't)\b|并非|不是|而非|不能算作)\s*(?:[=:]\s*)?$"
)
SPREAD = re.compile(
    r"(?:±|\+/-|\b(?:std|standard deviation|standard error|uncertainty|error bar)|标准差|标准误|误差项)\s*(?:=|:|of|is|为)?\s*$"
)


@lru_cache(maxsize=128)
def unit_pattern(unit, aliases):
    names = {clean(n): k for k, vals in UNITS.items() for n in (k, *vals)}
    if unit:
        canonical = names.get(clean(unit), unit)
        for item in (unit, *aliases):
            alias = clean(item)
            if alias and names.get(alias, canonical) == canonical:
                names[alias] = canonical
    expr = "|".join(re.escape(s) for s in sorted(names, key=lambda s: (-len(s), s)))
    return names, re.compile(r"\s*(" + expr + r")(?![a-z0-9])")


@dataclass(frozen=True)
class Amount:
    number: Decimal
    unit: str
    start: int
    end: int
    digits: int


def amounts(text, unit="", aliases=()):
    names, pattern = unit_pattern(unit, tuple(aliases))
    text = clean(text)
    previous = None
    for match in NUMBER.finditer(text):
        sign, raw = match.groups()
        start = match.start(1) if sign else match.start(2)
        if sign and previous is not None and not text[previous:start].strip():
            sign = ""
            start = match.start(2)
        end = match.end()
        if len(raw) > 80:
            continue
        label = ""
        marker = pattern.match(text, end)
        if marker:
            label = names[marker.group(1)]
            end = marker.end()
        elif text[end : end + 1] and re.match(r"[a-z_]", text[end : end + 1]):
            continue
        previous = end
        yield Amount(
            Decimal(sign + raw.replace(",", "")),
            label,
            start,
            end,
            len(raw.partition(".")[2]),
        )


def identifier(text, phrase):
    # Keep acronyms as whole tokens, including the '+' joining method variants.
    key = clean(phrase)
    if not key:
        return False
    pattern = re.escape(key).replace(r"\ ", r"\s*").replace(r"\-", r"[- ]")
    return bool(
        re.search(r"(?<![a-z0-9_+])" + pattern + r"(?![a-z0-9_]|\.\d)", clean(text))
    )


def anchor(text, ref):
    value = clean(text)
    primary = measure(ref)
    for key in (ref["answer"], *ref["aliases"]):
        if not key:
            continue
        number = primary if key == ref["answer"] else (scalar(key) if primary else None)
        if number:
            for token in amounts(value):
                if (token.number, token.unit) != (number.number, number.unit):
                    continue
                left = value[: token.start]
                if not NEGATED.search(left) and not SPREAD.search(left):
                    return True
            continue
        if identifier(value, key):
            return True
    return False


def scalar(text):
    text = clean(text)
    values = list(amounts(text))
    return (
        values[0]
        if len(values) == 1 and values[0].start == 0 and values[0].end == len(text)
        else None
    )


def measure(ref):
    """Find a cell's printed unit or the unambiguous unit in its reference statement."""
    raw = scalar(ref["answer"])
    if not raw:
        return None
    if raw.unit:
        return raw
    matches = [a for a in amounts(ref["atom"]) if a.number == raw.number]
    # A sample count and the measured time may have the same numerical value.
    # Prefer the printed precision before deciding whether a unit is unique.
    same_precision = [a for a in matches if a.digits == raw.digits]
    units = {a.unit for a in (same_precision or matches)}
    if len(units) == 1:
        return Amount(raw.number, units.pop(), raw.start, raw.end, raw.digits)
    return raw


def operation(op, values):
    if len(values) < 2 or (op != "mean" and len(values) != 2):
        raise ValueError("Invalid operand count")
    a, b = values[:2]
    match op:
        case "add":
            return a + b
        case "subtract":
            return a - b
        case "mean":
            return sum(values) / len(values)
        case "divide":
            return a / b
        case "multiply":
            return a * b
        case "relative_change":
            return Decimal(100) * (a - b) / b
        case "percentage":
            return Decimal(100) * a / b
        case _:
            raise ValueError("Invalid operation")


def validate_calculation(c, refs):
    indices = c["refs"]
    if not all(type(i) is int and 0 <= i < len(refs) for i in indices):
        raise ValueError("Unknown calculation reference")
    if len(set(indices)) != len(indices):
        raise ValueError("Repeated input reference")
    values = tuple(Decimal(v) for v in c["operands"])
    for i, value in zip(indices, values, strict=True):
        if not any(a.number == value for a in amounts(refs[i]["answer"])):
            raise ValueError("Operand does not match source token")
    digits = c["precision"]
    if type(digits) is not int or not 0 <= digits <= 60:
        raise ValueError("Invalid calculation precision")
    with localcontext() as ctx:
        ctx.prec = 160
        exact = operation(c["op"], values)
        step = Decimal(1).scaleb(-digits)
        rounded = exact.quantize(step, rounding=ROUND_HALF_UP)
        if Decimal(c["atol"]) != step / 2 or rounded != Decimal(c["result"]):
            raise ValueError("Inconsistent recomputation")
    return exact


def inconsistent_expression(text, c, mention):
    """Reject directly contradictory binary arithmetic, without evaluating text as code."""
    fragment = re.split(r"[;\n。！？]", text[: mention.start])[-1][-180:]
    tokens = list(amounts(fragment))
    expected = tuple(map(Decimal, c["operands"]))
    if len(expected) != 2:
        return False
    a, b = expected
    if len(tokens) == 2 and re.search(r"[=≈]\s*$", fragment):
        first, second = tokens
        gap = fragment[first.end : second.start].strip()
        operators = {
            "+": "add",
            "-": "subtract",
            "/": "divide",
            "÷": "divide",
            "*": "multiply",
            "×": "multiply",
        }
        if not gap and first.unit == "x":
            gap = "×"
        op = operators.get(gap)
        if op and c["op"] in {"add", "subtract", "multiply", "divide"}:
            if op != c["op"]:
                return True
            if op in {"add", "multiply"}:
                return sorted((first.number, second.number)) != sorted(expected)
            return (first.number, second.number) != expected
    if c["op"] not in {"subtract", "divide", "percentage", "relative_change"} or a == b:
        return False
    for first, second in pairwise(tokens):
        if first.number == b and second.number == a:
            gap = fragment[first.end : second.start].strip()
            if c["op"] in {"subtract", "relative_change"} and gap in {
                "-",
                "minus",
                "减",
                "减去",
            }:
                return True
            if c["op"] in {"divide", "percentage"} and gap in {
                "/",
                "÷",
                "divided by",
                "除以",
            }:
                return True
    return False


def result_mentions(text, c, exact):
    """Return the positions of explicit calculations, excluding unlabelled source values."""
    content = clean(text)
    unit = c["unit"]
    names, _ = unit_pattern(unit, tuple(c["unit_aliases"]))
    required = names.get(clean(unit), unit)
    expected = Decimal(c["result"])
    tolerance = Decimal(c["atol"])
    for value in amounts(content, unit, c["unit_aliases"]):
        if value.unit != required:
            continue
        if value.number != expected and not (
            value.digits > c["precision"] and abs(value.number - exact) <= tolerance
        ):
            continue
        if value.number * exact < 0:
            continue
        left = re.split(r"[;。!?]|(?<!\d)\.\s+", content[: value.start])[-1][-72:]
        right = content[value.end : value.end + 40]
        if (
            NEGATED.search(left)
            or SPREAD.search(left)
            or inconsistent_expression(content, c, value)
        ):
            continue
        if not RESULT.search(left) and not POST_RESULT.search(right):
            continue
        if re.match(r"\s*(?:[+\-*/÷×]|minus\b|divided by\b)\s*\d", right):
            continue
        yield value
