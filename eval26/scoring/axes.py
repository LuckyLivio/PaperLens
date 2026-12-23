"""Conservative contradiction checks from raw PDF words, independent of product tables."""

import re
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise

from .numbers import clean, scalar


@dataclass(frozen=True, slots=True)
class Word:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    block: int

    @property
    def x(self):
        return (self.x0 + self.x1) / 2

    @property
    def y(self):
        return (self.y0 + self.y1) / 2

    @property
    def height(self):
        return self.y1 - self.y0

    def in_line(self, w):
        return abs(self.y - w.y) < 0.4 * min(self.height, w.height)


def anchors(words, loc):
    """Resolve row, primary measurement, lower-level column and annotated context."""
    marks = loc.get("table_words_xy", [])
    if len(marks) < 3:
        return None
    if isinstance(marks[0], dict):
        points = [(m["word"], *m["xy"][:2]) for m in marks]
    else:
        points = marks
    found = []
    indices = loc.get("word_indices", [])
    if indices and len(indices) != len(points):
        return None
    for i, (name, x, y) in enumerate(points):
        pool = words
        if indices:
            if not 0 <= indices[i] < len(words):
                return None
            pool = [words[indices[i]]]
        matches = [
            w
            for w in pool
            if w.text == name and abs(w.x0 - x) < 0.2 and abs(w.y0 - y) < 0.2
        ]
        if len(matches) != 1 or matches[0].height <= 0:
            return None
        found.append(matches[0])
    if not isinstance(marks[0], dict):
        bbox = loc.get("cell_bbox")
        if not bbox or not (
            bbox[0] <= found[1].x <= bbox[2] and bbox[1] <= found[1].y <= bbox[3]
        ):
            return None
        return found
    # Older records do not consistently mark column positions. Only accept a
    # header actually printed above the target value on its vertical axis.
    val = found[-1]
    above = [
        w for w in found[1:-1] if w.y1 < val.y0 and w.x0 < val.x1 and val.x0 < w.x1
    ]
    if not above:
        return None
    header = max(above, key=lambda w: w.y)
    return [found[0], val, header, *[w for w in found[1:-1] if w != header]]


@lru_cache(maxsize=4096)
def quantity(token):
    return scalar(token)


MISSING = {"-", "–", "—", "\\", "N/A", "n/a"}


def row_data(line, row):
    """A left stub followed by unambiguous individual numeric words."""
    if len(line) < 3:
        return None
    stop = len(line)
    while stop > 1 and (
        quantity(line[stop - 1].text) or line[stop - 1].text in MISSING
    ):
        stop -= 1
    if len(line) - stop < 2 or not any(
        abs(w.x - row.x) < max(w.height, row.height) or abs(w.x0 - row.x0) < row.height
        for w in line[:stop]
    ):
        return None
    # A parameter inside a balanced method name is part of its label.
    visible = re.sub(r"\([^()]*\)", "", text(line[:stop]))
    if any(quantity(w) for w in visible.split()) and stop > 1:
        return None
    return line[:stop], line[stop:]


def text(seq):
    return " ".join(w.text for w in seq)


def band(words, mark):
    return sorted(
        [w for w in words if w.block == mark.block and mark.in_line(w)],
        key=lambda w: w.x,
    )


def parent_titles(words, marks, header, cell, centers, slot):
    # A second header is usable only if the annotated heading and a physical
    # group of contiguous words agree on the target column. No extrapolation
    # from the source's prose or from the answer card.
    for mark in marks:
        if mark.y >= cell.y or mark.in_line(header):
            continue
        line = band(words, mark)
        groups = [[line[0]]]
        for a, b in pairwise(line):
            if b.x0 - a.x1 > max(a.height, b.height):
                groups.append([])
            groups[-1].append(b)
        if len(groups) < 2:
            continue
        assigned = [
            min(groups, key=lambda g, x=x: abs((g[0].x0 + g[-1].x1) / 2 - x))
            for x in centers
        ]
        if mark in assigned[slot]:
            return [text(group) for group in assigned]
    return [""] * len(centers)


def layout(words, marks):
    row, val, header, *context = marks
    if (
        row.block != val.block
        or not row.in_line(val)
        or row.x >= val.x
        or header.y >= val.y
    ):
        return
    origin = row_data(band(words, val), row)
    if not origin:
        return
    stub, cells = origin
    if row not in stub or val not in cells or not quantity(val.text):
        return
    slot = cells.index(val)
    centers = [c.x for c in cells]
    lower = band(words, header)
    names = [[] for _ in cells]
    divider = (stub[-1].x1 + cells[0].x0) / 2
    for w in lower:
        if w.x >= divider and w.x <= centers[-1] + (centers[-1] - centers[-2]) / 2:
            names[
                min(range(len(cells)), key=lambda i, w=w: abs(centers[i] - w.x))
            ].append(w)
    if header not in names[slot]:
        return
    prefixes = parent_titles(words, context, header, val, centers, slot)
    labels = [
        (parent + " " + text(group)).strip() if group else ""
        for parent, group in zip(prefixes, names, strict=True)
    ]
    if labels.count(labels[slot]) != 1:
        return
    # Numerical stubs need a printed heading, e.g. the quantity being varied.
    stub_title = ""
    if quantity(row.text):
        stub_title = text(w for w in lower if w.x < divider)
        if not re.search(r"[a-zA-Z]", stub_title):
            return
    origin_name = (stub_title + " " + text(stub)).strip()
    yield origin_name, labels[slot], val
    for i, entry in enumerate(cells):
        if (
            i != slot
            and labels[i]
            and labels.count(labels[i]) == 1
            and quantity(entry.text)
        ):
            yield origin_name, labels[i], entry
    # Follow only adjacent rows in the exact same raw block and same physical
    # column. Stop at a secondary header, a large gap, a missing value or a
    # changed grid. A difficult table remains subject to the original checks.
    body = [w for w in words if w.block == val.block]
    for direction in [-1, 1]:
        last = val
        while True:
            beyond = [
                w for w in body if (w.y - last.y) * direction > last.height * 0.55
            ]
            if not beyond:
                break
            point = min(beyond, key=lambda w, last=last: abs(w.y - last.y))
            if abs(point.y - last.y) > 2.5 * last.height:
                break
            next_row = row_data(band(body, point), row)
            if not next_row or len(next_row[1]) != len(cells):
                break
            group, values = next_row
            entry = values[slot]
            if (
                not quantity(entry.text)
                or any(
                    abs(a.x - b.x) > max(a.height, (a.x1 - a.x0) * 0.6)
                    for a, b in zip(cells, values, strict=True)
                )
                or (entry.y - last.y) * direction <= last.height * 0.5
            ):
                break
            yield (stub_title + " " + text(group)).strip(), labels[slot], entry
            last = entry


def tokens(phrase):
    # Physical word spacing and header separators are interchangeable. Keep
    # decimal points, method variants, signs and directed transfer arrows.
    return tuple(re.findall(r"[a-z0-9]+(?:[-+_.][a-z0-9]+)*|[^\s/]", clean(phrase)))


JOIN_WORDS = (
    ". , : ; = · - | ( ) for in on under at of with by the a is was were are as has had "
    "gave gives got reported reports achieved achieves produced produces reached reaches "
    "returned returns scored scores took takes measured measures used uses yielded yields"
)
CONNECTORS = frozenset(JOIN_WORDS.split()) | frozenset(
    "的在于为上是达到了下时得分报告耗用值等测量对应条件"
)
COMPARE = re.compile(
    r"\b(?:and|or|both|between|unlike|versus|vs|rather|than|compared|before|after|while|instead|against|respectively|not|except)\b|"
    r"[与和或及]|分别|相较|相比|比较|而非|而是|不含|并非|对照|差异|改进|优于|低于|高于"
)
BOUNDARY = re.compile(r"[;。!?；]|\.\s+(?=[a-z])")
POSTFIX = re.compile(r"^\s*(?:\b(?:for|under|on|in|by|with)\b|对应|是|为)")


def adjacent(prefix, first, second):
    def begins(label, end):
        start = end - len(label)
        for i in range(start, max(-1, start - 10), -1):
            if prefix[i : i + len(label)] == label:
                yield i
            if prefix[i + len(label) - 1] not in CONNECTORS:
                break

    return any(any(True for _ in begins(first, j)) for j in begins(second, len(prefix)))


@dataclass(frozen=True)
class AxisCheck:
    primary: tuple
    alternatives: tuple

    def contradicts(self, prefix, suffix):
        clause = BOUNDARY.split(prefix)[-1][-220:]
        tail = BOUNDARY.split(suffix, maxsplit=1)[0][:220]
        if COMPARE.search(clause) or COMPARE.search(tail):
            return False
        words = tokens(clause)
        # A direct preposition may identify the measurement after its value.
        # Do not cross punctuation to borrow a following measurement's labels.
        after = tokens(tail)[::-1] if POSTFIX.search(tail) else ()

        def names(pair):
            a, b = pair
            return (
                adjacent(words, a, b)
                or adjacent(words, b, a)
                or adjacent(after, a[::-1], b[::-1])
                or adjacent(after, b[::-1], a[::-1])
            )

        return not names(self.primary) and any(
            names(pair) for pair in self.alternatives
        )


def index(words, loc, ref):
    marked = anchors(words, loc) if words else None
    if not marked:
        return None
    primary = quantity(ref["answer"])
    values = list(layout(words, marked))
    if (
        not primary
        or not values
        or quantity(values[0][2].text).number != primary.number
    ):
        return None
    grouped = {}
    for name, heading, entry in values:
        pair = tokens(name), tokens(heading)
        if not all(pair):
            return None
        grouped.setdefault(pair, set()).add(quantity(entry.text).number)
    origin = next(iter(grouped))
    others = tuple(
        pair
        for pair, nums in grouped.items()
        if primary.number not in nums and len(nums) == 1
    )
    return AxisCheck(origin, others) if others else None
