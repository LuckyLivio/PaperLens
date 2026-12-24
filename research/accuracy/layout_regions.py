"""Find candidate PDF tables from caption lines and physical ruling bands."""

import re
from collections import defaultdict
from dataclasses import dataclass
from statistics import median

import pymupdf

from ..documents import box

CAPTION = re.compile(
    r"^\s*(?:table|tab\.)\s+([A-Z]?[0-9]+(?:\.[0-9]+)*|[IVXLCDM]+|[A-Z]\.[0-9]+)"
    r"(?:\s*[.:—–-]|\s*$|\s+(?=(?-i:[A-Z])))",
    re.IGNORECASE,
)
SUBTITLE = re.compile(r"^\([a-z]\)\s+")
NOTE = re.compile(r"^(?:notes?\s*[:.]|[*†‡]\s+|source:)", re.IGNORECASE)


@dataclass(slots=True)
class Frame:
    """An analysis orientation. Never alter the source page or its rotation."""

    page: pymupdf.Page
    tp: pymupdf.TextPage
    transform: pymupdf.Matrix
    inverse: pymupdf.Matrix
    height: float
    angle: int

    def source(self, rect):
        raw = pymupdf.Rect(rect)
        return raw * self.inverse if self.angle else raw

    def span(self, rect, text):
        # Rotate existing native word boxes, not glyph baselines. Re-extracting
        # rotated text can move a second, orthogonal label by half a line.
        return Span(
            *(pymupdf.Rect(rect) * self.transform if self.angle else rect), text
        )

    def box(self, rect):
        return box(self.page, self.source(rect))


def frames(page):
    width, height = page.cropbox.width, page.cropbox.height
    tp = page.get_textpage(flags=pymupdf.TEXTFLAGS_WORDS)
    if not re.search(r"\b(?:table|tab\.)\s+", tp.extractText(), re.IGNORECASE):
        return
    identity = pymupdf.Matrix(1, 1)
    yield Frame(page, tp, identity, identity, height, 0)
    # A sideways caption signals a sideways *table*, as opposed to a simple
    # rotated row label or axis on a plot.
    orientations = set()
    for block in tp.extractDICT()["blocks"]:
        for line in block.get("lines", []):
            dx, dy = line["dir"]
            if dx > 0.95:
                continue
            if CAPTION.match("".join(s["text"] for s in line["spans"])):
                orientations.add((round(dx), round(dy)))
    for direction, angle, matrix in [
        ((0, -1), 90, pymupdf.Matrix(0, 1, -1, 0, height, 0)),
        ((0, 1), 270, pymupdf.Matrix(0, -1, 1, 0, 0, width)),
        ((-1, 0), 180, pymupdf.Matrix(-1, 0, 0, -1, width, height)),
    ]:
        if direction in orientations:
            clip = pymupdf.Rect(0, 0, width, height) * matrix
            yield Frame(page, tp, matrix, ~matrix, clip.height, angle)


@dataclass(frozen=True, slots=True)
class Span:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str

    @property
    def x(self):
        return (self.x0 + self.x1) / 2

    @property
    def y(self):
        return (self.y0 + self.y1) / 2

    @property
    def height(self):
        return self.y1 - self.y0

    @property
    def rect(self):
        return (self.x0, self.y0, self.x1, self.y1)


def combine(group, *, dehyphenate=False):
    if len(group) == 1:
        return group[0]
    text = " ".join(w.text for w in group)
    if dehyphenate:
        text = re.sub(r"(?<=\w)-\s+(?=[a-z])", "", text)
    return Span(
        min(w.x0 for w in group),
        min(w.y0 for w in group),
        max(w.x1 for w in group),
        max(w.y1 for w in group),
        text,
    )


def lines(words):
    """Use physical centres to reunite words emitted in column-major PDF order."""
    if not words:
        return []
    tol = median(w.height for w in words) * 0.32
    result = []
    for w in sorted(words, key=lambda o: o.y):
        if not result or w.y - result[-1][0].y > tol:
            result.append([])
        result[-1].append(w)
    return [sorted(row, key=lambda o: o.x0) for row in result]


def phrases(row):
    """Respect natural inter-word spaces in e.g. a metric and its unit."""
    if not row:
        return []
    gap = median(w.height for w in row) * 0.46
    out = []
    for w in row:
        if not out or w.x0 - out[-1][-1].x1 > gap:
            out.append([])
        out[-1].append(w)
    return [combine(group) for group in out]


@dataclass(slots=True)
class Region:
    title: Span
    number: str
    area: tuple[float, float, float, float]
    distance: float
    rules: list[float]
    notes: list[Span]
    sections: list[Span]
    verticals: list
    words: list[Span]
    rotated: list[Span]
    short_rules: list


def _labels(frame, rotated):
    """A PDF text block can contain both a caption and the entire table."""
    refs = []
    for block in frame.tp.extractDICT()["blocks"]:
        seq = []
        for line in block.get("lines", []):
            text = "".join(s["text"] for s in line["spans"]).strip()
            x, y = line["dir"]
            m = frame.transform
            if x * m.a + y * m.c < 0.95:
                if text and abs(x * m.b + y * m.d) > 0.99:
                    rotated.append(frame.span(line["bbox"], text))
                continue
            if text:
                item = frame.span(line["bbox"], text)
                if (
                    seq
                    and len(seq[-1].text) > 20
                    and abs(seq[-1].y - item.y) < 1.5
                    and -0.5 <= item.x0 - seq[-1].x1 <= 1.5 * item.height
                ):
                    seq[-1] = combine([seq[-1], item])
                else:
                    seq.append(item)
        for start, first in enumerate(seq):
            title = CAPTION.match(first.text)
            if not (title or SUBTITLE.match(first.text) or NOTE.match(first.text)):
                continue
            keep = [first]
            for i in range(start + 1, min(start + 12, len(seq))):
                nxt = seq[i]
                # Exclude grid cells merged into the same block as the caption.
                if (
                    nxt.y - keep[-1].y < 0.6 * first.height
                    or nxt.y - keep[-1].y > 2 * first.height
                    # PDFs can group the following paragraph and a short,
                    # sentence-final caption line into the same text block.
                    or keep[-1].text.endswith((".", "!", "?"))
                    and nxt.y0 - keep[-1].y1 > 0.4 * first.height
                    and keep[-1].x1 < nxt.x1 - 2 * first.height
                    or abs(nxt.x0 - first.x0) > 2.0 * first.height
                    or i + 1 < len(seq)
                    and abs(seq[i + 1].y - nxt.y) < 0.4 * first.height
                    or CAPTION.match(nxt.text)
                ):
                    break
                keep.append(nxt)
            span = combine(keep, dehyphenate=True)
            if len(span.text) < 1800:
                refs.append((title[1] if title else "", span))
    return refs


def _vertical_limits(left, right, separator, verticals):
    """Follow the repeated verticals from a single rail to open top/bottom."""
    bars = defaultdict(list)
    for x, y0, y1 in verticals:
        if left + 1 < x < right - 1:
            bars[round(x)].append((y0, y1))
    spans = []
    for segments in bars.values():
        start, end = separator, separator
        ordered = sorted(segments)
        for a, b in ordered:
            if a <= end + 1.5 and b >= end:
                end = b
        for a, b in reversed(ordered):
            if b >= start - 1.5 and a <= start:
                start = a
        if separator - start > 3 and end - separator > 8:
            spans.append((start, end))
    if len(spans) < 2:
        return []
    return [median(a for a, _ in spans), median(b for _, b in spans)]


def _rulings(frame):
    groups = {}
    verticals = []
    for item in frame.page.get_cdrawings():
        raw = item["rect"]
        x0, y0, x1, y1 = pymupdf.Rect(raw) * frame.transform if frame.angle else raw
        if x1 - x0 <= 2.5 and y1 - y0 >= 4:
            verticals.append(((x0 + x1) / 2, y0, y1))
        if x1 - x0 < 50 or y1 - y0 > 2.5:
            continue
        groups.setdefault((round(x0), round(x1)), []).append((y0 + y1) / 2)
    # Booktabs style: a rail separating the header may have indented ends.
    by_center = defaultdict(list)
    for (left, right), ys in groups.items():
        by_center[round((left + right) / 2)].append((left, right, ys))
    for (left, right), ys in groups.items():
        if len(ys) == 2:
            for a, b, neighbors in by_center[round((left + right) / 2)]:
                if left < a <= left + 8 and right - 8 <= b < right:
                    ys.extend(y for y in neighbors if min(ys) < y < max(ys))
        if len(ys) == 1:
            ys.extend(_vertical_limits(left, right, ys[0], verticals))
    return groups, verticals


def _overlap(span, left, right):
    width = min(span.x1 - span.x0, right - left)
    return min(span.x1, right) - max(span.x0, left) > 0.55 * width


def _candidates(frame):
    tp = frame.tp
    rotated = []
    refs = _labels(frame, rotated)
    if not any(n for n, _ in refs):
        return
    # Folded vertical group names have their own physical coordinate axes.
    words = [frame.span(w[:4], w[4]) for w in tp.extractWORDS() if w[4].strip()]
    groups, verticals = _rulings(frame)
    for (left, right), ys in groups.items():
        if not 3 <= len(ys) <= 140:
            continue
        aligned = [(n, s) for n, s in refs if n and _overlap(s, left, right)]
        for number, title in aligned:
            before = max((s.y1 for _, s in aligned if s.y1 < title.y0), default=0)
            after = min(
                (s.y0 for _, s in aligned if s.y0 > title.y1), default=frame.height
            )
            for lo, hi, above in ((before, title.y0, True), (title.y1, after, False)):
                rules = []
                for y in sorted(ys):
                    if lo - 1.5 <= y <= hi + 1.5 and (not rules or y - rules[-1] > 1.6):
                        rules.append(y)
                if len(rules) < 3:
                    continue
                # Exclude the running title's full-width rule above the page body.
                if above and rules[0] < 0.08 * frame.height and len(rules) > 3:
                    rules = rules[1:]
                y0, y1 = rules[0], rules[-1]
                distance = title.y0 - y1 if above else y0 - title.y1
                sections = [
                    s
                    for n, s in refs
                    if not n
                    and SUBTITLE.match(s.text)
                    and _overlap(s, left, right)
                    and 0 <= s.y0 - y1 < 12
                    and s.y1 <= title.y0 + 1
                ]
                if distance > 220:
                    continue
                notes = [
                    s
                    for n, s in refs
                    if not n
                    and NOTE.match(s.text)
                    and _overlap(s, left, right)
                    and -1 <= s.y0 - y1 < 15
                ]
                inside = [
                    w for w in words if left - 1 <= w.x <= right + 1 and y0 < w.y < y1
                ]
                if not 4 <= len(inside) <= 4500:
                    continue
                vr = [
                    v
                    for v in verticals
                    if left < v[0] < right and v[2] > y0 and v[1] < y1
                ]
                side = [s for s in rotated if left <= s.x < right and y0 < s.y < y1]
                inset = [
                    (a, y, b)
                    for (a, b), heights in groups.items()
                    if a >= left - 1
                    and b <= right + 1
                    and b - a < 0.93 * (right - left)
                    for y in heights
                    if y0 < y < y1
                ]
                yield Region(
                    title,
                    number,
                    (left, y0, right, y1),
                    distance,
                    rules,
                    notes,
                    sections,
                    vr,
                    inside,
                    side,
                    inset,
                )


def regions(frame):
    yield from nearby(list(_candidates(frame)))


def nearby(candidates):
    direct = [
        g for g in candidates if g.distance <= 42 or g.sections and g.distance < 90
    ]
    for candidate in candidates:
        # Adjacent subpanels can have different widths. Prefer the title of
        # the panel touching this one to an unrelated caption further away.
        left, top, right, bottom = candidate.area
        if candidate.distance > 42:
            for near in direct:
                if near.title != candidate.title or near is candidate:
                    continue
                x0, y0, x1, y1 = near.area
                gap = max(top - y1, y0 - bottom)
                if (
                    0 <= gap <= 6
                    and abs(x0 - left) < 6
                    and min(x1 - x0, right - left) > 0.75 * max(x1 - x0, right - left)
                ):
                    candidate.distance = min(candidate.distance, near.distance + gap)
        if candidate.distance <= 42 or candidate.sections and candidate.distance < 90:
            yield candidate
