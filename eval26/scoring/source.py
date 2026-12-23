"""Read only the local source PDFs specified by the caller. No inference imports."""

import hashlib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from general_eval.metrics import has, norm

from . import axes
from .numbers import amounts, clean, identifier, measure, scalar


def folded(text):
    """Join PDF layout whitespace, soft hyphens and line-break hyphenation."""
    text = re.sub(r"(?<=\w)-\s*\n(?=[a-z])", "", str(text))
    return re.sub(r"[\s\x00-\x1f]+", "", clean(text))


def valid_box(b):
    return (
        isinstance(b, (list, tuple))
        and len(b) == 4
        and all(isinstance(x, (int, float)) and 0 <= x <= 1 for x in b)
        and b[0] < b[2]
        and b[1] < b[3]
    )


def area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


def coverage(a, b):
    """Fraction of area of a covered by b, in normalized workbench coordinates."""
    if not valid_box(a) or not valid_box(b):
        return 0
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / area(a)


def aligned(a, b):
    return coverage(a, b) >= 0.67 and area(b) <= 12 * area(a)


@dataclass(frozen=True)
class Page:
    width: float
    height: float
    rotation: tuple
    blocks: tuple
    words: tuple = ()

    def box(self, b):
        import pymupdf

        rect = pymupdf.Rect(b) * pymupdf.Matrix(*self.rotation)
        return tuple(
            round(max(0, min(1, x / length)), 6)
            for x, length in zip(rect, (self.width, self.height) * 2, strict=True)
        )


def with_geometry(papers, pdf_by_id):
    """Return enriched copies. Verify the digest before associating boxes to native IDs."""
    import pymupdf

    cache = {}
    enriched = []
    for paper in papers:
        pid = paper["id"]
        digest = paper["sha256"]
        if pid not in cache:
            data = Path(pdf_by_id[pid]).read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Wrong PDF for {pid}")
            pages = {}
            with pymupdf.open(stream=data, filetype="pdf") as doc:
                if len(doc) != paper["pages"]:
                    raise ValueError(f"Page count mismatch for {pid}")
                for page in doc:
                    raw = page.get_text("blocks")
                    blocks = tuple((tuple(b[:4]), folded(b[4])) for b in raw)
                    words = ()
                    if any(
                        re.search(r"(?i)\b(?:table|tab\.?)\s*[a-z]?\d+", b[4])
                        for b in raw
                    ):
                        words = tuple(axes.Word(*w[:6]) for w in page.get_text("words"))
                    pages[page.number + 1] = Page(
                        page.rect.width,
                        page.rect.height,
                        tuple(page.rotation_matrix),
                        blocks,
                        words,
                    )
            cache[pid] = digest, pages
        prior, pages = cache[pid]
        if prior != digest:
            raise ValueError(f"Inconsistent paper digest for {pid}")
        enriched.append(paper | {"_geometry": pages})
    return enriched


def cell_labels(loc):
    """Handle both older word-box dictionaries and current word-point triples."""
    items = loc.get("table_words_xy", [])
    if not items:
        return "", "", None
    if isinstance(items[0], dict):
        row = items[0]["word"]
        value = items[-1]["xy"]
        above = [w for w in items[1:-1] if w["xy"][1] < value[1] - 1]
        header = " ".join(
            w["word"]
            for w in above
            if w["xy"][0] < value[2] + 2 and w["xy"][2] > value[0] - 2
        )
        return row, header or items[-2]["word"], value
    return (
        loc.get("row", items[0][0]),
        loc.get("column", items[2][0]),
        loc.get("cell_bbox"),
    )


def table_id(value):
    return re.sub(r"^(?:table|tab\.?|表)\s*", "", clean(value)).strip(".: ")


def correct_table(e, loc):
    expected = table_id(loc["table"])
    number = table_id(e.get("table_number", ""))
    caption = clean(e.get("caption", ""))
    match = re.match(r"(?:table|tab\.?|表)\s*([a-z]*\d+[a-z]*)\b", caption)
    if match and match.group(1) != expected:
        return False
    return number == expected if number else bool(match)


def parts(label):
    return tuple(x.strip() for x in label.split(" / ") if x.strip())


def label_match(label, body):
    # Printed headings can be split across several table levels and OCR tokens.
    if not label or not body:
        return False
    for x in parts(label):
        if identifier(body, x):
            continue
        section = re.fullmatch(r"(\([a-z0-9]+\))\s+(.+)", clean(x))
        if section and all(identifier(body, piece) for piece in section.groups()):
            continue
        tokens = re.findall(r"[a-z0-9]+(?:\.\d+)?|\+|%|[\u4e00-\u9fff]+", clean(x))
        if len(tokens) < 2 or not re.search(
            r"(?<![a-z0-9_+])"
            + r"[\s/()_\-.:→]*".join(map(re.escape, tokens))
            + r"(?![a-z0-9_]|\.\d)",
            clean(body),
        ):
            return False
    return True


def condition_row(label, row, controls):
    """A numeric setting can be in a separate column on the same physical row."""
    for part in parts(label):
        if label_match(part, row):
            continue
        phrases = [f"{v} {k}" for k, v in controls] + [f"{k} {v}" for k, v in controls]
        if not any(label_match(part, p) for p in phrases):
            return False
    return True


def same_value(token, ref):
    expected = measure(ref)
    if expected:
        value = next(amounts(token), None)
        return bool(
            value
            and value.start == 0
            and value.number == expected.number
            and (not value.unit or value.unit == expected.unit)
        )
    return folded(ref["answer"]) == folded(token)


def has_value(text, answer):
    if identifier(text, answer):
        return True
    printed = scalar(answer)
    if not printed:
        return False
    return any(
        a.number == printed.number
        and (not a.unit or not printed.unit or a.unit == printed.unit)
        for a in amounts(text)
    )


@dataclass(frozen=True)
class Target:
    ref: dict
    loc: dict
    page: Page | None
    row: str
    column: str
    cell: tuple | None
    boxes: tuple
    axis_check: axes.AxisCheck | None = None

    @classmethod
    def from_label(cls, ref, loc, paper):
        page = paper.get("_geometry", {}).get(ref["page"])
        row, column, cell = cell_labels(loc)
        boxes = []
        if page:
            if cell:
                cell = page.box(cell)
            if loc.get("source_boxes"):
                boxes = [page.box(b) for b in loc["source_boxes"]]
            elif "pdf_block" in loc and 0 <= loc["pdf_block"] < len(page.blocks):
                boxes = [page.box(page.blocks[loc["pdf_block"]][0])]
        check = axes.index(page.words, loc, ref) if cell and page else None
        return cls(
            ref, loc, page, row, column, cell if page else None, tuple(boxes), check
        )

    def text_hit(self, e, body):
        quote = folded(self.ref["quote"])
        if not body or len(body) < min(12, len(quote)):
            return False
        if quote not in body:
            # A native card may start or end within a larger physical paragraph.
            # Demand a local, source-identical span on the printed answer.
            token = folded(self.ref["answer"])
            if token not in body or token not in quote:
                return False
            pos = quote.index(token)
            windows = (
                quote[k : k + min(len(quote), len(token) + 28)]
                for k in range(
                    max(0, pos - 28), min(pos, max(0, len(quote) - len(token) - 28)) + 1
                )
            )
            if not any(segment in body for segment in windows):
                return False
        if self.boxes and not any(
            coverage(b, e.get("bbox")) >= 0.25 or coverage(e.get("bbox"), b) >= 0.80
            for b in self.boxes
        ):
            return False
        if "table" in self.loc:
            # A prose card reproducing a table needs its row *and* column.
            if not (
                label_match(self.row, e["text"]) and label_match(self.column, e["text"])
            ):
                return False
            if self.cell and coverage(self.cell, e.get("bbox")) < 0.75:
                return False
        return True

    def observation_hit(self, card, obs):
        if not same_value(obs.get("value", ""), self.ref):
            return False
        if self.cell and not aligned(self.cell, obs.get("bbox")):
            return False
        if not self.cell:
            return False
        if coverage(self.cell, card.get("bbox")) < 0.67:
            return False
        if not self.headers_agree(obs):
            return False
        panel = card.get("panel", "")
        row = f"{panel} {obs.get('row', '')}"
        column = f"{panel} {obs.get('column', '')}"
        controls = [
            (a["column"], a["value"])
            for a in (*card.get("observations", []), *card.get("context_cells", []))
            if a.get("r") is not None
            and a["r"] == obs.get("r")
            and a.get("row") == obs.get("row")
            and valid_box(a.get("bbox"))
            and a["bbox"][1] < obs["bbox"][3]
            and obs["bbox"][1] < a["bbox"][3]
            and a.get("column")
            and a.get("value")
            and has_value(card["text"], a["value"])
            and label_match(a["column"], card["text"])
        ]
        if not (
            condition_row(self.row, row, controls) and label_match(self.column, column)
        ):
            return False
        return condition_row(self.row, card["text"], controls) and label_match(
            self.column, card["text"]
        )

    def headers_agree(self, obs):
        """Check marked words in the rotated, normalized frame when header boxes exist."""
        words = self.loc["table_words_xy"]
        if isinstance(words[0], dict):
            # Older dictionaries do not guarantee a column-label position.
            checks = [("row", words[0]["xy"][:2])]
        else:
            checks = [("row", words[0][1:]), ("column", words[2][1:])]
        for axis, (x, y) in checks:
            boxes = [h.get("bbox") for h in obs.get(axis + "_headers", [])]
            if not boxes and obs.get(axis + "_bbox"):
                boxes = [obs[axis + "_bbox"]]
            if not boxes:
                continue
            # Include 1.5 PDF points of tolerance for font ascent and rounding.
            point = self.page.box([x - 1.5, y - 1.5, x + 1.5, y + 1.5])
            if not any(coverage(point, b) > 0 for b in boxes):
                return False
        return True

    def old_grid_hit(self, card):
        rows = card.get("cells") or []
        boxes = card.get("cell_bboxes") or []
        if not rows or not self.cell or coverage(self.cell, card.get("bbox")) < 0.67:
            return False
        for i, (row, rects) in enumerate(zip(rows, boxes)):
            for j, (value, rect) in enumerate(zip(row, rects)):
                if not (aligned(self.cell, rect) and same_value(value, self.ref)):
                    continue
                group = (card.get("row_context") or {}).get(str(i), "")
                row_text = " ".join([str(group), *map(str, row)])
                head = " ".join(str(r[j]) for r in rows[:i] if len(r) > j)
                controls = list(zip(rows[0], row))
                if (
                    condition_row(self.row, row_text, controls)
                    and label_match(self.column, head)
                    and condition_row(self.row, card["text"], controls)
                    and label_match(self.column, card["text"])
                ):
                    return True
        return False

    def table_hit(self, e):
        if "table" not in self.loc or not correct_table(e, self.loc):
            return False
        if not has_value(e["text"], self.ref["answer"]):
            return False
        if e.get("observations"):
            return any(self.observation_hit(e, obs) for obs in e["observations"])
        return self.old_grid_hit(e)


class SourcePool:
    """Bind references by ID and page and keep normalized page text outside scoring."""

    def __init__(self, papers):
        self.papers = {}
        self.corpus = defaultdict(set)
        self.versions = defaultdict(list)
        self.flat = defaultdict(set)
        for paper in papers:
            pid = paper["id"]
            if pid in self.papers and self.papers[pid].get("sha256") != paper.get(
                "sha256"
            ):
                raise ValueError(f"Paper ID reused for a different source: {pid}")
            self.papers[pid] = paper
            self.versions[pid].append(paper["blocks"])
            grouped = defaultdict(list)
            for b in paper["blocks"]:
                key = pid, b["page"]
                self.corpus[key].add(norm(b["text"]))
                grouped[key].append(folded(b["text"]))
            for key, blocks in grouped.items():
                self.flat[key].add("".join(blocks))

    def target(self, ref, loc):
        pid = ref["paper_id"]
        if loc.get("paper_id") != pid or loc.get("page") != ref["page"]:
            raise ValueError("Mismatched locator")
        if (
            loc.get("quote_sha256")
            and loc["quote_sha256"] != hashlib.sha256(ref["quote"].encode()).hexdigest()
        ):
            raise ValueError("Quote digest mismatch")
        index = loc.get("source_block", loc.get("block"))
        if index is not None and not any(
            0 <= index < len(blocks)
            and blocks[index]["page"] == ref["page"]
            and ref["quote"] in blocks[index]["text"]
            for blocks in self.versions[pid]
        ):
            raise ValueError(
                f"Locator missing from transcription: {pid}/{ref['page']}/{index}"
            )
        return Target.from_label(ref, loc, self.papers[pid])

    def native(self, key, e):
        body = folded(e["text"])
        if not body:
            return ""
        page = self.papers[key[0]].get("_geometry", {}).get(key[1])
        if page:
            bbox = e.get("bbox")
            if not valid_box(bbox):
                return ""
            overlapping = [
                text
                for box, text in page.blocks
                if text and coverage(page.box(box), bbox) >= 0.2
            ]
            if body in "".join(overlapping):
                return body
            return ""
        return body if any(body in p for p in self.flat[key]) else ""

    def links(self, q, targets, evidence, mapping):
        ids = Counter(e["id"] for e in evidence if e.get("id"))
        strict = {eid: [] for eid in ids}
        legacy = {eid: [] for eid in ids}
        valid = set()
        for e in evidence:
            eid = e.get("id")
            if not eid or ids[eid] != 1 or not e.get("text"):
                continue
            pid = mapping.get(e.get("paper_id"))
            page = e.get("page")
            key = pid, page
            if pid not in q["paper_ids"] or key not in self.corpus:
                continue
            old = norm(e["text"])
            prior = len(old) >= 12 and any(old in b for b in self.corpus[key])
            table = e.get("kind") == "table"
            body = "" if table else self.native(key, e)
            if body or (table and valid_box(e.get("bbox"))):
                valid.add(eid)
            for j, t in enumerate(targets):
                ref = t.ref
                if key != (ref["paper_id"], ref["page"]):
                    continue
                if prior:
                    quote = norm(ref["quote"])
                    if (quote in old or old in quote) and has(old, ref["answer"]):
                        legacy[eid].append(j)
                if t.table_hit(e) if table else t.text_hit(e, body):
                    strict[eid].append(j)
        return strict, legacy, valid
