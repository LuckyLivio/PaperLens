"""Geometry-first reconstruction of selectable PDF tables, with source rectangles."""

import re
import unicodedata
from collections import Counter, defaultdict
from statistics import median

import pymupdf

from .documents import box, card, key

METRIC = re.compile(
    r"(?:top[-@]?\d+|[PFR]@?\d+|precision|recall|accuracy|acc\.?|mrr|ndcg(?:@\d+)?|map|bleu|rouge-\w+|em|miou|iou|fps|(?:macro|micro|weighted)[- ]?F1|F1[- ]?(?:macro|micro|weighted))",
    re.IGNORECASE,
)
VALUE = re.compile(r"[-+]?(?:\d{1,12}(?:\.\d{1,12})?|\.\d{1,12})%?")
CAPTION = re.compile(
    r"^\s*(?:Table|Tab\.)\s*([A-Z]?\d+(?:\.\d+)*|[IVXLCDM]+)\s*(?:[.:—–-]|\s(?-i:[A-Z]))", re.IGNORECASE
)
REFERENCE = re.compile(r"\b(?:Table|Tab\.)\s*([A-Z]?\d+(?:\.\d+)*|[IVXLCDM]+)\b", re.IGNORECASE)


def normalized(text):
    # Keep signs, measurement qualifiers and footnote markers.
    text = unicodedata.normalize("NFKC", text.replace("\x00", " "))
    return " ".join(re.sub(r"(?<=\w)-\n(?=[a-z])", "", text).split())


def captions(page, blocks):
    for block in blocks:
        if block[6] != 0:
            continue
        text = normalized(block[4])
        match = CAPTION.match(text)
        if match and len(text) < 1500:
            yield {
                "table_number": match[1],
                "page": page.number + 1,
                "text": text,
                "bbox": box(page, block[:4]),
                "rect": block[:4],
            }


def link_captions(rows, references):
    """Preserve explicit caption links, without assuming identical protocols."""
    by_number = defaultdict(list)
    for source in references:
        by_number[source["table_number"]].append(source)
    for row in rows:
        if row["kind"] != "table":
            continue
        row["context_refs"] = []
        for number in dict.fromkeys(REFERENCE.findall(row.get("caption", ""))):
            matches = by_number[number]
            if number != row.get("table_number") and len(matches) == 1:
                row["context_refs"].append({k: v for k, v in matches[0].items() if k != "rect"})


def nearby(rect, titles):
    """Do not associate a neighbouring column's title or a distant reference."""
    left, top, right, bottom = rect
    candidates = []
    for title in titles:
        x0, y0, x1, y1 = title["rect"]
        overlap = min(x1, right) - max(x0, left)
        separation = max(top - y1, y0 - bottom)
        if overlap >= 0.55 * min(right - left, x1 - x0) and -2 <= separation <= 24:
            candidates.append((separation, title))
    return min(candidates, key=lambda p: p[0])[1] if candidates else None


def _center(rect, axis=0):
    return (rect[axis] + rect[axis + 2]) / 2


def _union(rects):
    return (
        min(r[0] for r in rects),
        min(r[1] for r in rects),
        max(r[2] for r in rects),
        max(r[3] for r in rects),
    )


def _cell(words):
    return (*_union(words), normalized(" ".join(w[4] for w in words)))


def _lines(words):
    """Group words into rows by vertical centres, then into cells by whitespace."""
    if not words:
        return []
    height = median(w[3] - w[1] for w in words)
    rows = []
    for word in sorted(words, key=lambda w: _center(w, 1)):
        if not rows or _center(word, 1) - _center(rows[-1][0], 1) > max(2, height * 0.29):
            rows.append([])
        rows[-1].append(word)
    result = []
    for row in rows:
        groups = []
        for word in sorted(row, key=lambda w: w[0]):
            if not groups or word[0] - groups[-1][-1][2] > max(3.5, height * 0.48):
                groups.append([])
            groups[-1].append(word)
        result.append([_cell(group) for group in groups])
    return result


def _rails(page, titles):
    """Group parallel long rules by both endpoints, not the page midpoint."""
    groups = defaultdict(list)
    for drawing in page.get_drawings():
        r = drawing["rect"]
        if r.width < 64 or r.height > 2.5:
            continue
        groups[round(r.x0), round(r.x1)].append(_center(r, 1))
    for (left, right), ys in groups.items():
        if len(ys) > 70:
            continue
        refs = []
        for title in titles:
            x0, _y0, x1, _y1 = title["rect"]
            if min(right, x1) - max(left, x0) >= min(x1 - x0, right - left) * 0.55:
                refs.append(title)
        for ref in refs:
            top, bottom = ref["rect"][1], ref["rect"][3]
            before = max((r["rect"][3] for r in refs if r["rect"][3] < top), default=0)
            after = min((r["rect"][1] for r in refs if r["rect"][1] > bottom), default=page.mediabox.height)
            for lower, upper, above in ((bottom, after, True), (before, top, False)):
                rules = []
                for y in sorted(ys):
                    if lower - 1 <= y <= upper + 1 and (not rules or y - rules[-1] > 3):
                        rules.append(y)
                if not rules:
                    continue
                # A caption can be below one table or above the next. Keep
                # both candidates until the nearest matching title is known.
                distance = rules[0] - bottom if above else top - rules[-1]
                if len(rules) >= 3 and distance <= 43:
                    yield distance, ref, (left - 2, rules[0], right + 2, rules[-1]), rules[1]
                elif not above and len(rules) == 1 and 12 <= distance <= 210:
                    # A single rule between headings and data is common for
                    # captions printed below an otherwise open table.
                    yield distance, ref, (left - 2, max(before, rules[0] - 21), right + 2, top), rules[0]


def _headings(lines, columns):
    """Resolve multi-level header spans using contiguous runs of child headers."""
    layers = [[] for _ in columns]
    for line in reversed(lines):
        centers = [_center(item) for item in line]
        matches = [min(range(len(columns)), key=lambda i: abs(columns[i] - center)) for center in centers]
        if len(set(matches)) != len(matches):
            return None
        parents = [j for j, col in enumerate(matches) if layers[col]]
        children = [layer.copy() for layer in layers]
        for index, item in enumerate(line):
            nearest = matches[index]
            # A vertically centred label on a two-row header spans only
            # its own column. A label centred above child cells can span
            # all children closer to it than to another label in this row.
            targets = [nearest]
            if children[nearest]:
                left = right = nearest
                while left > 0 and children[left - 1]:
                    left -= 1
                while right + 1 < len(columns) and children[right + 1]:
                    right += 1
                targets = [
                    i
                    for i in range(left, right + 1)
                    if min(parents, key=lambda j: abs(columns[i] - centers[j])) == index
                ]
                if len(targets) > 1:
                    # Do not include a vertically centred row title.
                    child_y = _center(children[nearest][-1], 1)
                    targets = [i for i in targets if abs(_center(children[i][-1], 1) - child_y) < 3]
                    if (
                        nearest
                        and 0 in targets
                        and re.fullmatch(
                            r"(?:method|system|model|dataset|task|setting|metric)s?",
                            children[0][-1][4],
                            re.IGNORECASE,
                        )
                    ):
                        targets.remove(0)
            for col in targets:
                layers[col].insert(0, item)
    if not all(layers[1:]):
        return None
    return layers


def _rowspans(lines):
    """Only fill a two-row label centred in a distinct, otherwise empty first column."""
    if not any(len(row) == 1 for row in lines):
        return lines
    output = list(lines)
    for i, line in enumerate(lines[1:-1], 1):
        before, after = output[i - 1], output[i + 1]
        if len(line) != 1 or len(before) != len(after) or len(before) < 2:
            continue
        label = line[0]
        if label[2] >= min(before[0][0], after[0][0]) or label[4].endswith(":") or VALUE.fullmatch(label[4]):
            continue
        a, b = _center(before[0], 1), _center(after[0], 1)
        if abs((a + b) / 2 - _center(label, 1)) <= 1.5 and b - a <= (label[3] - label[1]) * 1.8:
            output[i - 1], output[i], output[i + 1] = line + before, [], line + after
    return [line for line in output if line]


def _grid(page, pid, version, ref, headers, body):
    body = _rowspans(body)
    counts = Counter(len(row) for row in body if len(row) > 1)
    if not counts or len(body) > 50 or not 1 <= len(headers) <= 4:
        return
    width, support = counts.most_common(1)[0]
    if not 2 <= width <= 24 or support < 2 or support < len(body) / 2:
        return
    regular = [row for row in body if len(row) == width]
    columns = [median(_center(x) for x in col) for col in zip(*regular)]
    layers = _headings(headers, columns)
    if not layers:
        return
    names = [" / ".join(item[4] for item in layer) for layer in layers]
    cells = [names]
    coords = [[box(page, layer[-1][:4]) if layer else [] for layer in layers]]
    row_context = {}
    group = ""
    for line in body:
        if len(line) == 1 and line[0][4].endswith(":"):
            group = line[0][4]
            continue
        row, positions = [""] * width, [[] for _ in columns]
        for j, span in enumerate(line):
            col = (
                j if len(line) == width else min(range(width), key=lambda i: abs(_center(span) - columns[i]))
            )
            if positions[col]:
                return
            row[col] = span[4]
            positions[col] = box(page, span[:4])
        if len(line) <= 1 or not row[0]:
            return
        if group:
            row_context[str(len(cells))] = group
        cells.append(row)
        coords.append(positions)
    if not any(re.search(r"\d", value) for row in cells[1:] for value in row[1:]):
        return
    content = "\n".join(" | ".join(row) for row in cells)
    if len(content) > 12000:
        return
    rect = _union([w for row in headers + body for w in row])
    return card(
        pid,
        ref["text"] + "\n" + content,
        page.number + 1,
        box(page, rect),
        "table",
        version,
        aligned=True,
        cells=cells,
        caption=ref["text"],
        caption_bbox=ref["bbox"],
        table_number=ref["table_number"],
        cell_bboxes=coords,
        row_context=row_context,
        header_bboxes=[[box(page, item[:4]) for item in layer] for layer in layers],
        context_refs=[],
    )


def aligned(page, pid, version, titles=None):
    if titles is None:
        titles = list(captions(page, page.get_text("blocks")))
    words = page.get_text("words")
    occupied = []
    candidates = sorted(_rails(page, titles), key=lambda item: item[0]) if titles else []
    for _, ref, area, rule in candidates:
        x0, y0, x1, y1 = area
        inside = [w for w in words if x0 <= _center(w) <= x1 and y0 <= _center(w, 1) < y1]
        header = _lines([w for w in inside if _center(w, 1) < rule])
        body = _lines([w for w in inside if _center(w, 1) >= rule])
        result = _grid(page, pid, version, ref, header, body)
        if result and result["bbox"] not in occupied:
            occupied.append(result["bbox"])
            yield result

    # Keep the existing conservative, unruled decimal-table detector.
    for side in (0, 1):
        clip = pymupdf.Rect(
            page.rect.width * side * 0.5, 0, page.rect.width * (side + 1) * 0.5, page.rect.height
        )
        for result in _region(page, pid, version, page.get_text("words", clip=clip), titles):
            if not any(overlaps(result["bbox"], b) for b in occupied):
                yield result


def overlaps(a, b):
    rect, other = pymupdf.Rect(a), pymupdf.Rect(b)
    return (rect & other).get_area() > 0.72 * min(rect.get_area(), other.get_area())


def _region(page, pid, version, words, titles):
    lines = defaultdict(list)
    for w in words:
        lines[round(w[1])].append(w)
    ys = sorted(lines)
    for i, y in enumerate(ys):
        headings = sorted(lines[y])
        if len(headings) < 2 or not all(METRIC.fullmatch(w[4]) for w in headings):
            continue
        names = [w[4] for w in headings]
        if len(set(names)) != len(names):
            continue
        cells = [["", *names]]
        coords = [[[], *[box(page, w[:4]) for w in headings]]]
        used = headings.copy()
        prev = y
        for j in ys[i + 1 :]:
            if j - prev > 26 or len(cells) > 20:
                break
            line = sorted(lines[j])
            if len(line) <= len(names):
                break
            labels, nums = line[: -len(names)], line[-len(names) :]
            if any(
                not VALUE.fullmatch(w[4]) or abs((w[0] + w[2] - h[0] - h[2]) / 2) > 12
                for w, h in zip(nums, headings, strict=True)
            ):
                break
            label = " ".join(w[4] for w in labels)
            if not re.fullmatch(r"[A-Za-z][\w. /+-]{0,45}", label) or any(label == r[0] for r in cells):
                break
            cells.append([label] + [w[4] for w in nums])
            coords.append([box(page, _union(labels)), *[box(page, w[:4]) for w in nums]])
            used.extend(line)
            prev = j
        if len(cells) < 3:
            continue
        rect = _union(used)
        ref = nearby(rect, titles) or {}
        yield card(
            pid,
            (ref.get("text", "") + "\n" + "\n".join(" | ".join(r) for r in cells)).strip(),
            page.number + 1,
            box(page, rect),
            "table",
            version,
            cells=cells,
            aligned=True,
            caption=ref.get("text", ""),
            table_number=ref.get("table_number", ""),
            caption_bbox=ref.get("bbox", []),
            cell_bboxes=coords,
            header_bboxes=[[b] if b else [] for b in coords[0]],
            context_refs=[],
            row_context={},
        )


def chartable(e):
    if not e.get("aligned") or e.get("row_context"):
        return False
    header, *rows = e["cells"]
    if not 2 <= len(rows) <= 20 or any(len(row) != len(header) for row in rows):
        return False
    if len({r[0] for r in rows}) != len(rows):
        return False
    return any(
        header.count(name) == 1
        and METRIC.fullmatch(name)
        and all(VALUE.fullmatch(r[j]) for r in rows)
        and len({r[j].endswith("%") for r in rows}) == 1
        for j, name in enumerate(header[1:], 1)
    )


def plots(papers, evidence, claims):
    supported = {c["paper_id"] for c in claims if c["status"] == "supported"}
    names = {p["id"]: p["title"] for p in papers}
    for e in evidence:
        if not e.get("aligned") or e["paper_id"] not in supported:
            continue
        header, *rows = e["cells"]
        if not 2 <= len(rows) <= 20 or e.get("row_context") or any(len(r) != len(header) for r in rows):
            continue
        for j, name in enumerate(header[1:], 1):
            values = [r[j] for r in rows]
            if (
                header.count(name) != 1
                or not METRIC.fullmatch(name)
                or len({r[0] for r in rows}) != len(rows)
            ):
                continue
            if not all(VALUE.fullmatch(v) for v in values):
                continue
            if len({v.endswith("%") for v in values}) != 1:
                continue
            points = [
                {"label": r[0], "value": float(r[j].rstrip("%")), "evidence_id": e["id"], "row": i, "col": j}
                for i, r in enumerate(rows, 1)
            ]
            yield {
                "id": key(e["id"], name),
                "version": e["version"],
                "unit": "%" if values[0].endswith("%") else "原表数值",
                "title": f"{names[e['paper_id']][:40]} · p.{e['page']} · {name}",
                "values": points,
            }
