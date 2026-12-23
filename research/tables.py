"""Read simple PDF tables with a single header row and aligned decimal columns."""

import re
from collections import defaultdict

from .documents import box, card, key

METRIC = re.compile(
    r"(?:top[-@]?\d+|[PFR]@?\d+|precision|recall|accuracy|acc\.?|mrr|ndcg(?:@\d+)?|map|bleu|rouge-\w+|em)",
    re.I,
)
VALUE = re.compile(r"-?(?:\d{1,6})?\.\d{1,6}%?")


def aligned(page, pid, version):
    # Keep tables in different page columns separate. Reject multi-level headers and merged cells.
    import pymupdf

    for side in (0, 1):
        clip = pymupdf.Rect(
            page.rect.width * side * 0.5, 0, page.rect.width * (side + 1) * 0.5, page.rect.height
        )
        yield from _region(page, pid, version, page.get_text("words", clip=clip))


def _region(page, pid, version, words):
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
        cells = [["Row", *names]]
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
            used.extend(line)
            prev = j
        if len(cells) < 3:
            continue
        coords = [
            min(w[0] for w in used),
            min(w[1] for w in used),
            max(w[2] for w in used),
            max(w[3] for w in used),
        ]
        yield card(
            pid,
            "\n".join(" | ".join(r) for r in cells),
            page.number + 1,
            box(page, coords),
            "table",
            version,
            cells=cells,
            aligned=True,
        )


def plots(papers, evidence, claims):
    supported = {c["paper_id"] for c in claims if c["status"] == "supported"}
    names = {p["id"]: p["title"] for p in papers}
    for e in evidence:
        if not e.get("aligned") or e["paper_id"] not in supported:
            continue
        header, *rows = e["cells"]
        if not 2 <= len(rows) <= 20:
            continue
        for j, name in enumerate(header[1:], 1):
            values = [r[j] for r in rows]
            if len({v.endswith("%") for v in values}) != 1:
                continue
            points = [dict(label=r[0], value=float(r[j].rstrip("%")), evidence_id=e["id"]) for r in rows]
            yield dict(
                id=key(e["id"], name),
                version=e["version"],
                unit="%" if values[0].endswith("%") else "原表数值",
                title=f"{names[e['paper_id']][:40]} · p.{e['page']} · {name}",
                values=points,
            )
