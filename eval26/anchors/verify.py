"""Fact-by-fact checks of historical pages, benchmark chunks and upload parser.

This offline audit can access the historical reference text. The Oracle writer
imports only api and layout. This file must never be imported by a writer.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from itertools import pairwise

import pymupdf

from eval25.heldout.audit import compare_pages
from eval25.heldout.extract import normalize

from .api import HERE, SOURCE, _pool, cards, rendered, sealed_rows, support_positions
from .layout import read_tables
from .product import BASELINE, OUTPUT


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def compact(text):
    """Used only to locate PDF glyphs after exact normalized text checks."""
    return "".join(
        c for c in unicodedata.normalize("NFKC", text) if not c.isspace() and c not in ("-", "\xad")
    )


def same_text(text):
    return "".join(unicodedata.normalize("NFKC", text).replace("\xad", "").split())


def glyphs(page):
    data = page.get_text("rawdict", flags=pymupdf.TEXTFLAGS_TEXT)
    lines = (line for block in data["blocks"] for line in block.get("lines", []))
    string = []
    coords = []
    for num, line in enumerate(lines):
        for span in line["spans"]:
            for char in span["chars"]:
                for c in compact(char["c"]):
                    string.append(c)
                    coords.append((num, char["bbox"]))
    return "".join(string), coords


def line_boxes(chars):
    rects = defaultdict(pymupdf.Rect)
    for number, rect in chars:
        rects[number] |= rect
    return [[round(x, 2) for x in rect] for rect in rects.values()]


def locate(page, index, loc, ref):
    pid, block, n = loc["paper_id"], loc["block"], loc["page"]
    raw = _pool()[pid, block]
    pair = loc["id"], loc["ref"]
    quote = raw["text"][loc["quote_start"] : loc["quote_end"]]
    answer = raw["text"][loc["start"] : loc["end"]]
    require((quote, answer, n, pid) == (ref["quote"], ref["answer"], ref["page"], ref["paper_id"]), pair)
    require(raw["page"] == n == page.number + 1 and digest(quote.encode()) == loc["quote_sha256"], pair)
    require(normalize(page.get_text()).count(quote) == 1, ("PDF", pair))
    trace, positions = index
    q = compact(quote)
    require(q and trace.count(q) == 1, ("Glyphs", pair))
    at = trace.index(q)
    offset = len(compact(quote[: loc["start"] - loc["quote_start"]]))
    a, b = at + offset, at + offset + len(compact(answer))
    require(trace[a:b] == compact(answer), ("Anchor", pair))
    support = [_pool()[pos]["id"] for pos in support_positions(loc)]
    headers = [_pool()[pid, i]["id"] for i in loc.get("context_blocks", [])]
    return {
        **{
            k: loc[k]
            for k in (
                "id",
                "ref",
                "paper_id",
                "page",
                "part",
                "block",
                "quote_start",
                "quote_end",
                "start",
                "end",
                "quote_sha256",
            )
        },
        "block_id": raw["id"],
        "support_ids": support,
        "table_context_ids": headers,
        "table": loc.get("table"),
        "pdf_verified": True,
        "chunk_verified": True,
        "page_size": [round(page.rect.width, 2), round(page.rect.height, 2)],
        "anchor_boxes": line_boxes(positions[a:b]),
        "quote_boxes": line_boxes(positions[at : at + len(q)]),
    }


def contains(rect, point):
    return bool(rect) and rect[0] <= point[0] <= rect[2] and rect[1] <= point[1] <= rect[3]


def center(rect):
    return ((rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2)


def table_location(page, loc, record):
    pid, block = loc["paper_id"], loc["block"]
    table = read_tables(pid)[block]
    labels, boxes = table["labels"], table["boxes"]
    coords = loc["table_words_xy"]
    target, x, y = coords[1]
    words = [z for z in page.get_text("words") if z[4] == target and abs(z[0] - x) < 1 and abs(z[1] - y) < 1]
    require(len(words) == 1, (pid, block, "duplicate physical cell"))
    rows = [
        (i, j)
        for i, row in enumerate(boxes)
        for j, rect in enumerate(row)
        if contains(rect, center(words[0]))
    ]
    require(len(rows) == 1, (pid, block, "grid coordinate"))
    i, j = rows[0]
    require(all(contains(boxes[i][j], center(rect)) for rect in record["anchor_boxes"]), (pid, block))
    require(target in table["rows"][i][j], (pid, block, "grid value"))
    require(coords[0][0] in " ".join(table["rows"][i][:j]), (pid, block, "row name"))
    # Some PDF words span two columns, e.g. the first token can end with
    # the next heading. Check the actual character prefix and the grid feed.
    heading = coords[2][0]
    header = labels[j]
    require(
        same_text(heading) in same_text(header)
        or any(same_text(heading).startswith(same_text(h)) for h in header.split(" / ") if h),
        (pid, block, "column", header, heading),
    )
    require(re.match(r"Table\s+" + str(loc["table"]) + r"\b", table["caption"]), (pid, block, "caption"))
    return {
        "row": table["row_offset"] + i,
        "col": j,
        "cell_box": boxes[i][j],
        "heading_boxes": table["header_boxes"][j],
        "preceding_cell_boxes": boxes[i][:j],
        "grid_fragment": block,
    }


def product_links(entries, page, record, ref):
    """Keep all physical links but never substitute an identically valued cell."""
    text = [e for e in entries if e["kind"] == "text"]
    quote = same_text(ref["quote"])
    phrase = same_text(ref["answer"])
    points = [(x / page.rect.width, y / page.rect.height) for x, y in map(center, record["anchor_boxes"])]
    anchors = [
        e["id"]
        for e in text
        if phrase in same_text(e["text"]) and all(contains(e["bbox"], pt) for pt in points)
    ]
    direct = [e["id"] for e in text if quote in same_text(e["text"])]
    pairs = [
        [a["id"], b["id"]]
        for a, b in pairwise(text)
        if not direct and quote in same_text(a["text"] + b["text"])
    ]
    result = {"anchor_ids": anchors, "quote_ids": direct, "paired_quote_ids": pairs}
    if record["table"] is not None:
        cells = []
        for e in entries:
            if e["kind"] != "table":
                continue
            for j, row in enumerate(e["cell_bboxes"]):
                for k, rect in enumerate(row):
                    if all(contains(rect, pt) for pt in points) and phrase in same_text(e["cells"][j][k]):
                        cells.append(
                            {
                                "id": e["id"],
                                "row": j,
                                "col": k,
                                "table": e["table_number"],
                                "number_agrees": str(record["table"]) == e["table_number"],
                            }
                        )
        result["cells"] = cells
        result["condition"] = (
            "correct_number"
            if any(c["number_agrees"] for c in cells)
            else "wrong_number"
            if cells
            else "no_grid"
        )
    else:
        overlaps = (
            [
                SequenceMatcher(None, quote, same_text(e["text"]), autojunk=False).find_longest_match()
                for e in text
                if e["id"] in anchors
            ]
            if not direct
            else []
        )
        result["condition"] = (
            "single_quote"
            if direct
            else "split_1500"
            if any(
                a["bbox"] == b["bbox"]
                and len(a["text"]) == 1500
                and quote in same_text(a["text"] + b["text"])
                for a, b in pairwise(text)
            )
            else "missing_heading"
            if any(0 < match.a < 36 and match.a + match.size == len(quote) for match in overlaps)
            else "detached_code"
            if any(
                match.a == 0 and "import" in quote[match.size :] and "def" in quote[match.size :]
                for match in overlaps
            )
            else "inspect"
        )
    return result


def build():
    papers = {p["id"]: p for p in sealed_rows("papers.jsonl")}
    questions = {q["id"]: q for q in sealed_rows("questions.jsonl")}
    locators = sealed_rows("locators.jsonl")
    compare_pages(papers, list(questions.values()), locators)
    product_bytes = gzip.decompress(OUTPUT.read_bytes())
    product = {p["id"]: p for p in map(json.loads, product_bytes.splitlines())}
    require(set(product) == set(papers), "PDF upload set")
    index = {}
    for pid, doc in papers.items():
        replay = product[pid]
        require(replay["git"] == BASELINE and replay["sha256"] == doc["sha256"], pid)
        require(replay["pymupdf"] == pymupdf.VersionBind, pid)
        with pymupdf.open(SOURCE / f"{pid}.pdf") as original:
            relevant = [row for row in locators if row["paper_id"] == pid]
            for n in sorted({row["page"] for row in relevant}):
                page = original[n - 1]
                text = glyphs(page)
                blocks = [e for e in replay["blocks"] if e["page"] == n]
                for loc in relevant:
                    if loc["page"] != n:
                        continue
                    qid, ref = loc["id"], loc["ref"]
                    reference = questions[qid]["refs"][ref]
                    row = locate(page, text, loc, reference)
                    if "table" in loc:
                        row["grid"] = table_location(page, loc, row)
                    row["upload"] = product_links(blocks, page, row, reference)
                    require((qid, ref) not in index, "duplicate")
                    index[qid, ref] = row
    require(len(index) == 182, "Fact count")
    entries = [row for _, row in sorted(index.items())]
    views = {}
    for qid, question in questions.items():
        a, b, c = cards(qid), cards(qid, "retrieval"), cards(qid, "context")
        display = rendered(qid)
        require(a == b and bool(a) == bool(question["refs"]), qid)
        require([e["id"] for e in c] == [e["id"] for e in display], qid)
        ids = {e["id"] for e in a}
        require(ids <= {e["id"] for e in c}, qid)
        for i in range(len(question["refs"])):
            row = index[qid, i]
            require(row["block_id"] in ids and set(row["support_ids"]) <= ids, qid)
        views[qid] = {
            "a_count": len(a),
            "c_count": len(c),
            "table_cards": sum(x["text"] != y["text"] for x, y in zip(c, display, strict=True)),
            "a_sha256": digest(json.dumps(a, sort_keys=True, ensure_ascii=False).encode()),
            "c_sha256": digest(json.dumps(display, sort_keys=True, ensure_ascii=False).encode()),
        }
    replay_blocks = [r for d in product.values() for r in d["blocks"]]
    description = {
        "baseline": BASELINE,
        "pymupdf": pymupdf.VersionBind,
        "frozen_pdf_count": len(papers),
        "physical_pages": sum(p["pages"] for p in papers.values()),
        "benchmark_blocks": len(_pool()),
        "distinct_anchor_blocks": len({r["block_id"] for r in entries}),
        "verified_locations": len(entries),
        "table_targets": sum(bool(r["grid"]) for r in entries if "grid" in r),
        "table_context_lengths": Counter(
            len(r["table_context_ids"]) for r in entries if r["table_context_ids"]
        ),
        "upload_blocks": len(replay_blocks),
        "upload_grids": sum(r["kind"] == "table" for r in replay_blocks),
        "upload_data_sha256": digest(product_bytes),
        "upload_anchor_in_physical_text": sum(bool(r["upload"]["anchor_ids"]) for r in entries),
        "upload_conditions": Counter(r["upload"]["condition"] for r in entries),
        "views": views,
    }
    return entries, description


def run(write=False):
    facts, summary = build()
    data = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in facts)
    summary["index_sha256"] = digest(data.encode())
    for name, content in (
        ("index.jsonl", data),
        ("summary.json", json.dumps(summary, ensure_ascii=False, indent=2) + "\n"),
    ):
        path = HERE / name
        if write:
            with path.open("x", encoding="utf8", newline="\n") as file:
                file.write(content)
        require(path.read_text("utf8") == content, name)
    del summary["views"]
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    run(parser.parse_args().write)
