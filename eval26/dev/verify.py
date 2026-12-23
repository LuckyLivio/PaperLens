"""Audit the four development JSONL files, including exact rational recomputation."""

import json
import re
from collections import Counter
from difflib import SequenceMatcher
from fractions import Fraction

import pymupdf

from general_eval.metrics import has, norm

from . import BASE, GROUPS, pdf_path
from .build import normalize, old_records, require, rounded_box, sha, summary


def check_math(c, refs):
    """Use exact rational arithmetic and integer ties away from zero, independently of Decimal."""
    source = [refs[i]["answer"] for i in c["refs"]]
    require([re.sub(r"(?:%|s)$", "", s) for s in source] == c["operands"], c)
    values = [Fraction(v) for v in c["operands"]]
    a, b = values[:2]
    match c["op"]:
        case "subtract":
            result = a - b
        case "add":
            result = a + b
        case "mean":
            result = sum(values) / len(values)
        case "multiply":
            result = a * b
        case "divide":
            result = a / b
        case "percentage":
            result = 100 * a / b
        case "relative_change":
            result = 100 * a / b - 100
        case _:
            raise ValueError(c)
    factor = 10 ** c["precision"]
    rounded = int(abs(result) * factor + Fraction(1, 2)) * (-1 if result < 0 else 1)
    require(Fraction(c["result"]) == Fraction(rounded, factor), c)
    require(Fraction(c["atol"]) == Fraction(1, 2 * factor), c)
    require(len(c["result"].partition(".")[2]) == c["precision"], c)
    require(bool(c["condition"]) and c["unit"] not in c["unit_aliases"], c)


def check_source(ref, loc, paper, page):
    key = loc["id"], loc["ref"]
    index = loc["block"]
    b = paper["blocks"][index]
    require(ref["paper_id"] == loc["paper_id"] == paper["id"], key)
    require(
        ref["page"] == loc["page"] == b["page"] == loc["pdf_page"] == page.number + 1,
        key,
    )
    require(ref["kind"] == b["kind"] and b["part"] == loc["part"], key)
    require(
        0
        <= loc["quote_start"]
        <= loc["start"]
        < loc["end"]
        <= loc["quote_end"]
        <= len(b["text"]),
        key,
    )
    require(b["text"][loc["start"] : loc["end"]] == ref["answer"], key)
    quote = b["text"][loc["quote_start"] : loc["quote_end"]]
    require(quote == ref["quote"] and sha(quote.encode()) == loc["quote_sha256"], key)
    physical = page.get_text("blocks")[loc["pdf_block"]]
    require(
        normalize(physical[4]) == b["text"]
        and loc["source_boxes"] == [rounded_box(physical)],
        key,
    )
    require(has(norm(quote), ref["answer"]), key)
    require(
        any(has(norm(ref["atom"]), a) for a in [ref["answer"], *ref["aliases"]]), key
    )
    if "table" not in loc:
        return
    require(
        index in loc["context_blocks"]
        and all(paper["blocks"][i]["page"] == b["page"] for i in loc["context_blocks"]),
        key,
    )
    words = page.get_text("words")
    cells = [words[i] for i in loc["word_indices"]]
    require(
        [[w[4], round(w[0], 3), round(w[1], 3)] for w in cells]
        == loc["table_words_xy"],
        key,
    )
    row, value, header = cells[:3]
    require(value[4] == ref["answer"] and rounded_box(value) == loc["cell_bbox"], key)
    require(row[4] in loc["row"] and header[4] in loc["column"], key)
    require(row[1] < value[3] and value[1] < row[3] and header[3] < value[1], key)
    # A multi-word heading can begin to the left of its numeric column.
    heading = [
        w for w in cells[2:] if abs(w[1] - header[1]) <= 2 and w[4] in loc["column"]
    ]
    require(any(w[0] < value[2] + 2 and value[0] < w[2] + 2 for w in heading), key)


def main():
    manifest = json.loads((BASE / "manifest.json").read_bytes())
    records = {}
    for name in ("papers", "prompts", "questions", "locators"):
        raw = (BASE / (name + ".jsonl")).read_bytes().replace(b"\r\n", b"\n")
        require(sha(raw) == manifest["sha256_lf"][name + ".jsonl"], name)
        records[name] = list(map(json.loads, raw.decode().splitlines()))
    require(summary(records) == manifest, "manifest")
    prompts = records["prompts"]
    require(
        len(prompts)
        == len({q["id"] for q in prompts})
        == len({norm(q["topic"]) for q in prompts})
        == 24,
        "unique questions",
    )
    sources = {p["id"]: p for p in records["papers"]}
    docs = {}
    locs = {(l["id"], l["ref"]): l for l in records["locators"]}
    expected = set()
    try:
        for pid, p in sources.items():
            pdf = pdf_path(pid).read_bytes()
            require(sha(pdf) == p["sha256"], pid)
            docs[pid] = pymupdf.open(stream=pdf, filetype="pdf")
            require(len(docs[pid]) == p["pages"], pid)
        for q, prompt in zip(records["questions"], prompts, strict=True):
            qid = q["id"]
            require(
                {field: q[field] for field in ("id", "topic", "paper_ids")} == prompt,
                qid,
            )
            require(
                q["paper_ids"] == list(GROUPS[q["cluster"]])
                and len(set(q["paper_ids"])) == 3,
                qid,
            )
            require(bool(q["refs"]) == (q["kind"] != "unanswerable"), qid)
            require(bool(q["calculations"]) == (q["kind"] == "numeric"), qid)
            require(
                q["rubric"]
                and all(isinstance(r, str) and r.strip() for r in q["rubric"]),
                qid,
            )
            tables = set()
            for j, ref in enumerate(q["refs"]):
                key = qid, j
                expected.add(key)
                pid = ref["paper_id"]
                require(pid in q["paper_ids"], key)
                check_source(ref, locs[key], sources[pid], docs[pid][ref["page"] - 1])
                if "table" in locs[key]:
                    tables.add((pid, locs[key]["table"]))
            require(bool(tables) == ("table" in q["skills"]), qid)
            require((len(tables) > 1) == ("cross_table" in q["skills"]), qid)
            for c in q["calculations"]:
                check_math(c, q["refs"])
        require(
            len(locs) == len(records["locators"]) and set(locs) == expected,
            "locator bijection",
        )
        for name in ("PseudoCal", "IW-GAE"):
            paper = GROUPS["confidence_under_shift"][0]
            require(
                all(
                    name.casefold() not in normalize(p.get_text()).casefold()
                    for p in docs[paper]
                ),
                name,
            )
        for pid, term in (
            ("barbulescu24a", "AG-News"),
            ("pawelczyk24a", "GPT-Neo"),
            ("bu24a", "GPT-Neo"),
        ):
            require(
                all(
                    term.casefold() not in normalize(p.get_text()).casefold()
                    for p in docs[pid]
                ),
                term,
            )
    finally:
        for doc in docs.values():
            doc.close()
    history = [norm(q["topic"]) for q in old_records("questions")]
    ratios = [
        SequenceMatcher(a=t, b=norm(q["topic"])).ratio()
        for t in history
        for q in prompts
    ]
    require(max(ratios) < 0.8, "near-duplicate of historical development prompt")
    tags = Counter(s for q in records["questions"] for s in q["skills"])
    print(
        f"Validated {len(prompts)} development prompts, {len(expected)} source anchors and {manifest['calculations']} calculations."
    )
    print(
        f"Max character similarity to {len(history)} historical development prompts {max(ratios):.4f}. Tags {dict(tags)}"
    )


if __name__ == "__main__":
    main()
