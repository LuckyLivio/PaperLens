"""Rebuild development-only annotations from the archived, public ICML PDFs."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal

import pymupdf

from . import BASE, GROUPS, POOLS, ROOT, pdf_path
from .annotations import ITEMS

PAPER_FIELDS = (
    "id",
    "title",
    "authors",
    "year",
    "publication",
    "url",
    "pdf_url",
    "license",
    "sha256",
    "pages",
    "abstract",
)
UNIT_ALIASES = {
    "": [],
    "GB": ["gigabytes", "gigabyte"],
    "s": ["seconds", "second", "sec", "秒"],
    "%": ["percent", "per cent", "％"],
    "percentage points": ["percentage point", "pp", "p.p.", "个百分点"],
    "x": ["×", "times", "fold", "倍"],
}


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def normalize(text):
    raw = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    raw = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", raw)
    return " ".join(re.sub(r"[\x00-\x08\x0b-\x1f]", " ", raw).split())


def rounded_box(box):
    return [round(coord, 3) for coord in box[:4]]


def old_records(name):
    for version, ids in POOLS.items():
        path = ROOT / f"eval{version}" / "dev" / (name + ".jsonl")
        for record in map(json.loads, path.read_text(encoding="utf-8").splitlines()):
            if name != "papers" or record["id"] in ids:
                yield record


def transcribe(meta, requested):
    """Index native PDF blocks separately. No synthetic page for publisher metadata."""
    pid = meta["id"]
    data = pdf_path(pid).read_bytes()
    require(sha(data) == meta["sha256"], (pid, "PDF digest"))
    require(meta["license"] == "https://creativecommons.org/licenses/by/4.0/", pid)
    require(meta["url"] == f"https://proceedings.mlr.press/v235/{pid}.html", pid)
    require(
        meta["pdf_url"]
        == f"https://raw.githubusercontent.com/mlresearch/v235/main/assets/{pid}/{pid}.pdf",
        pid,
    )
    article = {key: meta[key] for key in PAPER_FIELDS}
    blocks = article["blocks"] = []
    page_maps = {}
    active = False
    refs = 0
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        require(len(doc) == meta["pages"], (pid, "page count"))
        for n, page in enumerate(doc, 1):
            appendix = n >= meta["appendix_start"]
            if refs and not appendix:
                continue
            lookup = {}
            page_blocks = page.get_text("blocks")
            for physical, block in enumerate(page_blocks):
                txt = normalize(block[4])
                if txt == "1. Introduction":
                    active = True
                if not active or not txt or (n > 1 and block[1] < 50):
                    continue
                if txt == "References" and not appendix:
                    refs = n
                    break
                if txt == str(n) and block[1] > 715:
                    continue
                if txt.startswith(("Proceedings of the 41", "∗Corresponding author")):
                    continue
                lookup[physical] = len(blocks)
                blocks.append(
                    {
                        "kind": "text",
                        "page": n,
                        "text": txt,
                        "part": "appendix" if appendix else "body",
                    }
                )
            if n in requested:
                page_maps[pid, n] = (page_blocks, lookup, page.get_text("words"))
    require(active and refs == meta["references_start"], (pid, "article boundaries"))
    return article, page_maps


def table_location(a, lookup, words, article):
    indices = []
    triples = []
    context = a["context"]
    require(a["block"] in context and len(set(context)) == len(context), a["answer"])
    for point in a["words"].split():
        token, coords = point.rsplit("@", 1)
        x, y = map(int, coords.split(","))
        hits = [
            j
            for j, w in enumerate(words)
            if round(w[0]) == x and round(w[1]) == y and normalize(w[4]) == token
        ]
        require(len(hits) == 1, (a["pid"], a["page"], point, hits))
        idx = hits[0]
        w = words[idx]
        require(w[5] in context, (a["pid"], idx, context))
        indices.append(idx)
        triples.append([w[4], round(w[0], 3), round(w[1], 3)])
    require(len(indices) == len(set(indices)) >= 3, a["words"])
    row, value, header = (words[i] for i in indices[:3])
    require(
        value[5] == a["block"]
        and re.fullmatch(re.escape(a["answer"]) + r"(?:s|%)?", normalize(value[4])),
        a["answer"],
    )
    require(
        normalize(row[4]) in a["row"] and normalize(header[4]) in a["column"],
        a["words"],
    )
    require(abs(row[1] - value[1]) <= 2 and header[1] < value[1], a["words"])
    context_ids = [lookup[k] for k in context]
    require(
        any(
            re.search(rf"\bTable {a['table']}[.:]", article["blocks"][b]["text"])
            for b in context_ids
        ),
        a["table"],
    )
    return {
        "table": a["table"],
        "row": a["row"],
        "column": a["column"],
        "context_blocks": context_ids,
        "table_words_xy": triples,
        "word_indices": indices,
        "cell_bbox": rounded_box(value),
    }


def locate(qid, index, a, articles, page_maps):
    pid, n, physical = a["pid"], a["page"], a["block"]
    article = articles[pid]
    page_blocks, lookup, words = page_maps[pid, n]
    raw = page_blocks[physical]
    block_id = lookup[physical]
    source = article["blocks"][block_id]
    quote, answer = a["excerpt"], a["answer"]
    detail = qid, index, pid, n
    require(source["text"].count(quote) == 1 and quote.count(answer) == 1, detail)
    require(
        sum(normalize(b[4]).count(quote) for b in page_blocks) == 1,
        ("ambiguous quote", detail),
    )
    offset = source["text"].index(quote)
    start = offset + quote.index(answer)
    ref = {
        "paper_id": pid,
        "page": n,
        "kind": source["kind"],
        "quote": quote,
        "answer": answer,
        "aliases": a["aliases"],
        "atom": a["atom"],
    }
    locator = {
        "id": qid,
        "ref": index,
        "paper_id": pid,
        "page": n,
        "pdf_page": n,
        "part": source["part"],
        "block": block_id,
        "pdf_block": physical,
        "start": start,
        "end": start + len(answer),
        "quote_start": offset,
        "quote_end": offset + len(quote),
        "quote_sha256": sha(quote.encode()),
        "source_boxes": [rounded_box(raw)],
    }
    if "table" in a:
        locator.update(table_location(a, lookup, words, article))
    return ref, locator


def computation(c, refs):
    op, indices, unit = c["op"], c["refs"], c["unit"]
    require(
        len(set(indices)) == len(indices) >= 2 and (op == "mean" or len(indices) == 2),
        c,
    )
    operands = [refs[k]["answer"].removesuffix("%").removesuffix("s") for k in indices]
    values = [Decimal(x) for x in operands]
    first, second = values[:2]
    operations = {
        "subtract": lambda: first - second,
        "add": lambda: first + second,
        "mean": lambda: sum(values) / len(values),
        "divide": lambda: first / second,
        "multiply": lambda: first * second,
        "relative_change": lambda: 100 * (first - second) / second,
        "percentage": lambda: 100 * first / second,
    }
    value = operations[op]()
    precision = -Decimal(c["expected"]).as_tuple().exponent
    step = Decimal(1).scaleb(-precision)
    result = str(value.quantize(step, rounding=ROUND_HALF_UP))
    require(result == c["expected"], (c, operands, result))
    return {
        "op": op,
        "refs": indices,
        "operands": operands,
        "result": result,
        "precision": precision,
        "atol": str(step / 2),
        "unit": unit,
        "unit_aliases": UNIT_ALIASES[unit],
        "condition": c["condition"],
    }


def build():
    labels = [a for q in ITEMS for a in q["refs"]]
    articles = {}
    page_maps = {}
    for meta in old_records("papers"):
        pid = meta["id"]
        required = {a["page"] for a in labels if a["pid"] == pid}
        article, local = transcribe(meta, required)
        require(pid not in articles, pid)
        articles[pid] = article
        page_maps.update(local)
    require(
        len(articles) == len({x["sha256"] for x in articles.values()}) == 12,
        "paper uniqueness",
    )
    require(
        sorted(articles) == sorted(pid for ids in GROUPS.values() for pid in ids),
        "groups",
    )
    prompts, questions, locators = [], [], []
    for n, q in enumerate(ITEMS, 1):
        require(q["n"] == n, n)
        name = list(GROUPS)[(n - 1) // 6]
        prompt = {
            "id": f"dev26-{n:02}",
            "topic": q["topic"],
            "paper_ids": list(GROUPS[name]),
        }
        refs = []
        for i, a in enumerate(q["refs"]):
            require(a["pid"] in prompt["paper_ids"], (n, i))
            ref, loc = locate(prompt["id"], i, a, articles, page_maps)
            refs.append(ref)
            locators.append(loc)
        calculations = [computation(c, refs) for c in q["calculations"]]
        prompts.append(prompt)
        questions.append(
            dict(
                **prompt,
                cluster=name,
                domain=name,
                kind=q["kind"],
                skills=q["skills"],
                rubric=q["rubric"],
                refs=refs,
                calculations=calculations,
            )
        )
    return {
        "prompts": prompts,
        "papers": list(articles.values()),
        "questions": questions,
        "locators": locators,
    }


def encode(records):
    return "".join(
        json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in records
    ).encode()


def summary(records):
    questions = records["questions"]
    return {
        "articles": len(records["papers"]),
        "physical_pages": sum(p["pages"] for p in records["papers"]),
        "blocks": sum(len(p["blocks"]) for p in records["papers"]),
        "questions": len(questions),
        "kinds": dict(Counter(q["kind"] for q in questions)),
        "zh": sum(bool(re.search(r"[\u4e00-\u9fff]", q["topic"])) for q in questions),
        "refs": len(records["locators"]),
        "table_cells": sum("table" in x for x in records["locators"]),
        "calculations": sum(len(q["calculations"]) for q in questions),
        "sha256_lf": {
            name + ".jsonl": sha(encode(rows)) for name, rows in records.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--create",
        action="store_true",
        help="Create missing files only, never replace an existing file",
    )
    args = parser.parse_args()
    records = build()
    report = summary(records)
    outputs = {name + ".jsonl": encode(rows) for name, rows in records.items()}
    outputs["manifest.json"] = (
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    ).encode()
    for name, expected in outputs.items():
        path = BASE / name
        if path.is_file():
            require(
                path.read_bytes().replace(b"\r\n", b"\n") == expected,
                f"Rebuilt {name} differs",
            )
        else:
            require(args.create, f"Missing {name}, use --create")
    if args.create:
        for name, contents in outputs.items():
            if not (BASE / name).exists():
                with (BASE / name).open("xb") as fp:
                    fp.write(contents)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
