"""Bind source-selected passages to page blocks and verify every source-first development label."""

import json
import re
from collections import Counter

import pymupdf

from eval22.heldout.audit import check_article, comparable, lf, lines, require
from eval22.heldout.extract import normalize
from general_eval.metrics import has, norm

from .build import BASE, CACHE, TOPICS, digest, encode, save

BREAK = re.compile(r"(?<!e\.g\.)(?<!i\.e\.)(?<!et al\.)(?<!Fig\.)(?<=[.!?])\s+(?=[A-Z0-9(])")


ROOT = BASE.parents[1]


def separation(papers, questions):
    old = []
    previous = []
    for split in ("dev", "test", "challenge"):
        old.extend(lines(ROOT / "general_eval" / f"{split}_papers.jsonl"))
        previous.extend(lines(ROOT / "general_eval" / f"{split}.jsonl"))
    for folder in ("eval22/heldout", "eval23/dev", "eval23/heldout"):
        old.extend(lines(ROOT / folder / "papers.jsonl"))
        previous.extend(lines(ROOT / folder / "questions.jsonl"))
    for split in ("dev", "test"):
        for item in lines(ROOT / f"agent_eval/{split}.jsonl"):
            old.extend(item["papers"])
    scholar = json.loads((ROOT / "artifacts/general_eval/scholar_sources.json").read_bytes())
    for case in scholar["cases"]:
        old.extend(case["retained"])
    for name in ("sources", "synthesis-sources", "quality22-sources", "quality23-sources"):
        old.extend(json.loads((ROOT / f"studio/tests/{name}.json").read_bytes()))
    for key in ("id", "title", "doi", "sha256"):
        convert = comparable if key == "title" else str.casefold
        now = [convert(p[key]) for p in papers.values() if p.get(key)]
        require(len(now) == len(set(now)), key)
        require(
            set(now).isdisjoint(convert(p[key]) for p in old if p.get(key)),
            ("duplicate", key),
        )
    qtitles = (ROOT / "eval23/heldout/qasper_titles.sha256").read_text().splitlines()
    require(
        len(qtitles) == 1585
        and set(qtitles).isdisjoint(digest(comparable(p["title"]).encode()) for p in papers.values()),
        "QASPER title overlap",
    )
    prompts = {comparable(q["topic"]) for q in questions}
    require(
        len(prompts) == len(questions) and prompts.isdisjoint(comparable(q["topic"]) for q in previous),
        "Question overlap",
    )
    require(set(TOPICS).isdisjoint(q["cluster"] for q in previous), "Previous topics")
    return {
        "qasper_titles": len(qtitles),
        "previous_titles": len({comparable(p["title"]) for p in old if p.get("title")}),
        "previous_cross_paper_prompts": len(previous),
        "overlap": 0,
    }


def load():
    papers = {}
    page_blocks = {}
    for p in map(json.loads, (BASE / "papers.jsonl").read_text("utf8").splitlines()):
        pid = p["id"]
        check_article(p)
        pdf = (CACHE / (pid + ".pdf")).read_bytes()
        require(digest(pdf) == p["sha256"], pid)
        with pymupdf.open(stream=pdf, filetype="pdf") as doc:
            for no, page in enumerate(doc, 1):
                page_blocks[pid, no] = [normalize(b[4]) for b in page.get_text("blocks")]
        papers[pid] = p
    require(len({p["sha256"] for p in papers.values()}) == len(papers) == 7, "Duplicate paper")
    return papers, page_blocks


def main():
    papers, pdf = load()
    # Absence in the text layer is only one check, not a universal negative.
    units = {"domain_calibration": r"joules?|watt|energy"}
    for group, pat in units.items():
        for pid in TOPICS[group].split():
            text = " ".join(t for (paper_id, _), blocks in pdf.items() if paper_id == pid for t in blocks)
            require(not re.search(pat, text, re.IGNORECASE), f"Review missing measurement: {pid}")
    labels = (BASE / "annotations.txt").read_text("utf8").strip().split("\n\n")
    questions, locators = [], []
    seen = set()
    for n, item in enumerate(labels, 1):
        header, *rows = item.splitlines()
        group, kind, topic, rubric = header.split("|")
        qid = f"dev24-{n:02d}"
        refs = []
        for idx, raw in enumerate(rows):
            source, opening, ending, phrases, atom = raw.split("|")
            pid, locator = source.split()
            block_no = int(locator)
            b = papers[pid]["blocks"][block_no]
            text = b["text"]
            start = text.index(opening)
            stop = text.index(ending, start) + len(ending)
            quote = text[start:stop]
            answer, *aliases = phrases.split(";")
            require(pid in TOPICS[group].split(), raw)
            require(b["kind"] == "text" and b["page"] > 0, raw)
            require(12 <= len(quote) <= 700, quote)
            require(quote not in seen and quote in b["text"], quote)
            seen.add(quote)
            require(answer in quote and has(norm(quote), answer), (qid, quote, answer))
            require(any(has(norm(atom), a) for a in [answer, *aliases]), (atom, answer))
            require(atom.endswith(".") and len(BREAK.split(atom)) == 1, atom)
            blocks = pdf[pid, b["page"]]
            indexes = [i for i, t in enumerate(blocks) if quote in t]
            require(len(indexes) == 1, (qid, pid, quote, indexes))
            refs.append(
                {
                    "paper_id": pid,
                    "page": b["page"],
                    "kind": b["kind"],
                    "quote": quote,
                    "answer": answer,
                    "aliases": aliases,
                    "atom": atom,
                }
            )
            locators.append(
                {
                    "id": qid,
                    "ref": idx,
                    "paper_id": pid,
                    "page": b["page"],
                    "block": block_no,
                    "pdf_block": indexes[0],
                    "start": start,
                    "end": start + len(quote),
                    "quote_sha256": digest(quote.encode()),
                }
            )
        if kind == "unanswerable":
            require(not refs, qid)
        else:
            require(len({r["paper_id"] for r in refs}) >= 2, qid)
        questions.append(
            {
                "id": qid,
                "topic": topic,
                "cluster": group,
                "domain": group,
                "kind": kind,
                "refs": refs,
                "rubric": [rubric],
            }
        )
    require({r["paper_id"] for r in locators} == set(papers), "Orphan paper")
    require(len({q["topic"] for q in questions}) == len(questions) == 10, "Question count")
    info = {
        "papers": len(papers),
        "pages": len(pdf),
        "blocks": Counter(b["kind"] for p in papers.values() for b in p["blocks"]),
        "questions": len(questions),
        "clusters": Counter(q["cluster"] for q in questions),
        "kinds": Counter(q["kind"] for q in questions),
        "pdf_spans": len(locators),
        "parts": Counter(papers[l["paper_id"]]["blocks"][l["block"]]["part"] for l in locators),
        "isolation": separation(papers, questions),
        "build_sha256": digest(lf(BASE / "build.py")),
        "audit_sha256": digest(lf(BASE / "audit.py")),
        "sources_sha256": digest(lf(BASE / "SOURCES.md")),
        "score_sha256": digest(lf(ROOT / "general_eval/metrics.py")),
        "annotations_sha256": digest(lf(BASE / "annotations.txt")),
        "papers_sha256": digest(encode(papers.values())),
        "questions_sha256": digest(encode(questions)),
        "locator_sha256": digest(encode(locators)),
    }
    save("questions.jsonl", encode(questions))
    save("locators.jsonl", encode(locators))
    save("manifest.json", (json.dumps(info, indent=2) + "\n").encode())
    print(info)


if __name__ == "__main__":
    main()
