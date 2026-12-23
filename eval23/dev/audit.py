"""Bind hand-selected sentences to page blocks and verify every source-first development label."""

import json
import re
from collections import Counter

import pymupdf

from eval22.heldout.audit import check_article
from eval22.heldout.extract import normalize
from general_eval.metrics import has, norm

from .build import BASE, CACHE, TOPICS, digest, encode, save, title_key

BREAK = re.compile(r"(?<!e\.g\.)(?<!i\.e\.)(?<!et al\.)(?<!Fig\.)(?<=[.!?])\s+(?=[A-Z0-9(])")


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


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
    require(len({p["sha256"] for p in papers.values()}) == len(papers) == 12, "Duplicate paper")
    return papers, page_blocks


def main():
    papers, pdf = load()
    # Check only published source lists for earlier versions, never another split's labels.
    for path in ("general_eval/SOURCES.md", "eval22/heldout/SOURCES.md"):
        bibliography = (BASE.parents[1] / path).read_text("utf8")
        titles = title_key(bibliography)
        for pid, paper in papers.items():
            require(pid not in bibliography and title_key(paper["title"]) not in titles, pid)
    # Screening signals only. Missing measurements were also reviewed against the task scope.
    units = {
        "fairness": r"response time|milliseconds?|\d+\s*ms\b",
        "label_noise": r"kwh|kilowatt|energy consumption",
        "federated_optimization": r"99th percentile|milliseconds?|\d+\s*ms\b",
        "contextual_bandits": r"memory footprint|peak memory|megabytes?|\d+\s*MB\b",
    }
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
        qid = f"dev23-{n:02d}"
        refs = []
        for idx, raw in enumerate(rows):
            source, phrases, atom = raw.split("|")
            pid, locator = source.split()
            block_no, sentence_no = map(int, locator.split("."))
            b = papers[pid]["blocks"][block_no]
            quote = BREAK.split(b["text"])[sentence_no].strip()
            answer, *aliases = phrases.split(";")
            require(pid in TOPICS[group].split(), raw)
            require(b["kind"] == "text" and b["page"] > 0, raw)
            require(quote[0].isupper() and quote.endswith(".") and len(quote) <= 560, quote)
            require(quote not in seen and quote in b["text"], quote)
            seen.add(quote)
            require(answer in quote and has(norm(quote), answer), (qid, quote, answer))
            require(any(has(norm(atom), a) for a in [answer, *aliases]), (atom, answer))
            require(atom.endswith(".") and len(BREAK.split(atom)) == 1, atom)
            blocks = pdf[pid, b["page"]]
            indexes = [i for i, t in enumerate(blocks) if quote in t]
            require(len(indexes) == 1, (qid, pid, quote, indexes))
            start = b["text"].index(quote)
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
            require(len({r["paper_id"] for r in refs}) == len(refs) >= 2, qid)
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
    require(len({q["topic"] for q in questions}) == len(questions) == 16, "Question count")
    info = {
        "papers": len(papers),
        "pages": len(pdf),
        "blocks": Counter(b["kind"] for p in papers.values() for b in p["blocks"]),
        "questions": len(questions),
        "clusters": Counter(q["cluster"] for q in questions),
        "kinds": Counter(q["kind"] for q in questions),
        "exact_pdf_sentences": len(locators),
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
