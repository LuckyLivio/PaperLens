"""Validate the sealed source-first benchmark without reading system predictions."""

import argparse
import hashlib
import json
import re
from collections import Counter

from general_eval.metrics import has, norm

from .sources import BASE, GROUPS, LICENSE, ROOT, jobs


def require(condition, message):
    if not condition:
        raise ValueError(message)


def lines(path):
    return list(map(json.loads, path.read_text(encoding="utf-8").splitlines()))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def lf(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def encode(rows):
    return "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows).encode()


def comparable(title):
    return re.sub(r"\W+", "", norm(title))


def check_separation(papers, questions):
    """These are only source/annotation files. Do not load any predictions."""
    history = []
    earlier = []
    for split in ("dev", "test", "challenge"):
        history.extend(lines(ROOT / "general_eval" / f"{split}_papers.jsonl"))
        earlier.extend(lines(ROOT / "general_eval" / f"{split}.jsonl"))
    for key in ("id", "doi", "sha256", "title"):
        convert = comparable if key == "title" else str.casefold
        prior = {convert(p[key]) for p in history if p.get(key)}
        current = [convert(p[key]) for p in papers.values() if p.get(key)]
        require(len(current) == len(set(current)) and prior.isdisjoint(current), key)
    require(
        set(GROUPS).isdisjoint(q["cluster"] for q in earlier), "Prior cluster overlap"
    )
    current = {comparable(q["topic"]) for q in questions}
    require(
        len(current) == len(questions)
        and current.isdisjoint(comparable(q["topic"]) for q in earlier),
        "Repeated prompt",
    )
    return {
        "previous_papers": len(history),
        "previous_clusters": len({q["cluster"] for q in earlier}),
        "previous_prompts": len(earlier),
        "duplicate_identifiers_titles_or_pdf_hashes": 0,
    }


def check_article(p):
    key = p["id"]
    require(
        p["license"] == LICENSE and all(p["authors"]) and p["title"] and p["authors"],
        key,
    )
    require(
        p["url"].startswith("https://") and p["pdf_url"].startswith("https://"), key
    )
    require(re.fullmatch("[a-f0-9]{64}", p["sha256"]), key)
    body = set()
    for b in p["blocks"]:
        t, n = b["text"], b["page"]
        require(0 < len(t) <= 700 and t.strip() == t, (key, n, "length"))
        if b["kind"] == "abstract":
            require(n == 0 and t in p["abstract"], (key, n, "abstract"))
        else:
            require(b["kind"] == "text" and 1 <= n <= p["pages"], (key, n, "locator"))
            require(
                n <= p["references_start"] or 0 < p["appendix_start"] <= n,
                (key, n, "references"),
            )
            require(
                not re.match(r"^references\b", t, re.IGNORECASE),
                (key, n, "bibliography"),
            )
            body.add(n)
    require(
        bool(p["abstract"]) == any(b["kind"] == "abstract" for b in p["blocks"]), key
    )
    expected = set(range(1, p["references_start"]))
    if p["appendix_start"]:
        expected.update(range(p["appendix_start"], p["pages"] + 1))
    require(
        body and not expected - body,
        (key, "unrepresented article pages", sorted(expected - body)),
    )
    return len(body)


def annotate(papers):
    questions, offsets = [], []
    for n, line in enumerate(
        (BASE / "annotations.txt").read_text(encoding="utf-8").splitlines(), 1
    ):
        group, kind, topic, criterion, *targets = line.split("|")
        domain, ids = GROUPS[group]
        qid = f"heldout-{n:02d}"
        require(
            topic
            and criterion
            and kind
            in {"survey", "fact", "numeric", "comparison", "conflict", "unanswerable"},
            qid,
        )
        require(
            not re.search(r"\b(?:heldout-|test-|dev-|10\.21105/|10\.18653/)", topic),
            qid,
        )
        refs = []
        for refidx, raw in enumerate(targets):
            letter, idx, phrases = raw.split(":", 2)
            pid = ids.split()["abc".index(letter)]
            block = papers[pid]["blocks"][int(idx)]
            text = block["text"]
            # Permit an annotated prefix so adjacent diagram labels can stay in
            # the source block but outside the evidence span.
            if "~" in phrases:
                phrases, stop = phrases.rsplit("~", 1)
                require(0 < int(stop) < len(text) and text[int(stop) - 1] == ".", qid)
                text = text[: int(stop)]
            answer, *aliases = phrases.split(";")
            require(answer in text and has(norm(text), answer), (qid, pid, idx, answer))
            require(all(v.strip() == v and v for v in [answer, *aliases]), qid)
            refs.append(
                {
                    "paper_id": pid,
                    "quote": text,
                    "answer": answer,
                    "aliases": aliases,
                    "page": block["page"],
                    "kind": block["kind"],
                }
            )
            start = text.index(answer)
            offsets.append(
                {
                    "id": qid,
                    "ref": refidx,
                    "paper_id": pid,
                    "page": block["page"],
                    "block": int(idx),
                    "part": block.get("part", "abstract"),
                    "start": start,
                    "end": start + len(answer),
                    "quote_end": len(text),
                    "quote_sha256": digest(text.encode()),
                }
            )
        require(
            not refs
            if kind == "unanswerable"
            else len({r["paper_id"] for r in refs}) >= 2,
            qid,
        )
        questions.append(
            {
                "id": qid,
                "topic": topic,
                "domain": domain,
                "cluster": group,
                "kind": kind,
                "refs": refs,
                "rubric": [criterion],
            }
        )
    require(
        {r["paper_id"] for q in questions for r in q["refs"]} == set(papers),
        "Orphan articles",
    )
    require(
        len(questions) == 73 and sum(not q["refs"] for q in questions) == 10, "Scope"
    )
    return questions, offsets


def bibliography(papers):
    rows = [
        "# Sources and attribution",
        "",
        f"All article texts were excerpted, normalized and split into blocks under [CC BY 4.0]({LICENSE}).",
        "The respective authors or publishers retain copyright. ACL materials are copyright of the Association for Computational Linguistics.",
        "JOSS code excerpts are covered by the [separate MIT notice](NOTICES.md).",
    ]
    for group, (_, ids) in GROUPS.items():
        rows.extend(["", f"## {group.replace('_', ' ').title()}", ""])
        for pid in ids.split():
            p = papers[pid]
            rows.append(
                f"- {', '.join(p['authors'])} ({p['year']}). [{p['title']}]({p['url']}). {p['publication']}. [PDF]({p['pdf_url']})"
            )
    return ("\n".join(rows) + "\n").encode()


def verify():
    raw = lines(BASE / "papers.jsonl")
    papers = {p["id"]: p for p in raw}
    require(
        len(papers) == len(raw) == 48 and set(papers) == {pid for _, pid in jobs()},
        "Source pool",
    )
    represented = sum(check_article(p) for p in papers.values())
    questions, offsets = annotate(papers)
    blocks = [b for p in raw for b in p["blocks"]]
    require(len(blocks) <= 5000, "Block budget")
    info = {
        "separation": check_separation(papers, questions),
        "papers": len(raw),
        "pages": sum(p["pages"] for p in raw),
        "represented_text_pages": represented,
        "years": Counter(p["year"] for p in raw),
        "publications": Counter(p["publication"] for p in raw),
        "blocks": Counter(b.get("part", "abstract") for b in blocks),
        "body_length_100_to_700": sum(
            b["kind"] == "text" and 100 <= len(b["text"]) <= 700 for b in blocks
        ),
        "total_questions": len(questions),
        "domains": Counter(q["domain"] for q in questions),
        "clusters": Counter(q["cluster"] for q in questions),
        "kinds": Counter(q["kind"] for q in questions),
        "reference_article_counts": Counter(
            len({r["paper_id"] for r in q["refs"]}) for q in questions
        ),
        "reference_facts": Counter(x["part"] for x in offsets),
        "distinct_reference_blocks": len(
            {(x["paper_id"], x["block"]) for x in offsets}
        ),
        "sha256": {},
    }
    products = {
        "questions.jsonl": encode(questions),
        "locators.jsonl": encode(offsets),
        "SOURCES.md": bibliography(papers),
    }
    inputs = [
        "papers.jsonl",
        "annotations.txt",
        "joss_records.json",
        "sources.py",
        "extract.py",
        "audit.py",
    ]
    info["sha256"].update({k: digest(lf(BASE / k)) for k in inputs})
    info["sha256"].update({k: digest(v) for k, v in products.items()})
    products["manifest.json"] = (
        json.dumps(info, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode()
    return products, info


def compare_with_sources(questions):
    """Cross-check each complete quote against unsegmented source-page text."""
    import pymupdf

    from .extract import normalize
    from .sources import CACHE

    pages = {}
    for p in lines(BASE / "papers.jsonl"):
        pdf = CACHE / (p["id"] + ".pdf")
        require(digest(pdf.read_bytes()) == p["sha256"], p["id"])
        with pymupdf.open(pdf) as doc:
            pages[p["id"]] = [normalize(p["abstract"])] + [
                normalize(page.get_text()) for page in doc
            ]
    for q in questions:
        for ref in q["refs"]:
            require(
                ref["quote"] in pages[ref["paper_id"]][ref["page"]],
                (q["id"], ref["paper_id"], ref["page"]),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seal",
        action="store_true",
        help="Initial build only. Will not replace an existing seal.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Recheck all local or publisher PDFs and text blocks",
    )
    opts = parser.parse_args()
    if opts.rebuild:
        from .extract import build

        build()
    products, info = verify()
    if opts.rebuild:
        compare_with_sources(map(json.loads, products["questions.jsonl"].splitlines()))
    if opts.seal:
        require(not (BASE / "manifest.json").exists(), "Already sealed")
        for key, data in products.items():
            (BASE / key).write_bytes(data)
    for key, data in products.items():
        require(lf(BASE / key) == data, "Mismatched sealed file " + key)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
