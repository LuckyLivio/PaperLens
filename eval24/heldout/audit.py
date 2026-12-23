"""Seal once. Verify offline by default, optionally rebuild from public sources."""

import argparse
import json
import re
import unicodedata
from collections import Counter

from eval22.heldout.audit import comparable, digest, encode, lf, lines, require
from general_eval.metrics import NEGATION, has, norm

from .sources import BASE, CACHE, GROUPS, LICENSE, ROOT, jobs

# These coordinates (PDF points, origin at the top left) come from the publisher
# text layer. Inspect the *column* as well as the number when cells repeat.
# Each tuple identifies the target, a label on its row, the first word of the
# value and, for multi-column tables, a column heading.
CELL_WORDS = {
    (10, 0): [("normal", 259, 431), ("0.5", 335, 431), ("μs", 351, 431)],
    (10, 1): [("DFD", 259, 443), ("0.2", 335, 443), ("ns", 351, 443)],
    (12, 0): [("storage", 193, 456), ("data", 290, 455), ("metadata", 330, 455)],
    (26, 0): [("Cran", 167, 349), ("22051", 229, 349), ("Project", 229, 236)],
    (26, 1): [("Pypi", 167, 588), ("437955", 229, 588), ("Project", 229, 236)],
    (36, 0): [("14B", 142, 139), ("0.720", 242, 139), ("CCI", 240, 76)],
    (36, 1): [("14B", 142, 253), ("0.618", 242, 253), ("CCI", 240, 191)],
    (43, 0): [("HOP", 162, 107), ("17", 382, 107), ("Time", 403, 94)],
    (43, 1): [("HMM", 162, 119), ("1.6", 385, 119), ("Time", 403, 94)],
    (43, 2): [("3b", 196, 704), ("7.8s", 240, 704), ("SH", 218, 687)],
}

# A lexical check complements review of the relevant passages. Absence of a
# pair of method names alone is not proof a comparison was never done.
PAIR_CHECKS = {
    5: ("pyromat", "psychrolib"),
    14: ("brighteyes", "spmimage"),
    23: ("hermes-rheo", "rheos"),
    32: ("smooth-rank", "plackett"),
    45: ("hop", "pearson divergence"),
    50: ("aerial manipulation", "falcon250"),
    54: ("instructnav", "lelan"),
}


def missing_comparisons(papers, questions):
    require({i for i, q in enumerate(questions, 1) if not q["refs"]} == set(PAIR_CHECKS), "Missing pairs")
    for p in papers.values():
        text = norm(" ".join([p["title"], *(b["text"] for b in p["blocks"])]))
        for n, pair in PAIR_CHECKS.items():
            require(
                not all(re.search(r"\b" + term.replace("-", "[- ]?") + r"\b", text) for term in pair),
                ("Review possible comparison", n, p["id"]),
            )


def check_cells(doc, number, idx, ref):
    if (number, idx) not in CELL_WORDS:
        return
    coords = CELL_WORDS[number, idx]
    words = doc[ref["page"] - 1].get_text("words")
    require(ref["answer"].split()[0] == coords[1][0], ("Table anchor", number, idx))
    for word, x, y in coords:
        require(
            any(
                norm(t) == norm(word) and abs(x0 - x) < 1 and abs(y0 - y) < 1 for x0, y0, _, _, t, *_ in words
            ),
            ("Table position", number, idx, word),
        )


def separation(papers, questions):
    old = []
    previous = []
    for split in ("dev", "test", "challenge"):
        old.extend(lines(ROOT / "general_eval" / f"{split}_papers.jsonl"))
        previous.extend(lines(ROOT / "general_eval" / f"{split}.jsonl"))
    for folder in ("eval22/heldout", "eval23/dev", "eval23/heldout", "eval24/dev"):
        old.extend(lines(ROOT / folder / "papers.jsonl"))
        previous.extend(lines(ROOT / folder / "questions.jsonl"))
    for split in ("dev", "test"):
        for item in lines(ROOT / f"agent_eval/{split}.jsonl"):
            old.extend(item["papers"])
    scholar = json.loads((ROOT / "artifacts/general_eval/scholar_sources.json").read_bytes())
    for case in scholar["cases"]:
        old.extend(case["retained"])
    for name in (
        "sources",
        "synthesis-sources",
        "quality22-sources",
        "quality23-sources",
        "quality24-sources",
    ):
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
    require(set(GROUPS).isdisjoint(q["cluster"] for q in previous), "Previous topics")
    return {
        "qasper_titles": len(qtitles),
        "previous_titles": len({comparable(p["title"]) for p in old if p.get("title")}),
        "previous_cross_paper_prompts": len(previous),
        "overlap": 0,
    }


def validate(p):
    require(p["license"] == LICENSE and p["authors"] and all(p["authors"]), p["id"])
    require(
        p["title"] and all(p[k].startswith("https://") for k in ("url", "pdf_url")),
        p["id"],
    )
    require(re.fullmatch(r"[a-f0-9]{64}", p["sha256"]), p["id"])
    expected = set(range(1, p["references_start"]))
    last = p["appendix_references"] or p["pages"]
    if p["appendix_start"]:
        expected.update(range(p["appendix_start"], last + (not p["appendix_references"])))
    if p["supplement_resume"]:
        expected.update(range(p["supplement_resume"], p["pages"] + 1))
    seen = set()
    for b in p["blocks"]:
        t, n = b["text"], b["page"]
        require(0 < len(t) <= 700 and t.strip() == t and "latexit" not in t, (p["id"], n))
        require((n, t) not in seen, "Duplicate evidence")
        seen.add((n, t))
        if b["kind"] == "abstract":
            require(n == 0 and t in p["abstract"], "Invalid abstract")
        else:
            require(
                b["kind"] == "text"
                and (
                    1 <= n <= p["references_start"]
                    or 0 < p["appendix_start"] <= n <= last
                    or 0 < p["supplement_resume"] <= n <= p["pages"]
                ),
                "Outside body or appendix",
            )
    pages = {n for n, _ in seen}
    require((0 in pages) == bool(p["abstract"]), p["id"])
    require(expected <= pages, (p["id"], "missing pages", expected - pages))
    return len(pages - {0})


def quote_bounds(text, answer, ordinal):
    """Select the complete sentence around an annotated source phrase."""
    matches = list(re.finditer(r"(?<!\w)" + re.escape(answer) + r"(?!\w|\.\d|%)", text))
    require(1 <= ordinal <= len(matches), ("anchor occurrence", answer, ordinal))
    at = matches[ordinal - 1].start()
    ends = [
        m.start()
        for m in re.finditer(r"(?<=[.!?]) (?=[A-Z0-9])", text)
        if not text[: m.start()].endswith(("Equ.", "Fig.", "Eq."))
    ]
    start = max((i + 1 for i in ends if i < at), default=0)
    stop = min((i for i in ends if i >= at + len(answer)), default=len(text))
    # Include the context of pronouns referring to a previous sentence.
    if text[start:stop].startswith(
        ("It ", "This ", "These ", "At present,", "A reader for", "We focus on", "That ")
    ):
        start = max((i + 1 for i in ends if i < start - 1), default=0)
    return at, start, stop


def annotate(papers):
    questions = []
    offsets = []
    for n, line in enumerate((BASE / "annotations.txt").read_text("utf8").splitlines(), 1):
        group, kind, topic, rubric, *targets = line.split("|")
        domain, ids = GROUPS[group]
        qid = f"held24-{n:02d}"
        require(
            topic
            and rubric
            and kind in {"numeric", "fact", "comparison", "conflict", "survey", "unanswerable"},
            qid,
        )
        require(not any(pid in topic for pid in papers), qid)
        refs = []
        for i, target in enumerate(targets):
            ref, atom = target.split("~")
            letter, num, phrases = ref.split(":", 2)
            num, _, ordinal = num.partition("@")
            pid = ids.split()["abc".index(letter)]
            block = papers[pid]["blocks"][int(num)]
            text = block["text"]
            answer, *aliases = phrases.split(";")
            require(atom and all(v.strip() == v and v for v in [answer, *aliases]), qid)
            require(all(not has(norm(topic), v) for v in [answer, *aliases]), ("Given target", qid))
            require(any(has(norm(atom), v) for v in [answer, *aliases]), ("Unscorable atom", qid))
            pos, start, end = quote_bounds(text, answer, int(ordinal or 1))
            if (n, i) in CELL_WORDS:
                start, end = 0, len(text)
            quote = text[start:end]
            require(answer in quote and has(norm(quote), answer), (qid, pid, answer))
            refs.append(
                {
                    "paper_id": pid,
                    "quote": quote,
                    "answer": answer,
                    "aliases": aliases,
                    "page": block["page"],
                    "kind": block["kind"],
                    "atom": atom,
                }
            )
            offsets.append(
                {
                    "id": qid,
                    "ref": i,
                    "paper_id": pid,
                    "page": block["page"],
                    "block": int(num),
                    "pdf_page": block["page"] or 1,
                    "part": block.get("part", "abstract"),
                    "quote_start": start,
                    "quote_end": end,
                    "start": pos,
                    "end": pos + len(answer),
                    "quote_sha256": digest(quote.encode()),
                    **({"table_words_xy": CELL_WORDS[n, i]} if (n, i) in CELL_WORDS else {}),
                }
            )
        require(
            not refs
            if kind == "unanswerable"
            else 2 <= len(refs) <= 4 and len({r["paper_id"] for r in refs}) >= 2,
            qid,
        )
        if kind == "conflict":
            require(any(NEGATION.search(norm(r["atom"])) for r in refs), ("No rebuttal", qid))
        questions.append(
            {
                "id": qid,
                "topic": topic,
                "domain": domain,
                "cluster": group,
                "kind": kind,
                "refs": refs,
                "rubric": [rubric],
            }
        )
    require(
        len(questions) == 54 and sum(bool(q["refs"]) for q in questions) == 47,
        "Scope",
    )
    require(
        set(papers) == {r["paper_id"] for q in questions for r in q["refs"]},
        "Unused paper",
    )
    return questions, offsets


def compare_pages(papers, questions):
    import pymupdf

    from .extract import normalize

    def flat(s):
        return comparable(
            "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
        )

    pages = {}
    for pid, p in papers.items():
        pdf = CACHE / (pid + ".pdf")
        require(digest(pdf.read_bytes()) == p["sha256"], pid)
        with pymupdf.open(pdf) as doc:
            pages[pid] = [p["abstract"]] + [normalize(page.get_text()) for page in doc]
            for n, q in enumerate(questions, 1):
                for idx, r in enumerate(q["refs"]):
                    if r["paper_id"] == pid:
                        check_cells(doc, n, idx, r)
    for q in questions:
        for r in q["refs"]:
            require(r["quote"] in pages[r["paper_id"]][r["page"]], (q["id"], r["paper_id"]))
            if r["kind"] == "abstract":
                # The official HTML carries TeX notation and different line
                # hyphenation. Check the same anchor on the PDF's first page.
                require(
                    flat(r["answer"]) in flat(pages[r["paper_id"]][1]),
                    q["id"],
                )


def sources(papers):
    body = [
        "# Source bibliography",
        "",
        f"Article text adapted under [CC BY 4.0]({LICENSE}). See [notices and changes](NOTICES.md).",
    ]
    for name, (_, ids) in GROUPS.items():
        body += ["", f"## {name.title()}", ""]
        for pid in ids.split():
            p = papers[pid]
            body.append(
                f"- {', '.join(p['authors'])} ({p['year']}). [{p['title']}]({p['url']}). {p['publication']}. [PDF]({p['pdf_url']})"
            )
    return ("\n".join(body) + "\n").encode()


def verify(rebuild=False):
    raw = lines(BASE / "papers.jsonl")
    papers = {p["id"]: p for p in raw}
    require(
        len(papers) == len(raw) == 33 and set(papers) == {pid for _, pid in jobs()},
        "Source pool",
    )
    questions, locators = annotate(papers)
    missing_comparisons(papers, questions)
    if rebuild:
        compare_pages(papers, questions)
    blocks = [b for p in raw for b in p["blocks"]]
    summary = {
        "separation": separation(papers, questions),
        "papers": len(raw),
        "pages": sum(p["pages"] for p in raw),
        "text_pages": sum(validate(p) for p in raw),
        "publications": Counter(p["publication"] for p in raw),
        "years": Counter(p["year"] for p in raw),
        "blocks": Counter(b.get("part", "abstract") for b in blocks),
        "body_at_least_100_chars": sum(b["kind"] == "text" and len(b["text"]) >= 100 for b in blocks),
        "questions": len(questions),
        "clusters": Counter(q["cluster"] for q in questions),
        "kinds": Counter(q["kind"] for q in questions),
        "papers_per_question": Counter(len({r["paper_id"] for r in q["refs"]}) for q in questions),
        "anchors": Counter(o["part"] for o in locators),
        "table_cell_anchors": sum("table_words_xy" in o for o in locators),
        "unique_blocks_cited": len({(o["paper_id"], o["block"]) for o in locators}),
    }
    products = {
        "questions.jsonl": encode(questions),
        "locators.jsonl": encode(locators),
        "SOURCES.md": sources(papers),
    }
    files = [
        "sources.py",
        "extract.py",
        "audit.py",
        "annotations.txt",
        "papers.jsonl",
        "joss_records.json",
        "NOTICES.md",
    ]
    summary["external_sha256"] = {
        ref: digest(lf(ROOT / ref))
        for ref in [
            "eval23/heldout/qasper_titles.sha256",
            "eval22/heldout/audit.py",
            "general_eval/metrics.py",
        ]
    }
    summary["sha256"] = {f: digest(lf(BASE / f)) for f in files} | {
        f: digest(data) for f, data in products.items()
    }
    products["manifest.json"] = (json.dumps(summary, sort_keys=True, indent=2) + "\n").encode()
    return products, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", action="store_true")
    parser.add_argument("--rebuild", action="store_true")
    opts = parser.parse_args()
    if opts.seal:
        require(
            not (BASE / "manifest.json").exists() and opts.rebuild,
            "Only seal a fresh rebuild",
        )
    if opts.rebuild:
        from .extract import build

        build()
    products, info = verify(opts.rebuild)
    for f, data in products.items():
        if opts.seal:
            with (BASE / f).open("xb") as stream:
                stream.write(data)
        require(lf(BASE / f) == data, f)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
