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
# The value may include a standard deviation joined by ± in the PDF.
# Retain the raw PDF token, even where the benchmark asks for the mean only.
CELL_WORDS = {
    (29, 0): [("Random", 61, 614), ("0.86", 246, 614), ("mean", 263, 606)],
    (29, 1): [("All", 77, 374), ("66.2", 241, 373), ("Out-of-domain", 221, 333)],
    (35, 0): [("Shape-guided", 70, 325), ("2.05", 160, 325), ("Inference", 146, 276), ("Time", 154, 288)],
    (35, 1): [("Shape-guided", 70, 325), ("13.5%", 290, 325), ("Memory", 274, 276), ("Usage", 279, 288)],
    (35, 2): [("Ours", 159, 107), ("86.23", 431, 107), ("764", 438, 95)],
    (41, 0): [("ManiFeSt", 108, 221), ("1.29", 241, 221), ("Gisette", 237, 103)],
    (41, 1): [("ManiFeSt", 108, 232), ("1.16", 240, 232), ("Gisette", 237, 103), ("ReliefF", 155, 232)],
    (41, 2): [("Ours", 161, 108), ("0.950", 297, 108), ("20", 302, 93)],
    (41, 3): [("Ablation", 154, 118), ("0.819", 297, 118), ("20", 302, 93)],
    (47, 0): [("Raw", 62, 225), ("1.5211±0.0048", 140, 225), ("Welfare", 162, 211), ("General", 124, 202)],
    (47, 1): [
        ("Raw", 62, 225),
        ("1.8226±0.0033", 250, 225),
        ("Welfare", 272, 211),
        ("Cooperation", 228, 202),
    ],
    (47, 2): [("lr", 114, 235), ("0.02", 246, 235), ("Value", 239, 211), ("Follower", 114, 194)],
    (47, 3): [("lr", 114, 305), ("0.156", 241, 305), ("Value", 239, 281), ("Leader", 114, 264)],
    (50, 0): [
        ("✓", 108, 687),
        ("79.15±0.39", 401, 689),
        ("R/S", 420, 615),
        ("✓", 205, 687),
        ("✓", 288, 687),
        ("✓", 357, 687),
    ],
    (50, 1): [
        ("✓", 108, 687),
        ("85.92±1.16", 470, 689),
        ("S/R", 489, 615),
        ("✓", 205, 687),
        ("✓", 288, 687),
        ("✓", 357, 687),
    ],
    (50, 2): [("off-the-shelf", 318, 85), ("78.45", 523, 85), ("FixMatch", 507, 73)],
    (50, 3): [("+A&G", 318, 121), ("82.73", 523, 121), ("FixMatch", 507, 73)],
    (54, 0): [("Accuracy", 200, 268), ("72.84", 347, 268), ("2", 367, 251)],
    (54, 1): [("Training", 184, 280), ("7583", 348, 280), ("2", 367, 251), ("Time", 220, 280)],
    (54, 2): [("Learning", 246, 507), ("0.0005", 394, 507), ("VALUE", 387, 277), ("rate", 285, 507)],
    (57, 0): [("PaMaL(ours)", 308, 316), ("70.35", 369, 316), ("mIoU", 365, 154)],
    (57, 1): [("PaMaL(ours)", 308, 316), ("0.0141", 464, 316), ("Abs", 458, 154)],
    (57, 2): [("IGBv2", 61, 219), ("41.66", 191, 219), ("mIoU↑Pix", 188, 129)],
    (57, 3): [("IGBv2", 61, 219), ("0.5392", 265, 219), ("Abs", 261, 130)],
    (64, 0): [("MERU", 370, 300), ("26.5", 520, 300), ("64", 524, 276), ("text→image", 315, 298)],
    (64, 1): [("MERU", 370, 325), ("34.2", 520, 325), ("64", 524, 276), ("image→text", 315, 322)],
    (64, 2): [("WLHN", 151, 191), ("77.29", 225, 191), ("Cornell", 233, 110)],
    (64, 3): [("WLHN", 151, 191), ("75.41", 275, 191), ("Texas", 285, 110)],
}

# Adjacent headings, captions and data blocks. For auditing only, not part
# of the evidence available to a ranked candidate or a prompt.
TABLE_BLOCKS = {
    (29, 77): (1, [77, 78]),
    (29, 85): (5, [85]),
    (35, 77): (3, [76, 77]),
    (35, 127): (7, [127]),
    (41, 93): (1, [92, 93]),
    (41, 140): (3, [140]),
    (47, 217): (2, [216, 217, 218, 219]),
    (47, 214): (4, [214]),
    (47, 215): (4, [214, 215]),
    (50, 118): (6, [118]),
    (50, 81): (2, [81, 82]),
    (54, 87): (6, [87]),
    (54, 154): (3, [154]),
    (57, 86): (1, [85, 86]),
    (57, 73): (1, [71, 72, 73]),
    (64, 69): (3, [69, 70]),
    (64, 82): (2, [81, 82]),
}

PAIR_CHECKS = {
    5: ("qualpal", "colorspace"),
    14: ("pose2sim", "sports2d"),
    19: ("hexatomic", "lexedata"),
    28: ("jobflow", "cylc"),
    33: ("dgsr-mcts", "nsrwh"),
    38: ("puad", "mvtec"),
    43: ("manifest", "dynamic-feature-selection"),
    52: ("fix-a-step", "bidirectional-adaptation"),
    61: ("igbv2", "pamal"),
}


def missing_comparisons(papers, questions):
    require({i for i, q in enumerate(questions, 1) if not q["refs"]} == set(PAIR_CHECKS), "Missing pairs")
    # These articles contain both names. Qualpal has a CLI option called
    # colorspace, and Sports2D cites Pose2Sim as an example of a 3D method.
    # The absent experiment, not mere co-mention, determines the label.
    mentions = {
        (5, "joss-08936"): ("-i colorspace", r"legend|participants?|timed|mistakes?|reading trial"),
        (14, "joss-06849"): ("such as pose2sim", r"soccer|football|fps|frames per second"),
    }
    observed = set()
    concepts = {n: set() for n in PAIR_CHECKS}
    for p in papers.values():
        text = norm(" ".join([p["title"], *(b["text"] for b in p["blocks"])]))
        for n, pair in PAIR_CHECKS.items():
            found = {term for term in pair if re.search(r"\b" + term.replace("-", "[- ]?") + r"\b", text)}
            concepts[n].update(found)
            if len(found) == 2:
                key = (n, p["id"])
                require(key in mentions, ("Review possible comparison", key))
                phrase, missing = mentions[key]
                require(phrase in text and not re.search(missing, text), ("Review scope", key))
                observed.add(key)
    require(
        observed == set(mentions) and all(len(terms) == 2 for terms in concepts.values()),
        "Unexpected negative comparison scope",
    )


def check_cells(doc, number, idx, ref, page_text, anchor):
    if (number, idx) not in CELL_WORDS:
        return
    coords = CELL_WORDS[number, idx]
    words = doc[ref["page"] - 1].get_text("words")
    require(ref["answer"] == coords[1][0].split("±")[0], ("Table anchor", number, idx))
    require(
        abs(coords[0][2] - coords[1][2]) <= 3 and coords[2][2] < coords[1][2], ("Row or header", number, idx)
    )
    # When the same number occurs several times, match the selected
    # occurrence in the normalized span to the same physical table entry.
    before = page_text[: page_text.index(ref["quote"]) + anchor]
    ordinal = len(re.findall(r"(?<![\d.])" + re.escape(ref["answer"]) + r"(?![\d.])", before))
    candidates = [(x, y) for x, y, _, _, t, *_ in words if t.split("±")[0] == ref["answer"]]
    require(ordinal < len(candidates), ("Missing table occurrence", number, idx))
    x0, y0 = candidates[ordinal]
    require(
        abs(x0 - coords[1][1]) < 1 and abs(y0 - coords[1][2]) < 1, ("Table occurrence mismatch", number, idx)
    )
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
    for folder in (
        "eval22/heldout",
        "eval23/dev",
        "eval23/heldout",
        "eval24/dev",
        "eval24/heldout",
        "eval25/dev",
    ):
        old.extend(lines(ROOT / folder / "papers.jsonl"))
        previous.extend(lines(ROOT / folder / "questions.jsonl"))
    for split in ("dev", "test"):
        for item in lines(ROOT / f"agent_eval/{split}.jsonl"):
            old.extend(item["papers"])
            previous.append(item)
    scholar = json.loads((ROOT / "artifacts/general_eval/scholar_sources.json").read_bytes())
    for case in scholar["cases"]:
        old.extend(case["retained"])
    for name in (
        "sources",
        "synthesis-sources",
        "quality22-sources",
        "quality23-sources",
        "quality24-sources",
        "quality25-sources",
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
    require(set(GROUPS).isdisjoint(q.get("cluster") for q in previous), "Previous topics")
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


def quote_bounds(text, answer, ordinal, key):
    """Select the complete sentence around an annotated source phrase."""
    matches = list(re.finditer(r"(?<!\w)" + re.escape(answer) + r"(?!\w|\.\d|%)", text))
    require(1 <= ordinal <= len(matches), ("anchor occurrence", answer, ordinal))
    at = matches[ordinal - 1].start()
    ends = [
        m.start()
        for m in re.finditer(r"(?<=[.!?]) (?=[A-Z0-9])", text)
        if not text[: m.start()].endswith(("Equ.", "Fig.", "Eq.", "sect.", "Eqn.", "App."))
    ]
    start = max((i + 1 for i in ends if i < at), default=0)
    stop = min((i for i in ends if i >= at + len(answer)), default=len(text))
    # Include the context of pronouns referring to a previous sentence.
    if text[start:stop].startswith(
        ("It ", "This ", "These ", "At present,", "A reader for", "We focus on", "That ", "Such a result")
    ):
        start = max((i + 1 for i in ends if i < start - 1), default=0)
    if key in {(34, 3), (45, 3), (53, 0), (48, 3), (49, 1), (39, 0)}:
        # The qualification, direction or variant name is in the next sentence.
        stop = min((i for i in ends if i > stop), default=len(text))
    if key == (62, 2):
        start = text.index("The WL algorithm iteratively")
    return at, start, stop


def annotate(papers):
    questions = []
    offsets = []
    for n, line in enumerate((BASE / "annotations.txt").read_text("utf8").splitlines(), 1):
        group, kind, topic, rubric, *targets = line.split("|")
        domain, ids = GROUPS[group]
        qid = f"held25-{n:02d}"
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
            pos, start, end = quote_bounds(text, answer, int(ordinal or 1), (n, i))
            table = {}
            if (n, i) in CELL_WORDS:
                start, end = 0, len(text)
                table_no, context = TABLE_BLOCKS[n, int(num)]
                nearby = [papers[pid]["blocks"][k] for k in context]
                require(
                    all(z["page"] == block["page"] for z in nearby) and int(num) in context,
                    ("Table context", n, i),
                )
                require(any(f"Table {table_no}" in z["text"] for z in nearby), ("Table caption", n, i))
                table = {"table": table_no, "context_blocks": context, "table_words_xy": CELL_WORDS[n, i]}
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
                    **table,
                }
            )
        require(
            not refs
            if kind == "unanswerable"
            else 2 <= len(refs) <= 4 and len({r["paper_id"] for r in refs}) >= 2,
            qid,
        )
        if kind == "survey":
            require(len(refs) == 4, ("Survey scope", qid))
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
        len(questions) == 65 and sum(bool(q["refs"]) for q in questions) == 56,
        "Scope",
    )
    require(
        set(papers) == {r["paper_id"] for q in questions for r in q["refs"]},
        "Unused paper",
    )
    require(sum("table_words_xy" in o for o in offsets) == len(CELL_WORDS), "Missing table coordinates")
    return questions, offsets


def compare_pages(papers, questions, locators):
    import pymupdf

    from .extract import normalize

    def flat(s):
        return comparable(
            "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
        )

    starts = {(o["id"], o["ref"]): o["start"] for o in locators}
    pages = {}
    for pid, p in papers.items():
        pdf = CACHE / (pid + ".pdf")
        require(digest(pdf.read_bytes()) == p["sha256"], pid)
        with pymupdf.open(pdf) as doc:
            pages[pid] = [p["abstract"]] + [normalize(page.get_text()) for page in doc]
            for n, q in enumerate(questions, 1):
                for idx, r in enumerate(q["refs"]):
                    if r["paper_id"] == pid:
                        check_cells(doc, n, idx, r, pages[pid][r["page"]], starts[q["id"], idx])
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
        len(papers) == len(raw) == 34 and set(papers) == {pid for _, pid in jobs()},
        "Source pool",
    )
    questions, locators = annotate(papers)
    missing_comparisons(papers, questions)
    if rebuild:
        compare_pages(papers, questions, locators)
    blocks = [b for p in raw for b in p["blocks"]]
    summary = {
        "separation": separation(papers, questions),
        "papers": len(raw),
        "pages": sum(p["pages"] for p in raw),
        "max_pages": max(p["pages"] for p in raw),
        "at_least_20_pages": sum(p["pages"] >= 20 for p in raw),
        "text_pages": sum(validate(p) for p in raw),
        "publications": Counter(p["publication"] for p in raw),
        "years": Counter(p["year"] for p in raw),
        "blocks": Counter(b.get("part", "abstract") for b in blocks),
        "body_at_least_100_chars": sum(b["kind"] == "text" and len(b["text"]) >= 100 for b in blocks),
        "questions": len(questions),
        "clusters": Counter(q["cluster"] for q in questions),
        "kinds": Counter(q["kind"] for q in questions),
        "targets_per_question": Counter(len(q["refs"]) for q in questions),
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
        "verify_oracle.py",
        "extract.py",
        "audit.py",
        "annotations.txt",
        "papers.jsonl",
        "joss_records.json",
        "NOTICES.md",
        "README.md",
    ]
    summary["external_sha256"] = {
        ref: digest(lf(ROOT / ref))
        for ref in [
            "eval23/heldout/qasper_titles.sha256",
            "eval22/heldout/audit.py",
            "general_eval/metrics.py",
            "eval22/sealed.py",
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
