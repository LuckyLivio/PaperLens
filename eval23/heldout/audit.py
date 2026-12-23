"""Seal once. Verify offline by default, optionally rebuild from public sources."""

import argparse
import io
import json
import re
import tarfile
from collections import Counter

from eval22.heldout.audit import comparable, digest, encode, lf, lines, require
from general_eval.metrics import has, norm

from .sources import BASE, CACHE, GROUPS, LICENSE, ROOT, jobs, read


def qasper():
    """Check the official 0.3 release hashes, accessing only the title field."""
    manifest = json.loads((ROOT / "artifacts/qasper_source.json").read_bytes())
    titles = {}
    for filename, expected in manifest["sha256"].items():
        if not filename.endswith(".tgz"):
            continue
        data = read(
            filename, "https://qasper-dataset.s3.us-west-2.amazonaws.com/" + filename
        )
        require(digest(data) == expected, filename)
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            for item in tar:
                name = item.name.split("/")[-1]
                if name in manifest["sha256"] and name.endswith(".json"):
                    body = tar.extractfile(item).read()
                    require(digest(body) == manifest["sha256"][name], name)
                    titles.update(
                        {key: p["title"] for key, p in json.loads(body).items()}
                    )
    require(len(titles) == 1585, "QASPER snapshot")
    return sorted(digest(comparable(t).encode()) for t in titles.values())


def separation(papers, questions, rebuild):
    old = []
    previous = []
    for split in ("dev", "test", "challenge"):
        old.extend(lines(ROOT / "general_eval" / f"{split}_papers.jsonl"))
        previous.extend(lines(ROOT / "general_eval" / f"{split}.jsonl"))
    for folder in ("eval22/heldout", "eval23/dev"):
        old.extend(lines(ROOT / folder / "papers.jsonl"))
        previous.extend(lines(ROOT / folder / "questions.jsonl"))
    for split in ("dev", "test"):
        for item in lines(ROOT / f"agent_eval/{split}.jsonl"):
            old.extend(item["papers"])
    scholar = json.loads(
        (ROOT / "artifacts/general_eval/scholar_sources.json").read_bytes()
    )
    for case in scholar["cases"]:
        old.extend(case["retained"])
    for key in ("id", "title", "doi", "sha256"):
        convert = comparable if key == "title" else str.casefold
        now = [convert(p[key]) for p in papers.values() if p.get(key)]
        require(len(now) == len(set(now)), key)
        require(
            set(now).isdisjoint(convert(p[key]) for p in old if p.get(key)),
            ("duplicate", key),
        )
    qtitles = (BASE / "qasper_titles.sha256").read_text().splitlines()
    require(
        len(qtitles) == 1585
        and set(qtitles).isdisjoint(
            digest(comparable(p["title"]).encode()) for p in papers.values()
        ),
        "QASPER title overlap",
    )
    if rebuild:
        require(qtitles == qasper(), "QASPER title hashes")
    prompts = {comparable(q["topic"]) for q in questions}
    require(
        len(prompts) == len(questions)
        and prompts.isdisjoint(comparable(q["topic"]) for q in previous),
        "Question overlap",
    )
    require(set(GROUPS).isdisjoint(q["cluster"] for q in previous), "Previous topics")
    return {
        "qasper_titles": len(qtitles),
        "previous_titles": len({comparable(p["title"]) for p in old}),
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
        expected.update(
            range(p["appendix_start"], last + (not p["appendix_references"]))
        )
    seen = set()
    for b in p["blocks"]:
        t, n = b["text"], b["page"]
        require(
            0 < len(t) <= 700 and t.strip() == t and "latexit" not in t, (p["id"], n)
        )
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
                ),
                "Outside body or appendix",
            )
    pages = {n for n, _ in seen}
    require((0 in pages) == bool(p["abstract"]), p["id"])
    require(expected <= pages, (p["id"], "missing pages", expected - pages))
    return len(pages - {0})


def quote_bounds(text, answer):
    """Select the complete sentence around an annotated source phrase."""
    at = text.index(answer)
    ends = [
        m.start()
        for m in re.finditer(r"(?<=[.!?]) (?=[A-Z0-9])", text)
        if not text[: m.start()].endswith(("Equ.", "Fig.", "Eq."))
    ]
    start = max((i + 1 for i in ends if i < at), default=0)
    stop = min((i for i in ends if i >= at + len(answer)), default=len(text))
    if text.startswith("This aliasing ", stop + 1):
        stop = min((i for i in ends if i > stop), default=len(text))
    if text[start:stop].startswith(
        ("It ", "This ", "These ", "The task ", "For example,", "We then ")
    ):
        start = max((i + 1 for i in ends if i < start - 1), default=0)
    if "backbone of the simulation" in text[start:stop]:
        stop = len(text)
    return at, start, stop


def annotate(papers):
    questions = []
    offsets = []
    assertions = {}
    for entry in (BASE / "atoms.txt").read_text("utf8").splitlines():
        number, *facts = entry.split("|")
        require(int(number) not in assertions, "Repeated annotation")
        assertions[int(number)] = facts
    for n, line in enumerate(
        (BASE / "annotations.txt").read_text("utf8").splitlines(), 1
    ):
        group, kind, topic, rubric, *targets = line.split("|")
        domain, ids = GROUPS[group]
        qid = f"held23-{n:02d}"
        require(
            topic
            and rubric
            and kind
            in {"numeric", "fact", "comparison", "conflict", "survey", "unanswerable"},
            qid,
        )
        require(not any(pid in topic for pid in papers), qid)
        refs = []
        for i, (ref, atom) in enumerate(
            zip(targets, assertions.pop(n, []), strict=True)
        ):
            letter, num, phrases = ref.split(":", 2)
            pid = ids.split()["abc".index(letter)]
            block = papers[pid]["blocks"][int(num)]
            text = block["text"]
            answer, *aliases = phrases.split(";")
            require(atom and all(v.strip() == v and v for v in [answer, *aliases]), qid)
            pos, start, end = quote_bounds(text, answer)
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
                }
            )
        require(
            not refs
            if kind == "unanswerable"
            else 2 <= len(refs) <= 4 and len({r["paper_id"] for r in refs}) >= 2,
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
                "rubric": [rubric],
            }
        )
    require(
        not assertions
        and len(questions) == 60
        and sum(bool(q["refs"]) for q in questions) == 52,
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

    pages = {}
    for pid, p in papers.items():
        pdf = CACHE / (pid + ".pdf")
        require(digest(pdf.read_bytes()) == p["sha256"], pid)
        with pymupdf.open(pdf) as doc:
            pages[pid] = [p["abstract"]] + [normalize(page.get_text()) for page in doc]
    for q in questions:
        for r in q["refs"]:
            require(
                r["quote"] in pages[r["paper_id"]][r["page"]], (q["id"], r["paper_id"])
            )
            if r["kind"] == "abstract":
                # The official HTML carries TeX notation and different line
                # hyphenation. Check the same anchor on the PDF's first page.
                require(
                    comparable(r["answer"]) in comparable(pages[r["paper_id"]][1]),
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
        len(papers) == len(raw) == 38 and set(papers) == {pid for _, pid in jobs()},
        "Source pool",
    )
    questions, locators = annotate(papers)
    if rebuild:
        compare_pages(papers, questions)
    blocks = [b for p in raw for b in p["blocks"]]
    summary = {
        "separation": separation(papers, questions, rebuild),
        "papers": len(raw),
        "pages": sum(p["pages"] for p in raw),
        "text_pages": sum(validate(p) for p in raw),
        "publications": Counter(p["publication"] for p in raw),
        "years": Counter(p["year"] for p in raw),
        "blocks": Counter(b.get("part", "abstract") for b in blocks),
        "body_at_least_100_chars": sum(
            b["kind"] == "text" and len(b["text"]) >= 100 for b in blocks
        ),
        "questions": len(questions),
        "clusters": Counter(q["cluster"] for q in questions),
        "kinds": Counter(q["kind"] for q in questions),
        "papers_per_question": Counter(
            len({r["paper_id"] for r in q["refs"]}) for q in questions
        ),
        "anchors": Counter(o["part"] for o in locators),
        "unique_blocks_cited": len({(o["paper_id"], o["block"]) for o in locators}),
    }
    products = {
        "questions.jsonl": encode(questions),
        "locators.jsonl": encode(locators),
        "SOURCES.md": sources(papers),
    }
    files = ["sources.py", "extract.py", "audit.py", "annotations.txt", "atoms.txt", "papers.jsonl", "joss_records.json", "qasper_titles.sha256", "NOTICES.md"]
    summary["sha256"] = {f: digest(lf(BASE / f)) for f in files} | {
        f: digest(data) for f, data in products.items()
    }
    products["manifest.json"] = (
        json.dumps(summary, sort_keys=True, indent=2) + "\n"
    ).encode()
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
