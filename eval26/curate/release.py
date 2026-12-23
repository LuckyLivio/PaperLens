"""Compile the source-first annotations. Publication is local, exclusive and one-time."""

import argparse
import sys
from collections import Counter, defaultdict

import bs4
import pymupdf

from . import controls, separation
from .annotation import compile_notes
from .extract import parse
from .prepare import store_pool
from .sources import (
    BASE,
    CACHE,
    GROUPS,
    HELD,
    LICENSE,
    PIDS,
    ROOT,
    json_bytes,
    records,
    require,
    sha,
)

DATA = (
    "inputs.jsonl",
    "prompts.jsonl",
    "papers.jsonl",
    "questions.jsonl",
    "locators.jsonl",
    "legacy_stress.jsonl",
    "annotations.txt",
    "SOURCES.md",
)
POLICY = ("README.md", "NOTICES.md", "SCHEMA.md", "STRESS.md")
SCRIPTS = (
    "annotation.py",
    "audit.py",
    "controls.py",
    "extract.py",
    "prepare.py",
    "release.py",
    "separation.py",
    "sources.py",
)
DEV_FILES = (
    "eval26/dev/papers.jsonl",
    "eval26/dev/prompts.jsonl",
    "artifacts/qasper_source.json",
    "eval23/heldout/qasper_titles.sha256",
    "general_eval/metrics.py",
)


def bibliography(entries):
    out = [
        "# Public articles",
        "",
        (
            "All article excerpts are adapted from the sources below under "
            f"[CC BY 4.0]({LICENSE}). See [notices and changes](NOTICES.md)."
        ),
        "The [input index](inputs.jsonl) pins every PDF by SHA-256.",
        "",
    ]
    for n, e in enumerate(entries, 1):
        doi = f" · [DOI](https://doi.org/{e['doi']})" if e["doi"] else ""
        out.extend(
            [
                f"## {n}. [{e['title']}]({e['url']})",
                "",
                ", ".join(e["authors"]) + f" ({e['year']}). {e['publication']}.",
                "",
                (
                    f"[Publisher PDF]({e['pdf_url']}){doi} · {e['pages']} pages · "
                    f"[License]({e['license']})"
                ),
                "",
            ]
        )
    return "\n".join(out).encode("utf-8")


def excerpts(sources, locators):
    """Drop all uncited blocks from the versioned audit index. Retain full offsets."""
    wanted = defaultdict(set)
    for l in locators:
        wanted[l["paper_id"]].update(l.get("context_blocks", [l["block"]]))
    require(set(wanted) == set(PIDS), "Every study must be used")
    selected = []
    remap = {}
    for pid in PIDS:
        p = sources[pid][0]
        blocks = []
        for i in sorted(wanted[pid]):
            remap[pid, i] = len(blocks)
            blocks.append(p["blocks"][i] | {"source_block": i})
        selected.append(p | {"blocks": blocks})
    mapped = []
    for l in locators:
        pid = l["paper_id"]
        dst = l | {"source_block": l["block"], "block": remap[pid, l["block"]]}
        if "context_blocks" in l:
            dst["source_context_blocks"] = l["context_blocks"]
            dst["context_blocks"] = [remap[pid, i] for i in l["context_blocks"]]
        mapped.append(dst)
    return selected, mapped


def prompt(q):
    return {k: q[k] for k in ("id", "topic", "paper_ids")}


def meta(p):
    return {k: v for k, v in p.items() if k != "blocks"}


def bundle(sources, notes):
    questions, locations = compile_notes(notes, sources)
    papers, locs = excerpts(sources, locations)
    inputs = [meta(p) for p in papers]
    raw = {
        "annotations.txt": notes.encode("utf8"),
        "inputs.jsonl": records(inputs),
        "prompts.jsonl": records(map(prompt, questions)),
        "papers.jsonl": records(papers),
        "questions.jsonl": records(questions),
        "locators.jsonl": records(locs),
        "SOURCES.md": bibliography(inputs),
    }
    return raw, (questions, papers, locs)


def summary(questions, papers, locs):
    return {
        "format": "paperlens-qa-2.6.0",
        "language": "en",
        "papers": len(papers),
        "paper_groups": len({tuple(q["paper_ids"]) for q in questions}),
        "clusters": len({q["cluster"] for q in questions}),
        "papers_per_question": sorted({len(q["paper_ids"]) for q in questions}),
        "years": dict(Counter(str(p["year"]) for p in papers)),
        "publications": dict(Counter(p["publication"] for p in papers)),
        "pages": sum(p["pages"] for p in papers),
        "blocks": sum(len(p["blocks"]) for p in papers),
        "unique_blocks_cited": len({(l["paper_id"], l["block"]) for l in locs}),
        "questions": len(questions),
        "answerable": sum(bool(q["refs"]) for q in questions),
        "kinds": dict(Counter(q["kind"] for q in questions)),
        "skills": dict(Counter(s for q in questions for s in q["skills"])),
        "targets_per_question": dict(Counter(str(len(q["refs"])) for q in questions)),
        "anchors": len(locs),
        "table_cell_anchors": sum("table" in l for l in locs),
        "distinct_tables": len(
            {(l["paper_id"], l["table"]) for l in locs if "table" in l}
        ),
        "computations": sum(len(q["calculations"]) for q in questions),
        "operators": dict(
            Counter(c["op"] for q in questions for c in q["calculations"])
        ),
        "cross_table_numeric": sum(
            q["kind"] == "numeric" and "cross_table" in q["skills"] for q in questions
        ),
        "cross_paper_numeric": sum(
            q["kind"] == "numeric" and "single" not in q["skills"] for q in questions
        ),
        "multihop_comparison": sum(
            q["kind"] == "comparison" and "multihop" in q["skills"] for q in questions
        ),
        "by_kind_references": dict(
            Counter(q["kind"] for q in questions for _ in q["refs"])
        ),
    }


def external_sources():
    # Some untouched historical files use CRLF in the working tree and LF in
    # Git. Canonicalize only these text dependencies, never PDF or release bytes.
    return {k: sha((ROOT / k).read_bytes().replace(b"\r\n", b"\n")) for k in DEV_FILES}


def scripts():
    return {name: sha((BASE / name).read_bytes()) for name in SCRIPTS}


def build(sources, notes):
    raw, (questions, papers, locs) = bundle(sources, notes)
    full = [sources[pid][0] for pid in PIDS]
    r = summary(questions, papers, locs)
    require(
        r["papers"] >= 50
        and r["clusters"] >= 15
        and r["questions"] >= 100
        and r["anchors"] >= 300,
        "Insufficient benchmark coverage",
    )
    stress = []
    r["controls"] = controls.check(
        questions, papers, locs, inspect_cells=True, bindings=stress
    )
    raw["legacy_stress.jsonl"] = records(stress)
    r["sha256"] = {k: sha(v) for k, v in raw.items()} | {
        k: sha((HELD / k).read_bytes()) for k in POLICY
    }
    r["scripts_sha256"] = scripts()
    r["external_sha256"] = external_sources()
    r["full_papers_sha256"] = sha(records(full))
    r["pdf_bytes"] = sum((CACHE / (pid + ".pdf")).stat().st_size for pid in PIDS)
    r["full_blocks"] = sum(len(p["blocks"]) for p in full)
    r["text_pages"] = sum(len({b["page"] for b in p["blocks"]}) for p in full)
    r["curation_runtime"] = {
        "python": sys.version.split()[0],
        "beautifulsoup4": bs4.__version__,
        "pymupdf": pymupdf.__version__,
    }
    r["separation"] = separation.check(full, questions, deep=True)
    return raw, r


def collect():
    notes = (
        "\n\n".join((CACHE / (g + ".txt")).read_text("utf8").strip() for g in GROUPS)
        + "\n"
    )
    sources = {}
    for pid in PIDS:
        paper, co = parse(pid)
        # Omit publisher-page abstracts, which can differ from the PDF and would
        # create a second source of evidence for historical loaders.
        paper["abstract"] = ""
        sources[pid] = paper, co
    return sources, notes


def publish(raw, manifest):
    for name, body in (raw | {"manifest.json": json_bytes(manifest)}).items():
        path = HELD / name
        if path.exists():
            require(
                path.read_bytes() == body,
                "Refusing to overwrite mismatched local artifact",
            )
        else:
            with path.open("xb") as file:
                file.write(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seal",
        action="store_true",
        help="Exclusive initial write, disabled once frozen.",
    )
    args = parser.parse_args()
    require(
        not (HELD / "manifest.json").exists(),
        "Already frozen. Use eval26.curate.audit.",
    )
    sources, notes = collect()
    raw, manifest = build(sources, notes)
    if args.seal:
        store_pool(sources, manifest)
        publish(raw, manifest)
    print(
        "Sealed" if args.seal else "Dry run",
        manifest["papers"],
        "PDFs,",
        manifest["questions"],
        "questions,",
        manifest["anchors"],
        "source facts.",
    )
    print("Manifest SHA-256", sha(json_bytes(manifest)))


if __name__ == "__main__":
    main()
