"""Offline aggregate-only validation of the frozen 2.6 benchmark."""

import argparse
import re
import sys
from collections import Counter, defaultdict

import pymupdf

from . import controls, separation
from .annotation import check_question
from .prepare import originals, read_inputs, seal
from .release import (
    DATA,
    POLICY,
    bibliography,
    bundle,
    external_sources,
    meta,
    prompt,
    scripts,
    summary,
)
from .sources import GROUPS, HELD, LICENSE, lines, records, require, sha

SKILLS = {"table", "single", "condition", "cross_table", "multihop", "lookup"}


def validate(inputs, prompts, papers, qs, locs):
    require(inputs == [meta(p) for p in papers], "Metadata changed")
    require(prompts == [prompt(q) for q in qs], "Inference and scoring views diverge")
    require(
        all(p["license"] == LICENSE and p["authors"] for p in papers),
        "Missing attribution",
    )
    require(
        Counter(q["cluster"] for q in qs) == {g: 6 for g in GROUPS}, "Unbalanced groups"
    )
    by_id = {p["id"]: p for p in papers}
    groups = defaultdict(list)
    for l in locs:
        groups[l["id"]].append(l)
    require(len(locs) == sum(len(q["refs"]) for q in qs), "Wrong locator count")
    for p in papers:
        original = [b["source_block"] for b in p["blocks"]]
        require(original == sorted(set(original)), "Repeated or reordered source block")
    anchors, cells = set(), set()
    for n, q in enumerate(qs, 1):
        qid = q["id"]
        require(qid == f"held26-{n:03d}", "Question ID mismatch")
        domain, pids = GROUPS[q["cluster"]]
        require(
            domain == q["domain"] and pids.split() == q["paper_ids"],
            "Wrong paper order",
        )
        require(
            set(q["skills"]) <= SKILLS and len(q["skills"]) == len(set(q["skills"])),
            "Invalid skills",
        )
        check_question(q, groups[qid])
        require(len(groups[qid]) == len(q["refs"]), "Missing or extra reference")
        for i, (r, l) in enumerate(zip(q["refs"], groups[qid], strict=True)):
            pid = r["paper_id"]
            require(
                l["ref"] == i and pid == l["paper_id"] and pid in q["paper_ids"],
                "Reference ID",
            )
            b = by_id[pid]["blocks"][l["block"]]
            require(
                r["kind"] == b["kind"] == "text" and l["part"] == b["part"] == "pdf",
                "Source type",
            )
            require(
                1
                <= l["pdf_page"]
                == r["page"]
                == b["page"]
                == l["page"]
                <= by_id[pid]["pages"],
                "Page",
            )
            require(b["source_block"] == l["source_block"], "Full block mapping")
            require(
                0
                <= l["quote_start"]
                <= l["start"]
                < l["end"]
                <= l["quote_end"]
                <= len(b["text"]),
                "Offsets",
            )
            require(
                b["text"][l["quote_start"] : l["quote_end"]] == r["quote"],
                "Unmatched quote",
            )
            require(b["text"][l["start"] : l["end"]] == r["answer"], "Unmatched anchor")
            require(sha(r["quote"].encode()) == l["quote_sha256"], "Quote digest")
            matches = sum(
                r["quote"] in x["text"]
                for x in by_id[pid]["blocks"]
                if x["page"] == r["page"]
            )
            require(matches == 1, "Ambiguous page text")
            anchor = (pid, l["source_block"], l["start"])
            require(anchor not in anchors, "Repeated reference fact")
            anchors.add(anchor)
            require(
                l["source_boxes"]
                and all(x0 < x1 and y0 < y1 for x0, y0, x1, y1 in l["source_boxes"]),
                "Invalid PDF bounds",
            )
            if "context_blocks" in l:
                require(l["block"] in l["context_blocks"], "Missing central block")
                context = [by_id[pid]["blocks"][k] for k in l["context_blocks"]]
                require(
                    [c["source_block"] for c in context] == l["source_context_blocks"],
                    "Context mismatch",
                )
            if "table" in l:
                require("context_blocks" in l, "Missing table context")
                require(
                    len(l["word_indices"]) == len(l["table_words_xy"]) >= 3,
                    "Missing table header",
                )
                key = pid, l["pdf_page"], l["word_indices"][1]
                require(key not in cells, "Duplicate physical table cell")
                cells.add(key)
                require(
                    l["row"] and l["column"] and isinstance(l["table"], int),
                    "Missing table labels",
                )
                require(l["table_words_xy"][1][1:] == l["cell_bbox"][:2], "Cell bounds")
                require(
                    all(c["page"] == l["page"] for c in context), "Cross-page table"
                )
                require(
                    any(
                        re.search(
                            rf"\bTable\s+{l['table']}(?!\d)", c["text"], re.IGNORECASE
                        )
                        for c in context
                    ),
                    "Missing table caption",
                )


def audit(deep=False, pdf=False, fetch=False):
    m = seal()
    require(set(m["sha256"]) == set(DATA + POLICY), "Manifest payload")
    for name, expected in m["sha256"].items():
        require(sha((HELD / name).read_bytes()) == expected, "Held-out payload changed")
    require(m["scripts_sha256"] == scripts(), "Curation source changed")
    require(
        m["external_sha256"] == external_sources(),
        "Development or control data changed",
    )
    inputs, prompts = read_inputs(m)
    require(
        bibliography(inputs) == (HELD / "SOURCES.md").read_bytes(),
        "Bibliography mismatch",
    )
    papers, qs, locs = (
        lines(HELD / (name + ".jsonl")) for name in ("papers", "questions", "locators")
    )
    validate(inputs, prompts, papers, qs, locs)
    require(
        all(m[k] == v for k, v in summary(qs, papers, locs).items()),
        "Manifest counts differ",
    )
    full = None
    if pdf or deep or fetch:
        total, sources = originals(inputs, fetch, full=True)
        require(m["pdf_bytes"] == total, "PDF byte count changed")
        full = [p for p, co in sources.values()]
        require(sha(records(full)) == m["full_papers_sha256"], "Transcription mismatch")
        require(
            sum(len(p["blocks"]) for p in full) == m["full_blocks"], "Full block count"
        )
        require(
            sum(len({b["page"] for b in p["blocks"]}) for p in full) == m["text_pages"],
            "PDF text pages",
        )
        raw, _ = bundle(sources, (HELD / "annotations.txt").read_text("utf8"))
        require(
            all(sha(v) == m["sha256"][k] for k, v in raw.items()),
            "PDF rebuild mismatch",
        )
    stress = []
    checks = controls.check(
        qs, papers, locs, inspect_cells=full is not None, bindings=stress
    )
    require(
        sha(records(stress)) == m["sha256"]["legacy_stress.jsonl"],
        "Cell binding controls differ",
    )
    expected = m["controls"].copy()
    if full is None:
        expected.pop("wrong_cell_values")
    require(checks == expected, "Controls changed")
    if deep:
        require(
            separation.check(full, qs, deep=True) == m["separation"],
            "Historical overlap changed",
        )
    else:
        overlap = separation.check(papers, qs, deep=False)
        require(
            overlap["historical_fields_sha256"]
            == m["separation"]["historical_fields_sha256"],
            "Historical comparison records changed",
        )
    print(
        f"Verified {len(inputs)} papers, {m['clusters']} groups, {len(qs)} prompts and "
        f"{len(locs)} references, including {m['table_cell_anchors']} table cells."
    )
    print(
        f"Reference controls only. {checks['complete_reference_sets']} positive, "
        f"{checks['refusal_vs_empty']} refusal, {checks['missing_links']} missing link, "
        f"{checks['omitted_atoms']} omitted fact, {checks['wrong_papers']} wrong paper, "
        f"{checks['rational_recomputations']} rational recomputations."
    )
    print(
        f"Legacy lexical scorer accepted {checks['wrong_bindings_accepted_by_legacy']}"
        f"/{checks['wrong_binding_trials']} deliberately misbound cell claims."
    )
    if full is not None:
        print(
            f"Rebuilt {m['text_pages']} text pages with PyMuPDF {pymupdf.__version__}. "
            f"Verified {checks['wrong_cell_values']} adjacent-value substitutions."
        )
    if deep:
        print(
            f"Compared with {m['separation']['qasper_title_hashes']} QASPER papers and "
            f"{m['separation']['historical_unique_prompts_checked_for_similarity']} unique prompts."
        )
    print("Manifest SHA-256", sha((HELD / "manifest.json").read_bytes()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pdf",
        action="store_true",
        help="Recheck original PDF bytes, text, geometry and labels",
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Restore missing pinned PDFs and perform --pdf",
    )
    parser.add_argument(
        "--deep",
        action="store_true",
        help="Perform --pdf and full QASPER separation checks",
    )
    args = parser.parse_args()
    try:
        audit(**vars(args))
    except (
        ValueError,
        RuntimeError,
        OSError,
        LookupError,
        TypeError,
        ArithmeticError,
    ) as e:
        # A development agent may run the audit safely. Do not disclose questions,
        # reference labels, publisher identities or local filenames in its output.
        print(
            "Holdout validation failed (" + type(e).__name__ + "). "
            "Inspect in an isolated curation process.",
            file=sys.stderr,
        )
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
