"""Positive controls using public development PDFs only. This never runs an answer model."""

import json
from collections import defaultdict
from pathlib import Path

from eval26.devset import base_files, questions

from . import Scorer, with_geometry

ROOT = Path(__file__).resolve().parents[2]


def load_records(filename):
    rows = []
    for version in ("24", "25", "26"):
        path = ROOT / f"eval{version}" / "dev" / f"{filename}.jsonl"
        rows.extend(
            json.loads(line) for line in path.read_text(encoding="utf8").splitlines()
        )
    return rows


def scoring_inputs():
    paths = {pid: path for pid, (path, _) in base_files().items()}
    enriched = with_geometry(load_records("papers"), paths)
    return Scorer(questions("all"), enriched, load_records("locators")), paths


def source_controls(scorer, paths, cached=False):
    """One physical text block per card, plus actual table views. Optionally reuse native 2.5 cards."""
    import pymupdf

    from research.accuracy.geometry import tables
    from research.accuracy.sources import cell_views
    from research.documents import box, card

    rows = defaultdict(list)
    mapping = {}
    if cached:
        from eval26.devset import papers

        for pid, paper in papers().items():
            mapping[paper["id"]] = pid
            for e in paper["blocks"]:
                rows[pid, e["page"]].append(e)
    pages = defaultdict(set)
    tabular = set()
    for targets in scorer.labels.values():
        for t in targets:
            pid, n = t.ref["paper_id"], t.ref["page"]
            pages[pid].add(n)
            if "table" in t.loc:
                tabular.add((pid, n))
    for pid, ordinals in pages.items():
        native = scorer.pool.papers[pid]["sha256"][:24]
        mapping[native] = pid
        with pymupdf.open(paths[pid]) as doc:
            for n in sorted(ordinals):
                page = doc[n - 1]
                if not cached:
                    for b in page.get_text("blocks"):
                        if b[6] == 0:
                            rows[pid, n].append(
                                card(native, b[4], n, box(page, b[:4]), "text")
                            )
                if (pid, n) in tabular:
                    for t in tables(page, native):
                        rows[pid, n].extend(cell_views(t))
    return rows, mapping


def probe(q, scorer, rows, mapping):
    """Citation interface fixture, never a prediction, retrieval score or semantic verdict."""
    keys = dict.fromkeys((r["paper_id"], r["page"]) for r in q["refs"])
    candidates = [e for key in keys for e in rows[key]]
    links = scorer.targets(q["id"], candidates, mapping)
    selected = {}
    for e in sorted(candidates, key=lambda c: not bool(c.get("observations"))):
        for index in links[e["id"]]:
            selected.setdefault(index, e)
    choices = {e["id"]: e for e in selected.values()}

    def fixture(text, indices):
        ids = list(dict.fromkeys(selected[i]["id"] for i in indices if i in selected))
        return {
            "text": text,
            "status": "supported",
            "origin": "reference",
            "evidence_ids": ids,
        }

    claims = [fixture(r["atom"], [i]) for i, r in enumerate(q["refs"])]
    for c in q.get("calculations", []):
        claims.append(
            fixture(f"Computed result = {c['result']} {c['unit']}.", c["refs"])
        )
    if not q["refs"]:
        claims = [
            {
                "text": "These papers provide insufficient evidence for the requested comparison.",
                "status": "insufficient",
                "origin": "gap",
                "evidence_ids": [],
            }
        ]
    return {
        "id": q["id"],
        "topic": q["topic"],
        "evidence": list(choices.values()),
        "insights": claims,
        "mapping": mapping,
        "error": None,
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--native-cache",
        action="store_true",
        help="Use the frozen 26-PDF01 development cache",
    )
    opts = parser.parse_args()
    scorer, paths = scoring_inputs()
    rows, mapping = source_controls(scorer, paths, cached=opts.native_cache)
    fact_count = calculations = 0
    for q in scorer.questions.values():
        control = probe(q, scorer, rows, mapping)
        check = scorer.score(control)
        if not check["complete"]:
            raise ValueError((q["id"], check))
        fact_count += len(check["hits"])
        calculations += len(check["calculation_hits"])
    print(
        f"Development interface verified: {fact_count} source bindings, {calculations} arithmetic checks. Reference controls only. No model evaluation."
    )


if __name__ == "__main__":
    main()
