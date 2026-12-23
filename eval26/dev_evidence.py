"""Versioned input views for repeated development runs. No question labels."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from time import perf_counter

from .devset import BASE, PROJECT, activate, papers, prompts
from .ledger import OUT, ROOT, experiment, pack, read, sha

PILOT = [
    f"dev{v}-{i:02}"
    for v, end in [(24, 4), (25, 4), (26, 8)]
    for i in range(1, end + 1)
]
NUMERIC = [f"dev26-{n:02}" for n in [1, 2, 3, 7, 8, 13, 14, 19, 20, 21]]


def choose(suite):
    all_rows = prompts("all")
    if suite in ("pilot", "numeric"):
        ids = PILOT if suite == "pilot" else NUMERIC
        return [x for x in all_rows if x["id"] in ids]
    if suite == "mini":
        return [x for x in all_rows if x["id"] in PILOT[:2] + PILOT[4:6] + PILOT[8:10]]
    return prompts(suite)


def file_for(tag, pid):
    return BASE / tag / (pid + ".json")


def build(tag):
    activate("dev")
    from research.accuracy.sources import passages

    docs = papers()
    config = {
        "data": sha(OUT / "26-PDF01.jsonl.gz"),
        "source": {
            p.stem: sha(p)
            for p in sorted((ROOT / "research/accuracy").glob("*.py"))
            if p.stem.startswith(("sources", "geometry", "layout"))
        },
    }
    with experiment(tag, docs, config) as (_, save):
        for pid, paper in docs.items():
            start = perf_counter()
            rows, warnings = passages(PROJECT, paper)
            dest = file_for(tag, pid)
            dest.parent.mkdir(exist_ok=True, parents=True)
            with dest.open("x", encoding="utf8", newline="\n") as f:
                f.write(pack(rows) + "\n")
            cells = [c["cell_id"] for r in rows for c in r.get("observations", [])]
            if len(cells) != len(set(cells)):
                raise ValueError("Duplicate cell identity")
            save(
                {
                    "id": pid,
                    "warnings": warnings,
                    "sha": sha(dest),
                    "order": sha(dest),
                    "kinds": Counter(e.get("source_format") or e["kind"] for e in rows),
                    "cells": len(cells),
                    "seconds": round(perf_counter() - start, 4),
                }
            )


class Corpus:
    def __init__(self, tag):
        self.docs = papers()
        self.views = {}
        self.digest = sha(OUT / (tag + ".jsonl.gz"))
        self.tag = tag
        for record in read(OUT / (tag + ".jsonl.gz")):
            pid = record["id"]
            source = file_for(tag, pid)
            if sha(source) != record["sha"]:
                raise ValueError("Development layout changed")
            self.views[pid] = json.loads(source.read_bytes())

    def group(self, q):
        papers = [self.docs[pid] for pid in q["paper_ids"]]
        groups = {
            p["id"]: self.views[pid]
            for p, pid in zip(papers, q["paper_ids"], strict=True)
        }
        mapping = {self.docs[pid]["id"]: pid for pid in q["paper_ids"]}
        return papers, groups, mapping

    def flattened(self, q):
        papers, groups, mapping = self.group(q)
        return papers, [e for rows in groups.values() for e in rows], mapping


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    build(p.parse_args().tag)
