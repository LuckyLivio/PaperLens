"""Replay a frozen, local PDF cohort through native HTTP. Never load answer keys here."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from eval26 import ledger, native

HOME = ledger.ROOT / ".local/agent40"
ARMS = (
    "accuracy-31d",
    "accuracy-40p",
    "accuracy-40r",
    "accuracy-40a",
    "accuracy-40b",
    "accuracy-40c",
    "accuracy-40d",
    "accuracy-40e",
    "accuracy-40f",
    "accuracy-40g",
    "accuracy-40h",
    "accuracy-40i",
    "accuracy-40j",
    "accuracy-40k",
    "accuracy-40l",
    "accuracy-40m",
    "accuracy-40n",
)


ARITHMETIC = "f476813da12f5094482abf0636b5a1b173085cc2e26394bf422dab268c7a3ad5"
CONTRASTDEV = "59eff74febb3612722d30b467b00ee81b04b392e22045d86cba6fb19e96fed6b"
REVIEWDEV = "b605cbbbc16f40286b3f7fd947f3d58edd60d75b4a0bae970f5504fcfd02466c"
SCOPE = "e550406616a4e1a772a00193d97b4db85ae03a8f5f960fed4c4d9da86dabf646"
BYLINE = "c501848dab9f48b31d536b0a92cb0dbce513ba4905af3b75b7d2bf02a734e908"
READING = "a4513e3cc5ecff3f79679c84a3ba2def9d3dbb24eff24b22198d80310a053685"
VALUES = "cc6ef42e5f009cd175cf0bc46c328b42b006cb578f98e48e5af6efc038b41a46"
FIELD = "4651a2124c85c41cf1f706c380dffc430aea9ce1db23d94653ad8b5c68d4023c"
TRANSFER = "4f4e1c1db730b8aa4dbb5526f25dfe25e6b81399b83e993ad31f4f4a19531a2d"


def development_root(cohort):
    frozen = {
        "transfer": TRANSFER,
        "field": FIELD,
        "values": VALUES,
        "reading": READING,
        "byline": BYLINE,
        "arithmetic": ARITHMETIC,
        "scope": SCOPE,
        "reviewdev": REVIEWDEV,
        "contrastdev": CONTRASTDEV,
    }
    if cohort in frozen:
        root = HOME / cohort
        if ledger.sha(root / "manifest.json") != frozen[cohort]:
            raise ValueError("Changed development cohort")
        digests = json.loads((root / "manifest.json").read_bytes())["sha256"]
        for name in ("prompts.jsonl", "sources.jsonl"):
            if ledger.sha(root / name) != digests[name]:
                raise ValueError("Changed development input")
        return root
    if cohort not in ("development", "extension", "pilot"):
        raise ValueError("Choose a development cohort")
    return HOME / "dev" / ("pilot" if cohort == "pilot" else "")


def inputs(root):
    rows = ledger.read(root / "prompts.jsonl")
    manifest = root / "sources.jsonl"
    docs = ledger.read(manifest if manifest.exists() else root / "papers.jsonl")
    files = {}
    for p in docs:
        key = p["id"]
        if not re.fullmatch(r"[a-zA-Z0-9._-]{1,120}", key) or key in files:
            raise ValueError("Bad document key")
        pdf = root / (key + ".pdf")
        if pdf.resolve().parent != root.resolve() or ledger.sha(pdf) != p["sha256"]:
            raise ValueError("Document changed")
        files[key] = (pdf, p["sha256"])
    if not rows or any(
        set(q) != {"id", "topic", "paper_ids"}
        or not set(q["paper_ids"]) <= files.keys()
        for q in rows
    ):
        raise ValueError("Malformed inputs")
    return rows, files


def run(tag, cohort, profile, resume=False):
    if not re.fullmatch("26-[A-Z0-9_-]{1,24}", tag):
        raise ValueError("Invalid run name")
    if cohort == "blind":
        raise ValueError("Use the separate sealed final evaluation")
    root = development_root(cohort)
    rows, files = inputs(root)
    if cohort == "extension":
        pilot, _ = inputs(root / "pilot")
        if rows[: len(pilot)] != pilot or len(rows) <= len(pilot):
            raise ValueError("Cohort prefix changed")
        rows = rows[len(pilot) :]
    runs = HOME / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    # Isolate the journal and archive from the published 2.6 experiment registry.
    ledger.LOG, ledger.OUT = runs / "events.jsonl", runs
    src = ledger.ROOT / "research"
    provenance = {
        "cohort": cohort,
        "profile": profile,
        "tag": tag,
        "input": native.digest(rows),
        "files": {k: v[1] for k, v in files.items()},
        "code": {
            p.relative_to(ledger.ROOT).as_posix(): ledger.sha(p)
            for p in [
                *sorted((src / "accuracy").glob("*.py")),
                src / "desk26.py",
                src / "documents.py",
                Path(native.__file__),
                Path(__file__).resolve(),
            ]
        },
    }
    record = runs / f"{tag}-manifest.json"
    if resume:
        if json.loads(record.read_bytes()) != provenance:
            raise ValueError("Changed cohort, policy or implementation")
    else:
        with record.open("x", encoding="utf8") as stream:
            stream.write(ledger.pack(provenance))
    native.evaluate(
        tag,
        "2.6",
        rows,
        files,
        namespace="dev-" + tag.lower(),
        role="development",
        resume=resume,
        options={"accuracy_profile": profile},
        paper_count=2
        if cohort
        in ("field", "values", "reading", "byline", "arithmetic", "contrastdev")
        else 3,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument(
        "cohort",
        choices=[
            "pilot",
            "extension",
            "development",
            "transfer",
            "field",
            "values",
            "reading",
            "byline",
            "arithmetic",
            "scope",
        ],
    )
    parser.add_argument("profile", choices=ARMS)
    parser.add_argument("--resume", action="store_true")
    run(**vars(parser.parse_args()))
