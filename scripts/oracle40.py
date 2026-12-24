"""Development-only diagnosis of first drafts with known relevant PDF blocks.

No retrieval, planning, verification, or publication. The reader sees complete
PDF blocks in document order, study titles, and the original question. Only
the post-hoc scoring stage parses the development answer file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import unicodedata
from pathlib import Path
from time import perf_counter

import pymupdf

from eval26 import ledger
from scripts.eval40 import HOME, inputs

DEV = HOME / "dev"
OUT = HOME / "oracle"
SCOPE = "Development oracle, unverified first draft only"
CONTEXT = 16384
CAP = 2900


def _text(s):
    source = unicodedata.normalize("NFKC", s.replace("\x00", " "))
    return " ".join(re.sub(r"(?<=\w)-\n(?=[a-z])", "", source).split())


def dataset():
    """Select intact physical blocks. Never order or slice them by answer span."""
    from research.documents import box, card

    manifest = json.loads((DEV / "manifest.json").read_bytes())
    names = {"papers", "prompts", "questions", "sources", "locators"}
    if manifest["role"] != "development" or any(
        ledger.sha(DEV / (k + ".jsonl")) != manifest["sha256"][k + ".jsonl"]
        for k in names
    ):
        raise ValueError("Development freeze differs")
    prompts, files = inputs(DEV)
    docs = {p["id"]: p for p in ledger.read(DEV / "papers.jsonl")}
    addresses = {}
    tabular = set()
    for loc in ledger.read(DEV / "locators.jsonl"):
        if "table" in loc:
            tabular.add(loc["id"])
        addresses.setdefault(loc["id"], set()).add((loc["paper_id"], loc["block"]))
    # In the frozen 12-question cohort all and only numerical items use
    # tables. Verify this identity separately against labels during scoring.
    selected = [q for q in prompts if q["id"] not in tabular]
    if len(prompts) != 12 or len(selected) != 9:
        raise ValueError("Expected the frozen nonnumeric development cohort")
    cards = {}
    for pid, p in docs.items():
        path, digest = files[pid]
        if digest != p["sha256"]:
            raise ValueError("Changed PDF")
        target = {i for q in selected for k, i in addresses[q["id"]] if k == pid}
        with pymupdf.open(path) as pdf:
            if len(pdf) != p["pages"] or p["title"] not in _text(pdf[0].get_text()):
                raise ValueError(f"Title or length differs for {pid}")
            for i in target:
                b = p["blocks"][i]
                page = pdf[b["page"] - 1]
                block = page.get_text("blocks")[b["pdf_block"]]
                text = _text(block[4])
                if (
                    block[6] != 0
                    or text != b["text"]
                    or list(block[:4]) != b["bbox"]
                    or len(text) > 6800
                ):
                    raise ValueError("Unverified or overlong PDF paragraph")
                cards[pid, i] = card(
                    digest[:24], text, b["page"], box(page, block[:4]), "text"
                )
    result = []
    for q in selected:
        order = q["paper_ids"]
        mapping = {files[k][1][:24]: k for k in order}
        papers = [{"id": key, "title": docs[k]["title"]} for key, k in mapping.items()]
        wanted = addresses[q["id"]]
        evidence = [
            cards[pid, i]
            for pid in order
            for i in sorted(j for k, j in wanted if k == pid)
        ]
        if not evidence or len(evidence) != len(wanted):
            raise ValueError("Incomplete source addressing")
        result.append(
            {
                "id": q["id"],
                "topic": q["topic"],
                "mapping": mapping,
                "papers": papers,
                "evidence": evidence,
            }
        )
    return result


def prompt_context(entry):
    from research.accuracy.context import Context

    return Context(entry["papers"], entry["evidence"], {"facets": []})


def diagnose(client, entry):
    from research.accuracy import reader

    start = perf_counter()
    before = len(client.calls)
    try:
        output = reader.draft(client, entry["topic"], prompt_context(entry), cap=CAP)
        error = None
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError) as exc:
        # Keep failed requests in the denominator. No replacement attempts.
        output = {"drafts": [], "gaps": [], "invalid": [], "raw": None}
        error = type(exc).__name__
    return (
        entry
        | output
        | {
            "error": error,
            "calls": client.calls[before:],
            "seconds": round(perf_counter() - start, 4),
        }
    )


def assess(rows, *, check=False):
    from eval26.development_scores import aggregate, label, scoring_version
    from scripts.audit40 import engine

    judge = engine(DEV)
    expected = [k for k, q in judge.questions.items() if q["kind"] != "numeric"]
    if expected != [r["id"] for r in rows]:
        raise ValueError("Missing, extra, or reordered nonnumeric questions")
    items = []
    for row in rows:
        q = judge.questions[row["id"]]
        if q["topic"] != row["topic"] or q["paper_ids"] != list(
            row["mapping"].values()
        ):
            raise ValueError("Changed prompt")
        coverage = judge.targets(row["id"], row["evidence"], row["mapping"])
        hits = sorted({j for val in coverage.values() for j in val})
        if hits != list(range(len(q["refs"]))):
            raise ValueError(f"Incomplete PDF coverage for {row['id']}")
        if check:
            print(
                row["id"],
                "source bindings",
                len(hits),
                "blocks",
                len(row["evidence"]),
                "prompt characters",
                len(prompt_context(row).describe(row["topic"])),
            )
            continue
        # Mirror scripts.audit40's temporary draft projection. The stored
        # drafts retain their original unverified statuses.
        visible = [i | {"status": "supported"} for i in row["drafts"]] + row["gaps"]
        score = label(row | {"insights": visible}, judge)
        score["draft_claims"] = score.pop("published")
        score["context_hits"] = hits
        score["not_in_draft"] = sorted(set(hits) - set(score["hits"]))
        items.append(score)
        print(
            row["id"],
            score["complete"],
            len(score["hits"]),
            "/",
            score["facts"],
            score["reasons"],
        )
    if check:
        print("CPU source verification only. No model evaluation.")
        return None
    summary = aggregate([s | {"published": s["draft_claims"]} for s in items])
    for group in (summary["total"], summary["answerable"], *summary["types"].values()):
        group["draft_claims"] = group.pop("published")
    print(SCOPE, summary["total"])
    return {
        "scope": SCOPE,
        "summary": summary,
        "items": items,
        "scoring": scoring_version(),
    }


def run(tag="dev40", resume=False, check=False):
    if not re.fullmatch("[A-Za-z0-9_-]{1,40}", tag):
        raise ValueError("Invalid local run tag")
    rows = dataset()
    if check:
        return assess(rows, check=True)
    from research.accuracy import reader, runtime
    from scripts.fetch_accuracy import GEMMA_FILE, GEMMA_REV, MODELS

    folder = OUT / tag
    journal = folder / "drafts.jsonl"
    descriptor = folder / "manifest.json"
    audit = folder / "audit.json"
    if audit.exists():
        raise FileExistsError(audit)
    weights = ledger.sha(runtime.WEIGHTS[runtime.GEMMA][0])
    if weights != MODELS["gemma"][2][GEMMA_FILE][1]:
        raise ValueError("Local reader weights differ from pinned Gemma")
    if not resume:
        folder.mkdir(exist_ok=False, parents=True)
    meta = {
        "scope": SCOPE,
        "keys": [r["id"] for r in rows],
        "model": runtime.GEMMA,
        "revision": GEMMA_REV,
        "weights_sha256": weights,
        "seed": runtime.SEED,
        "temperature": 0,
        "effort": "off",
        "context": CONTEXT,
        "cap": CAP,
        "data_sha256": ledger.sha(DEV / "manifest.json"),
        "input_sha256": hashlib.sha256(ledger.pack(rows).encode()).hexdigest(),
        "code": {
            Path(p).name: ledger.sha(p)
            for p in [
                __file__,
                reader.__file__,
                runtime.__file__,
                *(
                    Path(reader.__file__).parent / s
                    for s in ("context.py", "claims.py", "requests.py")
                ),
            ]
        },
    }
    if resume:
        if json.loads(descriptor.read_bytes()) != meta:
            raise ValueError("Changed inputs or reader")
    else:
        with descriptor.open("x", encoding="utf8") as stream:
            print(ledger.pack(meta), file=stream)
    done = ledger.read(journal) if journal.exists() else []
    if len(done) > len(rows) or any(
        any(record[k] != v for k, v in src.items())
        for record, src in zip(done, rows[: len(done)], strict=True)
    ):
        raise ValueError("Journal is not an unchanged prefix")
    if len(done) < len(rows):
        with (
            runtime.worker(runtime.GEMMA, context=CONTEXT, effort="off") as client,
            journal.open(
                "a" if resume else "x", encoding="utf8", newline="\n"
            ) as stream,
        ):
            for item in rows[len(done) :]:
                result = diagnose(client, item)
                print(ledger.pack(result), file=stream, flush=True)
                os.fsync(stream.fileno())
                print(
                    item["id"],
                    "drafts",
                    len(result["drafts"]),
                    result["seconds"],
                    result["error"],
                    flush=True,
                )
    report = assess(ledger.read(journal))
    with audit.open("x", encoding="utf8") as stream:
        print(
            ledger.pack(report | {"journal_sha256": ledger.sha(journal)}), file=stream
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="dev40")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--check", action="store_true", help="Validate PDF bindings on CPU only"
    )
    run(**vars(parser.parse_args()))
