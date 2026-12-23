"""Check the public inputs without reading any questions with labels or locators.

Run with --fetch to restore missing original PDFs, or --full to also
create the independent, complete text transcription used for audits.
"""

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

from .extract import transcribe
from .sources import CACHE, HELD, PIDS, download, lines, records, require, sha, urls

POOL = CACHE / "full_papers.jsonl"


def seal():
    return json.loads((HELD / "manifest.json").read_bytes())


def read_inputs(manifest):
    for name in ("inputs.jsonl", "prompts.jsonl"):
        require(
            sha((HELD / name).read_bytes()) == manifest["sha256"][name],
            f"Input digest mismatch for {name}",
        )
    prompts, entries = lines(HELD / "prompts.jsonl"), lines(HELD / "inputs.jsonl")
    require(len(prompts) == manifest["questions"], "Missing prompt")
    require([e["id"] for e in entries] == PIDS, "Missing or reordered source")
    for row in prompts:
        require(set(row) == {"id", "topic", "paper_ids"}, "Unexpected inference field")
        require(
            row["id"]
            and row["topic"]
            and len(set(row["paper_ids"])) == len(row["paper_ids"]) == 3,
            "Invalid inference row",
        )
    require(len({q["id"] for q in prompts}) == len(prompts), "Duplicate question ID")
    by_group = Counter(tuple(q["paper_ids"]) for q in prompts)
    require(all(n == 6 for n in by_group.values()), "Inconsistent triplet order")
    require(
        Counter(pid for ids in by_group for pid in ids) == Counter(PIDS),
        "Shared or missing source",
    )
    return entries, prompts


def originals(entries, fetch=False, full=False):
    sources, total = {}, 0
    for index, entry in enumerate(entries):
        pid = entry["id"]
        landing, url = urls(pid)
        require(
            entry["url"] == landing and entry["pdf_url"] == url,
            ("Unexpected publisher", index),
        )
        data = download(
            CACHE / (pid + ".pdf"), url, expected=entry["sha256"], offline=not fetch
        )
        total += len(data)
        if full:
            paper, coords = transcribe(entry, data)
            require(paper["pages"] == entry["pages"], ("Page count changed", index))
            sources[pid] = paper, coords
    return total, sources


def store_pool(sources, manifest):
    """Persist only verified text. Refuse to replace any differing local file."""
    body = records(sources[pid][0] for pid in PIDS)
    expected = manifest["full_papers_sha256"]
    require(
        sha(body) == expected,
        "Full transcription mismatch. Confirm the pinned PyMuPDF version.",
    )
    if POOL.exists():
        require(
            sha(POOL.read_bytes()) == expected, "Existing local transcription differs"
        )
        return
    with NamedTemporaryFile(dir=CACHE, delete=False) as output:
        output.write(body)
    temp = Path(output.name)
    try:
        # Create a new name only. Never replace a pre-existing user's file.
        os.link(temp, POOL)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch", action="store_true", help="Fetch only missing pinned publisher PDFs"
    )
    parser.add_argument(
        "--full", action="store_true", help="Rebuild the full audit-only transcription"
    )
    args = parser.parse_args()
    manifest = seal()
    entries, prompts = read_inputs(manifest)
    total, sources = originals(entries, args.fetch, args.full)
    require(total == manifest["pdf_bytes"], "Unexpected PDF bytes")
    if args.full:
        store_pool(sources, manifest)
        print("Verified complete transcription", manifest["full_papers_sha256"])
    print(
        f"Verified {len(entries)} public PDFs ({total} bytes) and {len(prompts)} prompts."
    )


if __name__ == "__main__":
    main()
