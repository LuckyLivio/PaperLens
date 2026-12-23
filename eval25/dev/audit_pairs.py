"""Check the separate semantic calibration set. No generated answers or model are used."""

import json
from collections import Counter

import pymupdf

from eval22.heldout.audit import lf, require
from eval22.heldout.extract import normalize

from .build import BASE, CACHE, digest, encode, save


def records(name):
    return [json.loads(line) for line in lf(BASE / name).splitlines()]


def audit():
    docs = {p["id"]: p for p in records("papers.jsonl")}
    labels = records("pairs.jsonl")
    reference = {(r["paper_id"], r["block"]) for r in records("locators.jsonl")}
    require(len(labels) == len(set(r["claim"] for r in labels)) == 30, "Missing or duplicate samples")
    require(set(r["paper_id"] for r in labels) == set(docs), "Expected all seven papers")
    require(all(r["claim"].strip() and r["reason"].strip() for r in labels), "Missing text")
    counts = Counter(r["expected"] for r in labels)
    require(counts == {"supported": 15, "insufficient": 6, "conflict": 9}, "Class counts")
    seen = set()
    locations = []
    for idx in range(0, len(labels), 2):
        left, right = labels[idx : idx + 2]
        require(
            [left[k] for k in ("paper_id", "block", "kind")]
            == [right[k] for k in ("paper_id", "block", "kind")],
            idx,
        )
        require((left["expected"] == "supported") != (right["expected"] == "supported"), idx)
        pid, number = left["paper_id"], left["block"]
        require((pid, number) not in reference | seen, "Question or pair reused the passage")
        seen.add((pid, number))
        paper = docs[pid]
        block = paper["blocks"][number]
        require(block["kind"] == "text" and block["page"] > 0, idx)
        pdf = (CACHE / (pid + ".pdf")).read_bytes()
        require(digest(pdf) == paper["sha256"], pid)
        with pymupdf.open(stream=pdf, filetype="pdf") as doc:
            chunks = [normalize(b[4]) for b in doc[block["page"] - 1].get_text("blocks")]
        text = " ".join(c for c in chunks if c)
        require(text.count(block["text"]) == 1, (pid, number))
        start = text.index(block["text"])
        locations.append(
            dict(
                lines=[idx + 1, idx + 2],
                paper_id=pid,
                block=number,
                page=block["page"],
                start=start,
                end=start + len(block["text"]),
                premise_sha256=digest(block["text"].encode()),
            )
        )
    return dict(
        classes=counts,
        kinds=Counter(r["kind"] for r in labels[::2]),
        pairs_sha256=digest(encode(labels)),
        papers_sha256=digest(lf(BASE / "papers.jsonl")),
        script_sha256=digest(lf(BASE / "audit_pairs.py")),
        locations=locations,
    )


if __name__ == "__main__":
    checked = audit()
    print(checked["classes"], len(checked["locations"]), "independent cited passages")
    save("pair-locators.json", (json.dumps(checked, ensure_ascii=False, indent=2) + "\n").encode())
