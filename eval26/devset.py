"""Frozen 24/25 development groups plus a separately annotated 26 supplement."""

from __future__ import annotations

import json
from hashlib import sha256
from time import perf_counter

from .lab import activate
from .ledger import LOCAL, OUT, ROOT, experiment, pack, read, sha

GROUPS = {
    "incomplete_multiview_clustering": ("yu24b", "gu24b", "wen24c"),
    "domain_calibration": ("hu24i", "yu24b", "joo24a"),
    "lm_unlearning": ("joo24a", "barbulescu24a", "pawelczyk24a"),
    "active_sample_acquisition": ("bu24a", "fuchsgruber24a", "lin24t"),
    "diffusion_acceleration": ("ma24r", "moon24a", "tang24f"),
    "data_valuation": ("wang24cg", "fuchsgruber24a", "lin24t"),
}
BASE = LOCAL / "lab/dev"
PROJECT = sha256(b"paperlens/research/2.6/dev").hexdigest()[:32]
SUPPLEMENT = ROOT / "eval26/dev"


def base_files():
    return {
        p["id"]: (ROOT / f".local/agent{v}/dev" / (p["id"] + ".pdf"), p["sha256"])
        for v in ("24", "25")
        for p in read(ROOT / f"eval{v}/dev/papers.jsonl")
    }


def prepare():
    home = activate("dev")
    from research import documents

    files = base_files()
    assert len(files) == 14 and set().union(*map(set, GROUPS.values())) == set(files)
    cfg = {
        "source": "dev24/dev25 public PDFs",
        "ingest": sha(ROOT / "research/documents.py"),
        "pdfs": {k: v[1] for k, v in files.items()},
        "project": PROJECT,
    }
    with experiment("26-PDF01", files, cfg) as (_, save):
        for pid, (path, digest) in files.items():
            if sha(path) != digest:
                raise ValueError("Source PDF changed")
            t = perf_counter()
            native = documents.ingest(PROJECT, path.read_bytes(), path.name)
            assert native["digest"] == digest and native["id"] == digest[:24]
            dest = home / (pid + ".json")
            with dest.open("x", encoding="utf8", newline="\n") as f:
                f.write(pack(native) + "\n")
            save(
                {
                    "id": pid,
                    "sha": digest,
                    "native": native["id"],
                    "blocks": len(native["blocks"]),
                    "tables": sum(e["kind"] == "table" for e in native["blocks"]),
                    "seconds": round(perf_counter() - t, 4),
                    "saved": sha(dest),
                }
            )


def papers():
    rows = read(OUT / "26-PDF01.jsonl.gz")
    result = {}
    for row in rows:
        dest = BASE / (row["id"] + ".json")
        if sha(dest) != row["saved"]:
            raise ValueError("Development PDF cache mismatch")
        result[row["id"]] = json.loads(dest.read_bytes())
    return result


def questions(suite="legacy"):
    if suite not in ("legacy", "extra", "all"):
        raise ValueError("Unknown development suite")
    results = []
    if suite != "extra":
        for v in ("24", "25"):
            for q in read(ROOT / f"eval{v}/dev/questions.jsonl"):
                group = list(GROUPS[q["cluster"]])
                if {r["paper_id"] for r in q["refs"]} - set(group):
                    raise ValueError("Group mismatch")
                results.append(
                    q | {"paper_ids": group, "skills": [], "calculations": []}
                )
    if suite != "legacy":
        results.extend(read(SUPPLEMENT / "questions.jsonl"))
    if len({x["id"] for x in results}) != len(results):
        raise ValueError("Duplicate questions")
    return results


def prompts(suite="legacy"):
    if suite not in ("legacy", "extra", "all"):
        raise ValueError("Unknown development suite")
    rows = []
    if suite != "extra":
        rows.extend(read(ROOT / "eval26/dev_legacy_prompts.jsonl"))
    if suite != "legacy":
        rows.extend(read(SUPPLEMENT / "prompts.jsonl"))
    if any(
        set(r) != {"id", "topic", "paper_ids"} or len(set(r["paper_ids"])) != 3
        for r in rows
    ):
        raise ValueError("Invalid development prompt")
    return rows


if __name__ == "__main__":
    prepare()
