"""Instrument the original 2.5 closed-pool pipeline, then inject B before the matrix cut."""

import argparse
import sqlite3
from pathlib import Path
from time import perf_counter

from eval25.corpus import OUT as HISTORY
from paperlens.ranking.runtime import create_encoder
from research import matrix_scan, matrix_select, ranking, reading25, slots
from research import strong_runtime as rt

from .anchors import api
from .ledger import LOCAL, ROOT, experiment, read, sha


def ids(rows):
    return [r["id"] for r in rows]


def isolate_vectors():
    path = LOCAL / "diagnostic-vectors.sqlite3"
    if not path.exists():
        original = Path(ranking.CACHE) / "rank-vectors.sqlite3"
        if original.exists():
            with (
                sqlite3.connect(original.as_uri() + "?mode=ro", uri=True) as src,
                sqlite3.connect(path) as dst,
            ):
                src.backup(dst)
    ranking.stable.encoder = create_encoder(
        ranking.stable._metadata(),
        ranking.stable.model_dir,
        ranking.EMBED,
        cache_file=path,
    )
    ranking.stable.encoder.batch_size = 12


def candidate(plan, docs, blocks, raw):
    # eval25.trial.retrieve has no budget exhaustion on its first pass.
    budget = {"calls": 2, "max_calls": 64}
    rows, warnings = matrix_select.candidates(plan, docs, blocks, budget)
    short, _ = matrix_scan.prune(plan, rows, blocks, raw)
    return short, list(dict.fromkeys(r["evidence_id"] for r in rows)), warnings


def replay(base, docs, pool, position):
    t = perf_counter()
    plan = base["slot_plan"]
    assert plan["refocus"] and plan["question"] == base["topic"]
    query = plan["search"]
    ranked = ranking.rank(query, pool, "paperrank")
    assert len(ranked) == len(pool) and len(set(ids(ranked))) == len(pool)
    dense = sorted(ranked, key=lambda x: (-x["cosine"], x["id"]))
    bm25 = ranking.rank(query, pool, "bm25")
    unreranked = slots.select(plan, docs, ranked, 12)
    raw = slots.select(plan, docs, ranked, 12, cross=True)
    blocks = matrix_scan.extend(plan, raw, pool)
    short, sentence_ids, warnings = candidate(plan, docs, blocks, raw)
    if warnings:
        raise RuntimeError(warnings)
    expanded = reading25.allocate(plan, short, pool, "core")
    # Inject only unmodified PDF source material. Existing candidates retain
    # their position. The downstream selectors have no gold identity signal.
    injected = [
        x for x in api.cards(base["id"], "retrieval") if x["id"] not in set(ids(blocks))
    ]
    b, _, warnings_b = (
        candidate(plan, docs, blocks + injected, raw) if injected else (short, [], [])
    )
    if warnings_b:
        raise RuntimeError(warnings_b)
    return {
        "id": base["id"],
        "matched": ids(short) == ids(base["seed"]),
        "bm25": [position[i] for i in ids(bm25)],
        "qwen": [position[i] for i in ids(dense)],
        "paperrank": [position[i] for i in ids(ranked)],
        "lexical_dense": ids(unreranked),
        "slot_cross": ids(raw),
        "matrix_candidates": ids(blocks),
        "sentence_candidates": sentence_ids,
        "seed": ids(short),
        "expanded": ids(expanded),
        "oracle_added": ids(injected),
        "oracle_seed": ids(b),
        "seconds": perf_counter() - t,
        "device_MiB": rt.vram()[0],
        "warnings": warnings + warnings_b,
    }


def run(resume=False, tag="26-R01"):
    path = HISTORY / "heldout-retrieve.jsonl.gz"
    data = read(path)
    pool = list(api._pool().values())
    docs = [
        {"id": p["id"], "title": p["title"]} for p in api.sealed_rows("papers.jsonl")
    ]
    position = {x["id"]: i for i, x in enumerate(pool)}
    assert len(position) == 3141 and len(data) == 65
    isolate_vectors()
    config = {
        "split": "diagnosis",
        "source": sha(path),
        "order": "eval25.heldout.papers.jsonl",
        "reranker": "Qwen3-Reranker-0.6B@e61197e",
        "encoder": ranking.stable.encoder.revision,
        "weights": sha(ROOT / "artifacts/v2/models/selected_random_only.pt"),
        "model": "V2-B CPU / Qwen BF16 CUDA",
        "index": "full pool",
        "seed": 17,
    }
    with experiment(tag, [x["id"] for x in data], config, resume=resume) as (n, save):
        for base in data[n:]:
            row = replay(base, docs, pool, position)
            if not row["matched"]:
                print("DIVERGENCE", base["id"], flush=True)
            save(row)
    print(ranking.stable.encoder.timing())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--tag", default="26-R01")
    args = parser.parse_args()
    run(args.resume, args.tag)
