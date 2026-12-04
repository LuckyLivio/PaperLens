"""Time vector preparation for the workbench's raw-document Quick path in an isolated cache."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
from time import perf_counter

from paperlens.ranking.features import DocumentFeatures, Paragraph
from paperlens.ranking.runtime import create_encoder


def measure(doc_id, cache, output):
    if not re.fullmatch(r"[0-9a-f]{64}", doc_id):
        raise ValueError("Provide a local document SHA-256 identifier")
    if cache.exists() or output.exists():
        raise FileExistsError("Select fresh paths for the timing record and separate vector cache")
    cache.parent.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    library = root / ".local/library"
    with sqlite3.connect((library / "library.sqlite3").as_uri() + "?mode=ro", uri=True) as database:
        entry = database.execute(
            "SELECT profile, state FROM documents WHERE id=?", (doc_id,)
        ).fetchone()
    if entry is None:
        raise ValueError("The document ID is not present in this library")
    profile, state = entry
    if state != "ready":
        raise ValueError("Timing uses only the final ready parse")
    doc = json.loads((library / "parsed" / f"{doc_id}-{profile}" / "document.json").read_text("utf-8"))
    assert doc["id"] == doc_id
    paragraphs = [Paragraph(p["paragraph_id"], p["text"], tuple(p["section_path"]), p["section_id"])
                  for p in doc["paragraphs"]]
    model = root / "artifacts/model"
    meta = json.loads((model / "model.json").read_text("utf-8"))
    encoder = create_encoder(meta, model, cache_file=cache)
    started = perf_counter()
    encoder.load()
    ready = perf_counter()
    DocumentFeatures(paragraphs, encoder, meta["length_stats"])
    finished = perf_counter()
    uncached = encoder.timing()
    DocumentFeatures(paragraphs, encoder, meta["length_stats"])
    end = perf_counter()
    result = {
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Controlled post-ready observation; first pass uses a fresh SQLite vector cache. "
                 "Uses the Quick path's body/heading vectors and BM25, without encoding a query.",
        "paragraphs": len(paragraphs), "encoder_device": encoder.device,
        "model_load_seconds": round(ready-started, 4),
        "empty_cache_index_seconds": round(finished-ready, 4),
        "warm_in_memory_index_seconds": round(end-finished, 4),
        "encoded_distinct_texts_and_headings": uncached["cache_misses"],
        "vector_inference_seconds": round(uncached["inference_seconds"], 4),
    }
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("doc_id")
    cli.add_argument("--cache", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    print(json.dumps(measure(args.doc_id, args.cache, args.out), indent=2))
