"""Time the actual Library.search implementation on the 40 frozen PDF development questions."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from paperlens.app import Library, QWEN_REVISION, ROOT
from paperlens.ranking.hybrid import CONTROL, HYBRID
from paperlens.ranking.runtime import create_encoder


METHODS = ("ablated", CONTROL, HYBRID)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def percentiles(times):
    return dict(zip(("p50", "p95"), np.percentile(times, [50, 95]).tolist(), strict=True))


def run(method, no_vectors, tmp):
    import torch

    cache = Path(os.environ.setdefault("PAPERLENS_CACHE", "E:/PaperLensCache"))
    development = read(ROOT / "artifacts/v3/manifest.json")["splits"]["dev"]
    parses = read(ROOT / "artifacts/v3/parse_index.json")["documents"]
    rows = []
    lib = Library(tmp, "basic", ROOT / ".venv-parser/Scripts/python.exe", ROOT / "artifacts/model",
                  cache / "models" / f"Qwen3-Embedding-0.6B-{QWEN_REVISION}", cache, ROOT / "artifacts/v2/models")
    if no_vectors:
        stable = lib.ranker()
        stable.encoder = create_encoder(stable._metadata(), stable.model_dir, lib.embeddings,
                                        cache_file=tmp / "new-paper-vectors.sqlite3")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for doc in development[:1] if no_vectors else development:
        saved = parses[doc["paper_id"]]
        src = Path(saved["document_path"])
        with src.open("rb") as f:
            assert file_digest(f, "sha256").hexdigest() == saved["document_sha256"]
        row = {"id": doc["pdf_sha256"], "profile": lib.profile}
        target = lib.document_json(row["id"])
        target.parent.mkdir()
        shutil.copyfile(src, target)
        for question in doc["questions"]:
            if question["status"] != "answerable":
                continue
            params = (row, question["text"], method, 5, False)
            initial = lib.search(*params)
            repeat = lib.search(*params)
            assert not initial["cache_hit"] and repeat["cache_hit"] and initial["results"] == repeat["results"]
            rows.append({"paper_id": doc["paper_id"], "question_id": question["id"],
                         "miss_ms": initial["timing_ms"], "hit_ms": repeat["timing_ms"]})
            if no_vectors:
                break
    result = {"questions": len(rows), "first_miss_ms": rows[0]["miss_ms"],
              "warm_miss_ms": percentiles([r["miss_ms"] for r in rows[1:]]) if len(rows) > 1 else None,
              "result_cache_hit_ms": percentiles([r["hit_ms"] for r in rows]),
              "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
              "embedding_timing": lib.ranker().encoder.timing(), "rows": rows}
    if no_vectors:
        assert result["embedding_timing"]["cache_misses"] > 0
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--worker", choices=METHODS)
    cli.add_argument("--no-vectors", action="store_true")
    cli.add_argument("--scratch", type=Path)
    args = cli.parse_args()
    if args.worker:
        if args.scratch is None:
            cli.error("--worker requires --scratch")
        result = run(args.worker, args.no_vectors, args.scratch)
    else:
        result = {"scope": "Library.search wall time, excluding HTTP/queue/parser. Default raw V1; reconstructed hybrids. "
                           "Fresh process for each method and cache scenario. Results cache starts empty. "
                           "Warm miss excludes first query; includes first access to later documents. "
                           "New-paper scenario uses a separate empty vector store for the first development question.",
                  "methods": {}}
        (ROOT / ".local").mkdir(exist_ok=True)
        # Windows releases the vector SQLite handles when each worker exits.
        with TemporaryDirectory(dir=ROOT / ".local") as run_dir:
            for method in METHODS:
                timings = result["methods"][method] = {}
                for cold in (False, True):
                    target = Path(run_dir) / f"{method}-{cold}.json"
                    command = [sys.executable, "-m", "scripts.profile_hybrid_serving", "--worker", method, "--out", str(target)]
                    scratch = Path(run_dir) / f"{method}-{cold}-library"
                    subprocess.run(command + ["--scratch", str(scratch)] + (["--no-vectors"] if cold else []), check=True)
                    timings["new_paper" if cold else "existing_vectors"] = read(target)
                    print(method, "new" if cold else "existing", timings["new_paper" if cold else "existing_vectors"]["first_miss_ms"], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
