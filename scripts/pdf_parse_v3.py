"""Offline bounded MinerU Basic job queue, resumable at completed page chunks."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import subprocess
from time import perf_counter

from paperlens.parsing.__main__ import _middle_from_zip
from paperlens.parsing.document import normalize_middle
from paperlens.ranking.qasper import file_digest, load_json, text_digest
from .pdf_dataset_v3 import atomic_json, CACHE, OUT, PROJECT, now


CHUNK_PAGES = 4
CHUNK_TIMEOUT = 180
PAPER_TIMEOUT = 560
PARSER = PROJECT / ".venv-parser" / "Scripts" / "python.exe"


def profile():
    settings = PROJECT / "paperlens" / "parsing"
    models = CACHE.parent / "parser" / "mineru" / "models-basic.json"
    if not models.exists():
        models = CACHE.parent / "parser" / "models-basic.json"
    files = [settings / filename for filename in ("__main__.py", "document.py", "mineru-local.yaml")]
    hashes = {path.name: file_digest(path) for path in files}
    if models.is_file():
        hashes[models.name] = file_digest(models)
    return {"tier": "basic", "device": "cpu", "chunk_pages": CHUNK_PAGES, "source_hashes": hashes}


def child_env():
    return os.environ | {"HF_HUB_OFFLINE": "1", "PAPERLENS_SOCKET_GUARD": "1",
                         "PAPERLENS_PARSER_HOME": str(CACHE.parent / "parser"),
                         "PYTHONPATH": str(PROJECT / "scripts" / "offline_guard"),
                         "PYTHONUTF8": "1"}


def stop_subprocess_tree(child):
    if child.poll() is not None:
        return
    if os.name == "nt":
        executable = Path(os.environ["SystemRoot"]) / "System32" / "taskkill.exe"
        subprocess.run([str(executable), "/PID", str(child.pid), "/T", "/F"], capture_output=True,
                       creationflags=subprocess.CREATE_NO_WINDOW, timeout=12, check=False)
    else:
        os.killpg(child.pid, signal.SIGKILL)
    if child.poll() is None:
        child.kill()
    child.wait(timeout=12)


def run_chunk(pdf, part, pages, timeout):
    first, last = pages[0] + 1, pages[-1] + 1
    range_arg = str(first) if first == last else f"{first}-{last}"
    argv = [str(PARSER), "-m", "paperlens.parsing", str(pdf), str(part), "--pages", range_arg,
            "--tier", "basic", "--device", "cpu"]
    part.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    with (part / "worker.log").open("ab") as log:
        log.write(f"{now()} {subprocess.list2cmdline(argv)}\n".encode())
        log.flush()
        platform_options = ({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt"
                            else {"start_new_session": True})
        child = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, cwd=PROJECT, env=child_env(),
                                 **platform_options)
        stopped = False
        try:
            return_code = child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            stopped = True
            stop_subprocess_tree(child)
            return_code = child.returncode
        return {"status": "timeout" if stopped else "complete" if return_code == 0 else "failed",
                "returncode": return_code, "seconds": round(perf_counter() - started, 3)}


def read_saved_chunk(part, source_hash, pages):
    saved = part / "document.json"
    if not saved.exists() or not (part / "raw.zip").exists():
        return None
    normalized = load_json(saved)
    if normalized["id"] != source_hash or normalized["parser"]["pages"] != pages:
        raise ValueError(f"Unexpected checkpoint source or pages: {saved}")
    raw = _middle_from_zip(part / "raw.zip")
    if [page["page_idx"] for page in raw["pages"]] != pages:
        raise ValueError(f"Unexpected raw archive source page indices: {part}")
    return normalized, raw


def process_paper(paper, split, cache, settings):
    digest = paper["pdf_sha256"]
    pdf = Path(paper["pdf_path"])
    if file_digest(pdf) != digest:
        raise ValueError(f"PDF bytes changed for {paper['paper_id']}")
    parse_hash = text_digest(json.dumps(settings, sort_keys=True))[:18]
    directory = cache / "parsed" / f"{digest}-{parse_hash}"
    directory.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    completed = []
    chunks = []
    paper_id = paper["paper_id"]
    for start in range(0, paper["pages"], CHUNK_PAGES):
        pages = list(range(start, min(paper["pages"], start + CHUNK_PAGES)))
        part = directory / f"pages-{pages[0] + 1:03d}-{pages[-1] + 1:03d}"
        existing = read_saved_chunk(part, digest, pages)
        if existing is not None:
            status = {"status": "complete", "cache_hit": True, "seconds": existing[0]["parser"]["seconds"]}
        else:
            budget = PAPER_TIMEOUT - (perf_counter() - started)
            status = ({"status": "deferred_paper_budget"} if budget <= 0 else
                      run_chunk(pdf, part, pages, min(CHUNK_TIMEOUT, budget)) | {"cache_hit": False})
            if status["status"] == "complete":
                existing = read_saved_chunk(part, digest, pages)
                if existing is None:
                    raise ValueError(f"MinerU returned no usable checkpoint for {part}")
        item = {"pages_zero_based": pages, "path": str(part), **status}
        chunks.append(item)
        if existing is not None:
            completed.append(existing)
        atomic_json(directory / "checkpoint.json", {"paper_id": paper_id, "pdf_sha256": digest, "chunks": chunks,
                                                    "updated_utc": now(), "status": "running"})
        print(f"{split} {paper_id} pages {pages[0]+1}-{pages[-1]+1} {status['status']}", flush=True)
    document_path = None
    complete_pages = []
    if completed:
        first, first_raw = completed[0]
        raw_pages = [page for _, raw in completed for page in raw["pages"]]
        complete_pages = [page["page_idx"] for page in raw_pages]
        parser = {**first["parser"], "archive": None, "benchmark_profile": settings,
                  "chunk_archives": [str(Path(item["path"]) / "raw.zip") for item in chunks if item["status"] == "complete"],
                  "seconds": round(sum(item.get("seconds", 0.0) for item in chunks), 3)}
        combined = first_raw | {"pages": raw_pages}
        document_path = directory / "document.json"
        atomic_json(document_path, normalize_middle(combined, digest, pdf.name, first["pages"], parser))
    status = "complete" if len(complete_pages) == paper["pages"] else "partial" if complete_pages else "failed"
    result = {"paper_id": paper_id, "split": split, "pdf_path": str(pdf), "pdf_sha256": digest,
              "status": status, "completed_utc": now(), "document_path": str(document_path) if document_path else None,
              "document_sha256": file_digest(document_path) if document_path else None,
              "parser_profile": settings, "pages_expected": paper["pages"], "pages_complete": complete_pages,
              "chunks": chunks, "seconds": round(perf_counter() - started, 3)}
    atomic_json(directory / "checkpoint.json", result)
    return result


def safe_process(item, cache, settings):
    paper, split = item
    try:
        return process_paper(paper, split, cache, settings)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"{split} {paper['paper_id']} failed: {error}", flush=True)
        return {"paper_id": paper["paper_id"], "split": split, "status": "failed", "error": str(error),
                "pdf_sha256": paper["pdf_sha256"], "document_path": None, "parser_profile": settings,
                "pages_expected": paper["pages"], "pages_complete": [], "chunks": []}


def parse_dataset(manifest_path, index_path, cache, splits, workers):
    manifest = load_json(manifest_path)
    manifest_hash = file_digest(manifest_path)
    settings = profile()
    index = load_json(index_path) if index_path.is_file() else {"manifest_sha256": manifest_hash, "documents": {}}
    if index["manifest_sha256"] != manifest_hash:
        raise ValueError("A previous code run already used a different dataset manifest")
    cache.mkdir(exist_ok=True, parents=True)
    for split in splits:
        queue = [(paper, split) for paper in manifest["splits"][split]]
        with ThreadPoolExecutor(max_workers=workers) as scheduler:
            for row in scheduler.map(lambda item: safe_process(item, cache, settings), queue):
                index["documents"][row["paper_id"]] = row
                index["updated_utc"] = now()
                atomic_json(index_path, index)
    print(f"Completed benchmark queue: {index_path}", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--manifest", type=Path, default=OUT / "manifest.json")
    cli.add_argument("--index", type=Path, default=OUT / "parse_index.json")
    cli.add_argument("--cache", type=Path, default=CACHE)
    cli.add_argument("--splits", nargs="+", choices=("dev", "holdout"), default=("dev", "holdout"))
    cli.add_argument("--workers", type=int, choices=(1, 2), default=2)
    options = cli.parse_args()
    parse_dataset(options.manifest, options.index, options.cache, options.splits, options.workers)


if __name__ == "__main__":
    main()
