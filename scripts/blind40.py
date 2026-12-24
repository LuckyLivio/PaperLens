"""Single locked, local-only PaperLens 4.0 holdout replay. Generation has no label input."""

from __future__ import annotations

import argparse
import ast
import base64
import contextlib
import functools
import gzip
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / ".local" / "agent40" / "blind"
INPUTS = BASE / "inputs"
RUN = BASE / "run"
ARCHIVE = RUN / "archive"
TAG = "26-BLIND40"
NAMESPACE = "blind40-final"
MANIFEST = "c458a2755592253ad55b7fe71d7404b2c81a680898c240ff06aa9737c1b1b0a0"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_lines(path):
    return [json.loads(b) for b in path.read_bytes().splitlines() if b.strip()]


def check_profile(profile):
    policy = ROOT / "research" / "accuracy" / "policy.py"
    versions = {
        v.value
        for v in ast.walk(ast.parse(policy.read_text("utf-8")))
        if isinstance(v, ast.Constant) and isinstance(v.value, str)
    }
    if not re.fullmatch("accuracy-40[a-z0-9]+", profile) or profile not in versions:
        raise ValueError("Select an installed 4.0 profile explicitly")


def validate_input(profile):
    check_profile(profile)
    path = BASE / "manifest.json"
    if sha(path) != MANIFEST:
        raise ValueError("Different holdout manifest")
    manifest = json.loads(path.read_bytes())
    for name in ("papers.jsonl", "prompts.jsonl"):
        if sha(INPUTS / name) != manifest["sha256"]["inputs/" + name]:
            raise ValueError("Changed holdout input")
    for name, expected in manifest["history_sha256"].items():
        if sha(ROOT / name) != expected:
            raise ValueError("Family exclusion inventory changed")
    docs = read_lines(INPUTS / "papers.jsonl")
    files = {}
    for doc in docs:
        pid = doc["id"]
        if not re.fullmatch("b40-[a-f0-9]{10}", pid):
            raise ValueError("Invalid document ID")
        pdf = INPUTS / f"{pid}.pdf"
        if pdf.resolve().parent != INPUTS.resolve() or sha(pdf) != doc["sha256"]:
            raise ValueError("Document digest mismatch")
        files[pid] = (pdf, doc["sha256"])
    if len(files) != len(docs) or len(files) != manifest["n_papers"]:
        raise ValueError("Duplicate or missing document")
    projected(manifest, files)
    return manifest, files


def projected(manifest, files):
    requests = read_lines(INPUTS / "prompts.jsonl")
    if len(requests) != manifest["n"] or any(
        set(q) != {"id", "topic", "paper_ids"}
        or q["id"] != f"blind40-{i:02d}"
        or not 0 < len(q["topic"]) <= 512
        or len(q["paper_ids"]) != 3
        or len(set(q["paper_ids"])) != 3
        or not set(q["paper_ids"]) <= set(files)
        for i, q in enumerate(requests, 1)
    ):
        raise ValueError("Input projection failed")
    return requests


def code_seal(profile):
    paths = [
        ROOT / "scripts" / "blind40.py",
        ROOT / "scripts" / "fetch_accuracy.py",
        ROOT / "scripts" / "fetch_strong.py",
        ROOT / "requirements-agent.lock.txt",
        BASE / "review.py",
        BASE / "PROTOCOL.md",
    ]
    for package in ("eval26", "research", "paperlens"):
        paths.extend(sorted((ROOT / package).rglob("*.py")))
    return {
        "manifest": MANIFEST,
        "tag": TAG,
        "profile": profile,
        "git": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "files": {p.relative_to(ROOT).as_posix(): sha(p) for p in paths},
    }


def weight_seal():
    from scripts.fetch_accuracy import MODELS, directory

    checks = {}
    for family in ("gemma", "xnli"):
        for name, (size, expected) in MODELS[family][2].items():
            path = directory(family) / name
            if path.stat().st_size != size or sha(path) != expected:
                raise ValueError("Reader or verifier weight mismatch")
            checks[path.relative_to(ROOT).as_posix()] = expected
    cache = ROOT / ".local/cache/models"
    families = [list(cache.glob(p)) for p in ("Qwen3-Embedding-*", "Qwen3-Reranker-*")]
    if not all(families):
        raise FileNotFoundError("Missing frozen embedding or cross-encoder")
    for folder in (
        ROOT / ".local/agent26/rank/full",
        ROOT / "artifacts/v2/models",
        *families[0],
        *families[1],
    ):
        for path in sorted(folder.iterdir()):
            if path.suffix in {".safetensors", ".json", ".pt"}:
                checks[path.relative_to(ROOT).as_posix()] = sha(path)
    binary = ROOT / ".local/agent24/bin/llama-server.exe"
    for path in [binary, *sorted(binary.parent.glob("*.dll"))]:
        checks[path.relative_to(ROOT).as_posix()] = sha(path)
    return checks


def fingerprint(seal):
    # A documentation commit can move HEAD without changing the inference inputs.
    content = {k: v for k, v in seal.items() if k != "git"}
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


class NextQuestion(Exception):
    """The native session closed on a recorded HTTP refusal."""


def durable_experiment(ledger, inputs):
    """Keep immutable native rows, including failures outside the product workflow."""
    from httpx import HTTPStatusError

    rows = RUN / "rows"
    rows.mkdir(exist_ok=True)

    @contextlib.contextmanager
    def observed(tag, keys, config, **options):
        with ledger.experiment(tag, keys, config, **options) as (index, save):
            prior = ledger.read(RUN / f"{tag}.jsonl")
            if len(prior) != index:
                raise ValueError("Native journal changed")

            def path(i):
                return rows / (keys[i] + ".json")

            for i, row in enumerate(prior):
                if path(i).read_bytes() != ledger.pack(row).encode("utf8"):
                    raise ValueError("Previously archived native row changed")
            # If the original journal write was interrupted, only replay its exact
            # durable row. Do not submit that question to the workbench a second time.
            while index < len(keys) and path(index).exists():
                save(json.loads(path(index).read_bytes()))
                index += 1

            def keep(row):
                nonlocal index
                if row["id"] != keys[index] or row["topic"] != inputs[index]["topic"]:
                    raise ValueError("Unexpected native answer")
                pending = rows / (keys[index] + ".pending")
                with pending.open("wb") as out:
                    out.write(ledger.pack(row).encode("utf8"))
                    out.flush()
                    os.fsync(out.fileno())
                # Atomic, with no replacement of a finished row on Windows.
                pending.rename(path(index))
                save(row)
                index += 1

            try:
                yield index, keep
            except (HTTPStatusError, TimeoutError) as exc:
                if index >= len(keys):
                    raise
                receipt = RUN / "receipts" / tag / f"{index}.json"
                if not receipt.exists():
                    raise
                ref = json.loads(receipt.read_bytes())
                if ref["id"] != keys[index]:
                    raise ValueError("Failure not bound to current question") from exc
                if isinstance(exc, HTTPStatusError):
                    req = exc.request
                    path_prefix = "/api/research/projects/" + ref["project"] + "/"
                    if req.method != "POST" or req.url.path not in {
                        path_prefix + "papers",
                        path_prefix + "run",
                    }:
                        raise
                    failure = {
                        "stage": req.url.path.rsplit("/", 1)[-1],
                        "http": exc.response.status_code,
                        "response_b64": base64.b64encode(exc.response.content).decode(
                            "ascii"
                        ),
                    }
                elif str(exc) == "Job did not reach a terminal state":
                    failure = {"stage": "wait", "timeout_seconds": 720}
                else:
                    raise
                keep(
                    {
                        "id": keys[index],
                        "topic": inputs[index]["topic"],
                        "requested_paper_ids": inputs[index]["paper_ids"],
                        "project": ref["project"],
                        "status": "failed",
                        "error": type(exc).__name__,
                        "failure": failure,
                        "mapping": {},
                        "insights": [],
                        "evidence": [],
                    }
                )
                if isinstance(exc, TimeoutError):
                    exc.add_note(
                        "Timeout recorded. Check GPU and database before --resume"
                    )
                    raise
                if index < len(keys):
                    raise NextQuestion from exc

    return observed


def record_pages(collect):
    """Record the actual source locations without changing generation or selection."""

    def observed(project, version, store, notes):
        row = collect(project, version, store, notes)
        row["source_locations"] = {
            card["id"]: [card["paper_id"], card.get("page")]
            for card in project.get("evidence", []) or []
        }
        return row

    return observed


def replay(profile, manifest, files, *, resume, expect=None):
    from eval26 import database, lab, ledger, native

    requests = projected(manifest, files)
    archive = ARCHIVE / f"{TAG}.jsonl.gz"
    if (RUN / "finished.json").exists() or (not resume and archive.exists()):
        raise FileExistsError("A completed holdout can never be submitted again")
    if "PAPERLENS_RERANKER_DIR" in os.environ:
        raise ValueError("Use the original reranker with no external override")
    seal = code_seal(profile) | {"weights": weight_seal()}
    if expect and fingerprint(seal) != expect:
        raise ValueError(
            "The requested code or model fingerprint changed before launch"
        )
    lock = RUN / "attempt.json"
    if resume:
        frozen = json.loads(lock.read_bytes())
        if frozen != seal | {"git": frozen["git"]}:
            raise ValueError("Only the same code, models and profile may resume")
    else:
        with database.connect_private() as conn:
            if (
                conn.execute(
                    "SELECT to_regnamespace(%s)",
                    ("lab26_" + NAMESPACE.replace("-", "_"),),
                ).fetchone()[0]
                is not None
            ):
                raise ValueError("Final evaluation schema already exists")
        with lock.open("x", encoding="utf8") as stream:
            json.dump(seal, stream, sort_keys=True, indent=2)
    ARCHIVE.mkdir(exist_ok=True)
    # Keep the already-configured loopback PG server and frozen weight cache.
    # All per-attempt paths are process-local and outside tracked directories.
    ledger.LOCAL = lab.LOCAL = native.LOCAL = RUN
    ledger.LOG = RUN / "events.jsonl"
    ledger.OUT = ARCHIVE
    native.collect = record_pages(native.collect)
    native.experiment = durable_experiment(ledger, requests)
    # An explicit HTTP failure closes the TestClient. Reuse the same lab and DB
    # namespace on the next request, without re-importing the workbench.
    native.configure = functools.lru_cache(maxsize=1)(native.configure)
    meta = RUN / f"{TAG}.json"
    if not archive.exists():
        with (
            (RUN / "native.log").open("a", encoding="utf8", buffering=1) as log,
            contextlib.redirect_stdout(log),
            contextlib.redirect_stderr(log),
        ):
            for _ in range(len(requests) + 1):
                try:
                    native.evaluate(
                        TAG,
                        "2.6",
                        requests,
                        files,
                        namespace=NAMESPACE,
                        role="holdout",
                        options={"accuracy_profile": profile, "ranker": "paperrank"},
                        resume=resume and meta.exists(),
                    )
                    break
                except NextQuestion:
                    resume = True
            else:
                raise RuntimeError("Unexpected failure accounting state")
    if code_seal(profile)["files"] != seal["files"] or weight_seal() != seal["weights"]:
        raise ValueError("Code changed during final evaluation")
    journal = RUN / f"{TAG}.jsonl"
    logs = ledger.read(ledger.LOG)
    if (
        gzip.decompress(archive.read_bytes()) != journal.read_bytes()
        or [r["id"] for r in ledger.read(journal)] != [q["id"] for q in requests]
        or not logs
        or logs[-1]["status"] != "completed"
        or sha(journal) != logs[-1]["journal_sha256"]
        or sha(archive) != logs[-1]["archive_sha256"]
    ):
        raise ValueError("Final journal digest mismatch")
    row_digests = {}
    for row in ledger.read(journal):
        path = RUN / "rows" / (row["id"] + ".json")
        if path.read_bytes() != ledger.pack(row).encode("utf8"):
            raise ValueError("Native archive row mismatch")
        row_digests[path.name] = sha(path)
    with (RUN / "finished.json").open("x", encoding="utf8") as stream:
        json.dump(
            {"attempt": sha(lock), "archive": sha(archive), "rows": row_digests}, stream
        )
    print("Completed", manifest["n"], "questions, archive SHA256", sha(archive))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--expect", help="Expected fingerprint from --check-code")
    group = parser.add_mutually_exclusive_group(required=True)
    for action in ("check", "check-code", "run", "resume"):
        group.add_argument("--" + action, action="store_true")
    args = parser.parse_args()
    if args.check_code:
        check_profile(args.profile)
        print(fingerprint(code_seal(args.profile) | {"weights": weight_seal()}))
        return
    manifest, files = validate_input(args.profile)
    if args.check:
        print("Verified", manifest["n"], "inputs,", len(files), "PDFs.", MANIFEST)
        print("Code files", len(code_seal(args.profile)["files"]))
        print("Attempt exists:", (RUN / "attempt.json").exists())
        return
    # An OS lock prevents a concurrent resume. Windows releases it after an interruption.
    import msvcrt

    RUN.mkdir(exist_ok=True)
    with (RUN / "exclusive.lock").open("a+b") as guard:
        guard.seek(0)
        msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
        replay(args.profile, manifest, files, resume=args.resume, expect=args.expect)


if __name__ == "__main__":
    main()
