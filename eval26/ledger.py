"""Append-only local journals. Write each observation before advancing the cursor."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import subprocess
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / ".local/agent26"
OUT = ROOT / "artifacts/agent26"
LOG = ROOT / "AGENT26_EXPERIMENTS.jsonl"
for folder in (LOCAL, OUT):
    folder.mkdir(exist_ok=True, parents=True)


def read(path):
    path = Path(path)
    with (gzip.open if path.suffix == ".gz" else open)(
        path, "rt", encoding="utf-8-sig"
    ) as source:
        return [json.loads(line) for line in source if line.strip()]


def pack(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def revision():
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()


def event(tag, status, **details):
    line = dict(
        id=tag,
        utc=datetime.now(UTC).isoformat(timespec="seconds"),
        git=revision(),
        status=status,
        **details,
    )
    with LOG.open("a", encoding="utf8", newline="\n") as stream:
        print(pack(line), file=stream, flush=True)


@contextmanager
def experiment(tag, keys, config, *, resume=False, archive=True):
    """No resampling on poor scores. Only recover a prefix with matching inputs."""
    if not re.fullmatch(r"26-[A-Za-z0-9_-]+", tag):
        raise ValueError(tag)
    journal = LOCAL / (tag + ".jsonl")
    result = OUT / (tag + ".jsonl.gz")
    descriptor = LOCAL / (tag + ".json")
    if result.exists() or (not resume and (journal.exists() or descriptor.exists())):
        raise FileExistsError(tag)
    keys = list(keys)
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate keys")
    meta = {"config": config, "keys": keys}
    if resume:
        if json.loads(descriptor.read_bytes()) != meta:
            raise ValueError("Cannot resume a changed configuration")
    else:
        with descriptor.open("x", encoding="utf8") as out:
            out.write(pack(meta))
    prior = read(journal) if journal.exists() else []
    done = [x["id"] for x in prior]
    if done != keys[: len(done)]:
        raise ValueError("Journal is not a valid prefix")
    started = perf_counter()
    event(
        tag,
        "resume" if resume else "start",
        n=len(keys),
        prefix=len(prior),
        config=config,
    )
    try:
        with journal.open("a" if resume else "x", encoding="utf8", newline="\n") as f:

            def save(row):
                if row["id"] != keys[len(done)]:
                    raise ValueError("Question order changed")
                print(pack(row), file=f, flush=True)
                os.fsync(f.fileno())
                done.append(row["id"])
                print(
                    tag,
                    len(done),
                    "/",
                    len(keys),
                    row["id"],
                    round(row.get("seconds", 0), 2),
                    row.get("device_MiB", ""),
                    row.get("warnings", []),
                    flush=True,
                )

            yield len(prior), save
        if done != keys:
            raise RuntimeError("Unfinished run")
        if archive:
            with result.open("xb") as stream:
                stream.write(
                    gzip.compress(journal.read_bytes(), compresslevel=6, mtime=0)
                )
        records = read(journal)
        event(
            tag,
            "completed",
            n=len(done),
            wall_s=round(perf_counter() - started, 3),
            max_device_sample_MiB=max(
                (r.get("device_MiB", 0) for r in records), default=0
            ),
            journal_sha256=sha(journal),
            archive_sha256=sha(result) if archive else None,
        )
    except BaseException as error:
        event(
            tag,
            "interrupted",
            n=len(done),
            wall_s=round(perf_counter() - started, 3),
            error=type(error).__name__,
        )
        raise
