"""Read-only replay. Uses neither the model nor an external service."""

from __future__ import annotations

import json
import tempfile
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from . import audit, report, seal
from .corpus import LOCAL, OUT, rows


def verify():
    token = seal.check()
    checksums = json.loads((OUT / "checksums.json").read_text("utf8"))
    current = artifacts()
    if set(checksums) != set(current):
        raise ValueError("Study inventory changed")
    for name, digest in checksums.items():
        if digest != current[name]:
            raise ValueError("Changed artifact " + name)
    # Compare the complete machine-readable report rather than rounded headline rates.
    with tempfile.TemporaryDirectory(dir=LOCAL) as name, redirect_stdout(StringIO()):
        folder = Path(name)
        report.report("heldout", "heldout", folder)
        for file in folder.iterdir():
            if file.suffix in (".md", ".json", ".csv"):
                if file.read_text("utf-8-sig") != (OUT / "report" / file.name).read_text("utf-8-sig"):
                    raise ValueError("Replay mismatch " + file.name)
    study = json.loads((OUT / "semantic.json").read_text("utf8"))
    if study != audit.summarize():
        raise ValueError("Anonymous decisions or summary changed")
    print(
        token,
        len(rows(OUT / "heldout.jsonl.gz")),
        "paired experiment rows,",
        len(rows(OUT / "anonymous-decisions.jsonl")),
        "masked records checked",
    )


def artifacts():
    names = [
        "seal.json",
        "heldout-retrieve.jsonl.gz",
        "heldout-writer.jsonl.gz",
        "heldout.jsonl.gz",
        "audit-key.json",
        "anonymous-decisions.jsonl",
        "semantic.json",
    ]
    return {name: seal.digest(OUT / name) for name in names}


if __name__ == "__main__":
    verify()
