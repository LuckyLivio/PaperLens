"""Replay the 2.5 upload parser on the same public PDF bytes, entirely offline."""

from __future__ import annotations

import gzip
import hashlib
import importlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pymupdf

from .api import HERE, LOCAL, SOURCE, sealed_rows

BASELINE = "140ed912be6e5b423c328db1485aeacca9f8389f"
PACKAGE = "paperlens_parser_25"
OUTPUT = LOCAL / "product.jsonl.gz"


def replay(temp):
    # Isolate the public study's output. Do not touch the project database or
    # the library used by the running application. Use the exact historical
    # parsing functions even after the primary branch updates these modules.
    package = temp / PACKAGE
    package.mkdir()
    for name in ("__init__", "documents", "tables"):
        original = subprocess.check_output(
            ["git", "show", f"{BASELINE}:research/{name}.py"], cwd=HERE.parents[1]
        )
        (package / f"{name}.py").write_bytes(original)
    sys.path.insert(0, str(temp))
    try:
        docs = importlib.import_module(f"{PACKAGE}.documents")
        docs.HOME = temp / "library"
        if not docs.HOME.resolve().is_relative_to(LOCAL.resolve()):
            raise ValueError("Parser output is outside the isolated audit directory")
        for paper in sealed_rows("papers.jsonl"):
            pid = paper["id"]
            source = (SOURCE / f"{pid}.pdf").read_bytes()
            if hashlib.sha256(source).hexdigest() != paper["sha256"]:
                raise ValueError(pid)
            destination = docs.pdf_path("0" * 32, paper["sha256"])
            if not destination.resolve().is_relative_to(docs.HOME.resolve()) or destination.exists():
                raise ValueError("Unexpected write target for the isolated parser")
            data = docs.ingest("0" * 32, source, pid + ".pdf", meta={"id": pid})
            if destination.read_bytes() != source:
                raise ValueError(f"Parser did not write expected bytes to the isolated library for {pid}")
            rows = data["blocks"]
            print(pid, len(rows), sum(b["kind"] == "table" for b in rows), flush=True)
            yield {
                "id": pid,
                "sha256": data["digest"],
                "git": BASELINE,
                "pymupdf": pymupdf.VersionBind,
                "blocks": rows,
            }
    finally:
        sys.path.remove(str(temp))
        for module in tuple(sys.modules):
            if module == PACKAGE or module.startswith(PACKAGE + "."):
                del sys.modules[module]


def main():
    LOCAL.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=LOCAL) as temp:
        serialized = b"".join(
            (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
            for row in replay(Path(temp))
        )
    if OUTPUT.exists():
        if gzip.decompress(OUTPUT.read_bytes()) != serialized:
            raise ValueError("Product parser replay drifted. Preserve prior cache and inspect.")
    else:
        with OUTPUT.open("xb") as output:
            output.write(gzip.compress(serialized, mtime=0))
    print("Product data", hashlib.sha256(serialized).hexdigest())


if __name__ == "__main__":
    main()
