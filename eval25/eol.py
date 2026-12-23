"""Reconstruct exact line endings of sealed files normalized by Git on a fresh checkout."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "eval24/report.py",
    "eval24/corpus.py",
    "general_eval/metrics.py",
    "eval24/heldout/joss_records.json",
    "eval24/heldout/sources.py",
    "eval25/PROTOCOL.md",
)


def exact(content, digest):
    lf = content.replace(b"\r\n", b"\n")
    for candidate in (content, lf, lf.replace(b"\n", b"\r\n"), lf.removesuffix(b"\n") + b"\r\n"):
        if hashlib.sha256(candidate).hexdigest() == digest:
            if candidate.replace(b"\r\n", b"\n") != lf:
                break
            return candidate
    raise ValueError("Content differs beyond EOL, refusing to modify it")


def check(apply=False):
    expected = {}
    for version, key in [(24, "hashes"), (25, "files")]:
        expected.update(json.loads((ROOT / f"artifacts/agent{version}/seal.json").read_text("utf8"))[key])
    edits = []
    for name in FILES:
        path = ROOT / name
        if path.resolve() != path or not path.is_file():
            raise ValueError(name)
        before = path.read_bytes()
        target = exact(before, expected[name])
        assert exact(target.replace(b"\r\n", b"\n"), expected[name]) == target
        if target != before:
            edits.append((path, before, target))
    for path, before, target in edits:
        print("Restore" if apply else "Needs EOL restore:", path.relative_to(ROOT))
        if apply:
            if path.read_bytes() != before:
                raise ValueError("File changed during preflight")
            path.write_bytes(target)
    print(len(edits), "line-ending differences")
    return bool(edits)


if __name__ == "__main__":
    if sys.argv[1:] == ["--apply"]:
        check(True)
    elif not sys.argv[1:]:
        sys.exit(int(check()))
    else:
        raise SystemExit("Use no options for a dry run or --apply for exact EOL restoration")
