"""Reject changes to study inputs, rules or anchored historical code."""

import hashlib
import json
import sys

from eval24 import seal as old

from .corpus import BASE, OUT, ROOT

PRIMARY = "layer"
SEAL = OUT / "seal.json"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fingerprint():
    from research.compose25 import MAX_CALLS, MAX_OUTPUT, TOTAL
    from research.strong_runtime import CTX, MODEL

    from .trial import ARMS

    inputs = [
        p
        for p in (BASE / "heldout").iterdir()
        if p.is_file() and p.suffix in (".json", ".jsonl", ".txt", ".py")
    ]
    inputs += [
        BASE / name
        for name in ("PROTOCOL.md", "CHOICE.md", "seal.py", "trial.py", "corpus.py", "report.py", "audit.py")
    ]
    inputs += list((ROOT / "research").glob("*25.py"))
    inputs += [
        ROOT / "research/live_sources.py",
        ROOT / "general_eval/metrics.py",
        ROOT / "eval22/report.py",
        ROOT / "eval24/report.py",
    ]
    return dict(
        previous=old.check(),
        primary=PRIMARY,
        policies=ARMS,
        model=MODEL,
        context=CTX,
        max_calls=MAX_CALLS,
        output=MAX_OUTPUT,
        total=TOTAL,
        files={p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(inputs)},
    )


def check():
    if SEAL.read_text("utf8") != json.dumps(fingerprint(), indent=2) + "\n":
        raise ValueError("Changed 2.5 inputs")
    return digest(SEAL)


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        data = fingerprint()
        with SEAL.open("x", encoding="utf8", newline="\n") as f:
            print(json.dumps(data, indent=2), file=f)
    print(check())
