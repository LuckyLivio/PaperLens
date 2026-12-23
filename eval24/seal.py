"""Freeze and validate model, policies, scoring, reviewed inputs and historical dependencies."""

import json
import sys

from eval23 import sealed as previous
from research import strong_project as production
from research import strong_runtime as runtime
from scripts.fetch_strong import ASSETS

from .corpus import BASE, OUT, ROOT
from .trial import digest

MANIFEST = "a250edd31a84e2482f49313d4135781ef9940d3df196c4299ac94298cc43877a"
SEAL = OUT / "seal.json"
PRIMARY = (
    production.POLICY
    if production.POLICY == "focus"
    else (
        ("read" if production.POLICY == "read" else "oss")
        + ("-pages" if production.EXPAND else "")
        + ("-guided" if production.POLICY == "guided" else "")
    )
)
ARMS = {
    "matrix": ["matrix"],
    "small": ["small"],
    "oss": list(dict.fromkeys(["oss", "oss-guided", "read", PRIMARY])),
}


def fp():
    frozen = json.loads(previous.SEAL.read_text("utf8"))
    if frozen != previous.fingerprint():
        raise ValueError("Historical inputs changed")
    if digest(BASE / "heldout/manifest.json") != MANIFEST:
        raise ValueError("Data seal changed")
    files = [
        BASE / f
        for f in [
            "PROTOCOL.md",
            "CHOICE.md",
            "audit.py",
            "trial.py",
            "screen.py",
            "report.py",
            "corpus.py",
            "seal.py",
        ]
    ]
    files += sorted((ROOT / "research").glob("strong*.py"))
    files += [
        ROOT / "research/project_matrix.py",
        ROOT / "scripts/fetch_strong.py",
        ROOT / "general_eval/metrics.py",
        ROOT / "eval23/trial.py",
    ]
    files += sorted(
        p
        for p in (BASE / "heldout").iterdir()
        if p.is_file() and p.suffix in {".txt", ".json", ".jsonl", ".py"}
    )
    return dict(
        previous=digest(previous.SEAL),
        assets=ASSETS,
        primary=PRIMARY,
        arms=ARMS,
        context=runtime.CTX,
        cap=runtime.OUTPUT,
        effort=runtime.EFFORT,
        hashes={p.relative_to(ROOT).as_posix(): digest(p) for p in files},
    )


def check():
    if SEAL.read_text("utf8") != json.dumps(fp(), indent=2) + "\n":
        raise ValueError("2.4 experiment fingerprint changed")
    return digest(SEAL)


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        data = fp()
        with SEAL.open("x", encoding="utf8", newline="\n") as f:
            print(json.dumps(data, indent=2), file=f)
    print(check())
