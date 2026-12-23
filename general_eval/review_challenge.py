"""One independent comparison of the opt-in writer on a separate, sealed corpus."""

import argparse
import importlib.util
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from .review_dev import compare
from .run21 import BASE, OUT, ROOT, corpus, digest, fingerprints


def locked():
    assert fingerprints() == json.loads((OUT / "freeze.json").read_text())
    return {
        p.relative_to(ROOT).as_posix(): digest(p)
        for p in [
            BASE / "challenge_papers.jsonl",
            BASE / "challenge.jsonl",
            BASE / "review_dev.py",
            BASE / "review_challenge.py",
            BASE / "review_protocol.md",
            ROOT / "research/review.py",
            OUT / "freeze.json",
        ]
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--freeze", action="store_true")
    args = cli.parse_args()
    name = "review-challenge"
    lock = OUT / "review-freeze.json"
    if args.freeze:
        hashes = locked()
        with lock.open("x", encoding="utf8") as f:
            json.dump(hashes, f, indent=2)
            f.write("\n")
        return
    assert locked() == json.loads(lock.read_text())
    qs = [json.loads(t) for t in (BASE / "challenge.jsonl").read_text("utf8").splitlines()]
    papers, pool = corpus("challenge")
    earlier = {p["id"] for split in ("dev", "test") for p in corpus(split)[0]}
    assert not earlier.intersection(p["id"] for p in papers)
    assert len({q["id"] for q in qs}) == len(qs)
    folder = ROOT / ".local" / "agent21"
    folder.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=folder) as work:
        # metrics.py accepts two literal split names. Use an isolated copy and change only
        # that routing prefix; the real IDs stay in the result rows. No patching of metrics.
        shutil.copyfile(BASE / "challenge_papers.jsonl", Path(work) / "dev_papers.jsonl")
        path = Path(work) / "metrics.py"
        shutil.copyfile(BASE / "metrics.py", path)
        spec = importlib.util.spec_from_file_location("independent_metrics", path)
        separate = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(separate)

        def score(q, evidence, items):
            return separate.score(q | {"id": "dev-" + q["id"]}, evidence, items)

        for q in qs:
            counts = score(q, pool, [])["counts"]
            assert counts["retrieved"] == len(q["refs"]), q["id"]
        compare(qs, papers, pool, folder / (name + ".jsonl"), OUT / name, score)


if __name__ == "__main__":
    main()
