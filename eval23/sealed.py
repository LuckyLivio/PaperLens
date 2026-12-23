"""Cold process per track. Resume only an unmodified, contiguous prefix."""

import argparse
import gzip
import hashlib
import json
from contextlib import contextmanager

from eval22 import sealed, trial
from general_eval import run21
from research.fact_model import SMALL, active

from .corpus import BASE, LOCAL, OUT, ROOT, benchmark
from .trial import invoke

ARMS = ["v22", "single", "matrix", "one"]
SEAL = OUT / "seal.json"


def fingerprint():
    if sealed.fingerprint() != json.loads(sealed.FREEZE.read_text("utf8")):
        raise ValueError("Earlier experiment changed")
    data = BASE / "heldout"
    checks = [
        data / k
        for k in (
            "papers.jsonl",
            "questions.jsonl",
            "locators.jsonl",
            "manifest.json",
            "atoms.txt",
            "annotations.txt",
        )
    ]
    checks += [
        BASE / k
        for k in ("PROTOCOL.md", "corpus.py", "sealed.py", "trial.py", "prepare_audit.py", "report.py")
    ]
    checks += sorted((ROOT / "research").glob("matrix*.py"))
    hashes = {p.relative_to(ROOT).as_posix(): run21.digest(p) for p in checks}
    if (
        hashes["eval23/heldout/questions.jsonl"]
        != "d1f4a64408ca38b2621a7d494c8431ce9229fff7259e5dde299460563a4d6132"
        or hashes["eval23/heldout/papers.jsonl"]
        != "5be822d90993c06abb7497a738d0c5e92e39a03cf515af991c590d7a99465fa9"
    ):
        raise ValueError("Held-out data changed")
    return dict(baseline=run21.digest(sealed.FREEZE), hashes=hashes, model=SMALL, arms=ARMS, primary="matrix")


@contextmanager
def sources(mode):
    if mode == "heldout":
        with benchmark(mode) as data:
            yield data
    else:
        with sealed.benchmark("heldout" if mode == "reg73" else "regression") as data:
            yield data


def run(mode, resume):
    if active() != SMALL:
        raise ValueError("Wrong model")
    if json.loads(SEAL.read_text("utf8")) != fingerprint():
        raise ValueError("Seal invalid")
    seal = run21.digest(SEAL)
    out = OUT / (mode + ".jsonl.gz")
    log = LOCAL / (mode + ".jsonl")
    if out.exists() or (log.exists() and not resume):
        raise FileExistsError("Results already present")
    prev = sealed.records(log) if log.exists() else []
    methods = ARMS if mode == "heldout" else ["matrix"]
    import torch

    with (
        sources(mode) as (qs, docs, pool, score),
        log.open("a" if resume else "x", encoding="utf8", newline="\n") as f,
    ):
        order = [
            (q, arm)
            for i, q in enumerate(qs)
            for arm in methods[i % len(methods) :] + methods[: i % len(methods)]
        ]
        assert len(order) == {"heldout": 240, "reg73": 73, "reg60": 60}[mode]
        for n, (q, arm) in enumerate(order):
            if n < len(prev):
                if (prev[n]["id"], prev[n]["arm"], prev[n]["seal"]) != (q["id"], arm, seal):
                    raise ValueError("Non-prefix resume")
                continue
            row = invoke(q["topic"], arm, docs, pool)
            row = trial.grade(q, row, score)
            row.update(
                arm=arm,
                seal=seal,
                peak_MiB=round(torch.cuda.max_memory_allocated() / 1024**2),
                cold=n == len(prev),
            )
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f, flush=True)
            print(
                mode,
                n + 1,
                len(order),
                arm,
                round(row["seconds"], 2),
                row["peak_MiB"],
                len(row["warnings"]),
                flush=True,
            )
    if len(sealed.records(log)) != len(order):
        raise ValueError("Incorrect run length")
    with out.open("xb") as f:
        f.write(gzip.compress(log.read_bytes(), mtime=0))
    print(out.name, hashlib.sha256(out.read_bytes()).hexdigest())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["seal", "check", "heldout", "reg73", "reg60"])
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.mode == "seal":
        value = fingerprint()
        with SEAL.open("x", encoding="utf8", newline="\n") as f:
            print(json.dumps(value, indent=2), file=f)
    elif args.mode == "check":
        if fingerprint() != json.loads(SEAL.read_text("utf8")):
            raise ValueError("Changes detected")
        print("OK", run21.digest(SEAL))
    else:
        run(args.mode, args.resume)


if __name__ == "__main__":
    main()
