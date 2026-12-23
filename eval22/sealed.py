"""Precommitted, single-pass local comparisons. Only the scorer sees labels and source annotations."""

import argparse
import gzip
import hashlib
import importlib.util
import json
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from general_eval import run21
from general_eval.review_challenge import locked
from research.documents import key
from research.fact_model import SMALL, active

from .trial import BASE, OUT, grade, invoke

ROOT = BASE.parent
LOCAL = ROOT / ".local/agent22"
DATA = BASE / "heldout"
FREEZE = OUT / "seal.json"
ARMS = ("v21", "single", "fixed", "full")
DEFAULT = "fixed"


def records(path):
    return [json.loads(s) for s in path.read_text("utf8").splitlines() if s]


def fingerprint():
    checks = locked()
    if checks != json.loads((run21.OUT / "review-freeze.json").read_text()):
        raise ValueError("Old regressions changed")
    paths = [
        ROOT / "research" / (k + ".py")
        for k in (
            "slots",
            "quality",
            "inquiry",
            "facts",
            "field_scan",
            "fact_model",
            "grounding",
            "documents",
            "checks",
            "reading",
            "tables",
        )
    ] + [
        BASE / k
        for k in (
            "PROTOCOL.md",
            "trial.py",
            "sealed.py",
            "report.py",
            "prepare_audit.py",
            "scholar22.py",
            "scholar22_manifest.json",
        )
    ]
    paths += [DATA / n for n in ("questions.jsonl", "papers.jsonl", "manifest.json", "locators.jsonl")]
    dig = {p.relative_to(ROOT).as_posix(): run21.digest(p) for p in paths}
    if (
        dig["eval22/heldout/questions.jsonl"]
        != "86234db85808f130d1668ccdb554367603e0a36256e0ff53f18160c1053babd8"
        or dig["eval22/heldout/papers.jsonl"]
        != "1a3c6500528996b8f5846f50d2e5f89568bb25fbf8fee1c28cd4ca06c57a9cd8"
    ):
        raise ValueError("Held-out input changed")
    return dict(hashes=checks | run21.fingerprints() | dig, arms=list(ARMS), primary=DEFAULT, model=SMALL)


def build_pool(source):
    papers, rows = [], []
    occurrences = {}
    for p in records(source):
        pid = p["id"]
        papers.append({"id": pid, "title": p["title"]})
        for b in p["blocks"]:
            # Only the page, kind and source text are exposed. No gold occurrence indicators.
            anchor = key(pid, b["page"], b["text"])
            n = occurrences.get(anchor, 0)
            occurrences[anchor] = n + 1
            rows.append(
                dict(
                    id=anchor if n == 0 else key(anchor, n),
                    paper_id=pid,
                    version=1,
                    publisher_excerpt=True,
                    page=b["page"],
                    text=b["text"],
                    kind=b["kind"],
                )
            )
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate block identity")
    return papers, rows


@contextmanager
def benchmark(mode):
    if mode == "regression":
        yield records(run21.BASE / "test.jsonl"), *run21.corpus("test"), run21.score
        return
    source = DATA / "papers.jsonl"
    with TemporaryDirectory(dir=LOCAL) as temp:
        root = Path(temp)
        shutil.copyfile(source, root / "dev_papers.jsonl")
        shutil.copyfile(run21.BASE / "metrics.py", root / "metrics.py")
        spec = importlib.util.spec_from_file_location("isolated_metrics", root / "metrics.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        def scorer(q, ev, claims):
            return mod.score(q | dict(id="dev-" + q["id"]), ev, claims)

        qs = records(DATA / "questions.jsonl")
        docs, cards = build_pool(source)
        if len(qs) != 73 or len(docs) != 48 or len(cards) != 2688:
            raise ValueError("Unexpected size")
        yield qs, docs, cards, scorer


def ordered(mode):
    if mode == "scholar":
        from .scholar22 import batches

        for papers, pool, q in batches():
            yield q, DEFAULT, papers, pool, None, None
        return
    with benchmark(mode) as (qs, papers, pool, scorer):
        archived = {}
        methods = ARMS
        if mode == "regression":
            with gzip.open(run21.OUT / "test.jsonl.gz", "rt", encoding="utf8") as src:
                archived = {r["id"]: r for r in map(json.loads, src) if r["arm"] == "full"}
            if len(archived) != len(qs):
                raise ValueError("Archived rows missing")
            methods = ("v21", DEFAULT)
        for i, q in enumerate(qs):
            shift = i % len(methods)
            for arm in methods[shift:] + methods[:shift]:
                prior = archived[q["id"]] if archived and arm == "v21" else None
                yield q, arm, papers, pool, scorer, prior


def experiment(mode, resume):
    if active() != SMALL:
        raise ValueError("Paired evaluation requires the same small model for every arm")
    if json.loads(FREEZE.read_text()) != fingerprint():
        raise ValueError("Frozen protocol or implementation changed")
    seal = run21.digest(FREEZE)
    log = LOCAL / (mode + ".jsonl")
    output = OUT / (mode + ".jsonl.gz")
    if output.exists() or (log.exists() and not resume):
        raise FileExistsError("A run is already recorded")
    prior = records(log) if log.exists() else []
    total = {"heldout": 73 * len(ARMS), "regression": 120, "scholar": 5}[mode]
    with log.open("a" if resume else "x", encoding="utf8", newline="\n") as f:
        for n, (q, arm, papers, pool, scorer, archived) in enumerate(ordered(mode)):
            if n < len(prior):
                if (prior[n]["id"], prior[n]["arm"], prior[n]["seal"]) != (q["id"], arm, seal):
                    raise ValueError("Not a prefix of the frozen run")
                continue
            row = archived or invoke(q["topic"], arm, papers, pool)
            if scorer:
                row = grade(q, row, scorer)
            row.update(arm=arm, id=q["id"], seal=seal, archived=bool(archived))
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            f.flush()
            print(mode, n + 1, "/", total, round(row["seconds"], 3), len(row["warnings"]), flush=True)
    if len(records(log)) != total:
        raise ValueError("Incomplete pass")
    if mode != "scholar":
        with output.open("xb") as f:
            f.write(gzip.compress(log.read_bytes(), mtime=0))
        print(output.name, hashlib.sha256(output.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["freeze", "check", "heldout", "regression", "scholar"])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    LOCAL.mkdir(parents=True, exist_ok=True)
    if args.mode == "freeze":
        record = fingerprint()
        with FREEZE.open("x", encoding="utf8", newline="\n") as f:
            f.write(json.dumps(record, indent=2) + "\n")
    elif args.mode == "check":
        info = fingerprint()
        if FREEZE.exists() and json.loads(FREEZE.read_text()) != info:
            raise ValueError("Changed after freezing")
        print(len(info["hashes"]), "checked files")
    else:
        experiment(args.mode, args.resume)


if __name__ == "__main__":
    main()
