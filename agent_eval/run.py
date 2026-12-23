"""Run dev, freeze, then one test pass. Recompute summaries without inference."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from gzip import GzipFile
from hashlib import sha256, file_digest
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
from time import perf_counter

from .data import BASE, CACHE, cases, inputs
from .metrics import summarize, paired, incremental, score

ROOT = BASE.parent
OUTPUT = ROOT / "artifacts/agent_eval"
LOCK = OUTPUT / "freeze.json"
METHODS = ["original", "single", "fixed", "full", "no_rank", "no_adaptive", "no_verify"]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_bytes((json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode())


def hashes():
    rel = ["agent_eval/" + p for p in ["dev.jsonl", "test.jsonl", "pairs.txt", "protocol.md",
            "data.py", "metrics.py", "run.py"]]
    rel += ["research/" + p for p in ["engine.py", "checks.py", "ranking.py", "documents.py", "__init__.py"]]
    rel += ["artifacts/" + p for p in ["qwen_source.json", "v2/models/challenger.json",
            "v2/models/selected.json", "model/model.json"]]
    rel += [p.relative_to(ROOT).as_posix() for folder in ("paperlens/rank_v2", "paperlens/ranking")
            for p in sorted((ROOT / folder).glob("*.py"))]
    return {p: sha256((ROOT/p).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in rel}


def versions():
    return dict(python=platform.python_version(), **{
        name: importlib.metadata.version(name) for name in (
            "torch", "transformers", "numpy", "langgraph", "langgraph-checkpoint", "pydantic")})


def snapshot():
    return dict(versions=versions(), files=hashes(), methods=METHODS)


def environment(name):
    info = load(ROOT / "artifacts/qwen_source.json")
    default = ROOT / ".local/cache/models" / (info["id"].split("/")[-1] + "-" + info["revision"])
    qwen = Path(os.getenv("PAPERLENS_QWEN_DIR", default))
    for file, expected in info["sha256"].items():
        if file == "README.md":
            continue
        with (qwen/file).open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != expected:
                raise RuntimeError(f"Qwen checksum mismatch ({file})")
    cache = CACHE / OUTPUT.name / name
    cache.mkdir(exist_ok=False, parents=True)
    os.environ.update(PAPERLENS_CACHE=str(cache), PAPERLENS_QWEN_DIR=str(qwen),
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    return {"model": info["id"], "revision": info["revision"], "verified": True}


def now():
    return datetime.now(timezone.utc).isoformat()


def evaluate(case, method, fn, timing, previous=None, stage=None):
    topic, docs = inputs(case)
    label = stage or method
    if label == "initial":
        docs = docs[:1]
    row = dict(id=case["id"], method=label, topic=topic, paper_ids=[p["id"] for p in docs])
    before = timing()
    start = perf_counter()
    try:
        if label == "update" and not previous:
            raise ValueError("Skipped because initial invocation failed")
        result = fn(topic, docs, method, previous=previous)
        assert all(k in result for k in ("claims", "evidence", "sections", "budget", "changed"))
        assert result["budget"]["tokens"] == 0
        row["result"] = result
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"[:360]
    row["seconds"] = round(perf_counter()-start, 6)
    row["encoder"] = {k:v-before.get(k, 0) for k,v in timing().items()}
    return row


def experiment(name, split):
    raw = OUTPUT / f"{name}.jsonl.gz"
    info = snapshot()
    if raw.exists():
        raise FileExistsError(f"Run already recorded at {raw}")
    if split == "test" and load(LOCK)["snapshot"] != info:
        raise RuntimeError("Unfrozen changes detected")
    meta = dict(started=now(), name=name, split=split, snapshot=info, model=environment(name))
    from research.ranking import stable
    from research.engine import evaluate_task
    import torch

    def timing():
        return stable.encoder.timing() if stable.encoder else {}

    if torch.cuda.is_available():
        meta["gpu"] = torch.cuda.get_device_name()
        meta["cuda"] = torch.version.cuda
    write(OUTPUT/f"{name}.meta.json", meta)
    with GzipFile(raw, "xb", mtime=0) as stream:
        def one(*args, **kwargs):
            row = evaluate(*args, fn=evaluate_task, timing=timing, **kwargs)
            if row.get("error"):
                print(row["id"], row["method"], row["error"], flush=True)
            stream.write((json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n").encode())
            stream.flush()
            return row.get("result")

        # Warm the process on development data, including in the test run.
        first = next(cases("dev"))
        for stage in ("cold", "warm"):
            one(first, "full", stage=stage)

        for i, case in enumerate(cases(split)):
            pivot = i % len(METHODS)
            order = METHODS[pivot:] + METHODS[:pivot]
            for method in order:
                if method != "full" or not case["refs"]:
                    one(case, method)
                    continue
                init = one(case, "full", stage="initial")
                if i % 2:
                    one(case, "full", stage="update", previous=init)
                one(case, "full")
                if not i % 2:
                    one(case, "full", stage="update", previous=init)
            print(f"{name} {case['id']}", flush=True)
    meta["finished"] = now()
    meta["device"] = stable.encoder.device if stable.encoder else None
    meta["sha256"] = sha256(raw.read_bytes()).hexdigest()
    meta["unchanged"] = snapshot() == info
    write(OUTPUT/f"{name}.meta.json", meta)
    report(name)


def read_log(name):
    meta = load(OUTPUT / f"{name}.meta.json")
    raw = OUTPUT / f"{name}.jsonl.gz"
    if sha256(raw.read_bytes()).hexdigest() != meta["sha256"]:
        raise RuntimeError("Log integrity failure")
    with GzipFile(raw, "rb") as stream:
        rows = [json.loads(line) for line in stream]
    return meta, rows


def report(name):
    meta, rows = read_log(name)
    qs = {c["id"]: c for c in cases(meta["split"])}
    by = {m: {r["id"]: r for r in rows if r["method"] == m} for m in METHODS + ["update", "initial"]}
    stats = {}
    for m in METHODS:
        assert set(by[m]) == set(qs)
        stats[m] = summarize(by[m].values(), qs)
        stats[m]["encoder"] = dict(sum((Counter(r["encoder"]) for r in by[m].values()), Counter()))
        stats[m]["failed_tasks"] = [k for k, c in qs.items()
                                    if not score(c, by[m][k])["complete" if c["refs"] else "correct_refusal"]]
        print(m, {k: stats[m][k] for k in ("paired_completion", "quote_support", "correct_refusal")})
    data = dict(methods=stats, full_vs_fixed=paired(qs, by["full"], by["fixed"]),
                incremental=incremental(qs, by["full"], by["update"]),
                initial_seconds=sum(r["seconds"] for r in by["initial"].values()),
                cold_warm={r["method"]: dict(seconds=r["seconds"], encoder=r["encoder"])
                           for r in rows if r["method"] in ("cold", "warm")})
    write(OUTPUT/f"{name}.json", data)


def freeze(name):
    meta, rows = read_log(name)
    info = snapshot()
    if meta["split"] != "dev" or not meta["unchanged"] or info != meta["snapshot"]:
        raise RuntimeError("Run development on the final implementation first")
    if any(r.get("error") for r in rows) or not any(r["encoder"].get("cache_misses") for r in rows):
        raise RuntimeError("Development or model execution incomplete")
    if LOCK.exists() or (OUTPUT / "test.jsonl.gz").exists():
        raise FileExistsError("A prior freeze already exists")
    write(LOCK, dict(frozen=now(), dev=name, snapshot=info, dev_sha256=meta["sha256"]))


def main():
    global OUTPUT
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["dev", "freeze", "test", "report", "reproduce"])
    parser.add_argument("name", nargs="?", default=None)
    args = parser.parse_args()
    name = args.name or "test"
    if not re.fullmatch("dev-[a-z0-9-]+|test", name):
        parser.error("Run name must be dev-<label> or test")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.command == "report":
        report(name)
    elif args.command == "reproduce" and name == "test":
        OUTPUT = CACHE / "frozen-reproduction"
        OUTPUT.mkdir(parents=True, exist_ok=True)
        experiment("test", "test")
    elif args.command == "test" and name == "test":
        experiment(name, "test")
    elif args.command in ("dev", "freeze") and name.startswith("dev-"):
        freeze(name) if args.command == "freeze" else experiment(name, "dev")
    else:
        parser.error("Development and freeze require a dev-<label>. Test has a single fixed name.")


if __name__ == "__main__":
    main()
