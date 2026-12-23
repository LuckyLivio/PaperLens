"""Replay frozen parser revisions without touching the checkout or any user library."""

import argparse
import hashlib
import importlib
import io
import json
import math
import random
import sys
import tempfile
from collections import Counter
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from statistics import quantiles

import pymupdf

from . import challenge, coordinates
from .evaluate import FROZEN, baseline, score
from .labels import CACHE, HOME, digest, files, gold

# Only these ten local, CPU-only experiments and these four source files are restored.
NAMES = ("geometry.py", "layout_headers.py", "layout_values.py", "layout_regions.py")
CONTROL = {
    "log.jsonl": "7e61906241a5b7bb63a0ef8a5b8e7989de92c098ca79fd67fcf70b450be36058",
    "challenge.py": "0549a1e80c93308b0fe5d592aa65ab3660bf79852241c9e749e250e962f81c99",
    "coordinates.py": "c6aa4c666956f3b9885eb2cde849628705dd9a8add11ee730a583b5524c0461b",
}


def text(path):
    return path.read_text(encoding="utf8")


def sha(value):
    return hashlib.sha256(value.encode("utf8")).hexdigest()


def history():
    for name, expected in CONTROL.items():
        if sha(text(HOME / name)) != expected:
            raise ValueError(f"Run at the frozen commit. File changed: {name}")
    log = [json.loads(line) for line in text(HOME / "log.jsonl").splitlines()]
    current = {name: text(Path("research/accuracy") / name) for name in NAMES}
    scorer = {name: sha(text(HOME / name)) for name in ("labels.py", "evaluate.py")}
    for i in reversed(range(10)):
        run = log[i]
        trial = run["id"]
        if i == 0:
            current = {}
        elif i <= 6:
            # Human-readable reverse deltas against the *next* numbered revision.
            delta = json.loads(text(HOME / "revisions" / f"{trial}.json"))
            for name, edits in delta.items():
                lines = current[name].splitlines()
                for lo, hi, replacement in reversed(edits):
                    lines[lo:hi] = replacement
                if lines:
                    current[name] = "\n".join(lines) + "\n"
                else:
                    del current[name]
        checked = {**scorer, **{k: sha(v) for k, v in current.items()}}
        if checked != run["source_sha256"]:
            raise ValueError(f"Changed source in {trial}. Run at the frozen commit.")
        yield run, current.copy()


@contextmanager
def module_at(root, source):
    """Use a private package path so relative imports cannot mix parser revisions."""
    name = "research._replay_layout"
    if name in sys.modules:
        raise RuntimeError("Concurrent in-process replay")
    entry = root / "__init__.py"
    entry.write_bytes(b"")
    for file, value in source.items():
        (root / file).write_text(value, encoding="utf8", newline="\n")
    spec = importlib.util.spec_from_file_location(name, entry)
    sys.modules[name] = importlib.util.module_from_spec(spec)
    try:
        yield importlib.import_module(name + ".geometry")
    finally:
        for key in tuple(sys.modules):
            if key == name or key.startswith(name + "."):
                del sys.modules[key]


def parse(paths, root, variant, source):
    if variant == "2.5":
        yield from baseline(paths)
        return
    with module_at(root, source) as parser:
        for pid, path in paths.items():
            with pymupdf.open(path) as doc:
                for page in doc:
                    if variant == "candidate":
                        yield from parser.tables(page, pid)
                    else:
                        yield from parser.development(page, pid, variant)


def supplementary(root, trial):
    with redirect_stdout(io.StringIO()):
        hits, total = challenge.check(root.resolve())
        extra = {"probes": total, "hits": hits}
        if trial >= "26-LAY05":
            checks, _ = coordinates.check(root.resolve())
            extra.update(checks)
    return extra


def signatures(items):
    scalar = [
        [
            t["paper_id"],
            t["page"],
            t["number"],
            t["bbox"],
            t["caption"],
            t["panel"],
            c["r"],
            c["c"],
            c["bbox"],
            c["value"],
            c["number_text"],
            c["uncertainty_text"],
            c["marks"],
            c["unit"],
            c["unit_source"],
        ]
        for t in items
        for c in t["cells"]
    ]
    return digest(scalar), digest(items)


def compare(runs, other):
    """Exploratory paired summary on development papers, not a generalization test."""
    counters = {}
    for index in (other, 9):
        per = {}
        for key, v in runs[index].items():
            paper = key.rsplit("-p", 1)[0]
            per.setdefault(paper, Counter()).update(v)
        counters[index] = per
    deltas = []
    for pid in sorted(counters[9]):
        before, after = counters[other][pid], counters[9][pid]
        assert before["cells"] == after["cells"]
        deltas.append((after["strict"] - before["strict"], after["cells"]))
    win = sum(d > 0 for d, n in deltas)
    loss = sum(d < 0 for d, n in deltas)
    n = win + loss
    tail = sum(math.comb(n, i) for i in range(min(win, loss) + 1))

    def ratio(rows):
        return 100 * sum(d for d, _ in rows) / sum(c for _, c in rows)

    rng = random.Random(2609)
    bootstrap = [ratio(rng.choices(deltas, k=len(deltas))) for _ in range(10000)]
    cuts = quantiles(bootstrap, n=40, method="inclusive")
    return {
        "difference_pp": round(ratio(deltas), 4),
        "papers": len(deltas),
        "positive": win,
        "negative": loss,
        "ties": len(deltas) - n,
        "sign_p_exact": min(1, 2 * tail / 2**n),
        "bootstrap_pp_95": [round(cuts[0], 4), round(cuts[-1], 4)],
    }


def replay(requested):
    CACHE.mkdir(parents=True, exist_ok=True)
    paths, labels = files(), gold()
    if digest(labels) != FROZEN:
        raise ValueError("Changed labels or PDF text extraction")
    runs = {}
    outputs = {}
    sig = {}
    for run, source in reversed(list(history())):
        trial = run["id"]
        if requested and trial not in requested:
            continue
        i = int(trial[-2:])
        with tempfile.TemporaryDirectory(dir=CACHE) as folder:
            root = Path(folder)
            tables = list(parse(paths, root, run["version"], source))
            metrics, per, _ = score(labels, tables)
            if metrics != run["metrics"] or per != json.loads(
                text(HOME / f"{trial}.json")
            ):
                raise ValueError(
                    f"{trial}: original per-table scores did not reproduce"
                )
            runs[i] = per
            (root / "tables.jsonl").write_text(
                "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tables),
                encoding="utf8",
            )
            outputs[trial] = supplementary(root, trial)
            if i >= 7:
                sig[i] = signatures(tables)
            print(
                trial,
                "matched",
                metrics["strict"],
                "/",
                metrics["cells"],
                outputs[trial],
                flush=True,
            )
    if {7, 8, 9} <= sig.keys() and (sig[7] != sig[9] or sig[8][0] != sig[9][0]):
        raise ValueError("Ablation changed scalar selection, or repeat changed output")
    for i in (0, 8):
        if {i, 9} <= runs.keys():
            print(f"09 minus {i:02d}:", compare(runs, i))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "trials", nargs="*", help="Experiment IDs. Default: all registered runs."
    )
    args = cli.parse_args()
    if set(args.trials) - {f"26-LAY{i:02d}" for i in range(10)}:
        cli.error("Use one or more IDs from 26-LAY00 to 26-LAY09")
    replay(args.trials)
