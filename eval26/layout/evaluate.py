"""Matched, CPU-only developer table audit. No questions or answers reach parsing."""

import argparse
import hashlib
import importlib
import json
import platform
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import pymupdf

from .labels import CACHE, HOME, digest, files, gold

BASE = "140ed912be6e5b423c328db1485aeacca9f8389f"
FROZEN = "4587eb898bf718901b6a443766e9bec99b5c883401efb26ef1e655a5e718bced"
UNITS = {"minutes": "min", "mins": "min", "seconds": "s", "sec": "s", "secs": "s"}
SCALAR = re.compile(
    r"[-−+]?\d[\d,]*(?:\.\d+)?(?:±\d+(?:\.\d+)?|\(\d[\d.e+-]*\))?(?:%|s|mins|ms|GB)?",
    re.IGNORECASE,
)


def norm(value):
    return "".join(unicodedata.normalize("NFKC", str(value)).split()).lower()


def unit(x):
    value = norm(x)
    return UNITS.get(value, value)


def conditions(text):
    return [norm(x).strip("().,:↑↓") for x in text.split(" / ") if x.strip()]


def contains_ordered(source, target):
    # Matched components must appear in order. Keep operator signs (FP vs FP+).
    current = norm(source)
    for key in conditions(target):
        _left, match, right = current.partition(key)
        if not match or (right.startswith("+") and not key.endswith("+")):
            return False
        current = right
    return True


def old_table(card):
    """Expose every scalar available in the historical grid, with a generous readout.

    Retain leading descriptive fields and row groups. Attribute a unit only if the
    original value or headers contain it unambiguously. Never use benchmark labels.
    """
    names, *rows = card["cells"]
    out = []
    for i, row in enumerate(rows, 1):
        labels = [card["row_context"].get(str(i), ""), row[0]]
        first = True
        for j, value in enumerate(row[1:], 1):
            v = norm(value)
            if first and v and not SCALAR.fullmatch(v) and v not in {"n/a", "-", "\\"}:
                labels.append(value)
            else:
                first = False
            if j >= len(names) or not SCALAR.fullmatch(v):
                continue
            rect = card["cell_bboxes"][i][j]
            label = " / ".join(str(s) for s in labels if s)
            mark = re.search(r"(%|mins|s|GB)$", v, re.IGNORECASE)
            if not mark:
                mark = re.search(
                    r"\((%|GB|s|min)\)", label + " " + names[j], re.IGNORECASE
                )
            if not mark:
                mark = re.search(
                    r"\((%|GB|s|min)\)|\bin (seconds|minutes)\b",
                    card["caption"],
                    re.IGNORECASE,
                )
                scoped = re.search(
                    r"(\w+)\s+(?:is|are)\s+(?:given|shown|reported|measured)\s+in\s+\w+",
                    card["caption"],
                    re.IGNORECASE,
                )
                if mark and scoped and norm(scoped[1]) not in norm(names[j]):
                    mark = None
            out.append(
                {
                    "row": label,
                    "column": names[j],
                    "value": value,
                    "bbox": rect,
                    "r": i - 1,
                    "c": j - 1,
                    "unit": (mark.group(mark.lastindex) if mark else ""),
                }
            )
    return {
        "paper_id": card["paper_id"],
        "page": card["page"],
        "number": str(card["table_number"]),
        "caption": card["caption"],
        "bbox": card["bbox"],
        "cells": out,
    }


def baseline(paths):
    """Execute both table detectors in the actual historical upload path in scratch."""
    with tempfile.TemporaryDirectory(dir=CACHE) as temp:
        scratch = Path(temp).resolve()
        package = scratch / "old_grid"
        package.mkdir()
        (package / "__init__.py").write_text(
            "from pathlib import Path\nHOME=Path(__file__).parent\n"
        )
        for name in ("tables", "documents"):
            code = subprocess.check_output(
                ["git", "show", f"{BASE}:research/{name}.py"]
            )
            (package / f"{name}.py").write_bytes(code)
        sys.path.insert(0, str(scratch))
        try:
            module = importlib.import_module("old_grid.documents")
            assert module.HOME.resolve() == package
            for pid, path in paths.items():
                data = path.read_bytes()
                doc = module.ingest("0" * 32, data, path.name, {"id": pid})
                for item in doc["blocks"]:
                    if item["kind"] == "table":
                        yield old_table(item)
        finally:
            sys.path.remove(str(scratch))
            for name in ("old_grid", "old_grid.tables", "old_grid.documents"):
                sys.modules.pop(name, None)


def parse(paths, variant):
    if variant == "2.5":
        yield from baseline(paths)
        return
    from research.accuracy import geometry

    for pid, path in paths.items():
        with pymupdf.open(path) as doc:
            for page in doc:
                if variant == "candidate":
                    yield from geometry.tables(page, pid)
                else:
                    yield from geometry.development(page, pid, variant)


def iou(a, b):
    if not a or not b:
        return 0
    left, right = pymupdf.Rect(a), pymupdf.Rect(b)
    intersection = (left & right).get_area()
    return intersection / max(1e-12, left.get_area() + right.get_area() - intersection)


def score(labels, results):
    by_table = defaultdict(list)
    count = Counter()
    matched = set()
    det = {}
    for t in results:
        key = t["paper_id"], t["page"], t["number"]
        by_table[key].extend((t, cell) for cell in t["cells"])
    rows = []
    per_table = defaultdict(Counter)
    for item in labels:
        key = item["paper"], item["page"], item["number"]
        tid = f"{key[0]}-p{key[1]}-t{key[2]}"
        det[tid] = len(by_table[key])
        row = {"id": tid, "expected": item}
        codes = {"cells": 1, "number": bool(by_table[key])}
        cand = sorted(
            (
                (iou(item["box"], c["bbox"]), ix, t, c)
                for ix, (t, c) in enumerate(by_table[key])
                if (key, ix) not in matched
            ),
            reverse=True,
        )
        if cand and cand[0][0] >= 0.55:
            overlap, ix, t, c = cand[0]
            matched.add((key, ix))
            row["actual"] = {
                k: c[k] for k in ["row", "column", "unit", "value", "bbox"]
            }
            row["actual"]["panel"] = t.get("panel", "")
            row["actual"]["caption"] = t["caption"]
            row["iou"] = overlap
            codes["box"] = True
            codes["value"] = norm(item["value"]) == norm(c["value"])
            codes["caption"] = norm(item["caption"]) in norm(t["caption"])
            codes["unit"] = unit(item["unit"]) == unit(c["unit"])
            codes["context"] = contains_ordered(
                " / ".join((t.get("panel", ""), c["row"], c["column"])), item["context"]
            )
            codes["row"] = contains_ordered(c["row"], item["row"])
            codes["column"] = contains_ordered(c["column"], item["column"])
            codes["strict"] = all(codes.values())
        else:
            codes["box"] = False
            codes["strict"] = False
        row["fail"] = [
            name for name, ok in codes.items() if not ok and name != "strict"
        ]
        rows.append(row)
        count.update(codes)
        per_table[tid].update(codes)
    count["output_tables"] = len(results)
    count["output_cells"] = sum(len(t["cells"]) for t in results)
    count["unique_captioned_tables"] = sum(bool(k[2]) for k in by_table if by_table[k])
    count["table_hits"] = sum(v > 0 for v in det.values())
    count["tables"] = len(det)
    count["strict_macro"] = round(
        sum(v["strict"] / v["cells"] for v in per_table.values()) / len(det), 6
    )
    count["precision_numerator"] = sum(
        not row["fail"] and row["expected"]["complete"] for row in rows
    )
    count["precision_denominator"] = sum(
        det[k] for k in {r["id"] for r in rows if r["expected"]["complete"]}
    )
    return dict(count), {k: dict(v) for k, v in per_table.items()}, rows


def go(experiment, variant, change):
    assert re.fullmatch("26-LAY[0-9]{2}[a-z]?", experiment)
    history = HOME / "log.jsonl"
    if history.exists() and experiment in {
        json.loads(line)["id"] for line in history.read_bytes().splitlines()
    }:
        raise ValueError("Choose an unused experiment ID")
    CACHE.mkdir(exist_ok=True, parents=True)
    labels = gold()
    assert digest(labels) == FROZEN
    paths = files()
    published = Path("research/accuracy")
    code = [Path(__file__), HOME / "labels.py"]
    if variant != "2.5":
        code.extend([published / "geometry.py", *sorted(published.glob("layout*.py"))])
    entry = {
        "id": experiment,
        "phase": "development",
        "change": change,
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "baseline": BASE,
        "version": variant,
        "utc": datetime.now(UTC).isoformat(),
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in code
        },
        "python": platform.python_version(),
        "pymupdf": pymupdf.VersionBind,
        "papers": len(paths),
        "pages": 351,
        "data": "eval24/dev + eval25/dev",
        "labels_sha256": FROZEN,
        "model": None,
        "quantization": None,
        "prompt": None,
        "seed": None,
        "device": "cpu",
        "vram_mib": None,
    }
    folder = CACHE / experiment
    folder.mkdir()
    for p in code:
        (folder / p.name).write_bytes(p.read_bytes())
    timer = time.perf_counter()
    try:
        results = list(parse(paths, variant))
        entry["seconds"] = round(time.perf_counter() - timer, 4)
        for name, values in [("tables.jsonl", results)]:
            (folder / name).write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in values),
                encoding="utf8",
            )
        metrics, per_table, details = score(labels, results)
        entry["metrics"] = metrics
        entry["status"] = "ok"
        (folder / "facts.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in details),
            encoding="utf8",
        )
        (HOME / f"{experiment}.json").write_text(
            json.dumps(per_table, indent=2, sort_keys=True) + "\n",
            encoding="utf8",
            newline="\n",
        )
        print(json.dumps(metrics, sort_keys=True))
        for table, t in per_table.items():
            print(
                f"{table:<24} {t.get('strict', 0):4}/{t['cells']}  boxes={t.get('box', 0)}"
            )
    except Exception as exc:
        entry.update(
            status="failed",
            error=repr(exc),
            seconds=round(time.perf_counter() - timer, 4),
        )
        raise
    finally:
        with history.open("a", encoding="utf8", newline="\n") as fh:
            print(json.dumps(entry, ensure_ascii=False), file=fh)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("experiment")
    arg.add_argument("variant")
    arg.add_argument("change")
    args = arg.parse_args()
    go(**vars(args))
