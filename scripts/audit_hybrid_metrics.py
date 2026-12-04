"""Independently replay V4 denominators, ranking metrics and cluster intervals on CPU."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
from io import BytesIO
import json
from math import isclose
from pathlib import Path
from statistics import fmean
from zipfile import Path as ZipPath, ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/v4"
SPLITS = ("dev", "historical", "smoke", "external")
ARCHIVE = OUT / "paper_records.zip"


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check(actual, expected, label):
    if isinstance(expected, float) and isinstance(actual, (float, int)):
        good = isclose(actual, expected, abs_tol=1e-10, rel_tol=1e-12)
    else:
        good = actual == expected
    if not good:
        raise ValueError(f"{label}: got {actual!r}, expected {expected!r}")


def gold(split):
    """Map each eligible question to its unique ordered-independent gold set and verifiable targets."""
    if split == "smoke":
        docs = load(ROOT / "benchmarks/pdf_regression_v2.json")["documents"]
        return {doc["filename"]: {q["id"]: {e["paragraph_id"]: True for e in q["evidence"]}
                                 for q in doc["cases"]} for doc in docs}
    path = OUT / "external_manifest.json" if split == "external" else ROOT / "artifacts/v3/manifest.json"
    docs = load(path)["splits"]["dev" if split == "dev" else "holdout"]
    return {doc["paper_id"]: {
        q["id"]: {e["id"]: bool(e["locations"]) for e in q["evidence"]}
        for q in doc["questions"] if q["status"] == "answerable"
    } for doc in docs}


def question_metrics(record, known, order):
    positions = record["gold_positions"]
    check(set(positions), set(known), "gold IDs")
    check(len(order), len(set(order)), "duplicate paragraph")
    count = record["returned_count"]
    if not (0 <= count <= min(30, len(order)) and 0 <= record["returned_tokens"] <= 3072):
        raise ValueError("Evaluation exceeded the frozen output budget")
    for gid, pos in positions.items():
        if pos is not None and (not known[gid] or not 1 <= pos <= count):
            raise ValueError(f"Unverifiable gold or invalid credited rank: {gid}, {pos}")
    retrieved = [p for p in positions.values() if p is not None]
    first = min(retrieved, default=None)
    check(record["first_rank"], first, "first credited evidence")
    expected = {"mrr_at_30": 1.0 / first if first else 0.0,
                "multi_complete_at_30": int(len(retrieved) == len(known)) if len(known) > 1 else None}
    for k in (1, 3, 5):
        expected[f"hit_at_{k}"] = int(bool(first and first <= k))
    for k in (10, 30):
        expected[f"recall_at_{k}"] = sum(p <= k for p in retrieved) / len(known)
    for key, value in expected.items():
        check(record[key], value, key)
    # Candidate recall is evaluated before the token cap; rankings retain its scalar only.
    candidate = record["candidate_recall"]
    if not 0 <= candidate <= sum(known.values()) / len(known) + 1e-12:
        raise ValueError("Unlocatable evidence credited in candidate recall")
    check(candidate * len(known), float(round(candidate * len(known))), "candidate denominator")
    check(record["candidate_hit"], int(candidate > 0), "candidate hit")
    return expected | {key: record[key] for key in ("candidate_recall", "candidate_hit", "query_ms")}


def cluster_interval(per_paper):
    """Keep all questions in each sampled paper; counts vary between bootstrap draws."""
    n = len(per_paper)
    draws = np.random.default_rng(8417).choice(n, size=(10000, n), replace=True)
    counts = np.array([len(qs) for qs in per_paper])
    sums = np.array([sum(qs) for qs in per_paper])
    # Use multiplicities rather than indexing into pooled question deltas.
    times = np.stack([(draws == i).sum(1) for i in range(n)], axis=1)
    estimates = (times @ sums) / (times @ counts)
    return sums.sum() / counts.sum(), np.quantile(estimates, (0.025, 0.975))


def pack_records():
    """Store the original UTF-8 bytes with deterministic ZIP member order and metadata."""
    expected = sorted(f"{split}_records/{pid}.json" for split in SPLITS for pid in gold(split))
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name in expected:
            item = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            archive.writestr(item, (OUT / name).read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=9)
    data = buffer.getvalue()
    if ARCHIVE.exists():
        check(digest(ARCHIVE), sha256(data).hexdigest(), "existing deterministic archive")
    else:
        with ARCHIVE.open("xb") as target:
            target.write(data)


def audit(split, archive=None):
    path = OUT / f"{split}_summary.json"
    summary = load(path)
    expected = gold(split)
    record_dir = OUT / f"{split}_records" if archive is None else ZipPath(archive, at=f"{split}_records/")
    check(sorted(p.name for p in record_dir.iterdir() if p.name.endswith(".json")),
          sorted(pid + ".json" for pid in expected), "per-paper checkpoints")
    rows = []
    hashes = {}
    gold_count = multi = unlocatable = 0
    for pid, questions in expected.items():
        file = record_dir / (pid + ".json")
        hashes[pid] = digest(file)
        cases = load(file)["cases"]
        check(sorted(q["qid"] for q in cases), sorted(questions), "question roster")
        for case in cases:
            check(case["paper_id"], pid, "paper ID")
            targets = questions[case["qid"]]
            check(sorted(case["evidence_ids"]), sorted(targets), "frozen evidence IDs")
            check(set(case["methods"]), set(summary["methods"]), "method roster")
            metrics = {method: question_metrics(record, targets, case["ranks"][method])
                       for method, record in case["methods"].items()}
            for method, trace in case["cross_encoder"].items():
                suffix = method.removeprefix("ce_")
                branch = suffix.rsplit("_", 1)[0] if split == "dev" else suffix
                rrf = "rrf_" + branch
                original = case["ranks"][rrf]
                scores = trace["pool_scores_in_fusion_order"]
                paired = zip(original, scores, strict=True)
                check(case["ranks"][method], [p for p, _ in sorted(paired, key=lambda pair: -pair[1])],
                      "reranking of equal-budget fused IDs")
                check(metrics[method]["candidate_recall"], metrics[rrf]["candidate_recall"], "candidate pool recall")
            rows.append((pid, metrics))
            gold_count += len(targets)
            multi += len(targets) > 1
            unlocatable += sum(not valid for valid in targets.values())
    check(len(rows), summary["questions"], "summary denominator")
    check(len(expected), summary["papers"], "summary paper count")
    old_digest = None
    if split in ("dev", "historical"):
        prior = ROOT / "artifacts/v3" / ("dev_metrics.json" if split == "dev" else "holdout_metrics.json")
        prior_values = load(prior)["metrics"]
        old_digest = digest(prior)
        equivalent = {"raw_ablated": "raw_ablated", "qwen": "reconstructed_qwen", "uniform": "reconstructed_uniform"}
        for current, old in equivalent.items():
            for metric in ("mrr_at_30", "hit_at_1", "hit_at_3", "hit_at_5", "recall_at_10", "recall_at_30",
                           "multi_complete_at_30"):
                check(summary["methods"][current][metric], prior_values[old][metric], "frozen Phase 08 " + current + "/" + metric)
    recomputed = {}
    for method, report in summary["methods"].items():
        values = [m[method] for _, m in rows]
        macro = {}
        for key in values[0]:
            if key == "query_ms":
                continue
            items = [v[key] for v in values if v[key] is not None]
            macro[key] = fmean(items) if items else None
            check(report[key], macro[key], f"{method}/{key}")
        check(report["multi_questions"], multi, "multi-evidence denominator")
        for p in (50, 95):
            key = f"p{p}_ms"
            macro[key] = float(np.quantile([v["query_ms"] for v in values], p / 100))
            check(report[key], macro[key], key)
        recomputed[method] = macro
    intervals = {}
    for contrast in summary.get("paired_cluster_bootstrap", []):
        a, b = contrast["left"], contrast["right"]
        delta = [[m[a]["mrr_at_30"] - m[b]["mrr_at_30"] for paper, m in rows if paper == pid] for pid in expected]
        point, ci = cluster_interval(delta)
        check(contrast["papers"], len(expected), "CI clusters")
        check(contrast["questions"], len(rows), "CI question count")
        check(contrast["replicates"], 10000, "CI replicates")
        check(contrast["mrr_delta"], float(point), "CI point estimate")
        for reported, measured in zip(contrast["ci95"], ci, strict=True):
            check(reported, float(measured), "CI percentile")
        intervals[a + " minus " + b] = [float(point), *ci.tolist()]
    return {"papers": len(expected), "questions": len(rows), "gold_regions_or_evidence": gold_count,
            "without_verifiable_locations": unlocatable, "multi_evidence_questions": multi,
            "recomputed_methods": recomputed, "summary_sha256": digest(path),
            "record_sha256": hashes, "equivalent_phase08_baselines_sha256": old_digest,
            "paired_mrr_point_lower_upper": intervals}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check-only", nargs="+", choices=SPLITS, metavar="SPLIT",
                     help="audit available split(s) without writing the final receipt")
    cli.add_argument("--pack", action="store_true", help="create or verify the deterministic archive from local records")
    cli.add_argument("--records", choices=("auto", "zip", "loose"), default="auto",
                     help="read records directly from the archive or from the benchmark output directories")
    args = cli.parse_args()
    if args.pack:
        pack_records()
    use_zip = args.records == "zip" or (args.records == "auto" and ARCHIVE.is_file())
    with ZipFile(ARCHIVE, "r") if use_zip else nullcontext() as archive:
        report = {"scope": "Independent CPU recomputation from frozen question/region membership, credited gold ranks "
                           "and saved score traces. Candidate recall checks use the stored untoken-budgeted recall; "
                           "these checks do not remap the PDF text and geometry.",
                  "splits": {name: audit(name, archive) for name in args.check_only or SPLITS}}
    if not args.check_only:
        dest = OUT / "metric_audit.json"
        if dest.exists():
            check(load(dest), report, "existing read-only audit")
        else:
            with dest.open("x", encoding="utf8", newline="\n") as out:
                out.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print({k: (v["papers"], v["questions"]) for k, v in report["splits"].items()})
