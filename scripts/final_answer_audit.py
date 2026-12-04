"""Blind unique top-one evidence and summarize the recorded point-level judgements."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import csv
import gzip
import json
from pathlib import Path
import shutil
from statistics import mean
import numpy as np

from scripts.final_pdf_dataset import OUT
from scripts.hybrid_benchmark import save
from paperlens.ranking.qasper import file_digest, load_json


def unique_key(qid, body):
    return sha256((qid + "|" + body).encode()).hexdigest()[:18]


def blind():
    target = OUT / "blind_top1.json"
    if target.exists():
        raise FileExistsError(target)
    items = {}
    lookup = {}
    plans = load_json(OUT / "holdout_start.json")["plans"]
    for path in sorted((OUT / "records/holdout").glob("*.queries.json.gz")):
        registry_path = path.with_name(path.name.replace(".queries.", ".units."))
        with gzip.open(registry_path, "rt", encoding="utf8") as fp:
            registry = {mode: {r["paragraph_id"]: r for r in rows} for mode, rows in json.load(fp).items()}
        with gzip.open(path, "rt", encoding="utf8") as fp:
            questions = json.load(fp)
        for q in questions:
            lookup[q["qid"]] = {}
            for name, ranks in q["rankings"].items():
                if ranks and ranks[0]["within_display_budget"]:
                    row = registry[plans[name][1]][ranks[0]["id"]]
                else:
                    row = {"text": "", "sources": [], "section_path": []}
                key = unique_key(q["qid"], row["text"])
                items[key] = {"key": key, "paper_id": q["paper_id"], "qid": q["qid"],
                              "question": q["question"], "text": row["text"], "sources": row["sources"]}
                lookup[q["qid"]][name] = key
    save(target, {"rubric_sha256": file_digest(OUT / "answer_points.json"),
                  "rows": [items[k] for k in sorted(items)]})
    save(OUT / "blind_key.json", lookup)
    print("Blinded passages:", len(items))


def summarize():
    keymap = load_json(OUT / "blind_key.json")
    rubric = load_json(OUT / "answer_points.json")["points"]
    answers = load_json(OUT / "blind_review.json")["items"]
    keyrows = load_json(OUT / "blind_top1.json")["rows"]
    papers = {row["qid"]: row["paper_id"] for row in keyrows}
    labels = {r["key"]: set(r["covered"]) for r in answers}
    if len(labels) != len(answers) or set(labels) != {r["key"] for r in keyrows}:
        raise ValueError("Each blind passage must be adjudicated exactly once")
    by_method = defaultdict(list)
    for qid, methods in keymap.items():
        required = set(range(len(rubric[qid])))
        for method, key in methods.items():
            covered = labels[key]
            if not covered <= required:
                raise ValueError("Unknown answer point")
            by_method[method].append({"qid": qid, "key": key, "covered": sorted(covered),
                                      "coverage": len(covered)/len(required), "complete": covered == required})
    summary = {name: {"point_coverage_1": mean(r["coverage"] for r in rows),
                      "complete_1": sum(r["complete"] for r in rows)/len(rows)}
               for name, rows in by_method.items()}
    intervals = []
    for baseline in ("product_quick", "v1_ablated", "p10_hybrid", "open_control", "final_precision_assembly"):
        for metric in ("coverage", "complete"):
            grouped = defaultdict(list)
            base = {r["qid"]: r[metric] for r in by_method[baseline]}
            for r in by_method["final_precision"]:
                grouped[papers[r["qid"]]].append(r[metric] - base[r["qid"]])
            sums = np.array([sum(v) for v in grouped.values()])
            sizes = np.array([len(v) for v in grouped.values()])
            picks = np.random.default_rng(1207).integers(len(sums), size=(10000, len(sums)))
            draws = sums[picks].sum(axis=1) / sizes[picks].sum(axis=1)
            intervals.append({"left": "final_precision", "right": baseline, "metric": metric,
                              "delta": sums.sum()/sizes.sum(), "ci95": np.quantile(draws, [.025,.975]).tolist()})
    save(OUT / "blind_summary.json", {"methods": summary, "results": by_method, "paper_paired_intervals": intervals})
    print("Blind cases:", len(keymap))


def export():
    with (OUT / "per_question.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = None
        for path in sorted((OUT / "records/holdout").glob("*.queries.json.gz")):
            with gzip.open(path, "rt", encoding="utf8") as fp:
                for q in json.load(fp):
                    for name, measured in q["methods"].items():
                        first = q["rankings"][name][:1]
                        values = {"paper": q["paper_id"], "qid": q["qid"], "query": q["question"], "method": name,
                                  "first_id": first[0]["id"] if first else "",
                                  **{k: v for k, v in measured.items() if k != "gold_positions"}}
                        if writer is None:
                            writer = csv.DictWriter(stream, values)
                            writer.writeheader()
                        writer.writerow(values)


def replay(destination):
    """Reproduce the locked predictions in a new directory without reselecting."""
    if destination is None:
        raise ValueError("Specify a new directory with --out")
    from scripts import final_release_holdout, final_retrieval_benchmark

    destination.mkdir(parents=True, exist_ok=False)
    for name in ("selection.json", "holdout.json", "parse_index.json", "deployment_protocol.md"):
        shutil.copyfile(OUT / name, destination / name)
    final_release_holdout.OUT = destination
    final_retrieval_benchmark.OUT = destination
    final_release_holdout.main()
    compared = 0
    for path in (destination / "records/holdout").glob("*.queries.json.gz"):
        original = OUT / "records/holdout" / path.name
        with gzip.open(path, "rt", encoding="utf8") as a, gzip.open(original, "rt", encoding="utf8") as b:
            for new, archived in zip(json.load(a), json.load(b), strict=True):
                assert new["qid"] == archived["qid"]
                for method, hits in new["rankings"].items():
                    assert [h["id"] for h in hits] == [h["id"] for h in archived["rankings"][method]]
                compared += 1
    print("Verified frozen per-question orders:", compared)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("blind", "summarize", "export", "replay"))
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.action == "replay":
        replay(args.out)
    else:
        {"blind": blind, "summarize": summarize, "export": export}[args.action]()
