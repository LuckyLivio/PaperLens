"""Audit the saved predictions and draw the experiment figures."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path

from .experiment import get_json, ROOT, save_json, verified_metadata
from .qasper import file_digest, text_digest


METRICS = ("hit@1", "hit@5", "recall@1", "recall@5", "mrr", "ndcg@5")
LABELS = {"bm25": "BM25", "qwen": "Qwen cosine", "tfidf": "TF-IDF cosine",
          "fusion": "Fixed fusion", "ablated": "Learned (2 features)", "paperrank": "PaperRank"}


def audit(artifacts):
    _, lock = verified_metadata(artifacts)
    metrics = get_json(artifacts / "metrics.json")
    manifest = get_json(artifacts / "data_manifest.json")
    path = artifacts / "test_predictions.jsonl"
    if file_digest(path) != metrics["prediction_file_sha256"]:
        raise ValueError("Test prediction file fails SHA-256 verification")
    if lock["manifest_sha256"] != metrics["manifest_sha256"]:
        raise ValueError("Test output and frozen manifest hashes disagree")
    split_ids = [{p["paper_id"] for p in split} for split in manifest["splits"].values()]
    if sum(map(len, split_ids)) != len(set.union(*split_ids)):
        raise ValueError("A paper appears in more than one formal split")
    by_question = {}
    for paper in manifest["splits"]["test"]:
        candidate_ids = paper["candidate_ids"]
        pool_hash = text_digest("\n".join(candidate_ids))
        for question in paper["questions"]:
            identity = (paper["paper_id"], question["id"])
            if identity in by_question or not set(question["gold"]).issubset(candidate_ids):
                raise ValueError(f"Invalid manifest question: {identity}")
            by_question[identity] = (set(candidate_ids), question["gold"], pool_hash)
    totals = defaultdict(lambda: defaultdict(float))
    seen = set()
    with path.open(encoding="utf-8") as predictions:
        for line in predictions:
            row = json.loads(line)
            identity = (row["paper_id"], row["question_id"])
            key = (*identity, row["method"])
            if key in seen or row["method"] not in metrics["methods"]:
                raise ValueError(f"Duplicate or unexpected prediction: {key}")
            seen.add(key)
            candidates, gold, pool_hash = by_question[identity]
            if (row["gold_ids"] != gold or row["candidate_pool_sha256"] != pool_hash
                    or row["candidate_count"] != len(candidates)):
                raise ValueError(f"Candidate pool or label differs: {key}")
            top5 = [item["paragraph_id"] for item in row["top_5"]]
            sorted_top5 = sorted(row["top_5"], key=lambda item: (-item["score"], item["paragraph_id"]))
            if (len(top5) != min(5, len(candidates)) or len(set(top5)) != len(top5)
                    or not set(top5).issubset(candidates) or sorted_top5 != row["top_5"]):
                raise ValueError(f"Invalid top-five candidates: {key}")
            positions = row["gold_positions"]
            if (len(positions) != len(gold) or positions != sorted(set(positions))
                    or not all(1 <= at <= len(candidates) for at in positions)):
                raise ValueError(f"Invalid relevance positions: {key}")
            top_five_hit_positions = [i for i, p in enumerate(top5, 1) if p in gold]
            if top_five_hit_positions != [at for at in positions if at <= 5]:
                raise ValueError(f"Top five and relevance positions disagree: {key}")
            values = {
                "hit@1": float(positions[0] == 1),
                "hit@5": float(bool(top_five_hit_positions)),
                "recall@1": (positions[0] == 1) / len(gold),
                "recall@5": len(top_five_hit_positions) / len(gold),
                "mrr": 1 / positions[0],
                "ndcg@5": sum(1 / math.log2(i + 1) for i in top_five_hit_positions)
                / sum(1 / math.log2(i + 1) for i in range(1, min(5, len(gold)) + 1)),
            }
            for metric, value in values.items():
                if not math.isclose(row[metric], value, abs_tol=1e-12):
                    raise ValueError(f"Prediction metric mismatch: {key}, {metric}")
                totals[row["method"]][metric] += value
    if len(seen) != len(by_question) * len(metrics["methods"]) or len(by_question) != metrics["questions"]:
        raise ValueError("Predictions do not cover the frozen test questions for every method")
    max_diff = max(
        abs(metrics["methods"][method][name] - total / len(by_question))
        for method, sums in totals.items() for name, total in sums.items()
    )
    if max_diff > 1e-12:
        raise ValueError(f"Recomputed test metrics differ: {max_diff}")
    save_json(artifacts / "prediction_audit.json", {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "questions": len(by_question), "predictions": len(seen), "max_metric_difference": max_diff,
        "source_prediction_sha256": metrics["prediction_file_sha256"], "official_paper_ids_disjoint": True,
    })
    print(f"Validated {len(seen)} predictions across {len(by_question)} questions (max deviation {max_diff:g})", flush=True)
    return metrics


def plot(artifacts, metrics):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "svg.fonttype": "none"})
    colors = dict(paperrank="#4f46a7", ablated="#007090")
    fig, (loss, mrr) = plt.subplots(1, 2, figsize=(10.6, 4.0), layout="constrained")
    for method in ("paperrank", "ablated"):
        report = get_json(artifacts / f"train_{method}.json")
        rows = report["epochs"]
        epochs = [row["epoch"] for row in rows]
        losses = [row["mean_train_pair_loss"] for row in rows]
        values = [row["validation"]["mrr"] for row in rows]
        loss.plot(epochs, losses, ".-", color=colors[method], label=LABELS[method])
        mrr.plot(epochs, values, ".-", color=colors[method], label=LABELS[method])
        best = report["best_epoch"]
        mrr.scatter(best, values[best - 1], marker="D", color=colors[method], zorder=5)
    for axis in (loss, mrr):
        axis.set_xlabel("Epoch")
        axis.grid(axis="y", alpha=0.24)
        axis.legend(frameon=False)
    loss.set_ylabel("Mean training pairwise loss")
    mrr.set_ylabel("Validation MRR")
    mrr.set_title("Diamonds mark selected checkpoints", fontsize=10)
    for suffix in ("png", "svg"):
        fig.savefig(artifacts / f"training_curves.{suffix}", dpi=175)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(12, 5), layout="constrained")
    methods = metrics["methods"]
    x = np.arange(len(METRICS))
    width = 0.15
    palette = ["#9ba7bb", "#637590", "#2c426c", "#007090", "#4f46a7"]
    for index, (method, row) in enumerate(methods.items()):
        axis.bar(x + (index - 2) * width, [row[key] for key in METRICS], width,
                 label=LABELS[method], color=palette[index])
    axis.set_ylabel("Score, macro-averaged by question")
    axis.set_xticks(x, ["Hit@1", "Hit@5", "Recall@1", "Recall@5", "MRR", "nDCG@5"])
    axis.set_ylim(0, 1)
    axis.grid(axis="y", alpha=0.24)
    axis.set_axisbelow(True)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=5, frameon=False)
    axis.set_title(f"QASPER frozen test  /  {metrics['questions']} questions across {metrics['papers']} papers")
    for suffix in ("png", "svg"):
        fig.savefig(artifacts / f"test_comparison.{suffix}", dpi=175)
    plt.close(fig)

    table = ["# QASPER 正式测试结果", "",
             f"纳入 {metrics['papers']} 篇论文和 {metrics['questions']} 道有对齐文本证据的问题。", "",
             "| 方法 | Hit@1 | Hit@5 | Recall@1 | Recall@5 | MRR | nDCG@5 | 纯排序均值 (ms) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for method, row in methods.items():
        values = " | ".join(f"{row[key]:.4f}" for key in METRICS)
        table.append(f"| {LABELS[method]} | {values} | {row['rank_mean_ms']:.4f} |")
    table += ["", "以 metrics.json 为汇总来源，使用 test_predictions.jsonl 可逐题复算。", ""]
    (artifacts / "test_comparison.md").write_text("\n".join(table), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT / "artifacts")
    args = cli.parse_args()
    plot(args.out, audit(args.out))
