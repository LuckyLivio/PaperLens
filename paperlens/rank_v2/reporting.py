"""Verify recorded ranks and plot the Phase 07 evidence without re-scoring test."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .experiment import KS, load_json, save


NAMES = {
    "bm25": "BM25", "qwen": "Frozen Qwen", "fusion": "Fixed fusion",
    "paperrank": "V1 full", "ablated": "V1 ablated", "v2_a": "V2-A", "v2_b": "V2-B",
    "v2_a_structure": "V2-A + structure", "v2_selected": "V2-B hard",
    "selected_random_only": "V2-B uniform",
}
PRIMARY = ("bm25", "qwen", "fusion", "paperrank", "ablated", "v2_a", "v2_a_structure", "v2_b",
           "selected_random_only")


def audit(out, split):
    metrics = load_json(out / f"{split}_metrics.json")
    path = out / f"{split}_predictions.jsonl"
    groups = defaultdict(dict)
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        pos = row["gold_positions"]
        assert pos == sorted(set(pos)) and len(pos) == len(row["gold"])
        assert all(1 <= p <= row["candidate_count"] for p in pos)
        assert len({p["paragraph_id"] for p in row["top10"]}) == len(row["top10"])
        assert sorted(posi for posi, item in enumerate(row["top10"], 1)
                      if item["paragraph_id"] in row["gold"]) == [p for p in pos if p <= 10]
        recomputed = {"mrr": 1 / min(pos) if pos else 0}
        for k in KS:
            recomputed[f"recall@{k}"] = len([p for p in pos if p <= k]) / len(row["gold"])
        assert all(abs(row[k] - v) < 1e-12 for k, v in recomputed.items())
        identity = row["paper_id"], row["question_id"]
        assert identity not in groups[row["method"]]
        groups[row["method"]][identity] = (row["candidate_count"], tuple(row["gold"]), recomputed)
    expected = {(pid, qa["id"]): (len(p["candidate_ids"]), tuple(sorted(qa["gold"])))
                for p in load_json(out / "data_manifest.json")["splits"][split]
                for pid in (p["paper_id"],) for qa in p["questions"]}
    diff = 0
    for method, rows in groups.items():
        assert len(rows) == metrics["questions"]
        assert {key: item[:2] for key, item in rows.items()} == expected
        for measure in ("mrr", *(f"recall@{k}" for k in KS)):
            mean = float(np.mean([value[2][measure] for value in rows.values()]))
            diff = max(diff, abs(mean - metrics["methods"][method][measure]))
    assert diff < 1e-12
    return {"questions": metrics["questions"], "rows": sum(map(len, groups.values())),
            "max_metric_diff": diff, "predictions_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def contrasts(report):
    measures = report["methods"]
    controls = [
        ("More training papers", "v2_selected", "selected_120_papers"),
        ("Hard-negative mining", "v2_selected", "selected_random_only"),
        ("Preserving cosine skip", "v2_selected", "selected_no_residual"),
        ("Document structure (A)", "v2_a_structure", "v2_a"),
    ]
    if "selected_no_interaction" in measures:
        controls.append(("Vector interaction (B)", "v2_selected", "selected_no_interaction"))
    else:
        controls.append(("Vector interaction (B)", "v2_b", "b_no_interaction"))
    return [
        {"control": label, "with": left, "without": right,
         "mrr_delta": measures[left]["mrr"] - measures[right]["mrr"]}
        for label, left, right in controls
    ]


def save_plot(out, name, fig):
    fig.savefig(out / (name + ".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def comparison(out, name, metrics):
    y = np.arange(len(PRIMARY))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, layout="constrained")
    for ax, measure in zip(axes, ("mrr", "recall@5")):
        values = [metrics["methods"][key][measure] for key in PRIMARY]
        colors = ["#5147a8" if key in ("v2_b", "selected_random_only") else
                  "#436782" if key == "qwen" else "#9baec0" for key in PRIMARY]
        bars = ax.barh(y, values, color=colors)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
        ax.axvline(metrics["methods"]["qwen"][measure], color="#436782", linewidth=1, linestyle="--")
        ax.set(yticks=y, yticklabels=[NAMES[k] for k in PRIMARY], xlim=(0, max(values) * 1.19),
               xlabel="MRR" if measure == "mrr" else "Recall@5")
        ax.grid(axis="x", alpha=.15)
    axes[0].invert_yaxis()
    fig.suptitle(f"{name}: {metrics['questions']:,} questions, shared within-paper candidates")
    save_plot(out, name.casefold().replace(" ", "_") + "_comparison", fig)


def ablation_plot(out, dev, test):
    v, t = contrasts(dev), contrasts(test)
    indices = np.arange(len(v))
    fig, ax = plt.subplots(figsize=(9, 4.2), layout="constrained")
    ax.barh(indices - .17, [r["mrr_delta"] for r in v], .30, label="Validation", color="#a4b5c7")
    ax.barh(indices + .17, [r["mrr_delta"] for r in t], .30, label="Fresh holdout", color="#584caa")
    ax.set(yticks=indices, yticklabels=[r["control"] for r in v], xlabel="MRR with component minus matched control")
    ax.axvline(0, color="#252a32", linewidth=1)
    ax.grid(axis="x", alpha=.16)
    ax.legend()
    ax.invert_yaxis()
    save_plot(out, "ablation", fig)


def training_plot(out, lock):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained")
    for name in ("v2_a", "v2_a_structure", "v2_b", "v2_selected", "selected_random_only"):
        spec = lock["specs"][name]
        if name != "v2_selected" and spec["name"] == lock["selected"]["name"]:
            continue
        rows = load_json(out / "training" / f"{spec['name']}.json")["history"]
        epochs = [row["epoch"] for row in rows]
        label = NAMES[name]
        axes[0].plot(epochs, [row["loss"] for row in rows], label=label, marker=".", markersize=3)
        axes[1].plot(epochs, [row["validation"]["mrr"] for row in rows], label=label, marker=".", markersize=3)
        best = spec["best_epoch"]
        axes[1].scatter(best, rows[best - 1]["validation"]["mrr"], marker="D", s=17)
    axes[1].axhline(lock["qwen_validation"]["mrr"], label="Frozen Qwen", color="#666", linestyle="--")
    for axis, label in zip(axes, ("Weighted pairwise loss", "Validation MRR")):
        axis.set(xlabel="Epoch", ylabel=label)
        axis.grid(alpha=.18)
    axes[1].legend(fontsize=8)
    save_plot(out, "training_curves", fig)


def confidence_plot(out):
    ci = load_json(out / "bootstrap.json")["methods"]
    names = ("v2_selected", "selected_random_only")
    fig, ax = plt.subplots(figsize=(9, 2.8), layout="constrained")
    for i, name in enumerate(names):
        point = ci[name]["delta_mrr"]
        low, high = ci[name]["paired_question_ci95"]
        ax.errorbar(point, i, xerr=[[point - low], [high - point]], fmt="o", color="#584caa", capsize=4)
    ax.axvline(0, linewidth=1, color="#22283b")
    ax.axvline(.02, linewidth=1, color="#8393ac", linestyle="--", label="0.02 MRR target")
    ax.set(yticks=range(len(names)), yticklabels=[NAMES[name] for name in names],
           xlabel="Paired MRR difference vs frozen Qwen")
    ax.invert_yaxis()
    ax.legend(loc="best")
    save_plot(out, "confidence_intervals", fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("artifacts/v2"))
    args = cli.parse_args()
    out = args.out
    val = load_json(out / "validation_metrics.json")
    test = load_json(out / "test_metrics.json")
    summary = {"validation": audit(out, "validation"), "test": audit(out, "test")}
    save(out / "predictions_audit.json", summary)
    comparison(out, "Validation", val)
    comparison(out, "Holdout", test)
    ablation_plot(out, val, test)
    training_plot(out, load_json(out / "selection_lock.json"))
    confidence_plot(out)
    save(out / "ablation_effects.json", {"validation": contrasts(val), "test": contrasts(test)})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
