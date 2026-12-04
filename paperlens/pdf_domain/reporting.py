"""Audit saved Phase 08 predictions and draw report figures without inference."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .benchmark import KEYS, load, save


LABELS = {
    "raw_bm25": "Raw BM25", "raw_qwen": "Raw Qwen", "raw_ablated": "Raw V1 ablated",
    "raw_uniform": "Raw V2-B uniform", "raw_hard": "Raw V2-B hard",
    "reconstructed_qwen": "Reconstructed Qwen", "reconstructed_uniform": "Reconstructed V2-B",
    "context_qwen": "Context Qwen", "context_uniform": "Context V2-B",
    "selected": "Selected PDF method",
}
METHODS = tuple(LABELS)
COLORS = {"raw_qwen": "#426781", "selected": "#6452aa"}


def audit_data(out, split, scores, papers):
    path = out / f"{split}_predictions.jsonl"
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    expected = {(paper["paper_id"], q["id"]): q["evidence"] for paper in papers
                for q in paper["questions"] if q["status"] == "answerable"}
    assert len(rows) == len(expected)
    means = defaultdict(list)
    for row in rows:
        key = row["paper_id"], row["qid"]
        assert expected.pop(key) == row["gold"]
        allowed = {e["id"]: bool(e["locations"]) for e in row["gold"]}
        for method, grade in row["methods"].items():
            ranks = grade["gold_positions"]
            assert set(allowed) == set(ranks)
            assert 0 <= grade["returned_tokens"] <= 3072 and 0 <= grade["returned_count"] <= 30
            assert all(r is None or (allowed[g] and 1 <= r <= grade["returned_count"]) for g, r in ranks.items())
            first = min((p for p in ranks.values() if p is not None), default=None)
            recomputed = {"mrr_at_30": 1 / first if first else 0.0}
            recomputed |= {f"hit_at_{k}": int(first is not None and first <= k) for k in (1, 3, 5)}
            recomputed |= {f"recall_at_{k}": sum(val is not None and val <= k for val in ranks.values()) / len(ranks)
                           for k in (10, 30)}
            assert all(abs(grade[name] - value) <= 1e-12 for name, value in recomputed.items())
            means[method].append(recomputed)
    assert not expected
    diff = max(abs(float(np.mean([row[key] for row in rr])) - scores["metrics"][method][key])
               for method, rr in means.items() for key in KEYS)
    assert diff <= 1e-12
    return rows, {"questions": len(rows), "records": sum(len(row["methods"]) for row in rows),
                  "scores_max_abs_difference": diff,
                  "predictions_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def save_fig(out, name, fig):
    fig.savefig(out / name, dpi=155, bbox_inches="tight")
    plt.close(fig)


def plot_rankings(out, summary):
    hold = summary["splits"]["holdout"]
    selected = summary["selection"]
    duplicate = f"{selected['profile']}_uniform" if selected["alpha"] == .08 else None
    methods = [key for key in METHODS if key != duplicate]
    n = len(methods)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), layout="constrained", sharey=True)
    names = [LABELS[k] for k in methods]
    for ax, key, title in zip(axes, ("mrr_at_30", "recall_at_30"), ("MRR@30", "Recall@30")):
        values = [hold["metrics"][name][key] for name in methods]
        bars = ax.barh(range(n), values, color=[COLORS.get(name, "#9eb1c0") for name in methods])
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
        ax.set(xlim=(0, max(values) * 1.2), xlabel=title, yticks=range(n), yticklabels=names)
        ax.axvline(hold["metrics"]["raw_qwen"][key], linestyle="--", linewidth=1, color=COLORS["raw_qwen"])
        ax.grid(axis="x", alpha=.15)
    axes[0].invert_yaxis()
    fig.suptitle(f"Frozen PDF-level holdout: {hold['papers']} papers, {hold['answerable_questions']} answerable questions")
    save_fig(out, "pdf_holdout_comparison.png", fig)


def plot_contrasts(out, summary):
    fig, ax = plt.subplots(figsize=(9, 3.6), layout="constrained")
    named = {"full_vs_raw_qwen": "Selected vs raw Qwen", "reranking_same_input": "V2 vs Qwen, same input",
             "reconstruction_qwen": "Qwen: reconstructed vs raw", "full_vs_original_uniform": "Selected vs raw V2"}
    for i, name in enumerate(named):
        line = summary["contrasts"][name]
        x, (lo, hi) = line["mrr_delta"], line["ci95"]
        ax.errorbar(x, i, xerr=[[max(0, x - lo)], [max(0, hi - x)]], color="#6452aa", fmt="o", capsize=4)
    ax.axvline(0, linewidth=1, color="#2c3040")
    ax.axvline(.03, linewidth=1, color="#9eb1c0", linestyle="--", label="0.03 objective")
    ax.set(yticks=range(len(named)), yticklabels=list(named.values()), xlabel="MRR@30 difference · paired paper bootstrap")
    ax.invert_yaxis()
    ax.legend(loc="best")
    ax.margins(y=.24)
    save_fig(out, "pdf_paired_intervals.png", fig)


def plot_lengths(out):
    parsed = load(out / "holdout_papers.json")
    base = [token for paper in parsed for token in paper["profiles"]["raw"]["tokens"]]
    rebuilt = [token for paper in parsed for token in paper["profiles"]["reconstructed"]["tokens"]]
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    bins = [0, 16, 32, 64, 128, 192, 246, 320, 384, 450, 512, max(513, max(base) + 1)]
    ax.hist((base, rebuilt), bins=bins, color=("#426781", "#6452aa"), histtype="step",
            linewidth=2, label=("Raw", "Reconstructed"))
    ax.axvline(246, color="#9eb1c0", linestyle="--", label="QASPER train p95")
    ax.axvline(512, color="#526079", linestyle=":", label="Encoder cap")
    ax.set(xlabel="Qwen tokens per candidate", ylabel="Candidate count", title="Held-out PDF candidate lengths")
    ax.legend()
    save_fig(out, "pdf_length_distribution.png", fig)


def cases(out, rows):
    def delta(r):
        return r["methods"]["selected"]["mrr_at_30"] - r["methods"]["raw_qwen"]["mrr_at_30"]
    result = {"success": max(rows, key=delta), "regression": min(rows, key=delta),
              "raw_reasons": dict(Counter(q["raw_diagnostic"] or "no_checked_failure" for q in rows))}
    save(out / "examples.json", result)
    return result["raw_reasons"]


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("artifacts/v3"))
    args = ap.parse_args()
    out = args.out
    summary = load(out / "evaluation_summary.json")
    manifest = load(out / "manifest.json")
    audits = {}
    for split in ("dev", "holdout"):
        rows, audits[split] = audit_data(out, split, summary["splits"][split], manifest["splits"][split])
    audits["holdout"]["raw_diagnostic_counts"] = cases(out, rows)
    save(out / "metric_audit.json", audits)
    plot_rankings(out, summary)
    plot_contrasts(out, summary)
    plot_lengths(out)
    print(json.dumps(audits, indent=2))


if __name__ == "__main__":
    main()
