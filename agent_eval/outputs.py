"""Create plots and a blinded, unfilled review sheet from the recorded holdout."""
import csv
from hashlib import sha256
import os
from random import Random

from .data import cases, CACHE
from .metrics import score
from .run import OUTPUT, METHODS, read_log, load, write
from .source_audit import SAMPLE

NAMES = ["V2 per paper", "BM25 single", "Fixed", "Full",
         "BM25 agents", "No adaptation", "No verification"]


def plot(agg, path, split):
    os.environ.setdefault("MPLCONFIGDIR", str(CACHE/"mpl"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    from matplotlib.lines import Line2D

    values = [agg["methods"][m] for m in METHODS]
    n = values[0]["counts"]["positives"]
    neg = values[0]["counts"]["negatives"]
    xs = list(range(len(values)))
    navy, blue, orange = "#182f50", "#3567b7", "#a65324"
    matplotlib.rcParams.update({"font.size": 10, "text.color": navy, "svg.hashsalt": "paperlens",
                                  "xtick.color": navy, "ytick.color": navy})
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.6), width_ratios=[1.4, 1, 1], sharey=True)
    fig.subplots_adjust(left=.16, right=.975, top=.72, bottom=.18, wspace=.16)
    fig.text(.04, .91, "Extractive evidence across SemEval system papers", weight="bold", fontsize=18)
    label = {"test": "Holdout", "dev": "Development"}[split]
    fig.text(.04, .845, f"{label}   /   {n} answerable pairs   ·   {neg} missing-measurement questions   ·   abstracts only", fontsize=11)
    axes[0].set_yticks(xs, labels=NAMES)
    panels = [("Paired completion", "paired_completion"), ("Target precision", "target_precision"),
              ("Correct refusal", "correct_refusal")]
    for ax, (label, metric) in zip(axes, panels):
        ax.set_title(label, loc="left", pad=11, weight="bold", fontsize=11)
        ax.set_xlim(0, 1.19)
        ax.set_ylim(len(xs)-.5, -.5)
        ax.set_xticks([0, .5, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.xaxis.grid(True, color="#dde5f0")
        ax.tick_params(length=0, pad=6)
        for i, row in enumerate(values):
            v = row[metric]
            color = blue if METHODS[i] == "full" else orange if METHODS[i] == "fixed" else "#6d84a3"
            if v is not None:
                ax.barh(i, v, height=.47, color=color)
            ax.text((v or 0)+.02, i, "N/A" if v is None else f"{v:.0%}", va="center", fontsize=9)
    fig.add_artist(Line2D([.04, .965], [.095, .095], color="#dde5f0", linewidth=1, transform=fig.transFigure))
    fig.text(.04, .042, "Completion requires both source-linked numbers. Precision counts target-bearing links among all asserted citations. No human grades.")
    fig.savefig(path, dpi=165, metadata={"Software": "PaperLens"})
    plt.close(fig)


def review(qs, rows):
    sample = SAMPLE | {"test-missing-01", "test-missing-08"}
    selected = [r for r in rows if r["method"] in METHODS and r["id"] in sample]
    Random(17).shuffle(selected)
    out = OUTPUT/"blind-review.csv"
    if out.exists():
        return  # do not overwrite completed annotations
    key = {}
    with out.open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["sample", "question", "source_A", "source_B", "assertions_with_references",
                         "correct_both_or_right_to_abstain", "all_conditions_preserved", "notes"])
        for row in selected:
            case = qs[row["id"]]
            sid = sha256((row["id"] + ":" + row["method"]).encode()).hexdigest()[:10]
            key[sid] = [row["id"], row["method"]]
            result = row.get("result", {})
            cards = {e["id"]:e for e in result.get("evidence", [])}
            claims = []
            for c in result.get("claims", []):
                if c["status"] not in {"supported", "unchecked"}:
                    continue
                ids = [cards.get(eid, {}).get("paper_id", "missing") for eid in c["evidence_ids"]]
                claims.append("[" + ", ".join(ids) + "] " + c["text"])
            writer.writerow([sid, row["topic"], *(p["url"] for p in case["papers"]),
                             "\n".join(claims) or ("Error" if row.get("error") else "No assertion"), "", "", ""])
    write(OUTPUT / "review-key.json", key)


def main():
    meta, rows = read_log("test")
    qs = {c["id"]:c for c in cases(meta["split"])}
    agg = load(OUTPUT / "test.json")
    plot(agg, OUTPUT/"results.png", meta["split"])
    review(qs, rows)
    with (OUTPUT / "per-question.csv").open("w", encoding="utf-8", newline="") as f:
        writer = None
        for r in rows:
            if r["method"] in ("initial", "cold", "warm"):
                continue
            values = score(qs[r["id"]], r)
            values["hits"] = "|".join(values["hits"])
            row = {"id":r["id"], "method":r["method"], "seconds":r["seconds"],
                   **values, **{k:r.get("result", {}).get("budget", {}).get(k) for k in ("calls", "tokens", "retries")}}
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
