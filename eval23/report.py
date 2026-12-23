"""Read-only postprocessing of complete PaperLens 2.3 experiment logs.

python -m eval23.report --dev
python -m eval23.report
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from eval22 import report as base
from general_eval.metrics import has, norm, ratio
from general_eval.report21 import md_table, read_jsonl, write_csv

BASE = Path(__file__).resolve().parent
OUT = BASE.parent / "artifacts/agent23"
ARMS = ("matrix", "v22", "single", "one")
FLOW_ARMS = ("matrix", "v22", "one")
OUTCOMES = {
    "no_card": ("Not retrieved", "#61778e"),
    "not_selected": ("No matching selection", "#a9bdd0"),
    "no_saved_draft_hit": ("No matching saved draft", "#e2ac55"),
    "draft_only": ("Draft hit lost", "#c75d49"),
    "other_final": ("Other final hit", "#9e8ac9"),
    "model": ("Generated hit", "#264c9e"),
}


def matching_ids(ref, cards):
    """Use the original page, passage and boundary tests. No model is loaded."""
    quote = norm(ref["quote"])
    for card in cards:
        if (card["paper_id"], card["page"]) != (ref["paper_id"], ref["page"]):
            continue
        text = norm(card["text"])
        if (quote in text or text in quote) and has(text, ref["answer"]):
            yield card["id"]


def stages(q, row):
    """Count each target exactly once. Links must join the matching evidence ID."""
    refs = q["refs"]
    m = row["metrics"]["hits"]
    ranks = {int(i): v for i, v in m["ranks"].items()}
    final = set(m["cited"])
    model = set(row["model_score"]["hits"]["cited"])
    if not model <= final <= ranks.keys() <= set(range(len(refs))):
        raise ValueError(f"Inconsistent target indices in {q['id']}")
    ledger = row["phase"]["ledger"]
    records = []
    for i, ref in enumerate(refs):
        cards = set(matching_ids(ref, row["evidence"])) if i in ranks else set()
        if i in ranks and row["evidence"][ranks[i] - 1]["id"] not in cards:
            raise ValueError(f"Could not reproduce target location {q['id']} / {i}")
        terms = [ref["answer"], *ref["aliases"]]

        def mentions(text, terms=terms):
            return any(has(norm(text), term) for term in terms)

        selected = [
            a["evidence_id"]
            for a in ledger
            if a["evidence_id"] in cards and mentions(a["premise"])
        ]
        draft_ids = []
        for insight in row["insights"]:
            if not cards.intersection(insight["evidence_ids"]):
                continue
            text = insight.get("draft")
            if text is None and (
                insight["origin"] == "model" or insight.get("verbatim")
            ):
                text = insight["text"]
            if text and mentions(text):
                draft_ids.append(insight["id"])
        if i in model:
            outcome = "model"
        elif i in final:
            outcome = "other_final"
        elif i not in ranks:
            outcome = "no_card"
        elif not selected:
            outcome = "not_selected"
        else:
            outcome = "draft_only" if draft_ids else "no_saved_draft_hit"
        records.append(
            {
                "arm": row["arm"],
                "id": q["id"],
                "cluster": q["cluster"],
                "kind": q["kind"],
                "ref": i,
                "paper_id": ref["paper_id"],
                "page": ref["page"],
                "rank": ranks.get(i),
                "retrieved": int(i in ranks),
                "selected": int(bool(selected)),
                "draft": int(bool(draft_ids)),
                "final": int(i in final),
                "generated": int(i in model),
                "selected_evidence": " ".join(sorted(set(selected))),
                "draft_insights": " ".join(sorted(set(draft_ids))),
                "outcome": outcome,
            }
        )
    return records


def flow_counts(targets):
    counts = Counter(t["outcome"] for t in targets)
    totals = {
        key: sum(r[key] for r in targets)
        for key in ("retrieved", "selected", "draft", "final", "generated")
    }
    return {
        "targets": len(targets),
        **totals,
        **{key: counts[key] for key in OUTCOMES},
        "retrieved_minus_selected": totals["retrieved"] - totals["selected"],
        "final_outside_selection": sum(
            r["final"] and not r["selected"] for r in targets
        ),
        "selected_recall": ratio(totals["selected"], len(targets)),
        "selected_given_retrieved": ratio(totals["selected"], totals["retrieved"]),
    }


def selection(rows, questions, samples):
    records = []
    targets = []
    pairs = []
    indexed = {(r["arm"], r["id"]): r for r in samples}
    for row in rows:
        key = row["arm"], row["id"]
        if key[0] not in FLOW_ARMS:
            continue
        q = questions[key[1]]
        subset = stages(q, row)
        targets.extend(subset)
        records.append(
            {
                "arm": key[0],
                "id": q["id"],
                "kind": q["kind"],
                "cluster": q["cluster"],
                "cards": len(row["evidence"]),
                "sentences": len(row["phase"]["ledger"]),
                **flow_counts(subset),
                **{
                    k: indexed[key][k]
                    for k in (
                        "complete",
                        "correct_refusal",
                        "seconds",
                        "tokens",
                        "retries",
                    )
                },
            }
        )
    summary = {}
    arms = {}
    for name in FLOW_ARMS:
        cases = {r["id"]: r for r in records if r["arm"] == name}
        if cases:
            arms[name] = cases
            summary[name] = flow_counts([t for t in targets if t["arm"] == name])
    for control in ("v22", "one"):
        if "matrix" not in arms or control not in arms:
            continue
        for metric in ("selected_recall", "selected_given_retrieved"):
            pairs.append(
                {
                    "left": "matrix",
                    "right": control,
                    **base.paired(arms["matrix"], arms[control], metric),
                }
            )
    return records, targets, summary, pairs


def plot_flow(summary, path):
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    fig = Figure(figsize=(10.4, 2.5 + len(summary) * 0.68), facecolor="#f7f9fc")
    ax = fig.add_axes([0.12, 0.34, 0.83, 0.43], facecolor="#f7f9fc")
    fig.text(
        0.045,
        0.88,
        "Where reference facts end up",
        fontsize=15,
        weight="bold",
        color="#192e4d",
    )
    fig.text(
        0.045,
        0.80,
        "Every annotated target is counted once. Unanswerable questions have no targets.",
        fontsize=9,
        color="#40536e",
    )
    for y, (name, row) in enumerate(summary.items()):
        pos = 0
        for key, (caption, color) in OUTCOMES.items():
            width = ratio(row[key], row["targets"]) or 0
            ax.barh(
                y,
                width,
                left=pos,
                height=0.59,
                color=color,
                label=caption if y == 0 else None,
            )
            if width >= 0.045:
                ax.text(
                    pos + width / 2,
                    y,
                    str(row[key]),
                    ha="center",
                    va="center",
                    weight="bold",
                    color="#142748"
                    if key in ("not_selected", "no_saved_draft_hit", "other_final")
                    else "white",
                )
            pos += width
    ax.set_yticks(
        range(len(summary)), [f"{arm}\nn={r['targets']}" for arm, r in summary.items()]
    )
    ax.set_ylim(len(summary) - 0.43, -0.57)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, colors="#40536e")
    fig.legend(
        ncol=3,
        loc="lower center",
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, 0.04),
    )
    fig.savefig(path, dpi=160)


def plot_ablation(data, path):
    """Show absolute performance, not hypothetical differences for absent arms."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    flow = data["selection"]
    fig = Figure(figsize=(10.6, 4.65), facecolor="#f7f9fc")
    title = "Selection ablation" if "one" in flow else "Development baseline"
    fig.text(0.054, 0.9, title, fontsize=15, weight="bold", color="#192e4d")
    fig.text(
        0.054,
        0.83,
        "Reference coverage (pooled across targets) and complete answers (all tasks)",
        fontsize=10,
        color="#40536e",
    )
    ax = fig.add_axes([0.085, 0.245, 0.87, 0.53], facecolor="#f7f9fc")
    positions = list(range(5))
    step = 0.75 / len(flow)
    for j, (arm, r) in enumerate(flow.items()):
        labels = ["retrieved", "selected", "generated", "final"]
        values = [ratio(r[k], r["targets"]) for k in labels] + [
            data["arms"][arm]["macro"]["complete"]
        ]
        xs = [k + (j - (len(flow) - 1) / 2) * step for k in positions]
        bars = ax.bar(
            xs,
            values,
            step * 0.87,
            label=arm,
            color={"matrix": "#264c9e", "one": "#cf8732", "v22": "#93a8c6"}[arm],
            zorder=2,
        )
        ax.bar_label(
            bars,
            labels=[f"{v:.0%}" for v in values],
            padding=4,
            fontsize=8,
            color="#192e4d",
        )
    ax.set_xticks(
        positions,
        ["Retrieved", "Selected", "Cited, model", "Cited, all", "Task completion"],
    )
    ax.set_ylim(0, 1.16)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#dce5ef", zorder=0)
    ax.tick_params(length=0, pad=6, labelsize=9, colors="#40536e")
    fig.legend(ncol=3, loc="lower center", frameon=False, bbox_to_anchor=(0.5, 0.02))
    fig.savefig(path, dpi=160)


def compare_stages(rows, targets):
    """Check the ablation's common-shortlist assumption rather than presuming it."""
    ordered = {(r["arm"], r["id"]): tuple(e["id"] for e in r["evidence"]) for r in rows}
    observed = {(t["arm"], t["id"], t["ref"]): t for t in targets}
    comparable = {}
    differences = []
    for control in ("v22", "one"):
        cases = sorted(
            q for a, q in ordered if a == "matrix" and (control, q) in ordered
        )
        if not cases:
            continue
        equal = {q: ordered["matrix", q] == ordered[control, q] for q in cases}
        comparable[control] = {"same_ordered_ids": sum(equal.values()), "n": len(equal)}
        for (arm, q, i), left in observed.items():
            if arm != "matrix":
                continue
            right = observed[control, q, i]
            differences.append(
                {
                    "id": q,
                    "ref": i,
                    "cluster": left["cluster"],
                    "control": control,
                    "same_ordered_ids": int(equal[q]),
                    "matrix_outcome": left["outcome"],
                    "control_outcome": right["outcome"],
                    **{
                        k + "_delta": left[k] - right[k]
                        for k in (
                            "retrieved",
                            "selected",
                            "draft",
                            "final",
                            "generated",
                        )
                    },
                }
            )
    return comparable, differences


def flow_markdown(data):
    names = data["selection"]
    parts = [
        "## 选句与改写",
        (
            "按全部有据题的参考事实汇总，同篇同页的候选引文还必须覆盖答案锚点。"
            "原句入选要求事实记录指向对应证据且出现答案或别名。可见草稿统计保留的 draft、最终模型归纳及标为逐字复述的条目。"
            "各阶段独立计数。同一块里有多句时，最终引文命中可能越过选句命中。"
            "未保存的草稿无法判断，不能把未命中一律归因于写作或核验。"
        ),
        md_table(
            [
                "方案",
                "总目标",
                "检出",
                "原句入选",
                "可见草稿",
                "最终命中",
                "其中模型",
                "未选中却最终命中",
            ],
            [
                [
                    name,
                    *(
                        r[k]
                        for k in (
                            "targets",
                            "retrieved",
                            "selected",
                            "draft",
                            "final",
                            "generated",
                            "final_outside_selection",
                        )
                    ),
                ]
                for name, r in names.items()
            ],
        ),
        (
            "按最终命中优先分类，以下各列互斥。其他最终命中包括摘录，以及评分器允许的有据反驳。"
            "未入选一栏只计已检出且最终未命中的目标。索引从 0 起，见 [逐题记录](selection.csv) 和 [逐目标记录](selection_targets.csv)。"
        ),
        md_table(
            [
                "方案",
                "检索未中",
                "未入选",
                "入选后无可见草稿命中",
                "仅草稿命中后丢失",
                "其他最终命中",
                "模型命中",
            ],
            [[name, *(r[k] for k in OUTCOMES)] for name, r in names.items()],
        ),
        "![逐项参考事实的去向](selection.png)",
        "![各阶段绝对命中率](ablation.png)",
    ]
    if data["selection_pairs"]:
        parts.extend(
            [
                (
                    "消融方案 one 每篇只取首个最佳原句，matrix 允许补选。单次 RAG 没有同构的原句选择阶段。"
                    "下表记录与 matrix 检索结果的逐题证据 ID 及顺序一致数。候选不同的题不能把最终差异单独归因于补选。"
                    "[逐目标变化](selection_changes.csv) 中各列为 matrix 减对照，1 表示新增命中，−1 表示丢失。"
                ),
                md_table(
                    ["对照", "有序证据相同", "总题数"],
                    [
                        [k, v["same_ordered_ids"], v["n"]]
                        for k, v in data["shortlists"].items()
                    ],
                ),
                (
                    "下表为逐题入选率之差，以 matrix 减对照，使用与总表相同的主题组配对重采样。"
                    "selected_recall 的分母为当题所有事实，selected_given_retrieved 的分母为当题已检出的事实，各自排除分母为零的题。"
                ),
                md_table(
                    [
                        "对照",
                        "指标",
                        "配对题",
                        "主题",
                        "均值差",
                        "区间下限",
                        "区间上限",
                        "双侧 p",
                    ],
                    [
                        [
                            r[k]
                            for k in (
                                "right",
                                "metric",
                                "paired",
                                "clusters",
                                "mean_delta",
                                "ci_low",
                                "ci_high",
                                "p_two_sided",
                            )
                        ]
                        for r in data["selection_pairs"]
                    ],
                ),
            ]
        )
    return "\n\n".join(parts) + "\n"


def report(path, questions, out, *, dev=False):
    qs = read_jsonl(questions)
    rows = read_jsonl(path)
    if dev:
        rows = [r if "arm" in r else r | {"arm": "v22"} for r in rows]
    expected = ("v22",) if dev else ARMS
    counts = Counter(r["arm"] for r in rows)
    if set(counts) != set(expected) or any(n != len(qs) for n in counts.values()):
        raise ValueError(
            f"Incomplete or unexpected log, expected {len(qs)} records per arm {expected}, got {counts}"
        )
    if any("model_score" not in r or "metrics" not in r for r in rows):
        raise ValueError("Both original metric views are required")
    by_id = {q["id"]: q for q in qs}
    if len(by_id) != (16 if dev else 60) or not all(
        q.startswith("dev23-" if dev else "held23-") for q in by_id
    ):
        raise ValueError("Expected the complete, matching 2.3 question pool")
    rows.sort(key=lambda r: (expected.index(r["arm"]), r["id"]))
    data, samples, groups = base.calculate(
        rows, qs, reference="v22" if dev else "matrix"
    )
    records, targets, summary, pairs = selection(rows, by_id, samples)
    data.update(
        source=path.name,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        questions_source=questions.name,
        questions_sha256=hashlib.sha256(questions.read_bytes()).hexdigest(),
        split="dev" if dev else "heldout",
        selection=summary,
        selection_pairs=pairs,
    )
    data["shortlists"], changes = compare_stages(rows, targets)
    out.mkdir(exist_ok=True, parents=True)
    base.plot(data, out / "overview.png")
    if data["paired"]:
        base.plot_intervals(data, out / "paired.png")
    plot_flow(summary, out / "selection.png")
    plot_ablation(data, out / "ablation.png")
    tables = {
        "samples": samples,
        "by_group": groups,
        "totals": [r for r in groups if r["split_by"] == "all"],
        "paired": data["paired"],
        "failures": [s for s in samples if s["failure"]],
        "selection": records,
        "selection_targets": targets,
        "selection_pairs": pairs,
    }
    if changes:
        tables["selection_changes"] = changes
    for name, table in tables.items():
        write_csv(
            out / (name + ".csv"),
            table,
            ["left", "right", "metric"] if "pair" in name else ["arm", "id"],
        )
    (out / "summary.json").write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf8",
    )
    subtitle = (
        "仅开发集 v22 基线，不含消融对照。"
        if dev
        else "2.3 留出实验，主比较为 matrix 对 v22。"
    )
    main = base.render(data).replace(
        "逐题评测汇总", "2.3 逐题评测汇总\n\n" + subtitle, 1
    )
    (out / "report.md").write_text(main + "\n" + flow_markdown(data), encoding="utf8")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--questions", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dev", action="store_true", help="Verify on dev22.jsonl only")
    args = parser.parse_args()
    split = "dev" if args.dev else "heldout"
    path = args.input or OUT / ("dev22.jsonl" if args.dev else "heldout.jsonl.gz")
    questions = args.questions or BASE / split / "questions.jsonl"
    out = args.out or OUT / ("report_dev22" if args.dev else "report")
    summary = report(path, questions, out, dev=args.dev)
    print(summary["split"], summary["main_rows"], summary["reference"], out)


if __name__ == "__main__":
    main()
