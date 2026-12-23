"""Read-only 2.2 and 2.1 log aggregation. No inference or retrieval."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median

import numpy as np

from general_eval.metrics import ratio, score
from general_eval.report21 import (
    COSTS,
    FAILURES,
    MICRO,
    ORIGIN_METRICS,
    QUALITY,
    UPDATES,
    costs,
    failure,
    md_table,
    number,
    read_jsonl,
    sign,
    write_csv,
)

SEED = 20260222
REPLICATES = 10_000
PRIMARY = ("complete", "cited_recall", "model_cited_recall", "target_precision")
FIELDS = QUALITY + tuple("model_" + k for k in ORIGIN_METRICS) + COSTS


def observation(row, q):
    """Trust the original scorer. Recompute the model-only view only if absent (2.1)."""
    m = row.get("metrics") or row["score"]
    model = row.get("model_score")
    if model is None:
        kept = [i for i in row["insights"] if i["status"] == "supported" and i["origin"] == "model"]
        model = score(q, row["evidence"], kept)
    n = m["counts"]["refs"]
    if n != model["counts"]["refs"] or ("refs" in q and len(q["refs"]) != n):
        raise ValueError(f"Different target counts for {q['id']}")
    if q.get("topic") and q["topic"] != row["topic"]:
        raise ValueError(f"Topic mismatch for {q['id']}")
    record = {
        "id": q["id"],
        "arm": row["arm"],
        "kind": q["kind"],
        "domain": q["domain"],
        "cluster": q["cluster"],
        "scope": "answerable" if n else "unanswerable",
        **{k: m[k] for k in QUALITY if k not in {"hit_at_1", "answerable_complete"}},
        "hit_at_1": int(1 in m["hits"]["ranks"].values()) if n else None,
        "answerable_complete": m["complete"] if n else None,
        **{"model_" + k: model[k] for k in ORIGIN_METRICS},
        **costs(row),
        **m["counts"],
        **{"model_" + k: v for k, v in model["counts"].items()},
        "failure": failure(m),
        "missing_cited_refs": " ".join(map(str, sorted(set(range(n)) - set(m["hits"]["cited"])))),
    }
    if record["complete"] not in (0, 1) or not math.isfinite(record["seconds"]) or record["seconds"] < 0:
        raise ValueError(f"Invalid completion or clock for {q['id']}")
    return record


def aggregate(items):
    """Task-level means and pooled rates have distinct denominators."""
    means, counts, pooled = {}, {}, {}
    for metric in FIELDS:
        values = [item[metric] for item in items if item[metric] is not None]
        means[metric] = fmean(values) if values else None
        counts[metric] = len(values)
    for metric, (num, den) in MICRO.items():
        for prefix in ("", "model_"):
            if prefix and metric not in ORIGIN_METRICS:
                continue
            a = sum(r[prefix + num] for r in items)
            b = sum(r[prefix + den] for r in items)
            pooled[prefix + metric] = {"numerator": a, "denominator": b, "rate": ratio(a, b)}
    seconds = sorted(r["seconds"] for r in items)
    passed = sum(r["complete"] for r in items)
    return {
        "n": len(items),
        "passed": passed,
        "failed": len(items) - passed,
        "macro": means,
        "valid_n": counts,
        "pooled": pooled,
        "median_seconds": median(seconds) if seconds else None,
        "p95_seconds": seconds[math.ceil(0.95 * len(seconds)) - 1] if seconds else None,
        "cost_totals": {
            k: sum(r[k] for r in items if r[k] is not None) if counts[k] else None for k in COSTS
        },
        "failures": dict(Counter(r["failure"] for r in items if r["failure"])),
        "complete_without_model_target_coverage": sum(
            r["complete"] and r["refs"] > 0 and r["model_cited_recall"] != 1 for r in items
        ),
    }


def paired(left, right, metric):
    """Resample paired clusters, weighting each valid task equally within a replicate."""
    groups = defaultdict(list)
    for qid in sorted(left.keys() & right.keys()):
        a, b = left[qid], right[qid]
        if a["cluster"] != b["cluster"]:
            raise ValueError(f"Different subject clusters for {qid}")
        if a[metric] is not None and b[metric] is not None:
            groups[a["cluster"]].append(a[metric] - b[metric])
    result = sign(left, right, metric)
    k = len(groups)
    result.update(clusters=k, ci_low=None, ci_high=None)
    if k >= 2:
        keys = sorted(groups, key=str)
        totals = np.array([sum(groups[key]) for key in keys], dtype=float)
        sizes = np.array([len(groups[key]) for key in keys])
        rng = np.random.default_rng(SEED)
        draws = rng.integers(k, size=(REPLICATES, k))
        replicates = totals[draws].sum(axis=1) / sizes[draws].sum(axis=1)
        low, high = np.quantile(replicates, [0.025, 0.975], method="linear")
        result.update(ci_low=float(low), ci_high=float(high))
    return result


def breakdown(arms, questions):
    for field in ("all", "scope", "kind", "domain", "cluster"):
        if field == "all":
            expected = {"all": len(questions)}
        elif field == "scope":
            # The question metadata may omit refs. The scorer supplies this denominator.
            expected = Counter(
                "unanswerable" if q["kind"] == "unanswerable" else "answerable" for q in questions.values()
            )
        else:
            expected = Counter(q[field] for q in questions.values())
        for value, total in sorted(expected.items(), key=lambda pair: str(pair[0])):
            for name, rows in arms.items():
                summary = aggregate([r for r in rows.values() if r.get(field, "all") == value])
                yield {
                    "arm": name,
                    "split_by": field,
                    "group": value,
                    "expected": total,
                    "missing": total - summary["n"],
                    **{k: summary[k] for k in ("n", "passed", "failed")},
                    **summary["macro"],
                    **{k + "_n": v for k, v in summary["valid_n"].items()},
                }


def calculate(rows, question_rows, reference=None):
    questions = {q["id"]: q for q in question_rows}
    if len(questions) != len(question_rows) or not questions:
        raise ValueError("Empty or duplicated question IDs")
    if any(q.get("cluster") is None or not str(q["cluster"]).strip() for q in question_rows):
        raise ValueError("A nonempty cluster is required for every question")
    arms = defaultdict(dict)
    samples = []
    skipped = Counter()
    for row in rows:
        arm = row.get("arm") or row.get("config", {}).get("name")
        if not arm:
            raise ValueError(f"Missing arm for {row.get('id')}")
        if arm in UPDATES:
            skipped[arm] += 1
            continue
        qid = row["id"]
        if qid not in questions or qid in arms[arm]:
            raise ValueError(f"Unknown or duplicated result {qid} / {arm}")
        item = observation(row | {"arm": arm}, questions[qid])
        arms[arm][qid] = item
        samples.append(item)
    if not samples:
        raise ValueError("No main-arm observations")
    if reference is None:
        reference = "full" if "full" in arms else next(iter(arms))
    if reference not in arms:
        raise ValueError(f"Missing reference arm {reference}")
    pairs = [
        {"left": reference, "right": name, **paired(arms[reference], data, k)}
        for name, data in arms.items()
        if name != reference
        for k in PRIMARY
    ]
    groups = list(breakdown(arms, questions))
    missing = {name: sorted(questions.keys() - data.keys()) for name, data in arms.items()}
    result = {
        "questions": len(questions),
        "main_rows": len(samples),
        "excluded_updates": dict(skipped),
        "missing": {name: ids for name, ids in missing.items() if ids},
        "reference": reference,
        "arms": {name: aggregate(list(data.values())) for name, data in arms.items()},
        "bootstrap": {
            "unit": "cluster",
            "seed": SEED,
            "replicates": REPLICATES,
            "method": "paired percentile 95%",
        },
        "paired": pairs,
        "groups": [
            {
                key: r[key]
                for key in (
                    "arm",
                    "split_by",
                    "group",
                    "expected",
                    "n",
                    "missing",
                    "passed",
                    "failed",
                    "complete",
                )
            }
            for r in groups
        ],
    }
    return result, samples, groups


def render(data):
    arms = data["arms"]

    def task_means(names, labels):
        def show(a, k):
            return f"{number(a['macro'][k])} ({a['valid_n'][k]})" if a["valid_n"][k] else "—"

        return md_table(["方案", *labels], [[name, *(show(a, k) for k in names)] for name, a in arms.items()])

    def pool(a, k):
        p = a["pooled"][k]
        return f"{number(p['rate'])} ({p['numerator']}/{p['denominator']})" if p["denominator"] else "—"

    parts = [
        "# PaperLens · 逐题评测汇总",
        (
            f"输入 {data['source']}，题库 {data['questions']} 题，主对照记录 {data['main_rows']} 条。"
            f"排除更新实验辅助行 {sum(data['excluded_updates'].values())} 条。分数来自原自动评分器，未经人工答案审核。"
        ),
        "日志缺题，详见 summary.json。缺少的运行不算失败。" if data["missing"] else "各方案均覆盖全部问题。",
        "## 任务完成与证据目标",
        (
            "有据题须命中全部目标和对应证据，错误前提题还须识别冲突。缺证题须明确拒答且不保留肯定断言。"
            "各率为有效题的算术均值，括号内为实际题数。模型项仅保留通过本方案检查的模型生成结论。"
            "有目标但没有保留生成结论时，该题的生成目标召回为零。横线表示无可用分母。"
        ),
        md_table(
            ["方案", "通过", "失败", "已运行", "完成率"],
            [[n, a["passed"], a["failed"], a["n"], a["macro"]["complete"]] for n, a in arms.items()],
        ),
        task_means(
            (
                "answerable_complete",
                "correct_refusal",
                "conflict_detected",
                "answer_recall",
                "cited_recall",
                "model_cited_recall",
                "target_precision",
            ),
            (
                "有据完成",
                "缺证拒答",
                "冲突识别",
                "目标词召回",
                "带证据目标召回",
                "生成带证据目标召回",
                "目标链接精度",
            ),
        ),
        "## 检索与引用",
        "首条命中要求首位证据对应至少一个目标。MRR 采用首个命中的倒数排名，R@k 是前 k 条证据覆盖的参考目标比例。",
        task_means(
            ("hit_at_1", "mrr", "recall_at_5", "recall_at_10", "paper_recall", "evidence_recall"),
            ("首条命中", "MRR", "R@5", "R@10", "论文召回", "证据召回"),
        ),
        (
            "下表合并计数，括号内是分子和实际分母。引用支持是词面代理，定位覆盖要求断言至少有一个可解析引用。"
            "目标链接精度要求链接与对应答案锚点匹配。"
        ),
        md_table(
            ["方案", "支持/断言", "可定位/断言", "相关/链接", "命中/目标", "生成命中/目标"],
            [
                [
                    n,
                    *(
                        pool(a, k)
                        for k in (
                            "citation_support",
                            "citation_coverage",
                            "target_precision",
                            "cited_recall",
                            "model_cited_recall",
                        )
                    ),
                ]
                for n, a in arms.items()
            ],
        ),
        "## 耗时和预算",
        (
            "耗时按题统计，P95 采用最近秩。各项预算按记录求和，含重试。缺失用量不会从结论缓存推算。"
            "各指标有效题数见 by_group.csv。计时包括日志实际记录的模型加载影响。"
        ),
        md_table(
            [
                "方案",
                "均值秒",
                "中位秒",
                "P95 秒",
                "合计秒",
                "总 Token",
                "输出 Token",
                "调用",
                "重试",
                "警告",
            ],
            [
                [
                    n,
                    a["macro"]["seconds"],
                    a["median_seconds"],
                    a["p95_seconds"],
                    *(
                        a["cost_totals"][k]
                        for k in (
                            "seconds",
                            "tokens",
                            "completion_tokens",
                            "calls",
                            "retries",
                            "warning_count",
                        )
                    ),
                ]
                for n, a in arms.items()
            ],
        ),
    ]
    if data["paired"]:
        parts.extend(
            [
                "## 按题配对",
                (
                    f"以 {data['reference']} 减各对照。仅纳入双方有值的同题结果。胜负按较大值为优，双侧精确符号检验排除平局，"
                    "全部平局时不计算 p。该检验按题计算，题间相关且未校正多重比较，结果仅供探索。"
                ),
                (
                    f"95% 区间按 cluster 对整个主题有放回重采样 {REPLICATES:,} 次，随机种子 {SEED}。每次对入样的配对题差值求均值，"
                    "取 2.5% 与 97.5% 分位数。少于两个有效主题时不报区间。主题数较少时区间不稳定。"
                ),
                md_table(
                    [
                        "对照",
                        "指标",
                        "配对题",
                        "主题",
                        "胜",
                        "平",
                        "负",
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
                                "wins",
                                "ties",
                                "losses",
                                "mean_delta",
                                "ci_low",
                                "ci_high",
                                "p_two_sided",
                            )
                        ]
                        for r in data["paired"]
                    ],
                ),
            ]
        )
        parts.append("![配对均值差与主题聚类区间](paired.png)")
    for field, label in (("kind", "题型"), ("domain", "领域")):
        parts.extend(
            [
                f"## 按{label}统计",
                md_table(
                    [label, "方案", "通过", "失败", "实测", "缺少", "完成率"],
                    [
                        [r[k] for k in ("group", "arm", "passed", "failed", "n", "missing", "complete")]
                        for r in data["groups"]
                        if r["split_by"] == field
                    ],
                ),
            ]
        )
    parts.extend(
        [
            "## 失败定位",
            "按首个未满足的评分条件归类。每题详细记录见 samples.csv，失败题、缺少的参考索引见 failures.csv。",
            md_table(
                ["方案", *FAILURES.values()],
                [[n, *(a["failures"].get(k, 0) for k in FAILURES)] for n, a in arms.items()],
            ),
            "![逐题均值与实际分母](overview.png)",
        ]
    )
    return "\n\n".join(parts) + "\n"


def plot(data, path):
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    arms = data["arms"]
    fig = Figure(figsize=(11, max(5, 1.05 * len(arms) + 1.2)), layout="constrained", facecolor="#f7f9fc")
    fig.suptitle(
        "PaperLens   /   Task averages and eligible sample counts",
        fontsize=15,
        weight="bold",
        color="#192e4d",
    )
    titles = (
        "Task completion",
        "Cited target recall",
        "Cited target recall • generated only",
        "Target link precision",
    )
    for ax, metric, title in zip(fig.subplots(2, 2).flat, PRIMARY, titles, strict=True):
        ax.set_title(title, loc="left", color="#243856", fontsize=11, pad=10)
        for y, (name, arm) in enumerate(arms.items()):
            val = arm["macro"][metric]
            label = f"{val:.1%}" if val is not None else "N/A"
            if val is not None:
                ax.barh(
                    y, val, height=0.57, color="#2352ba" if name == data["reference"] else "#95afcf", zorder=2
                )
            ax.text(
                (val or 0) + 0.024,
                y,
                f"{label}  n={arm['valid_n'][metric]}",
                fontsize=9,
                color="#20344e",
                va="center",
            )
        ax.set_yticks(range(len(arms)), list(arms))
        ax.set_ylim(len(arms) - 0.4, -0.6)
        ax.set_xlim(0, 1.42)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="x", color="#dce5ef", zorder=0)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, labelsize=9, colors="#40536e")
    fig.savefig(path, dpi=150)


def plot_intervals(data, path):
    from matplotlib.figure import Figure

    pairs = data["paired"]
    fig = Figure(figsize=(10, max(3.5, len(pairs) * 0.41 + 1.15)), layout="constrained", facecolor="#f7f9fc")
    fig.suptitle(
        f"{data['reference']} minus comparator   /   paired differences, 95% cluster intervals",
        fontsize=13,
        weight="bold",
        color="#192e4d",
    )
    ax = fig.subplots()
    ax.axvline(0, color="#526682", linewidth=1, linestyle="--")
    limits = [abs(r[k]) for r in pairs for k in ("ci_low", "ci_high", "mean_delta") if r[k] is not None]
    bound = max(0.05, max(limits, default=0)) * 110
    for i, row in enumerate(pairs):
        y = len(pairs) - i
        if i and i % len(PRIMARY) == 0:
            ax.axhline(y + 0.5, color="#d5dee9")
        delta = row["mean_delta"]
        if delta is not None:
            if row["ci_low"] is not None:
                ax.hlines(y, 100 * row["ci_low"], 100 * row["ci_high"], color="#7b9ed8", linewidth=3)
            ax.scatter(100 * delta, y, s=35, color="#184fa9", zorder=3)
        label = f"{100 * delta:+.1f} pp" if delta is not None else "N/A"
        ax.text(
            1.01,
            y,
            f"{label}   n={row['paired']}",
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=9,
            color="#273753",
        )
    ax.set_xlim(-bound, bound)
    ax.set_ylim(0.4, len(pairs) + 0.6)
    ax.set_yticks(range(len(pairs), 0, -1), [f"{r['right']}  /  {r['metric']}" for r in pairs])
    ax.set_xlabel("Difference in percentage points", color="#40536e")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=5, labelsize=9, colors="#40536e")
    fig.savefig(path, dpi=150)


def report(path, questions, out, reference=None):
    data, samples, groups = calculate(read_jsonl(path), read_jsonl(questions), reference)
    data.update(
        source=path.name,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        questions_source=questions.name,
        questions_sha256=hashlib.sha256(questions.read_bytes()).hexdigest(),
    )
    out.mkdir(exist_ok=True, parents=True)
    plot(data, out / "overview.png")
    if data["paired"]:
        plot_intervals(data, out / "paired.png")
    write_csv(out / "samples.csv", samples, ["id", "arm"])
    write_csv(out / "by_group.csv", groups, ["arm", "split_by", "group"])
    write_csv(out / "paired.csv", data["paired"], ["left", "right", "metric"])
    columns = (
        "id",
        "arm",
        "kind",
        "domain",
        "cluster",
        "failure",
        "missing_cited_refs",
        "refs",
        "retrieved",
        "answered",
        "grounded",
        "model_grounded",
    )
    write_csv(out / "failures.csv", [{k: r[k] for k in columns} for r in samples if r["failure"]], columns)
    (out / "summary.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
    )
    (out / "report.md").write_text(render(data), encoding="utf8")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--input", "--questions", "--out"):
        parser.add_argument(flag, type=Path, required=True)
    parser.add_argument("--reference", help="Reference arm, default full or first observed arm")
    args = parser.parse_args()
    summary = report(args.input, args.questions, args.out, args.reference)
    print(
        f"{summary['main_rows']} observations, {len(summary['arms'])} arms, reference {summary['reference']}"
    )
