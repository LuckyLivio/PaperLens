"""Offline reporting for scored 2.4 logs. Never invoke a model or rerun retrieval."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import fmean

import numpy as np

from eval22.report import observation
from general_eval.metrics import ratio
from general_eval.report21 import (
    FAILURES,
    ORIGIN_METRICS,
    aggregate,
    md_table,
    number,
    read_jsonl,
    sign,
    write_csv,
)

BASE = Path(__file__).resolve().parent
OUT = BASE.parent / "artifacts/agent24"
SEED, DRAWS = 240, 10_000
PAIR_METRICS = (
    "complete",
    "answerable_complete",
    "accepted_complete",
    "accepted_conflict_detected",
    "survey_complete",
    "comparison_complete",
    "correct_refusal",
    "conflict_detected",
    "cited_recall",
    "model_cited_recall",
    "target_precision",
    "recall_at_10",
    "seconds",
    "tokens",
)
TIMINGS = (
    "shared_seconds",
    "load_seconds",
    "inference_seconds",
    "verification_seconds",
    "input_tokens",
    "final_tokens",
    "decode_tps",
    "combined_tps",
    "cold_seconds",
    "warm_seconds",
)


def paired(left, right, metric):
    """Paired by question. Bootstrap complete topic groups, keeping their original sizes."""
    result = sign(left, right, metric, lower=metric in {"seconds", "tokens"})
    groups = defaultdict(list)
    same = 0
    for key in sorted(left.keys() & right.keys()):
        a, b = left[key], right[key]
        if a[metric] is not None and b[metric] is not None:
            groups[a["cluster"]].append(a[metric] - b[metric])
            same += a["context_hash"] == b["context_hash"]
    n = len(groups)
    result.update(clusters=n, same_ordered_context=same, ci_low=None, ci_high=None)
    if n >= 2:
        diffs = [groups[c] for c in sorted(groups)]
        totals = np.array([sum(g) for g in diffs])
        sizes = np.array([len(g) for g in diffs])
        draws = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
        means = totals[draws].sum(axis=1) / sizes[draws].sum(axis=1)
        low, high = np.quantile(means, [0.025, 0.975], method="linear")
        result.update(ci_low=float(low), ci_high=float(high))
    return result


def usage(row):
    details = row.get("usage", {})
    shared = [
        e["ms"] for e in row.get("events", []) if e["node"] in {"planner", "retrieval", "evidence_agent"}
    ]
    cards = [(e["id"], e["paper_id"], e["page"], e["text"]) for e in row["evidence"]]
    return {
        "cards": len(cards),
        "context_hash": hashlib.sha256(json.dumps(cards, ensure_ascii=False).encode()).hexdigest(),
        "model": row.get("local_name"),
        "cold_seconds": row["seconds"] if row.get("cold") is True else None,
        "warm_seconds": row["seconds"] if row.get("cold") is False else None,
        "shared_seconds": sum(shared) / 1000 if shared else None,
        "load_seconds": details.get("load_seconds"),
        "inference_seconds": details.get("seconds"),
        "verification_seconds": row.get("verification_seconds"),
        "input_tokens": details.get("input"),
        "final_tokens": details.get("final_tokens"),
        "decode_tps": details.get("decode_tps"),
        "combined_tps": details["output"] / details["seconds"]
        if details.get("seconds") and details.get("output") is not None
        else None,
        "finish": details.get("finish"),
        "rejected": len(row.get("rejected", [])),
        "device_MiB": row.get("device_MiB"),
        "torch_peak_MiB": row.get("torch_peak_MiB"),
    }


def source_fields(q):
    def category(names):
        return "mixed" if len(names) > 1 else next(iter(names), "none")

    return {
        "scope": "answerable" if q["refs"] else "unanswerable",
        "source": category({"pdf" if r["page"] else "abstract" for r in q["refs"]}),
        "part": category({r.get("part", "unknown") for r in q["refs"]}),
    }


def targets(q, row, extract, accepted):
    """Use the original hits. Mentions can occur without matching cited evidence."""
    hits = row["metrics"]["hits"]
    ranks = {int(i): rank for i, rank in hits["ranks"].items()}
    generated = set(row["model_score"]["hits"]["cited"])
    quoted = set(extract["hits"]["cited"])
    cited = set(hits["cited"])
    draft = set(row["before"]["hits"]["cited"]) if "before" in row else None
    if not (generated | quoted) <= cited <= ranks.keys() <= set(range(len(q["refs"]))):
        raise ValueError(f"Inconsistent reference hits for {q['id']} / {row['arm']}")
    for i, ref in enumerate(q["refs"]):
        if i in generated:
            outcome = "both" if i in quoted else "generated"
        elif i in quoted:
            outcome = "extract"
        elif i in cited:
            outcome = "other_cited"
        elif i not in ranks:
            outcome = "not_retrieved"
        elif draft is not None and i in draft:
            outcome = "lost_after_check"
        elif i not in hits["answers"]:
            outcome = "missing_term"
        else:
            outcome = "unmatched_link"
        yield {
            "id": q["id"],
            "arm": row["arm"],
            "cluster": q["cluster"],
            "kind": q["kind"],
            "ref": i,
            "paper_id": ref["paper_id"],
            "page": ref["page"],
            "source": "pdf" if ref["page"] else "abstract",
            "part": ref.get("part", "unknown"),
            "rank": ranks.get(i),
            "retrieved": int(i in ranks),
            "before": int(i in draft) if draft is not None else None,
            "final": int(i in cited),
            "accepted": int(i in accepted["hits"]["cited"]),
            "generated": int(i in generated),
            "extract": int(i in quoted),
            "outcome": outcome,
        }


def sample(q, row, scorer):
    if not {"model_score", "metrics"} <= row.keys():
        raise ValueError(f"Expected a screened log for {row['id']} / {row['arm']}")
    item = observation(row, q) | usage(row)
    excerpts = [c for c in row["insights"] if c["origin"] == "extract" and c["status"] == "supported"]
    extract = scorer(q, row["evidence"], excerpts)
    item.update({"extract_" + k: extract[k] for k in ORIGIN_METRICS})
    item.update({"extract_" + k: v for k, v in extract["counts"].items()})
    # The original score treats rejected conflict claims as assertive on false-premise tasks.
    # Keep it, then audit the supported statements and explicit gaps separately.
    kept = [c for c in row["insights"] if c["status"] == "supported" or c["origin"] == "gap"]
    accepted = scorer(q, row["evidence"], kept)
    item.update(
        accepted_complete=accepted["complete"],
        accepted_conflict_detected=accepted["conflict_detected"],
        accepted_grounded=accepted["counts"]["grounded"],
        accepted_refusal=accepted["correct_refusal"],
    )
    if item["tokens"] == 0 and item["completion_tokens"] is None:
        item["completion_tokens"] = 0
    facts = list(targets(q, row, extract, accepted))
    item.update(source_fields(q))
    for kind in ("comparison", "survey"):
        item[kind + "_complete"] = item["complete"] if q["kind"] == kind else None
    if "before" in row:
        b = row["before"]
        if b["counts"]["refs"] != item["refs"] or b["hits"]["ranks"] != row["metrics"]["hits"]["ranks"]:
            raise ValueError(f"Changed candidate metrics for {q['id']}")
        item.update(
            before_complete=b["complete"],
            before_grounded=b["counts"]["grounded"],
            before_asserted=b["counts"]["asserted"],
            lost=sum(f["before"] and not f["final"] for f in facts),
            gained=sum(f["final"] and not f["before"] for f in facts),
        )
    return item, facts


def summarize(items):
    stats = aggregate(items)
    stats.update(
        passed=sum(r["complete"] for r in items), models=sorted({r["model"] for r in items if r["model"]})
    )
    stats["failed"] = len(items) - stats["passed"]
    for k in TIMINGS:
        values = [r[k] for r in items if r[k] is not None]
        stats["valid_n"][k] = len(values)
        stats["macro"][k] = fmean(values) if values else None
        if not k.endswith("_tps"):
            stats["cost_totals"][k] = sum(values) if values else None
    for k in ("device_MiB", "torch_peak_MiB"):
        stats[k] = max((r[k] for r in items if r[k] is not None), default=None)
    stats["accepted"] = {
        "n": len(items),
        "complete": sum(r["accepted_complete"] for r in items),
        "answerable": sum(bool(r["refs"]) for r in items),
        "answerable_complete": sum(r["accepted_complete"] for r in items if r["refs"]),
        "conflicts": stats["valid_n"]["conflict_detected"],
        "conflict_detected": sum(r["accepted_conflict_detected"] or 0 for r in items),
        "refusals": sum(r["accepted_refusal"] or 0 for r in items),
        "unanswerable": stats["valid_n"]["correct_refusal"],
        "grounded": sum(r["accepted_grounded"] for r in items),
        "refs": sum(r["refs"] for r in items),
    }
    screened = [r for r in items if "before_complete" in r]
    if screened:
        stats["verification"] = {
            "n": len(screened),
            **{
                key: sum(r[key] for r in screened)
                for key in (
                    "before_complete",
                    "complete",
                    "before_grounded",
                    "grounded",
                    "refs",
                    "before_asserted",
                    "asserted",
                    "lost",
                    "gained",
                    "rejected",
                )
            },
            "wins": sum(r["complete"] > r["before_complete"] for r in screened),
            "losses": sum(r["complete"] < r["before_complete"] for r in screened),
        }
    return stats


def breakdown(arms, questions):
    metadata = [q | source_fields(q) | {"all": "all"} for q in questions]
    for field in ("all", "scope", "kind", "domain", "cluster", "source", "part"):
        expected = Counter(q[field] for q in metadata)
        for value, n in sorted(expected.items()):
            for name, rows in arms.items():
                subset = [r for r in rows.values() if r.get(field, "all") == value]
                passed = sum(r["complete"] for r in subset)
                result = {
                    "arm": name,
                    "split_by": field,
                    "group": value,
                    "expected": n,
                    "n": len(subset),
                    "missing": n - len(subset),
                    "passed": passed,
                    "accepted_passed": sum(r["accepted_complete"] for r in subset),
                    "failed": len(subset) - passed,
                    "failure_rate": ratio(len(subset) - passed, len(subset)),
                }
                if subset:
                    a = aggregate(subset)
                    result.update(a["macro"])
                    result.update({k + "_n": v for k, v in a["valid_n"].items()})
                    for k, v in a["pooled"].items():
                        result["micro_" + k] = v["rate"]
                        result["micro_" + k + "_num"] = v["numerator"]
                        result["micro_" + k + "_den"] = v["denominator"]
                yield result


def calculate(rows, questions, scorer, primary, split):
    qs = {q["id"]: q for q in questions}
    if not qs or len(qs) != len(questions) or not all(q.get("cluster") for q in questions):
        raise ValueError("Expected distinct questions with topic clusters")
    arms = defaultdict(dict)
    facts = []
    for row in rows:
        arm, qid = row["arm"], row["id"]
        if not arm or qid not in qs or qid in arms[arm]:
            raise ValueError(f"Unexpected or duplicate row {qid} / {arm}")
        item, refs = sample(qs[qid], row, scorer)
        arms[arm][qid] = item
        facts.extend(refs)
    if primary not in arms:
        raise ValueError(f"Missing primary arm {primary}. Available: {', '.join(arms)}")
    if any(r.get("seal") != rows[0].get("seal") for r in rows):
        raise ValueError("Mixed study seals")
    missing = {}
    for arm, index in arms.items():
        gaps = sorted(qs.keys() - index.keys())
        if arm.endswith("oracle") and split != "dev":
            raise ValueError("Oracle is restricted to development")
        if gaps:
            if not (arm.endswith("oracle") and len(gaps) == 1 and not qs[gaps[0]]["refs"]):
                raise ValueError(f"Missing runs for {arm}: {gaps}")
            missing[arm] = gaps
    names = [primary, *sorted((n for n in arms if n != primary), key=lambda n: n != "matrix")]
    pairs = [
        {"left": a, "right": b, **paired(arms[a], arms[b], metric)}
        for a, b in combinations(names, 2)
        for metric in PAIR_METRICS
    ]
    summaries = {name: summarize(list(d.values())) for name, d in arms.items()}
    groups = list(breakdown(arms, questions))
    data = {
        "split": split,
        "primary": primary,
        "questions": len(qs),
        "rows": len(rows),
        "seal": rows[0].get("seal"),
        "missing": missing,
        "arms": summaries,
        "paired": pairs,
        "bootstrap": {
            "unit": "cluster",
            "seed": SEED,
            "replicates": DRAWS,
            "method": "paired percentile 95%",
        },
        "target_parts": [
            {
                "arm": a,
                "part": part,
                "n": len(subset),
                **{
                    key: sum(r[key] for r in subset)
                    for key in ("retrieved", "final", "generated", "extract", "accepted")
                },
            }
            for a in arms
            for part in sorted({f["part"] for f in facts})
            if (subset := [f for f in facts if f["part"] == part and f["arm"] == a])
        ],
        "outcomes": {a: dict(Counter(f["outcome"] for f in facts if f["arm"] == a)) for a in arms},
        "groups": [
            {k: g[k] for k in ("arm", "split_by", "group", "n", "missing", "passed", "failed")}
            for g in groups
        ],
    }
    return data, [r for index in arms.values() for r in index.values()], facts, groups


def changes(samples, primary):
    """Direction of the primary completion difference for every common question."""
    selected = {s["id"]: s for s in samples if s["arm"] == primary}
    for other in samples:
        if other["arm"] == primary or other["id"] not in selected:
            continue
        main = selected[other["id"]]
        delta = main["complete"] - other["complete"]
        yield {
            "left": primary,
            "right": other["arm"],
            "id": other["id"],
            "cluster": other["cluster"],
            "kind": other["kind"],
            "same_ordered_context": int(main["context_hash"] == other["context_hash"]),
            "left_complete": main["complete"],
            "right_complete": other["complete"],
            "outcome": {1: "win", -1: "loss", 0: "tie"}[delta],
            **{
                k + "_delta": main[k] - other[k]
                for k in ("grounded", "model_grounded", "accepted_complete", "seconds", "tokens")
                if main[k] is not None and other[k] is not None
            },
        }


def fraction(num, den):
    return f"{num}/{den} ({num / den:.1%})" if den else "—"


def render(data):
    arms = data["arms"]
    grouped = {(g["arm"], g["split_by"], g["group"]): g for g in data["groups"]}

    def group(name, field, value):
        g = grouped.get((name, field, value))
        return fraction(g["passed"], g["n"]) if g else "—"

    def pooled(a, metric):
        r = a["pooled"][metric]
        return fraction(r["numerator"], r["denominator"])

    def mean(a, key):
        return f"{number(a['macro'][key])} ({a['valid_n'][key]})" if a["valid_n"][key] else "—"

    pairs = [p for p in data["paired"] if p["metric"] == "complete"]
    split = "开发集" if data["split"] == "dev" else "留出集"
    parts = [
        f"# PaperLens 2.4 · {split}逐题自动评测",
        (
            f"{data['questions']} 道题，{data['rows']} 条运行记录。指定方案为 **{data['primary']}**。"
            "按原版词面和来源定位规则计分。结果不代表语义正确率，独立匿名审计须单列。"
        ),
        "开发集 oracle 按规定省略无参考证据的题，配对仅取交集。缺失题号为 "
        + ", ".join(f"{a} / {', '.join(ids)}" for a, ids in data["missing"].items())
        + "。"
        if data["missing"]
        else "表内各方案均覆盖全部题目，保留无回答、警告和失败记录。",
        "## 完整回答",
        md_table(
            ["方案", "全部", "有据", "比较", "综述", "仅 PDF", "缺证拒答", "错误前提识别"],
            [
                [
                    n,
                    fraction(a["passed"], a["n"]),
                    group(n, "scope", "answerable"),
                    group(n, "kind", "comparison"),
                    group(n, "kind", "survey"),
                    group(n, "source", "pdf"),
                    group(n, "kind", "unanswerable"),
                    fraction(
                        round(a["macro"]["conflict_detected"] * a["valid_n"]["conflict_detected"]),
                        a["valid_n"]["conflict_detected"],
                    )
                    if a["valid_n"]["conflict_detected"]
                    else "—",
                ]
                for n, a in arms.items()
            ],
        ),
        (
            "仅 PDF 表示全部目标在 PDF 正文或附录中，排除纯摘要和混合题。"
            "错误前提识别要求至少一条关联反驳信号，整题完成还要求全部目标有出处。"
            "缺证题须全部结论均为证据不足且有明确拒答。横线表示无有效分母。"
        ),
        "![任务完成与证据覆盖](overview.png)",
        "## 仅保留通过核验的陈述及明确缺证标记",
        "原评分器在错误前提题中允许计入被拒绝的陈述。下表只保留 status 为 supported 或 origin 为 gap 的条目，再用原规则打分。该诊断不改变上表或主检验。",
        md_table(
            ["方案", "全部", "有据", "错误前提识别", "缺证拒答", "带出处目标"],
            [
                [
                    name,
                    fraction(v["complete"], v["n"]),
                    fraction(v["answerable_complete"], v["answerable"]),
                    fraction(v["conflict_detected"], v["conflicts"]),
                    fraction(v["refusals"], v["unanswerable"]),
                    fraction(v["grounded"], v["refs"]),
                ]
                for name, v in ((n, a["accepted"]) for n, a in arms.items())
            ],
        ),
        "## 类型与失败",
        md_table(
            ["参考来源", *arms],
            [
                [title, *(group(a, "part", k) for a in arms)]
                for k, title in (
                    ("body", "全在正文"),
                    ("appendix", "全在附录"),
                    ("abstract", "全在摘要"),
                    ("mixed", "多类混合"),
                    ("unknown", "区段未标记"),
                )
                if any(g["split_by"] == "part" and g["group"] == k for g in data["groups"])
            ],
        ),
        md_table(
            ["题型", *arms],
            [
                [k, *(group(a, "kind", k) for a in arms)]
                for k in sorted({g["group"] for g in data["groups"] if g["split_by"] == "kind"})
            ],
        ),
        md_table(
            ["方案", *FAILURES.values()],
            [[n, *(a["failures"].get(k, 0) for k in FAILURES)] for n, a in arms.items()],
        ),
        (
            "未完成题只归入首个匹配类别。词面缺失和引用未对齐可能来自评分规则，不能直接断言模型犯错。"
            "逐题见 [samples.csv](samples.csv)，逐领域与主题的分母和失败率见 [by_group.csv](by_group.csv)。"
        ),
    ]
    if pairs:
        parts.extend(
            [
                "## 整题配对",
                (
                    "产品方案与 matrix 的整题配对为主比较。其余对照供诊断。"
                    "差值为左减右。区间按主题整组有放回重采样 10,000 次，种子 240，取 2.5% 与 97.5% 分位数。"
                    "主题少于两个时不计算区间。双侧精确符号检验排除平局，若全平则不计算 p 值。"
                    "每题等权，同题内有序证据 ID、来源页和原文块字符串都相同才算同证据。"
                ),
                md_table(
                    ["左", "右", "配对", "同证据", "主题", "胜 / 负 / 平", "差值", "95% 区间", "p"],
                    [
                        [
                            p["left"],
                            p["right"],
                            p["paired"],
                            p["same_ordered_context"],
                            p["clusters"],
                            f"{p['wins']} / {p['losses']} / {p['ties']}",
                            p["mean_delta"],
                            f"[{p['ci_low']:.4f}, {p['ci_high']:.4f}]" if p["ci_low"] is not None else "—",
                            p["p_two_sided"],
                        ]
                        for p in pairs
                    ],
                ),
                "逐题差异见 [changes.csv](changes.csv)，其他配对指标见 [paired.csv](paired.csv)。上下文变化的对照包含检索差异，不能只归因于模型。",
            ]
        )
    parts.extend(
        [
            "## 参考事实和引用",
            (
                "前表按题取均值，括号为有效题数。后表按全部目标、全部链接或全部评分断言合并计数。"
                "没有断言的有据题目标召回计零，没有链接的题无链接精度分母。"
            ),
            md_table(
                ["方案", "R@10", "MRR", "带出处目标召回", "生成召回", "摘录召回", "目标链接精度"],
                [
                    [
                        n,
                        *(
                            mean(a, k)
                            for k in (
                                "recall_at_10",
                                "mrr",
                                "cited_recall",
                                "model_cited_recall",
                                "extract_cited_recall",
                                "target_precision",
                            )
                        ),
                    ]
                    for n, a in arms.items()
                ],
            ),
            md_table(
                [
                    "方案",
                    "检出",
                    "带出处",
                    "生成带出处",
                    "摘录带出处",
                    "目标链接精度",
                    "词面支持",
                    "引用覆盖",
                ],
                [
                    [
                        n,
                        *(
                            pooled(a, k)
                            for k in (
                                "evidence_recall",
                                "cited_recall",
                                "model_cited_recall",
                                "extract_cited_recall",
                                "target_precision",
                                "citation_support",
                                "citation_coverage",
                            )
                        ),
                    ]
                    for n, a in arms.items()
                ],
            ),
            (
                "生成与摘录分别限于对应来源且通过核验的断言，两组可能命中同一目标。"
                "错误前提题的总分还可能计入有来源的冲突或证据不足条目。逐目标去向见 [targets.csv](targets.csv)。"
            ),
        ]
    )
    screened = [(n, a["verification"]) for n, a in arms.items() if "verification" in a]
    if screened:
        parts.extend(
            [
                "## 核验前后",
                (
                    "核验前是已解析并关联引文的草稿。解析剔除另列。增减均按同题同一参考目标计算，"
                    "不把验证后消失的目标一律视为误拒。"
                ),
                md_table(
                    [
                        "方案",
                        "解析剔除",
                        "前完成",
                        "后完成",
                        "新增整题",
                        "丢失整题",
                        "前命中",
                        "后命中",
                        "新增目标",
                        "丢失目标",
                    ],
                    [
                        [
                            n,
                            v["rejected"],
                            fraction(v["before_complete"], v["n"]),
                            fraction(v["complete"], v["n"]),
                            v["wins"],
                            v["losses"],
                            fraction(v["before_grounded"], v["refs"]),
                            fraction(v["grounded"], v["refs"]),
                            v["gained"],
                            v["lost"],
                        ]
                        for n, v in screened
                    ],
                ),
            ]
        )
    parts.extend(
        [
            "## 本地成本",
            md_table(
                ["方案", "模型", "总秒", "平均秒", "中位秒", "P95 秒", "冷均秒", "热均秒", "警告"],
                [
                    [
                        n,
                        ", ".join(a["models"]),
                        a["cost_totals"]["seconds"],
                        a["macro"]["seconds"],
                        a["median_seconds"],
                        a["p95_seconds"],
                        mean(a, "cold_seconds"),
                        mean(a, "warm_seconds"),
                        a["cost_totals"]["warning_count"],
                    ]
                    for n, a in arms.items()
                ],
            ),
            md_table(
                [
                    "方案",
                    "总 token",
                    "均 token",
                    "均输入",
                    "均输出",
                    "均最终文本",
                    "加载总秒",
                    "均推理秒",
                    "均核验秒",
                    "解码 token/s",
                    "含预填 token/s",
                    "显存采样 MiB",
                ],
                [
                    [
                        n,
                        a["cost_totals"]["tokens"],
                        a["macro"]["tokens"],
                        mean(a, "input_tokens"),
                        mean(a, "completion_tokens"),
                        mean(a, "final_tokens"),
                        a["cost_totals"]["load_seconds"],
                        mean(a, "inference_seconds"),
                        mean(a, "verification_seconds"),
                        mean(a, "decode_tps"),
                        mean(a, "combined_tps"),
                        a["device_MiB"],
                    ]
                    for n, a in arms.items()
                ],
            ),
            (
                "耗时取日志原值，已含回放时计入各方案的公共阶段。冷启动按模型进程首题或续跑首题标记。"
                "加载计在记录该事件的题上。均输出涵盖日志记录的所有输出 token，最终文本另计。"
                "含预填为逐题输出 token 除以模型调用时长再取均值，分母包含提示处理。跨模型分词不同。显存为设备使用量的最大采样值，含其他进程，不能等同于模型独占峰值。"
            ),
            (
                f"原始日志 `{data['source']}` 的 SHA-256 为 `{data['sha256']}`。"
                "详细分母、运行成本及统计配置见 [summary.json](summary.json)。"
            ),
        ]
    )
    return "\n\n".join(parts) + "\n"


def plot(data, path):
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    arms = data["arms"]
    fig = Figure(figsize=(12, max(3.2, 0.65 * len(arms) + 1.8)), layout="constrained", facecolor="#f6f8fc")
    fig.suptitle(
        "PaperLens 2.4   /   " + data["split"] + "   /   Automated, source-linked scores",
        color="#183451",
        fontsize=14,
        weight="bold",
    )
    metrics = [
        ("Task completion", None, "#2157a0"),
        ("Retrieved targets", "evidence_recall", "#8696ae"),
        ("Cited targets", "cited_recall", "#bc7230"),
        ("Generated & cited", "model_cited_recall", "#56459b"),
    ]
    for col, (ax, (label, metric, color)) in enumerate(
        zip(fig.subplots(1, len(metrics)), metrics, strict=True)
    ):
        values = []
        for a in arms.values():
            p = a["pooled"].get(metric)
            values.append((p["numerator"], p["denominator"]) if p else (a["passed"], a["n"]))
        bars = ax.barh(list(arms), [v / n if n else 0 for v, n in values], height=0.47, color=color, zorder=3)
        ax.bar_label(
            bars,
            labels=[f"{v}/{n}" if n else "n/a" for v, n in values],
            padding=4,
            fontsize=9,
            color="#1a3550",
        )
        ax.set_ylim(len(arms) - 0.5, -0.5)
        ax.set_xlim(0, 1.36)
        ax.set_xticks([0, 0.5, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.tick_params(length=0, pad=5, colors="#384e66", labelleft=col == 0)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#dce4ef")
        ax.set_title(label, fontsize=11, color="#183451", pad=10)
    fig.savefig(path, dpi=150)


def report(path, split, primary, out):
    from .corpus import benchmark

    rows = read_jsonl(path)
    with benchmark(split) as (questions, _, _, score):
        # Page zero is an abstract. Classify cited PDF pages using corpus metadata only.
        pages = {
            (paper["id"], b["page"]): b.get("part", "unknown") if b["page"] else "abstract"
            for paper in read_jsonl(BASE / split / "papers.jsonl")
            for b in paper["blocks"]
        }
        for q in questions:
            for ref in q["refs"]:
                ref["part"] = pages[ref["paper_id"], ref["page"]]
        data, samples, facts, groups = calculate(rows, questions, score, primary, split)
    data.update(
        source=path.name,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        questions_sha256=hashlib.sha256(
            (BASE / split / "questions.jsonl").read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
    )
    out.mkdir(exist_ok=True, parents=True)
    for name, records in {
        "samples": samples,
        "targets": facts,
        "target_parts": data["target_parts"],
        "by_group": groups,
        "paired": data["paired"],
        "changes": list(changes(samples, primary)),
        "failures": [s for s in samples if s["failure"]],
        "totals": [g for g in groups if g["split_by"] == "all"],
        "accepted": [{"arm": k, **v["accepted"]} for k, v in data["arms"].items()],
        "verification": [
            {"arm": k, **v["verification"]} for k, v in data["arms"].items() if "verification" in v
        ],
    }.items():
        write_csv(
            out / (name + ".csv"), records, ["left", "right", "metric"] if name == "paired" else ["arm", "id"]
        )
    plot(data, out / "overview.png")
    (out / "summary.json").write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf8"
    )
    (out / "report.md").write_text(render(data), encoding="utf8")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--split", choices=("dev", "heldout"), default="heldout")
    parser.add_argument("--primary", default="oss-pages")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    path = args.input or OUT / f"{args.split}.jsonl.gz"
    dest = args.out or OUT / ("report" if args.split == "heldout" else "report-dev")
    data = report(path, args.split, args.primary, dest)
    print(args.split, data["rows"], args.primary, dest)


if __name__ == "__main__":
    main()
