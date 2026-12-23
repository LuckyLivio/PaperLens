"""Offline summary of a run21 JSONL. Never imports the runner or executes a model."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median

from .metrics import ratio, score

BASE = Path(__file__).parent
UPDATES = {"fresh", "initial", "incremental"}
QUALITY = (
    "hit_at_1",
    "mrr",
    "recall_at_5",
    "recall_at_10",
    "paper_recall",
    "evidence_recall",
    "answer_recall",
    "cited_recall",
    "target_precision",
    "citation_support",
    "citation_coverage",
    "correct_refusal",
    "conflict_detected",
    "complete",
    "answerable_complete",
    "abstained",
)
ORIGIN_METRICS = (
    "answer_recall",
    "cited_recall",
    "target_precision",
    "citation_support",
    "citation_coverage",
)
COSTS = (
    "seconds",
    "tokens",
    "completion_tokens",
    "retries",
    "calls",
    "generated",
    "rewritten",
    "warning_count",
)
FIELDS = QUALITY + tuple(f"{o}_{k}" for o in ("model", "extract") for k in ORIGIN_METRICS) + COSTS
MICRO = {
    "evidence_recall": ("retrieved", "refs"),
    "answer_recall": ("answered", "refs"),
    "cited_recall": ("grounded", "refs"),
    "target_precision": ("relevant", "links"),
    "citation_support": ("supported", "asserted"),
    "citation_coverage": ("cited", "asserted"),
}
FAILURES = {
    "refusal": "缺证题未严格拒答",
    "retrieval": "未召回全部参考证据",
    "abstention": "有参考答案但无保留断言",
    "answer": "断言未覆盖全部目标词",
    "citation": "目标词与引用未逐项对应",
    "conflict": "未指出有依据的冲突",
    "other": "其他未完成",
}


def read_jsonl(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as fp:
        return [json.loads(t) for t in fp if t.strip()]


def write_csv(path, rows, fallback):
    fields = list(dict.fromkeys(k for r in rows for k in r)) or fallback
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.10g}" if isinstance(v, float) else v for k, v in row.items()})


def costs(row):
    """Count writing attempts across all rounds, never sum cached per-insight usage."""
    budget = row.get("budget") or {}
    writes = [event for event in row.get("events", []) if event["node"] == "writing"]
    matches = [re.search(r"模型写作\s*(\d+)\s*条", event.get("detail", "")) for event in writes]
    generated = 0 if row["arm"] == "original" else None
    if matches and all(matches):
        generated = sum(int(m[1]) for m in matches)
    plans = [e.get("detail", "") for e in row.get("events", []) if e["node"] == "analysis_agent"]
    reuse = [re.search(r"复用\s*(\d+)\s*条", event.get("detail", "")) for event in writes]
    rewritten = None
    if plans and len(plans) == len(reuse) and all(reuse) and all(str(x).isdigit() for x in plans):
        rewritten = sum(int(count) - int(match[1]) for count, match in zip(plans, reuse))
    tokens = budget.get("tokens")
    if tokens is None and writes and all(w.get("tokens") is not None for w in writes):
        tokens = sum(w["tokens"] for w in writes)
    return {
        "seconds": row["seconds"],
        "tokens": tokens,
        "completion_tokens": budget.get("completion_tokens"),
        "retries": budget.get("retries"),
        "calls": budget.get("calls"),
        "generated": generated,
        "rewritten": rewritten,
        "warning_count": len(row.get("warnings", [])),
    }


def failure(m):
    if m["complete"]:
        return ""
    if m["correct_refusal"] is not None:
        return "refusal"
    if m["evidence_recall"] != 1:
        return "retrieval"
    if m["abstained"]:
        return "abstention"
    if m["answer_recall"] != 1:
        return "answer"
    if m["cited_recall"] != 1:
        return "citation"
    return "conflict" if m["conflict_detected"] == 0 else "other"


def sample(row, q):
    m = row["metrics"]
    result = {
        "id": q["id"],
        "arm": row["arm"],
        "kind": q["kind"],
        "domain": q["domain"],
        **{k: m[k] for k in QUALITY if k not in {"hit_at_1", "answerable_complete"}},
        "scope": "answerable" if q["refs"] else "unanswerable",
        "answerable_complete": m["complete"] if q["refs"] else None,
        **costs(row),
        **m["counts"],
    }
    result["hit_at_1"] = int(1 in m["hits"]["ranks"].values()) if q["refs"] else None
    for origin in ("model", "extract"):
        selected = [i for i in row["insights"] if i["origin"] == origin and i["status"] == "supported"]
        filtered = score(q, row["evidence"], selected)
        for field in ORIGIN_METRICS:
            result[f"{origin}_{field}"] = filtered[field]
        for field, value in filtered["counts"].items():
            result[f"{origin}_{field}"] = value
    result["failure"] = failure(m)
    result["missing_cited_refs"] = " ".join(
        map(str, sorted(set(range(len(q["refs"]))) - set(m["hits"]["cited"])))
    )
    return result


def aggregate(rows):
    means, counts, pooled = {}, {}, {}
    for k in FIELDS:
        values = [r[k] for r in rows if r[k] is not None]
        counts[k] = len(values)
        means[k] = fmean(values) if values else None
    for name, (num, den) in MICRO.items():
        for prefix in ("", "model_", "extract_"):
            if prefix and name not in ORIGIN_METRICS:
                continue
            a = sum(r[prefix + num] for r in rows)
            b = sum(r[prefix + den] for r in rows)
            pooled[prefix + name] = {"numerator": a, "denominator": b, "rate": ratio(a, b)}
    seconds = sorted(r["seconds"] for r in rows)
    return {
        "n": len(rows),
        "macro": means,
        "valid_n": counts,
        "pooled": pooled,
        "median_seconds": median(seconds),
        "p95_seconds": seconds[math.ceil(0.95 * len(seconds)) - 1],
        "cost_totals": {k: sum(r[k] for r in rows if r[k] is not None) if counts[k] else None for k in COSTS},
        "failures": dict(Counter(r["failure"] for r in rows if r["failure"])),
        "complete_without_model_target_coverage": sum(
            r["complete"] and r["refs"] > 0 and r["model_cited_recall"] != 1 for r in rows
        ),
    }


def sign(a, b, metric, lower=False):
    """Two-sided exact binomial sign test. Exclude missing pairs and ties from n_eff."""
    delta = [
        a[i][metric] - b[i][metric]
        for i in sorted(a.keys() & b.keys())
        if a[i][metric] is not None and b[i][metric] is not None
    ]
    direction = -1 if lower else 1
    wins = sum(direction * d > 1e-12 for d in delta)
    losses = sum(direction * d < -1e-12 for d in delta)
    n = wins + losses
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / (2**n)) if n else None
    return {
        "metric": metric,
        "prefer": "lower" if lower else "higher",
        "paired": len(delta),
        "mean_delta": fmean(delta) if delta else None,
        "wins": wins,
        "ties": len(delta) - n,
        "losses": losses,
        "n_eff": n,
        "p_two_sided": p,
    }


def paired(groups, left, right, metrics):
    for k in metrics:
        yield {"left": left, "right": right, **sign(groups[left], groups[right], k, k in COSTS)}


def update_pair(fresh, inc):
    """Exact strings and ordered per-claim evidence IDs, independent of presentation order."""
    if fresh.get("removed") != inc.get("removed"):
        raise ValueError(f"Different updates for {fresh['id']}")

    def index(row):
        by_id = {i["id"]: i for i in row["insights"]}
        if len(by_id) != len(row["insights"]):
            raise ValueError(f"Duplicate insight in {row['id']}")
        return by_id

    f, i = index(fresh), index(inc)
    result = {
        "id": fresh["id"],
        "added": fresh.get("removed"),
        "claims_fresh": len(f),
        "claims_incremental": len(i),
    }
    for k in ("text", "status", "evidence_ids"):
        result[f"same_{k}"] = int({cid: r[k] for cid, r in f.items()} == {cid: r[k] for cid, r in i.items()})
    result["same_all"] = int(all(result["same_" + k] for k in ("text", "status", "evidence_ids")))

    def retrieved(r):
        return [e["id"] for e in r["evidence"]]

    def cited(by_id):
        return {eid for item in by_id.values() for eid in item["evidence_ids"]}

    result["same_retrieval_order"] = int(retrieved(fresh) == retrieved(inc))
    result["omitted_retrieved"] = len(set(retrieved(fresh)) - set(retrieved(inc)))
    result["omitted_citations"] = len(cited(f) - cited(i))
    for field in ("ranks", "cited"):
        a, b = (set(r["metrics"]["hits"][field]) for r in (fresh, inc))
        result["omitted_gold_" + field] = len(a - b)
        result["added_gold_" + field] = len(b - a)
    a, b = costs(fresh), costs(inc)
    for k in ("seconds", "tokens", "generated", "rewritten", "retries"):
        result["fresh_" + k] = a[k]
        result["incremental_" + k] = b[k]
        result["saved_" + k] = a[k] - b[k] if a[k] is not None and b[k] is not None else None
    return result


def incremental(groups, rows):
    fresh, inc = groups.get("fresh", {}), groups.get("incremental", {})
    matched = sorted(fresh.keys() & inc.keys())
    pairs = [update_pair(fresh[q], inc[q]) for q in matched]
    initial = groups.get("initial", {})
    positions = {(r["id"], r["arm"]): j for j, r in enumerate(rows)}
    for pair in pairs:
        q = pair["id"]
        pair["first_arm"] = "fresh" if positions[q, "fresh"] < positions[q, "incremental"] else "incremental"
        start = costs(initial[q]) if q in initial else {}
        for field in ("seconds", "tokens", "generated"):
            pair["initial_" + field] = start.get(field)
    summary = {
        "pairs": len(pairs),
        "missing_initial": sorted(set(matched) - initial.keys()),
        "unpaired": sorted((fresh.keys() | inc.keys() | groups.get("initial", {}).keys()) - set(matched)),
    }
    if not pairs:
        return summary, pairs, []
    for k in ("initial_tokens", "initial_seconds", "initial_generated"):
        valid = [p[k] for p in pairs if p[k] is not None]
        summary[k] = {"n": len(valid), "total": sum(valid) if valid else None}
    summary.update(
        {k: sum(p[k] for p in pairs) for k in pairs[0] if k.startswith(("same_", "omitted_", "added_gold_"))}
    )
    for k in ("seconds", "tokens", "generated", "rewritten", "retries"):
        valid = [p for p in pairs if p["saved_" + k] is not None]
        start = sum(p["fresh_" + k] for p in valid)
        end = sum(p["incremental_" + k] for p in valid)
        summary[k] = {
            "n": len(valid),
            "fresh": start if valid else None,
            "incremental": end if valid else None,
            "saved": start - end if valid else None,
            "relative_saving": ratio(start - end, start),
        }
    data = {arm: {qid: costs(groups[arm][qid]) for qid in matched} for arm in ("fresh", "incremental")}
    tests = list(
        paired(data, "incremental", "fresh", ("seconds", "tokens", "generated", "rewritten", "retries"))
    )
    return summary, pairs, tests


def calculate(rows, questions, methods):
    groups = defaultdict(dict)
    samples = []
    for row in rows:
        qid, arm = row["id"], row["arm"]
        if qid in groups[arm]:
            raise ValueError(f"Duplicate result {qid} / {arm}")
        if row["topic"] != questions[qid]["topic"]:
            raise ValueError(f"Question differs from the current dataset: {qid}")
        groups[arm][qid] = row
        if arm not in UPDATES:
            samples.append(sample(row, questions[qid]))
    if not samples:
        raise ValueError("No main-arm observations")
    methods = list(dict.fromkeys([*methods, *(r["arm"] for r in samples)]))
    arms, subgroups, by_id, tests = {}, [], {}, []
    for arm in methods:
        data = [r for r in samples if r["arm"] == arm]
        if not data:
            continue
        by_id[arm] = {r["id"]: r for r in data}
        arms[arm] = aggregate(data)
        for field in ("all", "kind", "domain", "scope"):
            for value in sorted({r.get(field, "all") for r in data}):
                summary = aggregate([r for r in data if r.get(field, "all") == value])
                subgroups.append(
                    {
                        "arm": arm,
                        "split_by": field,
                        "group": value,
                        "n": summary["n"],
                        **summary["macro"],
                        **{k + "_n": v for k, v in summary["valid_n"].items()},
                    }
                )
    if "full" in by_id:
        for arm in by_id:
            if arm != "full":
                tests.extend(paired(by_id, "full", arm, [k for k in FIELDS if k != "abstained"]))
    update, pairs, update_tests = incremental(groups, rows)
    tests.extend(update_tests)
    missing = {arm: sorted(questions.keys() - groups[arm].keys()) for arm in methods}
    result = {
        "questions": len(questions),
        "main_rows": len(samples),
        "arms": arms,
        "incremental": update,
        "missing": {arm: ids for arm, ids in missing.items() if ids},
        "first_observed": {k: samples[0][k] for k in ("id", "arm", "seconds", "tokens")},
    }
    return result, samples, subgroups, pairs, tests


def number(x):
    if x is None:
        return "—"
    if isinstance(x, float) and 0 < abs(x) < 0.0001:
        return f"{x:.3g}"
    return f"{x:.4f}" if isinstance(x, float) else str(x)


def md_table(head, rows):
    def line(cells):
        return "| " + " | ".join(number(v) for v in cells) + " |"

    return "\n".join([line(head), line(["---"] * len(head)), *(line(r) for r in rows)])


def markdown(data, tests, samples):
    arms = data["arms"]

    def macro(keys, titles):
        def show(a, k):
            return f"{number(a['macro'][k])} ({a['valid_n'][k]})" if a["valid_n"][k] else "—"

        return md_table(["方案", *titles], [[arm, *(show(a, k) for k in keys)] for arm, a in arms.items()])

    def pooled(keys, titles):
        def show(a, k):
            p = a["pooled"][k]
            return f"{number(p['rate'])} ({p['numerator']}/{p['denominator']})" if p["denominator"] else "—"

        return md_table(["方案", *titles], [[arm, *(show(a, k) for k in keys)] for arm, a in arms.items()])

    split = "开发集" if data["split"] == "dev" else "留出集"
    status = "日志不完整。缺少的题号见 summary.json。" if data["missing"] else "各主方案均覆盖全部问题。"
    first = data["first_observed"]
    output = [
        f"# PaperLens 2.1 · {split}自动评测",
        (
            f"共 {data['questions']} 题，主对照 {data['main_rows']} 条记录。{status}"
            "此处使用固定语料和参考证据的词面代理指标。完整性仅衡量预定条件是否满足，无法代替人工答案准确率或语义蕴涵判定。"
        ),
        (
            "original 使用原排序器摘录，不做生成。single 是单次生成，fixed 是固定流程，full 包含核验和定向重检。"
            "no_semantic 移除语义核验，no_target 移除定向重检。"
        ),
        "## 检索和任务结果",
        (
            "以下均为逐题均值，括号内为有效题数，缺失或不适用记为横线。第一名命中指首条证据命中至少一个参考目标。"
            "MRR 使用第一个参考命中的倒数排名。R@k 计算前 k 条证据覆盖的参考目标比例。无参考目标的题不计入这些指标。"
        ),
        macro(
            ("hit_at_1", "mrr", "recall_at_5", "recall_at_10", "paper_recall", "evidence_recall"),
            ("第一名命中", "MRR", "R@5", "R@10", "论文召回", "证据召回"),
        ),
        macro(
            (
                "answer_recall",
                "cited_recall",
                "complete",
                "answerable_complete",
                "correct_refusal",
                "conflict_detected",
                "abstained",
            ),
            (
                "目标词召回",
                "带证据目标召回",
                "全部完成率",
                "有据题完成率",
                "缺证题正确拒答",
                "冲突题识别",
                "无保留断言",
            ),
        ),
        (
            "无参考目标时仅严格拒答算完成。其他题须逐项命中目标词及对应引用，冲突题还须识别冲突。"
            "原评分器允许冲突题使用有出处的质疑性断言。题型、领域的逐项均值和有效题数见 by_group.csv。"
        ),
        "## 引用与来源拆分",
        (
            "下表按原评分器的断言、链接及参考目标合并计数，括号内为实际分子与分母。引用支持使用词汇重叠及数字、否定词检查。"
            "引用覆盖要求断言至少有一条可解析链接。链接精度要求链接命中对应参考目标。"
        ),
        pooled(
            ("citation_support", "citation_coverage", "target_precision", "cited_recall"),
            ("支持断言/断言", "含有效引用的断言/断言", "相关链接/链接", "带证据命中/目标"),
        ),
        (
            "分来源复算时，分别只保留 origin 为 model 或 extract 且 status 为 supported 的结论，仍用全部有参考目标的题。"
            "没有对应结论时，该题的目标召回记零。两类可能命中同一目标，不可相加。"
            "跳过语义核验的方案中，supported 仅反映各自的保留规则。"
        ),
        macro(
            ("model_answer_recall", "model_cited_recall", "extract_answer_recall", "extract_cited_recall"),
            ("生成目标词召回", "生成带证据目标召回", "摘录目标词召回", "摘录带证据目标召回"),
        ),
        "## 开销",
        "表中耗时按题计算，P95 取最近秩。重试、写作条数和 Token 为日志累计总量。写作条数取所有写作事件的模型写作请求条数，含重试。"
        "Token 取运行预算的实记输入输出总和，缺少预算时仅在所有写作事件均带计数时累加。缺少记录不按零补齐。"
        "首条观测为 "
        + first["arm"]
        + " / "
        + first["id"]
        + f"，耗时 {first['seconds']:.3f} 秒。启动、缓存和运行次序可能影响耗时，未据此估计独立的冷启动收益。",
        md_table(
            [
                "方案",
                "题数",
                "平均秒",
                "中位秒",
                "P95 秒",
                "重试",
                "写作条数",
                "总 Token",
                "输出 Token",
                "警告",
            ],
            [
                [
                    name,
                    a["n"],
                    a["macro"]["seconds"],
                    a["median_seconds"],
                    a["p95_seconds"],
                    *(
                        a["cost_totals"][k]
                        for k in ("retries", "generated", "tokens", "completion_tokens", "warning_count")
                    ),
                ]
                for name, a in arms.items()
            ],
        ),
        "## 配对比较",
        (
            "按题号配对，均值差为左减右。开销越低越好，其余指标越高越好。双侧精确符号检验排除无值与平局，"
            "无非平局时不计算 p。full 与 fixed 的完成率为预先关注对照，阈值为 0.05。"
            "同主题问题可能相关，比较未校正多重检验，仅作探索。全部指标见 paired.csv。"
        ),
    ]
    selected = [
        r
        for r in tests
        if r["metric"] in {"complete", "cited_recall", "model_cited_recall"} or r["left"] == "incremental"
    ]
    if selected:
        output.append(
            md_table(
                ["左", "右", "指标", "均值差", "胜", "平", "负", "有效对", "双侧 p"],
                [
                    [
                        r[k]
                        for k in (
                            "left",
                            "right",
                            "metric",
                            "mean_delta",
                            "wins",
                            "ties",
                            "losses",
                            "n_eff",
                            "p_two_sided",
                        )
                    ]
                    for r in selected
                ],
            )
        )
    output.append("## 增量更新")
    u = data["incremental"]
    if u["pairs"]:
        n = u["pairs"]
        output.extend(
            [
                (
                    f"共 {n} 对。相同结论 ID 下逐项精确比对，文本一致 {u['same_text']}/{n}，状态一致 {u['same_status']}/{n}，"
                    f"引用 ID 顺序一致 {u['same_evidence_ids']}/{n}，三者同时一致 {u['same_all']}/{n}。"
                    f"返回证据顺序一致 {u['same_retrieval_order']}/{n}。"
                ),
                (
                    f"相对全量更新，逐题去重后合计少返回 {u['omitted_retrieved']} 条证据，少引用 {u['omitted_citations']} 条证据。"
                    f"少召回 {u['omitted_gold_ranks']} 个参考目标，少带证据命中 {u['omitted_gold_cited']} 个参考目标。"
                    f"新增带证据命中 {u['added_gold_cited']} 个。仅比较补入论文后的本次运行，初始建库开销未计入两侧。"
                ),
                (
                    f"初始运行另计 {u['initial_seconds']['n']} 题，共 {number(u['initial_seconds']['total'])} 秒，"
                    f"{number(u['initial_tokens']['total'])} Token。更新顺序与被移除论文的排名同时交替，不能分离其影响。"
                ),
                "重算任务数为各轮计划条数减去对应复用条数的总和，含摘录与待补证等任务。模型写作条数单独统计。",
                md_table(
                    ["累计开销", "有效对", "全量", "增量", "节省量", "相对节省"],
                    [
                        [name, *(u[k][v] for v in ("n", "fresh", "incremental", "saved", "relative_saving"))]
                        for k, name in [
                            ("seconds", "秒"),
                            ("tokens", "Token"),
                            ("generated", "模型写作条数"),
                            ("rewritten", "重算任务数"),
                            ("retries", "重试"),
                        ]
                    ],
                ),
            ]
        )
        output.append("![增量更新的配对开销](incremental.png)")
    else:
        output.append("输入中没有完整的 fresh 与 incremental 对照，未估算收益。")
    if u["unpaired"]:
        output.append("未配对的更新样本为 " + "、".join(u["unpaired"]) + "。")
    if u["missing_initial"]:
        output.append("缺少初始记录的更新样本为 " + "、".join(u["missing_initial"]) + "。")
    output.extend(
        [
            "## 失败定位",
            "按首个未满足的评分条件归类，每题仅记一次。此处描述可观测缺失，不推断根因。failures.csv 列出题号、缺少的参考索引和两种来源的命中情况。",
            md_table(
                ["方案", *FAILURES.values()],
                [[arm, *(a["failures"].get(k, 0) for k in FAILURES)] for arm, a in arms.items()],
            ),
        ]
    )
    for stage, description in FAILURES.items():
        ids = [r["id"] for r in samples if r["arm"] == "full" and r["failure"] == stage]
        if ids:
            output.append(f"full 有 {len(ids)} 题出现“{description}”，题号为 " + "、".join(ids) + "。")
    output.append("![各方案与有效题数](overview.png)")
    return "\n\n".join(output) + "\n"


def chart(data, path):
    from matplotlib.figure import Figure

    arms = data["arms"]
    fig = Figure(figsize=(11, 7.4), layout="constrained", facecolor="#f7f9fc")
    fig.suptitle(
        f"PaperLens 2.1    /    {data['split'].upper()}    /    Macro averages by task",
        fontsize=15,
        color="#162946",
        weight="bold",
    )
    panels = [
        ("complete", "Completion • all tasks"),
        ("cited_recall", "Cited target recall • tasks with references"),
        ("model_cited_recall", "Generated only • cited target recall"),
        ("seconds", "Mean time per task • seconds"),
    ]
    for ax, (key, title) in zip(fig.subplots(2, 2).flat, panels):
        ax.set_title(title, loc="left", fontsize=11, color="#203650", pad=12)
        values = [a["macro"][key] for a in arms.values()]
        xmax = max((x for x in values if x is not None), default=0) if key == "seconds" else 1
        xmax = xmax or 1
        for y, (name, a) in enumerate(arms.items()):
            v = a["macro"][key]
            color = "#1754b7" if name == "full" else "#92accb"
            if v is not None:
                ax.barh(y, v, height=0.56, color=color, zorder=2)
            value = "N/A" if v is None else (f"{v:.3f}" if key == "seconds" else f"{v:.1%}")
            ax.text(
                (v or 0) + 0.025 * xmax,
                y,
                f"{value}  n={a['valid_n'][key]}",
                va="center",
                color="#19344c",
                fontsize=9,
            )
        ax.set_yticks(range(len(arms)), list(arms))
        ax.set_ylim(len(arms) - 0.45, -0.6)
        ax.set_xlim(0, xmax * 1.43)
        ax.set_xticks([xmax * i / 4 for i in range(5)])
        ax.grid(axis="x", color="#dee7f0", zorder=0)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=9, colors="#40546b")
    fig.savefig(path, dpi=150)


def update_chart(summary, path):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 3.9), layout="constrained", facecolor="#f7f9fc")
    fig.suptitle(
        "Update costs     /     paired totals excluding the initial run",
        fontsize=14,
        weight="bold",
        color="#162946",
    )
    for ax, (k, label) in zip(
        fig.subplots(1, 3),
        [("generated", "Model writing requests"), ("tokens", "Tokens"), ("seconds", "Elapsed seconds")],
    ):
        item = summary[k]
        ax.set_title(f"{label}   n={item['n']}", fontsize=11, color="#203650", pad=10)
        if not item["n"]:
            ax.text(0.5, 0.5, "N/A", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
            continue
        vals = [item["fresh"], item["incremental"]]
        bars = ax.bar(["Full rerun", "Incremental"], vals, width=0.55, color=["#92accb", "#1754b7"], zorder=2)
        ax.set_ylim(0, (max(vals) or 1) * 1.24)
        ax.bar_label(bars, labels=[f"{v:.3f}" if k == "seconds" else str(v) for v in vals], padding=5)
        ax.grid(axis="y", color="#dee7f0", zorder=0)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, labelsize=9, colors="#40546b")
    fig.savefig(path, dpi=150)


def report(path, out):
    rows = read_jsonl(path)
    if not rows:
        raise ValueError("Empty log")
    meta_path = (
        path.with_suffix("").with_suffix(".meta.json")
        if path.suffix == ".gz"
        else path.with_suffix(".meta.json")
    )
    meta = json.loads(meta_path.read_text(encoding="utf8")) if meta_path.exists() else {}
    split = meta.get("split", rows[0]["id"].split("-")[0])
    if split not in {"dev", "test"} or any(not r["id"].startswith(split + "-") for r in rows):
        raise ValueError("Expected a single dev or test split")
    questions = {q["id"]: q for q in read_jsonl(BASE / f"{split}.jsonl")}
    data, samples, groups, updates, tests = calculate(rows, questions, meta.get("methods", []))
    data.update(split=split, source=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    out.mkdir(parents=True, exist_ok=True)
    chart(data, out / "overview.png")
    if updates:
        update_chart(data["incremental"], out / "incremental.png")
    write_csv(out / "samples.csv", samples, ["id", "arm"])
    write_csv(out / "by_group.csv", groups, ["arm", "split_by", "group"])
    write_csv(out / "paired.csv", tests, ["left", "right", "metric", "p_two_sided"])
    write_csv(out / "incremental.csv", updates, ["id", "added", "same_all", "saved_tokens", "saved_seconds"])
    fields = (
        "id",
        "arm",
        "kind",
        "domain",
        "failure",
        "missing_cited_refs",
        "model_cited_recall",
        "extract_cited_recall",
        "retrieved",
        "refs",
        "answered",
        "grounded",
        "warning_count",
    )
    failures = [{k: r[k] for k in fields} for r in samples if r["failure"]]
    write_csv(out / "failures.csv", failures, fields)
    (out / "report.md").write_text(markdown(data, tests, samples), encoding="utf8")
    (out / "summary.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(
        f"{split}: {len(samples)} observations, {len(updates)} update pairs, {len(failures)} incomplete tasks. {out}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report(args.input, args.out)
