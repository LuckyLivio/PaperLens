"""Fixed, development-only paired experiment. Run with python -m eval22.increment.

For each dev-01..12, use the fixed workflow on 9 papers, remove its first
selected source (fallback to the first retrieved card, then first input),
restore the exact original pool on the same branch and rerun with no state.
Neither the question labels nor the baseline result enter the restored state.
"""

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from time import perf_counter

from general_eval.metrics import score

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "general_eval"
OUT = ROOT / "artifacts/agent22"
FROZEN = {
    "dev.jsonl": "fc3f56cef0deda3d4e61f4f2304101df6cec3648036d9d782ab1936e4b476af7",
    "dev_papers.jsonl": "ee15e3c81cf0a6ef568e10f6d7d73634529fedf01e0e8d137086cf5ad25c275e",
}
STEPS = ("initial", "remove", "restore", "warm")
PAIRS = (("restore", "initial"), ("restore", "warm"), ("warm", "initial"))


def questions():
    for filename, expected in FROZEN.items():
        data = (DEV / filename).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Development data changed: {filename}")
    qs = list(map(json.loads, (DEV / "dev.jsonl").read_bytes().splitlines()))
    if [q["id"] for q in qs] != [f"dev-{i:02d}" for i in range(1, 13)]:
        raise ValueError("Expected the complete ordered development split")
    return qs


def choose(initial, papers):
    for name, candidates in (
        ("ledger", initial["phase"]["ledger"]),
        ("evidence", initial["evidence"]),
    ):
        if candidates:
            return candidates[0]["paper_id"], name
    return papers[0]["id"], "input"


def dangling(result, pool):
    """Check links against current source content, including reused sentences."""
    sources = {e["id"]: e for e in pool}
    available = {e["paper_id"] for e in pool}
    cards = {e["id"]: e for e in result["evidence"]}
    bad = []
    for eid, card in cards.items():
        if eid not in sources or any(
            sources[eid][k] != card[k] for k in ("paper_id", "page", "version", "text")
        ):
            bad.append(["evidence", eid])
    for pick in result["chosen_pointers"]:
        if pick["paper_id"] not in available:
            bad.append(["pick", pick["paper_id"]])
    for atom in result["phase"]["ledger"]:
        card = cards.get(atom["evidence_id"])
        if (
            not card
            or card["paper_id"] != atom["paper_id"]
            or atom["premise"] not in card["text"]
        ):
            bad.append(["ledger", atom["id"]])
    for item in result["insights"]:
        links = item["evidence_ids"]
        deps = set(item["dependencies"])
        if (
            (item["status"] == "supported" and not links)
            or not deps <= available
            or any(e not in cards or cards[e]["paper_id"] not in deps for e in links)
            or any(
                not any(p in cards[e]["text"] for e in links) for p in item["passages"]
            )
        ):
            bad.append(["insight", item["id"]])
    return bad


def measure(result, q, pool, *, reduced=False):
    findings = [r for r in result["insights"] if r["origin"] != "gap"]
    picks = result["chosen_pointers"]
    summary = {
        "invalid": dangling(result, pool),
        "picked": sum(not p["reused"] for p in picks),
        "reused_picks": sum(p["reused"] for p in picks),
        "rewritten": sum(i["changed"] for i in findings),
        "reused": sum(not i["changed"] for i in findings),
        "new_model": sum(i["changed"] and i["origin"] == "model" for i in findings),
        "gaps": len(result["insights"]) - len(findings),
    }
    if not reduced:
        metrics = score(q, result["evidence"], result["insights"])
        all_refs = set(range(len(q["refs"])))
        summary.update(
            metrics=metrics,
            not_retrieved=sorted(all_refs - set(map(int, metrics["hits"]["ranks"]))),
            not_grounded=sorted(all_refs - set(metrics["hits"]["cited"])),
        )
    return summary


def compare(actual, baseline):
    """Compare ordered evidence and claim content, excluding timing and version counters."""

    def evidence(r):
        return [
            (x["id"], x["paper_id"], x["page"], x["version"], x["text"])
            for x in r["evidence"]
        ]

    def ledger(r):
        return [
            (a["paper_id"], a["evidence_id"], a["premise"])
            for a in r["phase"]["ledger"]
        ]

    left, right = evidence(actual), evidence(baseline)
    a, b = ({x["id"]: x for x in r["insights"]} for r in (actual, baseline))
    keys = (
        "text",
        "status",
        "origin",
        "title",
        "scope",
        "evidence_ids",
        "dependencies",
        "passages",
    )
    changed = {
        cid: [k for k in keys if a[cid].get(k) != b[cid].get(k)]
        for cid in sorted(a.keys() & b.keys())
    }
    missing = set(actual["audit"]["not_grounded"])
    before = set(baseline["audit"]["not_grounded"])
    unique = len(a) == len(actual["insights"]) and len(b) == len(baseline["insights"])
    same_claims = list(a) == list(b) and unique and not any(changed.values())
    return {
        "same_evidence": left == right,
        "lost_evidence": sorted(r[0] for r in set(right) - set(left)),
        "extra_evidence": sorted(r[0] for r in set(left) - set(right)),
        "same_ledger": ledger(actual) == ledger(baseline),
        "same_claims": same_claims,
        "same_text_status": unique
        and a.keys() == b.keys()
        and all(not {"text", "status"}.intersection(diff) for diff in changed.values()),
        "changed_fields": {k: v for k, v in changed.items() if v},
        "lost_claims": sorted(b.keys() - a.keys()),
        "extra_claims": sorted(a.keys() - b.keys()),
        "lost_targets": sorted(missing - before),
        "gained_targets": sorted(before - missing),
        "saved_tokens": baseline["budget"]["tokens"] - actual["budget"]["tokens"],
        "saved_seconds": baseline["seconds"] - actual["seconds"],
    }


def trial(q, papers, pool, invoke):
    if not q["id"].startswith("dev-"):
        raise ValueError("Development questions only")
    runs = {}
    errors = {}
    removed = rule = None
    for step in STEPS:
        previous = {"remove": "initial", "restore": "remove"}.get(step)
        if previous and previous not in runs:
            errors[step] = {"skipped_after": previous}
            continue
        reduced = step == "remove"
        docs = [p for p in papers if not reduced or p["id"] != removed]
        cards = [c for c in pool if not reduced or c["paper_id"] != removed]
        args = deepcopy((docs, cards, runs.get(previous)))
        start = perf_counter()
        try:
            result = invoke(q["topic"], "fixed", *args[:2], previous=args[2])
            result["wall_seconds"] = perf_counter() - start
            if step == "initial":
                removed, rule = choose(result, papers)
                if removed not in {p["id"] for p in papers}:
                    raise ValueError("Selected paper outside input corpus")
            # Never pass labels or metrics to invoke, even via previous state.
            runs[step] = result
        except (
            RuntimeError,
            OSError,
            ValueError,
            ImportError,
            KeyError,
        ) as exc:
            errors[step] = {
                "reason": type(exc).__name__,
                "detail": str(exc)[:240],
                "wall_seconds": perf_counter() - start,
            }
    for step, result in runs.items():
        eligible = [e for e in pool if step != "remove" or e["paper_id"] != removed]
        result["audit"] = measure(result, q, eligible, reduced=step == "remove")
    pairs = {
        f"{a}_vs_{b}": compare(runs[a], runs[b])
        for a, b in PAIRS
        if a in runs and b in runs
    }
    return {
        "id": q["id"],
        "topic": q["topic"],
        "arm": "fixed",
        "removed": removed,
        "selection": rule,
        "runs": runs,
        "errors": errors,
        "pairs": pairs,
    }


def report(rows):
    n = len(rows)
    names = {run.get("local_name", "—") for row in rows for run in row["runs"].values()}
    lines = [
        "# 开发集增量恢复实验",
        "",
        (
            f"固定开发集 {n} 题，9 篇论文、111 个块。每题独立使用 fixed 分支，顺序为首次全量、删除、原位加回、独立热全量。"
            "删除首次选中的第一条事实所属论文，空选时退到第一条检索结果，再退到输入首篇。"
            "加回只继承删除后的状态。最后一次清空项目状态，保留同一进程中的模型缓存。仅进程首题可能含冷启动。"
        ),
        "",
        (
            f"本地模型为 {'、'.join(sorted(names))}。首次执行 `python -m eval22.increment`，复跑加 `--tag rerun1` 另存。"
            "JSONL 逐题保留证据、归纳、计时、预算、错误及差异，答案锚点下标从 0 开始。"
            "运行耗时由 `trial.invoke` 记录，计时涵盖图构建和调用，"
            "不计语料装载和离线评分。Token 为本地生成模型实际输入和输出总量。"
        ),
        "",
        "| 阶段 | 返回/题数 | 总秒 | 总 token | 输出 token | 新选/复用组 | 更新/复用归纳 | 其中更新模型归纳 | 缺口 | 无效关联 | 告警题 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for step in STEPS:
        runs = [r["runs"][step] for r in rows if step in r["runs"]]

        def total(key, runs=runs):
            return sum(x["audit"][key] for x in runs)

        lines.append(
            f"| {step} | {len(runs)}/{n} | {sum(x['seconds'] for x in runs):.2f} | "
            f"{sum(x['budget']['tokens'] for x in runs)} | {sum(x['budget'].get('completion_tokens', 0) for x in runs)} | "
            f"{total('picked')}/{total('reused_picks')} | {total('rewritten')}/{total('reused')} | "
            f"{total('new_model')} | {total('gaps')} | {sum(len(x['audit']['invalid']) for x in runs)} | "
            f"{sum(bool(x['warnings']) for x in runs)} |"
        )
    lines += [
        "",
        (
            "比较单位为题。证据一致要求顺序、ID、来源、页码、版本和文字相同。事实一致按来源、证据 ID 和原句顺序核对。"
            "完整归纳一致另要求顺序、标题、范围、模型或摘录来源、依赖和引文相同。缺口也参与一致性检查，"
            "更新和复用计数只统计非缺口条目。更新包含原句摘录。"
        ),
        "",
        "| 比较 | 配对题 | 证据一致 | 事实一致 | 同 ID 文字与状态一致 | 完整归纳一致 | 丢失/新增有据锚点 | 节省秒 | 节省 token |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a, b in PAIRS:
        key = f"{a}_vs_{b}"
        pair = [r["pairs"][key] for r in rows if key in r["pairs"]]
        lines.append(
            f"| {a} 对 {b} | {len(pair)}/{n} | {sum(p['same_evidence'] for p in pair)} | "
            f"{sum(p['same_ledger'] for p in pair)} | {sum(p['same_text_status'] for p in pair)} | "
            f"{sum(p['same_claims'] for p in pair)} | {sum(len(p['lost_targets']) for p in pair)}/"
            f"{sum(len(p['gained_targets']) for p in pair)} | {sum(p['saved_seconds'] for p in pair):.2f} | "
            f"{sum(p['saved_tokens'] for p in pair)} |"
        )
    lines += [
        "",
        (
            "节省量为右侧全量减左侧，仅比较单次加回操作，删除阶段另列。正值表示左侧开销较小。"
            "配对只含两次均返回的题。固定顺序的一次观察不能排除预热和运行时抖动。"
        ),
        "",
        "| 题 | 删除 ID | 依据 | 加回/热全量已引锚点 | 加回/热全量未检出 | 加回/热全量自动完成 | 加回更新/复用 | 错误或跳过 |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        audits = [r["runs"].get(k, {}).get("audit") for k in ("restore", "warm")]

        def both(fn, audits=audits):
            return "/".join(str(fn(x)) if x is not None else "—" for x in audits)

        counts = f"{audits[0]['rewritten']}/{audits[0]['reused']}" if audits[0] else "—"
        lines.append(
            f"| {r['id']} | {r['removed']} | {r['selection']} | {both(lambda x: x['metrics']['counts']['grounded'])} | "
            f"{both(lambda x: len(x['not_retrieved']))} | {both(lambda x: x['metrics']['complete'])} | {counts} | "
            f"{', '.join(r['errors']) or '—'} |"
        )
    return "\n".join(
        lines
        + [
            "",
            (
                "自动完成沿用开发集词面锚点和引文匹配，缺证题按拒答判定。原语料删减后不套用完整题目的参考答案。"
                "一致也可能是两边都漏答。测试范围为封闭开发库上的事实选择和归纳复用，不覆盖数据库、在线抓取、PDF 解析或报告版面重新生成。"
            ),
            "",
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tag", help="Optional alphanumeric suffix for independent development reruns."
    )
    tag = parser.parse_args().tag
    if tag is not None and not tag.isalnum():
        parser.error("tag must be alphanumeric")
    from .trial import invoke, run21

    qs = questions()
    papers, pool = run21.corpus("dev")
    if (len(papers), len(pool)) != (9, 111):
        raise ValueError("Unexpected development pool")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / (f"increment-{tag}.jsonl" if tag else "increment.jsonl")
    summary = path.with_suffix(".md")
    if summary.exists():
        raise FileExistsError(summary)
    rows = []
    with path.open("x", encoding="utf-8", newline="\n") as log:
        for q in qs:
            row = trial(q, papers, pool, invoke)
            log.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            log.flush()
            rows.append(row)
            print(
                row["id"],
                row["selection"],
                row["removed"],
                list(row["errors"]),
                flush=True,
            )
    summary.write_text(report(rows), encoding="utf-8", newline="\n")
    if any(r["errors"] for r in rows):
        raise SystemExit(
            "Incomplete development trials. See increment.jsonl for all retained failures."
        )


if __name__ == "__main__":
    main()
