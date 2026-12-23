"""Offline usage reconciliation for 2.4. Only the Python standard library is needed.

python -m eval24.ledger --split dev --check
python -m eval24.ledger --split heldout
"""

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
ARTIFACTS = ROOT / "artifacts/agent24"
FORMAL = {"matrix": ["matrix"], "small": ["small"], "oss": ["oss", "oss-guided", "read", "focus"]}
DEV = {
    "matrix": ["matrix"],
    "small": ["small"],
    "large": ["large"],
    "large-context": ["large-pages", "large-oracle"],
    "oss": ["oss", "oss-guided", "oss-pages", "oss-oracle"],
    "oss-read": ["read", "read-pages"],
    "oss-focus": ["focus"],
    "oss-low": ["focus-low"],
}
EXTRA = {"insights", "before", "rejected", "metrics", "model_score", "verification_seconds"}
SHARED = ("planner", "retrieval", "evidence_agent")


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf8") as f:
        return [json.loads(line) for line in f]


def validate_seal(path, root):
    """Check the recorded source hashes without importing the inference or CUDA modules."""
    seal = json.loads(path.read_bytes())
    require(seal["arms"] == FORMAL and seal["primary"] == "focus", "Unexpected formal design")
    require((seal["context"], seal["cap"], seal["effort"]) == (16384, 2560, "low"), "Wrong generation limits")
    files = seal["hashes"]
    for name in (
        "eval24/heldout/questions.jsonl",
        "eval24/heldout/papers.jsonl",
        "eval24/trial.py",
        "eval24/screen.py",
        "eval24/report.py",
        "general_eval/metrics.py",
    ):
        require(name in files, f"Not sealed: {name}")
    for name, expected in files.items():
        source = (root / name).resolve()
        require(source.is_relative_to(root) and sha(source) == expected, f"Changed sealed input: {name}")
    return sha(path)


def key(r):
    return r["id"], r["arm"]


def index_tracks(tracks, questions, split, seal):
    design = FORMAL if split == "heldout" else DEV
    require(tracks.keys() == design.keys(), "Incomplete or unexpected tracks")
    n = 54 if split == "heldout" else 10
    require(len(questions) == len({q["id"] for q in questions}) == n, "Unexpected question pool")
    raw = {}
    for track, arms in design.items():
        expected = [
            (q, arm)
            for i, q in enumerate(questions)
            for arm in arms[i % len(arms) :] + arms[: i % len(arms)]
            if not (arm.endswith("oracle") and not q["refs"])
        ]
        runs = tracks[track]
        require(len(runs) == len(expected), f"{track}: incomplete row count")
        require(runs[0]["cold"] is True, f"{track}: missing process start")
        for (q, arm), r in zip(expected, runs, strict=True):
            tag = (q["id"], arm)
            require(key(r) == tag and tag not in raw, f"{tag}: duplicate or changed order")
            require(r["topic"] == q["topic"] and r["seal"] == seal, f"{tag}: topic or seal mismatch")
            raw[tag] = r
    return raw


def match_screen(original, screened):
    """Exact replay except the explicit postprocessing additions and verification wall time."""
    tag = key(original)
    extra = set() if tag[1] == "matrix" else EXTRA
    require(screened.keys() == original.keys() | extra, f"{tag}: unexpected screened fields")
    for field, value in original.items():
        if field != "seconds":
            require(screened[field] == value, f"{tag}: changed {field}")
    verification = screened.get("verification_seconds", 0)
    require(
        verification >= 0 and screened["seconds"] == original["seconds"] + verification,
        f"{tag}: changed elapsed time",
    )


def check_sources(tracks, papers):
    pool = {(p["id"], b["page"], b["kind"], b["text"]) for p in papers for b in p["blocks"]}
    identity = {}
    for runs in tracks.values():
        for row in runs:
            for e in row["evidence"]:
                source = (e["paper_id"], e["page"], e["kind"], e["text"])
                require(source in pool, f"{key(row)}: candidate outside the paper pool")
                require(
                    identity.setdefault(e["id"], source) == source, f"{key(row)}: changed evidence identity"
                )
    return len(identity)


def match_context(r, base):
    arm = r["arm"]
    tag = key(r)
    cards = r["evidence"]
    shared = base["evidence"]
    require(len(shared) <= 12, f"{tag}: oversized matrix shortlist")
    require(len(cards) == len({e["id"] for e in cards}), f"{tag}: repeated card")
    require(r["slot_plan"] == base["slot_plan"], f"{tag}: changed plan")
    if arm.endswith("oracle"):
        return "oracle"
    if arm.startswith("focus") or arm.endswith("-pages"):
        cap = 48 if arm.startswith("focus") else 80
        require(cards[: len(shared)] == shared and len(cards) <= cap, f"{tag}: changed common prefix")
        require({c["paper_id"] for c in cards} <= {c["paper_id"] for c in shared}, f"{tag}: foreign source")
        return "prefix"
    require(cards == shared, f"{tag}: changed common shortlist")
    return "exact"


def total(rows, field):
    return sum(x[field] for x in rows)


def rate(n, d):
    return n / d if d else None


def reconcile(r, final, base):
    match_screen(r, final)
    context = match_context(r, base)
    tag, arm = key(r), r["arm"]
    matrix = arm == "matrix"
    b = r["budget"]
    u = r.get("usage", {})
    d = u.get("drafting", u)
    review = u.get("review", {})
    shared = [e for e in base["events"] if e["node"] in SHARED]
    require([e["node"] for e in shared] == list(SHARED), f"{tag}: incomplete shared events")
    shared_time = total(shared, "ms") / 1000
    require(matrix or r["events"] == shared, f"{tag}: changed shared stage")
    model = (
        "Qwen3-1.7B"
        if arm in {"small", "matrix"}
        else "Qwen3-8B-NF4"
        if arm.startswith("large")
        else "gpt-oss-20b-MXFP4"
    )
    require(r["local_name"] == model, f"{tag}: changed model")
    out = b.get("completion_tokens", 0)
    tokens = b["tokens"]
    require(
        0 <= out <= tokens <= b["max_tokens"] and 0 <= b["calls"] <= b["max_calls"], f"{tag}: invalid budget"
    )
    dual = arm.startswith(("read", "focus"))
    cold = r["cold"]
    require(type(cold) is bool, f"{tag}: invalid process start flag")
    missing_batch = False
    if matrix:
        require(b["max_tokens"] == 12288, f"{tag}: changed matrix budget")
        require(total(r["events"], "tokens") == tokens, f"{tag}: mismatched graph token deltas")
        costs = [v["usage"] for v in r["insights"] if v.get("usage")]
        # facts.conclude can replace all per-claim metadata by one gap after the batch.
        missing_batch = bool(
            tokens and not costs and r["insights"] and all(v["origin"] == "gap" for v in r["insights"])
        )
        require(
            missing_batch
            or (total(costs, "input") + total(costs, "output") == tokens and total(costs, "output") == out),
            f"{tag}: matrix batch usage mismatch",
        )
        calls = int(tokens > 0)
    else:
        policy = "read" if dual else "guided" if arm.endswith("guided") else "direct"
        require(
            r["policy"] == policy and b["max_tokens"] == (32768 if dual else 16384), f"{tag}: wrong policy"
        )
        require(dual or not ("drafting" in u or review), f"{tag}: unexpected reread")
        # A request may fail before the server returns token counts. Keep its error and flag absent usage.
        require(u or r["warnings"], f"{tag}: missing usage")
        for part in (d, review):
            if not part or ("error" in part and "output" not in part):
                continue
            require(
                part.get("output_limit", 2560) == 2560
                and 0 <= part["output"] <= 2560
                and part["input"] >= 0
                and part["input"] + part["output"] <= 16384
                and part["seconds"] >= 0,
                f"{tag}: invalid per-call accounting",
            )
        if arm.startswith("focus") and "drafting" in u:
            require(
                d.get("effort") == ("medium" if arm == "focus" else "low"), f"{tag}: changed draft effort"
            )
        for field in ("input", "output", "seconds", "final_tokens", "load_seconds"):
            require(u.get(field, 0) == d.get(field, 0) + review.get(field, 0), f"{tag}: inconsistent {field}")
        require(
            tokens == u.get("input", 0) + u.get("output", 0) and out == u.get("output", 0),
            f"{tag}: billed tokens differ",
        )
        calls = int(bool(d)) + int(bool(review))
        shared_calls = base["budget"]["calls"] - int(base["budget"]["tokens"] > 0)
        require(
            u.get("calls", int(bool(u))) == calls and b["calls"] == shared_calls + calls,
            f"{tag}: wrong call count",
        )
        require(
            d.get("finish") == "stop" or (not r["raw"] and r["warnings"]), f"{tag}: unfinished response used"
        )
        require(not r["raw"] or d.get("final_tokens") is not None, f"{tag}: missing draft count")
    # Windows Python 3.12 monotonic() can differ from the outer perf_counter by a timer tick.
    residual = r["seconds"] - shared_time - u.get("seconds", 0) - u.get("load_seconds", 0)
    require(residual >= -0.017 * max(1, calls), f"{tag}: incomplete stage time")
    stage = {e["node"]: e["ms"] / 1000 for e in r["events"]}
    return {
        "id": r["id"],
        "arm": arm,
        "model": model,
        "context": context,
        "cards": len(r["evidence"]),
        "cold": int(cold),
        "warnings": len(r["warnings"]),
        "budget_calls": b["calls"],
        "llm_calls": calls,
        "two_calls": int(calls == 2),
        "retries": b["retries"],
        "missing_usage": int(not matrix and (not d or (bool(review) and "output" not in review))),
        "matrix_gap_hid_batch": int(missing_batch),
        "total_tokens": tokens,
        "input_tokens": tokens - out,
        "output_tokens": out,
        "draft_input": tokens - out if matrix else d.get("input"),
        "draft_output": out if matrix else d.get("output"),
        "draft_final": d.get("final_tokens") if r.get("raw") else None,
        "draft_length": int(d.get("finish") == "length") if not matrix else None,
        "draft_empty": int(not r["raw"]) if not matrix else None,
        "no_parsed_result": int(not final["insights"]) if not matrix else None,
        "draft_finish": d.get("finish"),
        "review_finish": review.get("finish"),
        "review_length": int(review.get("finish") == "length"),
        "review_error": int("error" in review),
        "review_input": review.get("input"),
        "review_output": review.get("output"),
        "review_final": review.get("final_tokens") if review.get("finish") == "stop" else None,
        "clock_residual_seconds": residual if not matrix else None,
        "shared_seconds": shared_time,
        "load_seconds": u.get("load_seconds"),
        "draft_seconds": d.get("seconds"),
        "review_seconds": review.get("seconds"),
        "model_seconds": u.get("seconds"),
        "matrix_write_seconds": stage.get("writing"),
        "verification_seconds": stage.get("verification") if matrix else final["verification_seconds"],
        "pipeline_seconds": final["seconds"],
        "combined_tps": rate(out, u.get("seconds")),
        "draft_decode_tps": d.get("decode_tps"),
        "review_decode_tps": review.get("decode_tps"),
        "device_MiB": r["device_MiB"],
        "torch_peak_MiB": r.get("torch_peak_MiB"),
    }


def optional_sum(rows, field):
    values = [r[field] for r in rows if r[field] is not None]
    return sum(values) if values else None


def summarize(rows):
    result = {"arm": rows[0]["arm"], "n": len(rows), "model": rows[0]["model"], "context": rows[0]["context"]}
    for field in rows[0]:
        if field in {"id", "arm", "model", "context", "draft_finish", "review_finish", "cards"}:
            continue
        if field.endswith("_MiB"):
            result["max_" + field] = max((r[field] for r in rows if r[field] is not None), default=None)
        elif field.endswith("_decode_tps"):
            vals = [r[field] for r in rows if r[field] is not None]
            result["mean_" + field] = fmean(vals) if vals else None
            result[field + "_n"] = len(vals)
        elif field != "combined_tps":
            result[field] = optional_sum(rows, field)
    timed = [r for r in rows if r["model_seconds"]]
    result["combined_tps"] = rate(total(timed, "output_tokens"), total(timed, "model_seconds"))
    for label, subset in (
        ("all", rows),
        ("cold", [r for r in rows if r["cold"]]),
        ("warm", [r for r in rows if not r["cold"]]),
    ):
        result[label + "_n"] = len(subset)
        result[label + "_mean_seconds"] = total(subset, "pipeline_seconds") / len(subset) if subset else None
        result[label + "_mean_tokens"] = total(subset, "total_tokens") / len(subset) if subset else None
    result["p95_seconds"] = sorted(r["pipeline_seconds"] for r in rows)[math.ceil(0.95 * len(rows)) - 1]
    result["draft_final_n"] = sum(r["draft_final"] is not None for r in rows)
    result["review_final_n"] = sum(r["review_final"] is not None for r in rows)
    return result


def audit(tracks, questions, screened, split, seal):
    raw = index_tracks(tracks, questions, split, seal)
    records = {}
    for row in screened:
        tag = key(row)
        require(tag in raw and tag not in records, f"{tag}: missing raw row or duplicate screen")
        records[tag] = reconcile(raw[tag], row, raw[row["id"], "matrix"])
    require(records.keys() == raw.keys(), "Missing screened rows")
    groups = defaultdict(list)
    for tag in raw:
        groups[tag[1]].append(records[tag])
    return [summarize(rs) for rs in groups.values()], list(records.values())


def render(data):
    def display(v):
        if v is None:
            return "—"
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    def table(names, keys):
        rows = [names, ["---"] * len(keys)]
        rows.extend([[display(arm[k]) for k in keys] for arm in data["arms"]])
        return "\n".join("| " + " | ".join(r) + " |" for r in rows)

    return (
        "\n\n".join(
            [
                "# PaperLens 2.4 · 离线核账",
                f"{data['split']} 共核对 {data['rows']} 条原始记录与核验结果，逐题检查顺序、题文、方案、证据、预算和时长。{data['unique_cards']} 个证据 ID 与论文库原文相符。未经重新生成或重新评分。",
                "## 调用与消耗",
                table(
                    [
                        "方案",
                        "题数",
                        "上下文",
                        "预算调用",
                        "模型调用",
                        "双调用题",
                        "输入",
                        "输出",
                        "总 token",
                        "未返回用量",
                    ],
                    [
                        "arm",
                        "n",
                        "context",
                        "budget_calls",
                        "llm_calls",
                        "two_calls",
                        "input_tokens",
                        "output_tokens",
                        "total_tokens",
                        "missing_usage",
                    ],
                ),
                (
                    "exact 表示原始有序候选一致，prefix 表示保留相同前缀、在原有来源内扩展，oracle 是仅限开发的参考块诊断。"
                    "比较的是记录的候选块，无法根据日志证明发生错误前实际读了多少。预算调用包括共享步骤。"
                    "模型调用按日志计，matrix 一批改写计一次。无计量的请求不能据此推断成本为零。"
                ),
                table(
                    [
                        "方案",
                        "起草输出",
                        "有效初稿数",
                        "初稿文本 token",
                        "起草截断",
                        "空初稿",
                        "无可解析结果",
                        "复读输出",
                        "复读文本 token",
                        "复读截断",
                        "复读错误",
                    ],
                    [
                        "arm",
                        "draft_output",
                        "draft_final_n",
                        "draft_final",
                        "draft_length",
                        "draft_empty",
                        "no_parsed_result",
                        "review_output",
                        "review_final",
                        "review_length",
                        "review_error",
                    ],
                ),
                (
                    "输出含推理和终止标记，初稿文本只计有最终通道文本且未被丢弃的草稿，含解析和核验后可能被拒的句子。"
                    "复读文本为编辑判断，单独列账。matrix 未记录独立最终通道或停止原因，长度停止数只覆盖有 finish 的请求。"
                ),
                "## 时间与吞吐",
                table(
                    [
                        "方案",
                        "总秒",
                        "平均秒",
                        "P95 秒",
                        "冷题数",
                        "冷均秒",
                        "热题数",
                        "热均秒",
                        "加载秒",
                        "公共阶段秒",
                        "核验秒",
                    ],
                    [
                        "arm",
                        "pipeline_seconds",
                        "all_mean_seconds",
                        "p95_seconds",
                        "cold_n",
                        "cold_mean_seconds",
                        "warm_n",
                        "warm_mean_seconds",
                        "load_seconds",
                        "shared_seconds",
                        "verification_seconds",
                    ],
                ),
                table(
                    [
                        "方案",
                        "起草秒",
                        "复读秒",
                        "旧写作阶段秒",
                        "含预填 token/s",
                        "起草解码 token/s",
                        "复读解码 token/s",
                        "设备采样最大 MiB",
                        "Torch 分配峰值 MiB",
                    ],
                    [
                        "arm",
                        "draft_seconds",
                        "review_seconds",
                        "matrix_write_seconds",
                        "combined_tps",
                        "mean_draft_decode_tps",
                        "mean_review_decode_tps",
                        "max_device_MiB",
                        "max_torch_peak_MiB",
                    ],
                ),
                (
                    "总秒取核验后日志，含按方案重复计入的共享检索耗时，不可累加为整次实验墙钟时间。"
                    "冷题为各进程或恢复进程首题，同一进程的多个方案只记一次加载。matrix 无单列加载时间。"
                    "核验包括解析和一次草稿评分，matrix 取验证节点耗时。含预填吞吐按计时模型调用总输出除以调用总秒，"
                    "解码吞吐按提供该字段的调用取算术均值。设备数含其他应用且为离散采样，Torch 为当前进程累计分配峰值。"
                ),
                (
                    "核验前后秒数的加法严格核对。逐调用和外层时钟在 Windows 上的精度不同，"
                    "扣除公共阶段、加载和模型调用后的差值保留在 clock_residual_seconds。"
                    "允许每次调用最多 17 毫秒的负偏差，不改写原记录。"
                    "横线表示无记录或无适用分母。逐题账本见 [samples.csv](samples.csv)，"
                    "完整口径及文件指纹见 [ledger.json](ledger.json)。"
                ),
            ]
        )
        + "\n"
    )


def run(split, path=None):
    require(split in {"dev", "heldout"}, "Invalid split")
    dev = split == "dev"
    design = DEV if dev else FORMAL
    seal = "dev" if dev else validate_seal(ARTIFACTS / "seal.json", ROOT)
    path = path or ARTIFACTS / ("all.jsonl.gz" if dev else "heldout.jsonl.gz")
    questions = BASE / split / "questions.jsonl"
    sources = {track: ARTIFACTS / f"{split}-{track}.jsonl.gz" for track in design}
    tracks = {track: read(source) for track, source in sources.items()}
    papers = BASE / split / "papers.jsonl"
    unique_cards = check_sources(tracks, read(papers))
    totals, samples = audit(tracks, read(questions), read(path), split, seal)
    return {
        "split": split,
        "seal": seal,
        "unique_cards": unique_cards,
        "rows": len(samples),
        "arms": totals,
        "sha256": {p.name: sha(p) for p in [path, questions, papers, *sources.values()]},
    }, samples


def write(out, data, samples):
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("samples", samples), ("totals", data["arms"])):
        with (out / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (out / "ledger.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    (out / "ledger.md").write_text(render(data), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "heldout"], required=True)
    parser.add_argument("--input", type=Path, help="Merged post-verification JSONL or JSONL.GZ")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check", action="store_true", help="Validation only, no output files")
    args = parser.parse_args()
    data, samples = run(args.split, args.input)
    print(f"Verified {data['rows']} paired rows across {len(data['arms'])} arms")
    if args.check:
        print(render(data))
    else:
        out = args.out or ARTIFACTS / ("ledger-dev" if args.split == "dev" else "ledger")
        write(out, data, samples)
        print(out)


if __name__ == "__main__":
    main()
