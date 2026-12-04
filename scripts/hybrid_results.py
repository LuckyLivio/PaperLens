"""Create compact, regenerable paired rankings and the evaluation report from observed runs."""
from collections import Counter
import gzip
import json
from statistics import mean

import numpy as np

from paperlens.pdf_domain.matching import EvidencePanel
from paperlens.pdf_domain.ranking import token_counter
from paperlens.pdf_domain.reconstruct import reconstruct_document
from paperlens.ranking.qasper import file_digest, load_json
from paperlens.ranking.runtime import Ranker
from .hybrid_benchmark import OUT, ROOT, inputs, save

LABELS = {"bm25": "BM25", "qwen": "Qwen Embedding", "ablated": "V1 ablated",
          "uniform": "V2-B 均匀", "rrf_qwen": "BM25 + Qwen", "rrf_uniform": "BM25 + V2-B",
          "ce_qwen": "BM25 + Qwen + Reranker", "ce_uniform": "PaperRank Hybrid",
          "raw_ablated": "原始段落 + 默认 V1 ablated"}


def compact(split):
    dest = OUT / f"{split}_rankings.jsonl.gz"
    if not (OUT / f"{split}_records").exists() and dest.is_file():
        with gzip.open(dest, "rt", encoding="utf8") as archived:
            return [json.loads(row) for row in archived]
    cases = []
    for path in sorted((OUT / f"{split}_records").glob("*.json")):
        cases.extend(load_json(path)["cases"])
    if not cases:
        raise ValueError(f"No records for {split}")
    with dest.open("wb") as sink, gzip.GzipFile(fileobj=sink, mode="wb", mtime=0) as target:
        for q in cases:
            target.write((json.dumps(q, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
    return cases


def candidate_details(qs, k):
    first = qs[0]["jaccard_all_pairs"][str(k)]
    overlap = {pair: mean(q["jaccard_all_pairs"][str(k)][pair] for q in qs) for pair in first}
    return overlap


def table(records):
    rows = ["| 方法 | Hit@1 | Hit@3 | Hit@5 | MRR@30 | 候选证据 Recall@K | 返回 Recall@30 | 多证据全中 | P50 / P95（ms） |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, name in LABELS.items():
        r = records[k]
        multi = "—" if r["multi_complete_at_30"] is None else f"{r['multi_complete_at_30']:.3f}"
        vals = [r[x] for x in ("hit_at_1", "hit_at_3", "hit_at_5", "mrr_at_30", "candidate_recall", "recall_at_30")]
        rows.append("| " + name + " | " + " | ".join(f"{v:.4f}" for v in vals)
                    + f" | {multi} | {r['p50_ms']:.1f} / {r['p95_ms']:.1f} |")
    return "\n".join(rows)


def compare(cases):
    pairs = [("ce_uniform","raw_ablated"), ("ce_uniform","ce_qwen"), ("ce_uniform","rrf_uniform"),
             ("ce_qwen","rrf_qwen"), ("rrf_uniform","rrf_qwen")]
    all_stats = {}
    for method, control in pairs:
        def delta(q):
            return q["methods"][method]["mrr_at_30"] - q["methods"][control]["mrr_at_30"]
        ordered = sorted(cases, key=lambda q: (delta(q), q["qid"]))
        def describe(q):
            return {"paper": q["paper_id"], "qid": q["qid"], "question": q["question"],
                    "gold": q["evidence_ids"], "before_rank": q["methods"][control]["first_rank"],
                    "after_rank": q["methods"][method]["first_rank"], "mrr_delta": delta(q)}
        counts = Counter("better" if delta(q)>0 else "worse" if delta(q)<0 else "tie" for q in ordered)
        all_stats[f"{method}-{control}"] = {"first_rank_change_counts": counts,
            "largest_gain": describe(ordered[-1]), "largest_loss": describe(ordered[0])}
    return all_stats


def describe_delta(r):
    return f"{r['mrr_delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]"


def full_pool_coverage():
    count = token_counter(Ranker(ROOT / "artifacts/model"))
    questions, regions = [], []
    for pid, doc, qs in inputs(OUT, "external"):
        rows = reconstruct_document(doc, count_tokens=count)["paragraphs"] if doc["paragraphs"] else []
        for q in qs:
            coverage = EvidencePanel(q["evidence"], rows).coverage()
            available = [e["candidate_available"] for e in coverage]
            regions.extend(available)
            questions.append({"paper": pid, "qid": q["id"], "regions": dict(zip(
                (e["id"] for e in coverage), available)), "any": any(available), "all": all(available)})
    result = {"questions": len(questions), "any": sum(q["any"] for q in questions),
              "all": sum(q["all"] for q in questions), "regions": len(regions), "available": sum(regions),
              "cases": questions}
    save(OUT / "external_pool_coverage.json", result)
    return result


def secondary_uncertainty(cases):
    groups = sorted({q["paper_id"] for q in cases})
    samples = np.random.default_rng(8417).integers(len(groups), size=(10000, len(groups)))
    stats = {}
    for metric in ("hit_at_1","candidate_recall","multi_complete_at_30"):
        for left, right in (("ce_uniform","raw_ablated"),("ce_uniform","ce_qwen"),("rrf_uniform","rrf_qwen")):
            values = [[q["methods"][left][metric] - q["methods"][right][metric] for q in cases
                       if q["paper_id"] == g and q["methods"][left][metric] is not None] for g in groups]
            totals = np.asarray([sum(v) for v in values]); counts = np.asarray([len(v) for v in values])
            drawn_n = counts[samples].sum(axis=1)
            mask = drawn_n>0
            if not mask.any():
                continue
            bootstrap = totals[samples].sum(axis=1)[mask]/drawn_n[mask]
            stats[f"{left}-{right}/{metric}"] = {"delta": float(totals.sum()/counts.sum()),
                "ci95": np.percentile(bootstrap, [2.5,97.5]).tolist(), "questions": int(counts.sum()),
                "papers": len(groups), "draws_with_defined_denominator": int(mask.sum())}
    return stats


def report():
    selection = load_json(OUT / "selection.json")
    dev = load_json(OUT / "dev_summary.json")
    sums = {split: load_json(OUT / f"{split}_summary.json") for split in ("historical","smoke","external")}
    records = {split: compact(split) for split in ("dev", *sums)}
    budget, instruction = selection["budget"], selection["instruction_key"]
    manifest = load_json(OUT / "external_manifest.json")
    external = sums["external"]
    old = sums["historical"]
    fields = {split: compare(records[split]) for split in sums}
    save(OUT / "success_failure_cases.json", fields)
    overlaps = {split: candidate_details(records[split], budget) for split in sums}
    save(OUT / "candidate_overlap.json", overlaps)
    save(OUT / "secondary_cluster_intervals.json", {split: secondary_uncertainty(records[split]) for split in sums})
    covered = full_pool_coverage()
    a = external["methods"]["ce_uniform"]
    b = external["methods"]["raw_ablated"]
    c = external["methods"]["ce_qwen"]
    case = fields["external"]["ce_uniform-raw_ablated"]
    parts = ["# Phase 10 真实 PDF 证据检索评估",
        f"冻结后的外部应用集有 {external['papers']} 篇、{external['questions']} 题。PaperRank Hybrid 的 Hit@1 为 {a['hit_at_1']:.4f}，"
        f"MRR@30 为 {a['mrr_at_30']:.4f}。当前默认输入与模型的对应分数为 {b['hit_at_1']:.4f} 和 {b['mrr_at_30']:.4f}。"
        f"同预算开源组合的 Hit@1 为 {c['hit_at_1']:.4f}、MRR@30 为 {c['mrr_at_30']:.4f}。",
        "## 论文、标注和分母",
        "开发使用 Phase 08 的 10 篇、40 道正文可答题。历史回归使用原 Phase 08 留出的 14 篇、62 题，并单列 BLEU 与 ROUGE 两篇的 7 道题。"
        "历史记录中的整题物理证据无法定位仍按零分计，开发 15 题、历史 14 篇中 11 题。Depth Anything V2 用于用户故障回归，详见独立诊断。"
        "历史成绩不计入新样本。",
        f"外部来源是 SciEGQA 人工标注 Benchmark 的配套原始 PDF 和人工证据框。固定摘要为 `{file_digest(OUT/'external_manifest.json')}`。"
        f"10 篇 PDF 共 {sum(p['pages'] for p in manifest['splits']['holdout'])} 页，类别为计算机、电气电子、统计，"
        "只纳入全部标注框都属于正文的英文题目。用所有 1,585 篇 QASPER 的题名、编号，旧 PDF 哈希和历史控制论文排重。"
        "问题与证据区域来自公开标注者。框内文本按词中心自动提取。保留全部入选题和所有区域，包括系统检索失败。"
        "作者原始数据中含依赖视觉上下文的提问，所测范围也不能代表全部科学领域或开放式用户问题。"
        "无法审计基础模型预训练集合。"
        "官方 PeerQA v1.0 下载在本机返回反机器人网页，SciDQA 官方公开 JSON 仅有问答和论文版本、没有证据字段；"
        "这两项均未进入评估。"
        " 按固定顺序另抽每篇第一题，由助手在未查看新集排名时实际渲染了 10 题的 14 个原框。全部框组能支持给定答案；"
        "三题涉及数学排版，文字层会丢掉分数线或上下标。这是助手对映射的抽查。"
        " [抽查记录](artifacts/v4/external_mapping_audit.json)"
        " · [SciEGQA 官方数据](https://huggingface.co/datasets/Yuwh07/SciEGQA-Bench)"
        " · [数据作者的标注说明](https://yuwenhan07.github.io/SciEGQA-project/)"
        " · [冻结方案](benchmarks/v4/protocol.md) · [题目、区域与来源](artifacts/v4/external_manifest.json)",
        "## 开发选择",
        f"两个分支均使用 RRF 常数 60。指定候选数 {budget}，指令 `{instruction}`，最长 1024 tokens，batch 8；最后按 yes 与 no 的末位 logit 差排序。"
        "每个候选预算、指令、分支均用各自真实候选顺序独立运行联合推理；两分支之间没有借用分数。"
        "择优规则是两条分支平均 MRR，其次平均 Hit@1、较小预算和官方指令。",
        "| K | 指令 | Qwen 分支 MRR / Hit@1 | V2-B 分支 MRR / Hit@1 |\n|---:|---|---:|---:|"]
    for k in (20,30):
        for key in ("official","answer"):
            pair = [dev["methods"][f"ce_{branch}_{k}_{key}"] for branch in ("qwen","uniform")]
            parts[-1] += f"\n| {k} | {key} | " + " | ".join(f"{p['mrr_at_30']:.4f} / {p['hit_at_1']:.4f}" for p in pair) + " |"
    parts += ["除标出原始段落的默认基线外，同一论文内八种方法使用完全相同的重建段落。候选 Recall@K 为未施加 token 展示预算的 K 段所恢复的不同证据占比；最终展示最多 30 段、3072 个 token，严格复用 Phase 08 的原框重叠和证据双词组覆盖口径。"
              "Hit 是至少恢复一处，Recall 是恢复的标注数占全部标注数；多证据全中按该论文集合中多证据题计。",
              "## 新独立应用验证", table(external["methods"]), "## 历史回归",
              f"Phase 08 原 PDF 留出（{old['papers']} 篇、{old['questions']} 题）", table(old["methods"]),
              "BLEU 与 ROUGE（2 篇、7 题）。保留旧题的原段落证据标识，使用其原文及来源作为重建前后的可比较目标。",table(sums["smoke"]["methods"]),
              "## 配对差异与现有局限",
              "| 比较（前者减后者，MRR@30） | 独立应用 Δ [95% CI] | 历史 14 篇 Δ [95% CI] |\n|---|---:|---:|"]
    for x,y in zip(external["paired_cluster_bootstrap"],old["paired_cluster_bootstrap"],strict=True):
        parts[-1] += f"\n| {LABELS[x['left']]} − {LABELS[x['right']]} | {describe_delta(x)} | {describe_delta(y)} |"
    parts += [f"每轮按论文整体有放回抽样，再按抽中论文内的总题数加权，10,000 轮，种子 8417。"
              f"外部集两条混合候选的平均 Jaccard 为 {overlaps['external']['rrf_qwen|rrf_uniform']:.4f}。"
              f"独立集 {covered['regions']} 个问题级标注区域中，{covered['available']} 个可用整篇重建段落的并集恢复；"
              f"{covered['any']}/{covered['questions']} 题至少一处可恢复，{covered['all']}/{covered['questions']} 题可恢复全部。"
              "这项上限忽略 K 和 token 展示预算，不能把未覆盖项全部归因为排序失败。"
              "相同交叉模型下，两个分支的差异只涉及候选融合、候选出现顺序、近分并列及 BF16 批次形状。区间跨零时无法从该样本确认方向。"
              "候选覆盖有上限，完整问题可能需要多个区域；恢复一种证据不足以证明可以完整作答。",
              "实验计时为单机文档已建立索引后的查询。每条管线累计真实关键词/语义召回、融合与其各自的交叉推理时间，"
              "不含评估器对照标签的用时、后台解析、浏览器网络/界面开销。单问题查询向量准备耗时对相同问题的语义方法一致计入。"
              "已存在的 SQLite 向量会复用；模型加载与首次评分会影响首次及尾部计时。"
              f"新独立集该进程检测到峰值已分配显存 {external['joint_encoder']['process_peak_allocated_bytes']/2**30:.2f} GiB。"
              "工作台实际整条调用和缓存命中耗时见 Phase 10 报告。"]
    for key, title in (("largest_gain","最大上移"),("largest_loss","最大下移")):
        q = case[key]
        parts.append(f"相对原始 V1 的{title}例出自 `{q['paper']}`，题目“{q['question']}”。"
                     f"首次得分名次为 {q['before_rank'] or '未命中'} → {q['after_rank'] or '未命中'}。")
    counts = case["first_rank_change_counts"]
    parts.append(f"全部独立题中首次得分名次改善 {counts.get('better',0)} 道、持平 {counts.get('tie',0)} 道、退步 {counts.get('worse',0)} 道。"
                 "所有分支的完整逐题排名、原框证据标识与分数可解压以下 UTF-8 JSONL；每个独立区域的真实文本、框和页码见数据清单。"
                 " [开发排名](artifacts/v4/dev_rankings.jsonl.gz) · [历史排名](artifacts/v4/historical_rankings.jsonl.gz)"
                 " · [7 题排名](artifacts/v4/smoke_rankings.jsonl.gz) · [独立排名](artifacts/v4/external_rankings.jsonl.gz)"
                 " · [完整正负案例](artifacts/v4/success_failure_cases.json) · [全部候选重叠率](artifacts/v4/candidate_overlap.json)")
    if (OUT / "dev_full_candidate.json").is_file():
        full = load_json(OUT / "dev_full_candidate.json")
        rows = full["cases"]
        subset = [q["methods"][f"ce_uniform_{budget}_{instruction}"] for q in records["dev"] if q["paper_id"]==full["paper_id"]]
        parts.append(f"开发诊断取清单中首篇超过 30 个候选的论文 `{full['paper_id']}`。"
                     f"{len(rows)} 道题若交叉编码全部 {full['pool']} 个候选，平均 MRR 为 {mean(r['metrics']['mrr_at_30'] for r in rows):.4f}，"
                     f"每题联合推理平均 {mean(r['joint_ms'] for r in rows):.1f} ms。相同题目的开发所选 Hybrid"
                     f" MRR 为 {mean(r['mrr_at_30'] for r in subset):.4f}。该小样本仅用于观察召回预算和成本。")
    parts.append("## 复现与核验")
    parts.append("项目现有环境中，以下命令从保存的逐题记录重算报告与区间，并独立核查指标。"
                 "没有断点目录时，报告生成器会读取同名压缩排名。正文覆盖复核还需要已有解析缓存。")
    parts.append("```powershell\n.\\.venv-rank\\Scripts\\python.exe -X utf8 -m scripts.hybrid_results\n"
                 ".\\.venv-rank\\Scripts\\python.exe -X utf8 -m scripts.audit_hybrid_metrics\n```")
    parts.append("以下命令复用冻结的清单、相同字节的 PDF 及解析结果，从已经下载的本地模型重新执行评分。"
                 "新实验结果单独写入 .local。数据源重建脚本为 scripts/pdf_dataset_v4.py；若另行解析，可在新的缓存目录运行原有 scripts/pdf_parse_v3.py。")
    parts.append("```powershell\n"
        "$outV4 = Join-Path (Get-Location) '.local/v4-replay'\n"
        "New-Item -ItemType Directory -Force $outV4 | Out-Null\n"
        "Copy-Item artifacts/v4/reranker_source.json,artifacts/v4/external_manifest.json,artifacts/v4/external_parse_index.json $outV4\n"
        "foreach ($splitV4 in 'dev','external','historical','smoke') {\n"
        "  .\\.venv-rank\\Scripts\\python.exe -X utf8 -m scripts.hybrid_benchmark $splitV4 --out $outV4\n"
        "  if ($LASTEXITCODE) { throw \"Evaluation stopped at $splitV4\" }\n}\n```")
    (ROOT / "EVALUATION_V4.md").write_text("\n\n".join(parts) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    report()
