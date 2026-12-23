"""Recompute a single independent AI review of the five ScholarQA-CS cases.

The judgments below are annotations. The code verifies inputs, source locators
and arithmetic. It is not an automated semantic judge.
"""

import hashlib
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "general_eval/scholar_cs.jsonl"
POOL = ROOT / ".local/agent21/scholar_corpus.jsonl"
RUN = ROOT / ".local/agent21/pilot.jsonl"
AUDIT = ROOT / "artifacts/agent21/pilot_audit.json"
EXPECTED = {
    QUESTIONS: "3dbf05410c8f4d8301ee2b92f8afd32bef64023a0295afa4e59d04136b0056cf",
    POOL: "78d158db07dbd77dc4f1da06414e635aa1199f9b2c59f3b07517f5d2cf929cd3",
    RUN: "63714fcb9a7dc4050d5007a5df7815b28ccfb2c347f9ae084ad6398f131029c5",
}

# In the original rubric order. Numbers in the tuple refer to the zero-based
# indices of the closest eligible insights, including near misses. Card prefixes
# are the specific source spans justifying positive decisions.
# (item summary, generated, combined, nearby indices, positive support, rationale)
REVIEW = {
    "scholar-000": [
        (
            "开头定义类型推断目的",
            0,
            0,
            [1, 4],
            [],
            "开头是数据集介绍，末段才提及预测对象，未给出一般定义。",
        ),
        (
            "解释 Python 自动推断的重要性",
            0,
            0,
            [],
            [],
            "没有讨论动态类型带来的分析困难或自动推断的用途。",
        ),
        (
            "统一评测的必要性与多种指标",
            0,
            0,
            [3],
            [],
            "工具相对表现没有给出统一评测的理由或可比较指标。",
        ),
        (
            "列举公开数据集并分别介绍",
            0,
            0,
            [1, 2, 4],
            [],
            "列出 ManyTypes4Py 与 Typilus，但只介绍前者规模，未交代后者特征与公开性。",
        ),
        (
            "解释推断方法的不同类别",
            0,
            0,
            [3],
            [],
            "提及深度学习和静态工具的例子，未解释两类方法的区别。",
        ),
    ],
    "scholar-032": [
        (
            "开头定义本体",
            0,
            0,
            [0, 1],
            [],
            "模型和摘录都直接进入操作步骤，未定义本体。",
        ),
        (
            "说明本体用于摘要的动机",
            1,
            1,
            [0, 1, 2],
            ["e2feef"],
            "模型明确将本体用于筛选相关材料，再按用户提问生成摘要。OATS 直接支持这一用途。",
        ),
        (
            "构建困难、专家与 ML 或 LLM 自动构建",
            0,
            0,
            [3],
            [],
            "模型未谈构建。COfEE 摘录提到专家与数据驱动，未解释困难及自动构建。",
        ),
        (
            "多种融合途径及与信息检索的联系",
            0,
            0,
            [0, 1],
            [],
            "模型和摘录只给出一种先筛选再问答的流程，未类比其他信息检索任务。",
        ),
        (
            "新闻摘要中的本体辅助信息抽取案例",
            0,
            0,
            [1, 3, 4],
            [],
            "摘要系统与事件抽取分属两篇论文，没有展示新闻摘要中的组合。",
        ),
        (
            "举例说明用于摘要的机器学习模型",
            0,
            0,
            [0, 1],
            [],
            "问答模型是泛称，未举出具体模型。",
        ),
    ],
    "scholar-039": [
        (
            "开头定义引文图及研究意义",
            0,
            0,
            [1],
            [],
            "直接介绍 CGSum，未定义图的节点、关系或研究意义。",
        ),
        (
            "引文图在科研文本建模中的用法",
            0,
            1,
            [1],
            ["d45a79"],
            "按具体摘要任务计，CGSum 同时利用源论文和参考文献的信息。摘录没有交代神经网络结构。",
        ),
        (
            "说明引文图如何改善模型表现",
            0,
            1,
            [1, 2],
            ["d45a79", "ead774"],
            "两条摘录把参考文献补充的上下文与理解和摘要质量联系起来。这是论文作者的定性结论。",
        ),
        (
            "引文图与神经模型融合的挑战",
            0,
            0,
            [3],
            [],
            "只介绍了聚类方法，没有讨论融合难点。",
        ),
    ],
    "scholar-062": [
        (
            "LLM 机器人规划应用背景",
            0,
            1,
            [1, 2],
            ["c870f7", "2fa0c5"],
            "两条摘录交代通用规划智能体及机器人任务与运动规划的应用背景。",
        ),
        (
            "机器人规划有效性的实验证据",
            0,
            1,
            [2, 3],
            ["2fa0c5", "d60e96"],
            "SayPlan 摘录给出两个环境中的长程任务规划结果。不能据此推断普遍成功率。",
        ),
        (
            "机器人规划中的局限",
            0,
            0,
            [2, 3],
            [],
            "评估场景的规模没有说明模型可能失败的条件。",
        ),
        (
            "指出成功规划所用具体大模型",
            0,
            0,
            [1, 2],
            [],
            "只出现 LLM 泛称，未列底层模型。",
        ),
    ],
    "scholar-108": [
        (
            "开头介绍主动学习",
            0,
            0,
            [1, 4],
            [],
            "开头谈微调对齐，主动选择查询只在末尾的具体方法中出现。",
        ),
        (
            "主动学习在 LLM 微调中的收益",
            0,
            1,
            [1, 2],
            ["950135", "4b2374"],
            "主动偏好学习论文的两条摘录报告了成对偏好微调速度和最终表现的改善。另一篇的选问收益不用于推断微调表现。",
        ),
        (
            "主动学习在 LLM 上的挑战",
            0,
            0,
            [3, 4],
            [],
            "提到减轻人工负担，但未解释主动学习用于大模型时遇到的困难。",
        ),
    ],
}
OBSERVATIONS = {
    "scholar-000": "未通过的综合把语法树处理泛化到两套数据，第二套数据缺少对应依据。",
    "scholar-032": "唯一通过的综合主要由 OATS 支持。COfEE 的事件抽取证据不足以单独支持摘要流程。",
    "scholar-039": "未通过的综合与两篇摘要中的方法概述接近，语义阈值可能误拒了可用信息。",
    "scholar-062": "未通过的综合与完整摘要有关联，但 CoPAL 所引单句只交代研究方向，未覆盖纠错机制。",
    "scholar-108": "未通过的综合混合微调收益与偏好查询方法。对应摘录能支持各自部分，不能当作同一个实验。",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    raw = path.read_bytes()
    if digest(raw) != EXPECTED[path]:
        raise ValueError(
            f"Different input: {path.name}. Do not transfer annotations across runs."
        )
    return list(map(json.loads, raw.splitlines()))


def inspect_case(run, pool):
    papers = {p["id"]: p for p in pool["papers"]}
    links, texts, insights = {}, {}, []
    for card in run["evidence"]:
        eid, pid, text = card["id"], card["paper_id"], card["text"]
        abstract = papers[pid]["abstract"]
        if eid in links or card["page"] != 0 or not text or text not in abstract:
            raise ValueError("Unresolved or duplicate card")
        start = abstract.index(text)
        texts[eid] = text
        links[eid] = {
            "paper_id": pid,
            "start": start,
            "end": start + len(text),
            "sha256": digest(text.encode()),
        }
    cited = set()
    for c in run["insights"]:
        ids = c["evidence_ids"]
        cited.update(ids)
        if not ids or not set(ids) <= links.keys():
            raise ValueError("Missing citation")
        if c["origin"] == "extract" and c["text"] not in [texts[i] for i in ids]:
            raise ValueError("Excerpt does not match")
        insights.append(
            {
                "id": c["id"],
                "status": c["status"],
                "origin": c["origin"],
                "evidence_ids": ids,
                "text_sha256": digest(c["text"].encode()),
                "nli": c.get("nli"),
                "reason": c.get("reason"),
            }
        )
    budget = run["budget"]
    tokens = budget["tokens"]
    if tokens != sum(e["tokens"] for e in run["events"]):
        raise ValueError("Token accounting mismatch")
    return {
        "seconds": run["seconds"],
        "tokens": tokens,
        "input_tokens": tokens - budget["completion_tokens"],
        "completion_tokens": budget["completion_tokens"],
        "retries": budget["retries"],
        "all_cards_verified": len(links),
        "insights": insights,
        "cited_cards": {k: links[k] for k in sorted(cited)},
    }


def evaluate(q, details):
    qid = q["id"]
    items, answers = [], details["insights"]
    combined = [i for i, c in enumerate(answers) if c["status"] == "supported"]
    generated = [i for i in combined if answers[i]["origin"] == "model"]
    for index, (name, weight, annotation) in enumerate(
        zip(q["names"], q["weights"], REVIEW[qid], strict=True)
    ):
        label, g, c, near, prefixes, note = annotation
        if (
            not set(near) <= set(combined)
            or not 0 <= g <= c <= 1
            or bool(c) != bool(prefixes)
        ):
            raise ValueError("Review does not match eligible statements")
        ids = []
        for prefix in prefixes:
            (key,) = [k for k in details["cited_cards"] if k.startswith(prefix)]
            if not any(
                key in answers[i]["evidence_ids"]
                for i in near
                if not g or i in generated
            ):
                raise ValueError("No support from an eligible statement")
            ids.append(key)
        items.append(
            {
                "index": index,
                "name": name,
                "weight": weight,
                "label": label,
                "generated": g,
                "combined": c,
                "nearby_insights": near,
                "positive_evidence_ids": ids,
                "reason": note,
            }
        )
    weighted = {
        k: sum(it["weight"] * it[k] for it in items) / sum(q["weights"])
        for k in ("generated", "combined")
    }
    return dict(
        id=qid,
        case_id=q["case_id"],
        **details,
        generated_indices=generated,
        combined_indices=combined,
        note=OBSERVATIONS[qid],
        items=items,
        weighted_coverage=weighted,
    )


def main():
    saved = json.loads(AUDIT.read_bytes()) if AUDIT.exists() else None
    cases = []
    questions = load(QUESTIONS)
    if RUN.exists() and POOL.exists():
        for q, run, pool in zip(questions, load(RUN), load(POOL), strict=True):
            if not (pool["id"] == q["id"] == run["id"] and q["topic"] == run["topic"]):
                raise ValueError("Pilot case mismatch")
            cases.append(evaluate(q, inspect_case(run, pool)))
        print("Verified local sources and predictions")
    else:
        if not saved:
            raise FileNotFoundError(
                "Need the local run and source pool to make the first audit"
            )
        for q, case in zip(questions, saved["cases"], strict=True):
            details = {
                k: case[k]
                for k in (
                    "seconds",
                    "tokens",
                    "input_tokens",
                    "completion_tokens",
                    "retries",
                    "all_cards_verified",
                    "insights",
                    "cited_cards",
                )
            }
            cases.append(evaluate(q, details))
        print("Recomputing annotations and arithmetic only. Raw files unavailable.")
    stats = {
        k: sum(case[k] for case in cases)
        for k in (
            "seconds",
            "tokens",
            "input_tokens",
            "completion_tokens",
            "retries",
            "all_cards_verified",
        )
    }
    for key in ("generated", "combined"):
        stats[key] = {
            "eligible": sum(len(c[key + "_indices"]) for c in cases),
            "passed": sum(i[key] for c in cases for i in c["items"]),
            "items": sum(len(c["items"]) for c in cases),
            "weighted_macro": mean(c["weighted_coverage"][key] for c in cases),
            "complete": sum(all(i[key] for i in c["items"]) for c in cases),
        }
    result = {
        "reviewer": "Single independent AI review of local Qwen outputs. Not human or official.",
        "rubric_source": questions[0]["source"],
        "license": questions[0]["license"],
        "input_sha256": {f.name: s for f, s in EXPECTED.items()},
        "summary": stats,
        "cases": cases,
    }
    if saved is not None:
        if result != saved:
            raise ValueError("Audit does not match saved judgments")
    else:
        AUDIT.parent.mkdir(parents=True, exist_ok=True)
        AUDIT.write_bytes(
            (json.dumps(result, indent=2, ensure_ascii=False) + "\n").encode()
        )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
