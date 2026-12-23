# 2.1 草稿的开发集逐条诊断

这是编写 2.2 浏览器验收的独立 AI 代理对既有 2.1 输出的复核。它没有参与原草稿生成，但可以看到模型得分和原判，因此不属于盲评或人工标注。仅涉及 12 道开发题，不能据此估计留出成绩。所有对应原文及作者出处见 [开发集来源](../general_eval/SOURCES.md#development)。

## 判断单位和输入

读取 `artifacts/agent22/diagnosis.jsonl` 的 current 和 oracle 两条路径。current 输入 PaperRank 前 12 个证据块，oracle 输入参考证据命中的块，后者依然由系统选择段落并生成，并未提供标准答案。逐项核查 `origin=model` 的文本、所选 passages、dependencies 和原始段落，结合 `general_eval/dev.jsonl` 的题目、参考和 rubric 判断遗漏。题号按 dev-01 至 dev-12 顺序，文内块号为 `general_eval/dev_papers.jsonl` 各文 blocks 的零基索引。简写如 benbaki#7 代表 benbaki23a 的第 8 个块。所有所选段落都能在相应文献中找到。

一条草稿可能包含几句或多个事实。逐事实检查后，仅当实质性断言全部有对应引文依据，且主体、实验范围、限定语均未改变，才记整条 S。只要有部分无据即记 P。写得不完整但没有增加错误的，仍可判 S，单列遗漏。未被草稿引用的上下文可帮助解释误差，不据此补救遗漏的引文。下表分数为诊断文件保留的 NLI 支持分，保留五位，非校准概率。通过或拒绝指当时的最终 status。按最终判定，S 被拒为误拒，P 通过为误受。

| 题 | 路径 | 支持 | 分数 | 最终判定 | 引文核对和作答遗漏 |
|---|---|---|---:|---|---|
| 01 | current | P | 0.13179 | 拒绝 | benbaki#7 支持 MLPNet 保留 2% 权重时相对提高 63%。#13 另有 67.18% 与 65.66% 的比较，所选引文未将该组数绑定到 2% 条件，草稿把它们合并。nova#6 的 FLOP 降幅为最多 40%，草稿写死为 40%。 |
| 01 | oracle | P | 0.00056 | 拒绝 | benbaki#7 的条件和增益归属正确。nova#6 保留了精度损失小于 4%，却仍漏掉 FLOP 降幅的上限语。 |
| 02 | current | S | 0.46330 | 误拒 | benbaki#5 的局部二次近似与组合更新、gadhikar#7 的随机初始掩码均成立。漏掉搜索时掩码固定这一点。 |
| 02 | oracle | S | 0.00087 | 误拒 | gadhikar#4 限定固定随机掩码，benbaki#5 支持组合优化及内存友好的表示。将 efficient 按这一计算动机理解，未主张具体提速。漏掉二次近似及中高稀疏度背景。 |
| 03 | current | S | 0.03380 | 误拒 | nova#7 支持无标签方案，gadhikar#1 支持可免反复剪枝训练并有竞争力。两项反例方向正确，未直接写出否定结论。 |
| 03 | oracle | S | 0.09816 | 误拒 | gadhikar#1 和 nova#4 分别支持上述反例。草稿否定“总是需要”而非宣称“总能避免”，普遍性拦截规则误伤否定语境。 |
| 04 | current | P | 0.00309 | 拒绝 | nova#7 的 GLUE 和 SQuAD 对应 BERTBASE、DistilBERT。把剪枝方法当成被评估的模型家族，漏掉两个名称。benbaki#4 的 Optimal Brain Surgeon 正确。 |
| 04 | oracle | P | 0.92928 | 拒绝 | 跨文献错绑。把 nova#5 的模型评估归给 benbaki#4 的 CHITA。经典方法名称正确。单看分数会误受，逐篇规则拦截。 |
| 05 | current | P | 0.34265 | 拒绝 | seo#11 指图像扰动作对照，草稿当成主方法并声称多相机增强带来改善，漏掉掩码重建。ma#1、#3 的目标和密集奖励以及 jiang#3 的多模态提示方向成立，奖励未细到逐帧。 |
| 05 | oracle | S | 0.59609 | 误拒 | ma#3 的逐帧奖励、jiang#3 的图文提示、seo#3 的多视角掩码自编码器及世界模型归属正确。“随机视角”按随机被掩的视角理解，原文对掩码位置更明确。 |
| 06 | current | P | 0.99620 | 误受 | jiang#5 支持 VIMA 自回归动作，但 ma#7 所选段仅讲 LIV 表示与价值目标。将动作预测也归给 LIV，漏掉真正的逐帧奖励。两篇合并后高分掩盖了来源错误。 |
| 06 | oracle | P | 0.99265 | 误受 | VIMA 动作与 LIV 密集奖励方向正确，仍漏逐帧。ma#3 说的是未见过的机器人或人以及环境，草稿把未见范围扩大到任务本身，未获所选证据支持。 |
| 07 | current | P | 0.00057 | 拒绝 | ma#7 支持 EpicKitchen。笼统说另一篇描述了预训练编码器，实际所引 jiang#5、#8 仅有控制器及性能，缺少图注 #12 的 T5。seo#9 无法补足。 |
| 07 | oracle | P | 0.98627 | 拒绝 | ma#2 支持 EpicKitchen，jiang#12 明示 T5。草稿却把 VIMA 提示编码器预训练归给 LIV，漏答 T5。逐篇规则拦下高分误受。 |
| 08 | current | — | — | 缺证 | 三者无同机单次成功抓取的瓦时测量。系统给出缺证，未估数。无 oracle 输入。 |
| 09 | current | S | 0.01978 | 误拒 | humbert#5 支持单轮通信的分位数聚合，bhatnagar#6 支持各区间长度的强自适应遗憾和近似覆盖。没有明说固定长度下取最坏区间。 |
| 09 | oracle | S | 0.00121 | 误拒 | bhatnagar#3 与 humbert#1 的约束、方法及一次通信归属正确。同样漏掉最坏区间解释。 |
| 10 | current | P | 0.10988 | 拒绝 | zaffran#2、#3 支持边际保证与按模式变化。bhatnagar#5 是总体经验发现，所选 #10 只有图示范围，不能单独推出两项局部指标均改善。完整图注还区分覆盖相近和区间更小。漏掉某些模式欠覆盖及对问题的明确否定。 |
| 10 | oracle | — | — | 缺证 | 返回缺证和两条摘录，未形成模型草稿。摘录含条件欠覆盖与近似覆盖，未给出综合判断。 |
| 11 | current | P | 0.04214 | 拒绝 | zaffran#4 的广义框架、humbert#1 的分位数聚合成立。所选 bhatnagar#1 概括前人工作，草稿当成作者提出的方法，未交代强自适应性和缺失数据增强名称。 |
| 11 | oracle | S | 0.01070 | 误拒 | zaffran#4、humbert#1 与 bhatnagar#3 对应缺失协变量、联邦估计和强自适应遗憾，归属正确。未点名缺失数据增强。 |
| 12 | current | — | — | 缺证 | 无共同 128 客户端部署的联合误差。系统提示缺证，未估数。无 oracle 输入。 |

## 分母与误差来源

只统计生成的 19 条 model 草稿。08、12 无草稿，10 的 oracle 也没有草稿。两条路径题目重合，合计仅为检查次数。以“单看分数”表示按当时 `research/semantics.py` 的 0.65 阈值切分记录中的分数，不代表另跑了一次模型。最终还会经过条件、数值和逐篇归属规则。

| 路径 | 草稿 | S | P | 单看分数误拒 / S | 单看分数误受 / P | 最终误拒 / S | 最终误受 / P |
|---|---:|---:|---:|---:|---:|---:|---:|
| current | 10 | 3 | 7 | 3/3 | 1/7 | 3/3 | 1/7 |
| oracle | 9 | 5 | 4 | 5/5 | 3/4 | 5/5 | 1/4 |
| 合计 | 19 | 8 | 11 | 8/8 | 4/11 | 8/8 | 2/11 |

8 条最终误拒中，7 条的实际拒绝原因是语义低分，1 条是 oracle 03 的普遍性规则。oracle 04、07 被逐篇检查救回。两条最终误受都出现在 06，但一个错在动作归属，一个错在外推未见任务。整体放宽阈值无法处理这类高分错绑。可优先独立核验每一条事实及其来源、保留条件和否定范围，并将答题完整性与支持性拆开。

### 核对统计

在仓库根目录用 Python 运行下段即可从原始文件和上表独立复计。输入 diagnosis.jsonl 的 SHA-256 为 `a4407aa299bce58c9ac52dea62171514ffb4da3816e679ce1b58cdb64a6d892c`。

```python
from pathlib import Path
import json

path = Path("artifacts/agent22/diagnosis.jsonl")
data = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
for mode, supported in [("current", {2, 3, 9}), ("oracle", {2, 3, 5, 9, 11})]:
    rows = [(int(q["id"][-2:]) in supported, i) for q in data
            for i in (q[mode] or {}).get("items", []) if i["origin"] == "model"]
    for accepted in [lambda i: i["nli"] >= 0.65, lambda i: i["status"] == "supported"]:
        print(mode, len(rows), sum(ok for ok, _ in rows),
              sum(ok and not accepted(i) for ok, i in rows),
              sum(not ok and accepted(i) for ok, i in rows))
```
