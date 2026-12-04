# PaperLens 结项验收与三分钟 PPT 大纲

**王禹智｜人工智能课程｜申报类别：机器学习算法＋软件前后端。**

**验收结论：满足课程智能系统的核心要求。** PaperRank V2-B 有训练数据、网络、目标函数、优化记录、验证选权和独立测试结果。正式工作台能从正常网页请求调用这份自训权重，并让读者从英文关键句跳回 PDF 原文。

## 五页 PPT 与口述

五页共 **2 分 48 秒（168 秒）**，余下 **12 秒**留给切换和停顿。各页的“口述”可直接讲，后面的验收底稿与备答不上屏。课前打开[本地工作台](http://127.0.0.1:8765/)，选中已解析为 Ready 的 `2304.02643v1.pdf`。服务未启动时，在项目根目录运行 `.\start.ps1`。

### 第 1 页 · 0:00–0:18（18 秒）｜PaperLens：基于可训练证据排序的论文阅读辅助系统

**上屏短句**

王禹智 · 人工智能课程<br>
读英文论文时，怎样知道一个数字说的是哪组实验？<br>
输入论文和问题 → 阅读英文原句 → 点击页码核对

**配图**　封面右侧用 DINOv2 的真实摘句局部，保留 *142 million* 和 *from the same data source as LVD-142M*。小字标“同源随机对照集”。直接看截图即可，本页不操作网页。[取图位置](artifacts/answer-presentation/browser/final/review-cases/C1-quick-off-answer.png)

**口述**

> 大家好，我叫王禹智。读论文搜到一个数字，它说的是实验组还是对照组？我做了 PaperLens，把回答问题的英文原句和页码放在一起，点一下就能核对。

### 第 2 页 · 0:18–0:50（32 秒）｜我训练了中间这一步：给证据段落重新排序

**上屏短句**

开源组件负责解析、编码和联合重排。<br>
我训练的 PaperRank V2-B 学习修正原始相似度，参与决定哪些段落进入精排。

**配图**　整页复用下图。讲到“我训练的”时先指上排蓝框，再沿虚线指下排的 PaperRank。BM25 提供关键词排名，PaperRank 提供语义排名，两路融合后最多保留 30 段。

![训练与实际搜索使用同一份 PaperRank 权重](artifacts/course-closeout/training-and-search.svg)

**口述**

> 我先用 MinerU 读出段落和页码，用 Qwen 把问题和段落编码成向量。我加了一层自己训练的 PaperRank，让它学哪些段落该往前排。搜索时，这一路和 BM25 关键词排名一起选候选，再交给本地 Qwen 重排器。最后，网页摘出原句，保留它的页码。

### 第 3 页 · 0:50–1:36（46 秒）｜我怎样让模型学会区分支持证据和干扰段落

**上屏短句与表格**　公开数据集 **QASPER**。按论文划分，同一篇论文只属于一个集合。

| 用途 | 论文数 | 有效问题数 |
|---|---:|---:|
| 训练 | 823 篇 | 2,098 题 |
| 验证 | 276 篇 | 888 题 |
| 独立测试 | 348 篇 | 1,113 题 |

**图表布局**　左侧放上表，右侧把下面的真实训练样本画成上下两支。下方单独标 **2,098 道训练题 → 25,934 个训练三元组**。图中中文是对原段的简述。

```text
训练问题：实验用了哪些语言？
    ├─ 支持段落　列出德语与英语双向翻译，以及中文译英文  → 应排在前
    └─ 同篇干扰　说明怎样衡量翻译过程中连续等待的时间    → 应排在后
```

样本来自论文 `1911.03154`，正、负段落分别是 `s001/p002`、`s015/p003`。[训练问题和段落原文](artifacts/v2/train/index.json) · [实际采样记录](artifacts/v2/triplets_random.jsonl)

**口述**

> 我用的是带人工证据标注的 QASPER。比如问实验用了哪些语言，一段列出语言对，另一段讲等待时间。我把问题和这两段配成一组。两千零九十八道训练题，配出了两万五千九百三十四个三元组。如果干扰段落排在正确段落前面，损失就会变大。我用 AdamW 更新网络，在验证集上挑好权重，最后才看独立测试成绩。

### 第 4 页 · 1:36–2:12（36 秒）｜结构化论文中，正确证据排得更靠前了

**上屏短句**

QASPER 独立测试 · 348 篇论文 · 1,113 题<br>
**MRR 绝对增加 0.06596，相对提升 12.10%。**

**主图**　只做两根横条，横轴为 MRR，从 0 到 1，在条尾直接标数。以下是可直接粘入 PPT 图表的数据。

| 方法 | MRR |
|---|---:|
| 冻结 Qwen 向量的余弦排序 | 0.54520 |
| 自训 PaperRank V2-B（均匀负采样） | 0.61116 |

图下小字：“4 篇真实 PDF、16 道留出题 · 首条原文答全：Precision 与同预算开源对照均为 10/16（62.5%），单独 V2-B 为 6/16。”

**口述**

> 我看第一条正确证据的名次。排第一得 1，排第二得 0.5。对这批测试题取平均，MRR 从约 0.545 升到 0.611，相对提高 12.10%。另测四篇真实 PDF 的十六道题，我的系统和同预算开源组合，都是十题的首条原文答全了。

### 第 5 页 · 2:12–2:48（36 秒）｜现场核对：SAM 的三个组件写在哪里？

**上屏短句**

*What are the three main components of SAM?*<br>
image encoder · prompt encoder · mask decoder<br>
**来源：PDF 第 5 页，§3 Segment Anything Model**<br>
页脚小字：已知网页回归 15 题 × 3 种配置，31/45 次完整回答（68.9%）。

**画面与操作**　用[真实工作台截图](artifacts/course-closeout/sam-source.png)作为切入页，然后切到已打开的文献。只搜这一题。

1. **2:12–2:23**　在 **Evidence** 选 **Precision**，确认配置行显示 **Linked evidence off**。需要时在 **Advanced analysis** 关闭 **Assemble linked evidence**。粘贴上方问题，点击 **Search**。
2. **2:23–2:35**　指向首屏的三个英文条目和它们共用的引句，点击引句下的 **p. 5**。
3. **2:35–2:48**　请观众看第 5 页 §3 左栏高亮的原段，在原文中指回三个组件。若结果仍在加载，在等待时讲下方的支路排名，留出最后几秒看原文。

**口述**

> 我来问 SAM 有哪三个组件。这段在 Qwen 语义排序里排第二，我的模型把它提到第一。联合重排后，我的系统和开源对照都把它排第一。看这三项。点第五页，第三节高亮的原句里，三个组件都在这里。谢谢大家。

## 结项验收底稿

**本轮实际执行**包括核对冻结划分与三元组、加载自训权重并计数、从逐题排名重算 MRR、从归档判定重数两组软件结果、读取正式自采库，以及从浏览器实跑一次 SAM。**沿用历史记录**的是实际训练、独立测试推理、盲评判定及 45 次网页运行。下列数字按各自分母报告。

| 老师要求 | 完成情况 | 具体证据 | 证据位置 |
|---|---|---|---|
| 我是谁，面向谁，实现什么 | 完成 | 王禹智。面向阅读英文论文的学生，实现“问题 → 有依据的英文关键句 → PDF 原文定位”。 | [真实网页与原文](artifacts/course-closeout/sam-source.png) |
| 数据从哪里来，样本有多少 | 公开数据已核 | QASPER 取多位标注者可对齐文本证据的并集为正例，同篇采样干扰段落，排除已标正例和近重复。三个划分的篇数和题数见第 3 页。三元组另计 25,934 个。 | [划分统计](artifacts/v2/data_stats.json) · [论文清单](artifacts/v2/data_manifest.json) · [采样规则](paperlens/rank_v2/mining.py) |
| 我用了什么模型，改进了哪一步 | 完成，已核实物 | Qwen3-Embedding-0.6B 提供冻结向量。我实现并训练 PaperRank V2-B 的共享投影和残差网络，学习修正原余弦排序。实物参数 39,489，权重为 `selected_random_only.pt`。 | [自训网络](paperlens/rank_v2/model.py) · [权重清单](artifacts/v2/models/challenger.json) · [参数逐层审计](artifacts/release/laboratory_weight_audit.json) |
| 目标函数与最优化 | 完成 | 正负段落均使用最终排序分。训练最小化加权成对 softplus 损失，AdamW 更新可训练参数。首步输出层权重更新量的 L2 范数约 0.00566。 | [训练实现](paperlens/rank_v2/experiment.py) · [优化配置](artifacts/v2/training_config.json) · [首步及逐轮日志](artifacts/v2/training/selected_random_only.json) |
| 实际训练，怎样验证并选权 | 历史训练已核 | 主种子 17，均匀负采样。第 1 轮验证 MRR 最高，为 0.54363。后续 4 轮未改善，第 5 轮早停，保存第 1 轮权重。冻结权重的时间早于打开测试集。 | [训练日志](artifacts/v2/training/selected_random_only.json) · [冻结记录](artifacts/v2/confirmation_lock.json) · [测试启动记录](artifacts/v2/test_started.json) |
| 独立测试，哪个指标说明什么 | 本轮逐题复算 | 两方法使用相同 1,113 题、金标和同篇候选。逐题取 `1/min(gold_positions)` 再平均，Qwen 为 0.54519616，V2-B 为 0.61116108。12.10% 衡量这批结构化证据的相对 MRR 改进。 | [逐题名次](artifacts/v2/test_predictions.jsonl) · [汇总核对](artifacts/v2/test_metrics.json) |
| 软件前后端与实际模型调用 | 本轮网页复核通过 | 我实现工作台、后端检索、证据抽取和坐标映射。Precision 用 BM25 与自训 V2-B 融合召回，再用开源 Qwen3-Reranker-0.6B 联合重排。SAM 本轮未命中结果缓存，服务返回上述 checkpoint，三条首屏答案的来源均跳到第 5 页 §3。 | [前端](frontend/src/App.tsx) · [后端](paperlens/app.py) · [融合重排](paperlens/ranking/hybrid.py) · [本轮页面记录](artifacts/answer-presentation/browser/course-ppt-check/queries.json) |
| 工具、智能体、软硬件与自采 | 已按实登记 | MinerU 是本地 PDF 解析工具。Codex 用于开发与核验辅助。运行时走固定检索流水线，独立智能体为 **无**。按“机器学习算法＋软件前后端”申报。使用现有 GPU，自主硬件或控制回路为 **无**。正式自采 **0 篇、0 题**，本轮只读核对。 | [系统架构](ARCHITECTURE.md) · [解析设备实测](docs/PARSER_PERFORMANCE.md) · 正式本机库 `.local/library/manual-annotations.sqlite3` 的 `human_annotations` 表 · [个人任务](MANUAL_TASKS.md) |

**软件效果的两组分母**

- **新 PDF 留出，首条原文是否答全。** 历史 Phase 12 从 SciEGQA-Bench 留出 4 篇、16 题。评测前把公开答案拆为 35 个必要要点，由一名助手在隐藏方法名和排名后逐条判定。本轮按原判重数：Precision（重建段落、组装关）**10/16 = 62.5%**，同预算开源混合对照 **10/16 = 62.5%**，单独均匀版 V2-B **6/16 = 37.5%**。分母是题数，判定对象是第一条原文能否覆盖该题全部要点。[预定要点](artifacts/final/benchmark/answer_points.json) · [盲评理由](artifacts/final/benchmark/blind_review.json) · [解盲汇总](artifacts/final/benchmark/blind_summary.json)
- **已知网页题，首屏关键答案是否答全。** SAM、MobileSAM、DINOv2 共 **15 道不同题**。每题各跑 Quick 组装关、Precision 组装关、Precision 组装开，形成 **45 次配置运行**。本轮按既有逐项判定重数，**31 次完整、4 次部分、10 次未回答**，完整作答率 **31/45 = 68.9%**。59 次来源跳转是功能检查次数。封面的 DINOv2 例在三种配置下都指向了错误的对照集，三次均记未回答。[全部原句与判定](artifacts/answer-presentation/results.md) · [逐项机器记录](artifacts/answer-presentation/results.json)

**SAM 调用证据。** 本轮网页复核可查[页面记录](artifacts/answer-presentation/browser/course-ppt-check/queries.json)、[本机原始响应](.local/answer-presentation/browser/course-ppt-check/A2-precision-off-response.json)及[点击后的截图](artifacts/answer-presentation/browser/course-ppt-check/after-A2-source.png)。本轮看到 PaperRank 支路、融合及最终均为第 1。Qwen 单独排第 2、同预算开源对照最终排第 1，来源为同文、同题、同候选的[已归档支路对照](artifacts/course-closeout/sam-trace.json)。正确段落的余弦分为 0.48934，学习残差为 +0.07392，PaperRank 分数为 0.56325。权重哈希与清单一致。课堂选 **Precision**，首次打开的默认 **Quick** 使用 V1 ablated。

单题复演命令（项目根目录，PowerShell）。使用独立的记录目录，已有的三篇网页回归数据仍可查阅。

```powershell
$env:PAPERLENS_E2E_RUN = 'classroom-replay'
$env:PAPERLENS_E2E_CASES = 'A2-precision-off'
node frontend/tests/answer-presentation.e2e.mjs
```

## 三道备答（不计入 168 秒）

**1. 你自己训练了什么？**

我训练的是排证据段落的 PaperRank V2-B。问题和段落各有一个冻结的 1,024 维 Qwen 向量，共用一层投影降至 32 维。我拼接逐元素乘积、绝对差和 7 个检索特征，用 `71 → 64 → 32 → 1` 的小网络计算残差。共享投影有 32,768 个参数，小网络有 6,721 个，合计 39,489 个。最终分为 `余弦分 + 0.08 × tanh(网络输出)`。批内损失为 `Σ w·softplus((负例分−正例分)/0.06) / Σ w`。我用 AdamW，学习率和权重衰减均为 0.001，每批 256 个三元组。MinerU 和两个 Qwen 模型使用已有开源权重。

**2. 12.10% 和 62.5% 分别代表什么？**

12.10% 是我训练的 V2-B 相对 Qwen 在 **1,113 道结构化 QASPER 题**上的 MRR 增幅，计算为 `(0.61116108 − 0.54519616) / 0.54519616`。62.5% 是完整 Precision 系统在 **16 道真实 PDF 留出题**中，第一条原文已经给全答案要点的比例，也就是 10 道。前者量排名，后者数答全的题。

**3. 真实 PDF 上相比开源方案提升了多少？**

在这 16 道留出题上，我的 Precision 和同预算开源混合方案逐题返回的首条文本相同，都是 10/16，首条完整率相差 **0 个百分点**。按标注区域计算的 MRR@30 分别为 0.71778 和 0.71662，差约 **+0.00116**，按论文聚类的 95% 区间包含零。自训网络确实能改变候选排序，现有四篇 PDF 的证据还不足以说明它比开源组合更常答全。[留出评估与区间](EVALUATION_FINAL.md)
