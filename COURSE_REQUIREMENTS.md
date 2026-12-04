# 课程要求与交付证据

**PaperLens 是基于可训练证据排序的论文阅读辅助系统。** 学生输入英文论文和问题，系统优先呈现能支持回答的英文原句，点击页码即可回到 PDF 核对。数据、模型、目标函数、优化、训练、验证和独立测试均有可追溯产物，课堂可用同一权重实演。下列分值为课程给定项目，最终评分由任课教师决定。

| 课程项目 | 分值 | 实际完成情况及证据 |
|---|---:|---|
| 程序设计合理性 | 30 | 解析与检索采用两个环境。解析后保存结构、文本块和坐标；同篇召回、排序、去重和可选组装均保留原文来源。实验室展示实际数据流、张量形状与输入限制。[系统架构](ARCHITECTURE.md) · [自主网络](PAPERRANK_V2_ARCHITECTURE.md) |
| 程序运行状态 | 10 | 本机 loopback 运行，已实测真实上传、解析、检索、翻页高亮、导出、异常恢复和缓存。[最终浏览器验收](artifacts/final/browser/acceptance.json) |
| 工作量 | 10 | 按论文划分 QASPER，评估数据与训练隔离。训练 823 篇、验证 276 篇、独立测试 348 篇，分别有 2,098、888、1,113 道有效题。均匀采样用 25,934 个三元组。归档训练曲线、三种子、基线、消融、独立 PDF 留出及逐题负例。[训练记录](artifacts/v2/training) · [最终评估](EVALUATION_FINAL.md) |
| 模型前沿性 | 5 | Qwen 团队在 2025-06-05 发布 Qwen3 Embedding 和 Reranker；项目采用两种本地 0.6B 权重与 MinerU 4.3.0，另外实现并实测带共享投影的残差排序头。[Qwen 官方发布](https://qwenlm.github.io/blog/qwen3-embedding/) · [模型卡](MODEL_CARD.md) |
| 机器学习算法 | 15 | 自主训练 V1、V2-A、V2-B；V2-B 输入冻结向量与词汇特征，按最终排序分计算加权成对 softplus 损失，以 AdamW 更新 39,489 个参数。使用验证 MRR 进行早停并保存检查点。工作台真实加载同一权重。[权重及形状核验](artifacts/release/laboratory_weight_audit.json) · [统计对照](EVALUATION_V2.md) |
| 完整软件系统额外 | 10 | 文献库、后台解析、PDF 阅读器、公式与表格、智能证据、模型实验室、本地标注和评估形成完整可操作系统。[入口与运行](README.md) |
| 软硬件系统额外 | 5 | 现有笔记本承担本地计算，Standard 解析使用已核验的 DirectML 和 Vulkan GPU 加速，部分算子使用 CPU。自主硬件或控制回路一项未完成。[解析设备实测](docs/PARSER_PERFORMANCE.md) |
| 公开数据 | 5 | QASPER 官方论文级划分、配对公开论文 PDF、SciEGQA-Bench 公开人类证据标签。自动映射、助手盲核、原始人类标注在评估中分列。[PDF 数据说明](PDF_BENCHMARK_DATASET.md) · [可读性评估](EVALUATION_V5.md) |
| 公开及自采数据额外 | 5 | 本次只读核对正式标注库，保存的本人自采为 **0 篇、0 题**。标注和一键评估已在隔离库验证。若本人决定参加此加分项，须独立选文档、逐题核验并保存。[人工任务](MANUAL_TASKS.md) |
| 三分钟课堂讲演 | 5 | 有可复演案例及按秒安排的台词提纲。课堂陈述、操作与答辩由本人完成。[演示](DEMO.md) |

## 从数据到测试

**划分。** QASPER 沿用官方论文级划分，训练、验证与测试论文互斥。以下“原始题”均指入选论文内的题，“有效题”要求存在可唯一映射到正文的标注证据。全体标注均无答案、仅含视觉证据或无可对齐文本的问题不计入排序分母。独立测试另排除了历史已测的 60 篇论文。[数据脚本](paperlens/ranking/qasper.py) · [冻结脚本](paperlens/rank_v2/data.py) · [划分统计](artifacts/v2/data_stats.json)

| 用途 | 入选论文 | 入选论文内原始题 | 实际用于训练或评价的题 |
|---|---:|---:|---:|
| 训练 | 823 | 2,495 | 2,098 |
| 验证 | 276 | 998 | 888 |
| 独立测试 | 348 | 1,222 | 1,113 |

**训练集另计 25,934 个三元组。** 正例取同一问题所有标注者可对齐文本证据的并集，共 3,588 个问题–正例对。均匀版对每个正例，在同篇保护后的候选池中等概率、无放回地选负例，沿用困难采样对照的每正例样本预算。排除全部已知正例、歧义匹配和近重复，对部分重合或包含已知抽取答案的候选降权。实得 22,559 个不同的问题–负例对。未标注段落仍可能包含等价答案。[采样实现](paperlens/rank_v2/mining.py) · [均匀采样统计](artifacts/v2/mining_random.json) · [本地三元组明细](artifacts/v2/triplets_random.jsonl)

**网络与可训练部分。** 开源 Qwen3-Embedding 提供冻结的 1,024 维问题和段落向量。自训 V2-B 用同一组投影权重将两者降至 32 维，计算 32 维逐元素乘积与 32 维绝对差，再拼接 7 个标量：余弦分、归一化 BM25、查询词覆盖、词集 Jaccard、余弦相对排名、距最高余弦分的差、IDF 加权覆盖。71 维输入通过 64、32 两层隐藏单元，输出一个修正值。最终分为 `cos(q,p) + 0.08 × tanh(网络输出)`。参与优化的只有共享投影的 32,768 个权重和 MLP 的 6,721 个权重与偏置，共 **39,489** 个。训练集估计的特征均值和尺度是缓冲区。MinerU 提供页面结构与坐标，Qwen3-Reranker 在 Precision 做联合重排，两者均使用开源权重。[网络实现](paperlens/rank_v2/model.py) · [特征构造](paperlens/rank_v2/features.py) · [权重张量清单](artifacts/release/laboratory_weight_audit.json)

**怎样训练、怎样选。** 一个 batch 的损失是 `Σ w·softplus((s负−s正)/0.06) / Σ w`，两项分数均为上式的最终分。AdamW 使用学习率 0.001、权重衰减 0.001、批大小 256。训练入口 `paperlens.rank_v2.experiment train` 记录每轮损失和验证 MRR，保存验证 MRR 最高的一轮，连续 4 轮未改善则早停。相同网络下均匀采样的验证 MRR 0.54363 高于混合困难采样的 0.50885。均匀版主种子 17 在第 1 轮取得最高验证 MRR，第 5 轮早停。打开测试集前，项目冻结了第 1 轮的权重。[训练入口](paperlens/rank_v2/experiment.py) · [真实优化与逐轮日志](artifacts/v2/training/selected_random_only.json) · [测试前冻结记录](artifacts/v2/confirmation_lock.json)

**怎样测试。** 冻结后由 `paperlens.rank_v2.confirmation test` 统一评估。在同一批 1,113 题、同篇全部段落候选上，每题取排名最前的正确段落，其倒数排名作等权平均。由逐题 `gold_positions` 重算，Qwen **0.54519616**，均匀版 V2-B **0.61116108**，绝对增量 **0.06596492**，相对 **12.10%**。该百分比只描述结构化 QASPER 排序 MRR。均匀版三个种子的测试 MRR 均值为 0.61015，样本标准差 0.00255。[评估入口](paperlens/rank_v2/confirmation.py) · [本地逐题排名](artifacts/v2/test_predictions.jsonl) · [测试指标](artifacts/v2/test_metrics.json) · [基线与消融](EVALUATION_V2.md)

### 网页中这份权重用在哪里

课堂选择 **Precision，关闭证据组装**。正常网页请求在 258 个重建候选上调用训练好的 `selected_random_only.pt`，磁盘、清单和实际服务使用的 SHA-256 一致。本次请求未命中结果缓存，自训权重的加载状态从未加载变为已加载。SAM 第 5 页 §3 的段落在 Qwen 支路排第 2，余弦分 0.48934 加上学得的残差 0.07392 后，在 V2-B 支路排第 1。BM25 也排第 1。两路排名经 RRF 融合取 30 段，再由开源交叉编码器确定最终顺序。与纯开源语义支路对照，两个候选名单有 25 段相同，各有 5 段不同，两者最后都将这条证据排第 1。首屏三个组件共引同一原句，点击回到第 5 页对应段落。Quick 默认使用 V1 ablated。[权重装载与前向计算](paperlens/rank_v2/runtime.py) · [融合与重排实现](paperlens/ranking/hybrid.py) · [本次实测及复现命令](artifacts/course-closeout/sam-trace.json)

**真实 PDF 与网页验收另计。** Phase 08 冻结的 14 篇、62 题中，文档重建加均匀 V2-B 的 MRR@30 从原始 Qwen 的 0.3086 提至 0.3856。同一重建候选下，自主排序收益的区间跨零。Phase 10 的 10 篇、39 题上，Hybrid 从默认 V1 的 0.4040 提至 0.5872，同预算开源组合达到 0.5865。最后冻结的 4 篇、16 题上，Quick 为 0.46936，Precision 为 0.71778，同预算开源组合为 0.71662。网页的 SAM、MobileSAM、DINOv2 是已知阅读案例，按 ID 去重共 **15 题**，三配置产生 **45 次运行**，保留 **31 次完整、4 次部分、10 次未回答**。59 次来源跳转由 55 个答案条目的 57 次逐页跳转加 2 次证据不足时的候选跳转组成。[Phase 08](EVALUATION_PDF_V3.md) · [Phase 10](EVALUATION_V4.md) · [应用评估](EVALUATION_FINAL.md) · [网页逐题核验](artifacts/answer-presentation/results.md)

课程项目由本人作为唯一提交者。请本人根据实际情况说明 AI 辅助编程、评估脚本及材料核对的范围，独立完成课堂讲解与自采核验。
