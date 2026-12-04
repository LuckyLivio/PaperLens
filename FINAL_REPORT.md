# PaperLens 最终验收报告

2026 年 12 月 4 日（北京时间） · Windows RTX 5080 Laptop GPU 实机

**PaperLens 是本地运行的英文论文证据检索系统。** 输入阅读问题后，可从带有章节、页码和原始边界框的证据回到 PDF。Quick 沿用稳定的 V1 排序头；Precision 由 BM25 与自主训练的 V2-B 召回候选，再由本地的 Qwen3-Reranker 联合评分。读者可在高级分析中开启实验性的证据组装。

## 最终课程交付

| 可复核成果 | 实际观察 | 适用范围 |
|---|---|---|
| 自主训练 | QASPER 官方划分中的 823 篇训练论文、276 篇验证论文。均匀负采样产生 25,934 个真实训练三元组。共享语义投影、乘积/绝对差交互、词法特征及有界残差构成 39,489 参数的 V2-B。使用最终排序分的成对 softplus 损失、AdamW 和验证 MRR 早停；种子 17 的训练日志共 5 轮，选中第 1 轮。 | 348 篇、1,113 题的结构化独立测试：Qwen MRR 0.54520，V2-B 0.61116，相对 +12.10%，逐题配对 95% 区间 [+0.04890, +0.08348]。三种子均值 0.61015，样本标准差 0.00255。 |
| PDF 重建与排序 | 14 篇、62 题的冻结 PDF 端到端 MRR@30 从 0.3086 到 0.3856，按论文聚类的差值区间 [0.0013, 0.1547]。 | 组合效果包含结构重建。同一重建候选上的单独排序增益 +0.0629，区间包含零；其中有论文曾参与 QASPER 结构化评估。 |
| 混合检索与证据组装 | Phase 10 当时新收集的 10 篇、39 题，Precision 路径相对 V1 的 MRR@30 从 0.4040 到 0.5872。同等预算下，用自主 PaperRank 代替开源语义召回，差值仅 +0.00065，区间包含零。Phase 11 在已知三步流程实例把首位完整度从 0/3 提到 3/3。 | 开源交叉编码器贡献于最终排序。Phase 11 的 3 篇 9 题新留出上，两种 Hybrid 的首条完整命中均为 2/9。 |

实际权重载入、训练记录和结构化测试值已在定版阶段重新核对。MinerU 提供本地解析，Qwen 提供冻结语义编码器和交叉编码器。自主训练及其消融、结构重建、检索流程和工作台分别有独立记录。[权重复核](artifacts/final/integrity.json) · [开源模型来源与日期](MODEL_CARD.md) · [自主网络及训练](PAPERRANK_V2_ARCHITECTURE.md)

**最终应用留出**包含 4 篇此前未使用的公开 PDF、16 道题。Quick 与 Precision 的 MRR@30 分别为 0.46936 和 0.71778，首条黄金证据命中从 6/16 到 11/16，首条包含全部答案要点的题数从 5 到 10（助手匿名复核）。这验证了已有混合检索的应用价值。本轮对任务指令及要点辅助分的修改未在开发集胜过原配置，未启用。显式组装为 0.80642，其相对普通 Precision 的差值区间含零。最终修复可复核的列表漏项，读者也可查看并定位完整的 30 条已评分结果。DA-2K 复合问题首条仍不完整。[最终检索评估](EVALUATION_FINAL.md) · [问题诊断](RETRIEVAL_QUALITY_AUDIT.md)

**v1.0.0 实机验收**通过 81 项单元测试、前端生产构建、71 项既有浏览器检查、12 项预览故障检查及新增的原文定位流程。个人自采的提交分母为 0 篇、0 题。建议本人完成 3 篇独立文档、每篇 5 题的原文核验及现场讲演。[Phase 12 定版报告](PHASE12_REPORT.md) · [课程要求逐项核对](COURSE_REQUIREMENTS.md) · [人工任务](MANUAL_TASKS.md) · [三分钟讲演](DEMO.md)

在 D:\Projects\PaperLens 运行 `.\start.ps1`，打开 [本地工作台](http://127.0.0.1:8765)。运行 `.\test.ps1` 复查代码与构建，运行 `.\stop.ps1` 停止服务。环境重建见 [README](README.md)，实测运行与停止见 [服务日志](artifacts/logs/service-restart.log)。

## Phase 00–06 原始训练与测试

| QASPER v0.3 | 论文 | 合格问题 | 候选段落 | 人工相关题段对 |
|---|---:|---:|---:|---:|
| 训练 | 120 | 325 | 6,845 | 568 |
| 验证 | 40 | 109 | 2,057 | 243 |
| 测试 | 60 | 196 | 3,030 | 421 |

从训练集生成 4,544 个三元组。冻结 Qwen3-Embedding-0.6B 在 RTX 5080 上运行。PaperRank 在 CPU 训练 6→16→8→1 的 257 参数排序头，使用 `mean(softplus(s_neg − s_pos))` 和 AdamW。首次梯度 L2 范数为 0.03361，首次权重更新 L2 范数为 0.01446。20 轮训练损失从 0.6899 降至 0.4656，第 19 轮验证 MRR 达 0.4741。两种训练头都通过独立进程重载核验。原始数据按官方论文划分，冻结子集的跨划分重叠检查为零。

| 冻结测试方法 | MRR | Hit@5 | Recall@5 |
|---|---:|---:|---:|
| BM25 | 0.3478 | 0.5816 | 0.4151 |
| Qwen 余弦 | 0.4988 | 0.7551 | 0.5635 |
| 固定融合 | 0.4597 | 0.6990 | 0.5176 |
| 语义／词法结构消融 | 0.4994 | 0.7296 | 0.5084 |
| 完整 PaperRank | 0.4095 | 0.6173 | 0.4374 |

一次冻结流程比较全部五种方法，候选与并列处理规则一致。980 条逐题预测复算的汇总差值为零。完整模型高于 BM25，当前数据未支持结构特征带来泛化提升。工作台沿用验证集选出的消融头为默认，也可切换到完整 PaperRank。[数据统计](artifacts/data_stats.json) · [训练曲线](artifacts/training_curves.png) · [权重重载](artifacts/checkpoint_reload.json) · [正式指标](artifacts/metrics.json) · [预测复算](artifacts/prediction_audit.json) · [实验说明](EVALUATION.md)

## 功能验收

| 项目 | 状态 | 可查证结果 |
|---|---|---|
| 环境与构建 | PASS | 两个 Python 环境 `pip check` 通过，CUDA 实际张量运算确认 SM120。排序和 API 共 7 项、解析 5 项、前端 5 项单测通过。前端生产构建通过。[环境](artifacts/logs/acceptance-environment.log) · [测试](artifacts/logs/combined-test.log) |
| 新 PDF 冷导入 | PASS | 实际上传 ACL Anthology 的 BLEU，MinerU 4.3.0 Standard CPU 解析 8 页、71 段、139 个来源块，有 11 个公式块和 3 张结构化表格。并发冷跑耗时 871.8 秒。解析配置指纹稳定后重建同一文献缓存耗时 122.9 秒。[导入原始记录](artifacts/browser/steps.json) · [解析和框核验](artifacts/acceptance/bleu-geometry/parse-check.json) |
| 真实权重与原文定位 | PASS | 浏览器加载正式 `paperrank.pt` 并核验哈希，Qwen CUDA 编码、CPU 排序，实际高亮对应第 5 页来源框。通过翻页、缩放、旋转和裁剪验证；BLEU 的 56 个可比对文本框均达到至少 70% 的原文词集合覆盖。[浏览器记录](artifacts/browser-resumed/steps.json) · [定位截图](artifacts/browser-resumed/evidence.png) |
| 公式、表格及导出 | PASS | 浏览器实测公式排版和复制、真实数值列图、CSV、JSON、Markdown。来源页与块 ID 可核对。表格允许手动校正；无单元格结构时可从原文录入。[公式](artifacts/browser-resumed/formulas.png) · [表格](artifacts/browser-resumed/table.png) · [API 验证](artifacts/acceptance/api-live.json) |
| 重启与缓存 | PASS | 仅本项目服务实际停止，确认端口关闭后重启。稳定配置下文献直接 Ready，重复上传命中，解析 JSON 的 SHA-256 和最后写入时间均不变。浏览器重启复验 6 项通过。[启停日志](artifacts/logs/service-restart.log) · [重启复验](artifacts/browser-cache/steps.json) |
| 本地推理与文件边界 | PASS | 仅监听 127.0.0.1，模型使用本地目录，Python 应用进程的 loopback 审计探针通过，实际浏览器运行记录的页面外部请求为 0。系统级断网验证为 NOT RUN，本次采用项目进程内验证。[离线探针](artifacts/offline_guard.json) · [边界检查](artifacts/logs/final-boundaries.log) |
| 自采与讲演 | NOT RUN | 已交付可编辑标注模板和原文出处核验入口，未登记本人自采。真人三分钟讲演待本人完成。[标注](annotations/README.md) · [演示](DEMO.md) |

首次浏览器流程已真实完成解析，随后遇到 Windows 的 PDF worker 响应 MIME 错误，原始失败保留。修复构建并实跑后，通过 11 项操作。ROUGE 全篇 Standard CPU 运行在 VLM 阶段长时间停滞，保留原日志，随后用 MinerU Basic CPU 实测完成全部 8 页。局部 Standard 将 ROUGE 一张表识别为图片，并合并相邻图注，需用原 PDF 核验。工作台默认 Standard，需缩短高密度文档等待时可用 `.\start.ps1 -Tier basic`。[解析复现与限制](docs/PARSER.md)

BLEU 首个独立问题询问简短译文惩罚。完整 PaperRank 的首条来源定位正确，但该段未直接回答问题。重启后的补充演示围绕已核对的段落设问，首条定位第 5 页并找回四条、两条参考译文情况下的人类译者评分 0.3468、0.2571。此示例验证交互和出处，排序性能仍以冻结 QASPER 为准。[重启截图](artifacts/browser-cache/restart-cache.png)

## 课程标准核对

| 老师要求 | 交付证据 |
|---|---|
| 程序设计 | 官方数据、可复验标签、六维特征、排序目标、AdamW、验证早停和正式测试。[架构](ARCHITECTURE.md) |
| 程序运行 | 真实公开 PDF、训练权重、页码和高亮。[浏览器验收](artifacts/browser-resumed/steps.json) |
| 工作量 | 样本规模、梯度、曲线、基线、消融、错误分析和可复算预测。[实验](EVALUATION.md) |
| 模型前沿性 | 实际使用公开的 Qwen3-Embedding-0.6B 和 MinerU 模型，版本及哈希可查。结构增益未在本次测试中成立。[模型卡](MODEL_CARD.md) |
| 算法 | 实际训练的 257 参数完整头与共享训练协议的结构消融，检查点可重载。 |
| 软件 | 集成原文、检索、缓存、公式、表格和导出。 |
| 软硬件 | 本机 GPU 提供计算资源，未将其计作新增软硬件设计。 |
| 公开数据 | Ai2 QASPER 和 ACL Anthology 的公开论文，保留来源与许可。 |
| 公开与自采 | 公开数据已验收，人工自采待补。提供模板和核验命令。 |
| 讲演 | 交付三分钟脚本与实测截图，课堂讲演由本人完成。 |

项目实现包括训练数据协议、特征、轻量排序头、证据映射与工作台集成。复用 Ai2 数据、Qwen 编码器、MinerU 解析器、PDF.js 和 KaTeX。开发过程使用 Codex 辅助，原始启动套件和模型来源留在项目内。[AI 辅助说明](AI_ASSISTANCE.md)

本地工作台实现提交为 `edaf9a8`。最终提交和工作树检查见 [Git 验收日志](artifacts/logs/final-git.log)。

## Phase 07 与 Phase 08 定版准备

Phase 07 在结构化 QASPER 的 1,113 道独立测试题上，冻结均匀 V2-B 的 MRR 由 Qwen 的 0.54520 提至 0.61116，绝对提升 0.06596、相对 12.10%。Phase 08 对 24 篇真实 PDF 做来源核验、MinerU 分页解析和开发／留出。14 篇 PDF 留出的 62 道可答题上，重建 + V2-B 的 MRR@30 为 0.3856，原始 Qwen 为 0.3086。同重建方式下的 V2-B 相对 Qwen 增益区间跨零，默认仍为 `ablated`。Phase 08 留出支持 PDF 管线范围内的结论；其中论文此前已用于 QASPER 结构化评估。工作台提供原始与重建输入切换、证据溯源及两个独立实验面板。

`83159c0` 稳定版本和 `e939453` Phase 07 提交均保留。新增 Phase 08 验收详见 [阶段报告](PHASE08_REPORT.md)、[真实 PDF 评估](EVALUATION_PDF_V3.md) 和 [运行截图](artifacts/v3/browser/bleu-v3/experiments.png)。

## Phase 09 产品定版

PaperLens v1.0.0 本地候选版交付可调三栏工作台、实测浅深主题、文献和缓存管理、同候选排序比较、公式与表格编辑分析、本地自采标注，以及由冻结结果驱动的独立模型实验室。V2-B 均匀和困难检查点分别核得 39,489 个可训练参数。自主训练与消融、真实 PDF 解析验证及课程核对分别留有复现入口。 [应用入口](README.md) · [定版验收](PHASE09_REPORT.md) · [课程核对](COURSE_REQUIREMENTS.md)

结构化 QASPER 的相对 MRR 提升 12.10% 的结论适用于该冻结实验。真实 PDF 组合方案的结果另列。14 篇留出的 62 道可答题包括 11 道无可核验映射而按失败计入的题。同重建候选的 V2-B 排序收益区间跨零，默认保持 `ablated`。新公开论文的实机冷解析与检索验证了功能，同时保留 Qwen 第 1 条证据被 V2-B 调到第 2 条的案例。 [结构化数据实验](EVALUATION_V2.md) · [PDF 留出实验](EVALUATION_PDF_V3.md) · [实机检索](artifacts/release/after/cold-search-steps.json)

当前软件可直接运行。正式人工自采和课堂讲演由本人完成，样例功能验收没有计入自采。 [本人待办](MANUAL_TASKS.md) · [演示步骤](DEMO.md)

## Phase 10 真实问题检索

本地工作台增加同预算的 PaperRank Hybrid 与开源对照，两者都用 0.6B 交叉编码器判断段落是否直接提供作答证据。在 10 篇外部 PDF 的 39 道公开人工标注题上，Hybrid 相对现有默认 V1 将首条命中从 11 提至 20，MRR@30 从 0.4040 提至 0.5872，论文聚类配对差 +0.1832 [0.0958, 0.2740]。相对使用 Qwen 召回的开源对照，MRR 差仅 +0.00065，区间包含零。两种新方法作为实验选项交付。Depth Anything V2 原问题已在浏览器定位到第 6 页第 5.2 节；该题单列为故障回归。[阶段验收](PHASE10_REPORT.md) · [真实 PDF 对照](EVALUATION_V4.md)
