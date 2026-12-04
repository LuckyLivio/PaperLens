# PaperLens Phase 08 验收报告

**PDF 适配方案在 14 篇冻结 PDF、62 道可答题上，将原始 Qwen 的 MRR@30 从 0.3086 提高到 0.3856。** 差值 +0.0770，按论文聚类配对的 95% 区间为 [0.0013, 0.1547]。与同一重建输入的 Qwen 相比，点估计为 +0.0629，区间 [−0.0145, 0.1440] 跨零。工作台默认保持 `ablated`。

## 九项验收结论

| 问题 | 实测结论 |
|---|---|
| V2-B 为什么在真实 PDF 上退化？ | 原 7 题逐项复现。ROUGE 匹配顺序题的证据存在、实际框可查，首条证据由 Qwen 第 4 到均匀 V2 第 23，两个正段落均收到负修正，属于明确的排序误判。两篇 PDF 具有不同的段长与碎片分布。训练／服务的启用特征和交互核验一致，缺少把错误归结为实现差异的证据。 |
| 文档重建是否恢复了证据？ | 恢复了实际跨页或同页分块的证据。留出从 78／133 升至 80／133 个黄金段落可由单候选恢复；全候选累计召回仍为 63.16%。保留所有真实原框。 |
| V2 在同输入下是否有排序收益？ | 0.3227 → 0.3856，点估计 +0.0629，区间跨零。只能说明本次表现方向正向，尚不足以确认独立排序增益。 |
| 完整系统提升了多少？ | 相对原 Qwen +0.0770，相对原默认 V1 ablated +0.1192（95% CI [0.0402, 0.2043]），相对原均匀 V2-B +0.0167（95% CI [−0.0002, 0.0467]）。 |
| 改进在冻结留出上成立吗？ | 在本次 PDF 层面留出，相对原始 Qwen 的配对区间为正，但下界接近零。13 篇曾用于 V2 的结构化 QASPER 测试，另 1 篇用于 V1 历史测试。适用结论是实际 PDF 管线上的留出结果。 |
| 是否替换默认？ | 保留 `ablated`。同重建输入下的增益不确定，留出规模小。开发锁定 α=0.08，无额外上下文。两个 Phase 07 模型及新适配选项继续可切换。 |
| 哪些问题未解决？ | 留出 11 道题没有任何经核验原文映射，已计为端到端未命中；版本改写、短或跨内容证据仍有限制。上下文留出的 MRR 较高但 Recall@30 较低，未在测试后改变方案。尚无新的非 QASPER 大样本来检验跨域普适性。 |
| 本轮自主工作有哪些？ | 实现带原块溯源、跨页／栏限制、证据去重和 token 上限的重建层；实现按原始余弦缩放冻结残差、原文位置锚定的端到端评分、断点缓存审计，以及工作台对比面板。 |
| 答辩可以如实说明什么？ | Phase 07 的 +12.10% 相对 MRR 仅用于结构化 QASPER。Phase 08 可演示真实跨页原文定位和有限 PDF 留出上的完整系统增益、同候选排序不确定性与候选恢复计数。自动原文映射是可复验证据，学生本人自采留待之后登记。 |

## 数据、软件与运行

冻结数据为 10 篇开发 PDF／40 题、14 篇留出 PDF／62 题。MinerU Basic CPU 已实际解析全部 211 页与 62 个分页 ZIP，断点续跑也在原公开 PDF 实测。Qwen、V1 和 V2 权重沿用，未用已观察的 1,113 题重新选择或训练。PDF 结果已按逐题排名复算。[数据清单](artifacts/v3/manifest.json) · [解析审计](artifacts/v3/parse_audit.json) · [评分审计](artifacts/v3/metric_audit.json)

工作台保留三栏、旧默认和既有功能，新增文档重建开关、重建前文本与来源、Qwen 与适配版的真实分数和名次、Phase 07 与 Phase 08 独立数据面板。可点击对应页面并高亮真实原框。使用 `.\test.ps1`、`.\start.ps1`、`.\stop.ps1` 复验与启停。[真实浏览器记录](artifacts/v3/browser/bleu-v3/steps.json) · [重建界面截图](artifacts/v3/browser/bleu-v3/reconstructed.png) · [实验面板截图](artifacts/v3/browser/bleu-v3/experiments.png)

[域偏移诊断](PDF_DOMAIN_DIAGNOSIS.md) · [重建架构](PDF_RECONSTRUCTION_ARCHITECTURE.md) · [数据集说明](PDF_BENCHMARK_DATASET.md) · [完整评估](EVALUATION_PDF_V3.md) · [留出对比图](artifacts/v3/pdf_holdout_comparison.png) · [论文配对区间图](artifacts/v3/pdf_paired_intervals.png)

最终验收的 39 项自动化测试和前端生产构建均通过。BLEU、ROUGE 的浏览器各通过 13 项操作。ROUGE 第 7、8 页的真实跨页框、公式、表格 CSV 和证据导出已验证；数值列图由 BLEU 用例验证。ROUGE Basic 表格缺少一致数值列，首次严格图表断言失败原样留存。[最终测试日志](artifacts/v3/logs/final-tests-and-start.log) · [ROUGE 跨页第 7 页](artifacts/v3/browser/rouge-v3-cross/cross-page-7.png) · [第 8 页](artifacts/v3/browser/rouge-v3-cross/cross-page-8.png)

正式端口 8765 已成功重启，默认模型 `ablated`，适配选项可用。BLEU 正常缓存复验的原始／重建候选为 71／70 段，适配返回的同候选 Qwen 排名与独立重建 Qwen 请求逐项一致，导出保留原框。[正式端口复验](artifacts/v3/production_check.json)
