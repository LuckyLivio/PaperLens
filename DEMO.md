# 三分钟现场演示

## 0:00–0:45　问题与数据

打开工作台，用一句话说明目标。英文论文篇幅长，PaperLens 把检索结果和原文出处放在同一界面。展示 QASPER 按论文划分为 120、40、60 篇，解释问题、段落和人工证据如何对齐，以及如何选择候选负例。

## 0:45–1:30　训练与对照

展示损失和验证曲线。说明语义相似度、BM25、章节标题、位置、长度和邻段相似度六个输入，257 参数的网络如何共享评分、使用 pairwise softplus 和 AdamW 更新。用对比图报告实际测试 MRR、Hit@5 和 Recall@5，说明当前结果和局限。固定默认检索方法由验证集决定。

## 1:30–2:40　真实 PDF

打开 ACL Anthology 的 BLEU 论文，说明本地 MinerU 已解析 PDF。切换 PaperRank，输入下面的问题。选择证据，放大、翻页或旋转，核对页码与原文。打开公式和表格，展示 LaTeX、数值列图和 CSV。导出证据 JSON 或 Markdown，并指出其中的页码和来源块。

> What scores does BLEU report for a human translator when using two versus four reference translations?

本例根据已核对的原文段落选定，用于演示而非泛化测试。首条证据在 PDF 第 5 页。四条参考译文得分 0.3468，两条得分 0.2571。

## 2:40–3:00　贡献与范围

说明自主完成的部分是数据协议、训练方案、轻量排序头与 PDF 工作台集成。冻结语义模型和文档解析器来自公开项目。讲解 QASPER 的适用范围及人工补采计划。现场讲演与证据相关性复核由本人完成。

论文来源 [Papineni 等，BLEU](https://aclanthology.org/P02-1040/)。运行证据和截图在 [最终验收](FINAL_REPORT.md) 中。
