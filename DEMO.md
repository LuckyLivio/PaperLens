# 三分钟课堂演示

课前在项目根目录运行 `.\start.ps1`，打开[本地工作台](http://127.0.0.1:8765/)。点击 **Open public sample**，确认 BLEU 显示 **Ready**。向观众说明这一份文献已缓存解析结果。检索时若界面显示缓存命中，也按实际状态说明。

| 时间 | 操作 | 建议讲述 |
|---|---|---|
| 0:00–0:25 | 打开 BLEU，切到第 5 页，开关识别框。 | 「这是可定位到原页的英文论文证据检索。MinerU 在本机识别正文、公式、表格和坐标。」 |
| 0:25–1:10 | 在 **Evidence → Advanced analysis** 选择 **PaperRank V2-B · hard-negative experiment**，关闭重建与组装，输入下方真实问题并点 **Search**。查看 Qwen 与 V2 排序、余弦和残差。 | 「Qwen 提供冻结表征，项目自主训练的有界残差网络对段落排序。这里选了有对照记录的局部案例。」 |
| 1:10–1:35 | 点击提到 `multiplicative brevity penalty` 的证据，定位第 5 页并缩放。 | 「在这次记录里，该证据从 Qwen 第 9 升到困难版 V2 第 1。返回的是论文原文，分数表示相对排序。」 |
| 1:35–2:00 | 打开 **Tables** 的数值表，选择 `S1` 画图，或点 **CSV**；在 **Formulas** 点击公式查看来源。 | 「这些来自解析结果，编辑值与原始识别值分开保留。」 |
| 2:00–2:42 | 打开 **Model laboratory**，看权重参数、训练采样、优化目标与验证曲线。选择 **Uniform negatives · seed 17**。 | 「823 篇训练论文、25,934 条三元组；39,489 个可训练参数，成对排序损失，AdamW 优化，验证 MRR 选检查点。均匀版在 1,113 题结构化独立测试上将 MRR 从 0.54520 提至 0.61116，相对提升 12.10%。」 |
| 2:42–3:00 | 在实验室看 PDF 结果、开源对照和失败案例。 | 「真实 PDF 的结构重建与排序组合从 0.3086 提至 0.3856。39 题上混合系统从 0.4040 到 0.5872，但同预算开源对照也有 0.5865。系统收益与自主网络贡献分别计量。」 |

> How does BLEU prevent very short translations from receiving an artificially high score?

BLEU 是真实回归中的选例。均匀版是 QASPER 主报告配置，课堂中的 BLEU 单例使用困难版。二者在实验室可核对权重与成绩。[案例原始记录](artifacts/release/before/bleu-steps.json) · [论文原文](https://aclanthology.org/P02-1040/) · [最终评估](EVALUATION_FINAL.md)

如现场提问 Precision，可演示 BM25 和训练后 V2-B 共同召回、本地 Qwen3-Reranker 重排序。普通模式用选择器，**Advanced analysis** 可显示模型、配置及召回轨迹，也可独立开启实验性证据组装。Depth Anything V2 三阶段问题有一条完整四框成功案例，DA-2K 则保留了复合问题答不全的历史反例。[证据组装记录](PHASE11_REPORT.md) · [最新诊断](RETRIEVAL_QUALITY_AUDIT.md)
