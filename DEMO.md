# 三分钟现场演示

开始前在项目根目录运行 `.\start.ps1`，打开本地工作台。左栏公开样本 **BLEU** 显示 **Cached** 时，可以直接打开。它使用已实测的 MinerU Standard 解析结果，课堂检索仍由本机计算，模型第一次加载请预留数秒。关闭检测框后可展示更清晰的证据高亮。

| 时间 | 操作与讲解 |
|---|---|
| 0:00–0:25 | 点击 **Open public sample**。说明 PaperLens 在同篇英文 PDF 内找证据。打开 **Show detected boxes**，在目录内切到第 5 页，展示正文、公式和表格在原文中的位置。 |
| 0:25–1:15 | 在 **Evidence** 选 V2-B 困难采样实验版并输入下方问题。等待实时排序。打开 **Qwen baseline** 与 V2 结果，查看同一候选的原始余弦、学习残差和最终排序分。 |
| 1:15–1:40 | 点击包含 `multiplicative brevity penalty` 的实测证据，确认第 5 页位置。按需切换重建观察原始片段，或调整缩放。 |
| 1:40–2:10 | 打开 **Formulas** 并定位一条公式。打开 **Tables** 的第一张数值表，选择 `S1` 列生成图，再选择 `S2` 做列差；`Missing` 是原表未给出有效数值的单元格。可用 **CSV** 导出。 |
| 2:10–3:00 | 打开 **Model laboratory**，沿解析、段落重建、冻结编码和残差排序讲解。在训练视图选择均匀版，指明实际网络 39,489 个参数，展示损失和验证曲线。QASPER 的 MRR `0.54520 → 0.61116`，相对 `+12.10%`。随后给出真实 PDF 组合结果 `0.3086 → 0.3856`，指出同输入排序收益的区间跨零，当前默认仍是 V1 消融。 |

> How does BLEU prevent very short translations from receiving an artificially high score?

这是选定的成功案例。已归档的同候选浏览器运行中，困难 V2-B 将第 5 页包含 `multiplicative brevity penalty` 的证据由 Qwen 第 9 位排至第 1 位。最终分由实测余弦和残差给出。示例用于展示检索机制，整体表现见两套冻结评估。另一个真实 PDF 反例在冷启动验收中保留。 [原论文](https://aclanthology.org/P02-1040/) · [成功案例记录](artifacts/release/before/bleu-steps.json) · [冷启动反例](artifacts/release/after/cold-search-steps.json)

若机器没有预解析缓存，手动导入公开 BLEU PDF。对该文献选定解析档位后，等到 **Ready** 再开始现场计时。 [公开示例 PDF](https://aclanthology.org/P02-1040.pdf)
