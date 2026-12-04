# PaperLens 本地课程定版

2026 年 12 月 4 日，PaperLens v1.0.0 本地定版。标签 `v1.0.0` 位于从 `ddba2fe` 创建的 `release/paperlens-final` 分支。原标签 `v1.0.0-rc.1`、既有训练权重、实验清单与早期评估均可追溯。[定版报告](PHASE12_REPORT.md)

## 阅读与复验

- **Quick** 走稳定的 V1 消融排序。**Precision** 使用 BM25、冻结 Qwen 表征、自主训练的均匀 V2-B 召回与本地 Qwen3-Reranker。阅读区显示已选方法与组装状态；结果详情可核对实际权重、任务指令和评分。
- 对首条证据质量要求较高时可选 **Precision**。本轮新留出 4 篇 16 题上，Precision 与 Quick 的 MRR@30 分别为 0.71778 和 0.46936；相同评估的查询 P50 分别约 381 ms 和 4.3 ms。默认仍保留 Quick，用户可以记住偏好的方法。[同题比较与计时口径](EVALUATION_FINAL.md)
- 检索一次返回最多 30 条真实评分证据，首屏显示 5 条。**Show more evidence** 每次再显示 5 条，直接定位和导出已显示原文，无需再次推理。
- **Advanced analysis** 保留独立 BM25、Qwen、多个 PaperRank 版本与开源混合对照。**Assemble linked evidence** 为单独选项，首次使用关闭，切换 Quick/Precision 时保留用户的显式选择。升级时清除旧版自动开启组装产生的偏好，保留主题、模型与阅读历史。
- 开启组装时可核对局部原始 PDF 文字层的项目符号，恢复解析块里缺失的列表起始标记。模型开发对照保留现有 answer-aware 指令，关闭答案类型加分。[证据和限制](EVALUATION_FINAL.md)
- **Model laboratory** 增加同篇正负采样统计、验证检查点口径、Phase 10 联合编码器与自主召回贡献的对照，以及 Phase 11 证据完整性盲核结果。实测权重计数、模型张量、训练日志和失败样本继续可查。
- 保留本地原文预览、缓存恢复、公式和实验表格、JSON/Markdown/CSV 导出、跨页多框及本人标注评估。[最终验收记录](artifacts/final/browser/acceptance.json)
- 查看 DA-2K 原始问题与两条拆分查询、历史分型及有限候选方案的数值，请阅读[质量审查](RETRIEVAL_QUALITY_AUDIT.md)及[最终评估](EVALUATION_FINAL.md)。

## 使用与边界

在 Windows 项目根目录运行 `.\start.ps1`，打开[本地工作台](http://127.0.0.1:8765/)。`.\test.ps1` 运行两种 Python 环境的测试、前端测试及构建；`.\stop.ps1` 关闭服务。首次推理会加载权重，已缓存解析、向量和相同查询可分别复用。

适用范围为同篇英文论文的原文证据检索。跨多个不相邻段落的必要事实、OCR 漏项及数学符号歧义仍会影响完整性。个人自采和现场课堂讲演尚待本人完成。[课程对照](COURSE_REQUIREMENTS.md) · [人工事项](MANUAL_TASKS.md) · [演示脚本](DEMO.md)
