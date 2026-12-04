# PaperLens Phase 07 验收报告

**均匀负采样的 PaperRank V2-B 在新的独立留出集上取得了具有实际意义的提升。** 1,113 道题的 MRR 从原始 Qwen 的 **0.54520** 升到 **0.61116**。绝对增益 **+0.06596**，相对 **+12.10%**，逐问题配对 95% 区间 **[+0.04890, +0.08348]**。三个种子的均值为 **0.61015**，样本标准差 **0.00255**。工作台仍使用 V1 的 `ablated` 默认值。

## 七项结论

1. **相比 Qwen 是否提升。** 均匀 V2-B 在验证集从 0.47907 提高到 0.54363，在新留出复现增益，Recall@1／5 从 0.2255／0.5481 提高到 0.2768／0.6150。预注册困难混合主模型的留出 MRR 是 0.56592，点估计正向。
2. **提升幅度与不确定性。** 均匀版为 +0.06596 MRR、+12.10%，论文聚类区间为 [+0.04924, +0.08336]。困难版为 +0.02073、+3.80%，逐问题区间 [−0.00066, +0.04200] 覆盖零。报告保留主比较，并将均匀版标为在见到验证结果后、打开留出前冻结的次要确认。
3. **提升来源。** 困难混合臂的留出消融显示，823 篇相对 120 篇为 +0.00959，保留原始余弦跳连为 +0.03808，加入共享投影交互为 +0.07211。同配置下改用均匀采样比困难混合高 +0.04524。各差异来自不同配对，会相互作用，不能相加；均匀版的训练数据量没有另做消融。
4. **独立泛化。** 新留出使用 348 篇此前未参与 V1 评估的官方测试论文，历史 60 篇全篇排除。数据和评价规则先冻结，主模型和确认模型锁定后才编码留出，之后统一评分一次。结论适用于本次 QASPER 英文论文证据检索。训练、验证、新留出分别为 823／276／348 篇，训练实际使用 25,934 条三元组。
5. **哪些改动无效。** V2-A 标量残差 MRR 为 0.49985，加结构后为 0.51384，均低于 Qwen。困难采样在此固定组配额下弱于均匀采样。更大的残差幅度 0.16 在验证上落后于 0.08。负对照、早停日志和旧实验均保留。
6. **是否替换默认。** 目前保留 `ablated`。真实 PDF 的 7 题回归中，原始 Qwen MRR@30 为 0.51237，困难版 0.57160，均匀版 0.48545。困难版让 BLEU 简短译文惩罚题从第 9 位变为第 1 位，但 ROUGE 三道题的首条相关证据名次均退步。算上候选已准备后的 CPU 排序，均匀版平均 0.314 ms/题，原始余弦排序为 0.007 ms/题。当前证据支持两个实验选项，以及在更广的真实 PDF 样本上继续核验默认值。
7. **答辩可宣称的自主贡献。** 实现可重载的 39,489 参数有界残差网络，在冻结 Qwen 上学习共享投影交互。完成了负样本保护、同预算对照、规模与架构消融、独立留出、种子重复和配对统计。可以具体报告均匀采样 V2-B 的独立 QASPER 增益。真实 PDF 的混合结果、困难采样局限及 Codex 辅助过程一并说明。

## 软件与保护验收

现有工作台提供 **PaperRank V2 (experimental)** 和 **PaperRank V2 (uniform, experimental)**。选择其中一个并检索，可切换 Qwen 基线与 V2 结果，对比原始余弦、残差、排名变化并点击原文。使用哈希匹配的真实 BLEU、ROUGE PDF 和 MinerU 解析结果，通过实际 API 与浏览器回归。23 项单测、前端构建、11 项浏览器操作通过，浏览器记录中无外部页面请求和控制台错误。当前 8765 服务已重启，完成正式配置的 BLEU 缓存恢复和 V2 查询。[真实 PDF 指标](artifacts/v2/pdf/summary.json) · [浏览器记录](artifacts/v2/browser/resume-upload/steps.json) · [原文高亮](artifacts/v2/browser/resume-upload/evidence.png) · [正常服务复验](artifacts/v2/production_check.json)

稳定提交 83159c0 保留在 `master`。本轮成果位于 `feature/paperrank-v2`。原始权重、数据清单与预测文件按哈希复核。本轮没有改动 MinerU 实现和默认排序配置。可在项目根运行 `.\test.ps1`，使用 `.\start.ps1`／`.\stop.ps1` 启停。[稳定产物清单](artifacts/v2/stable_inventory.json) · [交付审计](artifacts/v2/release_audit.json)

## 复现资料

- [诊断](DIAGNOSIS_V2.md) · [架构与网络图](PAPERRANK_V2_ARCHITECTURE.md) · [完整评估与复现命令](EVALUATION_V2.md)
- [数据清单](artifacts/v2/data_manifest.json) · [采样统计](artifacts/v2/mining_hard.json) · [困难版配置](artifacts/v2/models/selected.json) · [均匀版配置](artifacts/v2/models/challenger.json)
- [训练曲线](artifacts/v2/training_curves.png) · [留出对照图](artifacts/v2/holdout_comparison.png) · [消融图](artifacts/v2/ablation.png) · [配对区间](artifacts/v2/bootstrap.json)
- [留出逐题结果](artifacts/v2/test_predictions.jsonl) · [逐题复算](artifacts/v2/predictions_audit.json) · [困难版权重](artifacts/v2/models/b_alpha8.pt) · [均匀版权重](artifacts/v2/models/selected_random_only.pt)
