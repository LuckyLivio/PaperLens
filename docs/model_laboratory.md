# 本地模型实验室

前端通过同源 `GET /api/laboratory` 加载只读数据。后端 `paperlens.laboratory.laboratory_payload(root)` 读取固定的项目相对路径。页面不执行检索或重新训练。权重检查只加载经过 SHA-256 校验的本地检查点，在 CPU 进行严格的状态字典重载，并按命名张量列出形状与可训练参数。已有训练产物缺少权重时显示记录值和缺失状态。

| 返回字段 | 内容和出处 |
|---|---|
| `checkpoints` | 两个 V2-B 的本地文件、SHA-256、记录与实查参数数、验证状态和实查张量。来自 `artifacts/v2/models/`。 |
| `training` | 优化器、配置、负采样记录和六个保存的训练运行。每个 epoch 提供 loss、验证 MRR 和墙钟时间。总时长为已记录 epoch 的合计，含优化与验证。来源包括 `artifacts/v2/training/`、`training_config.json` 和均匀负采样统计。 |
| `qasper` | 按官方论文划分的样本计数、Phase 07 独立留出指标、问题与论文配对区间、种子结果和成对消融。 |
| `pdf` | Phase 08 真实 PDF 留出指标、逐论文聚类配对区间、旧结构化实验重叠、未映射题数、证据恢复和实际成败例。 |
| `application` | Phase 10 混合检索、相同预算开源组合与自主召回的成对差异，以及 Phase 11 小规模留出的完整证据命中与要点覆盖。来源为 `artifacts/v4/external_summary.json`、`artifacts/v5/new_summary.json` 和 `artifacts/v5/blind_summary.json`。 |
| `sources` | 上述证据的本地项目路径，用于人工复核。 |

统计指标使用冻结产物数值。结构化 QASPER 与真实 PDF 分开显示。$α$ 是有界残差的幅度，阶段 08 的重建和排名对照均沿用已有权重。实际阶段结果详见 [Phase 07](../PHASE07_REPORT.md) 和 [Phase 08](../PHASE08_REPORT.md)。

启动工作台后，在 `frontend` 目录运行 `node tests/laboratory.e2e.mjs` 可验证实际加载、切换训练种子、两种评估的范围说明、深色外观和返回阅读工作台。记录和截图写入 `artifacts/release/after/laboratory/`。复验时用 `PAPERLENS_LAB_TEST_ID` 指定新记录目录。
