# PaperRank V2 评估与复现

## 实验设计

在同一论文内比较全部段落，降序按分数排序，同分按段落 ID 升序。主统计为逐题平均的 MRR 与 Recall@1／3／5／10。Recall 的分母是该题全部可靠对齐的文本证据。全部方法收到相同问题、段落和标签。

原测试的 60 篇论文（196 道题）保留为 V1 历史对照，整篇排除。新留出接受官方测试划分中其余所有合格论文。V2 的主选择使用扩大后的验证集，次要确认由已预设的均匀负采样对照触发，并在准备留出向量之前锁定。两套模型及其固定随机种子在同一次统一评估中比较。锁定之后只运行评估与软件验证。[主实验协议](benchmarks/v2/protocol.md) · [补充确认](benchmarks/v2/confirmation.md) · [诊断](DIAGNOSIS_V2.md)

## 复现

沿用 Phase 00–06 的项目隔离环境、本地 Qwen 权重与 V1 权重。下列 PowerShell 命令在项目根目录运行，独立的输出目录保留本次正式结果。SQLite 缓存可以跨轮复用，模型修订号与编码配置包含在缓存键中。

```powershell
$python = '.\.venv-rank\Scripts\python.exe'
$out = '.local\v2-reproduction'
$env:PAPERLENS_CACHE = 'E:\PaperLensCache'
$env:MPLCONFIGDIR = 'E:\PaperLensCache\matplotlib'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
& $python -m paperlens.rank_v2.data freeze --output $out --prepared $out
& $python -m paperlens.rank_v2.data prepare --output $out --prepared $out --splits train validation
& $python -m paperlens.rank_v2.diagnose --output $out --prepared $out --splits train validation --audit-tokenizer
& $python -m paperlens.rank_v2.experiment train --out $out --device cuda
& $python -m paperlens.rank_v2.confirmation plan --out $out
& $python -m paperlens.rank_v2.confirmation train --out $out --device cuda
& $python -m paperlens.rank_v2.data prepare --output $out --prepared $out --splits test --selection-lock "$out\confirmation_lock.json"
& $python -m paperlens.rank_v2.confirmation test --out $out
& $python -m paperlens.rank_v2.reporting --out $out
```

已有正式结果可直接用最后一条命令从逐题文件重算，无需重跑留出集。训练权重、原始向量与体积较大的逐题文件保存在本机；版本库保留源代码、锁、模型配置和汇总证据。

## 数据与采样

| 官方划分 | 原论文 | 合格论文 | 有效题目 | 不同候选段落 | 相关题段对 |
|---|---:|---:|---:|---:|---:|
| 训练 | 888 | 823 | 2,098 | 44,208 | 3,588 |
| 验证 | 281 | 276 | 888 | 13,145 | 1,779 |
| 新独立测试 | 416 | 348 | 1,113 | 16,885 | 2,797 |

保留全部合格训练与验证论文。新留出从 408 篇合格官方测试论文中排除 60 篇尝试过 V1 的历史论文。训练可用候选负例为 111,471 个不同题段对。困难混合与均匀控制均为 25,934 个不同三元组，以相同数量采样，且分别覆盖 17,821 与 22,559 个不同负题段对。困难混合包括 Qwen 7,176、BM25 7,176、同章节 4,412、随机 7,170；抽取答案片段或部分文本重叠的已采负例中有 125 个降权条目。负候选仅表示未标注或保护规则通过。训练已纳入论文中有 217 道全员无答案题，被单独统计。[冻结与划分](artifacts/v2/data_stats.json) · [困难采样](artifacts/v2/mining_hard.json) · [均匀采样](artifacts/v2/mining_random.json)

## 新独立留出结果

| 方法 | 验证 MRR | 留出 MRR | Recall@1 | Recall@3 | Recall@5 | Recall@10 | 纯排序均值 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 0.3434 | 0.3685 | 0.1209 | 0.2865 | 0.3944 | 0.5718 | 0.0077 |
| 原始 Qwen | 0.4791 | 0.5452 | 0.2255 | 0.4262 | 0.5481 | 0.7092 | 0.0073 |
| 固定等权融合 | 0.4492 | 0.4756 | 0.1836 | 0.3816 | 0.5009 | 0.6843 | 0.0114 |
| V1 完整 | 0.4382 | 0.4952 | 0.2003 | 0.3810 | 0.4882 | 0.6696 | 0.0313 |
| V1 消融 | 0.4693 | 0.5182 | 0.2113 | 0.3909 | 0.5110 | 0.6632 | 0.0304 |
| V2-A 标量残差 | 0.4297 | 0.4999 | 0.1909 | 0.3837 | 0.4879 | 0.6397 | 0.1348 |
| V2-A 加结构 | 0.4620 | 0.5138 | 0.1991 | 0.4058 | 0.5214 | 0.6828 | 0.1161 |
| V2-B 困难混合，主模型 | 0.5089 | 0.5659 | 0.2448 | 0.4485 | 0.5679 | 0.7256 | 0.3262 |
| V2-B 均匀采样，次要确认 | 0.5436 | 0.6112 | 0.2768 | 0.5084 | 0.6150 | 0.7605 | 0.3140 |

主模型与均匀确认均为种子 17 的 39,489 个可训练参数，保留原始 Qwen 余弦及最多 ±0.08 分的修正，采用原语义编码配置。权重分别由验证第 5 和第 1 轮选出。留出的共享 Qwen 向量准备耗时 94.98 秒（含 603 次命中、20,423 次未命中，CUDA），特征批量准备与 CPU 排序是后续不同环节。上表纯排序均值用已准备特征测量，包含方法打分和排序。均匀版约 0.314 ms/题，Qwen 的余弦排序约 0.007 ms/题，绝对增加约 0.307 ms。工作台端到端延迟另外测量。小数差距见 [留出指标](artifacts/v2/test_metrics.json) · [验证指标](artifacts/v2/validation_metrics.json) · [验证曲线](artifacts/v2/training_curves.png) · [对照图](artifacts/v2/holdout_comparison.png)。

## 增益、不确定性及稳定性

| 相较原始 Qwen | 绝对 MRR 差 | 相对差 | 逐问题配对 95% CI | 论文聚类配对 95% CI |
|---|---:|---:|---|---|
| V2-B 困难混合 | +0.02073 | +3.80% | [−0.00066, +0.04200] | [−0.00159, +0.04316] |
| V2-B 均匀采样 | +0.06596 | +12.10% | [+0.04890, +0.08348] | [+0.04924, +0.08336] |

两种配对 bootstrap 各使用 10,000 次采样，区间为百分位区间；主要比较未进行多重比较修正。困难主模型的点估计达到实质性阈值，区间覆盖 0。均匀模型的正向区间整体超过 +0.02，验证和留出中 Recall@1 与 @5 均增加。三个困难混合种子的留出 MRR 分别为 0.56592、0.55707、0.56404，均值 0.56235，样本标准差 0.00466。均匀种子为 0.61116、0.61204、0.60724，均值 0.61015，样本标准差 0.00255；主报告一直使用种子 17。[配对区间](artifacts/v2/bootstrap.json) · [统计图](artifacts/v2/confidence_intervals.png) · [逐题复算](artifacts/v2/predictions_audit.json)

## 消融解释

| 受控差异（加入时减去移除时） | 验证 MRR 差 | 留出 MRR 差 |
|---|---:|---:|
| 困难混合 V2-B 使用 823 篇而非原 120 篇 | +0.01343 | +0.00959 |
| 困难混合与均匀负采样，同数据同预算 | −0.03478 | −0.04524 |
| 困难混合 V2-B 加入 Qwen 残差跳连 | +0.03002 | +0.03808 |
| 困难混合 V2-B 加入细粒度投影交互 | +0.09381 | +0.07211 |
| V2-A 加入三项结构特征 | +0.03226 | +0.01399 |

扩大训练范围附带每轮更多优化样本，且本次仅在困难混合臂量化。消融效应不相加，也未独立证明均匀版的每个组件效应。交互对照固定宽度、alpha 和其他训练设置，交互模块本身增加了参数。词汇与结构头的个别改进并未使 V2-A 超过 Qwen。困难采样可能过于集中于语义相似或未标证据，使模型学习到过强修正；V1 负样本审计、采样重叠和本次对照支持继续检验此假设，现有标注不足以逐一验证负例真值。[消融图](artifacts/v2/ablation.png) · [消融数据](artifacts/v2/ablation_effects.json)

## 真实 PDF 回归与延迟

BLEU（MinerU Standard）和 ROUGE（MinerU Basic）共 7 道事先写出目标证据块的问题。使用哈希匹配的真实解析缓存、同一候选池及原文页。不与 QASPER 合并，也不用于模型选择。首条相关段落未进入接口前 30 时记零。

| 方法 | MRR@30 | Recall@1 | Recall@5 | Recall@10 |
|---|---:|---:|---:|---:|
| 原始 Qwen | 0.51237 | 0.25000 | 0.39286 | 0.65476 |
| V1 完整版 | 0.42526 | 0.17857 | 0.46429 | 0.54762 |
| V1 消融版 | 0.31236 | 0.03571 | 0.25000 | 0.71429 |
| V2-B 困难混合 | 0.57160 | 0.22619 | 0.44048 | 0.52381 |
| V2-B 均匀 | 0.48545 | 0.25000 | 0.32143 | 0.51190 |

困难版将 BLEU 简短译文惩罚题的正证据从第 9 位提前到第 1 位，余弦 0.68588，修正 +0.06247，原文第 5 页；另一个剪裁精度问题从第 17 位提前到第 2 位。ROUGE 的三个题则分别从 4、1、6 退到 11、3、13 位。均匀版在该组中的 MRR@30 较低。运行顺序与冷暖缓存会影响 API 端到端用时，本次日常端口同一真实问题中的两个 V2 API 用时分别为 1260.92 ms 和 5.81 ms（包含各自遇到的加载与已有缓存条件）。受控的纯排序耗时对比见上表。

[真实题目与预先确定的证据](benchmarks/pdf_regression_v2.json) · [PDF 逐题结果](artifacts/v2/pdf/summary.json) · [运行时用时](artifacts/v2/production_check.json) · [浏览器操作和导出](artifacts/v2/browser/resume-upload/steps.json) · [复验脚本](scripts/v2_pdf_acceptance.ps1)
