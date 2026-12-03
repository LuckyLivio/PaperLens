# 实验与复现

## 数据与协议

使用 Ai2 官方 QASPER v0.3 归档。在各官方划分中按论文选取固定种子 17 的 120 篇训练论文、40 篇验证论文、60 篇测试论文。冻结后的合格问题为 325、109、196 道。候选为同文献全部非空段落，按题汇总已对齐的人工文本证据。多标注者证据去重后合并。纯图片、纯表格、无答案及无法可靠对齐的问题单独记录。详细口径见 [冻结协议](benchmarks/protocol.md) 和 [实际统计](artifacts/data_stats.json)。

每题等权。Hit@k 观察前 k 项是否至少有一条正确证据，Recall@k 计算前 k 项找回的该题全部证据比例，MRR 取第一条正确证据名次的倒数。并列分数按 paragraph_id 升序处理。

## 复现命令

使用独立且空的输出目录保存复现结果，已有正式结果和锁文件保留。运行环境和模型下载见 [README](README.md)。

```powershell
$python = '.\.venv-rank\Scripts\python.exe'
$data = 'E:\PaperLensCache\qasper'
$revision = '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3'
$qwen = "E:\PaperLensCache\models\Qwen3-Embedding-0.6B-$revision"
$out = '.local\reproduce'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
& $python -m paperlens.ranking.experiment prepare --data $data --out $out
& $python -m paperlens.ranking.experiment train --data $data --out $out --embedding-dir $qwen --revision $revision --device cuda --cache-file E:\PaperLensCache\rank-vectors.sqlite3
& $python -m paperlens.ranking.experiment verify --out $out
& $python -m paperlens.ranking.experiment test --data $data --out $out --embedding-dir $qwen --device cuda --cache-file E:\PaperLensCache\rank-vectors.sqlite3
& $python -m paperlens.ranking.reporting --out $out
```

逐题预测与模型协议一并留档，可直接复算，不需要再次打开正式测试集。

## 冻结测试结果

正式比较于北京时间 2026 年 12 月 4 日 00:26 完成，60 篇、196 题、3,030 个不同候选段落、9,601 个题段候选对，包含 421 个相关题段对。

| 方法 | Hit@1 | Hit@5 | Recall@1 | Recall@5 | MRR | nDCG@5 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.1531 | 0.5816 | 0.0983 | 0.4151 | 0.3478 | 0.3006 |
| 冻结 Qwen 余弦 | 0.2959 | 0.7551 | 0.1840 | 0.5635 | 0.4988 | 0.4397 |
| 固定等权融合 | 0.2653 | 0.6990 | 0.1635 | 0.5176 | 0.4597 | 0.4020 |
| 语义／词法消融头 | 0.3316 | 0.7296 | 0.1883 | 0.5084 | 0.4994 | 0.4098 |
| 完整 PaperRank | 0.2551 | 0.6173 | 0.1691 | 0.4374 | 0.4095 | 0.3522 |

完整头相对 BM25 的 MRR 高 0.0617，相对结构消融头低 0.0899。本次保留测试未支持四个文档结构特征带来排序增益。Qwen 余弦取得最高 Hit@5、Recall@5 和 nDCG@5。验证集在正式测试前选定结构消融头作为应用默认，完整头和各基线均可单独选择。

在论文 1803.08419 的模型比较指标题上，完整头将两条人工证据排在第 2 和第 28，固定融合排在第 1 和第 4。该题揭示完整头可能漏掉较远章节中的相关证据。含义只限于本次单次冻结实验。要进一步归因，需要在训练和验证上做特征级消融。

完整头训练 20 个 epoch，平均 pairwise 损失从 0.689879 降至 0.465600。第 19 epoch 获得最佳验证 MRR 0.474139。消融头在第 5 epoch 获得最佳验证 MRR 0.503137，于第 9 epoch 结束。两个模型使用相同 4,544 条三元组。独立进程重载后，两组固定输入的评分完全一致。

纯排序阶段的平均耗时为 BM25 0.0095 ms、Qwen 余弦 0.0081 ms、固定融合 0.0166 ms、消融头 0.0570 ms、完整头 0.0539 ms。此阶段输入已计算。正式测试端到端构造特征为 271.40 秒，期间本机同时运行论文解析。记录的模型加载调用为 10.77 秒，未命中缓存的前向编码为 18.49 秒，缓存查询累计 0.022 秒。计时定义和缓存计数见实际指标文件。

- [训练损失与验证曲线](artifacts/training_curves.png)
- [测试对比图](artifacts/test_comparison.png)
- [正式指标](artifacts/metrics.json) · [逐题预测](artifacts/test_predictions.jsonl) · [逐题复算](artifacts/prediction_audit.json)
- [失败案例](artifacts/error_cases.jsonl) · [冻结锁](artifacts/experiment_lock.json) · [权重重载证据](artifacts/checkpoint_reload.json)
