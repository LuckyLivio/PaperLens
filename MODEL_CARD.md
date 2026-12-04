# PaperRank 模型卡

## v1.0.0 运行选项

| 工作台选项 | 权重 / 架构 | 用途 |
|---|---|---|
| V1 消融 `ablated` | `artifacts/model/ablated.pt`，193 参数 | 稳定默认，只用余弦和 BM25 两项输入。 |
| V1 完整 `paperrank` | `artifacts/model/paperrank.pt`，257 参数 | 保留的六维对照。 |
| Qwen `qwen` | `Qwen3-Embedding-0.6B` 冻结编码，1,024 维 | 余弦基线。 |
| V2-B 均匀 `paperrank-v2-uniform` | `selected_random_only.pt`，39,489 可训练参数 | Phase 07 均匀负采样验证确认臂。 |
| V2-B 困难 `paperrank-v2` | `b_alpha8.pt`，39,489 可训练参数 | Phase 07 预注册困难混合主臂。 |
| V2-B PDF `paperrank-v2-pdf` | 复用均匀检查点，39,489 参数，冻结重建配置 | Phase 08 端到端实验选项。 |

V2-B 对 q/p 使用共享 1024→32 线性投影，使用两个投影间逐元素乘积及绝对差，连接 7 个标量特征。71→64→32→1 的 MLP 生成残差，`s = cosine + 0.08 × tanh(MLP)`。以最终排序分做成对 softplus 损失和 AdamW 优化。权重按 SHA-256 严格读取，推理按 `eval` 执行。Qwen 冻结，训练 GPU 与工作台在 CPU 上执行的浅层排序保持模型、输入特征和排序公式一致。 [结构与训练](PAPERRANK_V2_ARCHITECTURE.md) · [实测参数](artifacts/release/laboratory_weight_audit.json)

Qwen 团队于 2025-06-05 公布 Qwen3 Embedding 系列，0.6B 权重为 Apache 2.0。文档解析使用 MinerU 4.3.0（PyPI 2026-12-01）。Standard 使用 ONNX 小模型组及 MinerU2.5-Pro-2605-1.2B 的指定 GGUF 转换权重。原始 VLM 权重仓创建于 2026-05-20，声明 Apache 2.0。项目保留模型来源与固定 revision。 [Qwen 官方发布](https://qwenlm.github.io/blog/qwen3-embedding/) · [MinerU 4.3.0](https://pypi.org/project/mineru/4.3.0/) · [实际解析模型及许可](docs/PARSER.md)

Phase 07 结构化独立留出中，均匀 V2-B MRR 由 `0.54520` 提高至 `0.61116`。Phase 08 同重建候选的增益 `+0.06291`，95% 聚类配对区间 `[−0.01448, 0.14396]`。PDF 部署因此维持稳定默认。检索中的分数是相关性排序分，原文相关性应由读者复核。 [QASPER](EVALUATION_V2.md) · [真实 PDF](EVALUATION_PDF_V3.md)

## V1 训练记录

| 项目 | 说明 |
|---|---|
| 任务 | 相同英文论文内部的段落证据检索 |
| 自主训练头 | 6→16→8→1，两层 ReLU，257 个可训练参数 |
| 结构消融 | 仅保留问题段落余弦和 BM25 的 2→16→8→1 头，193 个参数 |
| 输出 | 实值排序分，按降序排名 |
| 冻结语义模型 | Qwen/Qwen3-Embedding-0.6B，Apache-2.0 |
| 编码设备 | RTX 5080 Laptop GPU，PyTorch 2.8.0+cu128，默认 BF16；训练头运行在 CPU |
| 训练目标 | 正负段落共享评分头，最小化 mean(softplus(s_neg − s_pos)) |
| 优化 | AdamW，随机种子 17，学习率 0.001，权重衰减 0.0001，batch 128，最多 20 epoch，验证 MRR 耐心值 4 |
| 数据 | Ai2 QASPER v0.3，CC BY 4.0，正式子集按论文固定为 120／40／60 篇 |

固定 Qwen revision 为 `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`，模型仓于 2025 年 6 月创建。问题使用官方检索指令，段落与章节标题使用原文本。左填充，截断至 512 token，取最后一个有效 token 并做 L2 归一化。特征顺序与缺失处理见 [实验协议](benchmarks/protocol.md)。

## 适用范围

用于英文论文的文本段落候选排序，用户可回到 PDF 复核出处。QASPER 集中于计算机科学论文。文档结构来自解析结果，扫描质量、栏顺序、章节识别和公式表格识别均可能影响检索。问题覆盖限于同篇文献中已解析的文本，无答案问题和纯图表证据未进入离线测试。QASPER 标注可能遗漏相关段落。更多实测结果见 [实验复现](EVALUATION.md)。

来源 [官方 Qwen 模型卡](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) · [Ai2 QASPER](https://huggingface.co/datasets/allenai/qasper)

## 本机产物

`artifacts/model/paperrank.pt` 是完整训练头。模型包、训练配置与特征定义由 `artifacts/model/model.json` 绑定。完整训练头 SHA-256 为 `5b53eeca2dc1a75f1964c93c3a134b598c1252b2898ad112b1d40d58240eec67`。应用加载时会验证训练包中的权重哈希。模型选择及测试结果见 [实验与复现](EVALUATION.md)。
