# PaperRank 模型卡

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
