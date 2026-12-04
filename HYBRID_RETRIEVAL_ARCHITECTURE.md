# PaperRank Hybrid 的检索与定位

工作台的 **PaperRank Hybrid · Answer-aware** 先从一篇论文中找出可能的证据，再把问题和每个候选段落一起交给本地交叉编码器。开源对照 **BM25 + Qwen · Answer-aware control** 使用同一批原始段落和相同计算预算。两者均保留既有证据段落的原文与位置。

```mermaid
flowchart LR
    P[已有 MinerU 段落和原文框] --> D[既有重建层：按来源保留段落 ID]
    D --> L[BM25 全文档排名]
    D --> E[冻结 Qwen 对问题和段落分别编码]
    E --> Q[对照：余弦排名]
    E --> V[PaperRank：训练所得均匀 V2-B 残差排名]
    L --> F[RRF 合并一个词法排名与一个语义排名]
    V --> F
    Q --> F
    F --> K[按唯一段落 ID 取前 K 个]
    K --> J[Qwen3-Reranker：问题与单段联合编码]
    J --> R[按 yes−no logit 差排序]
    R --> H[原页与原始来源框 / 证据导出]
```

## 同预算的召回

| 环节 | PaperRank Hybrid | 开源对照 |
|---|---|---|
| 输入 | 重建正文，无附加上下文 | 相同 |
| 词法排序 | 现有 BM25 | 相同 |
| 语义排序 | 冻结的均匀 V2-B，39,489 个训练得到的参数，权重 `selected_random_only.pt` | 冻结 Qwen3-Embedding-0.6B 的问题／段落余弦 |
| 融合 | 两个完整排名的等权 RRF | 相同 |
| 联合排序 | 同一冻结的 0.6B 检查点、指令、长度和预算 | 相同 |

每个 ID 在每条排名上仅有一票，名次从 1 开始。融合分为 `1/(60+r_BM25) + 1/(60+r_semantic)`，并列按段落 ID 排序，保留前 `min(K, 文档候选数)`。联合排序只返回这批段落。两个分支出现相同候选池时，仍按各自真实融合次序分批打分。末级按联合分数降序，平分时保留融合次序。UI 的五条展示上限在联合打分后应用。两条管线及无交叉编码的消融共用同一实现。[实现](paperlens/ranking/hybrid.py)

## 离线联合编码

官方版本 `Qwen/Qwen3-Reranker-0.6B@e61197ed45024b0ed8a2d74b80b4d909f1255473` 采用 Apache 2.0 许可证。下载的 9 个资源合计 1,207,485,750 字节，safetensors 权重 SHA-256 为 `27cd75a405b9c1b46b59abfd88aaa209e6fed2a1972cde9b70e7659537c5e65b`。安装器校验指定版本 HF 元数据，支持 Qwen 官方 ModelScope 同摘要的权重。服务从本地读取并校验推理资产。[官方模型卡](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) · [官方代码](https://github.com/QwenLM/Qwen3-Embedding) · [逐文件清单](artifacts/v4/reranker_source.json)

输入使用官方 system 前缀、三个字段 `<Instruct>`、`<Query>`、`<Document>` 和 assistant 后缀。为前后缀预留长度后对正文截断，总长最多 1,024 token，左填充并传 attention mask。RTX 5080 Laptop GPU 使用 BF16、SDPA，批量 8，无梯度。只需末位置 logits，通过 `logit(yes) − logit(no)` 排序；该差值与官方对这两个 logits 做 softmax 的排序方向相同。未做答案正确率校准。工作台同时显示词法、语义、融合和最终名次，以及真实的联合分数。[实现](paperlens/ranking/cross_encoder.py) · [与官方全 logits 的独立复核](artifacts/v4/reranker_parity.json)

两个候选预算和两种任务指令按 40 道已有开发题比较。两条交叉编码管线共同选定 K=30 和要求检索直接作答证据的科学论文指令。工作台在 Model details 中显示实际使用的指令、配置和版本。最终分数直接使用交叉编码器输出。自主 V2-B 位于候选召回环节，独立贡献由与开源对照的配对比较检验。[实验协议](benchmarks/v4/protocol.md) · [开发集选择](artifacts/v4/selection.json)

## 缓存与故障处理

本地向量缓存沿用冻结编码器已有的角色、文本、指令、revision、最大长度、池化、精度标识。工作台查询结果缓存按文档及解析内容 SHA、候选 ID／文本／章节／顺序 SHA、查询、展示条数及实际运行配置隔离。配置包括解析与重建 profile、重建源码摘要、embedding 权重与 tokenizer、设备和命名空间。联合管线另含 RRF 常数、K、开发选择 SHA、实际指令，以及交叉编码器各推理文件、模板、长度、精度、设备和批大小。PaperRank 分支还核对均匀 V2-B 的权重与配置。

同一服务进程延迟加载模型，沿用现有计算队列串行执行重任务。文件缺失、权重不符或显存不足会在请求中报告，用户可以选择已有检索方法。每条结果通过原段落 ID 关联真实来源，复用既有 PDF 坐标、高亮、跨页、JSON 和 Markdown 导出链路。[后端](paperlens/app.py) · [复验用例](tests/test_hybrid.py)
