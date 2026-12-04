# Phase 11 · 上下文感知证据组装

在 Depth Anything V2 输入 **What are the three stages in the training pipeline?**，精准检索现在把第 6 页 §5.1 的引导句和三个步骤作为一条证据排在首位。点击结果高亮四个独立区域。新留出集上的首条完整命中仍为 2/9，因此组装作为可选实验功能交付，默认方法继续使用 `ablated`。[修改前](artifacts/v5/browser/depth-q3-before.png) · [修改后](artifacts/v5/browser/depth-q3-after.png)

## 故障与修复

1. **三个项目原先在哪里？** MinerU 把带圆点的三项识别成三个普通正文块。引导句与三项在原始 83 个候选和重建后的 82 个候选中分别存在。旧 Hybrid 首位只对引导句打分，发送给前端的坐标也只有一个。对照原始中间 JSON、结构化输出、Markdown 和原 PDF，可逐块确认这一过程。[逐块诊断](EVIDENCE_COMPLETENESS_DIAGNOSIS.md)
2. **还有哪些遗漏？** 对照其他公开论文的归档发现了嵌套列表、独立公式和公式说明、图表说明、旧适配器未取出的算法正文。新模块从保存的源结构恢复文本和子框，标题用于归属及阻断跨节合并。Depth 本身没有独立显示公式的解析块。[类型与实例](EVIDENCE_COMPLETENESS_DIAGNOSIS.md)
3. **如何恢复？** 按原始阅读顺序，用章节、类型、项目符号、缩进、垂直间距和跨页位置来判断关系。正文只吸收有结构依据的列表或公式上下文。每个来源有独立页码与坐标；超长单元按 512 个编码 token 分段，读者可展开整组，附加原文有独立的定位入口。[组装规则](CONTEXT_ASSEMBLY_ARCHITECTURE.md)
4. **完整文本在哪里打分？** 在预设的 6 道开发题上，召回前组装的 MRR 为 0.43056，重排前组装为 0.45833。部署采用后者。BM25 和真实训练的 V2-B 先排序，按来源锚点扩展并去重，最多 30 个单元送入本地 Qwen3-Reranker。输入长度检查包含问题、指令和完整证据。Q3 的首位联合评分从 5.1875 变为 5.9375，包含三个项目的新输入为 92 个 token。分数是 yes/no logit 差。[冻结选择](artifacts/v5/selection.json) · [实际响应](artifacts/v5/browser/depth-q3-after.json)

## 证据完整性、原有排名及延迟

| 数据与口径 | 旧 Hybrid → 组装 Hybrid 首条完整 | Top-3 有一条完整证据 | MRR@30 | 检索核心 P50 |
|---|---:|---:|---:|---:|
| Depth 5 道已知题，源文要点匹配 | 2/5 → 3/5 | 2/5 → 3/5 | 0.6222 → 0.7222 | 317 → 321 ms |
| 历史 10 篇、39 题，公开证据框匹配 | 13/39 → 13/39 | 14/39 → 14/39 | 0.5872 → 0.6233 | 368 → 374 ms |
| 新留出 3 篇、9 题，公开证据框匹配 | 2/9 → 2/9 | 2/9 → 2/9 | 0.3457 → 0.3679 | 352 → 398 ms |

MRR 沿用固定显示预算 3,072 token 内首次累计匹配到标注证据的倒数排名。完整命中要求单条结果覆盖全部必要项。旧 39 题的旧模型逐题 Top-30 顺序和 MRR 均复现；组装后 3 题 MRR 上升，36 题不变。新留出集的 MRR 差为 +0.02222，按论文聚类的 95% 区间为 [0, 0.06667]。表中计时已载入模型和向量，跳过查询结果缓存。[逐题记录](artifacts/v5/per_question.csv) · [指标与置信区间](EVALUATION_V5.md)

5. **读者得到的证据更完整了吗？** Q3 首条从 0/3 到 3/3；Q1 关于最高损失 10% 区域、Q4 关于训练图像数量，首条仍完整。Q2 首条仍描述仅用合成图像引起的泛化失败，未列全两个原因；Q5 的 DA-2K 规模和标注类型仍分散。在新集上对四种方法 Top-3 去重后，按预先写好的要点对 45 段文本盲读。旧、新 Hybrid 的首条可读要点覆盖率为 38.89% 和 44.44%，单条完整答案率相同。此次阅读复核由助手完成，正式人类标注来自公开数据集。[盲读判据](benchmarks/v5/answer_rubric.json) · [逐段判定](artifacts/v5/blind_review.json)
6. **排序和使用成本有何变化？** 新集的暖查询 P95 从 418 ms 增至 432 ms。正式服务最终重启后，Q3 首次请求耗时 8.31 秒；同问题缓存命中 2.43 ms。关闭组装后得到旧结果，4 个高亮恢复为原来的单框。冷启动样本仅一次。新集同样组装的开源混合对照 MRR 为 0.3657，BM25 为 0.3843。BM25 直接检索所有完整单元，B 路径只扩展有召回锚点的单元。[重启实测](artifacts/v5/restart_smoke.json) · [四种系统对照](EVALUATION_V5.md)
7. **本轮的自主工作是什么？** 交付了来源可追溯的结构组装、两种接入位置及开发集选择、同一单元去重、长度保护、多区域和长证据阅读、带要点与原文坐标的评估。冻结的 V2-B 继续参与精准检索的语义召回。新集上更换成开源语义召回的成绩接近，本轮没有证据将修复归为 PaperRank 网络的独立增益。
8. **还有哪些错误？** 新集 23 条来源关联中按哈希抽核 20 条，观察到 0 条错误合并。此分母只包含已经建立的连接。Depth 附录 C.2 首项丢失圆点，仍被漏合；跨不相邻段落的答案、模糊数学下标也可能遗漏。超长表格若只有一个表体框，两段文字会指向同一个实际表框。独立样本只有三篇，尚不足以推广到所有论文。[连接核查](artifacts/v5/join_review.json) · [长表定位](artifacts/v5/browser/depth-linked-table.json)

## 本地使用及验收

阅读 Q3 的旧第 2 条时，已有一段等价的流程概括。其第三步因 OCR 合词与登记文本差一个匹配词对，在冻结指标下只记 2/3。本次修复把第 5.1 节完整原文直接送到首位，减少了读者在候选间寻找答案的操作。

打开 [本地工作台](http://127.0.0.1:8765/)，在 Depth Anything V2 的 **Evidence** 中选择 **Precision**，勾选 **Assemble linked evidence**，输入 Q3 后点 **Search**。点击第一条可高亮四块；展开 **Original PDF fragments** 可逐块定位。**Quick** 用 BM25；**Advanced analysis** 可切换历史模型、看真实分数及召回轨迹。JSON 和 Markdown 导出保留来源。

在实际 HEAD `9977e35` 上建立 `feature/context-aware-evidence`。核对 V1、V2、Qwen Embedding、Reranker 权重及原始文件；发布标签仍指向 `ae5fe28`。原 PDF GET 返回 200 和完整 47,749,421 字节，Range 返回 206。所有推理在本地完成。[完整性核验](artifacts/v5/integrity.json)

执行 `./test.ps1`，排名与应用环境 65 项、解析环境 5 项、前端 6 项单测通过，生产构建通过。71/71 项既有浏览器验收通过，另实测 Q3 四框位置、逐框定位、两种证据导出和长表分段跳转。隔离库冷导入真实公开 PDF，以本地 MinerU Basic CPU 在 36.089 秒内完成 11 页解析，重启复用缓存；模拟原生 PDF 端点连续 204 时，阅读器同样可翻页缩放。正式用户库沿用已有解析。[全量测试日志](artifacts/v5/test-run.log) · [浏览器验收记录](artifacts/v5/browser/acceptance.json)

以下命令可在新目录保存当前工作台的截图。模型评估的复核或重放命令见[评估报告](EVALUATION_V5.md)。

```powershell
$env:PAPERLENS_CONTEXT_E2E_OUT = Join-Path $PWD '.local\phase11-browser-repeat'
node frontend/tests/context-evidence.e2e.mjs after
```
