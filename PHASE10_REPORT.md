# Phase 10 · 真实问题的证据检索

Depth Anything V2 的原问题现在可以在工作台直接定位到第 6 页 §5.2。10 篇外部论文、39 道人工标注问题上，PaperRank Hybrid 相对原工作台默认方法把首条命中从 11 题提高到 20 题，MRR@30 从 0.4040 提高到 0.5872。同预算的开源组合也命中 20 题。两种联合排序均作为可选实验方法交付，当前默认仍为 V1 ablated。[工作台截图](artifacts/v4/browser/paperrank-hybrid.png) · [完整对照](EVALUATION_V4.md)

## 九个问题的实测答案

1. **旧系统为什么答非所问？** 第 7.4 节比较人工标签和伪标签，第 5.2 节才给出训练时如何处理噪声的操作。Qwen 对两段的余弦分别为 0.69404 和 0.54207；均匀 V2-B 给两者的修正分别为 −0.07992 和 −0.07702，几乎没有缩小两段分差。正确段 218 token，低于 512 上限；原框、缓存隔离、实际权重和训练／服务特征均已复核。[逐候选诊断](RETRIEVAL_FAILURE_DIAGNOSIS.md)
2. **正确段具体排第几？** 在同一句自然语言问题、同一批 82 个重建段落中，BM25 第 1，Qwen 第 19，V1 ablated 第 11，V1 完整版第 48，固定融合第 2，V2-B 均匀第 19，V2-B 困难第 22，PDF 适配第 19。单独的关键词重写实验有自己的记录。本例说明原问已经含有可用于定位的词法信息。[82 段的文本、坐标、特征、排名](artifacts/v4/depth/candidate_rankings.jsonl)
3. **新架构解决了这个案例吗？** 两种混合召回都把第 5.2 节列为第 6，交叉编码后都是第 1，yes−no logit 为 6.625；第 7.4 节干扰段均为第 2，logit 为 2.875。两条管线的 30 个候选 ID 集合在本例完全相同。浏览器实际高亮原块 `b0005-0012`，段落明确说明对每个伪标注样本忽略损失最大的 10% 区域。Depth 只作为开发故障回归。[浏览器响应及定位记录](artifacts/v4/browser/steps.json)
4. **其他论文上如何？** SciEGQA-Bench 外部测试为 10 篇、107 页、39 题，所有论文与项目此前的数据划分排重。相对原始 V1，Hybrid 的 MRR@30 差值为 **+0.18318**，按论文聚类的配对 95% CI 为 **[+0.09578, +0.27402]**；首次证据名次 18 题改善、17 持平、4 退步。此前观察过的 Phase 08 的 14 篇／62 题从 0.2664 到 0.4394，两篇 BLEU/ROUGE 的 7 题从 0.3124 到 0.8571。40 道开发题的 Hybrid 为 0.3050，低于均匀 V2-B 的 0.3859。三个历史集合与外部集分别计分。[逐题正负案例](artifacts/v4/success_failure_cases.json) · [独立统计复核](artifacts/v4/metric_audit.json)
5. **Reranker 本身贡献多少？** 保持外部集每题的 BM25 + PaperRank 候选集合不变，按 RRF 排序时 MRR 0.5339，加入交叉编码后 0.5872，配对差 **+0.05334 [0.00256, 0.10703]**。9 题改善、25 持平、5 退步。相同实验在开源分支的差为 +0.0288，区间跨零。总系统的 +0.18318 包含重建、召回和重排共同作用。[各消融及区间](artifacts/v4/external_summary.json)
6. **自主 PaperRank 有独立贡献吗？** 训练所得的 39,489 参数均匀 V2-B 确实产生了 PaperRank 分支的语义名次。两条分支使用相同 K=30、指令、长度、原始解析和联合模型。外部集的两条混合候选平均 Jaccard 为 0.9179。用 PaperRank 替换 Qwen 后，候选 Recall@30 从 0.7051 变为 0.6923，最终 MRR 仅从 0.58654 到 0.58719，差 **+0.00065 [0, 0.00161]**；37 题持平。历史 14 篇中相应差值为 −0.00776，区间跨零。当前实验不足以宣称自主头优于相同预算的开源组合。[候选集重叠](artifacts/v4/candidate_overlap.json)
7. **查询增加多少延迟？** 真实工作台检索代码、已有向量、模型已热且查询结果未缓存时，Hybrid 中位耗时 **389 ms**，默认 V1 为 **6 ms**，中位增加约 **383 ms**。P95 分别为 493 和 13 ms。回复到浏览器还涉及网络和绘制；该段计时测量服务内部的完整查询调用。详见下表。
8. **是否切换默认？** 保留 `ablated`。新方案在外部集及历史 14 篇上相对默认取得有实际意义的首条收益，适合主动选择用于自然语言证据检索。现有样本只有 10 篇新论文，7 道外部题在整篇重建候选中没有可恢复的金标。开发集上的强单路模型更好，开源对照在外部集的多证据全中也略高，首次加载及每条新问题耗时有明确成本。
9. **哪些问题仍未解决？** 58 个外部金标区域中，有 43 个可由全部重建候选累积恢复。19 道多证据题，Hybrid 在最终预算内全部找回 7 道，开源对照找回 8 道。首条命中只表示该段覆盖至少一个金标。跨页、多处证据及数学排版仍可能妨碍完整作答。该阶段测的是公开人工标注英文正文检索，学生个人自采量仍为零；基础模型的预训练语料重叠未知。[全候选覆盖上限](artifacts/v4/external_pool_coverage.json) · [原框抽查](artifacts/v4/external_mapping_audit.json)

## 工作台响应时间

在同机分别启动新进程，使用相同 10 篇开发论文的 40 道真实问题。每次请求展示 5 条；联合模型仍对 30 条候选打分。首题后 39 个不同问题用于热模型、查询结果缓存未命中的 P50/P95；每题立即重复一次，单列结果缓存命中。新论文冷启动对同一首题另用空向量库，包含对论文和新问题的实际编码。原有用户向量库全程保留。每种方法每种冷启动各测一次，冷启动数值只代表该次运行。

| 工作台方法 | 新进程、已有向量首题 | 新进程、空向量首题 | 热模型新问题 P50 / P95 | 重复问题 P50 / P95 |
|---|---:|---:|---:|---:|
| V1 ablated，原始段落 | 0.50 s | 6.81 s | 6 / 13 ms | 0.70 / 0.85 ms |
| BM25 + Qwen + Reranker | 6.59 s | 8.85 s | 368 / 491 ms | 1.56 / 1.95 ms |
| PaperRank Hybrid | 6.56 s | 8.85 s | 389 / 493 ms | 1.71 / 2.01 ms |

独立集离线评估的 PyTorch 进程峰值已分配显存为 2.57 GiB；工作台首篇从空向量库开始时，Hybrid 的该进程峰值为 2.32 GiB。平台为 RTX 5080 Laptop GPU，现有 PyTorch 2.8.0+cu128、Transformers 4.53.3。计时脚本首次试运行在 Windows 退出时遇到临时 SQLite 文件句柄尚未释放，改由父进程在计时子进程退出后清理临时库，再完整重测。表中全部数字来自完成的运行。[逐题服务计时与峰值](artifacts/v4/runtime_latency.json) · [官方打分核验](artifacts/v4/reranker_parity.json)

## 打开与复现

打开 [本地工作台](http://127.0.0.1:8765/)，在 Ranking method 选 **PaperRank Hybrid · Answer-aware** 或 **BM25 + Qwen · Answer-aware control**。输入原始问题，运行 Search 后点击证据可跳到原页，原词法名次、语义名次、融合名次、联合分和最终名次随结果展示。两条管线均使用冻结的段落重建策略，权重、指令、预算及实际运行配置可从 Model details 核对。[运行架构](HYBRID_RETRIEVAL_ARCHITECTURE.md)

首次安装的 0.6B 权重保存至 E 盘项目缓存。开发选择在新外部集和历史回归评分前写入冻结文件。36 份逐论文原始记录按原字节打包，覆盖开发、历史、BLEU/ROUGE 和外部集共 148 题，另有 Depth 故障回归记录。ZIP 和原始目录可分别复算，得到相同的 24 组论文聚类置信区间。未增加训练轮次或修改已有训练头。原始工作台、已有两次 PDF 预览热修复及 `v1.0.0-rc.1` 标签均可回退，核对发布清单中 342 项历史工件，所有摘要一致。[逐论文原始记录](artifacts/v4/paper_records.zip) · [冻结配置](artifacts/v4/selection.json) · [复现实验命令](EVALUATION_V4.md) · [保护校验](artifacts/v4/protection.json)

```powershell
.\.venv-rank\Scripts\python.exe -X utf8 -m scripts.audit_hybrid_metrics
.\.venv-rank\Scripts\python.exe -X utf8 -m scripts.profile_hybrid_serving --out .local/phase10-repeat-latency.json
.\test.ps1
.\start.ps1
node frontend/tests/hybrid.e2e.mjs
```

## 验收记录

| 实际检验 | 结果 |
|---|---|
| 排序环境测试、解析环境测试、前端单元测试 | 51 + 5 + 6 项通过，含真实权重官方评分一致性、融合去重、冻结配置及缓存隔离 |
| 前端生产构建 | TypeScript 与 Vite 均通过，保留已有依赖及体积提示 |
| 正式 8765 的 Depth 工作台 | 5/5，通过两模型的真实名次、联合分、原框高亮、缓存隔离和两种证据导出检查 |
| PDF 预览热修复回归 | 4/4，通过原文件 SHA、GET/Range、JSON 字节预览、真实页面渲染、翻页、缩放和解析框检查 |
| BLEU（Standard）与 ROUGE（Basic）工作台 | 各 13/13，通过缓存解析、检索、缩放旋转、定位、公式、表格及导出；ROUGE 的跨页来源与 BLEU 的数值图表均经过检查 |
| 历史资产与离线 | 342 项原资产摘要相同。四组浏览器记录均无非本机请求或控制台错误。正式服务健康，默认仍为 `ablated` |

三组功能回归复用了已归档的真实解析。新独立集另有 10 篇、107 页实际运行 MinerU Basic CPU 的解析记录。联合排序、语义排序和重建均使用本地输入及权重。[完整测试日志](artifacts/v4/test-run.log) · [Depth 预览](artifacts/v4/browser/regressions/depth-preview-steps.json) · [BLEU](artifacts/v4/browser/regressions/bleu-steps.json) · [ROUGE](artifacts/v4/browser/regressions/rouge-steps.json) · [10 篇新 PDF 解析清单](artifacts/v4/external_parse_index.json)
