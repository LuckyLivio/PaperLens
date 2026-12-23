# PaperLens Agent 2.0

[English](README.en.md) · [单篇工作台说明](README-v1.md) · [架构与复试讲解](docs/AGENT.md) · [浏览器演示](studio/README.md) · [完整实验](agent_eval/RESULTS.md)

输入英文问题，检索公开论文或导入本地 PDF。工作区按论文组织可编辑的证据报告，点击引文可回到 PDF 页和原文框，只有摘要时直接展示摘要。工作台支持增补、替换、移除文献，逐节重做、暂停、恢复和四种格式导出。原有单篇问答、Precision/Hybrid、标注和模型实验室继续可用。

## 在已配置的 Windows 工作区启动

在 PowerShell 7 运行，保留该终端。服务和数据库只监听本机。

~~~powershell
Set-Location D:\Projects\PaperLens
.\start-agent.ps1
~~~

打开[深度研究](http://127.0.0.1:8770/research/) 或 [单篇问答](http://127.0.0.1:8770/)。用第二个终端执行以下命令。

~~~powershell
Invoke-RestMethod http://127.0.0.1:8770/api/health
.\stop-agent.ps1
# 同时关闭项目专属数据库可改用 .\stop-agent.ps1 -StopDatabase
~~~

- **离线演示**　输入 “Compare dense passage retrieval and late interaction for passage ranking.”，选择 .local/agent-demos 中的 DPR.pdf 和 ColBERTv2.pdf，检查方法与实验结果，切换至数据图表，查看 DPR 第 12 页的 Top-20。再追加 RAG.pdf，更新研究，在 Trace 核对重排和复用数量。[来源和下载方法](docs/agent-literature.md)
- **联网演示**　选择公开来源，输入 “dense passage retrieval”。仅主动开启时把检索式和公开标识符发给文献源。请勿在联网检索主题中填写私密信息。全文不可用时会标注摘要或元数据。
- **可选模型规划**　勾选后用本地 Qwen3-1.7B 拆解任务，生成结构化查询。默认采用确定性拆解。证据排序默认使用离线 Qwen3-Embedding 与训练好的 PaperRank V2-B。正文以原句抽取为主，核验针对出处、原句、数值与基本相关性。仍需人工判断语义支持、实验条件和比较是否恰当。
- **回退**　单独运行 .\start.ps1 和 .\stop.ps1，旧入口使用 8765 和原资料库。联合服务的单篇库独立保存在 .local/research/reader。升级起点是 feature/answer-first-evidence 的 0084605，可直接切回该分支。

## 复现与边界

[安装和验收命令](docs/AGENT-SETUP.md) 包含 PostgreSQL 18、pgvector、独立运行环境、Compose 数据库选项、GPU 和复跑步骤。训练权重、向量、模型、PDF、数据库和凭据均未上传或提交，单独检出 Git 不含这些资产。

| 评测 | 本次实测 | 适用范围 |
|---|---|---|
| [QASPER 复跑](artifacts/agent/qasper.json) | MRR 0.54520 → 0.61116，Recall@5 0.54807 → 0.61496 | 1,113 题，冻结向量上的同篇段落排序 |
| [跨论文留出](agent_eval/RESULTS.md) | 固定流程 45/50，完整流程 46/50，双侧 p=1.000 | 两篇指定摘要中的目标数值与引用，未证明显著提升 |
| [增量更新](artifacts/agent_eval/test.json) | 50/50 一致，排序调用 104 → 53 | 两篇摘要，生成 token 均为零，计时不含解析与联网 |
| [服务重启](artifacts/agent/recovery.json) | 两个进程，同一任务完成，161 个不同索引块 | 正常停服，节点边界恢复 |

[测试记录](artifacts/agent/acceptance.json)覆盖旧版、研究服务、浏览器和两次进程启动。自动化试验包含 AI 抽查，缺少独立人工评分。自适应重检保留为可选实验。系统只面向英文论文的文本证据，图表只在来源与数据结构满足要求时生成。扫描件请使用单篇 MinerU。深度研究直接读取嵌入文本，不接受不存在的引文或未授权的全文下载。
