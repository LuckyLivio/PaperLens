# PaperLens 4.0 准确率实验分支

本地研究工作台接收一篇或多篇英文 PDF，可用中文或英文提问。启用 2.6 本地增强后，展开 PaperRank 设置，在「问答策略」中选择版本。新建增强项目默认 40D，历史项目保留原策略。先核对每项结论的引文，再查看证据矩阵和原文坐标。对多篇综述尤其要检查是否漏答。

[浏览器操作与本机复现](docs/agent40-demo.md) · [算法、流程图与公式](docs/agent40-methods.md) · [真实评测与局限](docs/agent40-evaluation.md) · [开发接力](AGENT40_PROGRESS.md)

## 2.5 及历史版本资料

[English](README.en.md) · [单篇工作台说明](README-v1.md) · [架构与复试讲解](docs/AGENT21.md) · [浏览器演示](studio/README.md) · [跨领域实验](general_eval/RESULTS21.md) · [2.0 架构](docs/AGENT.md)

输入中文或英文研究问题，检索公开英文论文、导入 PDF 或复用单篇库的 MinerU 解析。增强模式用本机 gpt-oss-20b 综合带编号的原文证据，普通模式保留 Qwen3-1.7B。可点击引用核查原文页、表格单元或摘要。自动蕴涵检查、同列计算、原文定位分别显示。修订模型句会保留证据并重新核验。支持增删与替换文献、断点恢复和 Markdown、PDF、DOCX、CSV 导出。原有单篇问答、Precision/Hybrid、标注和模型实验室继续可用。

## 2.5 本地增强

运行 `.\start-strong.cmd` 后打开[研究工作台](http://127.0.0.1:8770/research/)。默认联合阅读英文全文候选，逐句复读并独立核验。可在同一工作台使用分篇合并、原句索引和同篇局部修订等实验策略。Trace 显示实际调用、用量与结束原因。对独立蕴涵高度支持而批次复读否决的句子，可手动单独复核，每次运行至多三条，额外成本单列。

**实测适合找证据和写待核草稿。** 在新封存的 34 篇论文、65 题上，2.4 与 2.5 按原标准答全 14 与 16 题，p=0.6875。综述 0→2/14，比较均 1/14，数值均 0/9，缺证拒答均 9/9。常驻推理试验均时 14.83→5.84 秒。独立 AI 匿名核查 27 题，两版均答全 5 题。目标覆盖 21→41/81，但整句支持由 31/35 降至 53/75。另三组真实浏览器任务均未答全。未达到可靠自动综述的目标，使用前请逐句核对原文。

[技术说明和启动](docs/AGENT25.md) · [数据许可](eval25/heldout/README.md) · [正式成绩与失败分析](eval25/RESULTS.md) · [复现](eval25/REPLAY.md) · [原始结果](artifacts/agent25/heldout.jsonl.gz) · [浏览器截图](studio/acceptance-25/first/REVIEW.md) · [附加单句复核](studio/acceptance-25/opinion/README.md)

## 2.4 基线与环境

在本机双击 [start-strong.cmd](start-strong.cmd) 并打开[研究工作台](http://127.0.0.1:8770/research/)。导入有文本层的英文论文，提出比较问题，运行后核对报告中的模型、耗时、出处和缺失项。新机器需先[配置原版环境](docs/AGENT-SETUP.md)，再运行 `.\scripts\strong.ps1 -Install`。增强模式在 RTX 5080 Laptop 上用 CUDA 运行一份本地 MXFP4 权重。服务只发布最终答案和引用，不显示模型思考过程。模型未就绪、写作失败或表格有专用处理时，检查实际执行路径。普通启动保持 2.3 的矩阵默认值。

[本地模型与复试讲解](docs/AGENT24.md) · [开发诊断](eval24/DEVELOPMENT.md) · [预登记](eval24/PROTOCOL.md) · [论文与授权](eval24/heldout/README.md) · [正式评测](eval24/RESULTS.md) · [浏览器核查](studio/acceptance-24/README.md)

**新 54 题对照**　2.3 完成 7/54，20B 增强完成 23/54。数值题从 1/9 增到 7/9，综述均为 1/12。独立匿名 AI 复核 18 题，语义答全由 2 题增到 7 题，双侧 p=0.0625。未做人工评判。模型、证据量与推理预算同时变化，自动整题分不能视为真实准确率。[原始输出](artifacts/agent24/heldout.jsonl.gz) · [对照图](artifacts/agent24/report/overview.png) · [逐题判定](artifacts/agent24/anonymous-decisions.jsonl)

## 旧版入口与历史结果

**2.3 的证据矩阵继续可用。** 先查看同一维度的跨论文对照，再打开单元格检查原句、页框、核验理由与缺失项。新增 PDF 后重新运行，Trace 会记录原有依据的复用。取消矩阵可切回 2.2，历史项目按原设置打开。

38 篇陌生论文的 60 道封存问题中，2.3 按自动规则完成 12 题，2.2 为 9 题，差异不显著。综述均为 0/12。匿名 AI 抽查中有据且切题的陈述增加，但模型改写的带出处目标召回下降。适合用来定位和核对多篇证据，需要研究者复核整题是否答全。

[2.3 结果和失败分析](eval23/RESULTS.md) · [复试与复现](docs/AGENT23.md) · [开发集和模型对照](eval23/DEVELOPMENT.md) · [留出题与来源](eval23/heldout/README.md) · [浏览器验收](studio/acceptance-23/README.md) · [原始输出](artifacts/agent23/heldout.jsonl.gz)

系统先从多篇原文选取独立证据，再分别改写并核对。改写不能通过时会明确显示原句或待补证。检查报告时请同时看来源、原句、实验条件和核验原因。新版本仍可能漏掉关键事实。勾选分项综述可切回 2.1 的分项写作，关闭综合写作可使用 2.0 摘录模式。

[2.2 正式结果与失败分析](eval22/RESULTS.md) · [复现与技术说明](docs/AGENT22.md) · [开发诊断及 8B 对照](eval22/DEVELOPMENT.md) · [独立论文和许可](eval22/heldout/README.md) · [浏览器验收及失败记录](studio/acceptance-22/README.md)

## 在已配置的 Windows 工作区启动

双击 [start-agent.cmd](start-agent.cmd)，或在 PowerShell 7 运行以下命令，保留启动终端。服务和数据库只监听本机。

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

- **2.3 现场操作**　使用[已登记的 ICML 2025 论文和问题](studio/acceptance-23/README.md)，在矩阵中点选同一行的不同来源，回看 PDF 原文。再补传一篇，查看更新前后的依据和版本，打开导出的 Markdown、PDF、DOCX 或 CSV。
- **2.1 多篇演示**　选择 [三篇视觉控制论文](studio/README.md)，开启综合写作与分项综述。检查机器人控制中任务指定、奖励和多视角输入的差别，尤其关注训练和部署条件。[真实截图](studio/acceptance-21/verdicts.png)
- **2.1 补证演示**　[手机推理与质量比较](docs/AGENT21.md)展示本地资料缺证后，如何经授权找到新论文、对齐同列数据和复用背景。
- **2.0 离线演示**　输入 “Compare dense passage retrieval and late interaction for passage ranking.”，选择 .local/agent-demos 中的 DPR.pdf 和 ColBERTv2.pdf，检查方法与实验结果，切换至数据图表，查看 DPR 第 12 页的 Top-20。再追加 RAG.pdf，更新研究，在 Trace 核对重排和复用数量。[来源和下载方法](docs/agent-literature.md)
- **联网演示**　选择公开来源，输入 “dense passage retrieval”。仅主动开启时把检索式和公开标识符发给文献源。请勿在联网检索主题中填写私密信息。全文不可用时会标注摘要或元数据。
- **可选模型规划**　勾选后用本地 Qwen3-1.7B 拆解任务，生成结构化查询。默认采用确定性拆解。证据排序默认使用离线 Qwen3-Embedding 与训练好的 PaperRank V2-B。新项目默认生成简短英文综合，关掉综合写作可恢复 2.0 摘录模式。分项综述和自适应补证均为可选实验。中文问题建议启用本地规划。模型可能漏掉限定条件或混淆归属，需回原文复核。
- **回退**　单独运行 .\start.ps1 和 .\stop.ps1，旧入口使用 8765 和原资料库。联合服务的单篇库独立保存在 .local/research/reader。升级起点是 feature/answer-first-evidence 的 0084605，可直接切回该分支。2.0 参考提交为 7b8ea6b。旧代码请在独立检出目录运行，并保留当前数据库备份。

[第二轮浏览器证据矩阵截图](studio/acceptance-23/second/added-matrix.png) · [PDF 高亮截图](studio/acceptance-23/second/added-pdf-wang25cb.png) · [增量与全量原始对照](artifacts/agent23/project-increment.json)

在三组论文的四轮浏览器任务中，17 条引用均能定位，包含三条复用。严格核对后只完整覆盖 13 项预登记事实中的 3 项。界面中的核验状态只针对具体陈述，不能保证已回答整个问题。

## 复现与边界

[安装和验收命令](docs/AGENT-SETUP.md) 包含 PostgreSQL 18、pgvector、独立运行环境、Compose 数据库选项、GPU 和复跑步骤。训练权重、向量、模型、PDF、数据库和凭据均未上传或提交，单独检出 Git 不含这些资产。

| 评测 | 实测 | 适用范围 |
|---|---|---|
| [2.3 新留出](artifacts/agent23/report/report.md) | 2.2 为 9/60，2.3 为 12/60，其中有据 10/52，缺证 2/8 | 13 个主题，p=0.453。仅模型带出处召回 30.13% → 27.08% |
| [2.3 匿名 AI 复核](artifacts/agent23/semantic-audit.json) | 13 题中获原文支持的陈述 40/47 → 59/62，支持且切题 24/47 → 46/62 | 12 道综述、1 道比较，未经人工验证 |
| [2.3 历史回归](eval23/RESULTS.md) | 73 题 12 → 17，60 题 17 → 13 | 两组变化均未达显著，不能当作独立新题 |
| [2.2 独立留出](artifacts/agent22/heldout/report.md) | 2.1 完整 7/73，单次 10/73，2.2 默认 12/73，补检 11/73 | 48 篇、16 主题。整题差异未确认，配对 p=0.267，综述 0/16 |
| [2.2 既有 60 题回归](artifacts/agent22/regression/report.md) | 12/60 到 17/60，生成内容有出处目标宏召回 12.33% 到 36% | 已知题，不算新留出 |
| [2.2 摘要专家要求复核](eval22/SCHOLAR22_RESULTS.md) | 只计模型归纳 4/22，含摘录 6/22 | 五题均未全部达标，AI 复核 |
| [2.2 增量](artifacts/agent22/increment.md) | 加回与热全量证据 12/12 一致，完整归纳 10/12 一致 | 12 道开发题，8,990 对 14,465 token |
| [2.1 跨领域](artifacts/agent21/test/report.md) | 原排序摘录 3/60，单次 RAG 11/60，固定 11/60，完整 12/60 | 45 篇、565 段。自动条件完成，含 10 道缺证题。完整与固定 p=1 |
| [2.1 增量](artifacts/agent21/test/incremental.csv) | 10/10 文本、状态和引文一致，8,348 → 6,863 token | 加回来源，10 组仅 3 组节约生成 |
| [2.1 分项写作复核](artifacts/agent21/review-challenge.json) | 带出处召回 29.63% → 45.37%，完整完成均为 1/12 | 新增 9 篇隔离论文，累计 token 为 4.28 倍 |
| [2.1 专家标准试点](general_eval/PILOT.md) | 仅合格生成句 1/22，含摘录 6/22 | 5 题，独立 AI 核查，无人工或官方评分 |
| [2.1 停服恢复](artifacts/agent21/recovery.json) | 写作执行一次，408 个唯一索引块 | 主动停服，另一进程续跑核验 |
| [2.0 QASPER 复跑](artifacts/agent/qasper.json) | MRR 0.54520 → 0.61116，Recall@5 0.54807 → 0.61496 | 1,113 题，冻结向量上的同篇段落排序 |
| [2.0 跨论文留出](agent_eval/RESULTS.md) | 固定流程 45/50，完整流程 46/50，双侧 p=1.000 | 两篇指定摘要中的目标数值与引用，未证明显著提升 |
| [2.0 增量更新](artifacts/agent_eval/test.json) | 50/50 一致，排序调用 104 → 53 | 两篇摘要，生成 token 均为零，计时不含解析与联网 |
| [2.0 服务重启](artifacts/agent/recovery.json) | 两个进程，同一任务完成，161 个不同索引块 | 正常停服，节点边界恢复 |

[2.1 验收](artifacts/agent21/acceptance.json)与[2.0 记录](artifacts/agent/acceptance.json)分别保存。自动化试验包含 AI 抽查，缺少独立人工评分。自适应重检保留为可选实验。系统只面向英文论文的文本证据，图表只在来源与数据结构满足要求时生成。扫描件请使用单篇 MinerU。综合写作仅在本机进行。引文可定位不保证推断正确，尤其不能凭自动支持率判断开放问答质量。
