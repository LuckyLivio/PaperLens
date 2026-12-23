# PaperLens Agent 2.3 工作区

新版默认启用证据矩阵。按方法、条件、结果或限制查看各篇原文，单格的结论可点回证据卡和 PDF。无证据的单元格保持空缺。关闭矩阵即可沿用 2.2。[真实浏览器任务](acceptance-23/README.md)列出输入论文、问题、操作和失败记录。

[本地研究首页](http://127.0.0.1:8770/research/) · [单篇工作台](http://127.0.0.1:8770/) · [模型实验室](http://127.0.0.1:8770/#lab)

这是与原版 React 界面共用 FastAPI 服务的独立 Vue 3、TypeScript 和 ECharts 工作区。原版仍可按原命令独立启动。新版需在仓库根目录启动联合服务，见[项目说明](../README.md)。

## 构建与测试

在仓库根目录运行。需要 Node.js、npm、本机 Chrome。PDF 字体、ICC、CMap 复用原工作台构建产物。后端和两个前端在同一来源提供服务。前端开发服务器默认反代本机 8770 上的 API。

```powershell
Push-Location studio
npm.cmd ci --registry=https://registry.npmjs.org --no-audit --no-fund
npm.cmd run build
Pop-Location
```

按照[文献工具说明](../docs/agent-literature.md)准备本地公开输入。验收程序比对 [SHA-256 清单](tests/sources.json)，不修改论文。启动联合服务后执行以下命令。需要网络时，公开查询通过后端请求官方文献源。省略 `PAPERLENS_LIVE` 则跳过该项。每次将创建新的测试项目，并保留已运行的真实对象。

```powershell
Push-Location studio
$env:PAPERLENS_E2E_URL = 'http://127.0.0.1:8770'
$env:PAPERLENS_E2E_RUN = Get-Date -Format 'yyyyMMdd-HHmmss'
$env:PAPERLENS_LIVE = '1'
$env:PAPERLENS_E2E_MODEL = '1'
npm.cmd run test:e2e -- research.spec.ts
if ($LASTEXITCODE -eq 0) { node tests/summary.mjs }
Pop-Location
```

默认在 Chrome 以 1500 × 950 视口串行执行，使用 PaperRank 和确定性规划。设置 PAPERLENS_E2E_MODEL=1 后，第二项研究还会实际调用本地模型进行规划并检查 token 用量。可用进程变量 `PAPERLENS_BROWSER=msedge` 改用 Edge，或用 `PAPERLENS_E2E_RANKER=bm25` 改用 BM25 做本地测试。每次验收在 `.local/agent-browser/<PAPERLENS_E2E_RUN>/` 保存实际 API 快照、浏览器截图及下载文件。这个目录包含引文与运行标识，不应整体提交或分享。

## 2.2 综合写作兼容与浏览器验收

新建项目默认启用综合写作及逐事实核验，自适应检索默认关闭。在 PaperRank 设置菜单中取消「2.2 逐事实核验」即可继续使用 2.1 路径。2.1 分项综述和 2.2 逐事实核验互斥，选择一项会关闭另一项。关闭综合写作也会清空分项综述与逐事实核验，重新打开后可手动选择。历史项目缺少 `quality` 字段时保持原模式。

三组新论文、问题、核对标准、复现命令与许可见[独立浏览器验收说明](acceptance-22/README.md)。原有 2.1 综合测试显式关闭新模式，2.0 的摘录测试关闭综合写作。下列旧版本日志反映当时构建的结果。

## 2.1 综合研究与验收

新项目默认开启综合写作，规划、联网检索和自适应检索分别控制。关闭综合写作可使用原有逐篇摘录流程。2.0 旧项目缺少写作字段时保持关闭。未开联网时自适应检索仅在项目内扩大候选范围。

1. 输入「在 iPhone 14 上 EdgeSAM 与 MobileSAM 哪个更快，速度更快是否必然更准？」导入 SAM 与 MobileSAM，开启自适应检索，保持离线。检查未解决的问题和 Trace 的补证记录。
2. 在同一项目启用联网，只选择 arXiv，点击**更新研究**。核对 Trace 中的请求、缓存、全文获取和后续核验。若未获取全文，可切回离线并手动导入 EdgeSAM，重新运行。手动补充的结果单独记录。
3. 点击综合结论的方括号编号，右侧查看文献、页码、表格和标注。点击数值或图表下的**原表**，橙色框标出该值，蓝色框标出行名和列标题。原文定位、自动核验状态和语义支持分分别展示。高分依然需要复核实验条件。
4. 检查图谱和研究记忆。另开项目导入三篇论文，再在新浏览器会话移除含关键表格的论文，重新运行，检查当前结论和历史版本。自动化仅在测试新建的项目上移除材料。
5. 使用两篇新的公开论文，离线提问 `How do BLEURT and COMET use pretraining and human judgments to evaluate machine translation?`。核查引文是否真正回答了预训练与人工评分的作用。

在仓库根目录准备[五份固定输入](tests/synthesis-sources.json)。三个预印本用于本机研究，勿直接分发 PDF、原文截图和含原文的导出。翻译评价组采用 [Sellam 等的 BLEURT](https://aclanthology.org/2020.acl-main.704/) 与 [Rei 等的 COMET](https://aclanthology.org/2020.emnlp-main.213/)。两篇按 [ACL 的许可说明](https://aclanthology.org/faq/copyright/)使用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。工作台对公开原文提取、整理、重新排版，截图保留实际输出。

```powershell
.\.venv-agent\Scripts\python.exe -m scripts.agent_table_demos
Push-Location studio
node tests/fetch-translation.mjs
$env:PAPERLENS_E2E_RUN = Get-Date -Format 'yyyyMMdd-HHmmss'
$env:PAPERLENS_E2E_SYNTHESIS = '1'
$env:PAPERLENS_LIVE = '1'
# 本机仍保有 2.0 验收快照和原数据库时可选
$env:PAPERLENS_E2E_LEGACY = 'verification'
# 本机仍保有上轮综合写作项目时可选，仅用于只读界面检查
$env:PAPERLENS_E2E_VIEW = 'v21-verify'
npm.cmd run test:e2e -- compat.spec.ts synthesis.spec.ts
Pop-Location
if ($LASTEXITCODE -eq 0) { .\.venv-agent\Scripts\python.exe studio/tests/audit.py }
```

验收需先启动本地服务及模型。全新部署请省略两个历史项目变量，对应检查将跳过。导出审计读取 PDF、DOCX、Markdown 中的运行、综合结论和引文 ID，核对 CSV 中的证据集合、引文映射和核验状态。在 `.local/agent-browser/<PAPERLENS_E2E_RUN>/` 生成 `audit.json`，与原始文件一起保留。本测试衡量软件流程与出处一致性，回答质量需单独评判。

### 2.1 Chrome 最终验收（2026-12-23）

[终端日志](acceptance-21/playwright.log)记录 6 项检查连续通过，共 40.4 秒。覆盖默认选项、2.0 原数据库兼容性、已保存综合项目的只读检查、定向补证、翻译评价和独立跨会话删除。新运行均使用 PaperRank、确定性规划、综合写作和自适应检索。[审计摘要](acceptance-21/summary.json)包含运行 ID、项目 ID、每轮开销、核验状态、输入与产物 SHA-256。原始文件保留于 `.local/agent-browser/v21-final/`，可直接查看以下各组截图。

| 操作 | 浏览器耗时 | 生成模型总 tokens | 实测结果 |
| --- | ---: | ---: | --- |
| 两篇离线，再启用 arXiv | 22.5 秒 | 219 + 356 | 先报告缺证，再定向查询 EdgeSAM，命中 1 次检索缓存，新增 1 份全文，校验为 v3。3 条表格复算通过，2 条模型归纳未通过。 |
| 翻译评价，两篇离线 | 4.8 秒 | 490 | 1 条模型归纳通过，另有 2 条原文摘录。 |
| 三篇离线，跨会话移除关键论文 | 10.6 秒 | 575 + 0 | 删除后相关引文和图表失效。再运行时执行 1 次扩检，复用已有文本，重新提示缺证，历史版本可查。 |

- `before.png` 与 `retrieved.png` 对照显示缺证与补证。两张性能图和相应表格见 `speed-chart.png`、`quality-chart.png`、`speed-cell.png`、`quality-cell.png`。已逐项对照 [EdgeSAM v3 的表 1、2、3](https://arxiv.org/pdf/2312.06660v3#page=7)。速度较高时，COCO 中心点提示的结果较低，SA-1K 框提示的结果较高，须保留具体评测条件。
- [翻译评价报告](acceptance-21/translation.png)与[图谱](acceptance-21/translation-graph.png)分开标出模型归纳和引文核对。该轮综合句涉及 BLEURT 的合成样本预训练及 COMET 的跨语言预训练，省略了 COMET 的人工评分类型。自动语义支持分为 0.99357，未校准为概率。
- `detached.png`、`rechecked.png`、`previous-version.png` 记录更新和回看。移除后的零新增 tokens 表示复用既有文本。两次运行的文献数量不同，不能据此推断同条件下的节省比例。
- 两组报告分别保存为 `synthesis` 和 `translation` 的四种格式。审计核对 9 个和 6 个独立引文 ID，PDF 为 6 页和 5 页，CSV 有 91 和 41 条记录。现场演示样例经过多轮开发复核，不能当成盲测结果。

### 首轮复核发现的问题

[首轮终端记录](acceptance-21/first.log)与[审计明细](acceptance-21/first.json)保留了两项工作流的初次结果，标签为 `v21-first`。首轮尚未加入移除与跨会话专项。手机组联网更新命中一次 MCP 检索缓存，取到一份全文。对照 [Zhou 等的 EdgeSAM v3](https://arxiv.org/abs/2312.06660v3) 第 7 页表 1 和第 8 页表 3，iPhone 14 上分别为 38.7 和 4.9 FPS，COCO 中心点提示下分别为 48.0 和 50.9 mIoU。模型综合句的多组数值与表格相符，但语义模型给出潜在冲突。三条单独的计算结论通过了对应原表核对。原始截图保存为 `speed-cell.png`、`quality-cell.png`。

[翻译评价组首轮截图](acceptance-21/first-translation.png)中，自动核验通过了三条陈述。实际对照 [BLEURT 第 7 页](https://aclanthology.org/2020.acl-main.704.pdf#page=7)，三分之一 WebNLG 数据描述另一项数据到文本任务中的基线，没有支撑机器翻译评价中的预训练要求。首条语义支持分 0.97857 仍发生误判，不能用作正确率。[COMET 第 1 页](https://aclanthology.org/2020.emnlp-main.213.pdf#page=1)说明了跨语言预训练与多类人工判断的训练方式，首轮回答侧重基准比较，未充分解释机制。

中间轮 `v21-verify` 的[终端记录](acceptance-21/development.log)和[审计明细](acceptance-21/development.json)也已保留。这一轮翻译组的模型归纳因省略不确定性被标为证据不足。另有 4 条原文摘录，其中包含一条偏题的 WebNLG 基线描述。最终界面将原文核对与模型归纳的统计分开。

复查界面时中间轮目录的两张附加截图 `*-review.png` 被新截图替换，原摘要中这两个截图的哈希仅指上次复查。各轮正式截图、研究快照及导出均保留。只读复查脚本现已改为向独立运行目录写入。

### 可选分项综述

[桌面](acceptance-21/review-1500.png)和[手机](acceptance-21/review-390.png)均可开启**分项综述**，新项目默认关闭。此开关依赖综合写作，关闭综合写作时自动清空。根据问题和证据选择可对比的维度，分项归纳与核验会使用额外 tokens。报告内 Paper A、B 等字母随每条结论的引用顺序重新编号，可点击对应文献或证据。

专项使用开发题 `dev-05`，离线运行 PaperRank 和综合写作，关闭模型规划、自适应检索。三篇输入为 [Jiang 等的 VIMA](https://proceedings.mlr.press/v202/jiang23b.html)、[Ma 等的 LIV](https://proceedings.mlr.press/v202/ma23b.html) 和 [Seo 等的多视角世界模型](https://proceedings.mlr.press/v202/seo23a.html)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 提取并高亮原文。完整署名见[来源清单](../general_eval/SOURCES.md)。用官方 PDF 填充 `artifacts/general_eval/cache/` 中的 `jiang23b.pdf`、`ma23b.pdf`、`seo23a.pdf`，测试会比对[开发数据的 SHA-256](../general_eval/dev_papers.jsonl)。这里只使用该题的三篇 PDF，不能与留出全库评测直接比较。

[初次检查](acceptance-21/review-first.log)跑通，耗时 25.8 秒，[结果](acceptance-21/review-first.json)包含 6 条模型归纳和 6 条摘录。模型归纳中只有 3 条通过自动核验，主要发现对照有重复，1 条原文在断行处截断。界面补充了字母与文献的对应关系，[只读复查](acceptance-21/review-letters.log)核对了 11 处映射，[截图](acceptance-21/review-first.png)保留了未通过核验的综合句。

过滤不完整摘录后，[最终 Chrome 检查](acceptance-21/review.log)用时 19.2 秒，运行记录 2,206 tokens。[复跑结果](acceptance-21/review.json)保留了 3 条原文摘录，6 条模型归纳仍只有 3 条通过核验。[分项截图](acceptance-21/review.png)中，方法对照混淆了训练阶段的辅助摄像头与部署时的单摄像头，系统标为证据不足。主要发现对照仍有重复。[字母映射复查](acceptance-21/review-final-letters.log)逐一点击核对了 11 处来源，4 种导出共核对 14 个引文 ID。原始文件见 `.local/agent-browser/v21-facet-final/`。

```powershell
Push-Location studio
$env:PAPERLENS_E2E_RUN = Get-Date -Format 'yyyyMMdd-HHmmss'
$env:PAPERLENS_E2E_SYNTHESIS = '1'
$env:PAPERLENS_E2E_REVIEW = '1'
npm.cmd run test:e2e -- synthesis.spec.ts -g 'facet review on three'
Pop-Location
if ($LASTEXITCODE -eq 0) { .\.venv-agent\Scripts\python.exe studio/tests/audit.py }
```

### 修订综合结论

任务完成后，在模型归纳下选择**人工修订**。修改一条英文陈述，最多 650 字符，保存后按既有引用重新核验。当前报告会把人工修订单列，原始运行版本仍在研究记忆中。同表对照、原文摘录、表格复算和历史快照均只读。未经保存的修改仅保留在当前编辑框中，切换页面前请先保存。

以下专项新建独立项目，使用前述 BLEURT 和 COMET。程序选取当前引文中的一句话作为修订输入，只检验版本、核验与导出操作，未进行人工学术标注。

[修订日志](acceptance-21/revision.log)记录 1 项通过，耗时 16.1 秒。修订后版本从 v1 升至 v2，保留 3 个引用，Trace 记录重新核验用时 98.06 毫秒。刷新后保留修订标识，研究记忆可查看原运行版本。[离线审计](acceptance-21/revision.json)确认四种导出均带修订标识。原始文件见 `.local/agent-browser/v21-revision/`。

```powershell
Push-Location studio
$env:PAPERLENS_E2E_RUN = Get-Date -Format 'yyyyMMdd-HHmmss'
$env:PAPERLENS_E2E_SYNTHESIS = '1'
$env:PAPERLENS_E2E_REVISION = '1'
npm.cmd run test:e2e -- synthesis.spec.ts -g 'human revision'
Pop-Location
if ($LASTEXITCODE -eq 0) { .\.venv-agent\Scripts\python.exe studio/tests/audit.py }
```

### 复用 MinerU 解析

在[新建研究页](acceptance-21/reader-home.png)或现有项目的**补充 PDF**旁选择**从单篇库添加**。仅列出本机已解析的 MinerU 文献，支持按名称或 SHA-256 前缀筛选。首页选择后仍可取消，点击**开始研究**才会导入；已有项目中点击**添加**即完成导入，手动点击**更新研究**才会重新检索。正文[引用卡](acceptance-21/reader-citation.png)标出 MinerU，并保留原文块 ID 与 PDF 页框。

本机[双入口日志](acceptance-21/reader-home.log)记录 CPU 模式 2 项通过，耗时 6.5 秒。已验证首页创建时仅提交创建项目、加入单篇库文献与运行三次请求，无重复上传，并检查 390 像素视口。已有项目组核对了 7 个 MinerU 正文块 ID、PDF 原件哈希和第 1 页高亮框。页面及 Markdown 均显示 Agent 2.1。原始截图在 `.local/agent-browser/v21-reader-home/`。测试前请在单篇工作台完成 [DPR](https://aclanthology.org/2020.emnlp-main.550/) 的 MinerU 解析，需与 [SHA-256 清单](tests/sources.json)一致。本机该文献共 13 页，由 MinerU 4.3.0 解析。此项仅验证复用，不计入重新解析的耗时。

```powershell
Push-Location studio
$env:PAPERLENS_E2E_READER = '1'
$env:PAPERLENS_E2E_RUN = Get-Date -Format 'yyyyMMdd-HHmmss'
npm.cmd run test:e2e -- reader.spec.ts
Pop-Location
```

### 浏览器故障注入与仅摘要文献

[本机 Chrome 日志](acceptance-21/network.log)记录独立的 CPU 检查，关闭模型规划、综合写作与自适应检索，只用 BM25 和 arXiv。测试新建公开问题 `dense passage retrieval`，检索命中 1 次缓存，4 篇中有 2 篇仅摘要。逐篇点击引用后核对摘要、官方链接和文献卡，均未出现 PDF 操作。运行记录为 0 tokens。

读取历史版本时，Playwright 仅令当前浏览器会话离线，观察到 `ERR_INTERNET_DISCONNECTED`。恢复联网后点击同一按钮，真实接口返回 HTTP 200 和同一运行的 4 个章节。未替换响应或改动系统网络。此项仅覆盖浏览器到本地服务的连接，外部文献源故障需另测。[中文提示复测](acceptance-21/offline.log)通过，耗时 5.1 秒。现场留档位于 `.local/agent-browser/v21-offline/`，含 `citation.png`、`abstract.png`、`offline-injected.png` 和 `recovered.png`。

```powershell
Push-Location studio
$env:PAPERLENS_E2E_NETWORK = '1'
$env:PAPERLENS_E2E_RUN = Get-Date -Format 'yyyyMMdd-HHmmss'
npm.cmd run test:e2e -- network.spec.ts
Pop-Location
```

## 2.0 逐篇摘录与增量研究演示

以下示例请关闭**综合写作**以复现原版流程。

1. 在研究首页输入 `Compare dense passage retrieval and late interaction for passage ranking.`，导入 DPR.pdf 与 ColBERTv2.pdf。保持本地模式并开始。左侧展示实际任务规划、节点和预算。点击正文中方括号编号，在右侧核对出处，再点击 **定位原文**。页面高亮对应 PDF 文本块，句级高亮可在右侧核对。切换 **文献比较**、**图表** 和 **证据图谱**。有依据的来源统计按不同证据计数，不能据此判断论文性能排名。
2. 新开项目，输入 `How do BERT and SciBERT pretrain language models for scientific text?`，导入 BERT.pdf 和 SciBERT.pdf。检查**编辑**和**保存并核验**，修改会触发后端检查。使用**重做本节**刷新一篇论文的章节。在**研究记忆**打开任务完成时的快照，查看引文及原证据。运行快照和后续手动修改分别保留。
3. 从历史项目回到第一项，补充 RAG.pdf。保持原问题和排序设置，选择**更新研究**。在 Trace 中查看实际重排及复用篇数，核对前两节版本。新的论文和原有论文会一起参与比较及冲突检查。需要强制重做时可勾选**全量重新生成**。
4. 另建项目，输入 `dense passage retrieval` 并开启联网，在**文献**查看元数据、摘要和已下载全文的区别。联网检索会向所选官方来源发送检索式，请使用公开问题。首轮缺证可以修改范围、补充本地材料，或在排序设置中开启实验性自适应检索。
5. 任务运行中可暂停，再刷新页面后选择**继续**。暂停需等当前节点结束。后台执行独立于浏览器，关闭标签页不会取消任务。完成后通过**导出**下载 Markdown、PDF、DOCX、CSV。

## 界面边界

- 只处理有公开许可或用户有权使用的论文。RAG 预印本仅供本地研究，勿重新分发。旧版 MinerU 和新版 PDF 内嵌文本入口不同。扫描件建议先在单篇工作台使用 MinerU。
- 没有可比、可追溯的数据时图表为空。引文支持状态来自后端规则，仍需人工判断问题相关性、实验条件和因果推论。报告使用 Vue 转义文本和固定图表类型，不执行论文里的 HTML、脚本或指令。
- 标签页刷新恢复已提交项目与运行状态。未保存的编辑框文本不会写入浏览器持久缓存。已完成任务的历史快照按运行 ID 读取，可从历史引用打开对应版本的 PDF 页面。
- 在不超过 1060 像素的视口，用项目栏左右分栏按钮展开计划和证据。桌面三栏适合现场演示。

## 2.0 Chrome 验收记录（2026-12-23）

[原始终端日志](acceptance/playwright.log)记录 6 项连续通过，用时 37.7 秒，单浏览器串行执行。运行标签为 `verification`，在 PowerShell 设置 `PAPERLENS_LIVE=1`、`PAPERLENS_E2E_MODEL=1`。[运行摘要](acceptance/summary.json)来自后端快照，包含项目、运行、节点、调用、token、各节版本、引用状态和文件摘要。原始快照、导出文件和更多截图保留于 `.local/agent-browser/verification/`。这些示例仅用于检查工作流，不能替代独立测试集。

- [检索报告](acceptance/report.png)初次为两篇、两节、4 条结论。追加 RAG 后为三篇、三节、6 条结论。旧两节保留原 ID、版本和结论 ID，Trace 记录重排 1 篇，复用 2 篇。该任务启用了 PaperRank，采用确定性规划。另测 390 像素窄屏点击引文。
- [研究图谱](acceptance/graph.png)显示第一节与相关表格、图表的关系。点击 [Top-20 图表](acceptance/table-chart.png)后的证据链接，已对照 [DPR 原文第 12 页表 5](acceptance/table-pdf.png)核实 Gold 78.1 和 Dist. Sup. 77.1。这是 DPR 论文在 Natural Questions 开发集上报告的数据，不能用作 PaperLens 评测成绩。
- [预训练问题](acceptance/pretraining.png)使用本地 Qwen3-1.7B 做规划，首轮 433 tokens。用受控否定词编辑第一条后识别为冲突，恢复原句后重新核验。重做第一节时复用规划，新增规划 tokens 为 0。第二节版本仍为 1。报告中的引文可以逐条回查，未穷尽论文预训练步骤。
- 公开检索触发了 MCP。此次查询命中 4 个缓存，检索阶段新增 HTTP 请求为 0，取回 2 篇全文、2 篇仅摘要。单独网络实测见[文献工具说明](../docs/agent-literature.md)。暂停、刷新、继续、取消由浏览器执行，进程终止和重启由[后端恢复测试](../artifacts/agent/recovery.json)独立执行。
- 初次巡检暴露了 Windows 下 PDF worker MIME 类型错误，以及后端 422 通用提示缺少文件要求两个问题。前者通过构建时改用 .js 扩展名解决，后者补充了文件限制和扫描件处理指引。早期失败日志保留在 `.local/agent-browser/trial.log`、`.local/agent-browser/acceptance.log`。最终文件测试覆盖错误恢复、重复文件、替换和移除。

截图中的论文作者及来源为 [Karpukhin 等，2020](https://aclanthology.org/2020.emnlp-main.550/)、[Santhanam 等，2022](https://aclanthology.org/2022.naacl-main.272/)、[Devlin 等，2019](https://aclanthology.org/N19-1423/) 和 [Beltagy 等，2019](https://aclanthology.org/D19-1371/)，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。工作台对公开原文进行了文本抽取、断行整理、定位高亮及图表重绘。截图未拼接或编辑。
