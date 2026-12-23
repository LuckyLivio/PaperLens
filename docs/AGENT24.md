# PaperLens Agent 2.4 本地运行与复试讲解

## 运行

本机已配置的环境用 PowerShell 7。从仓库根目录运行以下命令。初次准备新机器时，先完成[原环境、数据库、解析器和模型安装](AGENT-SETUP.md)。

```powershell
# 可选安装，仅需运行一次。需联网、NVIDIA 驱动兼容 CUDA 13.5 以及足够磁盘空间
.\scripts\strong.ps1 -Install
# 空闲 GPU 上执行一次本地 JSON 和长输入自检
.\scripts\strong.ps1 -Probe
# 本地增强模式，也可双击 start-strong.cmd
.\scripts\strong.ps1 -Start
# 在另一个 PowerShell 窗口停止应用
.\stop-agent.ps1
```

打开[工作台](http://127.0.0.1:8770/research/)。普通入口保留 `start-agent.cmd`。增强开关只作用于研究写作，历史项目沿用先前设置。原始阅读、BM25、Precision、Hybrid、PaperRank 权重、MinerU 和模型实验室仍从[单篇入口](http://127.0.0.1:8770/)使用。环境变量 PAPERLENS_STRONG 的 on、off 可在当前进程启用默认选择或禁用增强。缺少模型时请先查看 /api/research/strong。安装文件均在本项目 .local/agent24 内，下载失败可以续传。不要在运行中的应用正在使用文件时替换后端。

## 如何向老师说明技术边界

1. 原 PaperLens 负责编码、混合检索、定位和阅读。自研 PaperRank 仍用原项目训练的特征排序器、已有数据切分与权重。[原始训练过程](../README-v1.md)与[2.0 证据检索复跑](../agent_eval/RESULTS.md)单独报告。MRR 测首个正确证据出现的位置，本轮没有重训 Qwen、PaperRank 或 GPT。
2. LangGraph 保留原八个阶段和 Postgres 节点级 checkpoint。基础路径仍由项目内 PaperRank、分项检索和句级重排给出候选。增强写作直接访问可定位的段落，突破 2.3 先选最多六句、逐句改写的限制。每次输入包含本次文献目录、问题和带代码的片段。模型输出只有逐行引用的答案与缺口，没有工具执行权限。每条引用必须绑定单个可用来源，歧义或无法解析的引文不进入正文。
3. 原文位置和语义支持分别核对。系统检查引文所属论文、原始片段、数值、单位、限制条件，再由独立 DeBERTa 做蕴涵筛查。短段保留完整上下文以覆盖后置限定。逐句复读来自同一个 20B 模型的第二次调用。若独立模型给出的蕴涵分数不足 0.65、矛盾分数低于 0.2，同时至少有三个实词且一半实词能在出处中定位，复读同意后可以通过，界面仍提示需核对。模型意见不能当成人工事实标签。包含分句、否定、归因和表格时仍需核查，自动判断不等同专家裁定。整段原文直接摘录单列。支持的陈述按模型写作顺序形成综合段落。矩阵只绑定本篇来源，冲突、缺证和未确认陈述单列。
4. 改变项目材料会触发重排和重验。保留同问题下未变论文中仍可定位的独立事实，排除带明显跨篇比较措辞的旧生成句。修订时把保留事实明确列入约束，重新核查并重建矩阵。新增证据可能对旧结论构成限制，词面依赖判断可能漏掉隐含依赖。该机制并不保证与全量写作语义等价。
5. 同表复算、设备条件不满足、缺少可读证据等情形可进入原专用路径。增强加载失败时展示实际回退和原因。浏览器断开不影响后台工作。正常停止在节点边界退出，已提交写作可从核验恢复。运行中的一次生成不支持逐 token 恢复。

## 模型和安全

[OpenAI 模型说明](https://openai.com/index/introducing-gpt-oss/)及[本地运行指南](https://developers.openai.com/cookbook/articles/gpt-oss/run-locally-ollama)给出了 Apache 2.0 权重、MXFP4 格式和 16 GB 内存的参考要求。实际运行使用 [ggml-org 转换文件](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/tree/41e8a94d15d62070b36cf4553a0250717ecf46b8)与 [llama.cpp Windows 版本 b13656](https://github.com/ggml-org/llama.cpp/releases/tag/b13656)。[下载器](../scripts/fetch_strong.py)锁定两份 CUDA 13.5 Windows x64 发布包和单一 GGUF 文件的长度和 SHA-256。参考 [NVIDIA Blackwell 兼容说明](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html)，以运行日志和长输入探针验证。本轮另评已有本地 Qwen3-8B NF4 和 1.7B BF16。没有下载 [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B) 或 [30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B-Thinking-2507)，稀疏激活量不能替代总权重驻留量。

应用在同一个设备锁内释放研究缓存，检查显存，按需生成子进程，使用随机本地端口和临时访问凭据。仅监听 IPv4 loopback，不接受自定义外部模型地址，推理不走系统 HTTP 代理，关闭 webui 和提示缓存。设备空闲显存低于 10500 MiB 时不尝试加载，运行时允许自动调整 GPU 层数并预留显存。退出时只关闭本次创建的推理进程。使用 GGUF 自带模板、实际 tokenizer、单序列上限 16384 token。工作台在上下文有余量时允许中等推理的写作请求最多输出 6144 token，包含推理和回答。触顶则丢弃未完成内容，低推理强度重试一次。重试和逐句复读各最多输出 2560 token。封存对照固定每次最多 2560，不启用产品重试。统计推理消耗，应用只接受已分离的最终通道。未完成输出和工具通道均不发布。测试保留公开论文的最终输出，私有文件只在本机处理。

## 从原文到报告

~~~mermaid
flowchart LR
  P[问题与计划] --> D[论文发现与本地 PDF]
  D --> R[PaperRank 与分项召回]
  R --> S[同篇补段与相邻上下文]
  S --> W[20B 带编号的初稿]
  W --> E[原引文逐句复读]
  E --> V[独立语义及数值归属核验]
  V --> A[监督节点]
  A --> M[矩阵 报告 引用和缺口]
  W -->|模型不可用| F[2.3 矩阵或摘录]
  F --> V
  M -->|增删资料| R
~~~

工作台中的论文编号按项目目录，模型提示中的序号按候选顺序。第二轮浏览器测试发现两者可能不一致。应用层现在对照这两个目录，模型句中的论文编号若无法同时指向实际出处则标记待核实。用户手动修订时使用可见目录。原文已实际包含的 P 编号也可能是实验对象，不能只凭编号断定归因。该检查不会自动替换论文名，无法识别所有对照组错归。对原始四个浏览器检查点的[只读回放](../artifacts/agent24/browser-order.json)发现一次编号错位。保留此前截图和完整的失败说明，未把这一修正计入封存对照。只有原工作区仍有对应检查点时才可运行 `python -m eval24.replay_browser`。

## 确认结果的范围

- 对照的[开发诊断](../eval24/DEVELOPMENT.md)、[预登记决策](../eval24/CHOICE.md)、[封存时序](../eval24/PREFLIGHT.md)与[独立留出结果](../eval24/RESULTS.md)分开保存。`small` 和 `oss` 才是同提示、同候选的模型对照。`oss` 和 `oss-guided` 检查同模型增加维度提示的作用。`focus` 同时改变上下文、推理强度和复核次数。
- [浏览器三例](../studio/acceptance-24/README.md)有单独的论文、问题与操作命令。第二轮中前两组完成，第三组初次没有通过核验的综合陈述。可点击[超图报告](../studio/acceptance-24/second/hypergraph-report.png)、[音频图注原页](../studio/acceptance-24/second/audio-pdf-li25ai.png)和[增量更新](../studio/acceptance-24/second/added-report.png)检查实际界面。
- 在正式输出已存在的工作副本中，使用以下命令核对。第一条只读取归档、在临时目录重算，保留当时的 AI 标签。第二条需要已运行的项目 PostgreSQL、项目环境、本地模型和空闲 GPU。若加 `-Recovery`，先按浏览器说明获取公开 PDF。它使用第一组已知超图论文作为正向集成检查，创建专属测试 schema，不删旧项目。

~~~powershell
.\.venv-agent\Scripts\python.exe -X utf8 -m eval24.verify
.\scripts\test-agent24.ps1 -Live -Legacy
.\.venv-agent\Scripts\python.exe -X utf8 -m scripts.agent_recovery --strong --browser-survey
~~~

新复现实验只能在已配置好本地模型和原项目环境、尚无同名输出的工作副本执行。`22ff1b4` 保存正式推理前的代码、开发数据与封存指纹。该提交中的 `scripts/evaluate24.ps1` 校验后依次执行 matrix、oss、small、统一核验、汇总及生成盲审输入。每题都保留日志。命令不会覆盖已存在的正式结果。仅在基础设施中断后用 `-Resume` 续接同一封存版本的完整前缀。自动汇总需显式给出 `--primary focus`。匿名审查需另由独立评阅者按[预定规则](../eval24/PROTOCOL.md)审查，脚本不会生成所谓专家标签。`eval24.ledger` 与 `eval24.verify` 是随后加入的归档复验工具。

~~~powershell
.\scripts\evaluate24.ps1
.\.venv-agent\Scripts\python.exe -m eval24.report --primary focus --out .local/agent24/recomputed
~~~

## 在线验收与恢复边界

[回归结果](../artifacts/agent24/acceptance.txt)保留了综合回归和原版回归的输出。三份[首次](../artifacts/agent24/recovery-first.json)、[第二次](../artifacts/agent24/recovery-second.json)、[第三次](../artifacts/agent24/recovery-third.json)中断记录均恢复到了核验节点，但未通过“至少产生一条模型改写”的额外断言。首次只有摘录，后两次只产生缺证说明。三次都计作合成恢复测试失败。未降低断言要求。

随后使用浏览器超图组作为已知可生成的正向集成用例。[成功记录](../artifacts/agent24/recovery.json)中工作进程从 29688 更换为 4720，节点边界从写作转到核验。11 条陈述 ID 和正文与保存的草稿一致，12,690 个 token 只入账一次。恢复前后 1,010 个原文块的版本摘要相同，检查点从 7 个增加到 10 个，只有一个研究版本。此测试模拟正常关闭工作进程后再启动，未模拟突然断电或进程在单次解码中被强杀。

[增量复测](../studio/acceptance-24/increment/README.md)单独记录已知问题与修复。仅本地新增论文、旧文献均留有独立陈述、没有显式跨篇依赖且问题未变化时，工作台将最多 12 个候选名额按新增来源轮转分配。延续原审查流程，每次仍用全项目原文重验保留项。存在旧来源缺口、强制全量、表格专用路由、联网检索、删除或换文时，维持原候选策略。隐含跨文献依赖和新增资料中的矛盾仍需研究者复查。
