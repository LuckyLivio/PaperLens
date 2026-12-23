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
