# PaperLens v1.0.0 本地工作台

PaperLens 是本地运行的英文论文证据检索工作台。导入学术 PDF，输入英文自然语言问题，查看按相关性排列的原文段落、章节和出处。工作台支持从检索结果定位原文、预览公式和表格、按数值列绘图以及导出证据。

## 启动

在 Windows 的项目根目录运行以下命令。当前工作区已建立两个独立 Python 环境，离线权重和公开样例存放在 E:\PaperLensCache。

```powershell
.\start.ps1
.\test.ps1
.\stop.ps1
```

启动地址为 [本地工作台](http://127.0.0.1:8765/)。把 PDF 拖入左侧文献库，或点击 **Import PDF**。出现 **Ready** 后，在 **Evidence** 输入英文问题。点击结果定位原文。已准备本机演示缓存时，可以先打开标有 **Cached** 的公开 BLEU 示例。示例复用解析结果，检索按钮仍在本机执行模型。相同 PDF 与解析配置会复用缓存。

Windows 工作台默认使用 MinerU Standard，向独立解析器请求 GPU。本机实测布局与 OCR 识别使用 RTX 5080 DirectML，Standard 视觉语言模型使用同卡的 Vulkan 后端，OCR 检测仍走 CPU。文献详情显示该次解析观察到的实际设备。显式回退可用 `.\start.ps1 -ParserDevice cpu`。可用 `-Tier basic` 选择小模型档，或用 `-Tier native` 提取 PDF 内嵌文本与位置。停止服务会结束当前解析子进程；重启后恢复未完成任务并保留同档完整结果及其原设备记录。PDF 上限为 48 MiB 和 150 页。[同篇实测与回归](docs/PARSER_PERFORMANCE.md)

## 工作台快速导航

- **Evidence** 的 **Quick** 使用稳定的 V1 `ablated`。**Precision** 调用 BM25、均匀负采样 V2-B 与本地 Qwen3-Reranker。阅读多步骤问题时，可在 **Advanced analysis** 单独勾选实验选项 **Assemble linked evidence**。首次打开时组装关闭；切换普通模式会保留当前选择。点结果高亮对应原文，展开 **Original PDF fragments** 可逐块查看。BM25 可在高级模型列表中单独运行。[操作与实测](PHASE11_REPORT.md)
- 检索首先显示五条原文。**Show more evidence** 每次多显示五条，可继续浏览本次查询的最多三十条结果。翻看后续结果直接使用已返回的排序；导出按钮旁的数字表示本次实际导出的条数。
- **Advanced analysis** 提供历史排序方法和真实评分。选择 **PaperRank V2-B · uniform negatives** 可查看同候选 Qwen 排序、余弦、残差和最终排序分。**Workspace settings** 恢复默认方法和界面偏好。
- 自然语言证据检索可选择 **PaperRank Hybrid · Answer-aware**，或选择 **BM25 + Qwen · Answer-aware control** 做同预算比较。两者均在本机按问题与段落联合打分，结果显示 BM25、语义、融合及最终名次，点击可定位原文。首次安装运行 `py -3.12 -m scripts.fetch_v4_reranker --modelscope-weights`；部署后可离线使用。[混合检索架构](HYBRID_RETRIEVAL_ARCHITECTURE.md) · [真实 PDF 评估](EVALUATION_V4.md)
- **Formulas** 搜索公式或上下文，复制 LaTeX 并定位原文。**Tables** 可查看识别结果、编辑副本、绘制柱状图或折线图、对比同单位数值列及导出 CSV。编辑副本随当前会话保留，应导出需要留存的 CSV。
- **Annotations** 在 PDF 中框选嵌入文字、保存本人提出的问题并用当前方法做一键评估。注释保留在本地文献库。 [人工标注操作](MANUAL_TASKS.md)
- **Model laboratory** 从冻结日志和指标加载实际网络、训练样本、验证检查点、对照、消融和失败案例。QASPER 的 +12.10% 是结构化证据 MRR 的相对提升。真实 PDF 组合系统、交叉编码器及实验组装的结果各有相应评估集。[模型实验室](docs/model_laboratory.md) · [课程验收](COURSE_REQUIREMENTS.md)

## 重建环境

系统需要 PowerShell 7、Python 3.12、Node.js 和 npm。以下命令在项目根目录运行，缓存位置均为项目专用。CUDA wheel 面向 Windows 及此机器的 SM120 GPU。

```powershell
$env:PIP_CACHE_DIR = 'E:\PaperLensCache\pip'
$env:TEMP = 'E:\PaperLensCache\temp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force $env:PIP_CACHE_DIR,$env:TEMP | Out-Null
py -3.12 -m venv .venv-rank
.\.venv-rank\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0
.\.venv-rank\Scripts\python.exe -m pip install --index-url https://pypi.org/simple -r requirements-rank.lock.txt
py -3.12 -m venv .venv-parser
.\.venv-parser\Scripts\python.exe -m pip install --index-url https://pypi.org/simple -r requirements-parser.lock.txt
Push-Location frontend
npm.cmd ci --registry https://registry.npmjs.org --cache E:\PaperLensCache\npm --no-audit --no-fund
npm.cmd run build
Pop-Location
```

需要下载官方数据和 Qwen 时，从根目录运行 `py -3.12 scripts/fetch_assets.py data` 与 `py -3.12 scripts/fetch_assets.py qwen`。MinerU 的项目专用模型仓和核验命令见 [解析复现](docs/PARSER.md)。数据、编码器和 Parser 安装仅在准备阶段访问官方来源。环境、数据、权重和私人 PDF 均留在本地，Git 收录代码、小型证据与协议。

## 实验与验收

- [最终验收](FINAL_REPORT.md) 汇总运行证据、课程要求和已知问题。
- [实验复现](EVALUATION.md) 包含数据划分、对照结果、曲线和实际命令。
- [模型卡](MODEL_CARD.md) 记录六维特征、训练头、权重来源和适用范围。
- [架构](ARCHITECTURE.md) 说明解析、定位、缓存与检索的接口。
- [三分钟演示](DEMO.md) 提供讲解流程。
- [人工标注](annotations/README.md) 提供工作台及模板流程。

## Phase 07 对比检索

工作台保留原有默认检索设置。在方法菜单选择困难负采样或均匀负采样的 V2-B，运行检索后可切换 Qwen 基线与 V2，查看两种模型排序、余弦分、残差和来源框。训练与配置、留出结果以及真实 PDF 的范围见 [Phase 07 报告](PHASE07_REPORT.md)。

## Phase 08 PDF 重建和对比

在证据检索栏点击 `Reconstruct PDF paragraphs` 可切换原始正文与重建候选。PDF 适配配置使用冻结的重建候选，可与勾选重建的 Qwen 比较，实验详情显示实际候选配置。点击来源页进入原文，跨页证据每页都有保留的独立框。`Model laboratory` 分别展示结构化 QASPER 与真实 PDF 指标。默认继续使用 V1 `ablated`。 [Phase 08 验收](PHASE08_REPORT.md)
