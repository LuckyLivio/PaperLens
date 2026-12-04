# PaperLens

PaperLens 是本地运行的英文论文证据检索工作台。导入学术 PDF，输入英文自然语言问题，查看按相关性排列的原文段落、章节和出处。工作台支持从检索结果定位原文、预览公式和表格、按数值列绘图以及导出证据。

## 启动

在 Windows 的项目根目录运行以下命令。当前工作区已建立两个独立 Python 环境，离线权重和公开样例存放在 E:\PaperLensCache。

```powershell
.\start.ps1
.\test.ps1
.\stop.ps1
```

启动地址为 http://127.0.0.1:8765 。打开工作台后选择 Import PDF。文献状态变为 Ready 后可以检索，点击证据卡片可定位原文。查看 Model details 可核对训练权重和本地执行设备。重新导入同一 PDF 会复用相同解析配置的缓存。

默认使用 MinerU Standard CPU 档位。需要使用内嵌正文时可以运行 `.\start.ps1 -Tier native`；PyMuPDF 档位只提供文本与原文定位。若使用 `-Library`，请指定项目内的独立库目录。等候中的文献会在应用重启后恢复。停止服务时会让当前解析任务结束，超过停止脚本等待窗口时进程仍会保存结果并继续关闭。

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
- [人工标注](annotations/README.md) 提供模板与出处核验命令。

## Phase 07 对比检索

工作台保留原有默认检索设置。在方法菜单选择 PaperRank V2 或 PaperRank V2（uniform）的实验选项，运行检索后可切换 Qwen 基线与 V2，查看两种模型排序、余弦分、残差和来源框。训练与配置、留出结果以及真实 PDF 的范围见 [Phase 07 报告](PHASE07_REPORT.md)。

## Phase 08 PDF 重建和对比

在证据检索栏点击 `Reconstruct PDF paragraphs` 可切换原始正文与重建候选。在同一输入上可比较 `Qwen`、原 V2 和 `PaperRank V2 (PDF, experimental)`。点击来源页进入原文，跨页证据每页都有保留的独立框。`Experiments` 面板分别展示结构化 QASPER 与真实 PDF 指标。默认继续使用 V1 `ablated`。[Phase 08 验收](PHASE08_REPORT.md)
