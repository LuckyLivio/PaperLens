# 本地 PDF 解析与原文定位

PaperLens 在 Windows 的独立 Python 3.12 环境运行 MinerU 4.3.0 基础包。生产 Standard 对新任务默认请求 GPU。本机使用 ONNX DirectML 运行布局和 OCR 识别，使用 llama.cpp Vulkan 运行 Q8_0 视觉语言模型。原始 PDF 渲染和 Windows OCR 检测仍使用 CPU。CLI 和后台服务都从该解析进程的原生日志读取各模型实际设备。保留本地权重、断网推理和单队列执行。[当前设备与性能实测](PARSER_PERFORMANCE.md)

## 安装及核验

在项目根目录运行。目录和环境变量仅用于这次 PowerShell 进程和项目的专用缓存。

```powershell
$parserCache = 'E:\PaperLensCache\parser'
New-Item -ItemType Directory -Force -Path "$parserCache\tmp" | Out-Null
$env:TEMP = "$parserCache\tmp"
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = "$parserCache\pip"
$env:PYTHONUTF8 = '1'
py -3.12 -m venv .venv-parser
$parserPython = '.\.venv-parser\Scripts\python.exe'
$mineruKit = '.\.venv-parser\Scripts\mineru-kit.exe'
& $parserPython -m pip install --index-url https://pypi.org/simple --only-binary :all: --no-binary jieba -r requirements-parser.lock.txt
& $parserPython -m pip check
& $mineruKit --help
& $mineruKit parse --help

$env:PAPERLENS_PARSER_HOME = $parserCache
$env:MINERU_HOME = "$parserCache\mineru"
$env:MINERU_CONFIG = (Resolve-Path 'paperlens\parsing\mineru-local.yaml').Path
$env:MINERU_MODEL_ONNX_DEVICE = 'gpu'
$env:MINERU_UPDATE_CHECK_ENABLED = 'false'
$env:HF_HOME = "$parserCache\hf"
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:HF_HUB_OFFLINE = '0'
$env:MODELSCOPE_CACHE = "$parserCache\modelscope"
& $mineruKit models download --tier standard --small-backend onnx --vlm-engine llama-cpp --source huggingface
$env:MINERU_MODEL_SOURCE = 'local'
$env:HF_HUB_OFFLINE = '1'
& $mineruKit models verify --tier standard --small-backend onnx --vlm-engine llama-cpp
& $mineruKit hardware info --json
& $parserPython scripts\record_parser_models.py $parserCache artifacts\parser
```

安装时 Jieba 0.42.1 由 PyPI 的官方源码分发构建，其他依赖使用二进制包。PyMuPDF 固定在 1.26.7，使解析环境的 `onnxruntime` 命名空间由 `onnxruntime-directml` 单独提供。模型下载命令由 MinerU 4.3.0 按当前仓库 revision 获取。用逐文件 SHA-256 记录与下表核对版本。[MinerU 4.3.0](https://pypi.org/project/mineru/4.3.0/) · [Jieba 源码分发](https://pypi.org/project/jieba/0.42.1/) · [MinerU 模型缓存文档](https://opendatalab.github.io/MinerU/usage/model_source/)

| 角色 | 已下载的仓库和 revision | 权重来源与许可证 |
|---|---|---|
| 小模型 | [MinerU-4_models_onnx](https://huggingface.co/opendatalab/MinerU-4_models_onnx/tree/de70e917d417d8bdee7b985f9431d52b35efcd23) · `de70e917d417d8bdee7b985f9431d52b35efcd23` | PP-DocLayoutV2、PP-OCRv6、PP-OCRv4 印章、PP-FormulaNet plus-M、PP-LCNet、UNet、SLANet Plus。包维护者说明原组件分别保留许可与署名，仓库未声明统一 SPDX。仓库创建于 2026-09-10，实测 revision 最后更新于 2026-11-23。 |
| VLM | [MinerU2.5-Pro-2605-1.2B-GGUF](https://huggingface.co/jinzhenj/MinerU2.5-Pro-2605-1.2B-GGUF/tree/9185688a0495e1577d521a757c7c0b62dd38ca48) · `9185688a0495e1577d521a757c7c0b62dd38ca48` | MinerU 4.3.0 随包模型注册表指定的 llama.cpp 下载地址，包含 Q8_0 主模型和多模态投影。GGUF 仓库创建于 2026-08-13，卡片无单独许可声明。其命名对应的 [原始权重](https://huggingface.co/opendatalab/MinerU2.5-Pro-2605-1.2B) 仓库创建于 2026-05-20，声明 Apache 2.0。 |
| 解析代码 | `mineru==4.3.0` · 2026-12-01 | 发行包包含基于 Apache 2.0 并带附加条款的 [MinerU Open Source License](https://github.com/opendatalab/MinerU/blob/master/LICENSE.md)；不随 PaperLens 再分发模型或解析依赖。 |

模型字节哈希记录在 `artifacts/parser/models-standard.json`。本机下载和核验日志分别为 `models-download-standard.log`、`models-verify-standard.log`，均在同一目录。

## 复验公开 PDF

| 文件 | 来源 | 用途和许可 |
|---|---|---|
| `mineru25-acl.pdf` | [Niu 等，ACL 2026](https://aclanthology.org/2026.acl-industry.3/) | 先用原始第 3–4 页验证 Standard 能生成 ZIP、中间协议和真实文本坐标。CC BY 4.0，SHA-256 `1ceb489c312c037ff7f77a4766d3f1ab1a27104157a5852e5a96760454c48f66`。 |
| `rouge-acl.pdf` | [Lin，ACL 2004](https://aclanthology.org/W04-1013/) | 先跑第 2、6 页，再解析原始 8 页，检查两栏文本、公式和结构化表格。CC BY-NC-SA 3.0，SHA-256 `d8100065f4ed5134fcde1a3e8689be0c05c4624d9580128109c576ed1d8a922e`。 |
| `bleu-acl.pdf` | [Papineni 等，ACL 2002](https://aclanthology.org/P02-1040/) | 保留给工作台冷缓存上传验收。CC BY-NC-SA 3.0，SHA-256 `c0ee6aedcb674da26a640578ead33f66eb5bec87daa2656d4f845da37e096997`。 |
| `qasper-naacl.pdf` | [Dasigi 等，NAACL 2021](https://aclanthology.org/2021.naacl-main.365/) | 可选项目演示文件。CC BY 4.0，SHA-256 `b15b4378988ed4e553dd312eaf334411abcf1fb28c53b846d360435eb55cd193`。 |

PDF 保存在专用缓存 `papers` 子目录。引用、许可和源文件在 ACL Anthology 可查。[ACL Anthology 版权政策](https://aclanthology.org/faq/copyright/)

```powershell
$papers = "$parserCache\papers"
New-Item -ItemType Directory -Force -Path $papers | Out-Null
Invoke-WebRequest 'https://aclanthology.org/2026.acl-industry.3.pdf' -OutFile "$papers\mineru25-acl.pdf"
Invoke-WebRequest 'https://aclanthology.org/W04-1013.pdf' -OutFile "$papers\rouge-acl.pdf"
Invoke-WebRequest 'https://aclanthology.org/P02-1040.pdf' -OutFile "$papers\bleu-acl.pdf"
& $parserPython -m paperlens.parsing "$papers\mineru25-acl.pdf" artifacts\parser\smoke --pages 3-4 --tier standard --device cpu
& $parserPython -m paperlens.parsing "$papers\rouge-acl.pdf" artifacts\parser\short-smoke --pages '2,6' --tier standard --device cpu
& $parserPython -m paperlens.parsing "$papers\rouge-acl.pdf" artifacts\parser\full --pages all --tier standard --device cpu
& $parserPython scripts\check_parser_output.py "$papers\rouge-acl.pdf" artifacts\parser\full\document.json artifacts\parser\full --require-visual
& $parserPython -m unittest discover -s tests -p test_parser.py -v
```

ROUGE 的全篇 CPU Standard 运行在 VLM 进度 5/39 后约 10 分钟未完成下一个处理单元。已停止该任务并保留 `artifacts/parser/full/parser.log`、`full-stop.log` 和 `full-worker.log`。同一文件的 CPU Basic 全篇复验成功，用时 225.532 秒，共 8 页、61 段正文、20 个独立公式块、102 个行内公式记录和 1 个结构化表格。用于匹配原文位置的 60 个文本块中，59 个达到至少 70% 的词集合覆盖。报告与真实标框截图保存在 `artifacts/parser/full-basic`。

```powershell
& $parserPython -m paperlens.parsing "$papers\rouge-acl.pdf" artifacts\parser\full-basic --pages all --tier basic --device cpu
& $parserPython scripts\check_parser_output.py "$papers\rouge-acl.pdf" artifacts\parser\full-basic\document.json artifacts\parser\full-basic --require-visual
```

几何探针从 ROUGE 的首页生成独立测试副本。将页面可见区域在四周略微裁小，再设定 PDF 固有旋转为 90 度。以下命令在进程内开启工作台的 loopback 审计配置并复验来源框。

```powershell
@'
from pathlib import Path
from os import environ
import pymupdf
folder = Path(environ["PAPERLENS_PARSER_HOME"]) / "papers"
with pymupdf.open(folder / "rouge-acl.pdf") as source, pymupdf.open() as derived:
    derived.insert_pdf(source, from_page=0, to_page=0)
    page = derived[0]
    crop = page.cropbox
    page.set_cropbox(pymupdf.Rect(crop.x0 + 12, crop.y0 + 14, crop.x1 - 22, crop.y1 - 32))
    page.set_rotation(90)
    derived.save(folder / "rouge-rotated-cropped-fixture.pdf")
'@ | & $parserPython -
$env:PYTHONPATH = (Resolve-Path 'scripts\offline_guard').Path
$env:PAPERLENS_SOCKET_GUARD = '1'
& $parserPython -m paperlens.parsing "$papers\rouge-rotated-cropped-fixture.pdf" artifacts\parser\geometry --tier standard --device cpu
& $parserPython scripts\check_parser_output.py "$papers\rouge-rotated-cropped-fixture.pdf" artifacts\parser\geometry\document.json artifacts\parser\geometry
```

## 定位和局限

- 每次调用保存 MinerU 原始 ZIP、真实解析日志与原子发布的 `document.json`。工作台采用 DocVortex Middle JSON 2.0 的有序块索引和原始页索引。页面宽高取原 PDF 可见 CropBox 在固有旋转后的尺寸。归一化框以可见页面左上角为原点。多页续段逐块保存框。行内公式缺独立坐标时只提供真实页码。[Middle JSON 规范](https://opendatalab.github.io/MinerU/next/middle-json/current-medium/)
- 真实图表和公式可能出现 OCR 或结构识别误差。表格清洗仅保留惰性元素和合并单元格跨度，保留原始文本、单位与缺失标记。无法恢复单元格时仍可查看原始页。未独立测量各类识别精确率。
- ROUGE 第 6 页上方的表 1 被 Standard 作为图片保留。该页唯一的结构化表格对应下方表 2，解析器同时把两条图注附在该表格上。抽对表 2 的首两行数值与原 PDF 一致，图注归属需人工核对。
- 富文本和视觉输出会增加 CPU 耗时，视页面数量、表格和数学排版密度而变。安装 Basic 的官方命令为同一模型下载和核验命令中的 `--tier basic`。PyMuPDF `--tier native` 入口可读取嵌入文本并提供定位，公式和表格视觉识别依赖 MinerU。
- 解析输入上限为 100 MiB、250 页和可直接打开的 PDF。几何探针在进程内本地模型配置和 loopback socket 审计环境下执行。它使用 ROUGE 首页的真实内容，另存副本并修改 CropBox 与固有旋转角 90 度。6 个可比对文本框均达到至少 70% 原文词集合覆盖。保留证据于 `artifacts/parser/geometry/parse-check.json` 与同目录的 `original-locator.png`。
