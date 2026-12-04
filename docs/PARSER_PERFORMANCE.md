# MinerU Standard 解析性能故障与验收

2026 年 12 月 4 日，在 Windows 11、RTX 5080 Laptop GPU 上复现。使用用户文献库中同一份 15,644,599 字节、30 页的 PDF。文件名、原文、完整解析及进程日志保留在本机；这里记录运行数据与证据摘要。

## 等待发生在哪里

原生产任务于 13:05:15 入队，前面两篇分别解析了 329.928 和 28.027 秒。当前任务等待 351.865 秒才获得执行机会。真实启动命令由 `.venv-parser\Scripts\python.exe -m paperlens.parsing` 传入 `--tier standard`，未传设备参数。旧 CLI 默认为 CPU，本地 YAML 也指定 CPU；worker 随后设置 `MINERU_MODEL_ONNX_DEVICE=cpu`。实际 MinerU 计算进程 PID 35740 的日志记录了 `configured_cpu`，布局、OCR 检测和识别会话都只列出 CPUExecutionProvider。llama.cpp 继承这项选择，MinerU 4.3.0 的 CPU 分支给原生引擎传入零层 GPU 卸载。

布局 30 页耗时约 20 秒，随后的两轮 VLM 分别处理 9 和 12 个区域，耗时约 406 和 80 秒。进程 CPU 时间、日志计数持续增加，原任务自然完成。原始上传至落盘共约 14 分 50 秒。权重来自本地 E 盘，未发生下载或显存耗尽。工作台仅在随后首次语义查询时准备向量。[原任务及队列现场](../artifacts/parser-perf/baseline.json)

## 实际设备与修复

解析解释器是 `D:\Projects\PaperLens\.venv-parser\Scripts\python.exe`。MinerU 4.3.0、onnxruntime-directml 1.24.4、mineru-llama-cpp 0.2.3 以及 Q8_0 主模型和视觉投影均已存在。检索服务使用另一个环境 `.venv-rank`。依赖、驱动和系统设置均沿用原状态。官方 Windows 基础包分别管理小模型与 VLM 的设备路径。[MinerU 档位与运行时](https://opendatalab.github.io/MinerU/usage/tiers/) · [官方 Windows FAQ](https://opendatalab.github.io/MinerU/faq/)

- Windows 的 `.\start.ps1` 默认向解析子进程显式传入 `--device gpu`；`-ParserDevice cpu` 可在下次启动时回退，`-ParserDevice auto` 可启用 MinerU 自动选择。配置仅作用于本项目的子进程。生产 CLI 继续执行原 MinerU 解析流程，并开启原生设备日志。
- 布局模型与 OCR 识别会话实际选择 DirectML 的 NVIDIA 适配器。独立版面推理的 ORT 跟踪记录到 2,834 个 DirectML 内核事件、354 个 CPU 内核事件。Windows OCR 检测仍在 CPU 上，PDF 读取、渲染和打包也有 CPU 工作。本次 Standard 日志未列出独立公式模型或每种表格小模型的设备，设备报告只展示已观察到的会话。[版面算子跟踪摘要](../artifacts/parser-perf/layout-session.json)
- 全篇独立进程 PID 37604 的原生日志明确记录 `selected Vulkan0 (NVIDIA GeForce RTX 5080 Laptop GPU)`、`offloaded 25/25 layers to GPU` 及 `mtmd_backends: using Vulkan0 backend`。Intel 核显枚举为 Vulkan1。正式队列 PID 34196 也选中 Vulkan0，模型日志与 Windows 同 PID、同适配器的计数器相符。35 个采样点中最高专用显存为 3,290 MiB，GPU 3D 引擎最高 82.7%。正式默认日志未输出逐层计数；25/25 来自上面单独注明的全篇跟踪。[模型与命令证据](../artifacts/parser-perf/standard-comparison.json) · [进程级采样](../artifacts/parser-perf/production-wddm.json)
- 文献详情的设备字段来自本次 ONNX 会话和 llama.cpp 实际选卡日志。每种会话保留 providers、适配器和初始化时间。发生 CPU 回退时保留受影响的模型与日志原因；缺乏原生证据时标作未报告。健康接口的 `parser_device_requested` 单独表示请求配置。
- 每篇只启动一个解析 worker，模型在整篇内复用，任务结束后子进程释放显存。检索和解析沿用同一计算锁，等待锁时保持排队状态。现场检索进程曾保留约 3.19 GiB 专用显存，本次解析峰值和可用容量支持共存，没有必要每次上传都卸载检索模型。[旧进程现场](../artifacts/parser-perf/baseline.json)

## 同篇、同档、独立输出

| Standard 解析 | 处理页数 | 完整解析 | 平均每页 | VLM 初始化 | MinerU 报告的推理阶段 |
|---|---:|---:|---:|---:|---:|
| 原生产 CPU | 30 | 534.118 s | 17.804 s | 2.97 s | 526.912 s |
| GPU 首次代表页，第 1、7、16 页 | 3 | 46.310 s | 15.437 s | 7.61 s | 25.068 s |
| GPU 独立全篇、详细设备跟踪 | 30 | 46.302 s | 1.543 s | 2.91 s | 37.659 s |
| GPU 正式队列、正常日志 | 30 | **38.626 s** | **1.288 s** | **2.89 s** | **30.493 s** |

每行来自新进程和独立解析输出，没有复用 `raw.zip` 或 `document.json`。计时从 worker 开始处理 PDF 到写好结果，排队另计，平均每页是总耗时除以页数。代表页在旧 CPU 任务仍运行时测量，并承担较高的首次会话及着色器开销；全篇在原 CPU 任务结束后测量。正式全篇的 OCR 检测、OCR 识别、布局会话分别初始化 0.025、0.304、0.953 秒。GPU 全篇比旧生产解析分别快 11.54 倍、13.83 倍，后两次共享操作系统和驱动暖缓存条件。该比例只描述这篇论文在本机的观察结果。

正式任务中，布局 30 页约 2 秒，第一轮 VLM 约 10 秒，CPU OCR 检测 552 项约 10 秒。各阶段的日志粒度不同，不能将区域计数换算成已完成页数或相加为严格的串行剖析。PDF 内一条对象引用警告在 CPU 和 GPU 都出现，两条路径都处理到最后一页。

解析完成即进入 Ready。单独使用空向量缓存重放 Quick 的文档准备，冻结 Qwen 加载用时 5.285 秒，为 261 段及其章节准备 303 个不同文本向量用时 2.671 秒，内存复用用时 0.010 秒。正式浏览器第一次 Quick 查询约 9.45 秒，重复相同请求命中结果缓存约 1 ms。这些时间发生在 Ready 之后。[索引计时](../artifacts/parser-perf/cold-index.json)

## 用户文献与回归

新结果有 261 段、577 个原始块、11 个公式和 9 张表。两次 GPU 全篇结果的 577 个归一化块完全一致。与 CPU 比较，577 个文本字段相同，576 个框精确相同，剩余一框的最大归一化坐标差为 0.001。只切换了当前论文的解析记录，其余 4 条文献保留原 profile。原 PDF、CPU 版原始 ZIP 和归一化结果均可追溯。[逐块对照](../artifacts/parser-perf/block-parity.json)

已用 Edge 在正式服务中打开这篇论文，完整 GET 和 Range 分别返回 200、206，字节 SHA-256 等于文档标识。实际检索首条可跳转第 9 页，屏上高亮框与原始坐标吻合。再次重启后，5 条文献保持 Ready，当前论文的结果与解析日志哈希均未改变，重复浏览器回归通过。[重启核验](../artifacts/parser-perf/restart.json) · [重启后浏览器](../artifacts/parser-perf/restarted-browser/checks.json)

全套回归通过 75 项服务／检索测试、5 项解析测试和 7 项前端测试，共 87 项，前端生产构建成功。一次中间回归发现旧的无名称适配器结果不再被识别，已修复同 profile 兼容性并重跑全套；没有改动既有断言。[最终运行摘要](../artifacts/parser-perf/tests.txt)

## 独立复查命令

在项目根目录运行。将 `$pdf` 指向本机需要复查的 PDF，`$outDir` 指向一个新的项目专用目录。深度跟踪日志可能包含原文，应保留在本机。

```powershell
$env:PAPERLENS_SOCKET_GUARD = '1'
$env:PYTHONPATH = (Resolve-Path scripts/offline_guard).Path
$env:PAPERLENS_PARSER_TRACE = '1'
.\.venv-parser\Scripts\python.exe -m paperlens.parsing $pdf $outDir --tier standard --pages '1,7,16' --device gpu
Remove-Item Env:PAPERLENS_PARSER_TRACE
```

本机解析环境执行了 `mineru-kit hardware info --json`；空闲复查时 ONNX、llama.cpp、DXGI 均为 ok，Torch 未安装。先前繁忙时有两个 15 秒硬件探针超时；完整实测保留了真实模型运行日志及原生计数。原始诊断保存在 `.local/parser-perf`。重新运行全套测试可执行 `.\test.ps1`。[设备配置及空闲探针结果](../artifacts/parser-perf/standard-comparison.json)
