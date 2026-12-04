# PaperLens Phase 09 定版验收

PaperLens 是本地英文论文证据检索工作台。它从 PDF 提取可定位的正文，返回同篇文献的真实排序，支持按块和页复核证据。公式、图表和标注服务于阅读与核验。项目保留默认 `ablated`，将 V2-B 及 PDF 适配列为可选实验配置。Phase 09 使用既有训练检查点开展产品与工程验收。

## 研究结果核对

| 口径 | 规模 | 实际结果 |
|---|---|---|
| QASPER 结构化独立测试 | 训练 823 篇／2,098 题，验证 276 篇／888 题，独立测试 348 篇／1,113 题。困难与均匀训练各 25,934 个三元组。 | Qwen `0.54520`，V2-B 均匀 `0.61116`，绝对 `+0.06596`、相对 `+12.10%`。逐题配对 95% 区间 `[0.04890, 0.08348]`，按论文聚类 `[0.04924, 0.08336]`。三种子均值 `0.61015`，样本标准差 `0.00255`。 |
| Phase 08 PDF 开发与端到端留出 | 开发 10 篇／40 可答题，留出 14 篇／62 可答题。留出 51 题有可核验原文映射，11 题没有映射仍按未命中计入 62。另有 3 道全员无答案题单列。 | 原始 Qwen MRR@30 `0.3086`，重建加均匀 V2-B `0.3856`。精确差 `+0.07698`，相对约 `+24.95%`，按论文聚类配对 95% 区间 `[0.00128, 0.15471]`。 |
| 同重建输入下的排序对照 | 与上行相同的 62 道题、同候选集。 | Qwen `0.3227`，V2-B `0.3856`，差 `+0.06291`，95% 区间 `[−0.01448, 0.14396]`。 |

QASPER 独立测试排除此前 V1 的 60 篇测试论文。PDF 留出中 13 篇此前参加过 V2 结构化实验，另 1 篇参加过 V1。PDF 解析与适配层的留出有效，论文级算法泛化范围受重叠限制。证据坐标由自动映射产生。始终保留覆盖不完整和排序退化的记录。 [结构化指标](artifacts/v2/test_metrics.json) · [配对复算](artifacts/v2/bootstrap.json) · [PDF 数据和分母](PDF_BENCHMARK_DATASET.md) · [PDF 区间](artifacts/v3/evaluation_summary.json)

已有 V1 完整版与消融版分别训练了 257 参数与 193 参数的排序头。实际 CPU 重载统计显示 V2-B 均匀版与困难版均为 39,489 参数。V2-A/V2-B 以最终排序分做成对 softplus 优化，使用 AdamW。V2-B 的共享投影与有限残差是自主设计，冻结 Qwen 和 MinerU 作为公开模型复用。训练日志、实验消融与模型文件一一对应。Phase 07 消融支持跳连与投影交互，且困难混合在本次同预算对照中低于均匀采样。默认保留 V1 消融的依据是同输入 PDF 排序差异仍有统计不确定性。 [模型卡与来源](MODEL_CARD.md) · [参数核验](artifacts/release/laboratory_weight_audit.json) · [消融](EVALUATION_V2.md)

## 新文献冷运行及工程验收

- 从空隔离库通过实际 Edge 上传此前未解析的 See、Liu、Manning 的 *Get To The Point*. SHA-256 `499a1f95e7f291821233351fc6fd1beecce55dbb2cae05bcf7386ab6df6aef89`。本地 MinerU Basic CPU 依次报告 `queued → parsing → ready`，解析 11 页，检测到 57 个公式块、1 张表、7 个图像或图表块和 57 个正文候选。Parser 计时 `35.142 s`，浏览器从提交到观察 Ready `36.605 s`。这些数字是该次解析的输出计数。 [ACL 原文](https://aclanthology.org/P17-1099/) · [上传记录](artifacts/release/after/cold-import.json) · [实际解析截图](artifacts/release/after/cold-parsing.png)
- 真实 Qwen CUDA 编码和均匀 V2-B 对同候选排序。第 4 页可复核的 coverage loss 证据从 Qwen 第 1 位移至 V2 第 2 位，余弦 `0.65807`，残差 `−0.05703`，最终 `0.60104`。点击在第 4 页实际高亮。新论文验收依然记录模型会降低相关证据的名次。该次首查服务计时 `7002.10 ms`，完全相同请求的结果缓存命中 `0.77 ms`。二者包含不同计算阶段，单次记录只用于说明可复用路径。 [真实分数与位置](artifacts/release/after/cold-search-steps.json) · [新文献高亮](artifacts/release/after/cold-v2-coverage.png)
- 重启同一个隔离文献库，文件仍 Ready，重传返回 `cache_hit: true`，沿用解析用时记录。本机损坏 PDF 返回 415，原 500 已有复现与回归。 [重启缓存](artifacts/release/after/cold-restart-steps.json) · [修改前审计](PRODUCT_AUDIT.md)

## 自动化、浏览器与视觉

| 范围 | 实测结果 |
|---|---|
| Python、解析器、前端单测及构建 | 48 项单测通过（37 Rank/API pytest，5 独立 Parser，6 Node）。TypeScript 和 Vite 生产构建通过。保留依赖弃用与大 bundle 构建提示。 |
| 保留的 Phase 08 浏览器回归 | BLEU Standard 和 ROUGE Basic 各 13 项全部通过。包括真实 Qwen/V2、表格 CSV、JSON/Markdown、LaTeX、同候选比较、旋转缩放和第 7／8 页独立高亮。 |
| 产品与视觉 | 12 项专门的浏览器回归通过。1920×1080 与 1366×768 均捕捉浅色、深色真实运行截图。390 像素宽验证紧凑导航。浏览器检查真实文献管理、正文及图类别、检测框、公式查找、表格编辑与数值差异、8 个实际方法、检查点及缓存命中状态。 |
| 模型实验室与本地标注 | Lab 通过 4 项浏览器检查，载入实际曲线、检查点、正负结果和独立口径。标注 6 项通过，浏览器实际框选、存储、重载、定位和运行真实 BM25。公开 BLEU 测试标注已从隔离库删除。 |

[BLEU 13 项](artifacts/v3/browser/release-rc-bleu/steps.json) · [ROUGE 13 项](artifacts/v3/browser/release-rc-rouge/steps.json) · [实验室](artifacts/release/after/laboratory-label-fix/steps.json) · [标注](artifacts/release/after/annotations-bleu/steps.json) · [视觉和产品](artifacts/release/browser/workbench-ui-d/steps.json)

实际截图 [1920 浅色](artifacts/release/browser/workbench-ui-d/workbench-light-1920.png) · [1920 深色](artifacts/release/browser/workbench-ui-d/workbench-dark-1920.png) · [1366 浅色](artifacts/release/browser/workbench-ui-d/workbench-light-1366.png) · [1366 深色](artifacts/release/browser/workbench-ui-d/workbench-dark-1366.png) · [权重与真实运行配置](artifacts/release/browser/workbench-ui-d/serving-details.png) · [原文标注](artifacts/release/after/annotations-bleu/source-annotation.png) · [模型实验室](artifacts/release/after/laboratory-label-fix/architecture.png)。图片保留在本地验收目录，尺寸和哈希单独归档。 [截图清单](artifacts/release/screenshot-manifest.json)

用新 `-Tag` 运行下列命令可以复验旧样本和标注。实验室的浏览器脚本默认连接正式本机工作台。

```powershell
.\test.ps1
.\scripts\v3_workbench_acceptance.ps1 -Tag verify09-bleu -Tier standard
.\scripts\v3_workbench_acceptance.ps1 -Tag verify09-rouge -Tier basic
.\scripts\v3_workbench_acceptance.ps1 -Tag verify09-annotation -Suite annotations
Push-Location frontend
$env:PAPERLENS_LAB_TEST_ID = 'verify09-laboratory'
node tests/laboratory.e2e.mjs
Remove-Item Env:PAPERLENS_LAB_TEST_ID
Pop-Location
```

冷导入使用新 Basic 解析库和端口 8772。下载公开原文件到 `E:\PaperLensCache\release\P17-1099.pdf` 后，在 `frontend` 中运行 `node tests/release-cold.e2e.mjs import`，再运行 `search`。重启同库后运行 `restart`。用 `PAPERLENS_RELEASE_E2E_OUT` 指定另一个输出目录可以保留已有验收记录。

## 本机运行与剩余事项

运行 `start.ps1` 打开工作台，`stop.ps1` 正常停止。两个脚本已在发布配置执行，8765 实际报告候选版本、Standard 档、`ablated` 默认与可用的公开示例。先使用已缓存的 BLEU 示例验证课堂流程，再按需导入新论文。标准解析可能耗时较久，现有 Basic 是实际验证过的本地替代档。表格数值绘图依赖已识别的统一单位，纯扫描证据暂缺可核验的文字框选入口。软件标注及检索评估已具备，正式自采题目和课堂讲演仍由本人完成。 [启动实测](artifacts/release/default-runtime.json) · [启动与构建](README.md) · [三分钟演示](DEMO.md) · [人工待办](MANUAL_TASKS.md) · [课程核对](COURSE_REQUIREMENTS.md)

从 `893e131` 建立本地发布分支。已比较保护清单中的全部早期文件和模型哈希，保留 `83159c0`、`e939453`、`893e131`。 [保护清单](artifacts/release/protected.json) · [核验结果](artifacts/release/protection-check.json)
