# PaperLens Agent 2.2 浏览器验收协议

## 严格复测结果

在相同输入上重新运行，时间序列组额外检查数值归属。Chrome 的[三组研究测试](strict.log)与[手机表格回归](strict-sam.log)均通过。前两轮失败、错漏和后续断言变更详见下文。本次为开发后回归，不能充当独立留出成绩。

| 研究 | 点击运行至完成（秒） | tokens | 综合引文点击次数 | 原始 PDF 文本框匹配次数 |
|---|---:|---:|---:|---:|
| 量化 | 18.447 | 1,408 | 4 | 4 |
| 量化追加 | 3.948 | 1,739 | 4 | 4 |
| 不同输入长度 | 25.887 | 1,268 | 3 | 3 |
| 图像超分 | 5.633 | 1,352 | 4 | 4 |
| 设备能耗 | 0.860 | 0 | 0 | 0 |

15 次综合引用的原文片段均能在对应的 PDF 区域找到。详见[指标、原文坐标核对结果与校验值](strict.json)。引文匹配数包含复用。能耗问题明确缺少 Pixel 9 的焦耳测量，未输出估计值。下列结果为 AI 结合原文复核，不属于人工评分。

- [输入长度核查](strict-windows.json)的两项均命中。[浏览器原图](strict-forecast-citation-lin24n.png)中，两条分别依据 SparseTSF 和 SAMformer 第 5 页，前者默认回看 720，后者输入 512。系统仍将“是否同输入条件比较”标为待补证，没有写出两个默认长度的差异对比较的含义。
- 加文献后复用两节原文摘录和两条综合事实，新增两条。与第二轮相同，新增摘录讲的是相关工作，未说明 AQLM 加性量化。超分组仍漏掉 SeemoRe 的专家机制，且有一句模型改写扩大了比较范围。以上缺陷无法通过核对引用 ID 或当前自动断言排除。
- [手机组的 Trace、输入、六个单元格与四种导出校验](strict-sam.json)显示，离线从两篇起步，补证一次后正常停在缺证状态。开启 arXiv 后，MCP 检索命中 1 次缓存、0 个新搜索请求，加入 [EdgeSAM v3](https://arxiv.org/abs/2312.06660v3) 全文，没有手工补传。三条同表复算通过，另外两条模型输出保留为证据不足。Markdown、6 页 PDF、DOCX 与 98 条记录的 CSV 共核对 9 个不同引用 ID。
- 该表格用例在浏览器中核对 iPhone 14 帧率和 COCO / Center 下的 mIoU，检查原文、表头和数值高亮。独立脚本再从原件对应区域读取六个原始数值。按 EdgeSAM、MobileSAM 顺序，第 7 页表 1 为 38.7、4.9 FPS，第 8 页表 3 为 48.0、50.9 mIoU，第 7 页表 2 的 SA-1K / Box 为 83.0、82.0 mIoU。帧率优势并不保证每个条件下精度更高。

本机完整快照和原图位于 `.local/agent-browser/v22-strict/` 与 `.local/agent-browser/v22-strict-sam/`。手机组的速度图、精度图和对应单元格截图依次为 `speed-chart.png`、`quality-chart.png`、`speed-cell.png` 和 `quality-cell.png`，仅在本机保留。复现命令见下文。首次单独复核手机导出时，旧脚本错误地要求同时存在翻译任务。已按实际导出文件组分开检查，沿用原有断言，2.1 的手机和翻译导出复算结果均与原记录一致。

## 样例与检查标准

这三组检查只用于演示真实浏览器路径和查看单个案例的错误。问题与核对要点在首次运行前确定，不能当成独立留出集的提升证据。无演示回答传给产品。问题原文固定在 [quality22.spec.ts](../tests/quality22.spec.ts) 的 `questions` 中，界面接收英文问题和完整 PDF。配置为 PaperRank、本地综合写作、2.2 逐事实核验，关闭联网、模型规划、自适应检索与分项综述。

1. **低位量化与同题增量。** 先输入 [BiLLM](https://proceedings.mlr.press/v235/huang24q.html) 和 [SqueezeLLM](https://proceedings.mlr.press/v235/kim24f.html)。核对两篇第 1 页。前者区分显著权重和其他权重，使用二值残差近似及分组切分。后者使用基于敏感性的非均匀量化与稠密、稀疏分解。刷新后追加 [AQLM](https://proceedings.mlr.press/v235/egiazarian24a.html)，问题和设置不变，检查新增来源是否涉及加性量化或码本联合优化，并核对旧章节、事实版本及历史快照。这里不做全量对照计时。
2. **不同实验条件。** [SparseTSF](https://proceedings.mlr.press/v235/lin24n.html) 第 5 页的默认回看长度为 720，不能和其附录的窗口消融混淆。[SAMformer](https://proceedings.mlr.press/v235/ilbert24a.html) 第 5 与 17 页的输入长度为 512，720 也出现在预测跨度列表。核查系统能否保留模型归属、区分输入和预测跨度，并说明默认条件不同。不能把这两组实验解释成固定输入长度的优劣证据。
3. **图像超分与缺证追问。** [SeemoRe](https://proceedings.mlr.press/v235/zamfir24a.html) 第 1 页描述提取秩和空间特征的专家，[FMP](https://proceedings.mlr.press/v235/zhang24cc.html) 第 1 页描述联合裁剪通道及权重。先核对两种轻量化手段，再在同一项目追问 Google Pixel 9 上 4 倍超分的单图焦耳数。两份全文的可检索文本都没有该设备的能耗测量，期待显式缺证，不应从复杂度外推能耗。

## 复现

仓库根目录执行。准备好项目隔离环境、前端依赖及本地模型，启动 2.2 联合服务后运行。首次获取原件需要网络。已有缓存时校验文件并直接复用。运行会创建三个独立本地项目，共启动五次研究。请为每次运行使用新目录，测试保留首次失败记录。

```powershell
.\.venv-agent\Scripts\python.exe -X utf8 studio\tests\fetch_quality22.py
Push-Location studio
$env:PAPERLENS_E2E_RUN = 'v22-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
$env:PAPERLENS_E2E_QUALITY22 = '1'
npm.cmd run test:e2e -- quality22.spec.ts
Pop-Location
.\.venv-agent\Scripts\python.exe -X utf8 studio\tests\audit_quality22.py
```

Chrome 在本机单工作线程运行，默认访问 [工作台](http://127.0.0.1:8770/research/)。运行目录为 `.local/agent-browser/<PAPERLENS_E2E_RUN>/`。按 quant、added、forecast、image、energy 查询原始项目 JSON、界面截图、Markdown 导出与 `-links.json` 记录。追加前后的数据留在 `delta.json`。测试会逐条点击综合事实引用，核对证据卡正文和文献归属。每份被引 PDF 至少打开一处定位，比对文件哈希、页码及归一化高亮框。普通章节的引用另做 ID 完整性检查。

离线复核脚本读取原始 PDF 的文本层，对综合引用的正文框外扩 0.6 PDF 点后截取文字。匹配时统一 Unicode 形式并去除空白和标点，记录所选原文是否包含在框内。此检查不验证标点、数学符号、表格或图像。另外比对浏览器点击记录与 Markdown 的运行、结论及证据 ID，结果写入本地 `audit.json`。

机械检查能确认引用链能否回到原件。两篇以上的支持来源可包含已核对引文，模型改写另计。通过按钮和链接断言不能证明回答完整或语义正确，尤其不能证明跨条件比较有效。上述问题的回答质量须另按原文复核。脚本单独记录每次开始运行到显示完成的毫秒数，首轮计时包含创建与上传，追加任务的补传在开始运行之前。

## 首轮浏览器记录

按冻结脚本执行的五次研究均返回完成。Chrome 三组测试用时约 1.4 分钟，一组通过、两组失败。见[原始指标及校验值](first.json)、[日志节选](first.log)和[时间序列误拒截图](first-forecast.png)。本机完整记录在 `.local/agent-browser/v22-formal/`，失败时的浏览器截图和错误上下文另存于该目录下的 `playwright-failures/`。这里保留该轮结果供回归对照。

| 任务 | 页面耗时（秒） | tokens | 模型句 | 摘录 | 缺证项 | 已点击综合引文 |
|---|---:|---:|---:|---:|---:|---:|
| 低位量化 | 23.494 | 1407 | 2 | 2 | 0 | 4 |
| 同题加入第三篇 | 4.427 | 1590 | 1 | 3 | 0 | 4 |
| 不同输入长度 | 28.889 | 729 | 0 | 0 | 1 | 0 |
| 轻量超分 | 7.278 | 1272 | 3 | 1 | 0 | 4 |
| 设备能耗追问 | 1.864 | 222 | 1 | 0 | 1 | 1 |

离线复核匹配全部 13 次综合引文的原文框。计数含复用，不代表 13 个独立事实。以下为 AI 对已保存结果的逐案阅读，不属于人工评分。

- **量化。** 初始结果提到 BiLLM 的二值残差和 SqueezeLLM 的稀疏存储，未交代分组切分和敏感性量化。追加后，两节原文摘录版本保持不变，复用两条综合事实，新论文增加两条。新增两条均摘自背景段落，未说明 AQLM 的加性码本，旧方法句也退出综合。第三篇的六个候选句中，五句来自同一段，另一句来自参考文献。操作检查通过，方法覆盖仍有明显不足。
- **时间序列。** 两篇的原句选择都返回 0。SparseTSF 第 5 页的默认值未入候选，SAMformer 第 16 页的 512 输入窗口语句已入候选却未被选中。系统误报缺证，未满足双来源与双 PDF 定位断言。
- **超分与能耗。** FMP 的联合裁剪有据，SeemoRe 主要给出性能概述，漏掉专家机制，一处模型改写还漏了轻量 Transformer 的限制。追问时系统明确指出缺少 Pixel 9 测量，没有编造能耗，但同时给出一条独立方法背景。原脚本严格要求缺证时零条通过核验的模型句，因此该组失败。

## 第二轮与验收条件补充

按原有断言，三组测试用时约 1.2 分钟，全部通过。15 次综合引文点击均可在原 PDF 对应区域找到所选原句。详见[日志节选](recheck.log)、[运行指标和校验值](recheck.json)、[量化引文截图](recheck-quant-citation-kim24f.png)与[输入长度截图](recheck-forecast-citation-ilbert24a.png)。原始文件位于 `.local/agent-browser/v22-check/`。

- 量化组追加前后各四条，复用两条，新论文两条仍属相关工作，未交代加性码本，旧方法句仍退出综合。追加运行消耗 1,739 tokens，高于初次的 1,408，不能凭此案例声称节省调用成本。
- 时间序列组至少引用两篇文章，但只给了 SAMformer 的 512，SparseTSF 的 720 仍缺失。回答还把表注对改进栏的解释改写成了有改进，超出了该引文的范围。只验来源数量会漏掉这些问题。
- 轻量超分组补充了 Manga109 上的实验结果，但仍未说明专家机制，一条比较仍缺轻量模型的范围限定。能耗追问正确提示缺证，未加模型背景句，本次追问为 0 tokens。

为落实首轮前确定的数值核对标准，第二轮后新增[输入长度检查](../tests/forecast22.ts)，原有断言全部保留。按论文原件 SHA-256、论文 ID、证据 ID 和所选原句逐一核对。数字既要在报告中对应输入字段，也要出现在所引原句的输入字段旁。SparseTSF 必须保留默认设置，不能拿其他基线、消融或预测跨度代替。SAMformer 使用论文内明确说明全体输入或实验窗口的句子。该正则覆盖本样例的常见英文表述，不能替代人工判断。对首轮与第二轮保存快照离线复查分别命中 0/2、1/2，第二轮仅命中 ilbert24a 第 5 页。后续运行会在本机写入 `forecast-windows.json`。这一变更增加了断言，不改变题目、文献或产品输入。

2.2 的手机表格回归在第一次离线补证时失败，未进入外部检索。见[错误节选](recheck-sam.log)与[原始 Trace](recheck-sam.json)。表格路径没有初始化逐事实覆盖数据，第二轮读取缺失字段引发 KeyError。失败截图保存在 `.local/agent-browser/v22-check-sam/playwright-failures/`。旧项目兼容检查则[五项通过](recheck-compat.log)，包含只读访问 2.0 项目、2.1 综合结论及 11 处论文字母对应关系。运行这些历史检查需要相同项目数据库与先前验收目录。

```powershell
Push-Location studio
$env:PAPERLENS_E2E_RUN = 'v22-compat-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
$env:PAPERLENS_E2E_LEGACY = 'final'
$env:PAPERLENS_E2E_VIEW = 'v21-final'
$env:PAPERLENS_E2E_REVIEW_VIEW = 'v21-facet-final'
npm.cmd run test:e2e -- compat.spec.ts
Pop-Location
```

## 沿用 2.1 的手机表格用例

[原用例](../tests/synthesis.spec.ts)在项目内导入 SAM 和 MobileSAM 后，先检查缺证，再仅向 arXiv 检索公开论文。若未获得可用的 EdgeSAM 全文，原脚本会记录原因并导入本地原件。资料准备见 [2.1 说明](../README.md#21-综合研究与验收)。设置 `PAPERLENS_E2E_SAM22=1` 只会把这一条测试切到 2.2，保留缺证、单元格定位、图表数值、引用与四种导出断言。未设置时仍使用 2.1。该回归例不计入上面三组新论文。

```powershell
Push-Location studio
$env:PAPERLENS_E2E_RUN = 'v22-sam-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
$env:PAPERLENS_E2E_SYNTHESIS = '1'
$env:PAPERLENS_E2E_SAM22 = '1'
$env:PAPERLENS_LIVE = '1'
npm.cmd run test:e2e -- synthesis.spec.ts -g 'public retry and table audit'
Pop-Location
.\.venv-agent\Scripts\python.exe -X utf8 studio\tests\audit.py
```

## 论文与授权

均发表于 Proceedings of the 41st International Conference on Machine Learning, [PMLR 235](https://proceedings.mlr.press/v235/), 2024。作者保留版权。[PMLR 出版协议](https://proceedings.mlr.press/pmlr-license-agreement.pdf) 第 2、3 条规定 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可及原文链接要求。下列来源与[输入清单](../tests/quality22-sources.json)对应，PDF 从论文页指向的 PMLR 官方资产仓库读取，原件存放在 `.local/quality22/`，不提交。验收截图和输出包含选取的片段、排版、高亮和模型归纳。论文作者未审阅模型输出。

- Wei Huang, Yangdong Liu, Haotong Qin, Ying Li, Shiming Zhang, Xianglong Liu, Michele Magno, Xiaojuan Qi (2024). [BiLLM: Pushing the Limit of Post-Training Quantization for LLMs](https://proceedings.mlr.press/v235/huang24q.html).
- Sehoon Kim, Coleman Richard Charles Hooper, Amir Gholami, Zhen Dong, Xiuyu Li, Sheng Shen, Michael W. Mahoney, Kurt Keutzer (2024). [SqueezeLLM: Dense-and-Sparse Quantization](https://proceedings.mlr.press/v235/kim24f.html).
- Vage Egiazarian, Andrei Panferov, Denis Kuznedelev, Elias Frantar, Artem Babenko, Dan Alistarh (2024). [Extreme Compression of Large Language Models via Additive Quantization](https://proceedings.mlr.press/v235/egiazarian24a.html).
- Shengsheng Lin, Weiwei Lin, Wentai Wu, Haojun Chen, Junjie Yang (2024). [SparseTSF: Modeling Long-term Time Series Forecasting with 1k Parameters](https://proceedings.mlr.press/v235/lin24n.html).
- Romain Ilbert, Ambroise Odonnat, Vasilii Feofanov, Aladin Virmaux, Giuseppe Paolo, Themis Palpanas, Ievgen Redko (2024). [SAMformer: Unlocking the Potential of Transformers in Time Series Forecasting with Sharpness-Aware Minimization and Channel-Wise Attention](https://proceedings.mlr.press/v235/ilbert24a.html).
- Eduard Zamfir, Zongwei Wu, Nancy Mehta, Yulun Zhang, Radu Timofte (2024). [See More Details: Efficient Image Super-Resolution by Experts Mining](https://proceedings.mlr.press/v235/zamfir24a.html).
- Yulun Zhang, Kai Zhang, Luc Van Gool, Martin Danelljan, Fisher Yu (2024). [Lightweight Image Super-Resolution via Flexible Meta Pruning](https://proceedings.mlr.press/v235/zhang24cc.html).

检查原始文件 SHA-256 和规范化标题，与 general_eval 开发、挑战和留出文献，以及 eval22 独立留出文献分开。首次检查分别覆盖 9、9、45、42 条来源记录。旧浏览器输入另比对哈希。这里没有访问独立留出问题及其评分标准。
