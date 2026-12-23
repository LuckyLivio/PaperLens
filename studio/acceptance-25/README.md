# PaperLens 2.5 浏览器验收协议

[首轮验收结果及原始证据](first/REVIEW.md)另列。以下预登记内容保持原样。

## 输入和约束

这是独立于调参与留出实验的三组工作台验收。题目、来源、传入次序及下列核查点均在推理前确定。由 AI 助手阅读英文原文并制定判据，无人工专家标注。只发送自然语言题目和完整的 PDF 文件。开本地增强、矩阵和 PaperRank，关闭模型规划、旧分项综述、自适应检索和联网。不得将本文件、评分要点或摘要页的题外信息传给推理程序。

- [任务原文](../tests/quality25-cases.json)及[来源、作者、页数和文件指纹](../tests/quality25-sources.json)。8 篇 ICML 2025 论文共 148 页。按 [PMLR 出版协议第 2 条](https://proceedings.mlr.press/pmlr-license-agreement.html)以 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可使用。在项目本地下载官方 PDF，只将部分文本、页面截图与评审记录用于软件验收。原文归各作者，截图及摘录可能有裁剪、断行与规范化。
- 论文主题避开旧实验和本轮开发、留出主题。程序核对 2.1 至 2.4 各正式论文集、开发集及历次示例的标题或 PDF 指纹。题材和论文家族由本轮三组数据负责人分别核对。不能排除通用组件重叠或预训练接触过文章。
- 界面流程、证据定位、语义正确性分别报告。逐项对照最终可见的核验通过结论与实际引用的同篇原文段落或表格，允许等义表述，准确摘录注明。部分成立、数字脱离条件、错归因、被拒陈述、无法定位的内容计零。方法名与数据集可由明确的列标题或引用范围补足。B1 和 C6 属于跨来源判断，需明确回答且能结合相应原文复核，单纯没有排序或遗漏答案不算。每项 1 分，18 分为 3 道原题的要点总数。每组所有要点均达标且无错误或误导才算完整。

## A　推测解码综述及增量

按 [QuantSpec](https://proceedings.mlr.press/v267/tiwari25b.html)、[RAPID](https://proceedings.mlr.press/v267/chen25s.html)、[BanditSpec](https://proceedings.mlr.press/v267/hou25h.html) 顺序导入。问题要求解释每种方法在推理中改动的环节、使用的信息以及机制分工。

| 要点 | 原文检查 |
|---|---|
| A1 | QuantSpec 第 1、2、5 页。草稿共享目标架构，使用 4 位权重与分层量化的 KV 缓存。两项量化都要说明。 |
| A2 | 第 5–6 页。草拟只加载上层 4 位，验证利用上下两部分重建更高精度表示。 |
| A3 | RAPID 第 1、3 页。草稿模型使用检索得到的较短上下文，为长上下文目标模型提议候选。 |
| A4 | 第 3–4 页。利用检索草稿分布更新目标分布、影响验收或传递知识，区别于仅截短输入。 |
| A5 | BanditSpec 第 1–2 页。生成过程中无需预先训练就能在线选择解码超参数配置。 |
| A6 | 第 1、4–6 页。把配置选择建模为多臂老虎机，使用相应反馈或给出文中至少一种具体策略。 |

先运行前两篇、重开项目、原题追加第三篇，比较三篇增量与相同问题和输入顺序下的三篇全量重新生成。再从项目中删除第三篇，重跑并与首轮两篇对照。三篇增量版作为 A 的主结果，其余为诊断。两篇版按 A1–A4，三篇版按 A1–A6。分别记录答案语义要点、实际引文位置和误归因、触顶、调用量、耗时。旧事实的 ID、版本、文本、引用及通过状态未变且标记复用才计原样保留。旧章节单独计，不以条数推断语义一致。删除后当期报告及矩阵不能含所删来源及其证据，旧版本仍可访问。一次对照不外推普遍节省比例。

## B　超分辨率模型的错误前提

比较 [FluxSR](https://proceedings.mlr.press/v267/li25a.html) 与 [VARSR](https://proceedings.mlr.press/v267/qu25h.html)。问题询问二者在推理时是否都以多步扩散作为主生成流程，并要求解释各自的步骤。

| 要点 | 原文检查 |
|---|---|
| B1 | 明确否定共同前提，分别给出两篇的推理机制依据。 |
| B2 | FluxSR 第 1 页。推理使用一步扩散生成，而非沿用教师多步采样。 |
| B3 | 第 1–3 页。使用流轨迹蒸馏，从多步流匹配模型得到一步超分辨率模型。 |
| B4 | VARSR 第 1、4 页。以视觉自回归的下一尺度预测为主干，分尺度生成离散 token。 |
| B5 | 第 1、4 页。低分辨率条件以前缀 token 提供。 |
| B6 | 第 1、4 页。扩散细化器预测量化残差，不能说 VARSR 完全不含扩散。 |

## C　视觉跟踪实测表格及可比性

三篇来源为 [MOTE](https://proceedings.mlr.press/v267/galoaa25a.html)、[S2-Track](https://proceedings.mlr.press/v267/tang25p.html) 和 [运动提示跟踪](https://proceedings.mlr.press/v267/zhao25e.html)。使用 Poppler 以 144 dpi 渲染目标表，逐行对照表头和原始数字，另以 [PyMuPDF 定位脚本](../tests/fetch_quality25.py)核对相应物理页。题目要求保留原实验条件并判断能否作直接排名。

| 要点 | 原文检查 |
|---|---|
| C1 | 第 8 页表 3。SportsMOT 三个序列、零样本，MOTE 行的 MOTA 为 45.7。需指明零样本 SportsMOT。 |
| C2 | 同一行 FPS 为 22.2，不可把其他部署条件的帧率带入。 |
| C3 | 第 7 页表 2。nuScenes 测试集、S2-Track-F 的 ViT-L 行，AMOTA 为 0.663。须正确关联骨干和数据划分。 |
| C4 | 同一行 MOTA 为 0.554，不能挪用上一行 V2-99 的 0.547。 |
| C5 | 第 7 页表 3。OSTrack 加 MPT、批量 128 的 FPS 为 86。不能用上一行的 94 或另一种基础模型的 26。 |
| C6 | 不同数据集、任务或计时条件无法支撑直接排名，需要指明实质性差异。 |

## 运行及复验

本地服务已启用 2.5 增强，浏览器使用 Chrome 和单个 Playwright worker。先完成同设备的其他 GPU 运行，再从项目根目录执行。测试生成的工作区和截图写入忽略目录，已生成的运行名不能复用。

~~~powershell
.venv-agent/Scripts/python.exe -B -X utf8 studio/tests/fetch_quality25.py
$env:PAPERLENS_E2E_RUN = 'v25-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
$env:PAPERLENS_E2E_QUALITY25 = '1'
Push-Location studio
npm.cmd run test:e2e -- quality25.spec.ts
Pop-Location
.venv-agent/Scripts/python.exe -B -X utf8 studio/tests/audit_quality23.py $env:PAPERLENS_E2E_RUN --version 25
.venv-agent/Scripts/python.exe -B -X utf8 studio/tests/verify_exports23.py $env:PAPERLENS_E2E_RUN --version 25
~~~

逐条点击报告和证据矩阵，检查引文来源、页码和归属，打开 PDF，核对原页与高亮框。检查每轮导出的 Markdown、PDF、DOCX 和 CSV 是否可重开、运行 ID 和证据关系是否一致。若未能打开某篇的引文，明确记录缺口。未出现的实验值不计分，不能用预登记的答案替代现场结果。
