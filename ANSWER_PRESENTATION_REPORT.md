# PaperLens 阅读答案与原文定位验收

2026-12-04，在包含 MinerU GPU 修复的 `7faaf86` 上开发。正式工作台在 `http://127.0.0.1:8765` 运行。版本标签 `v1.0.0` 仍指向 `63ccbb8`。

## 用户现在看到什么

搜索结果顶部先显示英文关键摘句。原文明确列举多个要点时，逐项展示并附上完整引句。页码按钮跳转到真实 PDF 块，展开 Full context 可见带标记的完整段落、章节及其原始检索排名。多个独立片段各自保留引用。抽取依据不足时显示“找到相关段落，尚不能据此完整回答。”，仍可点击下方证据。单句直接作答时，页面标注 Original excerpt，让同一句同时承担答案和引文的作用。

| SAM 问题 | 修改前 Precision、组装关闭 | 最终同配置 |
|---|---|---|
| 三个主要组件 | 第 5 页 §3 原排名第 1，组件嵌在整段架构说明中 | 三行可直接数清的 **an image encoder / a flexible prompt encoder / a fast mask decoder**，共用第 5 页的完整原句 |
| 如何处理歧义提示 | 第 2 页 Introduction 原排名第 1，接口与 DOM 全文一致。在 1366×768 首屏，关键词位于纵向 807–822 像素 | 首屏直接看到 **predict multiple masks for a single prompt**，同句保留衬衫与穿衣人的例子。点击定位第 2 页 |

两题在三种模式下均完整。Quick 选用的原段分别排第 2、第 6。两题另按用户已打开的 Chrome 内容区域 **1920×911** 实测，答案均在首屏。[修改前记录](artifacts/answer-presentation/browser/before.json) · [组件题截图](artifacts/answer-presentation/browser/final/after-A2-source.png) · [歧义题截图](artifacts/answer-presentation/browser/final/after-A3-source.png) · [当前窗口记录](artifacts/answer-presentation/browser/final/actual-window.json)

## 抽取与溯源

答案层 `extract-v2` 从当前返回排名的前 8 个段落中选择原句、相邻限定句或连续条目。Quick 使用问题词、原始排名、数字及列举结构。Precision 复用工作台已加载的 Qwen3-Reranker，对至多 24 个短候选联合评分。列表恢复保留换行与全局条件，引用索引、图号与实际计量值分别处理。已有段落检索、PaperRank 权重及排名完整保留。

每条摘录记录段落 ID、原排名、Unicode 字符起止、原句、章节和来源块。证据卡按字符范围标记，PDF 按原解析块高亮，支持逐页跳转。缓存键涵盖文档内容、候选版本、问题、方法、模型配置、组装策略、返回数量及答案层版本。抽取异常保留已排序段落，重试可重新抽取。此次交付英文原文摘取，未实现中文生成。

## 45 次最终浏览器验收

先从文献库三份原始 PDF 的文本层、页码和文本块冻结 15 道题的参考要点，再进行测试。Playwright 在本机 Edge 串行选文献、输入问题、切换模式、搜索、读取页面、展开上下文并点击来源。覆盖 1366×768 与 1920×1080。内容判定由 AI 对照冻结参考逐项审阅，对象、数量、条件和因果关系都计入判断。此集合属于已知开发回归，未计入独立测试、本人自采或训练模型指标。

| 配置 | 功能通过 | 完整回答 | 部分回答 | 未回答 | 待核验 |
|---|---:|---:|---:|---:|---:|
| Quick，组装关 | 15/15 | 9 | 0 | 6 | 0 |
| Precision，组装关 | 15/15 | 11 | 2 | 2 | 0 |
| Precision，组装开 | 15/15 | 11 | 2 | 2 | 0 |
| **合计** | **45/45** | **31** | **4** | **10** | **0** |

45 次均可在首屏读到关键答案或不足提示。共检查 59 次来源跳转（含跨页与不足时的候选），按实际 PDF 图层坐标回读文字后，55 个最终答案条目的摘录全部可在对应原文区域找到。另一个复合问题同时引用原排名第 2 和第 5 的两个不同段落，分别验证了高亮。该附加用例展示来源定位，数据规模部分只提到了掩码数。[45 条逐题速查](artifacts/answer-presentation/results.md) · [完整记录、原文依据、坐标及耗时](artifacts/answer-presentation/results.json) · [冻结参考](artifacts/answer-presentation/reference.json) · [多来源实例](artifacts/answer-presentation/browser/final/additional-multiple-sources.png)

**真实失败。** DINOv2 数据量题三种模式都摘到第 8 页的 142 million，数字属于同源随机对照集，无法证明 LVD-142M 本身的规模。MobileSAM 的可选微调题中，Precision 选中第 3 名的“为简便省略”，漏掉师生嵌入对齐这一原因。原首条段落已含有效解释。DINOv2 去重题的 Precision 摘句缺少评测集这一限定。10 次未回答中，2 次显示不足提示，其余 8 次显示了真实但不支持所问关系的摘句。组装开关在这 15 题上的分项计数相同。[14 条不足或存疑记录及代表截图](artifacts/answer-presentation/browser/final/review-cases/index.json)

首轮 45 次后修复了编号条目的点号、跨行续文及句尾引文与后继块粘连，另以通用测试检查否定、条件、单位和不足时的降级。最终完整重跑 45 次。MobileSAM 的 MSE 摘句在三种模式下都去掉了原解析中粘到句尾的页脚。以上计数仅采用最终一轮。[首轮记录](artifacts/answer-presentation/browser/initial/queries.json)

## 实测耗时

下表单位为毫秒，取最终每组 15 次的中位数。拒绝提供摘句的查询也计入。45 次在新服务进程中均未命中整份结果缓存，可复用现有文档向量。浏览器时间从测试开始操作搜索按钮至结果区可读。服务端“检索”含原有段落检索及相应重排，“答案”单独计量抽取与短候选评分。准备阶段另记在逐题 JSON 中。

| 配置 | 检索与段落重排 | 新增答案整理 | 浏览器可读 |
|---|---:|---:|---:|
| Quick，组装关 | 7.63 | 1.94 | 53 |
| Precision，组装关 | 447.19 | 149.17 | 649 |
| Precision，组装开 | 476.78 | 148.58 | 703 |

冷进程下首个 Precision 查询浏览器耗时 7.91 秒。追加重复查询两次均命中完整结果缓存，服务端 3.82 / 3.80 毫秒，浏览器 52 / 45 毫秒。另用独立空 SQLite 向量缓存测量 Ready 原段首次索引，SAM、MobileSAM、DINOv2 分别耗时 2.593、1.878、2.294 秒，另计编码器加载 4.780、4.323、5.192 秒。这些是正文和标题索引计时，未触发 PDF 重新解析。[索引记录](artifacts/answer-presentation/timing) · [重复查询记录](artifacts/answer-presentation/browser/final/repeated-cache.json)

## 复现与运行状态

在项目根目录的 PowerShell 中执行以下命令。重放使用独立输出目录。已审阅答案或来源发生变化时，合并脚本会要求重新核验该条。

```powershell
.\.venv-parser\Scripts\python.exe scripts/verify_answer_presentation.py --reference-only
$env:PAPERLENS_E2E_RUN = 'local-replay'
node frontend/tests/answer-presentation.e2e.mjs
node frontend/tests/answer-presentation-cache.mjs
node frontend/tests/answer-presentation-sources.mjs
node frontend/tests/search-supersession.e2e.mjs
.\.venv-parser\Scripts\python.exe scripts/verify_answer_presentation.py --queries artifacts/answer-presentation/browser/local-replay/queries.json
```

排序环境 83 项测试、解析环境 5 项测试、前端 9 项测试均通过，前端生产构建成功。初次把解析套件也放在排序环境中运行时，表格测试因该环境未安装解析依赖 `nh3` 失败，随后按项目既有双环境执行。额外的真实浏览器乱序测试覆盖输入法连续提问、切模式、切组装及切文献，4 项通过。正式服务使用 Standard、GPU 解析配置，5 篇原有文献均保持 Ready。[请求乱序记录](artifacts/answer-presentation/browser/final/request-ordering.json)

个人课程自采的论文和证据仍需本人逐题核验。以上页面运行、来源检查和 AI 辅助内容判定均已完成，未操作“本人已核验”标记。
