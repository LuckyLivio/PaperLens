# PaperLens Agent 2.5 封存留出集

本集检验在**共同提供的论文池**内查找、综合和逐项引用的能力。问题往往点名方法、数据集或表格。它不测互联网选文能力、开放域问答、图像 OCR 或中文效果。独立编题代理先读公开原文，再写题目、必要事实、允许的别名和核对规则。编题过程中未读参评系统输出。这是 AI 辅助标注，无人工专家背书。

## 数据和隔离

- 34 篇英文原文来自 [JOSS 与 PMLR](SOURCES.md)，授权、署名与改动见 [NOTICES.md](NOTICES.md)。17 篇软件短文，17 篇会议论文。原件共 430 页，其中 8 篇至少 20 页，最长 38 页。正文和补充材料保留了 371 页可提取文字，包括表格的文本层。分块数为正文 2,016、附录 1,086、出版方网页摘要 39。空白页、页眉、部分前置材料及参考文献不作为检索目标。
- 共 14 组，各 4 至 5 题。每篇论文只属于一组。选题按研究任务与论文族隔离，排除了过于接近历史研究问题的候选组。还核对了过往评测、开发集、Scholar 资料和浏览器样例中 399 个不同的规范化标题、381 个历史问题和 1,585 个 QASPER 标题指纹。对可用的 ID、DOI、标题和 PDF 摘要值做精确去重。无法排除相近领域的通用概念重叠或预训练记忆。
- 共 65 题，其中综述 14、比较 14、错误前提 10、数值 9、事实 9、缺证 9。有据题 56 道，50 道涉及两篇，6 道涉及三篇。每道综述至少需要覆盖四个指定事实。全部 182 项参考事实中 164 项来自正文，18 项来自附录，包括 28 个按原始行列定位的表格数值。题目在组内共享资料，组间差异及区间估计应按主题处理。
- 缺证题要求具体的同条件比较或联用实验。标注范围仅为给定语料。审核包括阅读相关方法和实验段，以及对整个论文池做共同出现检查。两处共同出现仅为同名参数或引用另一方法。代码对这些例外单独检查，不能从未命中关键词推断全世界都无此结果。

## 使用边界

仅从 `papers.jsonl` 构建无标签候选池。评测时给工作流的题目字段限于 `topic`。禁止以题号、题型、组、标注或定位数据引导检索、生成和核验。不要在留出集调参或照着第一次输出修改同义词。

`annotations.txt` 按顺序记录组、题型、问题、语义核对要求和逐项标注。`a`、`b`、`c` 按 `sources.py` 中组内顺序指定论文，块号从 0 起，可用 `@2` 指定块内第二次出现。每项目标以原文短语开头，分号分隔预先允许的表达，`~` 后为带条件的参考事实。`questions.jsonl` 是评分输入。`locators.jsonl` 记录从 1 起算的物理页、从 0 起算的块内字符半开区间和引文指纹。表格另列同页标题及数据所在块、表号和原文词坐标。每组坐标前三个词依次对应行标、数值和列标，坐标单位为 PDF 点，原点为页面左上角。若同页出现同一数值多次，还核对所选词在 PDF 文本流中的次序。

沿用 [原评分器](../../general_eval/metrics.py)。整题代理指标要求所有参考目标均匹配文字和对应出处，错误前提题还需带依据的反驳，缺证题须明确拒答。代理指标可能误罚新同义词，也可能误收带有目标词但语义、单位或归属错误的断言。独立语义检查须逐条核对 `atom`、`rubric`、表头和原句，不把关键词匹配或引用存在当作语义正确。跨条件直接排名和全部答对分开判定。原句摘录与生成分开报告。

## 复核

从仓库根目录、项目 `.venv-agent` 环境运行。首次封存时使用 PyMuPDF 1.26.3 和 Beautiful Soup 4.15.0。

```powershell
.\.venv-agent\Scripts\python.exe -B -m eval25.heldout.audit
.\.venv-agent\Scripts\python.exe -B -m eval25.heldout.verify_oracle
```

第一条离线重建标注和定位，检查历史隔离与 `manifest.json` 中的 SHA-256。第二条只用参考事实测试原评分器的接口，逐一把每个引用换成同题另一篇论文，并检查缺证题的明确拒答和空白对照。这些是标注一致性检查，不产生模型成绩。

需要逐页复核原件时运行以下命令。若项目专用缓存 `.local/agent25/heldout` 不完整，将从公开出版方和 JOSS 固定提交下载缺失的页面及 PDF。JOSS 的动态 Atom 检索结果用 `joss_records.json` 固定元数据和当时的响应摘要。重建会检查 PDF 首页 DOI 或 PMLR 文章页链接，并校验原件指纹、引文和表格坐标。若来源漂移，程序报错并保留封存内容。

```powershell
.\.venv-agent\Scripts\python.exe -B -m eval25.heldout.audit --rebuild
```

## Scope in English

This is a source-first, AI-annotated, closed-corpus benchmark with 65 questions in 14 disjoint paper groups. All answerable questions require multiple papers. The reference-link and wrong-source tests check the scoring interface only. Use the full candidate pool, pass only the question text, preserve the frozen labels, and report semantic review separately from lexical completion.
