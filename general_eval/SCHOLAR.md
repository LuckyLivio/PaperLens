# ScholarQA-CS 小规模独立核查

此子集包含来自 [ScholarQABench / OpenScholar](https://github.com/AkariAsai/ScholarQABench) 的数据，遵循 [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/)。上游数据与代码的许可证不同。

## 固定口径

从[固定版本的 110 条配置](https://github.com/AkariAsai/ScholarQABench/blob/95e6fc52b0a8a0ce0a74956029991e3bb00c38b9/data/scholarqa_cs/test_configs_snippets.json)中，按主题选取零起始序号 0、32、39、62、108。涉及 Python 类型推断、基于本体的摘要、引文图、机器人规划和主动学习。选择早于检索与模型运行。保留五条原题、原 case ID、22 个专家评分项及权重和长度等配置，去掉示例文献片段及标注者信息。选择偏向非敏感的计算机问题，不代表整体难度。

仅向系统提供 `topic` 与本题检索池。专家按项核查时，可将达标项权重之和除以本题各项总权重 0.6，得到内容覆盖率。逐项保留依据及判定者类型，未核查应记为缺失。这里未使用官方裁判，也未评定官方长度、引用等剩余权重。本地 `metrics.score` 不适用于这五题。此子集与自建 60 题分开报告。

## 检索证据

[来源报告](../artifacts/general_eval/scholar_sources.json)记录了原始查询、返回顺序、失败、耗时、筛选原因、选中标题、原文地址和摘要指纹。按题面改写短检索式，经 PaperLens MCP 的 `literature_search` 并发访问 arXiv 与 Crossref。每次最多返回 16 个候选，按实际返回顺序去掉无摘要记录和重复项，取前 8 篇。不足时最多追加一次检索。规范化标题、ID 和有值的 DOI 在五题间以及自建开发和留出库中去重，改名的同源工作仍可能保留。

初次运行共 5 次检索、10 个外部请求、0 次缓存命中，累计 66.37 秒。4 次 Crossref 读取超时。每题仍取得 8 篇，合计 39 篇来自 arXiv，1 篇来自 Crossref。按真实检索结果保留偏题记录，例如本体与摘要题中包含只研究信息抽取的论文。仅使用摘要，未验证全文。专家标准来自 2024 年，部分检索结果发表于其后。

## 本地复现

在仓库根目录执行以下命令。第一条在上游数据哈希与指定版本一致时生成题目。第二条验证本地语料，若尚未建立就回放检索并按清单核对 ID、标题和摘要。不一致时按版本号或 DOI 复查，无法还原会报错。后续检索服务可能更改收录或元数据。

```powershell
.venv-agent\Scripts\python.exe -X utf8 -m general_eval.scholar
.venv-agent\Scripts\python.exe -X utf8 -m general_eval.find_scholar
.venv-agent\Scripts\python.exe -X utf8 -m pytest -q general_eval/test_scholar.py
```

本次在独立临时目录回放成功，语料 SHA-256 为 `78d158db07dbd77dc4f1da06414e635aa1199f9b2c59f3b07517f5d2cf929cd3`。含摘要的 `.local/agent21/scholar_corpus.jsonl` 仅供本地研究使用，不纳入版本库。使用结果前按条核对原始许可。
