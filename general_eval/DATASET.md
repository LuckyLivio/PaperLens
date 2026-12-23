# 跨领域多论文评测数据

这组测试检验英文证据检索、跨篇事实覆盖和引用关联。每个问题都对所属分组的**全库**检索。留出库共 45 篇，不给系统预选命中文献。语料由公开摘要与 PDF 抽样文本组成。真实联网检索另见 [ScholarQA-CS 小规模核查](SCHOLAR.md)。

## 先确定证据，再提出问题

按论文和具体主题划分开发与留出组。先从论文选取可逐项定位的事实，编写英文问题和核查要求，然后在本地构建数据时强制检查目标短语、来源文献和页码。负例要求在给定材料内拒绝推断，如从不同实验估算同条件下的耗电量。每个问题有独立任务，没有将同一句话的改写重复计数。标注由 AI 辅助完成，未经过独立人工审定。每个主题中多个问题复用论文，不能将同主题结果视作统计独立。

| 分组 | 主题 | 论文 | 摘要句 | PDF 块 | 双篇有据 | 三篇有据 | 缺证 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 开发 | 3 | 9 | 67 | 44 | 8 | 2 | 2 |
| 留出 | 15 | 45 | 216 | 349 | 38 | 12 | 10 |

开发组为剪枝、机器人和保形推断。留出 60 题分布为 NLP 16、计算机视觉 12、系统与数据库 12、声学 8、科学计算 4、机器学习 4、天文 4。包含比较 13、综述 12、事实 11、数值 7、错误前提辨别 7、缺证拒答 10。各题的明确支持点合计 131 个，其中摘要 97 个，PDF 实页 34 个。留出年跨度 2017 至 2026，27 篇为 2023 年发表，时间分布偏斜。详见[数据指纹和完整分布](../artifacts/general_eval/dataset.json)。

## 取样和署名

每篇的原作者、出版物、原始链接列于[书目](SOURCES.md)。依据 [PMLR 出版协议](https://proceedings.mlr.press/pmlr-license-agreement.html)、[ACL 2016 年后出版物条款](https://aclanthology.org/faq/copyright/)和 [JOSS 论文条款](https://joss.theoj.org/about)，所选论文文本按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 标明来源与改动。JOSS 年份和作者取自期刊元数据，标题和 DOI 核对 PDF。保留 `pdf_url` 和原始 PDF 的 SHA-256。PDF 文件仅缓存到本地。

PMLR 网页和 ACL XML 的摘要分句以 `page=0` 标记，不能跳作第一页。另对 PDF 取首页、第 2 页、第 4 页、居中页及尾页，去重后每页保留首个合格文本块，缺少独立摘要的 JOSS 每页最多保留五块。正文页从 1 开始，选块和断行清洗规则见 [corpus.py](corpus.py)。例如 `test-16` 对应两篇论文的第 25 页补充示例与第 8 页图注。

留出文献中的 33 篇有左右分栏文本，18 篇至少 16 页，39 篇有 Figure 1、31 篇有 Table 1 标志，24 篇提及附录或补充材料。标签来自版面几何或全文正则匹配，存在漏识别和误报。仅处理文字，不能用这些数量宣称已验证图片识别、表格数值抽取、所有附录或全文阅读。

## 自动评分的含义

只传入 `topic` 与对应 `*_papers.jsonl`。禁止将题型、分组标签、目标事实、参考文献 ID 或评分要求传给待测系统。按系统实际返回的全局顺序调用 [score(question, evidence, insights)](metrics.py)，证据正文须可在同文献同页的文本块定位。以下指标均为自动近似，无法替代人工语义核查。

| 输出 | 分子与分母 |
| --- | --- |
| mrr、recall_at_5/10 | 首条命中目标的倒数排名，前 5/10 条找回目标事实的比例。命中须在指定文本块中找到原锚点。 |
| paper_recall、evidence_recall | 结果中正确来源篇数或命中目标数，除以相应参考总数。 |
| answer_recall、cited_recall | 回答中出现锚点或预设别名的目标比例，后者另要求同条陈述关联正确原文。 |
| citation_coverage、citation_support | 含至少一条可定位引用的陈述比例，以及文本支持代理通过比例。代理要求完整子串或至少 3 个内容词、词集合重合率至少 60%、提取到的数字不越界且陈述含否定词时引文也有否定词。 |
| target_precision | 与明确回答目标对应的引用链接除以全部引用链接。非目标但合理的补充信息不会得分。 |
| conflict_detected | 错误前提题中至少有一条陈述命中并引用参考事实，且标记冲突、证据不足或含否定词。单独给出冲突标签没有分数。 |
| correct_refusal、complete | 缺证须显式给出不足状态且无其他状态，空响应不给分。其余题要求每个目标均被回答并对应引用，错误前提题还须命中冲突代理。 |

普通题统计非空的 `supported` 陈述，错误前提题还纳入非空的 `conflict` 和 `insufficient` 陈述。无分母记为 null。报告时应同步列出完成率、拒答率、目标召回与分母，避免仅在少数回答上解释精度。锚点匹配会漏掉正确改写，也可能接受错归属、单位错配或语义相反的回答。否定词可能来自直接摘录。冲突题检验对不成立的概括或前提的辨别，未证明论文之间存在同条件的实证矛盾。不得把自动目标覆盖率解读成开放问题的真实答案准确率。

## 复现

仓库根目录，使用项目已有的 Python 3.12 环境、PyMuPDF 1.26.3 和 Beautiful Soup 4.15.0。只做离线校验时运行前两行。重建会在本地重新写入语料 JSONL，建议在独立检出目录运行。

```powershell
.venv-agent\Scripts\python.exe -X utf8 -m general_eval.audit
.venv-agent\Scripts\python.exe -X utf8 -m pytest -q general_eval/test_data.py general_eval/test_scholar.py
foreach ($split in 'dev','test') {
  .venv-agent\Scripts\python.exe -X utf8 -m general_eval.corpus $split
  .venv-agent\Scripts\python.exe -X utf8 -m general_eval.questions $split
}
.venv-agent\Scripts\python.exe -X utf8 -m general_eval.audit --verify-pdf
```

最后一行逐篇重新解析缓存 PDF 并比对整条记录，同时核对固定文件指纹。来源修订、软件版本或分句策略变化导致不一致时须保留原数据并记录差异。仅允许在开发组检查和调整系统，留出组用于冻结后的最终测量。
