# ScholarQA-CS · 2.2 同来源回归

沿用 [2.1 试点](../general_eval/SCHOLAR.md) 中选定的 5 道题及各自的 8 篇摘要。该组已用于早期试点，只能观察同来源变化。它不提供新的独立留出结论。未重检、扩库、去掉偏题记录或读取论文全文。

## 输入

从现有本地缓存读取 40 篇摘要，按 [pilot21.py](../general_eval/pilot21.py) 的顺序调用同一 abstract_cards 函数。按[清单](scholar22_manifest.json)检查问题、语料、论文 ID、顺序和证据 ID 指纹。共 345 个摘要块，页码均为 0。原文和许可见[检索清单](../artifacts/general_eval/scholar_sources.json)。出于各论文许可考虑，摘要正文仅保留在原缓存。

| 题号 | 主题 | 论文 | 摘要块 | 专家项 |
| --- | --- | ---: | ---: | ---: |
| scholar-000 | Python 类型推断 | 8 | 83 | 5 |
| scholar-032 | 本体与文本摘要 | 8 | 75 | 6 |
| scholar-039 | 引文图与语言模型 | 8 | 68 | 4 |
| scholar-062 | 机器人任务规划 | 8 | 54 | 4 |
| scholar-108 | 主动学习与微调 | 8 | 65 | 3 |

在仓库根目录用以下命令检查输入。若缺少 .local/agent21/scholar_corpus.jsonl，按[试点复现步骤](../general_eval/SCHOLAR.md)单独还原。来源变化会中断检查。

~~~powershell
.\.venv-agent\Scripts\python.exe -X utf8 -m eval22.scholar22
~~~

~~~python
from eval22.scholar22 import batches, corpus, rubrics

for papers, pool, question in batches():
    topic = question["topic"]
    # 每次只对本题的 papers、pool 运行，不送出评分项。

papers, pool, questions = corpus("scholar-039")  # 单题，questions 为列表
expert_items = rubrics()  # 仅在生成结束后按题号核查
~~~

无参数调用 corpus() 返回整个清单三元组，仅供清点。若将 40 篇合在一起检索，会改变原始比较条件。

## 评分边界

[原始五题](../general_eval/scholar_cs.jsonl)含 22 个专家内容项、权重和 case ID，摘自 [ScholarQABench / OpenScholar](https://github.com/AkariAsai/ScholarQABench/tree/95e6fc52b0a8a0ce0a74956029991e3bb00c38b9)，遵循 [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/)。逐题内容覆盖率为达标权重之和除以该题总内容权重 0.6。未审核项保持缺失，不视为零分。该核查不含官方长度、专业性、引用或摘录评分，不能与官方成绩直接比较。此文件只记录输入与复核方法。
