# PDF 表格的提取与核对

## 复现

在项目根目录使用工作台独立环境，执行下列命令。第一条通过现有文献 MCP 接口按 arXiv 版本号下载，存在同名文件时只核对 SHA-256，不覆盖。后两条在本地运行，无需服务、GPU、密钥和模型。若本地没有公开 PDF，pytest 会跳过对应论文的回归项。

~~~powershell
.\.venv-agent\Scripts\python.exe -m scripts.agent_table_demos
.\.venv-agent\Scripts\python.exe -m pytest -q tests/test_research_tables.py
.\.venv-agent\Scripts\python.exe -m pytest -q tests/test_agent_evidence.py
~~~

下载目录为 `.local/agent-demos/`。论文版权归各自权利人。请按来源页许可使用，仓库仅保留下载程序、校验值与测试断言。

| 文件 | 版本与出处 | 来源页许可 | SHA-256 |
| --- | --- | --- | --- |
| SAM.pdf | [2304.02643v1](https://arxiv.org/abs/2304.02643v1) | [arXiv 非独占分发许可](https://arxiv.org/licenses/nonexclusive-distrib/1.0/) | c6ca524e47200c3e542587ca76ac1dbc89cc67340f948c819250d16fdbd90cfb |
| MobileSAM.pdf | [2306.14289v2](https://arxiv.org/abs/2306.14289v2) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) | 499874fda6321c8e9171e9bceadc5b26bb0d5584396b56d6376173033e2e2f6d |
| EdgeSAM.pdf | [2312.06660v3](https://arxiv.org/abs/2312.06660v3) | [arXiv 非独占分发许可](https://arxiv.org/licenses/nonexclusive-distrib/1.0/) | 6497b7b62fd33d833f848cee05eed775f48c7fad44a006c0771b255897c35563 |

## 原文定位

页码从 1 开始，表格行列从 0 开始，首行是表头。坐标按页面当前旋转方向计算，归一化为左、上、右、下。测试将框反变换到 PDF 点坐标，向外扩 0.5 点，用 PyMuPDF 回读文字。下表只列已核对的回归样本。它们属于开发时可见的样本，不能用于估计新论文的准确率。

| 来源 | 行、列 | 回读结果 | 限定条件 |
| --- | --- | --- | --- |
| MobileSAM 第 5 页表 3 | (2,1)、(2,2) | 452ms、8ms | 原始 SAM 与 MobileSAM 的图像编码器，单 GPU |
| EdgeSAM 第 7 页表 1 | (3,2)、(5,2) | 4.9、38.7 | MobileSAM 与 EdgeSAM，FPS / iPhone 14 |
| EdgeSAM 第 8 页表 3 | (2,4)、(4,4) | 50.9、48.0 | MobileSAM 与 EdgeSAM，COCO / Center。mIoU 的定义见第 7 页表 2 表注 |
| EdgeSAM 第 8 页表 3 | (5,4) | 54.3 | EdgeSAM-RPN，同一行其他结果为空 |
| SAM 第 10 页表 3 | (6,2) | .768 | BSDS500，零样本迁移，SAM 的 ODS |

## 工作原理及边界

PyMuPDF 提供字词位置、图形线条、页面变换与网格检测。项目代码用表注与线条端点对齐，依据垂直位置聚类行，再按横向间隔切分单元格。数据行的众数列数须至少出现两次并覆盖至少一半的行。用各列中心的中位数匹配稀疏行，保留空白和脚注。若同一列收到多个值则放弃该候选。自底向上按子标题的连续分组还原最多四层表头。位于两行正中、最左侧独立列的组名可由两行共享同一个来源框。既有简单数值表检测继续保留。严格网格检测的后备结果带坐标，但 aligned 为假，避免直接参与数值比较。

每个表格块的 bbox 覆盖表体，caption 与 caption_bbox 保存表注。cells 和 cell_bboxes 一一对应，空格无定位。首行按上层 / 下层显示，首行单元格框指向末级标题，header_bboxes 按列保存完整标题路径。row_context 用行号字符串记录分组标签。context_refs 仅保留同一论文明确引用且唯一匹配的其他表注及页框。它不会自动把另一张表的实验条件套到本表。text 是便于检索的表注与行列转写，保留原值和单位，规范化空白，分隔符由程序添加。最终引用以原页为准。旧项目中的已存块需重新解析相应文档才能增加这些字段。

设每页有 W 个词、G 条图形、T 条表注、K 个候选区。提取线条后分组需 O(G) 空间，每组最多检查 70 条平行线。若有 B 组，匹配相邻表注最坏 O(B·T²)。每个区扫描词并排序，时间上界为 O(K·W log W)，另加有限行列的表头匹配。当前实现限制数据区最多 50 行、24 列和 12,000 个字符。后备网格检测另计 PyMuPDF 自身开销。

跨页拼接、嵌套子表、任意合并单元格、拥挤多行表头以及仅有图像的表格仍可能漏检或错位。整页扫描件可在单篇工作台用 MinerU 检查。合成测试覆盖旋转页面、左右并列表格、多层表头、范围、缺值、跨行组名及单位混用。框选成功只说明能回到文字，语义、实验条件和推断必须独立核查。
