# PaperLens Agent 2.2 复试与复现说明

[正式结果与失败分析](../eval22/RESULTS.md) · [新旧实测与配对区间](../artifacts/agent22/heldout/report.md) · [验收摘要](../artifacts/agent22/acceptance.json)

## 先跑工作台

在已准备好的 Windows 环境执行 `.\start-agent.cmd`，打开 [工作台](http://127.0.0.1:8770/research/) 或 [原单篇阅读器](http://127.0.0.1:8770/)。首次安装沿用 [部署说明](AGENT-SETUP.md)，保留项目自己的训练、解析与 Agent 环境，按文档安装本地模型、PostgreSQL 与 pgvector。已有模型、数据和旧项目不会由版本更新重新训练或清空。可用 `.\stop-agent.ps1` 停服。

新建项目，导入两篇英文 PDF，明确要比较的技术、指标和条件。保留“综合写作”和“2.2 逐事实核验”，首次关闭自适应检索。先打开引用，确认右侧论文、原文和页框，再检查句子里的比较对象、条件和否定。补传论文后更新项目，在 Trace 对照选择缓存、写作和验证记录。报告可以导出。表格数值只在原有对齐校验成功时比较，图表没有实验条件自动等价的保证。扫描件应先由单篇 MinerU 解析并导入。纯中文正文不在评估范围内。

[浏览器逐案记录](../studio/acceptance-22/README.md)包含失败和复测。保留 2.1 的 [手机回归](AGENT21.md) 与 [架构图、数据库和 MCP 工具](AGENT.md)。没有把输入论文、标准答案或预制图表写入线上逻辑。手机回归不是未知泛化。

## 技术边界

自研训练成果仍是 PaperRank V2-B。其训练数据、特征、目标和优化沿用 [原项目](../README-v1.md)。2.2 没有改动排序模型、Qwen 权重或 DeBERTa 权重。QASPER 冻结向量的 1,113 题 MRR 0.54520 到 0.61116 是 [历史同篇证据排序复跑](../artifacts/agent/qasper.json)。本轮只重放跨论文任务，不能把这个数当作回答正确率。

LangGraph、PostgreSQL 检查点、Qwen 交叉编码器、BM25 和 NLI 来自已有实现与开源组件。本轮工作在于按问题调配候选、可靠绑定来源、分层回退与增量失效。以下由程序实际执行，图中的核验分支省略旧版模式。

~~~mermaid
flowchart LR
    P[解析问题与可选本地规划] --> R[项目文献或 MCP]
    R --> E[分维度和来源选择证据]
    E --> A[逐来源选句与原文校验]
    A --> W[归纳与精确引文]
    W --> V[来源、条件、数字与 NLI]
    V --> S{检查缺口与预算}
    S -->|最多一次| R
    S -->|停止| G[图表和报告]
    E --> T[同表条件对齐]
    T --> W
~~~

1. 问题保留原句，并拆为至多六个维度。显式定量问题把共享字段分配给命名对象。设备、计量单位、时间和限定词只覆盖已有词法规则。可选模型规划主要服务于中文转英文检索，不能假设所有拆分正确。
2. 工作台按篇从精确向量检索、BM25 和 PaperRank 构建初选池，每个维度还能从全文保留前四个正分词法匹配，并扫描明确参数设置。只确认参数的原句，不把某个数值的出现当作实验可比。封闭评测直接在相同全文文字块上运行，不调用资料导入和表格适配层。
3. [候选选择](../research/slots.py)把 PaperRank 顺位、向量顺位、维度匹配和标题命中合并。每个维度对命中词按段落频率加权，按降序建立名次。头部最多六个来源、每篇五段参与 Qwen 交叉重排，加入递减的顺位奖励。贪心选择时，每篇已有 n 段就以 1+0.24n 除该篇后续候选的效用，已覆盖维度的新增收益也递减。片段去重后首轮最多十二段。排序分和问题词覆盖都不是校准概率。
4. [事实选择](../research/facts.py)以文献为界，将至多六条原句交给本地模型选编号。去掉越界与重复编号，重新核对论文、证据 ID、页码或摘要及原文子串。模型不能自行创造引文。按来源交错分配最多四条事实，每条只绑定自己的前提和文献。核验之前的这一步只确认出处。模型根据每条选中的事实凝练一条英文陈述，标题和段落按各自研究的条件、方法和量化结果组织。该结构能做并列归纳，不能保证回答任意因果问题或生成连贯的长篇综述。
5. [语义核验](../research/grounding.py)将单条改写与单条短前提对照。主体归属、数值顺序、单位、时段、数据集、正反方向和限定条件不符时，可标为冲突或缺证。其余用已有英文 NLI 核验整句及可拆分的事实。模型不可用或改写不可信时，可回退已定位的原句，记录拒绝理由。人工修改不会被悄悄替换为摘录。
6. [一次纠错](../research/inquiry.py)根据未满足的条件或维度构建新查询。对外仅发送用户主题衍生的检索词。工作台需明确开启联网才使用 MCP。已命中的独立事实优先保留，最多补两条，保留两轮证据 ID、状态、文本摘要指纹、调用与 token 差额。终止条件包括无缺口、未开启、已重试、已使用超过 6,800 token 或剩余工具预算不足。全局最多 12,288 token、64 次计数调用和一次纠错。480 秒在节点边界检查，单次生成另有时间限制。
7. 事实选择的复用键包含问题、模型、候选 ID 及版本。写作还绑定证据原句和文献内序号。增加文献后重算全局候选，未改变的部分可复用。删除会清掉依赖、过期指针和覆盖状态。重新选择时批次变化仍可能影响结果，不能承诺重跑逐字相同。

若输入 N 段、D 个维度，词项统计与扫描按输入总长度增长。分维度排序约 O(D N log N)，选段约 O(K D M)，其中 K 至多 12，M 是头部来源进入最后选择的段数。神经推理开销取决于实际批次和序列长度，以上不包含模型前向成本。长论文先走数据库预选，额外词法检索仍扫描可用正文。

## 运行和核验

在 PowerShell 7 项目根目录执行。网页验收、模型实验与集成测试请依次运行，以免 GPU 和数据库工作进程相互影响。

~~~powershell
$py = '.\.venv-agent\Scripts\python.exe'
.\scripts\test-agent22.ps1 -Live -Legacy
& $py -X utf8 -m eval22.heldout.audit
& $py -X utf8 -m eval22.sealed check
& $py -X utf8 -m eval22.trial mydev fixed full v21 single global no_plan nli no_semantic
& $py -X utf8 -m eval22.increment --tag repeat
& $py -X utf8 -m eval22.develop local17
# 仅在需要另行比较 8B 且本地可容纳约 17 GB 权重时运行
.\scripts\setup-agent22-large.ps1
$env:PAPERLENS_FACT_MODEL = 'Qwen3-8B-NF4'
& $py -X utf8 -m eval22.develop local8 --large
Remove-Item Env:\PAPERLENS_FACT_MODEL
~~~

- CPU、实机测试与数据库依赖见 [安装说明](AGENT-SETUP.md)。实机使用公开的本地 PDF、模型及可用的项目 PostgreSQL。可用 `& $py -m scripts.agent_recovery --quality` 在独立数据库 schema 中复测节点间停服，原记录见 [recovery.json](../artifacts/agent22/recovery.json)。检测的是有序停服后的恢复，不是任意时刻断电。
- 同证据模型比较见 [开发诊断](../eval22/DEVELOPMENT.md)。8B 仅替换逐事实选择和写作。可选旧规划器及同表计算路径沿用原配置。设置变量后启动工作台即可使用，重启前移除变量可恢复默认。
- 复算正式汇总请用下列只读输入。正式运行带有覆盖保护。要独立重现实验，可在单独检出的副本准备相同模型、环境、语料与缓存，保留 seal.json，给已归档同名输出另存路径，再依次执行 `-m eval22.sealed heldout`、`-m eval22.sealed regression`、`-m eval22.sealed scholar`。同一运行异常退出时，只有已完整落盘且指纹相同的前缀可用 `--resume`。ScholarQA-CS 还需 [冻结摘要池](../eval22/SCHOLAR22.md)。任何复跑都不应替换原记录。

~~~powershell
& $py -m eval22.report --input artifacts/agent22/heldout.jsonl.gz --questions eval22/heldout/questions.jsonl --reference fixed --out .local/agent22/recount
& $py -m eval22.report --input artifacts/agent22/regression.jsonl.gz --questions general_eval/test.jsonl --reference fixed --out .local/agent22/regression-recount
~~~

首次执行 `-m eval22.profile` 用开发题测独立空向量库、热模型和复用三种情况，已有同名输出时拒绝覆盖。`-m eval22.flow_report` 复算各阶段的目标得失，`-m eval22.secondary` 复算补充配对统计。重建匿名核查时依次执行 `-m eval22.prepare_audit` 与 `-m eval22.semantic_audit`，使用已冻结的人工智能判断文件，仅能复算记录，不能当作新审阅。上述命令均以项目 `$py` 运行。

## 回退

当前仓库仅本地分阶段提交。无需重置现有工作树即可切换已有工作台内的 2.1 写作和 2.0 摘录。2.1 的代码基线为 `5e6a810`。需要检查历史实现时可用 `git show 5e6a810:README.md`。不要用旧进程接管正在运行的 2.2 检查点。
