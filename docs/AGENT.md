# PaperLens Agent 2.0 复试技术说明

[运行环境](AGENT-SETUP.md) · [现场演示](../studio/README.md) · [MCP 清单和来源合规](agent-literature.md) · [本机 Trace](agent-trace.md) · [冻结实验](../agent_eval/RESULTS.md)

**要解决的问题**　阅读多篇英文论文时，找到回答同一个问题的原句，保留每条陈述的出处。加入新论文后，仅重排和重写受影响的论文，同时检查新证据是否使旧结论失效。报告由可编辑的原句、来源链接、跨篇对照、引用覆盖统计和符合条件的实验表格组成。

## 1. 两个入口如何共存

```mermaid
flowchart LR
  R[React 单篇工作台] --> A[FastAPI 本机服务]
  S[Vue 3 研究工作区] -->|REST 和 SSE| A
  A --> L[原 Library 与问答]
  L --> M[MinerU 独立环境]
  L --> K[原 BM25 / Qwen / PaperRank / Hybrid]
  A --> J[异步作业与 LangGraph]
  J --> P[可选本地模型规划]
  J --> C[MCP 客户端与文献工具]
  C -->|公开查询与标识符| O[arXiv / Crossref / NCBI / ACL]
  J --> F[PyMuPDF 页框与表格]
  J -->|BM25 或 Qwen 加 V2-B| K
  J --> D[(PostgreSQL / pgvector)]
  J --> T[本地 Trace 和可选回环 OTLP]
  A --> E[MD / PDF / DOCX / CSV]
```

- [旧版](../README-v1.md)保留训练、MinerU、段落重建、原文、Precision、Hybrid 和模型实验室。原分支 feature/answer-first-evidence 的 0084605 可回退。联合服务为单篇入口设置单独资料库。[实测](../artifacts/agent/legacy.json)在 DPR 的 13 页 PDF 上运行了 MinerU 4.3.0 和五个检索路径，含实际加载的重排器。MinerU 这次耗时 20.192 秒，识别和版面用 DirectML，OCR 检测用 CPU，VLM 使用 Vulkan。另一次[单独解析](../artifacts/agent/mineru.json)有独立耗时记录。
- [研究入口](../research/api.py)限制每项目 24 篇、每 PDF 48 MiB、150 页，读取可提取英文文本，按原页块保留归一化坐标。仅在前 35 页且存在 Table 编号时尝试解析线框表和简单对齐数值列。扫描件和复杂版面优先用单篇入口核对。两入口没有自动同步资料库。
- [模型和工具](../research/provider.py)按节点加载。模型只接收研究问题和规划工具的结构，不解释论文里的指令。开启模型后，本地 Qwen3-1.7B 生成检索式和分析维度，Pydantic 校验 research_plan 参数。[两次探针](../artifacts/agent/provider.json)得到 421 和 433 个总 token，分别收到 21 和 28 个流式片段。未配置时可选确定性计划。兼容接口只接收回环地址，未实测远端提供商。其他节点使用分类规则、排序模型、索引、解析器与校验程序。没有让模型自由生成事实。
- MCP 的 literature_search 查询公开目录，open_pdf 取允许访问的全文，local_catalog 对调用方给定的项目记录做本地匹配。工作流本地路径直接对该项目排序。默认不开启网络。多来源并查，最多并行两次全文下载，解析与 GPU 重任务串行。界面公开来源为 arXiv、Crossref 和 PubMed，PMC 也可由 MCP 直接查询。未给模型开放 shell、文件路径、任意 URL 或绘图代码执行。

## 2. 运行时谁作决定

```mermaid
flowchart TD
  B([新任务]) --> P[Planner 计划与检索式]
  P --> R[Retrieval 文献检索与去重]
  R --> E[Evidence 分文献排序与定位]
  E --> A[Analysis 维度对齐与冲突候选]
  A --> W[Writing 原句与引用映射]
  W --> V[Verification 核验与缺口]
  V --> S{Supervisor 预算内需补证吗}
  S -->|允许且缺证| R
  S -->|通过或到达边界| G[Visualization 图表与汇总]
  G --> H([保存完成快照])
```

[图定义](../research/engine.py)使用 TypedDict 管理项目与运行 ID、文献、候选证据、章节、结论、图表、检索历史、核验反馈、预算与分支。节点返回部分状态，由 LangGraph 合并。线上工作台走完整图，默认关闭重检。固定流程和去核验分支只用于消融。Supervisor 按明示条件决策，模型自主选择仅在开启模型规划时参与。

1. 首次计划按主题拆分，多检索式由本地模型或规则生成。模型规划时首次联网至多用两个查询。合并 ID、规范标题和 PDF 哈希，每轮至多加入四篇、尝试两份全文。只拿到元数据时不生成事实引用。
2. 每个受影响的来源独立排序。全文初选 8 个证据块，摘要初选 2 句。开篇提要与简单表格可占用末尾名额。分析按方法、数据集、结果、局限和结论建立候选引文矩阵。报告引用原句，综合段给出术语差异、核验和覆盖统计，缺失的实验条件保留为空。
3. 核验引用 ID、规范化原文段或完整原句。用词项匹配和可用的余弦分数检查基础相关性，普通问题在没有词项交集时要求余弦至少 0.45。量化问题另要求数字和指标词。对替换数字、单位及 not/never 的同句编辑标记冲突。其他改写无法确认则标证据不足。跨篇候选冲突要求含大写命名主体、单个量、去数值后文字相同且原值不同，并排除 we/our 指代。它容易漏掉同义改写，也无法判定因果关系。
4. 缺引用、冲突、未通过支持检查，或联网总来源少于两篇时，若开启自适应、尚未重检且已用调用数加当前论文数再加 7 不超过 64，Supervisor 允许一次回环。使用下一条查询或补充实验关键词，只重排反馈涉及的论文及新论文。全文上限扩到 16、摘要到 4。其余情况结束，界面保留未解决状态。每次运行生成预算 2,048 token，工具预算按规划、检索、下载及逐篇排序计数，区别于底层 HTTP 请求数。累计运行时间 480 秒和预算在节点边界检查，长节点可能超过该时间。失败节点最多手工重试两次。
5. 两篇以上有支持证据时才画不同引文数统计。同一张表的同一列有 2 至 20 个对齐数值行、百分号类型相同且来源论文有通过核验的引文时可作图。表格的每个点都指向原表。该检查无法证明实验可比性。禁止跨论文拼接不同条件的得分。导出保留结构化数据和来源，图表以数值表交付。

## 3. 存储、依赖与恢复

```mermaid
erDiagram
    research_project ||--o{ research_chunk : indexes
    research_project ||--o{ research_revision : archives
    research_project ||..o{ checkpoints : thread_id
    checkpoints ||..o{ checkpoint_writes : checkpoint_id
    checkpoints }o..o{ checkpoint_blobs : channel_version
    research_project {
        text id PK
        jsonb body
    }
    research_chunk {
        text project PK,FK
        text id PK
        text paper
        jsonb body
        vector embedding
        tsvector terms
    }
    research_revision {
        text project PK,FK
        text run PK
        jsonb body
    }
    checkpoints {
        text thread_id
        text checkpoint_ns
        text checkpoint_id
        jsonb checkpoint
    }
```

实线表示[业务表外键](../research/store.py)，虚线表示 [LangGraph 持久化](https://docs.langchain.com/oss/python/langgraph/persistence)的逻辑关联。图中只列检查点表的关键字段。项目 JSONB 保存文献、当前结果、版本、运行历史和 Trace。逐次完成快照保留当时的引用和 PDF 摘要标识。原件按项目 ID 和内容 SHA-256 存在本机，已移出的文献仍可由有权访问的历史快照回查。工作台适合本机单用户，未提供多用户访问隔离。

```mermaid
flowchart LR
  P[文献与版本] --> Q[文本块或摘要]
  P --> T[原页表格]
  Q --> C[结论与核验状态]
  C --> S[报告章节]
  C --> H[已核验引文统计]
  T --> V[同列数值图]
  C -->|来源需有通过的引文| V
  S --> R[运行快照]
  V --> R
  H --> R
```

- 每次运行有独立 ID。上传文献 ID 来自内容摘要前 24 个十六进制字符，外部来源用规范 ID 的哈希。显式替换保留文献 ID 并更新版本。证据 ID 取决于文献、页码、区域和文本。章节由文献 ID 派生，结论由章节和维度或位置派生。表格图由证据与列名派生。所有关联按项目查找，不能仅靠 ID 在项目间复用。
- 重新运行时对每篇的主题、文献 ID、版本、模型开关、查询序列、内容摘要或摘要文本、排序器、自适应开关和流程类型计算指纹。指纹变化、全量开关或指定重做章节会触发重排和重写。新增论文会参与全局冲突和维度检查。已冲突的旧引文即使无文本变化也要再检查。删除来源时移出对应章节、证据、索引与派生结果。比较和图表由剩余证据重算。若仅换了服务代码、底层模型文件或核验阈值，应选择全量重做。
- [作业线程](../research/jobs.py)用 PostgreSQL 会话锁防止同一项目表有两个恢复进程。以 项目ID:运行ID 为 thread_id，使用同步持久化，逐节点返回。暂停等待节点完成，取消不再发布该次运行，失败重试读取同一检查点。断开浏览器不影响工作。重启读取最后成功节点和下一步，索引主键和快照主键防重复写入。外部请求发出后若在保存检查点前强杀进程，仍可能重发该请求。
- [停服实验](../artifacts/agent/recovery.json)在 Evidence 执行时请求正常停止，等节点落盘。第二个进程恢复 Analysis，保留同一运行 ID，10 个检查点、161 条不同索引、无重复节点。该实验覆盖有序停服，不等于断电恢复测试。未引入 Redis。浏览器通过 SSE 订阅数据库项目状态更新。Trace 展示节点、耗时、调用、预算与失败类别。本地模型外部调用费用记零，电费未计，未知价格保留为空。没有输出模型内部推理。

## 4. 排序算法与工作量

原 PaperRank V2-B 继承[原始训练方案](../benchmarks/v2/protocol.md)和[均匀采样补充确认](../benchmarks/v2/confirmation.md)。冻结 Qwen3-Embedding-0.6B，学习 39,489 个参数的排序头。当前权重配置为宽度 64、投影 32、dropout 0.18、种子 17。得分等于余弦加 0.08 × tanh(MLP)，目标是降低加权成对损失 softplus((负例得分 − 正例得分) / 0.06)。原训练使用 AdamW、学习率 0.001、batch 256、验证 MRR 早停。2.0 复用已训练的[权重及配置](../artifacts/v2/models/challenger.json)，没有重新训练 Qwen、MinerU 或新的排序头。得分只用于排序。

[在线证据排序](../research/ranking.py)以每篇论文为单位。PaperRank 模式为每篇计算 1,024 维向量。候选多于 64 时才截断。先将 PostgreSQL 英文全文前 32 和精确余弦前 64 用倒数排名融合，再与 BM25 前 64 融合保留至多 64 个。每路从第 1 名开始，贡献为 1/(60 + 名次)。最后用 V2-B 比较。短文保留全部候选。跨文献阶段使用分来源配额和已验证引用，未训练跨论文的统一分数。BM25 可单独运行，不需要向量索引。未使用 HNSW。

若一篇有 n 块、向量维数 d，语言模型编码成本另计。精确相似度约 O(nd)，完整排序上界 O(n log n)，神经排序头在服务端最多处理 64 个候选。向量存储 O(nd)。增量重排仅遍历受影响来源的候选，但全局冲突扫描、统计、读取和存储快照仍随全部证据与项目体积增长。长期保存多个版本的空间代价应按实测数据库与本地 PDF 总体积评估。

## 5. 现场如何解释结果

- **能复现的旧能力**　[QASPER 复跑](../artifacts/agent/qasper.json)使用原冻结向量、348 篇、1,113 个问题、53,504 个同篇候选对。CPU 复算 Qwen 和已锁定的均匀采样头得到 MRR 0.545196 和 0.611161，Recall@5 为 0.548066 和 0.614956。MRR 对每题取首条相关段落名次的倒数再平均。此次不含重新编码或开放检索，不衡量答案正确性。原实验的困难负采样主模型与均匀采样补充确认是不同的结果。
- **2.0 的工程贡献**　按证据缺口回环、按依赖失效、核验历史原件与局部更新。LangGraph、MCP、pgvector、BM25、倒数排名融合、Qwen、MinerU 和 ECharts 都是既有技术。工程规则没有独立的新训练结果，也未验证通用语义蕴涵。
- **如何量化**　[固定协议与消融](../agent_eval/RESULTS.md)在 bce2f71 冻结后运行。来自指定两篇公开摘要，开发 10 加 2 道缺证题，留出 50 加 10 道缺证题。冻结后的 PDF 解析、UI 和生命周期改动不计入此成绩。逐篇原版排序首条 22/50，BM25 单步抽取 8/50，固定图 45/50，完整图 46/50。后两者配对 2 胜 1 负，双侧 p=1.000。故重检默认关闭。完整图的目标引用精度为 96/103，缺证正确拒答 9/10。去掉重检完成 44/50，去掉核验完成 46/50 但拒答 0/10，BM25 替换整个神经栈完成 41/50。该消融同时去掉编码器和排序头，无法单独估计排序头贡献。
- **可观测收益**　[增量实验](../artifacts/agent_eval/incremental.png)在 50 次加入第二篇摘要时与对应全量结果一致，两者共同漏掉 4 个目标数值，重生成章节从 100 降至 50，排序调用从 104 降至 53，中位 7.739 降至 5.949 毫秒。计时不含下载、PDF、浏览器与生成模型。缓存和执行次序影响耗时。完整图减少了无关肯定引文，仍可能抓错子任务数字或忽略所问的延迟。逐字引用覆盖不能代替答对问题。
- **评测空白**　单步抽取是检索加摘录对照。各条件生成 token 均为零，未进行同预算的生成式单 Agent RAG 或 PaperQA2 比较。抽查由 AI 完成，没有独立人工评分。公开来源发现、全文归纳和复杂条件冲突也没有大规模盲测。可用[逐题结果](../artifacts/agent_eval/per-question.csv)和[盲审表](../artifacts/agent_eval/blind-review.csv)复查。后续改进须另设开发和未见测试样本。

[真实浏览器步骤及截图](../studio/README.md) · [源文件和模型恢复](AGENT-SETUP.md) · [工作流验收记录](../artifacts/agent/acceptance.json)
