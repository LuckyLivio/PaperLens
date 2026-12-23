# 2.1 实现与复试演示

[启动和依赖](AGENT-SETUP.md) · [浏览器复现](../studio/README.md) · [表格与页框](agent-tables.md) · [实验与失败分析](../general_eval/RESULTS21.md) · [研究评测](../general_eval/protocol21.md) · [原 2.0 技术说明](AGENT.md)

## 演示顺序

先打开研究工作台。在新项目中，综合写作默认开，模型规划、联网和自适应检索各自独立。旧项目没有综合写作字段时沿用旧模式。关闭综合写作即可恢复原来的逐篇引文模式。没有授予联网检索时，论文和问题留在本机。开启后，只有公开查询和标识符交给文献源。不要把隐私写入联网问题。

1. 导入 SAM 与 MobileSAM v2，保留本机模式并开启自适应。输入“在 iPhone 14 上 EdgeSAM 与 MobileSAM 哪个更快，速度更快是否必然更准？”首次结果给出设备缺口，尚无法用单 GPU 的编码器计时回答手机速度。允许联网后仅选 arXiv，更新研究。使用 [Trace 记录](../studio/acceptance-21/summary.json) 对照已有结论、反馈与新增文献。这里是声明过的已知回归，未计入跨领域测试。
2. 点击速度和质量对照中的数值，原始 PDF 的行、列和标题应在同页高亮。对照 [EdgeSAM v3](https://arxiv.org/abs/2312.06660v3) 第 7 页表 1 和第 8 页表 3。表 3 的指标定义引用第 7 页表 2。执行期间公共查询命中 MCP 缓存，之前已做真实目录检索和 PDF 下载。未将结果数字或论文名放入排序、推理和核验代码。iPhone 14 列分别为 38.7 与 4.9 FPS，COCO 单中心点 mIoU 分别为 48.0 与 50.9，故速度优势不保证精度优势。本次只采信表格复算，跨条件模型改写未通过核验。
3. 使用一组不同领域的论文尝试英文开放问题。例如将 BLEURT 和 COMET 加入新项目，询问两篇如何使用预训练与人工判断。打开综合结论的每条引用，再与下方的来源依据区分。可查看[截图](../studio/acceptance-21/translation.png)。本次模型综合描述了合成样本与跨语言预训练，未说明所有人工评价类型。
4. 查看研究记忆、运行记录和证据图。加入、替换或移除文献后点击更新研究。核对哪些结论换了版本、哪些引用仍存在。更改研究问题会重新检索。归档按已完成运行保留，当前编辑不会回写旧版本。
5. 选择分项综述，导入 [机器人开发示例](../studio/README.md)的三个 PDF。查看[本机 Chrome 截图](../studio/acceptance-21/verdicts.png)中的证据不足提示。原文讨论训练可以使用额外摄像头、部署只需一台，而草稿把训练也说成没有辅助摄像头。该结果没有通过语义检查。点击 Paper A、B、C 时按该条结论内首次引用顺序对应原文，不能跨结论沿用字母。

[验收记录](../artifacts/agent21/acceptance.json)保存测试摘要和当前数据库中的运行 ID。本机重启后，可从[手机项目](http://127.0.0.1:8770/research/#project/065f25c2f52b4fda856b4c4d593839c5)、[翻译评价](http://127.0.0.1:8770/research/#project/e8bac3c0f5244696af3f5a648caf2f4f)、[机器人项目](http://127.0.0.1:8770/research/#project/850fcd5dfe1d4eb48f76c11fa5dfcf22)打开实测记录。其他机器需使用自己的运行 ID。浏览器原始截图及导出位于 .local/agent-browser/v21-final 和 v21-facet-final。[最终导出核对](../artifacts/agent21/exports.json)对应 .local/agent-browser/v21-verdicts 目录中的三个项目，共 12 份文件。重新读取四种格式中的全部综合结论 ID 时，对 PDF 连字使用 Unicode NFKC 规范化。

## 条件式检索与写作

```mermaid
flowchart TD
    I[问题与文献] --> P[规划意图和约束]
    P --> R[本地来源或授权的 MCP 检索]
    R --> E[PaperRank 或 BM25]
    E --> A[按来源聚合文本及表格]
    A --> F{同一条件下有足够依据吗}
    F -->|缺失| G[记录条件缺口]
    F -->|有| B[构造有界引用集合]
    B --> C{证据依赖和任务是否相同}
    C -->|相同| U[复用上次结论]
    C -->|变化| W[本地 Qwen 综合与同列数值复算]
    W --> V[原文定位与独立语义核验]
    U --> V
    G --> S{Supervisor 决策}
    V --> S
    S -->|允许补证且预算充足| R
    S -->|通过或停止| Z[引文和核验状态随版本保存]
```

- [意图识别](../research/intent.py)从问题提取速度、质量、比较、方法、冲突、限制、数值和显式设备。模型规划启用时，Qwen 通过已验证的 research_plan 工具生成英文查询和维度。未开启模型规划时，对中文问题采用术语和设备识别。英文语义模型不承担中文论文核验。对于全中文且缺少英文专名的问题，宜打开本地规划并查阅实际英文检索式。
- [流程控制](../research/engine.py)沿用 LangGraph 与同步 PostgreSQL 检查点。开启自适应且已有本地文献时，先检查现有材料。若缺证，选问题中未命中文献标题的实体并改写查询。查询候选从用户问题提取，不把私人 PDF 中的文本发到外部。若没有新材料则在现有候选内扩检。每轮最多补检一次，最多 64 个计费操作单元、12,288 个模型 token，480 秒在节点边界检查。重检默认关闭。
- [证据汇集](../research/synthesis.py)为每篇的完整候选句计算分数。依据问题词重合、命名实体、余弦相关性、排序位置、方法与数值线索，选至多两到三组来源。已覆盖词项超过候选词集的 80% 且超过两个时跳过。常规每篇取两段，重检时放宽至三段。表格从限定行列获得独立的比较记录，不将多篇同名指标直接合并。
- [本地写作](../research/writer.py)以已选择的句组为输入。Qwen3-1.7B 关闭采样和思维输出，每个任务最多 2,500 输入与 112 个新增 token。模型可以弃答，不能自行指定引文编号、调用 shell 或决定授权范围。写作只调用本地模型。引用按输入候选集合绑定，可能包含未在综合句实际用到的段落，因此还须衡量目标引用精度。生成预算不足或模型不可用时保留来源摘录。
- [独立核验](../research/semantics.py)用 [nli-deberta-v3-small](https://huggingface.co/cross-encoder/nli-deberta-v3-small) 在英文原文与生成句上计算三类分数，模型[版本和哈希](../artifacts/agent21/nli.json)单列。原文定位、设备、数据集、子任务、数值区间、单位、否定、限定与因果条件另查。蕴涵分不足 0.65 标证据不足，矛盾分至少 0.82 时提示冲突，均是工程阈值。长前提超 512 token 时会截断前提。分数未经校准，也不能替代逐条人工查证。
- [数值比较](../research/measures.py)要求两个方法各有唯一命名行、分组条件相同、数值列和量纲可辨认。用同列值确定方向，保留用于计算的原始字符串、坐标、行号、列号和上下文。若问题包含全称判断，会检查方向不同的反例，并尽可能给出另一个条件。每个表点有真实出处。不能据此推断速度对精度有因果影响。
- [依赖关系](../research/synthesis.py)以任务槽 ID 定位综合结论。指纹包括版本标记、方法、任务描述、选中的引文 ID、原文、版本及条件。新增文献让分析重新考虑全局候选。只有入选引文或任务变化才需要重写对应内容。删除会移除依赖该来源的跨篇结论和表格。全量重做忽略复用。部分复用仍需扫描候选及计算冲突，全文排序与持久化的复杂度见 [2.0 说明](AGENT.md)。
- [MinerU 复用](../research/reader_bridge.py)读取当前联合服务单篇库已完成的 MinerU 缓存，检查摘要、档位、页数及归一化坐标。将 text 块的 block_id 与页框带到新项目，原件按内容哈希单独保存。提取不到嵌入文本的 PDF 可以先在单篇工作台解析，再在研究区导入同一文件。表格仍优先读取 PDF 字层。已用真实 DPR 资料核对复用，未评测纯扫描件的识别准确率。
- [分项综述](../research/review.py)是 60 题评测封存后的可选扩展，不改变默认流程。LangGraph 在写作前接收 Command 更新。根据问题中请求的维度，在入选句中寻找至少两篇明确谈及同一方面的材料，最多再写两条专题对照、三条逐篇小结。过滤不完整行。输入缺失设备条件、已有同表复算或剩余预算小于 5,700 时不扩写。逐条语义核验后，在 supervisor 前追加跨来源重复描述归属检查。仅检查能确认主体的部分分句，不能证明其他句子全部正确。每个候选句对固定维度打分，分篇排序最多 O(S log S)，S 为召回句数。最多六条模型任务合批生成，仍受共同上限约束。
- 单次报告是模型概括、原文依据、数值复算及缺口的组合。人工修订保留既有证据映射，使用同一语义检查，标明修订来源。引文摘录、原表和复算值必须回原始资料核实，不能直接修改成新观测。模型输出可能错误归因、遗漏范围，强制弃答也会损失覆盖率。

## 可复现性

从项目根目录用 PowerShell 7 执行。GPU 任务按序运行。先完成 [2.0 的本机依赖](AGENT-SETUP.md)，再安装本轮增加的本地模型。已有本机安装无需重新下载。

~~~powershell
.\.venv-agent\Scripts\python.exe -m scripts.agent_models chat
.\.venv-agent\Scripts\python.exe -m scripts.agent_nli
.\.venv-agent\Scripts\python.exe -m scripts.agent_table_demos
.\start-agent.ps1
~~~

第二个 PowerShell 窗口可复核。测试会创建独立的临时 schema，重启测试使用 18770 端口。重启脚本需要本地的 DPR 和 ColBERTv2 示例。启用真实综合测试还需要 BLEURT 和 COMET，见[浏览器准备](../studio/README.md)。下列汇总命令只用已保存的逐项输出。

~~~powershell
$py = '.\.venv-agent\Scripts\python.exe'
$env:PAPERLENS_TEST_PG = '1'
$env:PAPERLENS_LIVE = '1'
$env:PAPERLENS_SYNTHESIS_E2E = '1'
& $py -m scripts.agent_planner_probe --bilingual
$suite = (Get-ChildItem tests/test_agent*.py).FullName
& $py -m pytest -q $suite tests/test_literature.py tests/test_research_tables.py tests/test_semantic_constraints.py tests/test_reader_bridge.py agent_eval general_eval
& $py -m scripts.agent_recovery --synthesis
& $py -m general_eval.profile21
& $py -m general_eval.report21 --input artifacts/agent21/test.jsonl.gz --out .local/agent21/recomputed
~~~

分项综述仅作补充分析。已有封存记录时无需再跑 GPU。新建本机工作区使用同一环境，执行以下命令。独立验证会校验封存的题目、数据库、方法和评分源码哈希。保留日志的工作区不会覆盖原始逐题记录。

~~~powershell
& $py -m general_eval.review_dev --name review-dev-replication
& $py -m general_eval.review_challenge
~~~

全库脚本和验证数据冻结于 31bd350。复跑推理前按 [协议](../general_eval/protocol21.md) 核对 [锁](../artifacts/agent21/freeze.json)。命令为 python -m general_eval.run21 test，已有逐题记录会跳过已完成条目。开发迭代使用 python -m general_eval.run21 dev --label 自定义名称。试题与模型变化后不得把新分数追记为该版本实测。公开来源和许可见[逐篇清单](../general_eval/SOURCES.md)。ScholarQA-CS 试点由 [独立评分记录](../general_eval/PILOT.md)说明。
