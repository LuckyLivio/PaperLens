# PaperLens Agent 2.6 科研问答技术选型

**最值得验证的是把每项请求同一组可定位的原文绑在一起，让条件、表头和数字能共同接受核验。** 排序、上下文和核验要分别做对照。旧档案显示，更多材料进入模型后，原先正确的内容也会丢失。把一次复读替换成更高的蕴涵阈值，同样可能损失大量有据内容。

调研截止 2026-12-23 UTC。范围为本机 16,303 MiB 显存、公开英文全文、中文或英文提问、按论文回查。检索了原论文、会议录、官方项目、模型卡和固定版本的文件清单。近期论文包括 2026 年下半年会议和 12 月可查的预印本。资料索引和版本记录见[模型清单](sources/models.json)。外部指标用于筛选候选，不能代替 PaperLens 实测。本文只使用历史诊断数据和已经归档的本机实验，未读取 2.6 最终题目或答案。

## 一、哪些变化值得独立测量

### 先把证据送达、正确写作和发布分开

下表均为同一批 2.5 历史有据题，56 题共 182 项。按既有锚点与引文评分，原评分可能误收错绑、漏掉同义表达。初稿答全沿用原规则，发布答全只看真正可见内容。A 只给必要原文块及相应表头，B 在候选阶段并入原文后照常筛选，C 加相邻原文与表格结构。均未向模型提供参考答案。对照依据为[旧档案](../eval25/RESULTS.md)、[事前设计](PLAN.md)、[实测记录](../AGENT26_EXPERIMENTS.jsonl)及[分段复查](DIAGNOSIS.md)。

| 条件 | 上下文对应事实 /182 | 初稿绑定 /182 | 发布绑定 /182 | 初稿答全 /56 | 发布答全 /56 |
|---|---:|---:|---:|---:|---:|
| 2.5 core | 144 | 92 | 64 | 13 | 7 |
| [26-OA](../artifacts/agent26/26-OA-check.jsonl.gz) 必要原文 | 182 | 160 | 117 | 36 | 19 |
| [26-OB](../artifacts/agent26/26-OB-check.jsonl.gz) 候选补入原文 | 147 | 100 | 71 | 17 | 11 |
| [26-OC](../artifacts/agent26/26-OC-check.jsonl.gz) 局部上下文 | 182 | 150 | 91 | 29 | 12 |

- A 比 core 多送达 38 项，初稿净多 68 项。即使所有新增事实都答对，仍至少有 30 项净收益来自两边都能看到的事实。材料选择、长度、干扰、顺序和证据编号随之变化，无法只归因于其中一项。A 是这个流程在特定输入下的观测点，未给出理论极限。
- B 在重排前保证有全部必要材料，最终模型仍看不到 35 项。应分别记录候选集合、逐篇名次、句级截断、最终输入和引用去向。全库召回再高也不能补偿下游的丢弃。
- A 初稿命中 160 项，发布净少 43 项。C 给写作者额外表格视图，评分和后续核查仍针对未修改的原始块，见[实验代码](oracle.py)。两组都送达 182 项，C 反而少发表 26 项。该试验混合了上下文范围、呈现及核验视图的差异，不能据此认定表格结构无用。原评分与发布口径可能不同，且有的初稿确实误述条件。须固定同一批候选句，用独立标签测正确误拒和错误误放，不能将差值全部记作误拒。

### 26-LIT01 重新配对 2.5 的事实和匿名评语

[重算脚本](sources/history.py)按题目及事实序号对齐[原始逐项记录](../artifacts/agent25/report/targets.csv)，再按[历史盲审程序](../eval25/audit.py)的可见顺序对齐[匿名 AI 判定](../artifacts/agent25/anonymous-decisions.jsonl)。[结果](sources/history.json)保留输入摘要与增、减、保留计数。未新跑模型，也未改判。这里的命中要求目标词与对应来源同时出现。

| 原配对 | 上下文变化 | 两侧都有原文的事实中，发布新得 / 丢失 | 可见事实净变化 |
|---|---|---:|---:|
| anchor → pages | 143 项共有，新增 15，移出 1 | 13 / 15 | 60 → 62 |
| solo-pages → pages | 158 项共有，证据顺序相同 | 16 / 14 | 60 → 62 |
| core → old-check | 同一批初稿与复读票，144 项原文共有 | 0 / 0 | 64 → 64 |

扩展带入的 15 项中 5 项被初稿绑定，最终只有 4 项可见。第二组加原句索引，多花 [391,934 token](../eval25/RESULTS.md)，有 30 项发布命中在两侧改变，净增只有 2 项。下一轮补证应保留已核实事实，单独处理空白维度。若新来源改变了原结论的适用范围，必须重验受影响的旧项。

下表分母是历史 27 道匿名抽查题中各路径的已发布陈述，S 表示 AI 判断整句被其引文充分支持。未采用本轮新标签。两版共 110 条都得到原模型复读同意，抽查只覆盖已发布的句子，无法据此估算拒收的正确率。

| 发表路径 | 2.4 S / 已审 | 2.5 S / 已审 | 2.5 既支持又切题 / 已审 |
|---|---:|---:|---:|
| 原句摘录 | 9/9 | 4/4 | 4/4 |
| 模型句，独立蕴涵分数 ≥ 0.65 | 16/17 | 32/38 | 27/38 |
| 模型句，分数低于 0.65，经复读及词项规则放行 | 6/9 | 17/33 | 16/33 |
| 全部 | 31/35 | 53/75 | 47/75 |

2.5 有 22 句仅部分支持或证据不足，其中 16 句来自低分放行路径。若仅把这一路从表中扣除，支持比例变成 36/42（85.7%），同时损失 17 条已获支持的句子。这只是固定输出上的算术，不能视为替换核验器的实验。两版本输出条数和内容不同，样本按任务抽取，不能解释为阈值独立导致了下降，也不能将这个比例外推到全体题目。

## 二、科研综述、比较与长上下文

| 原始依据与许可 | 能解决的具体问题 | 在 PaperLens 中的取舍与可证伪预期 |
|---|---|---|
| [RAG](https://arxiv.org/abs/2005.11401)、[PaperQA2](https://arxiv.org/abs/2409.13740) 及 [PaperQA 代码，Apache-2.0](https://github.com/Future-House/paper-qa) | 把检索和写作分开，用文档元数据、上下文摘要及重排聚焦证据 | 题目到论文、论文到原段的标识全程不变。标题、图注、摘要可辅助找材料。由模型生成的摘要不能冒充原文。保持候选数量不变，测错引率是否下降。 |
| [OpenScholar，Nature 2026](https://www.nature.com/articles/s41586-025-10072-4)、[实现，Apache-2.0](https://github.com/AkariAsai/OpenScholar) | 领域检索与重排、带引用生成、反馈后再查证，可独立启用事后归属 | 只给未满足的具体要求补证。用同一问题、同一初稿比较补证前后新事实数、旧事实损失和多余断言。该论文使用千万级资料库，不能把其系统成绩直接套到三篇本地 PDF。 |
| [STORM](https://aclanthology.org/2024.naacl-long.347/)、[实现，MIT](https://github.com/stanford-oval/storm) | 写作前从多视角提问构造提纲 | 提纲约束在用户实际提出的维度。每个维度保留论文、条件、主张、引用、缺口。将所有原子都回答后再形成共同点与差异，减少分篇生成时误把跨篇问题视为本篇缺证。 |
| [RAPTOR](https://arxiv.org/abs/2401.18059)、[实现，MIT](https://github.com/parthsarthi03/raptor) 和 [GraphRAG](https://arxiv.org/abs/2404.16130)、[实现，MIT](https://github.com/microsoft/graphrag) | 分层摘要树适合长篇语义导航，图社区摘要适合面向整库的主题归纳 | 对数篇已选文献优先用已有章节、页码、表格与引用边。摘要树维护和全图建索引增加成本，同样需要重新定位数字与实验条件。仅在长综述跨章证据确实缺失时评估。 |
| [Self-RAG](https://arxiv.org/abs/2310.11511)、[实现，MIT](https://github.com/AkariAsai/self-rag) 和 [CRAG](https://arxiv.org/abs/2401.15884)、[实现](https://github.com/HuskyInSalt/CRAG) | 前者训练检索及反思标记，后者按检索质量选择纠正动作 | 仅在具体条件、引用或维度缺失时触发一次本地再查。记录触发次数、补回率和新误放。没有训练反思标记就不能宣称复现 Self-RAG。CRAG 仓库未核到明确代码许可，不复制实现，不向外网发送问题。 |
| [Lost in the Middle](https://aclanthology.org/2024.tacl-1.9/)、[LAB](https://aclanthology.org/2024.emnlp-main.463/) 和 [DuQUAD，EMNLP 2026](https://aclanthology.org/2026.emnlp-main.1656/) | 多文阅读可能受位置和噪声干扰。LAB 在归属任务未观察到相同位置现象，DuQUAD 结合局部与全局材料进行筛选 | 分开调整排列和内容。固定同一组原文，轮换来源次序，再保持次序只删重复证据。独立报告漏答与错引。未含目标锚点的段落也可能给出关键限定。 |
| [Self-Consistency](https://arxiv.org/abs/2203.11171) 和 [Beyond Hallucinated References，2026 年 12 月预印本](https://arxiv.org/abs/2612.14537) | 多样化推理可供一致性选择，近期对照表明更深检索和更多轮次的收益依模型而异 | 完全相同的贪心调用不足以提供独立投票。对有分歧的事实只考虑独立定位或异模型复核。优先比较相同资源下发布 F1、误放率、截断和失败成本。 |

**跨篇判断要能回溯到各前提。** 先把每篇直接报告的结果分别绑定，再检查指标定义、数据集、划分、设备、样本和统计口径。共同结论须有每篇的支持。若命题相反，先判断实验条件是否相同。只有条件齐备且相反陈述明确，才可标为分歧。推导结果列出全部输入和规则，缺少一篇的必要支持则只给各篇事实和缺口。[CoBiT，EMNLP 2026](https://aclanthology.org/2026.emnlp-main.44/)使用 707 对微调措辞的正反命题分离排序与生成的确认偏差。建议开发时交换比较方向、撤掉关键条件、把同题另一篇作为错源，观察输出是否相应改变。[代码库](https://github.com/Presence76/Confirmation_bias_evaluation)的许可证文件与 README 分别显示 MIT 和 CC BY-NC 4.0，此处只参考评测思想。

## 三、检索和 PaperRank

2.5 离线评测把全集交给模型排序，产品对长文有 64 段候选限制。[原始工作台](../research/quality.py)在按篇提取后对候选并集按余弦排位，[后续分项融合](../research/slots.py)又有一套余弦先验。两路可能高度相关。检查 PaperRank 的价值时，应在同一候选池上分别比较纯余弦、训练头、BM25、排名融合、交叉编码和最终选择。按题报告首次相关块名次、去重原文块 nDCG、多项事实 Recall@5/10/20 与发布后的有据答全。

| 候选技术及原始资料 | 本机适用条件与风险 | 如何判断有用 |
|---|---|---|
| [倒数排名融合 RRF](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf)、[本项目融合代码](../paperlens/ranking/hybrid.py) | 固定候选总量，按各独立检索器的名次投票，每个段 ID 每路最多一票。保留稀有方法名、缩写、条件和表号的字面召回。 | 2.5 历史题上 BM25、Qwen 和 V2-B 的 R@10 分别为 .445、.363、.397。[分项融合](../artifacts/agent26/historical_retrieval.csv)加交叉编码从 .484 到 .536。需要同预算去向量、去训练头和去交叉编码的开发对照。 |
| [Contextual Retrieval](https://www.anthropic.com/research/contextual-retrieval)、[Late Chunking](https://arxiv.org/abs/2409.04701) 和 [实现，Apache-2.0](https://github.com/jina-ai/late-chunking) | 前者用上下文前缀改善 BM25 与向量，后者先编码长文本再在分段范围池化。Qwen3 官方用末个有效 token，替换为片段均值还会改变原 PaperRank 输入分布。 | 优先在索引侧加入从文档抽取的标题、章节和表头，并保存原文单独用于核验。比较孤立行与条件缺口的召回。Anthropic 报告的 5.7%→1.9% 是特定配置下的 1−Recall@20，不能当作预期答全增幅。 |
| [Qwen3 Embedding / Reranker](https://arxiv.org/abs/2506.05176)、[作者示例](https://github.com/QwenLM/Qwen3-Embedding)、[向量模型](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)和[重排模型](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) | 两个 0.6B 权重均为 Apache-2.0，代码库未核到独立许可。现成编码器支持跨语言检索，重排器用 yes 和 no 的末位 logit 差。4B 版两者各约 7.49 GiB。 | 保留原问题、英文检索指令及限定词，对多篇问题按维度重排。用同候选对照成本，别把相关排序分当校准置信度或蕴涵概率。 |
| [BGE-M3](https://arxiv.org/abs/2402.03216)、[FlagEmbedding，MIT](https://github.com/FlagOpen/FlagEmbedding)、[BGE 权重，MIT](https://huggingface.co/BAAI/bge-m3)、[BGE Reranker v2 M3，Apache-2.0](https://huggingface.co/BAAI/bge-reranker-v2-m3) | 前者统一稠密、稀疏和多向量检索，原 PaperRank 不能直接换用不匹配的特征。后者是约 2.12 GiB 的多语交叉编码器。 | 用固定短名单只换重排器比同时更换检索器、重建索引和重训排序头更易归因。只有同义或中英错配造成实质损失时再比较新编码器。 |
| [OpenScholar 检索器](https://huggingface.co/OpenSciLM/OpenScholar_Retriever)与[科学文献重排器](https://huggingface.co/OpenSciLM/OpenScholar_Reranker) | 前者为约 415 MiB 的继续预训练 Contriever，标注 Apache-2.0。后者基于 BGE，英文，约 2.09 GiB，卡片标签 MIT 与正文 Apache-2.0 有冲突。 | 领域候选。先独立测英文论文事实与“同题不同条件”负例，不能假设为中文优化。许可冲突解决前不分发权重。 |
| [EmbeddingGemma 2，Apache-2.0](https://huggingface.co/google/embeddinggemma-2)、[Jina v5.1 Omni Nano](https://huggingface.co/jinaai/jina-embeddings-v5.1-omni-nano-retrieval)、[Jina Reranker v3.5](https://huggingface.co/jinaai/jina-reranker-v3.5) | Google 多模态编码器约 1.39 GiB，Jina 两个版本标注 CC BY-NC 4.0，后者采用列表式重排且标注自定义代码。 | 仅做候选调查。列表排名需检查候选顺序和批大小敏感性。保留本机不执行模型仓远程脚本的约束。 |

**训练决策。** 2.5 的 [V2-B 训练记录](../artifacts/v2/models/challenger.json)来自同篇排序。多文场景新增同名指标、不同论文和条件的干扰。若开发误差集中于这些情形，可借鉴 [RocketQA](https://arxiv.org/abs/2010.08191) 的困难负样本去噪，[代码为 Apache-2.0](https://github.com/PaddlePaddle/RocketQA)。保留同题所有正例，排除同义段、同源近重复和必要的相邻段，以固定份额混合随机负样本与同主题错条件段。逐对排序检验先后次序，列表损失可给同题多正例保留质量。与同特征均匀抽样作对照。[QASPER](https://arxiv.org/abs/2105.03011) 的[数据卡](https://huggingface.co/datasets/allenai/qasper)标注 CC BY 4.0，旧测试结果已在历史项目公开。新增独立测试应另行隔离，按论文切分，用验证集定轮次和配置。训练头能否改善整题仍须独立验证。

## 四、表格与数值

[历史 PDF 复查](anchors/summary.json)显示 28 项已标注表格事实中，只有 10 项的上下文在同一块，其余需要 2 至 4 块。通过真实上传路径，仅 13 项绑定到正确表号和网格，另 2 项表号错误、13 项无网格。2.5 [现有抽取](../docs/agent-tables.md)已经能恢复部分多层表头和坐标。旧[核验](../research/strong_verify.py)可能先取长表开头 1,400 字符，[表格补查](../research/referee25.py)匹配到正确单元格也不会自动撤销先前基于裸值的拒收。把整张表拼成长文本会再次遇到相同问题。

| 原始依据 | 适合的材料 | 本轮检验方式 |
|---|---|---|
| [PyMuPDF](https://github.com/pymupdf/PyMuPDF) 及 [Page 接口](https://pymupdf.readthedocs.io/en/latest/classes/page/index.html)，AGPL-3.0 或另行商业授权 | 已有文字层和词框的论文，CPU 可处理 | 表号、标题框、分组、每级列头、单位、脚注与数据行共同指向原页。检查物理页回读、同值错列和多子表错绑。 |
| [MinerU2.5](https://arxiv.org/abs/2509.22186)、[项目](https://github.com/opendatalab/MinerU)、[许可](https://github.com/opendatalab/MinerU/blob/master/LICENSE.md) | 版面识别与局部识别分阶段完成。可利用现有单篇解析。新 [4.5 ONNX 清单](https://huggingface.co/opendatalab/MinerU-4.5_models_onnx)的 UNet / LynxTSR 表格组件合计约 53.7 MiB | 先从失败类型中挑开发页，对照真实行列和单位。新清单标 Apache-2.0，软件另有商业阈值及在线服务标识附加条款。历史两个模型快照没有明确许可标签，不随仓库发布。 |
| [Docling](https://arxiv.org/abs/2501.17887)、[代码，MIT](https://github.com/docling-project/docling)、[TableFormer](https://arxiv.org/abs/2203.01017)、[V2 预览权重，Apache-2.0](https://huggingface.co/docling-project/TableFormerV2) | 约 200 MiB 的结构模型根据表图生成 [OTSL](https://arxiv.org/abs/2305.03393) 和单元格框，再匹配原 PDF 文字 | 表图裁错和跨列合并仍会传递错误。只在出现网格缺口的页面实验，同时报告漏检与错绑。预览版与默认模型要分开记录。 |
| [PubTables-1M / Table Transformer](https://arxiv.org/abs/2110.00061)、[已归档实现，MIT](https://github.com/microsoft/table-transformer)、[结构模型，MIT](https://huggingface.co/microsoft/table-transformer-structure-recognition-v1.1-all) | 识别行、列、合并单元格，结构权重约 110 MiB | 框和拓扑可用作独立复核，仍需另找区域、回填文字和核查单位。不能把结构指标当数值问答准确率。 |
| [ColPali](https://arxiv.org/abs/2407.01449)、[实现，MIT](https://github.com/illuin-tech/colpali)、[Qwen3-VL 检索与重排](https://arxiv.org/abs/2601.04720)、[实现，Apache-2.0](https://github.com/QwenLM/Qwen3-VL-Embedding) | 可在文本抽取失败时先找视觉匹配页。[ColPali](https://huggingface.co/vidore/colpali-v1.3) 的适配器 MIT，主干另受 Gemma 条款约束。Qwen 两个 2B 权重各约 3.96 GiB | 只改善找页。应测原始检索漏掉且新找回的页及其后可定位的单元格。多向量索引还须测实际存储和检索成本，[ReLI，2026 年 12 月预印本](https://arxiv.org/abs/2612.10866)可供大库阶段参考。 |

**把值的来源与计算分开测试。** [TAPAS](https://arxiv.org/abs/2004.02349) 将格子选择和聚合分开，[代码 Apache-2.0](https://github.com/google-research/tapas)。[TAT-QA](https://arxiv.org/abs/2105.07624) 和 [FinQA](https://arxiv.org/abs/2109.00122) 的[表文联合](https://github.com/NExTplusplus/TAT-QA)及[算式标注](https://github.com/czyssrs/FinQA)仓库均为 MIT，主要研究财报。借鉴操作数定位和可复算中间结果，不能将财报成绩挪用于论文。[EASE，ACL 2026](https://aclanthology.org/2026.acl-long.10/)按实体筛取跨表子集，[ProbeTQA，EMNLP 2026](https://aclanthology.org/2026.emnlp-main.900/)用可执行见证检验训练样本。这里可保留最小原表片段及关联限定，用受限算子复算，避免执行模型生成的任意代码。

1. 模型只定位操作数的候选 ID 和运算意图。程序回查表格 ID、页、行、列、实验组、指标定义与单位。别把置信区间端点、均值和标准差、脚注、负号或缺失符号混在一起。
2. 从原字符串创建 [Decimal](https://docs.python.org/3.12/library/decimal.html)，计算前统一同量纲单位。百分比按原表尺度记录。百分值之差使用百分点，相对变化用新旧差除以旧值再乘 100%。分母为零、方向不明或同值对应多列时标出缺口。
3. 排名与最值要验证集合完整性、指标方向和并列。均值需要明确样本集合与权重。跨表计算要求各输入约束兼容，提供所有操作数及其直接引文，区分原报值与系统推导。分别记表格定位、操作数、运算和完整带引文答案的正确数。

## 五、引文归属与中英核验

[ALCE](https://aclanthology.org/2023.emnlp-main.398/) 的[代码](https://github.com/princeton-nlp/ALCE)和 [FActScore](https://aclanthology.org/2023.emnlp-main.741/) 的[代码](https://github.com/shmsw25/FActScore)均为 MIT。[RAGChecker](https://arxiv.org/abs/2408.08067) 的[实现为 Apache-2.0](https://github.com/amazon-science/RAGChecker)。三者分别提示要检查整组出处是否足以支持陈述、每条链接是否有贡献、每条原子事实是否有依据，以及检索与生成分别损失了什么。只考察发布后精确率可能偏爱少答。需要并列报告回答覆盖、原子精确率、参考事实召回、整句充分支持率、链接有效率和缺证误答。

[分解误差研究](https://aclanthology.org/2024.starsem-1.13/)与 [Verify with Caution](https://aclanthology.org/2025.findings-acl.1175/)说明，切分、指代、省略语、改写和远距离证据都会影响核查。可借鉴 [SegmentFact，Findings EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.1584/) 共享邻域证据，仍须按篇、实验组、条件和否定范围隔离。拆分时应把同一句共用的主语和限定复制给相关分句。若只支持半句，保留有据部分并标明未证实部分，修订后重新核查。否则把判断从整句移到碎片上就会高估事实精度。

| 可核查的本地方案 | 选定权重文件 | 用途与局限 |
|---|---|---|
| [现用英文 NLI，Apache-2.0](https://huggingface.co/cross-encoder/nli-deberta-v3-small) | 541.3 MiB，`fa28048` | 输出顺序为矛盾、蕴涵、中立。先取包含证据的窗口，前提放原文，假设放待核查的原子。超过长度的条件和数字可能被截断，需记录实际保留内容。 |
| [mDeBERTa 多语 2.7M，MIT](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) | 531.8 MiB，`b5113eb` | 有 27 种语言训练材料及翻译样本。模型卡所列 XNLI 每种语言 5,010 条，中文 .803，英文 .871。仍须测英文证据对应中文主张。输出为蕴涵、中立、矛盾，直接沿用旧下标会把中立读成支持。 |
| [DeBERTa MNLI / FEVER / ANLI，MIT](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli) | 351.8 MiB，`6f5cf0a` | 英文独立对照，标签顺序同上。分层审计相同措辞、同义改写、缺少限定与明确冲突，重新在开发样本检查阈值。 |
| [MiniCheck](https://arxiv.org/abs/2404.10774)、[代码 Apache-2.0](https://github.com/Liyan06/MiniCheck) 与 [Flan-T5-Large 权重 MIT](https://huggingface.co/lytang/MiniCheck-Flan-T5-Large) | 2.92 GiB，`96eafd0` | 二元支持评估可交叉复核，不直接区分矛盾与缺证。清单记录的是 .bin 文件，未经安全与运行时复核不加载。 |
| [Nemotron 3.5 Decision 8B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16) 和 [GGUF](https://huggingface.co/ggml-org/NVIDIA-Nemotron-3.5-Decision-8B-GGUF) | 原版 15.81 GiB，Q4_K_M 5.37 GiB | 原版标 OpenMDW-1.1 和 Linux，转换版标 Apache-2.0，专用决策 API 有别于当前聊天接口。许可及部署未解决，暂缓。 |

**同一批初稿做五路判别。** 包括保留全部、旧批量复读、逐句复读、原子核验、独立语义模型。为每条原子记录原句 ID、来源、原文跨度、页和坐标，核查实体、条件、方向、单位与蕴涵。明确反例才记 CONTRADICTED。找不到证据记 INSUFFICIENT。整句部分支持记 PARTIALLY_SUPPORTED，并保留子项判断。独立标注与机制输出分开，对照计算正确原子误拒数除以全部正确原子，以及错误原子误放数除以全部错误原子。对真正缺证但未证伪的陈述另计。模型间的一致率本身不能给出这两个错误率。

## 六、16 GB 生成与推理选择

面向本机的首个模型对照优先采用原 gpt-oss 与 Gemma 4 12B IT Q4_0，固定相同证据文本、来源编号、任务、输出字段和核验路径。先短样本检查模板、中文、数值、完整 JSON 和停止原因。若两者都能有效输出，再分开测推理开关与输出上限。语言模型自带分词器、模板和量化不同，所得差异只能归于这组完整配置。未获得同证据对照前保留历史模型作为基线。

| 发布方资料 | 固定文件规模 | 本机可行性及实验意义 |
|---|---|---|
| [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b)、[Harmony](https://github.com/openai/harmony)、[GGUF](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF)，Apache-2.0 | MXFP4 11.28 GiB，`41e8a94` | [旧 16K Q8 缓存实验](../eval24/DEVELOPMENT.md)设备峰值 13,444 MiB，[2.5 记录](../eval25/RESULTS.md)最高 13,474 MiB。保留聊天模板与 final 通道，记录完成状态和 token 预算。 |
| [Gemma 4 12B IT](https://huggingface.co/google/gemma-4-12B-it)、[QAT 来源](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-unquantized)、[GGUF](https://huggingface.co/ggml-org/gemma-4-12B-it-GGUF)，Apache-2.0 | Q4_0 文本 6.72 GiB，`501d13d` | 原卡 256K 窗口、GPQA Diamond 78.8%、MRCR v2 八针 128K 平均 43.4%。这些数字均非本机量化版科研问答结果。先用无投影器的文本模型，分别检查关闭思考时的空标签、短答案及启用思考后的截断。 |
| [Qwen3-14B-GGUF](https://huggingface.co/Qwen/Qwen3-14B-GGUF)、[1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)、[8B](https://huggingface.co/Qwen/Qwen3-8B)，Apache-2.0 | 14B Q4_K_M 8.38 GiB，`530227a` | 原生 32,768，14B 提供中文对照。推理模式按卡片核查采样配置，贪心可能退化。已有小模型及旧 8B 运行时 NF4 可作低开销对照。 |
| [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) 和 [4B](https://huggingface.co/Qwen/Qwen3.5-4B)，Apache-2.0 | 原始文件 17.98 与 8.68 GiB | 9B 官方 GPQA Diamond 81.7、IFEval 91.5。需支持其架构的后端与额外量化。若小模型的结构化输出明显失败，可单独测 4B。公开榜单不证明中英错引更少。 |
| [Qwen3.8-27B](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF)、[Qwen4-35B-A3B](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF)，Apache-2.0 | Q4_K_M 18.07 和 30.64 GiB，后者三分片 | 仅文件已超可用显存。激活参数量不等于常驻权重。混合卸载需另测延迟、主存与长输入稳定性。 |
| [Phi-4 Reasoning Vision 15B，MIT](https://huggingface.co/microsoft/Phi-4-reasoning-vision-15B) 和 [OpenScholar 8B](https://huggingface.co/OpenSciLM/Llama-3.1_OpenScholar-8B) | 原始文件 28.16 与 14.96 GiB | 前者主要英文，16K，需量化或卸载。后者英文领域权重标 Llama 3.1，卡片正文写 Apache-2.0。暂不分发或默认接入。 |

参考 [llama.cpp b13656，MIT](https://github.com/ggml-org/llama.cpp/releases/tag/b13656) 的[服务接口](https://github.com/ggml-org/llama.cpp/blob/b13656/tools/server/README.md)和[约束语法](https://github.com/ggml-org/llama.cpp/blob/b13656/grammars/README.md)。启动后查 `/props`，通过 `/apply-template` 和 `/tokenize` 确认实际长度。按模型设推理模板和 KV 类型，给输出、缓存、CUDA 工作区及桌面进程留空间。JSON Schema 转换只支持子集，解析后校验字段、来源 ID、引用可定位性与数值。超限、无正文、非预期停止、后端降级和加载失败都应计入原分母。大模型依次装卸，下一阶段开始前检查前一进程和显存回落。表中只列权重磁盘字节，不含投影器、分词器、缓存、其他进程或分片载入开销。

## 七、基准与复核

[LitTraceQA，2026 年 8 月预印本](https://arxiv.org/abs/2608.07370)把选篇、页内定位与结果区分，公开开发部分有 26 道单篇和 29 道多篇。[RESEARCHQA，TACL 2026](https://aclanthology.org/2026.tacl-1.62/)覆盖 75 个领域、约 2.1 万问题及 16 万条评分条件。后者提醒核查引用和限制条件，不能只看概述是否流畅。两者只用于设计参考。正式评测应预先隔离论文及近重复文本，锁定题目、原文、计算精度、别名、评分门槛、模型、代码和配置。原评分与修订评分分列，冲突样本保留来源和判定理由。匿名 AI 复核须注明模型或流程、抽样与不确定项，单列人工核验的实际范围。

按相同题目配对报告净提升和两向变动，同组题复用论文时以组为单位配对重采样。分母较小的任务同时报告原始计数，零分母留空。单题 McNemar 精确检验只作辅助，组内依赖会影响其假设。开发集上的筛选结果和多重尝试不得进入正式显著性结论。

### 可重放材料

[固定版本表](sources/models.json)含 42 个公开仓库快照的 69 个所选文件，记录完整 commit、文件名、字节数、LFS SHA-256、访问条件、许可标签和适用限制。2026-12-23 在线复查通过，含五个 NLI 配置的标签顺序。核查限于元数据，不等于下载、校验实际文件、解码验证或部署成功。卡片标签与许可证正文须分别复核，尤其是适配器、主干和转换版。已选候选的项目下载逻辑见[安装脚本](../scripts/fetch_accuracy.py)。除上表明确列出的本地研究记录，本文中的候选及预期均不算实测提升。本机最终选型以版本锁定、原始输出和实验记录为准。

```powershell
.\.venv-agent\Scripts\python.exe -B eval26\sources\history.py
.\.venv-agent\Scripts\python.exe -B eval26\sources\verify_models.py
.\.venv-agent\Scripts\python.exe -B eval26\sources\verify_models.py --online
```

前两条命令离线核对历史统计和清单，第三条只向 Hugging Face 查询公开的固定 revision 元数据及 NLI 配置。没有论文上传或外部模型推理。

## 八、从多跳证据到可验证结果

于 2026-12-23 追加查阅 [PILAR](https://aclanthology.org/2026.findings-emnlp.128/)、[DocHop-QA](https://aclanthology.org/2026.emnlp-main.2563/) 和 [LitTraceQA 正式论文](https://aclanthology.org/2026.groundlm-1.81/)。只参考论文方法，未引入三者代码、模型或基准题。PILAR 将文档中分散的事实与页面和实体相连，对复合问题的收益尤其值得检查。DocHop-QA 强调没有明确超链接时的跨来源连接。LitTraceQA 把选篇、证据定位和答案正确性分别考察。本项目给定三篇 PDF，不能用这一实验评价大规模文献发现。

这些证据支持下述开发对照。在不改变同一份已生成草稿的前提下，逐项限制可选补证范围，要求修订稿再次核对直接原文。保留前后判定、修订来源、错误释放和正确误拒。针对数值，将表内控制变量与表外实验设置分开。用原单元格锚定操作数，正文只补条件和解释，不能生成缺失的数值。横向结论须回查每篇实际提供的前提，点击任一论文时只显示这篇的引文。以上均需在开发集按真实完整答案检验。

已实测的两处重要限制见[模型对照](MODEL_COMPARISON.md)与[表格重放](layout/README.md)。同原文的更长推理预算仍会截断，准确定位目标数值也不保证条件恢复。开发表格中保留全层表头恢复 1,117 个严格命中，只显示末级标签降至 250 个。两个干预分别作用于生成和表格解释，不能把组合系统的变化归因于其中任何一个。
