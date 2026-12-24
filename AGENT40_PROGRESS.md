# PaperLens 4.0 实验与接力

## 冻结约定（2026-12-24）

在现有开发分支 `livio/paperlens-agent-3.0` 继续。起始 HEAD 为 `80031be`，接手备份为本机 `.local/agent40/handover-80031be.zip`，内含 31 个文件和逐文件哈希。源码恢复点 `0ce1b89` 已核对 origin。31E 不在可选配置内。31D 原归档 SHA256 为 `fe550822cd0848b6cb9c7cb7fc5a59710d73cbddd4d81ae09c84b8971785c36d`。旧清单列出的文件中只有 desk26 和 report 字节不同，旧清单没有覆盖所有模块。

1. 先以新编号回放十题，原评分器、温度 0、种子 240、16K Gemma、现有 PaperRank 2.6 和原版 Qwen3-Reranker。冻结 LoRA，避免重复训练。旧题只回归和分析。
2. 新公开英文 PDF 开发题按论文族划分，答案与定位只在发布后读。先冻结输入、评分和所有分母。A 为 31D，P 仅改变正文证据构建，R 再加按要点分配的混合检索，G 再加有据生成、缺口补检和核验。优先做 A/G 配对，再用 P/R 定位增益。比较时固定 PDF、问题顺序、模型和预算。小批试验按预声明整批报告，不从中挑题。
3. 主指标为严格答全题数 / 全部题数，失败和不当拒答计 0。次指标为原文定位命中的必要事实、确定性计算、逐条独立语义支持、比较结论完整性。记录候选、上下文、初稿、核验、发布、耗时与设备峰值。语义审查单列错归属、缺关键限制、附加错误、误拒。自动缺失不自动解释为模型错误。
4. 各候选先运行一轮。不在同一失败上连续改提示。出现 OOM 降低批量一次并另记运行编号。若无答全增益或出现新增事实错误，保留对照并按阶段分析。以实测决定默认配置，未达 80% 时继续开发集诊断。独立留出须在配置和评分冻结后一次执行，禁止用结果调参。不同来源的指标不合并。
5. 不上传新题答案、私人文件、PDF、原始工作区或模型。保留完整本机记录，Git 只记安全的代码、协议、聚合和去标识结果。

## 首题与环境

```powershell
.venv-agent/Scripts/python.exe -X utf8 -m eval26.database start
.venv-agent/Scripts/python.exe -X utf8 -u -m eval26.native 26-REPLAY40-31D --suite numeric --profile accuracy-31d
.venv-agent/Scripts/python.exe -X utf8 -m eval26.development_scores 26-REPLAY40-31D
```

编号独占，重复实验换新编号。隔离 PostgreSQL 18.7 + pgvector 0.8.7 监听 127.0.0.1:55446。首题从 HTTP 上传进入工作台，检查点、版本记录及落盘答案一致，dev26-01 命中 2/2 事实和 2/2 计算，60.66 秒，设备峰值 9870 MiB。

## 数值回放结果

十题全部从空项目完成，未复用旧项目。逐题比对原 31D，`insights`、`synthesis`、`evidence` 完全一致。答全 9/10，事实 28/28，计算 14/15，平均 49.274 秒，峰值 9972 MiB。28 项事实在候选、上下文、初稿、最终答案均可定位。dev26-20 两次提出同一普通除法，未满足百分比要求，计算缺失。自动指标未覆盖额外角色错误和个别比较遗漏。新归档 SHA256 为 `427713761c52921a3f88ba24b62e0a72a4fc80b095f307281a91474778b367d7`。

原始输出留在本机 `artifacts/agent26/26-REPLAY40-31D.jsonl.gz`，逐题计数在 [回归结果](eval40/26-REPLAY40-31D.json)。[归属检查对照](docs/agent40-citations.md) 单独重放 52 次历史运行，31E 的实体角色检查在原版 21 题引起两题退步，采用仅拦截明确冲突的独立候选。

## 新开发与留出冻结

新开发集 `.local/agent40/dev` 为引力波、气候、遥感三个论文族，共 9 篇 12 题，41 项事实和 3 项计算。全量清单 SHA256 为 `a378b3c2b65c16ea2fd42028c0d4ad9e4cb81ce07dc16c37437bd8f0c4b458af`。前六题为固定 pilot，后六题为 extension。独立留出单列，输入和评分凭据分离。评测仍走本机 FastAPI、工作台、PostgreSQL，完整答案在本地 runs 归档，审计从核验前检查点取初稿。原评分程序不改。以下命令只适用于具备本机冻结数据的环境。

```powershell
.venv-agent/Scripts/python.exe -B -X utf8 -m scripts.audit40 26-REPLAY40-31D
.venv-agent/Scripts/python.exe -B -X utf8 -m scripts.metrics40 26-REPLAY40-31D
.venv-agent/Scripts/python.exe -B -X utf8 -u -m scripts.eval40 26-DEV40-31D development accuracy-31d
.venv-agent/Scripts/python.exe -B -X utf8 -m scripts.audit40 26-DEV40-31D
```

## 31D 在新论文上的对照

真实工作台 `26-DEV40-31D` 全部 12 题完成，无回退。严格答全 2/12，事实 24/41，确定性计算 0/3，均时 40.685 秒，峰值 9956 MiB。37 项进入候选与上下文，初稿匹配 26 项，核验后又损失 2 项。初稿统计使用绑定后的内容，故原始输出的格式或引文错误也会形成损失。独立审阅者对照各断言自身引文，判定 3/12 答全，22/29 断言得到完整支持，10 条被误拒（含重复和可复算项），3 条额外错误。审查由独立代理执行，未使用留出数据。[自动计数](eval40/26-DEV40-31D.json) 与 [语义计数](eval40/26-DEV40-31D-review.json) 分列。

## 第一轮实现与对照

实现名与上方设计对应为 A = `accuracy-31d`、P = `accuracy-40p`、R = `accuracy-40r`、G = `accuracy-40a`。P 含正文句界、表格物理边界和行列名绑定，效果按整组解释。R 额外进行按论文和实验条件拆分与交叉重排。G 额外引入证据矩阵、补检、二次重绑、归属检查和操作提示。三个新配置均已接入真实工作台，默认配置保持不变。独立分析表格格点的本地记录位于 `.local/agent40/dev/table-coverage-40b.json`。新 9 篇 207 页上可定位格点从 4/6 到 6/6，表格数从 23 到 24，单元格从 596 到 790。旧 14 篇 351 页的表格数量与格数保持 121 和 10746。

```powershell
.venv-agent/Scripts/python.exe -B -X utf8 -m scripts.metrics40 26-DEV40-31D
.venv-agent/Scripts/python.exe -B -X utf8 -m scripts.review40 26-DEV40-31D
.venv-agent/Scripts/python.exe -B -X utf8 -u -m scripts.eval40 26-DEV40-A development accuracy-40a
.venv-agent/Scripts/python.exe -B -X utf8 -m scripts.audit40 26-DEV40-A
.venv-agent/Scripts/python.exe -B -X utf8 -m scripts.oracle40 --check
.venv-agent/Scripts/python.exe -B -X utf8 -u -m scripts.oracle40
```

开发诊断仅给阅读器看定位包含的完整 PDF 段落和论文标题，不提供标准答案。CPU 预检为 9 道非数值题、18 个原段、35/35 项来源可定位。该诊断跳过检索和核验，单独记录。

## 工作台选择与单次留出运行器

2.6 本地增强的问答策略可选 30A、31D 与 40A，旧项目保留已有选择。关闭本地增强后移除不兼容策略。Chrome 生产构建交互验证包含保存、重开、关闭增强和请求体，3 项通过，拦截了 API，仅用于界面检查。`scripts.blind40` 支持独立的代码与权重预检。20 题 25 篇的单次留出清单 SHA256 为 `c458a2755592253ad55b7fe71d7404b2c81a680898c240ff06aa9737c1b1b0a0`，按题保存输出与传输错误。输入、答案键、评审包与原始日志仅本机持有。

```powershell
npm.cmd --prefix studio run build
npm.cmd --prefix studio run test:e2e -- accuracy.spec.ts compat.spec.ts --grep "restore the saved profile|built workbench|new and legacy projects" --output="../.local/agent40/ui-check"
```

## 40A 首轮配对与理想证据诊断

同 9 篇论文、12 个问题，[40A 自动计数](eval40/26-DEV40-A.json) 由 2/12 到 3/12，事实 24/41 到 25/41，计算 0/3 到 1/3。按完整原文定位，候选和上下文均从 37 降到 34，初稿 27，核验损失 2。严格答全新增一题。[独立语义审查](eval40/26-DEV40-A-review.json) 仍是 3/12，新增两题同时失去两题。逐条引用支持从 22/29 到 33/38，误拒从 10 到 3，额外错误从 3 到 1。第 12 题因行内引文格式无有效输出，计 0。均时 40.661 秒，设备峰值 10002 MiB。未采纳为默认。

浏览器检查使用同一实验库，核对第 8 题发布的原表读数与计算，点击单元格可在原 PDF 第 12 页同时高亮单元格和行列标题，Markdown 导出触发下载。该次操作没有再请求推理。

正确证据诊断绑定后的初稿严格 5/9、26/35 项。题号 01、02、03、05、06、07、09、11、12 的命中依次为 4/4、3/3、0/3、4/4、4/4、6/6、3/3、2/4、0/4。第 09 题否定和命中的事实未落在同一条声明，严格纠错未通过。独立复核原始输出内容 8/9，34 条声明有 28 条绑定成功，25/28 得到各自引文完整支持，含引用要求整题 6/9。日志哈希 `bb1ad94c5e85bee2e0f7e77d50087cdb9a46e085f7f1348eda49f8815a9f7e0d`。两题分别生成了不存在的证据编号和紧贴中文标点的重复引文。诊断支持先修复证据绑定，再评估更大模型的必要性。

消融固定前六题，对照完整实验中的相同前缀。P、R 各跑一次，同一设备串行。后六题不用于此项消融。

## 40B 候选与运行前检查

40B 使用相同权重和上下文上限，增加一次原文定位请求，模型先给每个要点选择对应论文的短语，程序在卡片中逐字核对，仅把真实来源传给写作阶段。按页边和跨页重复检测页眉页脚。子段恢复父段须通过原文标识、偏移及坐标检查。核验沿用聚焦后的上下文。分开记录原检索、初始上下文、首稿上下文、补检及发布结果。

引文编号限制在实际展示的集合内。文末引文和结构化引文一致才可消除重复。论文标题年份仅在已绑定的完整标题或主标题中排除出实验数字校验。补答限定来源，按明确要点标记关闭已解决的缺口。

表格轴 41 要求指标末尾的坐标确实属于当前组，跨行列单位按原文大小写和指数匹配。计数类比较须由单一题注对象、同表同行、唯一变化列、题中指明的项目、无单位整数和两项独立查值共同支持。旧十题 13 次历史提案在离线回放中保持原结果，3 道新题的已有提案可执行计算由 1/3 到 3/3。该回放不计入工作台成绩。运行前关联回归 407 项通过。

```powershell
.venv-agent/Scripts/python.exe -B -X utf8 -u -m scripts.eval40 26-DEV40-P pilot accuracy-40p
.venv-agent/Scripts/python.exe -B -X utf8 -u -m scripts.eval40 26-DEV40-R pilot accuracy-40r
.venv-agent/Scripts/python.exe -B -X utf8 -u -m scripts.eval40 26-DEV40-B development accuracy-40b
```

各组结束后执行 `scripts.audit40`、`scripts.metrics40`，独立审阅完成后执行 `scripts.review40`，参数为各自编号。每次实验独占编号，重现时使用新编号。

## 固定前六题消融

| 策略 | 严格答全 | 语义答全 | 候选/入文/初稿/发布事实（各 20） | 断言得到支持 | 误拒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 31D | 2/6 | 2/6 | 20/20/15/14 | 15/15 | 6 |
| [40P](eval40/26-DEV40-P.json) | 2/6 | 2/6 | 17/17/15/14 | [18/19](eval40/26-DEV40-P-review.json) | 2 |
| [40R](eval40/26-DEV40-R.json) | 2/6 | 3/6 | 17/17/16/16 | [21/22](eval40/26-DEV40-R-review.json) | 1 |
| 40A | 2/6 | 2/6 | 17/17/16/16 | 18/21 | 0 |

P、R 均时 42.954、43.253 秒。R 相比 P 多覆盖两项发布事实，独立复核多一题，严格答全相同。样本中仅有两个论文族，无法据此断言检索普遍改进。

工作台已增加 40B 选项，保留旧项目配置。前端构建和三项设置兼容检查通过。一次评估脚本在创建尝试锁前校验投影，逐题先刷盘再原子改名，增加本地推理动态库指纹。未修改评分规则。只校验了 20 个输入、25 份 PDF 的格式与摘要，未启动留出实验。
