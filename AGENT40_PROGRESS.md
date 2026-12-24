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
