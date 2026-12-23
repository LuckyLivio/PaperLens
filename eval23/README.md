# 2.3 实验入口

[核心结论、负结果与审阅边界](RESULTS.md) · [开发](DEVELOPMENT.md) · [封存](PROTOCOL.md) · [全库一次性评估](heldout/README.md) · [复现与部署](../docs/AGENT23.md)

## 用原记录检查判断

下列命令只处理已有结果。正式和回归的原始回答位于 [artifacts/agent23](../artifacts/agent23)，使用 UTF-8、逐行 JSON 和 gzip。arm 为实际策略，id 连接题库。phase.ledger 保存选中的原文，insights 包含来源和核验结果，evidence 是检索顺序，budget 和 events 记录用量及节点。单次 RAG 沿用原结构，没有独立选句阶段。

~~~powershell
$py = '.\.venv-agent\Scripts\python.exe'
& $py -X utf8 -m eval23.dev_report
& $py -X utf8 -m eval23.report
& $py -X utf8 -m eval23.diagnostics
& $py -X utf8 -m eval23.regression
if (!(Test-Path .local/agent23/anonymous.jsonl)) { & $py -X utf8 -m eval23.prepare_audit }
if (!(Test-Path .local/agent23/survey-blind.jsonl)) { & $py -X utf8 -m eval23.survey_audit --prepare }
& $py -X utf8 -m eval23.semantic_audit
& $py -X utf8 -m eval23.survey_audit
& $py -X utf8 -m eval23.review_stats
~~~

两组匿名材料用固定随机顺序生成。审阅者分别完成逐句核验和综述 rubric 审查后，才将判断与策略名关联。上述脚本重建输入并汇总原有 AI 判断，不会产生新的主观评分。

## 独立重放开发实验

使用已配置的本地依赖和模型。每个命令均写入独立的 .local/agent23/replicas 子目录。原始封存库禁止覆盖。以下各步骤顺序执行，默认 Qwen3-1.7B。

~~~powershell
& $py -X utf8 -m eval23.dev_replay diag01 oracle
& $py -X utf8 -m eval23.dev_replay scan01 scan
& $py -X utf8 -m eval23.dev_replay writer01 writer
~~~

oracle 先重跑 2.2，再依次干预候选段落、正确原句和参考原子事实。scan 固定原始开发排序，运行最终全文候选与补选策略。早期 select1、select2、scan1、scan2 仅保留当时输入、选句、打分和结果供离线分析。writer 读取当时的 select2 选句，便于做同输入模型对照。后续保真检查新增转换方向、抽样总体和目标措辞三类约束，复核状态可能与早期试验不同。8B 需要已安装的本项目专用量化依赖和模型，其配置见 [2.2 技术说明](../docs/AGENT22.md)。

~~~powershell
$prior = $env:PAPERLENS_FACT_MODEL
try {
    $env:PAPERLENS_FACT_MODEL = 'Qwen3-8B-NF4'
    & $py -X utf8 -m eval23.dev_replay writer08 writer
} finally { $env:PAPERLENS_FACT_MODEL = $prior }
~~~

## 项目增量实验

先按[浏览器协议](../studio/acceptance-23/README.md)生成第二轮本地包。保持服务运行，另建同样三篇论文的全量项目。脚本核对固定论文 SHA-256，再把同一批公开 PDF 交给本机服务。全量对照的结果名不得与已有记录重复。

~~~powershell
& $py -X utf8 -m eval23.project_replay --browser v23-second --result replicate-project01
~~~

独立复跑主比较请按[技术说明](../docs/AGENT23.md)使用 eval23.replay。不要拿复本反复优化后再次称为未知测试。
