# 恢复入口

先读 AGENT26_PROGRESS.md、AGENT26_EXPERIMENTS.jsonl 和本文件。根目录 D:\Projects\PaperLens，PowerShell 7，.venv-agent\Scripts\python.exe -B -X utf8，HF_HUB_OFFLINE 和 TRANSFORMERS_OFFLINE 仅进程设置为 1。所有 GPU 重任务串行，检查 nvidia-smi、活动进程和 .local/agent26 下日志。不要覆盖原始实验。

1. A/B/C/D/F/K 与双方案三种子训练、验证已完成。GPU 84969，日志 .local/agent26/oe-{1,2,3,4}.log。gthink 单题至多 39 秒，结束后同命令继续 extended、small、qwen。保留全量，失败只做技术恢复。完成 eval26/MODEL_COMPARISON.md。
2. 开发计划 eval26/DEVELOPMENT_PLAN.md。先做表格操作数召回 CPU 与代码、R02/R03 原生检索 GPU、实际问答开发和语义复查。新 rank 位于 .local/agent26/rank/full，需用于实际 Index + QA。用 eval26.lab.activate('dev') 在导入 research 之前设置隔离路径。评测器独立实现 eval26.scoring.Scorer(questions,with_geometry(papers,pdf_by_id),locators)，评分只可在生成结束后，2.6 格式 native row 需含 mapping 从 native id 到 source id，insights、evidence，表格带 observations。正式试验与评分进程独立。
3. 阅读调研材料，开发集实施检索、表格、原子事实与核验优化。独立训练、验证、比较后再选择，不复用已曝光历史测试作为新测试。新留出推理前严禁打开其答案，只有独立编题员可读写。
4. 正式冻结前确认模型、代码、数据、指标、运行限制和生产路径。两版走同一用户选择的每组 3 篇 PDF，主评测只跑一次。生成评分分离。保留全部失败、统计及匿名 AI 核查。完成本地真实浏览器和恢复验证，更新文档。

并行约定见进度文件，主线程统一提交。选定源码模块写在 research/accuracy/，桌面工作流新建 research/desk26.py，勿修改原封印文件。保持产品分篇和真实 PDF 路径，分离原版和候选。先在开发集评测检索、核验、表格算术，全路径真实生成和消融后再冻结。Chrome 验收留真实 PNG。正式两臂封存前禁止打开留出评分标注。
