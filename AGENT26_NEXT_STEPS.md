# 恢复入口

先读 AGENT26_PROGRESS.md、AGENT26_EXPERIMENTS.jsonl 和本文件。根目录 D:\Projects\PaperLens，PowerShell 7，.venv-agent\Scripts\python.exe -B -X utf8，HF_HUB_OFFLINE 和 TRANSFORMERS_OFFLINE 仅进程设置为 1。所有 GPU 重任务串行，检查 nvidia-smi、活动进程和 .local/agent26 下日志。不要覆盖原始实验。

1. 在 140ed91 的实现上重放 65 题实际检索中间序列，验证与历史记录一致性。核对 PDF、切块、生成、核验、评分。保留证据缺失、新增和交叉路径。
2. 完成 56 道有据题的 Oracle A/B/C 与匹配预算、核验消融、独立语义复核。仅将真实原文和问题送进本地模型。
3. 阅读调研材料，开发集实施检索、表格、原子事实与核验优化。独立训练、验证、比较后再选择，不复用已曝光历史测试作为新测试。新留出推理前严禁打开其答案，只有独立编题员可读写。
4. 正式冻结前确认模型、代码、数据、指标、运行限制和生产路径。两版走同一用户选择的每组 3 篇 PDF，主评测只跑一次。生成评分分离。保留全部失败、统计及匿名 AI 核查。完成本地真实浏览器和恢复验证，更新文档。

并行目录约定：holdout 只写 eval26/heldout 和 eval26/curate，evidence 只写 eval26/anchors，research 只写 eval26/RESEARCH.md 和 eval26/sources。主线程统一提交。
