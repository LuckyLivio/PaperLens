# 恢复入口

先读 AGENT26_PROGRESS.md、AGENT26_EXPERIMENTS.jsonl 和本文件。根目录 D:\Projects\PaperLens，PowerShell 7，.venv-agent\Scripts\python.exe -B -X utf8，HF_HUB_OFFLINE 和 TRANSFORMERS_OFFLINE 仅进程设置为 1。所有 GPU 重任务串行，检查 nvidia-smi、活动进程和 .local/agent26 下日志。不要覆盖原始实验。

1. A/B/C/D/F/K 与双方案三种子训练、验证、同证据 AI 核查已完成。GPU 84969，日志 .local/agent26/oe-{3,4}.log。small、qwen 后补 eval26/MODEL_COMPARISON.md 自动分表格，勿用语义评审之外的模型自动结果代替语义成绩。
2. NUM04、R02、R03、PL01、R04、Q01/Q02/C01/C02 均已完成并归档，禁止重复启动。查 `.local/agent26/resume-native01.log` 和实验账确认 26-NATIVE01（2.6 / mini）是否结束。队列空闲后用 `eval26.read_trial direct-json 26-Q03 --suite pilot --rank 26-R04 --cap 2900` 与 Q02 做等输出预算对照。用 `eval26.semantic` 遮蔽审查答句与被拒条目；Q01 保留为格式失败对照，不当作语义结论。`research/accuracy/programs.py` 为原有未跟踪候选，新增开发试验前验证错行列、异条件及单位负例，不直接接入产品。
3. 阅读调研材料，开发集实施检索、表格、原子事实与核验优化。独立训练、验证、比较后再选择，不复用已曝光历史测试作为新测试。新留出推理前严禁打开其答案，只有独立编题员可读写。
4. 正式冻结前确认模型、代码、数据、指标、运行限制和生产路径。两版走同一用户选择的每组 3 篇 PDF，主评测只跑一次。生成评分分离。保留全部失败、统计及匿名 AI 核查。完成本地真实浏览器和恢复验证，更新文档。

research/accuracy 与 research/desk26.py 已初步集成，勿修改原封印文件。PG 在 .local/agent26/pg 端口 55446，使用 eval26.database start / test / stop，旧库与用户目录不要碰。eval26.native TAG --arm 2.5 或 2.6 --suite mini/all 从隔离库的 FastAPI、真实上传和检查点取数。先跑开发并修复 bug。正式两臂封存前禁止打开留出评分标注。剩余数据库测试用进程环境 PAPERLENS_SYNTHESIS_E2E=1。浏览器验收前备份 studio/dist，再构建，Chrome 留真实 PNG。最终旧版 seal / verify 重跑，所有重任务结束，关闭隔离服务。
