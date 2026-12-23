# 恢复入口

先读 AGENT26_PROGRESS.md、AGENT26_EXPERIMENTS.jsonl 和本文件。根目录 D:\Projects\PaperLens，PowerShell 7，.venv-agent\Scripts\python.exe -B -X utf8，HF_HUB_OFFLINE 和 TRANSFORMERS_OFFLINE 仅进程设置为 1。所有 GPU 重任务串行，检查 nvidia-smi、活动进程和 .local/agent26 下日志。不要覆盖原始实验。

1. 已完成历史 A/B/C、同期 K、F 和独立历史 AI 标注。26-OD 正在运行，GPU 会话 40372，.local/agent26/kod-2.log 然后 kod-3.log。核验分类后执行 eval26.checkers summarize。更新 ORACLE.md，保留中断与失败。
2. GPU 空闲后依次 eval26.train base、full、select；eval26.compare gemma --smoke，low --smoke，gthink --smoke，再用 eval26.compare medium、gemma、gthink、extended、small、qwen 做同消息比较（low 已离线复算）。核对 llama.cpp 日志中的 GPU 分配和推理开启状态。训练不读取旧测试。
3. 阅读调研材料，开发集实施检索、表格、原子事实与核验优化。独立训练、验证、比较后再选择，不复用已曝光历史测试作为新测试。新留出推理前严禁打开其答案，只有独立编题员可读写。
4. 正式冻结前确认模型、代码、数据、指标、运行限制和生产路径。两版走同一用户选择的每组 3 篇 PDF，主评测只跑一次。生成评分分离。保留全部失败、统计及匿名 AI 核查。完成本地真实浏览器和恢复验证，更新文档。

并行约定见进度文件，主线程统一提交。选定源码模块写在 research/accuracy/，桌面工作流新建 research/desk26.py，勿修改原封印文件。保持产品分篇和真实 PDF 路径，分离原版和候选。先在开发集评测检索、核验、表格算术，全路径真实生成和消融后再冻结。Chrome 验收留真实 PNG。正式两臂封存前禁止打开留出评分标注。
