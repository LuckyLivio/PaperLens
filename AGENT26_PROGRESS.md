# PaperLens 2.6 进展

本地分支 `livio/paperlens-agent-2.6-accuracy`，起点 `140ed91`。2.5 和 2.4 的提交、旧库、模型及原始结果保留。只暂存本轮明确路径，不推送。所有时间按 UTC。

## 2026-12-23 16:03

- Windows 11，NVIDIA RTX 5080 Laptop 16303 MiB，驱动 621.24，初始使用 1593 MiB。D 盘空闲 125469749248 字节，E 盘空闲 99253125120 字节。项目三个虚拟环境均 Python 3.12.10，agent 为 PyTorch 2.8.0+cu128，实际 CUDA 可用。
- 查到本机 5432 PostgreSQL，未见运行中的研究服务。本轮使用独立目录和测试 schema。旧未跟踪答辩文件及 connection-test.txt 保留。
- 本地 GGUF 12109566624 字节，SHA256 27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901。还有 Qwen3-1.7B、8B、Embedding-0.6B、Reranker-0.6B、DeBERTa 和 PaperRank V2-B。
- 已读 README 两版、AGENT/21/24/25、24 和 25 开发及正式结果、25 协议与重放、浏览器首轮复核。2.5 原封印通过，重建 34 篇 430 页，3141 块、65 题、182 个标注、28 项表格定位。重算全部 455 行、54 个盲评判定，2.4 另验 324 行及 36 个盲评。逐题读取 core 的原始输出和状态。
- 实验全库排序与产品分论文检索、表格路径不同。旧评测非每论文 top64。先补录真实中间排名，保留与原短名单的逐题一致性。Oracle 只做历史诊断。
