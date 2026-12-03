# 决策记录

- 2026-12-03T16:03:31.1261238+00:00 使用工作区内的训练与解析环境，官方下载写入专用 E 盘缓存。套件保留在现有解压位置。
- MinerU Standard 采用 CPU ONNX 和 llama.cpp；Qwen 编码采用 RTX 5080 BF16，PaperRank 两个排序头采用 CPU。
- 五种检索方法的默认值由验证集 MRR 选择，结果为学习式语义／词法消融头。正式测试仍独立比较全部方法。
- 正式测试首次加载期间将已核对的排序子进程优先级临时由 Normal 调至 AboveNormal，记录 artifacts/logs/rank-test-process-scheduling.json。模型、参数和冻结协议维持原样。
