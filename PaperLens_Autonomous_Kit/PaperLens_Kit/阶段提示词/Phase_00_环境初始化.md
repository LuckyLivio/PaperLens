# Phase 00：环境初始化与双模型探针

读取项目规则、当前状态和已有 Git 记录。若无 Git，`git init`，保留 connection-test.txt。检查 Python/uv、Node/npm、Git、GPU（nvidia-smi）、驱动、RAM、三盘空间；只读检查。核对网络与下载授权。没有必要不要安装全局组件，禁止自动重启。

- 建议 `.venv-rank` 与 `.venv-parser` 分离；按官方版本兼容性选择 Python，不硬锁不存在的 wheel。Qwen/PyTorch 选择支持 RTX 50 系列实际驱动和 SM120 的官方构建，真实运行小 CUDA tensor 验证，而不是只检查 is_available；不行先 CPU 小规模验证并记录。模型与数据缓存、uv/pip 等尽可能用进程级环境变量指向 E 盘专用目录（如 HF_HOME、HF_DATASETS_CACHE、UV_CACHE_DIR）；不能写 E 就使用 D 项目内缓存。验证 MinerU 实际缓存配置，避免假设其遵循 HF_HOME。设总下载/缓存预算：E 盘本项目新增尽量≤45 GiB，D 盘本项目新增尽量≤24 GiB，同时遵守各盘剩余空间底线。
- 排序侧：读取 QASPER 真实样本和字段；从官方 `Qwen/Qwen3-Embedding-0.6B` 下载必要权重，不下 4B/8B；固定 revision、官方 query instruction、pooling 和归一化；小批量本地推理（真实相关与不相关文本）并保存输出形状/耗时。不得上传论文文本。若权重/驱动成为阻塞，允许仅用 TF-IDF/BM25 的真实轻量学习基线，明确降级并确保训练与测试仍能做；后续有余力再接 Qwen，只在冻结正式测试前确定方案。
- 解析侧：优先 MinerU 4.x 当前稳定原生 Windows 基础包，先验证官方文档和 `mineru-kit --help`，使用 Standard 档，按真实支持的下载/verify 和 parse 接口操作。当前文档的 `mineru-kit parse ... --format zip` 可输出 Middle JSON 等，实际参数以安装版本为准。先选择一篇合法公开、含公式和表格的短论文，解析少量页面，再解析完整短篇。保存原始结果、实际档位/后端/模型名称、许可证、来源、版本、GPU/CPU 证据和实际耗时。
- 不盲目安装 full、WSL、Docker、驱动；不同时占用两套 GPU 模型。遇到 Standard 阻塞先用官方 Basic，明确档位及其局限；若没有真实模型输出，标记阻塞而不是假装 PDF 已解析，独立推进排序算法。

退出条件：真实数据、至少一个可运行特征提取路径、PDF 探针结果或明确阻塞、环境说明和可复现命令写入日志。后续阶段继续，不为安装耗尽整夜。
