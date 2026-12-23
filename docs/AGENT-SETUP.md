# PaperLens Agent 本机部署与验收

[2.3 本机启动、矩阵、测试及复现](AGENT23.md) · [2.2 逐事实核验](AGENT22.md)

[2.1 综合写作、模型探针、断点恢复与复现实验](AGENT21.md) · [上一版架构](AGENT.md)

## 运行环境

本机已准备好 .venv-rank、.venv-parser、.venv-agent 及 .local/cache。Windows PowerShell 7、Python 3.12.10、Node 24.11.1、PostgreSQL 18.7 和 Visual Studio 2022 Build Tools。没有修改现有 5432 服务、系统 PATH、驱动或其他项目。主机 GPU 使用 RTX 5080 Laptop，PyTorch 2.8.0+cu128，计算能力 12.0，设备可见显存 16,303 MiB。排序头在 CPU 上运行，Qwen 编码和本地规划在 CUDA 上执行。

~~~powershell
Set-Location D:\Projects\PaperLens
.\start-agent.ps1
# 第二个 PowerShell 窗口
Invoke-RestMethod http://127.0.0.1:8770/api/health
.\stop-agent.ps1
~~~

联合服务使用前台终端，关闭浏览器不会结束任务。正常停服会等待当前节点收尾。下次启动自动继续 running 或 queued 任务。暂停状态需点击继续。使用 -Tier native 可使单篇工作台改用内嵌文本。研究项目优先复用匹配的已完成 MinerU 解析，也可直接读取嵌入文本。原单篇库在 .local/library，联合服务单篇库在 .local/research/reader，研究 PDF 在 .local/research/项目ID，数据库与历史快照在 .local/pgdata。请只在本机可信账户下使用。移出资料不擦除历史版本及其 PDF。

## 干净环境

1. 按 [v1 安装](../README-v1.md) 建立两个原有环境，保留原模型、训练产物以及 artifacts/v2/test 内的索引和冻结向量。这里无需建立 E 盘目录，指定仓库内 .local/cache 即可。若只有 Git，按 [V1](../EVALUATION.md) 和 [V2](../EVALUATION_V2.md) 的训练与锁定过程准备原资产。替代训练的权重哈希若与清单不同，不能视为同一个实验。在没有完整权重时，先选 BM25 运行。
2. 研究环境只读复用 rank 环境中的 Torch 和 Transformers，研究依赖优先从独立环境加载。安装脚本基于 [锁文件](../requirements-agent.lock.txt) 从官方 PyPI 取二进制包。两个可选下载开关分别拉取编码器及重排器、本地规划和写作模型及英文蕴涵模型。-Planner 会校验 Qwen 与 DeBERTa 的固定权重。模型入口仅支持本地路径和 safetensors，禁止加载模型仓的远程 Python 代码。

~~~powershell
.\scripts\setup-agent.ps1 -Models -Planner
# 使用原版 MinerU 的本地准备流程，替换其中的 parserCache
$parserCache = Join-Path $PWD '.local\cache\parser'
$env:PAPERLENS_PARSER_HOME = $parserCache
$env:MINERU_HOME = Join-Path $parserCache 'mineru'
$env:MINERU_CONFIG = (Resolve-Path 'paperlens\parsing\mineru-local.yaml').Path
$env:MINERU_UPDATE_CHECK_ENABLED = 'false'
$env:HF_HOME = Join-Path $parserCache 'hf'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:HF_HUB_OFFLINE = '0'
$env:HF_HUB_DISABLE_XET = '1'
.\.venv-parser\Scripts\mineru-kit.exe models download --tier standard --small-backend onnx --vlm-engine llama-cpp --source huggingface
$env:HF_HUB_OFFLINE = '1'
$env:MINERU_MODEL_SOURCE = 'local'
.\.venv-parser\Scripts\mineru-kit.exe models verify --tier standard --small-backend onnx --vlm-engine llama-cpp
.\.venv-parser\Scripts\python.exe scripts\record_parser_models.py $parserCache .local\parser-manifest
Compare-Object (Get-Content artifacts\agent\models-standard.json) (Get-Content .local\parser-manifest\models-standard.json)
~~~

下载工具可能选择较新的模型修订。若 Compare-Object 有输出，请对照[本机指纹](../artifacts/agent/models-standard.json)，记录差异。实测本轮与 v1 的 ONNX 仓修订不同，本轮保留单独清单。研究代码在 .local/cache/models 使用锁定 Qwen 修订。遇到大文件中断，重试 py -3.12 -m scripts.agent_models embed、rerank 或 chat 对应命令，校验完成前不会启用临时权重。

3. 首次启动自动构建缺失的 frontend/dist 和 studio/dist，更新源代码后在各前端目录运行 npm.cmd ci 和 npm.cmd run build。两套前端都有 package-lock.json。Chrome 端到端演示请按[示例来源](agent-literature.md)下载并核对哈希。

## 数据库二选一

实测使用 [agent-db.ps1](../scripts/agent-db.ps1)。从已有 PostgreSQL 18 安装复制 bin、include、lib、share 到本项目，校验 [pgvector](https://github.com/pgvector/pgvector/tree/v0.8.7) 的提交后用 x64 Build Tools 编译到该副本。独立数据目录、随机 SCRAM 密码和 127.0.0.1:55439。若安装路径不同可先运行以下命令。每个项目表由一个工作进程持有 PostgreSQL 会话锁。重复启动会被拒绝。停止脚本等待当前节点和服务退出，最多等待 150 秒。使用自定义 DSN 的数据库由启动者自行管理。

~~~powershell
.\scripts\agent-db.ps1 -Postgres 'C:\Program Files\PostgreSQL\18'
.\start-agent.ps1
# 关闭服务和专属实例
.\stop-agent.ps1 -StopDatabase
~~~

也提供 [Compose 数据库](../compose.yaml)，Windows 主机继续运行应用与 GPU 工具。本机没有 Docker CLI，未实跑容器。以下示例首次创建时设置独立的随机密码，保存到本人受保护的凭据存储，复用卷时必须沿用同一密码。不要把值写入 Git。

~~~powershell
$env:PAPERLENS_DB_PASSWORD = [Convert]::ToHexString([Security.Cryptography.RandomNumberGenerator]::GetBytes(32))
docker compose up -d --wait db
$env:PAPERLENS_DSN = "postgresql://paperlens:$($env:PAPERLENS_DB_PASSWORD)@127.0.0.1:55440/paperlens"
.\start-agent.ps1
~~~

PAPERLENS_DSN 只支持本机回环服务。外部 PostgreSQL 必须是专用数据库，且账号可以初始化 vector 和 LangGraph 表。配置参考 [.env.example](../.env.example)。PowerShell 启动器读取进程变量，不自动执行 .env。规划器默认不需要 API Key。可选本地 OpenAI-compatible 入口须提供 PAPERLENS_LLM_BASE 和 PAPERLENS_LLM_MODEL，按需设置 PAPERLENS_LLM_KEY。需支持强制工具、流式增量和最终 usage。未配置或不兼容会在 planner 节点失败，关闭模型规划后可开启新运行。第三方云模型不在此本地配置中。[可选追踪](agent-trace.md) 默认关闭。

## 复查

避免以留出结果调整方案。常规检查复算已保存的逐题结果。新研究使用独立开发集。原 QASPER 重放入口为 .venv-rank\Scripts\python.exe -m scripts.agent_baseline，使用已锁定的 QASPER 数组和原训练头，独立输出逐题日志。

~~~powershell
.\test.ps1
$env:PAPERLENS_TEST_PG='1'
$env:PAPERLENS_LIVE='1'
$py = '.\.venv-agent\Scripts\python.exe'
& $py -m pytest -q tests/test_agent_api.py tests/test_agent_evidence.py tests/test_agent_exports.py tests/test_agent_trace.py tests/test_literature.py agent_eval
& $py -m agent_eval.run report test
& $py -m scripts.agent_planner_probe
& $py -m scripts.agent_recovery
# 联合服务已在另一终端启动后
& $py -m scripts.agent_legacy_check
& $py -m scripts.agent_online_check
~~~

恢复脚本只在独立 schema 和端口 18770 验证两个真实服务进程，保留审计记录。浏览器测试步骤见 [studio](../studio/README.md)。自动化操作创建真实项目并保留记录。测试与演示输入是公开样例，运行和报告均由服务现场产生。检查失败时首先查看进程控制台和 .local/postgres.log。模型文件缺失可先切换 BM25。扫描件使用单篇入口。联网失败时可使用本地文件，任务面板保留各来源失败信息。
