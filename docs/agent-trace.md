# 可选的本机 Langfuse 链路追踪

PaperLens 始终保留项目内的运行 Trace。额外的 Langfuse 导出默认关闭，不需要安装 SDK。需要本机自行部署的 Langfuse 接收器，工作台不会创建实例或申请账号。

## 启用

在准备启动研究服务的 PowerShell 窗口设置以下进程变量。端口须指向自己管理的本机 Langfuse，不要使用端口转发到远程实例。示例通过交互读取项目密钥，避免在命令历史写入明文。

```powershell
$env:PAPERLENS_LANGFUSE = '1'
$env:PAPERLENS_LANGFUSE_PORT = '3000'
$env:PAPERLENS_LANGFUSE_PROJECT_ID = Read-Host 'Local Langfuse project ID'
$env:PAPERLENS_LANGFUSE_SECRET_KEY = Read-Host 'Local Langfuse secret' -MaskInput
```

按项目启动说明在同一窗口启动服务。端口默认为 3000。ID 为 Langfuse 项目 ID，密钥为该本机项目的 API 密钥。不要在代码、配置样例、论文或日志中填写密钥。服务进程会继承变量。关闭桥接时终止该服务，清理当前窗口的变量，再按常规方式启动。

```powershell
Remove-Item -LiteralPath Env:PAPERLENS_LANGFUSE_SECRET_KEY, Env:PAPERLENS_LANGFUSE_PROJECT_ID, Env:PAPERLENS_LANGFUSE_PORT, Env:PAPERLENS_LANGFUSE -ErrorAction SilentlyContinue
```

## 接口与数据范围

- 按 [Langfuse 官方 OpenTelemetry 接口](https://langfuse.com/integrations/native/opentelemetry) 使用 OTLP HTTP/JSON。只向 `http://127.0.0.1:<port>/api/public/otel/v1/traces` 发送 POST，主机、协议与路径固定。不使用系统代理、通用 Langfuse 地址变量或 HTTP 重定向。[当前接收方式](https://langfuse.com/docs/api-and-data-platform/features/public-api#ingest-traces) 支持以 Bearer 认证和 langfuse-project-id 指定项目。旧版 ingestion API 未启用。
- 追踪数据只含固定服务名、白名单节点名、事件时的运行状态、时间戳、耗时、token 数和散列后的运行及事件标识。一个运行的多个节点共享 traceId。独立事件按时间和节点生成 spanId。任务暂停、取消或恢复属于控制事件，不伪造模型调用。
- 不发送论文标识、题目、文献内容、查询词、引用、提示词、模型回复、具体错误消息、源项目 ID 或用户身份。只有本机 Langfuse 认证头使用专用项目 ID 和密钥。桥接不读取模型 API 密钥。
- 仅当显式启用并且认证配置齐全时，才构建允许发送的字段。后台线程从最多 128 条的内存队列取出脱敏后的请求，每次套接字操作超时 0.5 秒。队列满、配置无效、进程关闭、连接失败或服务端拒绝时可能丢失导出事件。没有重发和可靠送达保证。判断任务状态和失败原因仍以本机工作台与数据库为准。

## 验证边界

```powershell
.\.venv-agent\Scripts\python.exe -m pytest tests/test_agent_trace.py -q
```

四项测试覆盖关闭配置、非法输入、身份与正文隔离、稳定标识、时长、本机 HTTP 收包、忽略代理与重定向、接收端停用和队列满载。接收器由测试在回环地址创建。尚未实测真实 Langfuse 实例的鉴权、入库或界面呈现。
