# Depth Anything V2 原文预览故障

## 实机诊断

- 文档 `2406.09414v2.pdf` 仍在原文献库。SQLite 记录为 `ready`，解析配置 `2752705c143ac1d1b30cf861`，错误字段为空。原件位于 `.local/library/pdf/b156a023aa9a5e33bda60489962af809a67e748797d4357c790d063739fed2d7.pdf`，47,749,421 字节，SHA-256 与文档 ID 相同。PyMuPDF 能打开 `%PDF-1.5` 原件，提取题名 `Depth Anything V2`，共 30 页。
- 原始上传的 Uvicorn 访问日志记录 `POST /api/documents` 为 201。原件在解析开始后不久已返回两次 200 及三次 206。原任务使用 MinerU Standard，236.373 秒生成 30 页、83 个正文候选及 `raw.zip` 和 `document.json`。数据库、原件和解析结果使用原有目录继续服务。
- 修改前，用该文档 ID 直接请求得到完整 GET 200、`application/pdf`、长度 47,749,421。`Range: bytes=0-31` 返回 206，`Content-Range: bytes 0-31/47749421`，正文为原件前 32 字节。越界范围为 416。新 Edge 会话也成功渲染并正常发出完整与分段请求。
- 原始服务日志中此路径没有 204。FastAPI 的两个 204 返回点是其他路径的 DELETE，原件 GET 用 Starlette `FileResponse`，正常为 200 或 206。PDF.js 的 `ensureResponseStatus` 读取 Fetch 实际收到的状态，遇到 204 时生成用户所见的错误。修改前在独立 Edge 会话向实际 URL 注入一次 204，重现了同样的错误文本。该注入只用于复现错误表现，现有证据无法归因最初那次 204 的来源。

## 修复

- 原件端点支持 HEAD 与 GET。只有存在的非空文件进入 `FileResponse`。GET 继续支持 Range。缺失原件时，活跃任务返回带等待状态的 409，已完成或失败任务返回明确的 404。原件响应使用 `private, no-store`。
- 阅读器先用 HEAD 确认原件已经保存且响应为非空 PDF，再调用 PDF.js。等待状态会自动复查。若预检、加载或翻页收到 204，阅读器换用新的查询标识重试一次。持续异常有清楚的提示与手动重试入口。
- 上传在验证后原子移动文件，再插入记录和入队。测试确认排队中、解析中、解析失败均可读取已保存原件。对同哈希的验证合格文件，重复导入可修复缺失原件，同时保留文献 ID、名称和现有解析缓存。本次实际故障文档无需导入或重新解析。

## 本机复验

原件路由、解析时序和缺失恢复使用隔离测试库。真实浏览器验收选择已有 Depth Anything V2 文献。从 `frontend` 运行下列命令，默认使用 8765 及项目内 `.local/pdf-preview-hotfix` 输出。`transient`、`pending`、`missing` 明确在测试浏览器注入，记录独立于 `live`。

```powershell
node tests/pdf-preview.e2e.mjs live
node tests/pdf-preview.e2e.mjs transient
node tests/pdf-preview.e2e.mjs pending
node tests/pdf-preview.e2e.mjs missing
```

`test.ps1` 通过 57 项自动化测试及前端生产构建。实机 Edge 的四组工作流通过 13 项检查，记录中没有意外浏览器错误及外部请求。原件 HEAD 200 返回 PDF 类型、文件长度和 Range 能力，完整 GET 200 的正文与原件哈希一致，首尾范围返回 206，越界范围返回 416。浏览器验证了第 1 页到第 2 页的画布变化、115% 缩放、真实 MinerU 检测框，以及默认 `ablated.pt` 检索后点击第 3 条结果定位第 1 页原文。这次检索命中 5 条，实际执行推理并返回 `cache_hit: false`。[实机日志](../.local/pdf-preview-hotfix/live-steps.json) · [原文高亮](../.local/pdf-preview-hotfix/live-highlight.png)

独立 BLEU 浏览器回归额外通过 13 项。8765 已通过 `stop.ps1` 和 `start.ps1` 重启，运行 Standard 解析配置并保留 `ablated` 默认。候选发布标签 `v1.0.0-rc.1` 保留在 `ae5fe28`。[BLEU 回归](../artifacts/v3/browser/pdf-preview-hotfix-bleu/steps.json)

## 持续 204 的现场复现与修复

第二次报告后，在用户原本打开的 Chrome 标签复现了错误。针对 Depth Anything V2 的两次重试，Chrome DevTools 均记录 HEAD 200，但后续 GET 204、无响应头、无磁盘缓存或 Service Worker 命中。同一时段、含同一唯一 `previewRetry` 参数的后端 GET 记录为 200 和 206。第一次修复的重试仍依赖相同的原始 PDF 加载方式，因此在该会话中会再次失败。这组证据定位了浏览器与服务日志之间的响应差异，未确定具体改写环节。

新阅读器通过应用自己的 `/preview-data` 请求按需读取原文件。此接口为同源 JSON（Base64），单请求上限 1 MiB。客户端核对返回区间、文件长度及初始 PDF 头后，将字节交给 PDF.js。翻页继续按需读取。原始 `/pdf` 保留原有 `application/pdf` 与 Range 能力，预览无需由浏览器直接加载该地址。待保存、文件缺失、主动重载及切换文献时的取消机制继续适用。

使用原文献库重启 8765 后，在之前报错的 Chrome 标签中实测打开 30 页 Depth Anything V2，翻到第 2 页并缩放至 115%。该标签的文献数据请求均为 JSON 200。独立 Edge 测试中，将原生 PDF GET 及带 Range 的重试持续设为 204，现有文献和新上传到空库的公开 `qasper-naacl.pdf` 都能绘制、翻页和缩放。测试注入与真实 Chrome 现场记录分别对待。真实检索与原文高亮、文件等待和缺失回退也通过。共 58 项自动化测试、21 项专项浏览器检查和生产构建通过。[本次实机业务测试](../.local/pdf-preview-transport/e2e/live-steps.json) · [持续 204 回归](../.local/pdf-preview-transport/e2e/persistent-steps.json) · [实际上传](../.local/pdf-preview-transport-upload-8785/artifacts/upload-steps.json)

ROUGE 的 13 项工作台回归全部通过，包含真实跨页高亮、旋转、缩放和导出。[跨页回归](../artifacts/v3/browser/preview-transport-rouge/steps.json)
