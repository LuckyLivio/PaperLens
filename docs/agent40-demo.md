# PaperLens 4.0 工作台演示

## 使用已有本机环境

已有服务时直接打开[演示研究库](http://127.0.0.1:8772/research/)。在项目目录使用下列命令可检查当前模式。应返回 `available=true`、`composer=2.6` 和本机模型名称。

```powershell
Invoke-RestMethod http://127.0.0.1:8772/api/research/strong | Select-Object available,composer,model
```

停止服务后需要重新演示时，在已有依赖、模型、文献库与构建产物的本机执行以下命令。独立研究库由一个工作进程独占。仓库不包含模型、私有文献和答题记录。

```powershell
$py = ".venv-agent/Scripts/python.exe"
& $py -B -X utf8 -m eval26.database start
$env:PAPERLENS_PREVIEW_NAMESPACE = 'dev-26-dev40-demo'
$env:PAPERLENS_RERANKER_DIR = (Resolve-Path '.local/cache/models/Qwen3-Reranker-0.6B-e61197ed45024b0ed8a2d74b80b4d909f1255473').Path
& $py -B -X utf8 -m uvicorn scripts.preview_agent30:app --factory --host 127.0.0.1 --port 8772
```

## 从原文检查答案

1. 新建项目，关闭「联网检索」，添加可复制文字的英文论文 PDF。对照任务一次上传多篇，记下文件顺序。只核对已有结果时直接打开历史项目。
2. 展开 PaperRank 选项，勾选「本地增强」。核对所选版本，输入明确研究对象、比较维度和条件的问题，点击「开始研究」。
3. 检查每篇论文是否回答了所需要点。在「查看证据矩阵」中查看来源。点击结论引用，选择「定位原文」，核对页码、原句与主体。计算题另查原表行列头、单位、方向和基准。
4. 导出 Markdown，核对结论和引文。保留证据缺口与失败状态。比较两个版本时应固定论文、问题、推理预算和评分口径。

已完成的 40G 单篇浏览器演示使用 AMT 的一篇公开论文，DOI 为 `10.5194/amt-19-157-2026`。两项结论均可定位到第 2 页，导出后已核查正文。这个例子用于演示引文回查。独立论文的表现见[验收结果](agent40-evaluation.md)。
