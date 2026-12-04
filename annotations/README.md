# 自采与核验

选择你实际阅读过、来源和许可可核验的英文论文。工作台的 **Annotations** 支持实际框选 PDF 文字、核对摘录、保存和一键测量当前排序方法。建议先做 3–5 篇、共 15–25 道题，并记录失败或无法核验的条目。工作台流程见 [人工任务](../MANUAL_TASKS.md)。

复制 template.json 为 annotations/private.json 后填写。Paragraph ID 和出处来自工作台的 JSON 导出。页码使用面向读者的 1 起始页号，引用保留源文字。应由本人完成 reviewer 栏。然后运行以下命令，其中缓存目录使用该文献实际对应的解析产物。

```powershell
.\.venv-rank\Scripts\python.exe scripts\verify_annotations.py annotations\private.json .local\library\parsed
```

程序检查文件标识、段落、页码、逐字引用和必填元数据。证据的相关性、来源许可和人工身份仍需本人核验。目前提交了模板，未登记任何自采题目。
