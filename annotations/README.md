# 自采与核验

选择你实际阅读过、来源和许可可核验的英文论文。在工作台导入文件并取得文献 SHA-256。人工撰写英文问题，逐条在原文确认回答所需证据，记录全部相关段落。建议收集 10 篇、30 题，并同时记录失败或无法核验的条目。保留原始草稿和修改记录。

复制 template.json 为 annotations/private.json 后填写。Paragraph ID 和出处来自工作台的 JSON 导出。页码使用面向读者的 1 起始页号，引用保留源文字。应由本人完成 reviewer 栏。然后运行以下命令，其中缓存目录使用该文献实际对应的解析产物。

```powershell
.\.venv-rank\Scripts\python.exe scripts\verify_annotations.py annotations\private.json .local\library\parsed
```

程序检查文件标识、段落、页码、逐字引用和必填元数据。证据的相关性、来源许可和人工身份仍需本人核验。目前提交了模板，未登记任何自采题目。
