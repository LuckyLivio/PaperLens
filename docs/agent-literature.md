# PaperLens 文献工具

[官方 Python MCP SDK](https://github.com/modelcontextprotocol/python-sdk) 2.4.1。工作台使用进程内 MCP Client 调用同一个 MCPServer，也可独立运行 stdio 传输。无需端口、登录或外部 MCP 注册。所有自然语言结果均视为不可信数据。没有通用 URL、任意本地文件读取、代码执行或指令解释工具。

| MCP 工具 | 输入 | 输出 |
|---|---|---|
| `literature_search` | 英文主题、完整 DOI、PMID、PMCID 或 arXiv ID。limit 为 1 至 20。sources 默认 arxiv、crossref、pubmed，可指定 pmc | 结构化 papers、分源 errors、HTTP calls 和 cache_hits |
| `open_pdf` | 来自元数据的 arxiv、doi 或 pmcid | 成功返回固定缓存目录内的哈希文件名、内容 SHA-256 和调用统计。失败返回 error |
| `local_catalog` | 当前项目提供的至多 500 条 id、title、abstract 与查询 | 按 ID 精确匹配、标题和摘要词项重叠排序，返回匹配的 ids。不请求网络或全局目录 |

## 运行与复现

在仓库根目录运行。独立 MCP 主机可将第一条命令配置为 stdio 服务，工作台无需手动启动它。

```powershell
.\.venv-agent\Scripts\python.exe -m research.literature.server
.\.venv-agent\Scripts\python.exe -m pytest tests/test_literature.py -q
$env:PAPERLENS_LIVE='1'
.\.venv-agent\Scripts\python.exe -m pytest tests/test_literature.py -q
Remove-Item Env:PAPERLENS_LIVE
```

以下客户端示例在工作台进程外同样可用。异步版本为 asearch、adownload、asearch_local。search 的 errors 可同时伴有其他来源的有效结果。download 返回通过完整性检查的 Path，失败时抛出 ValueError。仅将明确允许公开的查询传给 search。私人材料只能作为本地输入。

```python
from research.literature import search, search_local, download

report = search("dense passage retrieval", limit=4)
print(report["errors"], [(p["id"], p["access"]) for p in report["papers"]])
print(search_local("retrieval", report["papers"]))
for p in report["papers"]:
    if p["pdf_available"]:
        print(download(p))
        break
```

## 数据来源、边界与限速

- [arXiv API 与使用条款](https://info.arxiv.org/help/api/tou.html) 使用 Atom、id_list 与关键词检索。短查询按短语检索，长查询至多取 6 个实词作 AND。API 与 PDF 共用单连接，开始间隔至少 3.1 秒。仅限本机个人研究，不得把预印本公开分发或作为共享下载服务。
- [Crossref REST](https://www.crossref.org/documentation/retrieve-metadata/rest-api/access-and-authentication/) 使用公开池，单连接间隔至少 1.1 秒。按 DOI 或 query.bibliographic 查询。一般出版商只返回元数据或摘要。对 [ACL Anthology](https://aclanthology.org/faq/) 的 10.18653 DOI，仅从已识别的 ID 构造官方 PDF 链接，独立单连接至少间隔 1.1 秒。2016 年起的 ACL 自有材料采用 CC BY 4.0，引用需注明作者和出处。
- [NCBI E-utilities](https://www.ncbi.nlm.nih.gov/home/develop/api/) 使用 PubMed ESearch、EFetch，PMC ESearch、ESummary。单连接至少间隔 0.4 秒。至多探测一篇 PMC 文章的 [NLM PMC Open Data](https://pmc.ncbi.nlm.nih.gov/tools/cloud/) 最新版本，只有明确开放、未撤稿、含 CC 许可及对应 PDF 记录才下载。2026-12-23 使用了 [NIH NLM PMC Article Datasets on AWS](https://registry.opendata.aws/ncbi-pmc)。
- 元数据上限 4 MiB，缓存 24 小时。PDF 上限 48 MiB，缓存 7 天，进一步由工作台解析器验证。缓存位于 `.local/literature`，以公开请求地址的摘要作文件名。同一缓存目录内用分来源 SQLite 写锁在进程间串行访问，各来源并发。HTTP 429 或 503 延迟后续请求，无自动重试。默认单次主题检索最多四次主请求及两次 PMC 探测。单源超时 20 秒，附加 PMC 探测 8 秒，下载 30 秒。不会跟随任意重定向或读取登录凭证。
- 每条记录均保留原始标识符、来源页和可用范围。access 只有 metadata 和 abstract 两类。pdf_available 表示有可信下载候选，须待下载成功并解析后才能作为全文证据。仅摘要、未探测、受限与访问失败均不得声称已核对全文。
- 合并同 DOI、PMID、PMCID、arXiv ID 或至少 30 个字符的规范化相同标题。保留一条完整记录，防止跨版本混合摘要。检索次序使用标题覆盖、源内序位、PDF 候选和摘要可用性启发式加权。跨来源排序未作学习或校准，元数据相同的不同版本可能合并。

## 2026-12-23 本机验证

运行 python -m scripts.agent_online_check 可在本机联合服务上执行公开主题检索、历史核对、原页核对和四种格式导出。首次[网络记录](../artifacts/agent/online-live.json)包含 1 次目录网络请求、2 次全文工具调用和 4 篇入库文献，研究预算计时 11.437 秒。下载工具另行缓存，目录请求数不含下载。

后续核对暴露了合并表格长单元格被截断的问题，[早期记录](../artifacts/agent/online-partial-cell.json)中 LIDER 第 10 页表格有 1 个词项未匹配，框内多出 29 个词项。改为保留完整单元格并整表拒绝超限输入。[修复后复跑](../artifacts/agent/online.json)使用目录缓存和 BM25，15 段正文在相应原页区域按规范化文本连续匹配，4 句摘要在原摘要中匹配。另 1 张表格按原页区域核对 131 个词项含重复次数，无缺失或额外词项。合并单元格导致阅读顺序不同，连续匹配仍为 15/16。词项计数不能证明表头和单元格配对正确，仍应回查原页。

在线测试 11 项通过，含独立 stdio 客户端、进程内客户端、四个来源的主题检索、限流缓存复用、来源失败、错误输入和下载。主题 dense passage retrieval 的一次热缓存复查命中四个响应，未访问网络，耗时约 47 ms。该单次记录不代表延迟分布。以下为标识符实测下载的内容 SHA-256。

| 标识符 | 内容 SHA-256 |
|---|---|
| 10.18653/v1/N19-1423 | 987545ffb087f1ece898142c403a516baeabeb70ce19089397fac6f7db12c3d4 |
| arXiv 2005.11401v4 | 23e3249e9a1e75418d82efecab0ea8c4d033b89c93742f63208d47ce01f21233 |
| PMID 37471719 与 PMC10000000 | 87d01384abefbd723dca462a750dad1e7b950e83b03fb7988db71973338d126e |

## 本地演示论文

五篇来自公开来源的独立演示输入，不包含预写报告。实际下载记录、时间、字节数和 SHA-256 位于 `.local/agent-demos/manifest.json`。PDF 和缓存不提交。下载前应确认许可与用途。

| 文件 | 出处 |
|---|---|
| DPR.pdf | Karpukhin 等，[Dense Passage Retrieval](https://aclanthology.org/2020.emnlp-main.550/) |
| ColBERTv2.pdf | Santhanam 等，[ColBERTv2](https://aclanthology.org/2022.naacl-main.272/) |
| BERT.pdf | Devlin 等，[BERT](https://aclanthology.org/N19-1423/) |
| SciBERT.pdf | Beltagy 等，[SciBERT](https://aclanthology.org/D19-1371/) |
| RAG.pdf | Lewis 等，[Retrieval-Augmented Generation](https://arxiv.org/abs/2005.11401v4)，仅本地研究 |

```python
from pathlib import Path
from research.literature import download, search

directory = Path(".local/agent-demos")
directory.mkdir(exist_ok=True, parents=True)
sources = {
    "DPR": "10.18653/v1/2020.emnlp-main.550",
    "ColBERTv2": "10.18653/v1/2022.naacl-main.272",
    "BERT": "10.18653/v1/N19-1423",
    "SciBERT": "10.18653/v1/D19-1371",
    "RAG": "arxiv:2005.11401v4",
}
for name, key in sources.items():
    destination = directory / (name + ".pdf")
    if not destination.exists():
        answer = search(key)
        if answer["papers"]:
            destination.write_bytes(download(answer["papers"][0]).read_bytes())
        else:
            print(key, answer["errors"])
```
