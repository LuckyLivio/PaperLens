# 增量写作的补充回归

在三组浏览器验收后，另用已知的超图论文做工程检查。先导入 SPHINX 和 HYGMA，保持同一研究问题，重开项目后追加 SHARP-Distill。使用真实浏览器和本机 20B 权重，候选、草稿与核验来自本次任务。[测试代码](../../tests/increment24.spec.ts)在运行前提交。此项不计入原 16 个检查点或独立留出成绩。

> Compare how the methods in these papers construct or learn hypergraphs. For each method, what information guides the structure and how does the method use it?

## 为什么有旧引用却没有新增内容

首轮两篇中有 10 条陈述通过，重开后旧章节 ID 与版本保持不变。追加时原始前 12 个候选仅两条来自新增论文，一条是附录小节标题，另一条是参考文献。较长生成达到上限，低强度重试只写出已存在的事实。合并去重后，矩阵无法从任何单元格跳到第三篇。原测试失败，见[运行记录](first/browser-run.txt)、[逐条来源](first/source-audit.json)和[矩阵](first/added-matrix.png)。

修复后，只有本地纯新增、原论文都有可复用的独立事实且未要求全量重写时，才将写作候选优先分给新论文。分配按新增文献轮转，保留检索阶段已经读取的概述和分项结果。原事实作为有出处的历史内容供模型了解问题进展，保留项会再次核验。显式多篇依赖不走这个分支。没有按测试文献名设规则。

| 同一问题 | 修复前 | 修复后 |
|---|---:|---:|
| 首次两篇，模型通过 / 候选 | 10/11 | 10/11 |
| 增量旧章节版本未变 | 2 | 2 |
| 保持 ID、版本、正文及证据，仍通过核验的旧事实 | 9 | 9 |
| 新论文有出处的通过事实 | 0 | 2 |
| 可从矩阵打开的论文 | 2/3 | 3/3 |
| 增量输入与输出合计 token | 22,115 | 8,494 |
| 增量浏览器端到端 | 64.649 秒 | 29.372 秒 |

两次初始 11 个候选的陈述 ID、文本及发布状态完全一致。首次通过的 10 条中有一句用了表示多方关系的措辞，按保守的复用规则未保留，另一条待核验也没有复用。[修复后浏览器记录](scoped/browser-run.txt)通过。两次更新的开销差受首轮截断重试影响，没有做对应的全量重写，不能推断一般节省比例或证明增量与全量等价。

[修复后新增两条陈述](scoped/source-audit.json)分别绑定 [SHARP-Distill](https://proceedings.mlr.press/v267/forouzandeh25a.html) 第 35 页预处理流程及第 1 页摘要。回查原文，前者明确说明依据评论交互构造用户与物品的超边，后者说明教师模型通过 HGNN 从交互数据获得两类嵌入，捕捉高阶和群体关系。这两条证据没有回答原三篇综述里语言模型如何获取评论语义的要求，未补记那一分。修复后先后两次共 22 条引文的文本、来源和 PDF 坐标一致，[8 份导出](scoped/export-checks.json)均可解析。

[增量报告](scoped/added.png) · [矩阵](scoped/added-matrix.png) · [旧运行版本](scoped/pair-archive.png) · [首轮导出](first/export-checks.json)

## 复现

准备好[同一批公开论文和本地增强服务](../README.md)，从仓库根目录运行，使用新目录名保留历史。

~~~powershell
$env:PAPERLENS_E2E_RUN = 'increment-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
$env:PAPERLENS_E2E_QUALITY24 = '1'
Push-Location studio
npm.cmd run test:e2e -- increment24.spec.ts
Pop-Location
.venv-agent/Scripts/python.exe -X utf8 studio/tests/audit_quality23.py $env:PAPERLENS_E2E_RUN --version 24 --cases pair added
.venv-agent/Scripts/python.exe -X utf8 studio/tests/verify_exports23.py $env:PAPERLENS_E2E_RUN --version 24 --increment
~~~
