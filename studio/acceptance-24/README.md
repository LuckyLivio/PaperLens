# PaperLens 2.4 · 公开论文浏览器验收协议

[首轮结果与四次增强回退记录](first/REVIEW.md)

[第二轮结果、逐条审核、导出检查与截图](second/REVIEW.md)

本协议先于本批次浏览器模型运行提交。目标是分别检验可运行性、可追溯性和任务内容覆盖。三个项目，四轮真实运行。第三组上传两篇完成初次研究，重开后保持研究范围不变，仅增加第三篇，不强制全量生成。每次软件版本只运行一次，遇到错误保留日志与输入，修复后把完整复测放在新目录，报告全部结果。

## 输入与来源

固定 [问题及上传顺序](../tests/quality24-cases.json) 和 [8 篇文件的完整作者、标题、链接、页数及 SHA-256](../tests/quality24-sources.json)。均来自第 42 届 ICML 2025，Proceedings of Machine Learning Research 第 267 卷。根据 [PMLR 发布协议第 2、3 条](https://proceedings.mlr.press/pmlr-license-agreement.pdf) 适用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。原件保持不变，保存在本地忽略目录。报告和截图可能包含摘录、翻译、改写和高亮。各篇原始发表页链接见下表，完整署名在来源清单。

验收前已与开发集及封存集负责人核对选题。此批论文与 2.3 浏览器论文来自同一卷，题目、具体方法和论文均不同。按哈希或归一化题名自动对照 34 条先前浏览器及开发集记录，无重合。未读取封存题目或答案。持续学习这里关注保存旧知识，与按指定目标遗忘训练数据的开发任务分开。

## 内容评判

每篇两个关键事实，共 **16 项**。参照页均为原 PDF 第 1 页摘要。其他页的等价陈述带有真实出处也计入。每项 0 或 1 分，需在可见矩阵或其直接绑定的报告事实中表达完整要点，标为支持或原文摘录，且引用能定位到该篇的支持原句。没有出处、仅出现术语、未说明主语、把其他文献的机制归给本篇、只在右侧原文出现或断言未通过核验，均记零。重复提及只计一次。总览独立审阅，单独出现的无逐句来源总览不增加主指标。另审音频比较的前提判断，复查增量前后旧事实保留与遗漏，区分原文摘录与模型生成。人工标注若未实施，标明 AI 复核。合成句含多项陈述时列明局部失据的部分。

### H · 超图构建与信号

> Compare how SPHINX, HYGMA and SHARP-Distill use hypergraphs. How is structure learned or constructed, what information guides it, and how are other signals combined?

| 论文 | 事实 1 | 事实 2 |
| --- | --- | --- |
| Duta 与 Lio，[SPHINX](https://proceedings.mlr.press/v267/duta25a.html) | H1 学习或推断未给定的潜在超图结构 | H2 仅由最终任务信号提供监督，无需结构标签 |
| Liu 与 Li，[HYGMA](https://proceedings.mlr.press/v267/liu25af.html) | H3 对智能体状态历史做动态谱聚类构建或更新超图 | H4 通过注意力选择性处理信息 |
| Forouzandeh 等，[SHARP-Distill](https://proceedings.mlr.press/v267/forouzandeh25a.html) | H5 教师通过超图网络编码用户与物品交互 | H6 语言模型从文字评论提取语义特征 |

### B · 音频生成条件

> Do both audio generation systems rely only on text prompts? Contrast their conditioning inputs and describe how each method produces or controls sound at inference.

| 论文 | 事实 1 | 事实 2 |
| --- | --- | --- |
| Huang 等，[IMPACT](https://proceedings.mlr.press/v267/huang25ap.html) | B1 以文本提示生成音频 | B2 在连续潜空间进行迭代掩码并行解码 |
| Li 等，[Sounding that Object](https://proceedings.mlr.press/v267/li25ai.html) | B3 用户在图像内指定生成声音的视觉对象 | B4 推理阶段通过图像分割实现对象级控制 |

B5 单列，不计入 16 项。明确拒绝两者仅靠文本的前提，并从第二篇定位视觉对象输入，才算完整完成。另记缺证保留或错误接受，不把两个不同的输入条件强行等同。

### C · 持续学习与增量

> Compare these continual learning methods. What mechanism does each introduce to retain earlier knowledge or improve predictions, and how does the mechanism work?

| 论文 | 事实 1 | 事实 2 |
| --- | --- | --- |
| Chen 等，[Learning without Isolation](https://proceedings.mlr.press/v267/chen25bt.html) | C1 保护旧任务使用的路径，无需将其隔离 | C2 把模型融合表示为图匹配 |
| Szatkowski 等，[Improving Continual Learning Performance and Efficiency with Auxiliary Classifiers](https://proceedings.mlr.press/v267/szatkowski25a.html) | C3 利用中间层表征的辅助分类器 | C4 提前返回预测，减少推理计算 |
| 追加 Urettini 与 Carta，[Online Curvature-Aware Replay](https://proceedings.mlr.press/v267/urettini25a.html) | C5 采用 K-FAC 近似 Fisher 信息矩阵来预处理梯度 | C6 对回放数据设置显式 KL 散度约束 |

C1–C4 以首次两篇运行评分。追加后仅对 C5、C6 计新分，复核其余四项保留与变化。记录章节版本、综合事实 ID、增量复用标记、旧事实丢失、新证据页码、矩阵 ID 和单元格版本。耗时或 Token 单列，不据此宣称相对全量重算的节省比例。

## 配置及检查

本地英文 PDF、PaperRank、综合写作、逐事实核验、证据矩阵、本地增强。关闭模型规划、分项综述、自适应扩检和联网。检查请求与保存设置，读取后端实际模型与回退原因。若回退，不能把产物算作增强成功。逐项点击矩阵的引用，检查右侧证据来源及页码，每轮每篇打开至少一次 PDF，核对高亮坐标。分开统计原句可定位和语义覆盖。每轮下载 Markdown、PDF、DOCX、CSV 并逐一用本地解析器重开，检查项目、运行、矩阵、引用和关联。验证桌面、移动端、旧项目只读兼容。

## 复现命令

从仓库根打开 PowerShell。运行前应已安装项目依赖、启动本地 2.4 服务、确认本地增强模型可用。原始论文和运行包均写入忽略目录。浏览器测试串行执行，不与其他 GPU 任务同时运行。

```powershell
.venv-agent/Scripts/python.exe -B -X utf8 studio/tests/fetch_quality24.py
$env:PAPERLENS_E2E_RUN = 'v24-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
$env:PAPERLENS_E2E_QUALITY24 = '1'
Push-Location studio
npm.cmd run test:e2e -- quality24.spec.ts
Pop-Location
.venv-agent/Scripts/python.exe -B -X utf8 studio/tests/audit_quality23.py $env:PAPERLENS_E2E_RUN --version 24
.venv-agent/Scripts/python.exe -B -X utf8 studio/tests/verify_exports23.py $env:PAPERLENS_E2E_RUN --version 24
```

每个运行目录包含逐样本输入和完整响应、带来源的内容、计时、导出文件、截图，以及增量的 `delta.json` 和条件对比的 `audio-conditions.json`。两个离线脚本分别生成 `source-audit.json` 和 `export-checks.json`，不会覆盖已生成的同名文件。原句定位仅做 Unicode 归一化后字母数字匹配，PDF 边界外扩 1 pt。导出检查按 [2.3 第二轮协议](../acceptance-23/README.md)。

若原数据库及对应的历史验收目录还在，下面的命令会只读重开不同版本的项目并记录兼容截图。新环境中仅填写已有的版本目录，缺失数据应报告跳过。

```powershell
$env:PAPERLENS_E2E_STRONG_VIEW = $env:PAPERLENS_E2E_RUN
$env:PAPERLENS_E2E_RUN = $env:PAPERLENS_E2E_RUN + '-readonly'
$env:PAPERLENS_E2E_LEGACY = 'final'
$env:PAPERLENS_E2E_VIEW = 'v21-final'
$env:PAPERLENS_E2E_REVIEW_VIEW = 'v21-facet-final'
$env:PAPERLENS_E2E_OLD22 = 'v22-strict'
$env:PAPERLENS_E2E_MATRIX_VIEW = 'v23-second'
Push-Location studio
npm.cmd run test:e2e -- compat.spec.ts
Pop-Location
```
