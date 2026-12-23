# PaperLens Agent 2.2 浏览器验收协议

## 样例与检查标准

这三组检查只用于演示真实浏览器路径和查看单个案例的错误。问题与核对要点在首次运行前确定，不能当成独立留出集的提升证据。无演示回答传给产品。问题原文固定在 [quality22.spec.ts](../tests/quality22.spec.ts) 的 `questions` 中，界面接收英文问题和完整 PDF。配置为 PaperRank、本地综合写作、2.2 逐事实核验，关闭联网、模型规划、自适应检索与分项综述。

1. **低位量化与同题增量。** 先输入 [BiLLM](https://proceedings.mlr.press/v235/huang24q.html) 和 [SqueezeLLM](https://proceedings.mlr.press/v235/kim24f.html)。核对两篇第 1 页。前者区分显著权重和其他权重，使用二值残差近似及分组切分。后者使用基于敏感性的非均匀量化与稠密、稀疏分解。刷新后追加 [AQLM](https://proceedings.mlr.press/v235/egiazarian24a.html)，问题和设置不变，检查新增来源是否涉及加性量化或码本联合优化，并核对旧章节、事实版本及历史快照。这里不做全量对照计时。
2. **不同实验条件。** [SparseTSF](https://proceedings.mlr.press/v235/lin24n.html) 第 5 页的默认回看长度为 720，不能和其附录的窗口消融混淆。[SAMformer](https://proceedings.mlr.press/v235/ilbert24a.html) 第 5 与 17 页的输入长度为 512，720 也出现在预测跨度列表。核查系统能否保留模型归属、区分输入和预测跨度，并说明默认条件不同。不能把这两组实验解释成固定输入长度的优劣证据。
3. **图像超分与缺证追问。** [SeemoRe](https://proceedings.mlr.press/v235/zamfir24a.html) 第 1 页描述提取秩和空间特征的专家，[FMP](https://proceedings.mlr.press/v235/zhang24cc.html) 第 1 页描述联合裁剪通道及权重。先核对两种轻量化手段，再在同一项目追问 Google Pixel 9 上 4 倍超分的单图焦耳数。两份全文的可检索文本都没有该设备的能耗测量，期待显式缺证，不应从复杂度外推能耗。

## 复现

仓库根目录执行。准备好项目隔离环境、前端依赖及本地模型，启动 2.2 联合服务后运行。首次获取原件需要网络。已有缓存时校验文件并直接复用。运行会创建三个独立本地项目，共启动五次研究。请为每次运行使用新目录，测试保留首次失败记录。

```powershell
.\.venv-agent\Scripts\python.exe -X utf8 studio\tests\fetch_quality22.py
Push-Location studio
$env:PAPERLENS_E2E_RUN = 'v22-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
$env:PAPERLENS_E2E_QUALITY22 = '1'
npm.cmd run test:e2e -- quality22.spec.ts
Pop-Location
.\.venv-agent\Scripts\python.exe -X utf8 studio\tests\audit_quality22.py
```

Chrome 在本机单工作线程运行，默认访问 [工作台](http://127.0.0.1:8770/research/)。运行目录为 `.local/agent-browser/<PAPERLENS_E2E_RUN>/`。按 quant、added、forecast、image、energy 查询原始项目 JSON、界面截图、Markdown 导出与 `-links.json` 记录。追加前后的数据留在 `delta.json`。测试会逐条点击综合事实引用，核对证据卡正文和文献归属。每份被引 PDF 至少打开一处定位，比对文件哈希、页码及归一化高亮框。普通章节的引用另做 ID 完整性检查。

离线复核脚本读取原始 PDF 的文本层，对综合引用的正文框外扩 0.6 PDF 点后截取文字。匹配时统一 Unicode 形式并去除空白和标点，记录所选原文是否包含在框内。此检查不验证标点、数学符号、表格或图像。另外比对浏览器点击记录与 Markdown 的运行、结论及证据 ID，结果写入本地 `audit.json`。

机械检查能确认引用链能否回到原件。两篇以上的支持来源可包含已核对引文，模型改写另计。通过按钮和链接断言不能证明回答完整或语义正确，尤其不能证明跨条件比较有效。上述问题的回答质量须另按原文复核。脚本单独记录每次开始运行到显示完成的毫秒数，首轮计时包含创建与上传，追加任务的补传在开始运行之前。

## 沿用 2.1 的手机表格用例

[原用例](../tests/synthesis.spec.ts)在项目内导入 SAM 和 MobileSAM 后，先检查缺证，再仅向 arXiv 检索公开论文。若未获得可用的 EdgeSAM 全文，原脚本会记录原因并导入本地原件。资料准备见 [2.1 说明](../README.md#21-综合研究与验收)。设置 `PAPERLENS_E2E_SAM22=1` 只会把这一条测试切到 2.2，保留缺证、单元格定位、图表数值、引用与四种导出断言。未设置时仍使用 2.1。该回归例不计入上面三组新论文。

```powershell
Push-Location studio
$env:PAPERLENS_E2E_RUN = 'v22-sam-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
$env:PAPERLENS_E2E_SYNTHESIS = '1'
$env:PAPERLENS_E2E_SAM22 = '1'
$env:PAPERLENS_LIVE = '1'
npm.cmd run test:e2e -- synthesis.spec.ts -g 'public retry and table audit'
Pop-Location
.\.venv-agent\Scripts\python.exe -X utf8 studio\tests\audit.py
```

## 论文与授权

均发表于 Proceedings of the 41st International Conference on Machine Learning, [PMLR 235](https://proceedings.mlr.press/v235/), 2024。作者保留版权。[PMLR 出版协议](https://proceedings.mlr.press/pmlr-license-agreement.pdf) 第 2、3 条规定 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可及原文链接要求。下列来源与[输入清单](../tests/quality22-sources.json)对应，PDF 从论文页指向的 PMLR 官方资产仓库读取，原件存放在 `.local/quality22/`，不提交。验收截图和输出包含选取的片段、排版、高亮和模型归纳。论文作者未审阅模型输出。

- Wei Huang, Yangdong Liu, Haotong Qin, Ying Li, Shiming Zhang, Xianglong Liu, Michele Magno, Xiaojuan Qi (2024). [BiLLM: Pushing the Limit of Post-Training Quantization for LLMs](https://proceedings.mlr.press/v235/huang24q.html).
- Sehoon Kim, Coleman Richard Charles Hooper, Amir Gholami, Zhen Dong, Xiuyu Li, Sheng Shen, Michael W. Mahoney, Kurt Keutzer (2024). [SqueezeLLM: Dense-and-Sparse Quantization](https://proceedings.mlr.press/v235/kim24f.html).
- Vage Egiazarian, Andrei Panferov, Denis Kuznedelev, Elias Frantar, Artem Babenko, Dan Alistarh (2024). [Extreme Compression of Large Language Models via Additive Quantization](https://proceedings.mlr.press/v235/egiazarian24a.html).
- Shengsheng Lin, Weiwei Lin, Wentai Wu, Haojun Chen, Junjie Yang (2024). [SparseTSF: Modeling Long-term Time Series Forecasting with 1k Parameters](https://proceedings.mlr.press/v235/lin24n.html).
- Romain Ilbert, Ambroise Odonnat, Vasilii Feofanov, Aladin Virmaux, Giuseppe Paolo, Themis Palpanas, Ievgen Redko (2024). [SAMformer: Unlocking the Potential of Transformers in Time Series Forecasting with Sharpness-Aware Minimization and Channel-Wise Attention](https://proceedings.mlr.press/v235/ilbert24a.html).
- Eduard Zamfir, Zongwei Wu, Nancy Mehta, Yulun Zhang, Radu Timofte (2024). [See More Details: Efficient Image Super-Resolution by Experts Mining](https://proceedings.mlr.press/v235/zamfir24a.html).
- Yulun Zhang, Kai Zhang, Luc Van Gool, Martin Danelljan, Fisher Yu (2024). [Lightweight Image Super-Resolution via Flexible Meta Pruning](https://proceedings.mlr.press/v235/zhang24cc.html).

检查原始文件 SHA-256 和规范化标题，与 general_eval 开发、挑战和留出文献，以及 eval22 独立留出文献分开。首次检查分别覆盖 9、9、45、42 条来源记录。旧浏览器输入另比对哈希。这里没有访问独立留出问题及其评分标准。
