# 阻塞记录

暂无已确认阻塞。
- 初次全套测试误将解析单测放在排序环境，缺少 nh3。保留原日志 artifacts/logs/combined-test-wrong-environment.log，已将 test.ps1 改为按环境分别运行。
- ROUGE 整篇 Standard CPU 在 VLM 5/39 后约十分钟无新完成项，停止已校验的该处子进程，保留失败原日志与停止记录。Basic CPU 实测解析全篇，工作台另有独立 BLEU Standard 任务。
- Edge 最初因 Windows 静态服务把 PDF.js 的 .mjs 提供为 text/plain 拒绝 worker。前端构建现输出 .js，实测 application/javascript 和真实 PDF 画布通过。

## Phase 07

真实训练、留出评分和工作台回归均已完成。均匀版在 QASPER 的独立增益有统计支持，有限的真实 PDF 回归表现混合，暂不替换默认。所有失败和弱结果保留在 DIAGNOSIS_V2.md、EVALUATION_V2.md 和阶段独立日志中。

## Phase 08

本期已完成独立 PDF 层面留出、断点复验和同一候选池对比。黄金证据的源版本不完全一致，部分自动定位无法确认，已保守纳入失败分母。重建 V2-B 相对相同输入 Qwen 的区间跨零，保留原默认。参见 PDF_DOMAIN_DIAGNOSIS.md、EVALUATION_PDF_V3.md。

## Phase 09

- 自采 0 篇、0 题。已交付可用标注入口与评估，待本人合法获取独立文献并完成问题和原文证据核验。
- 难解析的长文献仍可能在 Standard 档耗时。Basic 输出的部分表格可能缺一致数值列，仍能检查及导出识别内容。PDF 没有文字层时，目前的框选标注会提示无法提取原文。
- QASPER 的显著排序收益未能消除真实 PDF 同候选对照的统计不确定性。保留稳定默认与实验模式。

## Phase 10

- HF 官方权重分发节点首次建连失败。改从 Qwen 官方 ModelScope 下载相同的 0.6B 权重，整文件通过 HF 固定 revision 的 SHA-256 核验。两个来源、实际字节数及下载命令已归档。
- PeerQA 最初尝试的公开入口未提供可下载的数据文件。采用 SciEGQA-Bench 作者发布的人工证据框及配对原始 PDF，冻结后完整保留所选 10 篇、39 题。数学排版可能损失上标和分数线；原文框和未命中结果均可复核。此数据属于公开标注。
- 全部运行与工程验收已完成。独立集 58 个标注区域中有 15 个在全部重建候选中无法按冻结标准恢复。PaperRank 相对开源联合排序的独立收益区间包含零；默认继续使用 `ablated`。[阶段结论](PHASE10_REPORT.md)
