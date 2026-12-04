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
