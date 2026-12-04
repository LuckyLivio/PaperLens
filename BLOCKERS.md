# 阻塞记录

暂无已确认阻塞。
- 初次全套测试误将解析单测放在排序环境，缺少 nh3。保留原日志 artifacts/logs/combined-test-wrong-environment.log，已将 test.ps1 改为按环境分别运行。
- ROUGE 整篇 Standard CPU 在 VLM 5/39 后约十分钟无新完成项，停止已校验的该处子进程，保留失败原日志与停止记录。Basic CPU 实测解析全篇，工作台另有独立 BLEU Standard 任务。
- Edge 最初因 Windows 静态服务把 PDF.js 的 .mjs 提供为 text/plain 拒绝 worker。前端构建现输出 .js，实测 application/javascript 和真实 PDF 画布通过。

## Phase 07

真实训练、留出评分和工作台回归均已完成。均匀版在 QASPER 的独立增益有统计支持，有限的真实 PDF 回归表现混合，暂不替换默认。所有失败和弱结果保留在 DIAGNOSIS_V2.md、EVALUATION_V2.md 和阶段独立日志中。
