# PaperLens Agent 3.1 开发与接力记录

## 2026-12-24：31D真实验收与31E启动

### 当前可复现基线

- 产品默认保持 `accuracy-30a`，PaperRank LoRA仍为候选，不重复训练、不切换默认。
- 开发分支：`livio/paperlens-agent-3.0`；本阶段开始时HEAD为 `6db529e11e7b269ca1f3a9bb502f26a44bf8de2d`。
- 31A–31D采用同一公开十题数值开发集；这些题已用于迭代，不能作为独立泛化证明。

| 版本 | 原评分器完整题数 | 事实命中 | 正确派生量 | 平均任务秒数 |
|---|---:|---:|---:|---:|
| 31A | 3/10 | 27/28 | 6/15 | 51.00 |
| 31B | 10/10 | 28/28 | 15/15 | 46.61 |
| 31C | 9/10 | 28/28 | 14/15 | 47.52 |
| 31D | 9/10 | 28/28 | 14/15 | 47.11 |

自动评分只检验既定参考事实和计算，不保证无附加错误或全部语义结论已表达。31B虽然自动评分10/10，仍有额外错误与结论遗漏，不能称为完全正确。

### 31D最终答案独立核查

- Q19：首轮真实生成 `subtract(V6,V3)`、`unit=""`、`digits=2`，结果 `3.85 − 4.47 = −0.62`，引用原文第5页并说明FID改善。这不是一次真实的诊断后重试纠正。
- Q20：两个原始提案均为 `divide(V10,V2)`、`unit="%"`。原题要求百分比占比，意图校验拒绝发布；最终遗漏61.07%和“耗时更短但FID更高”的结论。四个原值仍存在。不得自动将错误提案改为正确答案。
- Q02：最终计时缺失率10%，未发布误作缺失率的NMI26.32。内部missing字段仍有50%，不能视作已验证事实。
- Q03：ACC −2.40pp、NMI +3.63pp，明确方向相反。
- Q13：真实首次选20次删除列被拒，第二次选择10次删除；组件条件独立绑定，GA15.60s、ICUL20.00s，明确GA更短。
- Q07：将SHOT方法误称为数据集的旧措辞仍在。
- 除Q19、Q20外，其余八题最终文本与31C一致。十题全部完成，无fallback、无恢复旧项目。
- 主仓CPU回归：238 passed、1 skipped；既有5项SWIG弃用警告。`git diff --check`通过。

### 复现及产物

运行（新环境重放必须使用独立且版本匹配的运行编号；不得覆盖已存档同编号结果）：

```powershell
.venv-agent/Scripts/python.exe -X utf8 -u -m eval26.native 26-NUMERIC31D --suite numeric --profile accuracy-31d
```

评分：

```powershell
.venv-agent/Scripts/python.exe -X utf8 -c "from eval26.development_scores import grade,score_engine; grade('26-NUMERIC31D',score_engine())"
```

回归：

```powershell
.venv-agent/Scripts/python.exe -m pytest -q tests/test_agent31_programs.py tests/test_agent31_native.py tests/test_agent31_alignment.py tests/test_agent30_alignment.py tests/test_agent26_arithmetic.py tests/test_agent26_numeric_alignment.py tests/test_agent26_layout.py tests/test_agent26_reader.py tests/test_agent_api.py tests/test_rank30_workbench.py
```

原始提案、最终回答、引用、运行设置及计时：`artifacts/agent26/26-NUMERIC31{A,B,C,D}.jsonl.gz`；逐题评分：同名 `-scores.jsonl`；实验账：`AGENT26_EXPERIMENTS.jsonl`。31D归档SHA256：`fe550822cd0848b6cb9c7cb7fc5a59710d73cbddd4d81ae09c84b8971785c36d`。

### 本轮31E范围与验收边界

31E正在实施，尚未完成或获得真实运行结果：

1. 原问意图先于坐标选择；运算类型、参数角色、输出尺度统一契约，采用枚举Schema；所有请求绑定原问片段，不按题号、论文名或参考答案特判。
2. 字段级诊断与有限重新规划，保留每次原始提案；不降低来源、实验条件和单位约束。
3. 事实/计算/比较任务完整性审计；只有经来源及语义核验的结论才能补全，持平、不可比、证据缺失明确保留。
4. 原文实体角色核验，区分方法、数据集、指标和条件。
5. 先合成正反例及旧版回归，再真实运行十题并全量审查；随后冻结至少30道论文隔离的全新开发验证题。不得访问正式留出答案，不能根据新验证答案改规则后仍称独立验证。
6. 新验证除沿用原指标，还单独记录附加错误、引用支持与合理拒答；不可降低统计分母。产品自身supported状态不作为独立引用支持率。
7. 数值阶段稳定后开展整体问答改进，基线是21道去重开发题8/21完整。原审计显示检索/上下文必要事实覆盖53/63、最终事实48/63，兼有检索缺口与表达遗漏；不能仅优化排序指标。

### 发布安全与待完成事项

用户本轮已授权每个可验证阶段检查、回归、提交并推送现有开发分支。仅暂存明确审查的代码、公开开发产物和报告；不暂存演示文稿、私人文件、权重、密钥或未公开验证答案；不用`git add .`。推送后必须核对远程SHA，不能把本地提交称为已推送。

本记录写入时：31E实施和新题集准备尚在进行，未运行31E真实验收、未取得新验证指标、未产生本阶段新截图、未提交或推送31A–31E改动。下一阶段完成后据真实结果更新，不预填成功。
