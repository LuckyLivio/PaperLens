# PaperLens Agent 3.0 执行记录

## 2026-12-24：开始升级

- 起点：`c1f6640a4ed6d9c2703019853e244a152ac112a8`。当前开发分支：`livio/paperlens-agent-3.0`。保留 2.6 与全部旧分支。
- 已核对 README、2.6 进度、150 条实验账、Oracle、模型对照、训练结果及开发对照。既有完成实验不重复生成；回归使用新的运行编号。
- 环境实测：Python 3.12.10、PyTorch 2.8.0+cu128，CUDA 可用，RTX 5080 Laptop GPU 16303 MiB。检查时显卡约 2218 MiB、利用率 0%；未发现 Python 推理或训练进程。D/E 盘空闲分别为 116225781760 / 99253125120 字节。
- 用户原有未跟踪演示文稿、答辩目录、`research/accuracy/programs.py` 和 `connection-test.txt` 保留；不自动暂存。
- GitHub 历史同步：远程原为 `8ba074f7ccb98e7955e5156888e5c130faa9c4ef`。检查新增三次提交的 24 个路径、30 份独立文件版本（包含 gzip 解压内容），未命中凭据模式或敏感路径；新增归档均为既有公开开发样本。已普通推送 `refs/heads/livio/paperlens-agent-2.6-accuracy`，随后 `git ls-remote` 确认远程为 `c1f6640a4ed6d9c2703019853e244a152ac112a8`。未修改 main、未强推。

## 第一阶段产品接入与实测

- `research/accuracy/alignment.py` 从已验证的离线物理轴规范化实现迁入生产代码；`pipeline.select_numbers()` 在选单元格后、确定性执行前调用，保留原始 trials 与对齐审计。
- 默认配置为 `accuracy-30a`；显式保存的 `accuracy-26a` 继续旧逻辑，不静默迁移已有配置。配置进入工作台 fingerprint，切换版本会使旧结果缓存失效。新旧配置选择及指纹回归已通过。
- `26-NATIVE30A` 已完成 6/6，真实 FastAPI 上传、工作台节点与持久化路径，无执行失败。严格自动答全 2/6，事实 13/18，派生量 2/4，发布36条；平均任务耗时43.315秒。相对 NATIVE03：答全1→2，事实13→13，派生量0→2。新增答全 dev26-02；dev26-01 仍报告 Missing input measurement。
- 评分命令：`.venv-agent/Scripts/python.exe -B -X utf8 -m eval26.development_scores 26-NATIVE30A`。原始归档与逐题评分为 `artifacts/agent26/26-NATIVE30A.jsonl.gz`、`26-NATIVE30A-scores.jsonl`。这些是开发集自动评分，不是独立测试或人工语义验收。
- 定向引用/数值接入35项通过；补充物理条件负例后的算术/布局/接入64项通过；新增配置回归后 `tests/test_agent30_alignment.py` 共10项通过。上述测试存在重叠，不相加计数。

## 操作数声明重选（NUMERIC30B）

- `accuracy-30a` 现校验计算表达式操作数是否同时存在于所选 `values` 与可寻址物理单元格簿；若不一致，向选择器反馈缺失 V 码并只允许一次完整替换选择。
- `26-NUMERIC30B`：10题、执行失败0、完整4/10、事实27/28、派生量6/15、发布58条。相对 NUMERIC30A：事实25→27；答全4→4；正确派生量6→6。
- dev26-01 中选择器最初只声明 V39、计算引用 V47；重选后两项 readings 均入选，恢复遗漏事实。确定性执行器仍以 `Different measurement contexts` 拒绝两种派生式，属于正确保留的硬条件，不为得分放宽。
- `tests/test_agent30_alignment.py` 11项；联合 numeric_alignment/arithmetic/reader 共73项通过。回归及逐题评分已归档到 artifacts/agent26/26-NUMERIC30B*，实验账已更新。
- 阶段提交 `2b89821765f240bbe72845da05096299396aaa54` 已推送并核对远程。

## LoRA GPU smoke 状态

PEFT 0.17.1 与 Accelerate 1.10.1 已安装到 `.venv-rank`。已知本地基础模型、QASPER train/validation index；此前训练脚本尚未落盘。本阶段正在补最小真实 GPU smoke，未启动正式训练、未读旧 test 或历史108题。数据筛选文档 `docs/agent30-data-sources.md` 说明了候选集合的许可和标签局限；扩大到10,000独立问题仍未达成。

当前产品仍是 PaperRank2.6与冻结Qwen重排；新LoRA未完成验收和同条件A/B，不允许切成默认。`26-PILOT30A` 与 `26-NUMERIC30A` 均完成且已评分，无执行失败：

| 产品回归 | 答全 | 事实命中 | 派生量 |
|---|---:|---:|---:|
| 原16题 | 6/16 | 34/49 | 4/8 |
| 原10道数值题 | 4/10 | 25/28 | 6/15 |

逐项核对 NALIGN01，原离线成功的 dev26-02 两项、dev26-03 两项、dev26-20 一项均进入产品；新增 dev26-14 一项。dev26-01 相比离线少一项事实，模型在表达式中使用 V47，却只在 values 声明 V39；目前仍正确拒绝缺失操作数。其他不同条件失败保留，不放宽阈值。这不是同预算新旧模型的完整消融。

浏览器已实际打开隔离项目并检查综合结论。Scene15 页面展示 `181.98 − 35.34 = 146.64 s` 和 `181.98 ÷ 35.34 = 5.15×`，均绑定两处原表证据。真实截图：`artifacts/agent30/workbench-calculation.jpg`。页面仍显示旧 Agent 2.5 UI 标识；模型生成的重复计算句仍可能被拒，但确定性计算已正式发布。尚未完成修复前截图、旧项目迁移UI与全部交互验收。

启动演示：先运行 `python -m eval26.database start`，再用项目虚拟环境执行 `python -m uvicorn scripts.preview_agent30:app --factory --host 127.0.0.1 --port 8771`，浏览 `http://127.0.0.1:8771/research/`。演示读取本机已完成的隔离 dev-26-native30a 工作区，不填充预制答案；新机器需先执行 `eval26.native 26-NATIVE30A --arm 2.6 --suite mini`。

## 真实工作台排序器配对评测：26-AB30

- 两组均完成21道去重开发题，覆盖mini六题、pilot十六题与numeric十题，共42次真实工作台运行；无执行失败。使用原生HTTP入口、实际模型推理和PostgreSQL检查点，不重训LoRA。
- 发现工作台 `research.slots.reranker()` 原先显式固定基础模型目录，未使用产品的目录覆盖变量。本次使其尊重 `PAPERLENS_RERANKER_DIR`，未设置时仍用原模型。检索审计新增实际权重指纹及重排输入哈希。
- 21对均核验：重排输入哈希、查询、候选池与profile一致，实际模型权重不同。两组共享生成、上下文和核验配置。

| 开发集合 | 原模型严格答全 | LoRA严格答全 | 原模型事实命中 | LoRA事实命中 |
|---|---:|---:|---:|---:|
| 六题 | 2/6 | 3/6 | 14/18 | 14/18 |
| 十六题 | 6/16 | 6/16 | 35/49 | 33/49 |
| 十道数值题 | 4/10 | 4/10 | 27/28 | 27/28 |

- 去重21题整体严格答全均8/21；事实48/63→46/63；正确派生量均6/15。LoRA在dev25-02新增答全，在dev25-04丢失答全，其余19题答全状态相同。十六题中的比较题1/3→2/3，综述题1/5→0/5。
- 检索短名单与生成上下文的必要事实覆盖均53/63→50/63；实际核验前检查点按同一自动规则计分，答全11/21→9/21。初稿评分仅是未核验文本的自动匹配，不等于可信答案。核验前后未发现必要事实命中被删除，但不能据此排除所有语义误拒。
- 采样设备显存峰值10718→10197 MiB。原模型dev24-04由中断检查点恢复，墙钟耗时不可用，其显存仅覆盖恢复部分；不能把整体时延当作严格性能基准。
- 未做逐条独立语义引用支持率验收，不把产品supported状态或引用可定位率当作95%引用支持率。未读取正式留出集，未扩大多学科开发集。
- 结论：六题局部提升没有转化成整体提升，未达到4/6、10/16、7/10目标；保留原模型默认，不将LoRA切成默认。
- 结果：`eval30/workbench-ab-summary.json`、`eval30/workbench-ab-controls.json`、`eval30/workbench-ab-{base,lora}-audit.json`；原始轨迹与逐题评分在 `artifacts/agent26/26-AB30-{BASE,LORA}*`。
- 复现入口：先启动 `python -m eval26.database start`，再执行 `.venv-agent/Scripts/python.exe -u -m scripts.eval_rank30_workbench`。运行器支持恢复未完成组并跳过已归档组；已存在的汇总文件受到独占创建保护，不覆盖历史结果。审计分别执行 `python -m scripts.audit_rank30_workbench --arm base`、`--arm lora`，最后不带参数核对配对条件；审计产物同样禁止覆盖。
- 本轮模型切换及评分审计相关回归89项通过。改动尚未提交或推送；未上传模型、数据或私人材料。

下一步：根据开发集检索与生成覆盖损失定位修复，保留条件/单位硬检查。历史公开108题不作隐藏测试或训练数据；新独立留出须在模型、代码和评分冻结后才运行。