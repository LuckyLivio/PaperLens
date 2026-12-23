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

## 当前恢复入口

`26-PILOT30A` 与 `26-NUMERIC30A` 均完成且已评分，无执行失败：

| 产品回归 | 答全 | 事实命中 | 派生量 |
|---|---:|---:|---:|
| 原16题 | 6/16 | 34/49 | 4/8 |
| 原10道数值题 | 4/10 | 25/28 | 6/15 |

逐项核对 NALIGN01，原离线成功的 dev26-02 两项、dev26-03 两项、dev26-20 一项均进入产品；新增 dev26-14 一项。dev26-01 相比离线少一项事实，模型在表达式中使用 V47，却只在 values 声明 V39；目前仍正确拒绝缺失操作数。其他不同条件失败保留，不放宽阈值。这不是同预算新旧模型的完整消融。

浏览器已实际打开隔离项目并检查综合结论。Scene15 页面展示 `181.98 − 35.34 = 146.64 s` 和 `181.98 ÷ 35.34 = 5.15×`，均绑定两处原表证据。真实截图：`artifacts/agent30/workbench-calculation.jpg`。页面仍显示旧 Agent 2.5 UI 标识；模型生成的重复计算句仍可能被拒，但确定性计算已正式发布。尚未完成修复前截图、旧项目迁移UI与全部交互验收。

启动演示：先运行 `python -m eval26.database start`，再用项目虚拟环境执行 `python -m uvicorn scripts.preview_agent30:app --factory --host 127.0.0.1 --port 8771`，浏览 `http://127.0.0.1:8771/research/`。演示读取本机已完成的隔离 dev-26-native30a 工作区，不填充预制答案；新机器需先执行 `eval26.native 26-NATIVE30A --arm 2.6 --suite mini`。

下一步：补齐失败操作数的有界重新选择，保留条件/单位硬检查；推进合法训练数据及真实重排序器微调。训练和推理串行。历史公开108题不作隐藏测试或训练数据；新独立留出须在模型、代码和评分冻结后才运行。