# PaperRank 3.0 数据来源筛选

核对日期：2026-12-24。当前仅完成来源与用途筛选，未下载新增训练数据，未达到10,000个独立训练问题。

| 来源 | 已核对信息 | 当前用途决定 |
|---|---|---|
| QASPER | 官方数据卡为 CC BY 4.0；本地已冻结 train/validation | 先用于真实LoRA工程验收，旧test不读取 |
| ScholarQABench | 官方仓库明确不提供训练数据，是评测集合；组成数据需各自核对许可 | 不用作扩大训练数据来源，也不当作私有隐藏测试 |
| OpenSciLM/OS_Train_Data | 官方页面显示约130k行，字段dataset/id/messages，混合18种来源 | 行数不是独立问题数；尚未确认混合源许可、精确证据与评测重叠，暂不训练 |
| allenai/openscilm_queries | 官方卡标为CC BY 4.0，约55.8k条；主要字段为query、意图、学科 | 可用于需求分布研究，缺少证据相关性金标，不能直接计作监督排序样本 |
| SciFact | 官方GitHub许可：claims/evidence annotations CC BY 4.0，摘要ODC-By 1.0；旧HF卡写CC BY-NC 2.0 | 许可元数据不一致，实际采用前固定官方版本与许可；科学声明不直接等同独立问题 |

## 官方来源

- https://huggingface.co/datasets/allenai/qasper/blob/main/README.md
- https://github.com/AkariAsai/ScholarQABench
- https://huggingface.co/datasets/OpenSciLM/OS_Train_Data
- https://huggingface.co/datasets/allenai/openscilm_queries
- https://github.com/allenai/scifact/blob/master/LICENSE.md
- https://huggingface.co/datasets/allenai/scifact/blob/main/README.md

## 纳入条件

新增样本必须有固定版本、许可、来源论文ID、证据位置和标注方式；区分人工金标与模型弱标。先按论文、主题、近重复文本隔离，再形成训练候选。公开108题、历史测试和新私有留出的答案不进入样本构建。混合数据中出现QASPER、SciFact等评测来源时，必须按原始ID去重隔离，不能把整包train标签当作与项目验证集无交集的证明。没有准确证据的真实查询只计未标注查询，不计高质量监督问题。
