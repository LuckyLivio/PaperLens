# 分项综述独立挑战集

从 [ICML 2023 论文集](https://proceedings.mlr.press/v202/)按研究主题选取九篇英文论文。采用时间序列预测、强化学习探索和训练后量化三个此前未用的主题，各三篇。优先选取摘要或已有固定抽样页能查到明确方法、数值和实验条件的研究。文献 ID、标题、PDF SHA-256 与先前开发和留出两库无交集。此集在原实验后另行建立，问题来自论文原文，封存前未读取此集的模型输出。它不改变此前的留出结果。

每个主题四题，共 12 题。6 题需要双篇证据、3 题需要三篇证据、3 题要求识别共同实验条件下的数据缺失。按类型分为综述 2、比较 2、事实 2、数值 3、不可答 3。负例仅断言给定文本未提供相同窗口的 MAE、配对显著性或同配置的峰值显存差。不同论文的已报告数据不足以推出这些结论。

## 使用与核查

- 所有方法只接收英文 `topic` 和九篇文献的同一检索库。禁止按题目主题预筛文章，或把参考事实、别名和评分要求发给待测系统。保留 `challenge-01` 至 `challenge-12` 的原始题号。
- 沿用[既有取样与评分约定](DATASET.md)。[构建脚本](challenge_build.py)直接复用 `corpus.record` 及原锚点匹配规则。100 个文本块含 55 个摘要句、45 个 PDF 实页块。31 个参考事实中，19 个来自网页摘要，12 个来自 PDF。所有锚点均在标明的原文块逐字出现。题目、别名和核查要求由 AI 根据原文编写，未经独立人工审定。
- 第 3 题区分 N-HiTS 基线与 DeepTime，第 7 题区分评估任务总数与取得改进的任务数，第 11 题区分 FP16 和 INT8 参照。自动命中词语未必能核对归属、量纲和方向。含摘录与仅生成的表现应分开报告。每个主题复用论文，样本小且有选择偏差，只作独立复核。
- 固定取样保留了 LESSON 在五个不同页重复出现的标题，100 块中逐字不同的有 96 块。MuPDF 读取 Henaff 等人的 PDF 时提示图形状态资源缺失，Woo 等人的 PDF 有字体度量警告。文本可提取，未核验图像渲染。Henaff 的参考事实均来自网页摘要。

在仓库根目录执行 `.venv-agent\Scripts\python.exe -X utf8 -m general_eval.challenge_build`，若来源变化，脚本拒绝覆盖已有文件。原始 PDF 仅在本地缓存。UTF-8 文件的 SHA-256 如下。

| 文件 | SHA-256 |
| --- | --- |
| [语料](challenge_papers.jsonl) | `8e2e293e23d70e08715eb8df8c89c53184f52eecf0427240ee26ee3d20cafa86` |
| [问题及参考证据](challenge.jsonl) | `8b5dfbc5a2877a8775e88fab382a959ea39568b1f491c9e6fe631e143179c35b` |

## 来源与署名

以下均发表于 *Proceedings of the 40th International Conference on Machine Learning*, PMLR 202 (2023)。版权归原作者。依据 [PMLR 出版协议](https://proceedings.mlr.press/pmlr-license-agreement.html) 和 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，对摘要和文本进行了选摘、分句、断行处理及空白归一化。

1. Gerald Woo, Chenghao Liu, Doyen Sahoo, Akshat Kumar, Steven Hoi. [Learning Deep Time-index Models for Time Series Forecasting](https://proceedings.mlr.press/v202/woo23b.html).
2. Lifeng Shen, James Kwok. [Non-autoregressive Conditional Diffusion Models for Time Series Prediction](https://proceedings.mlr.press/v202/shen23d.html).
3. Alex Daniel Reneau, Jerry Yao-Chieh Hu, Ammar Gilani, Han Liu. [Feature Programming for Multivariate Time Series Prediction](https://proceedings.mlr.press/v202/reneau23a.html).
4. Woojun Kim, Jeonghye Kim, Youngchul Sung. [LESSON: Learning to Integrate Exploration Strategies for Reinforcement Learning via an Option Framework](https://proceedings.mlr.press/v202/kim23k.html).
5. Sam Lobel, Akhil Bagaria, George Konidaris. [Flipping Coins to Estimate Pseudocounts for Exploration in Reinforcement Learning](https://proceedings.mlr.press/v202/lobel23a.html).
6. Mikael Henaff, Minqi Jiang, Roberta Raileanu. [A Study of Global and Episodic Bonuses for Exploration in Contextual MDPs](https://proceedings.mlr.press/v202/henaff23a.html).
7. Guangxuan Xiao, Ji Lin, Mickael Seznec, Hao Wu, Julien Demouth, Song Han. [SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models](https://proceedings.mlr.press/v202/xiao23c.html).
8. Xiaoxia Wu, Cheng Li, Reza Yazdani Aminabadi, Zhewei Yao, Yuxiong He. [Understanding Int4 Quantization for Language Models: Latency Speedup, Composability, and Failure Cases](https://proceedings.mlr.press/v202/wu23k.html).
9. Jung Hyun Lee, Jeonghoon Kim, Se Jung Kwon, Dongsoo Lee. [FlexRound: Learnable Rounding based on Element-wise Division for Post-Training Quantization](https://proceedings.mlr.press/v202/lee23h.html).
