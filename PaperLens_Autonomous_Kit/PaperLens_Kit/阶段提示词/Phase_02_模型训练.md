# Phase 02：自主训练 PaperRank

核心：六维学习式证据重排序，而非微调 MinerU 或 Qwen。网络用 PyTorch 实现 `Linear(6,16) → ReLU → Linear(16,8) → ReLU → Linear(8,1)`，含 bias 共 257 参数（若降级或改结构按实际计算）。输出无界排序分 s，不是经过概率校准的置信度。

- 每个训练三元组 (question, positive paragraph, negative paragraph)，共享网络评分。目标 `mean(softplus(s_neg - s_pos))`，即正证据应排在负候选前。优化器 AdamW。默认 seed=17、学习率 1e-3、weight_decay 1e-4、batch 128、最多 20 epochs、验证 MRR patience=4；参数仅建议，正式训练前记录。对照的仅语义/非结构学习版使用可比 MLP、相同数据和优化策略，输入移除章节、位置、长度、邻段结构特征（只保留语义与 BM25；明确名称）。
- 正负分数、实际反向传播、梯度、至少一次权重变化、训练损失与验证指标必须留证。保存最佳 validation checkpoint、标准化参数、feature schema、模型/数据 hash、训练配置、实际 epoch 时间、随机种子、设备和参数数量。可先做少量训练样本过拟合 sanity check；不当作泛化结果。用独立进程重载权重，核验推理一致。
- 排序头很小，可用 CPU 训练；Embedding GPU 优先。明确报告每部分实际设备。所有基线与自训模型共享同一候选池，不能因只让自训网络看部分候选而让比较不公。
- 若时间允许仅在 validation 尝试不超过两组预声明的有限配置，固定最终方案，绝不基于 test 选。若验证增益不明显也保留完整流程，不能伪造提升。可选用固定额外 seeds 23/41（先规定汇报均值/方差，不选最高 test），但先保证单次真实结果与系统。

退出条件：权重、训练日志、可重载推理、损失/验证曲线，含真实训练样本计数，证明优化发生。若没有完成训练，课程硬性要求未满足，明确标为阻塞。
