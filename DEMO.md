# 基于可训练证据排序的论文阅读辅助系统

**课堂用时 2 分 48 秒，预留 12 秒。** 课前打开[本地工作台](http://127.0.0.1:8765/)和本页。如果服务尚未运行，在项目根目录执行 `.\start.ps1`。选用文献库里已解析为 Ready 的 `2304.02643v1.pdf`（Segment Anything），保留现场输入问题的步骤。首次加载模型的时间已计入网页演示环节。

### 0:00–0:18　学生遇到的问题

“读英文论文时，我经常能找到相关章节，却得从整段介绍里翻找真正的答案。PaperLens 接受一篇论文和一个英文问题，把有依据的原句放到前面，还能点回原页核对。”

### 0:18–1:00　我训练了什么

![训练时从同篇正负段落学习残差，搜索时加载同一权重选择候选并定位原文](artifacts/course-closeout/training-and-search.svg)

“我训练了图中的 PaperRank V2-B 排序网络。QASPER 给出问题和人工标注的证据，我把正确段落配上同篇的干扰段落，得到 25,934 个三元组。Qwen 提供冻结的向量。我的网络学习修正余弦分数，用成对损失和 AdamW 让正例排在负例前面。可训练的参数有 39,489 个，按验证集 MRR 选权重。下面演示的 Precision 就载入这份权重。”

### 1:00–1:25　同一批题上比基线好多少

**结构化 QASPER 独立测试** · 348 篇论文 · 1,113 道有效题 · 每题对同篇全部候选段落排序。

| 方法 | MRR |
|---|---:|
| BM25 词汇检索 | 0.36847 |
| Qwen3-Embedding 余弦排序 | 0.54520 |
| PaperRank V2-B，混合困难负采样 | 0.56592 |
| **PaperRank V2-B，均匀负采样，种子 17** | **0.61116** |

“首条正确证据排第一，该题得 1 分，排第二得二分之一。把所有题平均，自训均匀版从 Qwen 的 0.54520 提到 0.61116，绝对增加 0.06596。**12.10% 是这组结构化论文上 MRR 的相对提升**。” [同口径测试记录](artifacts/v2/test_metrics.json)

### 1:25–2:25　网页实演

1. 在 **Evidence** 选 **Precision**。确认配置行是 **PaperRank Hybrid · Answer-aware · Linked evidence off**。如显示 on，在 **Advanced analysis** 关闭 **Assemble linked evidence**。首次使用的默认 **Quick** 走 V1 ablated。
2. 输入 **What are the three main components of SAM?**，点击 **Search**。用等待时间讲一句：“PaperRank 的语义排名和 BM25 共同选出最多 30 个段落，再由本地 Qwen3-Reranker 重排。”
3. 指向首屏三项 **an image encoder**、**a flexible prompt encoder**、**a fast mask decoder**。点击引文旁的 **p. 5**，在 PDF **§3 Segment Anything Model** 的真实段落框核对这三个词组，展开 **Full context** 可读前后文。
4. “这段在 Qwen 语义排序中排第 2，加上训练学得的残差后排第 1。网页最终也排第 1。本题的开源对照最终同样排第 1。” [实测调用记录](artifacts/course-closeout/sam-trace.json) · [点击后的真实截图](artifacts/course-closeout/sam-source.png)

### 2:25–2:48　一个失败例

“我们用 SAM、MobileSAM 和 DINOv2 的 15 道不同问题，切三种配置，得到 45 次运行和 59 次来源跳转。31 次完整回答，4 次部分回答，10 次未回答。比如问 LVD-142M 有多少图像，系统摘到了 *142 million*，原句却在讲同源随机对照集。三个配置都判未回答。所以最后一步是让读者能回到 PDF，看清数字说的是谁。” [失败原句与逐题判定](artifacts/answer-presentation/results.md)

课后复核可查[训练与测试核验](COURSE_REQUIREMENTS.md#从数据到测试)。单独重放上述 SAM 网页操作，在项目根目录的 PowerShell 中运行以下命令。只读已有文献，重放记录写入独立目录。

```powershell
$env:PAPERLENS_E2E_RUN = 'classroom-replay'
$env:PAPERLENS_E2E_CASES = 'A2-precision-off'
node frontend/tests/answer-presentation.e2e.mjs
```
