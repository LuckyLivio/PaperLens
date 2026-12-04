# 45 次实际阅读查询

下表记录浏览器中显示的关键答案。原排名指该引文在本次检索列表中的位置，页码从 1 开始。功能通过包含页面操作与来源检查。出现证据不足提示时，另行点击首条候选检查 PDF 定位。

内容判定依据事先从三篇原始 PDF 冻结的要点，由 AI 辅助逐条审阅。展开其他段落后才能找到的答案不计入当前关键答案。完整引文、分项判定、来源坐标与耗时见 [45 条原始结果与审阅](results.json)。

## Segment Anything

| 序号与题目 | 配置 | 页面关键答案 | 来源页 / 原排名 | 功能 / 内容 | 缺失或误答 |
|---|---|---|---|---|---|
| 1. A1 How many images and segmentation masks are included in SA-1B? | Quick · 组装关闭 | Our dataset, SA-1B, consists of 11M diverse, highresolution, licensed, and privacy protecting images and 1.1B high-quality segmentation masks collected with our data engine. | p.6 / #1 | 通过 / 完整 | — |
| 2. A1 How many images and segmentation masks are included in SA-1B? | Precision · 组装关闭 | Our dataset, SA-1B, consists of 11M diverse, highresolution, licensed, and privacy protecting images and 1.1B high-quality segmentation masks collected with our data engine. | p.6 / #3 | 通过 / 完整 | — |
| 3. A1 How many images and segmentation masks are included in SA-1B? | Precision · 组装开启 | Our dataset, SA-1B, consists of 11M diverse, highresolution, licensed, and privacy protecting images and 1.1B high-quality segmentation masks collected with our data engine. | p.6 / #3 | 通过 / 完整 | — |
| 4. A2 What are the three main components of SAM? | Quick · 组装关闭 | 1. an image encoder · 2. a flexible prompt encoder · 3. a fast mask decoder | p.5 / #2 | 通过 / 完整 | — |
| 5. A2 What are the three main components of SAM? | Precision · 组装关闭 | 1. an image encoder · 2. a flexible prompt encoder · 3. a fast mask decoder | p.5 / #1 | 通过 / 完整 | — |
| 6. A2 What are the three main components of SAM? | Precision · 组装开启 | 1. an image encoder · 2. a flexible prompt encoder · 3. a fast mask decoder | p.5 / #1 | 通过 / 完整 | — |
| 7. A3 How does SAM handle ambiguous segmentation prompts? | Quick · 组装关闭 | To make SAM ambiguity-aware, we design it to predict multiple masks for a single prompt allowing SAM to naturally handle ambiguity, such as the shirt vs. person example. | p.2 / #6 | 通过 / 完整 | — |
| 8. A3 How does SAM handle ambiguous segmentation prompts? | Precision · 组装关闭 | To make SAM ambiguity-aware, we design it to predict multiple masks for a single prompt allowing SAM to naturally handle ambiguity, such as the shirt vs. person example. | p.2 / #1 | 通过 / 完整 | — |
| 9. A3 How does SAM handle ambiguous segmentation prompts? | Precision · 组装开启 | To make SAM ambiguity-aware, we design it to predict multiple masks for a single prompt allowing SAM to naturally handle ambiguity, such as the shirt vs. person example. | p.2 / #1 | 通过 / 完整 | — |
| 10. A4 What are the three stages of the data collection engine? | Quick · 组装关闭 | 1. assisted-manual · 2. semi-automatic · 3. fully automatic | p.2 / #4 | 通过 / 完整 | — |
| 11. A4 What are the three stages of the data collection engine? | Precision · 组装关闭 | 1. assisted-manual · 2. semi-automatic · 3. fully automatic | p.2 / #2 | 通过 / 完整 | — |
| 12. A4 What are the three stages of the data collection engine? | Precision · 组装开启 | 1. assisted-manual · 2. semi-automatic · 3. fully automatic | p.2 / #2 | 通过 / 完整 | — |
| 13. A5 Which losses are combined to supervise mask prediction? | Quick · 组装关闭 | We supervise mask prediction with a linear combination of focal loss [65] and dice loss [73] in a 20:1 ratio of focal loss to dice loss, following [20, 14]. | p.17 / #1 | 通过 / 完整 | — |
| 14. A5 Which losses are combined to supervise mask prediction? | Precision · 组装关闭 | We supervise mask prediction with the linear combination of focal loss [65] and dice loss [73] used in [14]. | p.5 / #1 | 通过 / 完整 | — |
| 15. A5 Which losses are combined to supervise mask prediction? | Precision · 组装开启 | We supervise mask prediction with the linear combination of focal loss [65] and dice loss [73] used in [14]. | p.5 / #1 | 通过 / 完整 | — |

## MobileSAM

| 序号与题目 | 配置 | 页面关键答案 | 来源页 / 原排名 | 功能 / 内容 | 缺失或误答 |
|---|---|---|---|---|---|
| 16. B1 Which component is replaced to make SAM lightweight? | Quick · 组装关闭 | In this work, we aim to make SAM mobile-friendly by replacing the heavyweight image encoder with a lightweight one. | p.8 / #4 | 通过 / 完整 | — |
| 17. B1 Which component is replaced to make SAM lightweight? | Precision · 组装关闭 | In this work, we aim to make SAM mobile-friendly by replacing the heavyweight image encoder with a lightweight one. | p.1 / #1 | 通过 / 完整 | — |
| 18. B1 Which component is replaced to make SAM lightweight? | Precision · 组装开启 | In this work, we aim to make SAM mobile-friendly by replacing the heavyweight image encoder with a lightweight one. | p.1 / #1 | 通过 / 完整 | — |
| 19. B2 Why is mask decoder fine-tuning optional in MobileSAM? | Quick · 组装关闭 | For the inference with MobileSAM, a single image takes runs only around 10ms: 8ms on the image encoder and 4ms on the mask decoder. | p.2 / #1 | 通过 / 未回答 | 只讲推理耗时，漏掉学生嵌入与教师嵌入对齐。 |
| 20. B2 Why is mask decoder fine-tuning optional in MobileSAM? | Precision · 组装关闭 | The initial investigation of performing mask decoder finetuning further improves the performance of MobileSAM, however, we omit this step in this version of our paper for simplicity. | p.5,6 / #3 | 通过 / 未回答 | 回答了作者为何省略微调，未说明为何能复用原解码器。首条上下文本有技术原因。 |
| 21. B2 Why is mask decoder fine-tuning optional in MobileSAM? | Precision · 组装开启 | The initial investigation of performing mask decoder finetuning further improves the performance of MobileSAM, however, we omit this step in this version of our paper for simplicity. | p.5,6 / #3 | 通过 / 未回答 | 回答了作者为何省略微调，未说明为何能复用原解码器。首条上下文本有技术原因。 |
| 22. B3 What loss is used to distill the image embeddings? | Quick · 组装关闭 | Another advantage of performing distillation on the image embedding is that we can adopt a simple MSE loss instead of using a combination of focal loss Lin et al. [2017] and dice loss Milletari et al. [2016] for making the mask prediction as in Kirillov et al. [2023]. | p.4 / #1 | 通过 / 完整 | — |
| 23. B3 What loss is used to distill the image embeddings? | Precision · 组装关闭 | Another advantage of performing distillation on the image embedding is that we can adopt a simple MSE loss instead of using a combination of focal loss Lin et al. [2017] and dice loss Milletari et al. [2016] for making the mask prediction as in Kirillov et al. [2023]. | p.4 / #2 | 通过 / 完整 | — |
| 24. B3 What loss is used to distill the image embeddings? | Precision · 组装开启 | Another advantage of performing distillation on the image embedding is that we can adopt a simple MSE loss instead of using a combination of focal loss Lin et al. [2017] and dice loss Milletari et al. [2016] for making the mask prediction as in Kirillov et al. [2023]. | p.4 / #2 | 通过 / 完整 | — |
| 25. B4 How do the authors avoid repeatedly computing teacher image embeddings? | Quick · 组装关闭 | 找到相关段落，尚不能据此完整回答。 | 无答案引文 | 通过 / 未回答 | 显示不足提示，未提预存教师嵌入及只需一次前向。 |
| 26. B4 How do the authors avoid repeatedly computing teacher image embeddings? | Precision · 组装关闭 | To make the distillation faster, we follow the practice in Wu et al. [2022] to save the image embeddings beforehand so that we only need to run the forward process once. | p.5 / #1 | 通过 / 完整 | — |
| 27. B4 How do the authors avoid repeatedly computing teacher image embeddings? | Precision · 组装开启 | To make the distillation faster, we follow the practice in Wu et al. [2022] to save the image embeddings beforehand so that we only need to run the forward process once. | p.5 / #1 | 通过 / 完整 | — |
| 28. B5 What fraction of SA-1B is used to train the lightweight encoder, and for how many epochs? | Quick · 组装关闭 | For the decoupled KD on the image encoder, we train the lightweight encoder with 1% of the SA-1B dataset Kirillov et al. [2023] for 8 epochs on a single GPU. | p.5 / #1 | 通过 / 完整 | — |
| 29. B5 What fraction of SA-1B is used to train the lightweight encoder, and for how many epochs? | Precision · 组装关闭 | For the decoupled KD on the image encoder, we train the lightweight encoder with 1% of the SA-1B dataset Kirillov et al. [2023] for 8 epochs on a single GPU. | p.5 / #1 | 通过 / 完整 | — |
| 30. B5 What fraction of SA-1B is used to train the lightweight encoder, and for how many epochs? | Precision · 组装开启 | For the decoupled KD on the image encoder, we train the lightweight encoder with 1% of the SA-1B dataset Kirillov et al. [2023] for 8 epochs on a single GPU. | p.5 / #1 | 通过 / 完整 | — |

## DINOv2

| 序号与题目 | 配置 | 页面关键答案 | 来源页 / 原排名 | 功能 / 内容 | 缺失或误答 |
|---|---|---|---|---|---|
| 31. C1 How many images are in the LVD-142M pretraining dataset? | Quick · 组装关闭 | For the uncurated dataset, we randomly sample 142 million images from the same data source as LVD-142M. | p.8 / #2 | 通过 / 未回答 | 142M 属于同源随机对照集，未说明 LVD-142M 自身图像数量。 |
| 32. C1 How many images are in the LVD-142M pretraining dataset? | Precision · 组装关闭 | For the uncurated dataset, we randomly sample 142 million images from the same data source as LVD-142M. | p.8 / #2 | 通过 / 未回答 | 142M 属于同源随机对照集，未说明 LVD-142M 自身图像数量。 |
| 33. C1 How many images are in the LVD-142M pretraining dataset? | Precision · 组装开启 | For the uncurated dataset, we randomly sample 142 million images from the same data source as LVD-142M. | p.8 / #2 | 通过 / 未回答 | 142M 属于同源随机对照集，未说明 LVD-142M 自身图像数量。 |
| 34. C2 How are the smaller DINOv2 models obtained from the largest model? | Quick · 组装关闭 | For smaller models, we distill them from our largest model, the ViT-g, instead of training them from scratch. | p.7 / #8 | 通过 / 完整 | — |
| 35. C2 How are the smaller DINOv2 models obtained from the largest model? | Precision · 组装关闭 | For smaller models, we distill them from our largest model, the ViT-g, instead of training them from scratch. | p.7 / #2 | 通过 / 完整 | — |
| 36. C2 How are the smaller DINOv2 models obtained from the largest model? | Precision · 组装开启 | For smaller models, we distill them from our largest model, the ViT-g, instead of training them from scratch. | p.7 / #2 | 通过 / 完整 | — |
| 37. C3 How does data processing prevent near-duplicate evaluation images from entering the training data? | Quick · 组装关闭 | 找到相关段落，尚不能据此完整回答。 | 无答案引文 | 通过 / 未回答 | 显示不足提示，未给出与评测图像交叉去重的证据。 |
| 38. C3 How does data processing prevent near-duplicate evaluation images from entering the training data? | Precision · 组装关闭 | We apply the copy detection pipeline of Pizzi et al. (2022) to the uncurated data and remove near-duplicate images. | p.5 / #1 | 通过 / 部分 | 只提一般去重，漏掉与验证集或测试集比较的条件。 |
| 39. C3 How does data processing prevent near-duplicate evaluation images from entering the training data? | Precision · 组装开启 | We apply the copy detection pipeline of Pizzi et al. (2022) to the uncurated data and remove near-duplicate images. | p.5 / #1 | 通过 / 部分 | 只提一般去重，漏掉与验证集或测试集比较的条件。 |
| 40. C4 What is the purpose of the KoLeo regularizer? | Quick · 组装关闭 | We apply the KoLeo regularizer with a weight of 0.1 between the class tokens of the first global crop, for all samples within a GPU without cross-communication for this step. | p.29 / #1 | 通过 / 未回答 | 给出权重和 GPU 配置，未解释批内特征分布。 |
| 41. C4 What is the purpose of the KoLeo regularizer? | Precision · 组装关闭 | The KoLeo regularizer derives from the Kozachenko-Leonenko differential entropy estimator (see Beirlant et al. (1997); Delattre & Fournier (2017)) and encourages a uniform span of the features within a batch. | p.6 / #2 | 通过 / 完整 | — |
| 42. C4 What is the purpose of the KoLeo regularizer? | Precision · 组装开启 | The KoLeo regularizer derives from the Kozachenko-Leonenko differential entropy estimator (see Beirlant et al. (1997); Delattre & Fournier (2017)) and encourages a uniform span of the features within a batch. | p.6 / #2 | 通过 / 完整 | — |
| 43. C5 Which two dense prediction tasks are used to evaluate the learned features? | Quick · 组装关闭 | We probe the quality of patch-level features extracted from our network on several dense downstream tasks. | p.15 / #1 | 通过 / 未回答 | 仅说有若干稠密任务，未列出两个任务名。 |
| 44. C5 Which two dense prediction tasks are used to evaluate the learned features? | Precision · 组装关闭 | We show some qualitative results for our dense prediction evaluations: segmentation on ADE20K in Fig. 7 and depth estimation on NYUd, KITTI and SUN RGB-D in Fig. 7. | p.16 / #2 | 通过 / 部分 | 说到分割和深度估计，未明确语义分割和单目深度估计。 |
| 45. C5 Which two dense prediction tasks are used to evaluate the learned features? | Precision · 组装开启 | We show some qualitative results for our dense prediction evaluations: segmentation on ADE20K in Fig. 7 and depth estimation on NYUd, KITTI and SUN RGB-D in Fig. 7. | p.16 / #2 | 通过 / 部分 | 说到分割和深度估计，未明确语义分割和单目深度估计。 |
