# PDF 段落重建

重建层位于 MinerU 的规范化输出与篇内证据检索之间。原始文档、阅读顺序、章节、公式、图片与表格保留在原工作台。关闭重建时，调用方直接使用原段落列表。打开时，Qwen 与排序头使用同一份重建候选。每个候选仍能定位各个真实 PDF 来源块。

```mermaid
flowchart LR
    A["原始 PDF"] --> B["MinerU 规范化文档"]
    B --> V["原始 PDF、公式与表格展示"]
    B --> C["检索候选开关"]
    C --> D["原始段落"]
    C --> E["清理、连续性判定与受限合并"]
    E --> F["编码预算检查与超长分段"]
    F --> G["重建正文与逐块原文出处"]
    G --> H["可选同章节少量上下文"]
    D --> I["同候选上的 Qwen 与 PaperRank"]
    G --> I
    H --> I
    I --> V
```

## 只按文档内容重建

1. **移除可核验的检索噪声。** 过滤明确的非正文类型、名为 References 等的章节、边缘页码、跨页重复的短边缘文字，以及首页窄范围内可识别的作者机构块。全文中不同位置的相同表述仍可能有证据价值，同页位置重叠至少 0.60 且文本规范化后完全相同才去重。所有排除项保留 ID、原文、来源与原因。
2. **合并原阅读顺序相邻的两个连续正文块。** 块必须属于同一章节、源坐标有效，且没有标题、公式、图像、代码、表格、列表或文献条目在中间。判断同栏时使用左右边界重叠、对齐和垂直间距。切换到同页下一栏或相邻页时，需要前块靠近栏尾或页尾，后块回到下一栏首或页首；跨页还须同栏对齐或采用右至左的自然栏序。文本须表现为未结束句子并接续小写内容，或具备可核验的连接提示，例如逗号后出现专名。明确的 Candidate、Hypothesis、Reference、Example 示例角色标签以及有终止标点的完整句和列表首项保留原边界。缺页、坐标无效或间隔结构不清晰时保留原段落。
3. **处理有证据的断词。** 清除软连字符，对明确的行末或已确认的块末断词移除连接符。正文中的普通复合词连接符原样保留。
4. **控制长度。** 用冻结的 Qwen tokenizer 实际测量 823 篇训练论文的 44,208 段。训练 P25 为 43，P50 为 86，P90 为 202，P95 为 246，P99 为 360 个 token。同栏普通合并至少有一段不长于 43 token，硬断词恢复除外。新合并段落不超过 246 token，已有长段最多 512 token；超限原段按句末或词边界切为不重叠片段，必要时以已校验的字符串边界切分。所有评分文本，包括实际参与编码的可选上下文，都逐条核验长度。[训练长度实测](artifacts/v3/reconstruction_token_profile.json)
5. **可选独立上下文。** 保留核心正文及其单独来源。可另编码同章节且在当前页或相邻页的前后片段。前后各最多 24 token，总增加最多 48 token，包含 tokenizer 对分隔符的实际开销，整条输入仍在 512 以内。上下文仅参与实验编码，证据匹配、证据原文与定位均使用核心正文。

重建规则只读段落、原始块次序、章节、边界与文本，接口不接收问题、检索结果或人工标签。长度阈值取自 QASPER 训练集。该层按现有阅读顺序处理，MinerU 漏字、漏块或已错配的阅读顺序仍可能需要从原 PDF 核对。

## 原文位置

候选记录含稳定段落 ID、合并前各个段落 ID、合并前的块文本、合并后文本、操作规则和 tokenizer 长度。每个 `original_parts` 项保存原块 ID、该块原文和实际位置。位置沿用 MinerU 的 0 起始页码、归一化可见区域 bbox 与坐标系。跨页段逐页保留各自的块矩形。切开的超长块保留实际原块矩形，并标记 `source_bbox_block_coarse`，表示仅精确到原块。来源本来只有页码时采用页级定位。

## 真实历史样本文档核验

| 已有 PDF | 原段落 | 重建段落 | 发生的操作 |
| --- | ---: | ---: | --- |
| BLEU（Standard） | 71 | 70 | 排除一处作者机构，保留第 4 页两个示例角色的原有分段 |
| ROUGE（Basic） | 61 | 62 | 排除一处作者机构。第 7 至 8 页新增跨页合并。一个已超长的块切为四段 |

ROUGE 的跨页恢复使用原始块 `b0006-0010` 与 `b0007-0000`，两页仍使用各自真实边界。两个样本的所有重建及上下文编码文本均在 512 token 内，输出来源逐条与原 MinerU 块记录完全一致。首次历史样本核验发现 BLEU 的 Candidate／Reference 示范片段曾被误合并，原记录保留。显式角色边界规则和回归测试在新开发集排序前加入。这组检查验证重建行为。[历史文档实测](artifacts/v3/reconstruction_historical_smoke.json) · [误合并的原记录](artifacts/v3/reconstruction_historical_before_role_guard.json) · [真实跨页前后对照图](artifacts/v3/reconstruction_examples.png)

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$bleu = (Get-ChildItem .local/phase07-pdf/standard/library/parsed/*/document.json)[0]
$rouge = (Get-ChildItem .local/phase07-pdf/basic/library/parsed/*/document.json)[0]
.\.venv-rank\Scripts\python.exe -m scripts.pdf_reconstruction_profile --known-pdf $bleu.FullName --known-pdf $rouge.FullName --smoke-output artifacts/v3/reconstruction_historical_smoke.json
.\.venv-rank\Scripts\python.exe -m scripts.draw_pdf_reconstruction_case --pdf E:\PaperLensCache\parser\papers\rouge-acl.pdf --parsed $rouge.FullName
.\.venv-rank\Scripts\python.exe -m pytest -q tests/test_pdf_reconstruct.py
```
