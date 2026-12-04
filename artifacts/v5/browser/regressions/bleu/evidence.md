# bleu-acl.pdf

How does BLEU prevent very short translations from receiving an artificially high score?

**检索方法** paperrank-v2 · raw · off

## 2.2.2 Sentence brevity penalty

页码 5 · 排序分 0.74835

Qwen 第 9 名 → PaperRank V2 第 1 名 · 余弦 0.68588 · 残差 +0.06247

Candidate translations longer than their references are already penalized by the modified n-gram precision measure: there is no need to penalize them again. Consequently, we introduce a multiplicative brevity penalty factor. With this brevity penalty in place, a high-scoring candidate translation must now match the reference translations in length, in word choice, and in word order. Note that neither this brevity penalty nor the modified n-gram precision length effect directly considers the source length; instead, they consider the range of reference translation lengths in the target language.

- 第 5 页，块 b0004-0008，页面框 [0.111, 0.435, 0.491, 0.64]

## 3 The BLEU Evaluation

页码 5 · 排序分 0.73257

Qwen 第 1 名 → PaperRank V2 第 2 名 · 余弦 0.79119 · 残差 -0.05862

The BLEU metric ranges from 0 to 1. Few translations will attain a score of 1 unless they are identical to a reference translation. For this reason, even a human translator will not necessarily score 1. It is important to note that the more reference translations per sentence there are, the higher the score is. Thus, one must be cautious making even “rough” comparisons on evaluations with different numbers of reference translations: on a test corpus of about 500 sentences (40 general news stories), a human translator scored 0.3468 against four references and scored 0.2571 against two references. Table 1 shows the BLEU scores of the 5 systems against two references on this test corpus.

- 第 5 页，块 b0004-0023，页面框 [0.505, 0.639, 0.886, 0.879]

## 2.3 BLEU details

页码 5 · 排序分 0.72487

Qwen 第 12 名 → PaperRank V2 第 3 名 · 余弦 0.64847 · 残差 +0.07640

Next, let c be the length of the candidate translation and r be the effective reference corpus length. We compute the brevity penalty BP,

- 第 5 页，块 b0004-0015，页面框 [0.506, 0.296, 0.885, 0.348]

## 3 The BLEU Evaluation

页码 6 · 排序分 0.71813

Qwen 第 13 名 → PaperRank V2 第 4 名 · 余弦 0.63828 · 残差 +0.07985

Note that the numbers in Table 1 are the BLEU metric on an aggregate of 500 sentences, but the means in Table 2 are averages of the BLEU metric on aggregates of 25 sentences. As expected, these two sets of results are close for each system and differ only by small finite block size effects. Since a paired t-statistic of 1.7 or above is 95% significant, the differences between the systems’ scores are statistically very significant. The reported variance on 25-sentence blocks serves as an upper bound to the variance of sizeable test sets like the 500 sentence corpus.

- 第 6 页，块 b0005-0008，页面框 [0.112, 0.571, 0.491, 0.776]

## 3 The BLEU Evaluation

页码 6 · 排序分 0.71236

Qwen 第 14 名 → PaperRank V2 第 5 名 · 余弦 0.63238 · 残差 +0.07998

To answer these questions, we divided the test corpus into 20 blocks of 25 sentences each, and computed the BLEU metric on these blocks individually. We thus have 20 samples of the BLEU metric for each system. We computed the means, variances, and paired t-statistics which are displayed in Table 2. The t-statistic compares each system with its left neighbor in the table. For example, t = 6 for the pair S1 and S2.

- 第 6 页，块 b0005-0007，页面框 [0.112, 0.417, 0.491, 0.571]
