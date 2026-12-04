# rouge-acl.pdf

What did Lin and Och find about using ROUGE-L, W, and S for automatic evaluation of machine translation?

**检索方法** paperrank-v2 · raw · off

## 7 Conclusions

页码 8 · 排序分 0.69424

Qwen 第 1 名 → PaperRank V2 第 1 名 · 余弦 0.77424 · 残差 -0.08000

ROUGE-L, W, and S were also shown to be very effective in automatic evaluation of machine translation. The stability and reliability of ROUGE at different sample sizes was reported by the author in (Lin, 2004). However, how to achieve high correlation with human judgments in multi-document summarization tasks as ROUGE already did in single document summarization tasks is still an open research topic.

- 第 8 页，块 b0007-0000，页面框 [0.09, 0.066, 0.489, 0.203]

## 5.1 ROUGE-SU: Extension of ROUGE-S

页码 5 · 排序分 0.66019

Qwen 第 9 名 → PaperRank V2 第 2 名 · 余弦 0.63512 · 残差 +0.02506

One potential problem for ROUGE-S is that it does not give any credit to a candidate sentence if the sentence does not have any word pair co-occurring with its references. For example, the following sentence has a ROUGE-S score of zero:

- 第 5 页，块 b0004-0011，页面框 [0.508, 0.092, 0.909, 0.169]

## 2 ROUGE-N: N-gram Co-Occurrence Statistics

页码 1, 2 · 排序分 0.63769

Qwen 第 25 名 → PaperRank V2 第 3 名 · 余弦 0.55952 · 残差 +0.07816

Note that the number of n-grams in the denominator of the ROUGE-N formula increases as we add more references. This is intuitive and reasonable because there might exist multiple good summaries. Every time we add a reference into the pool, we expand the space of alternative summaries. By controlling what types of references we add to the reference pool, we can design evaluations that focus on different aspects of summarization. Also note that the numerator sums over all reference summaries. This effectively gives more weight to matching n-grams occurring in multiple references. Therefore a candidate summary that contains words shared by more references is favored by the ROUGE-N measure. This is again very intuitive and reasonable because we normally prefer a candidate summary that is more similar to consensus among reference summaries.

- 第 1 页，块 b0000-0012，页面框 [0.508, 0.85, 0.908, 0.912]
- 第 2 页，块 b0001-0000，页面框 [0.089, 0.066, 0.489, 0.278]

## 2.1 Multiple References

页码 2 · 排序分 0.62189

Qwen 第 23 名 → PaperRank V2 第 4 名 · 余弦 0.59101 · 残差 +0.03088

This procedure is also applied to computation of ROUGE-L (Section 3), ROUGE-W (Section 4), and ROUGE-S (Section 5). In the implementation, we use a Jackknifing procedure. Given M references, we compute the best score over M sets of M-1 references. The final ROUGE-N score is the average of the M ROUGE-N scores using different M-1 references. The Jackknifing procedure is adopted since we often need to compare system and human performance and the reference summaries are usually the only human summaries available. Using this procedure, we are able to estimate average human performance by averaging M ROUGE-N scores of one reference vs. the rest M-1 references. Although the Jackknifing procedure is not necessary when we just want to compute ROUGE scores using multiple references, it is applied in all ROUGE score computations in the ROUGE evaluation package.

- 第 2 页，块 b0001-0004，页面框 [0.09, 0.479, 0.489, 0.752]

## 3.1 Sentence-Level LCS

页码 3 · 排序分 0.61941

Qwen 第 2 名 → PaperRank V2 第 5 名 · 余弦 0.69357 · 残差 -0.07416

We only consider ROUGE-2, i.e. N=2, for the purpose of explanation. Using S1 as the reference and S2 and S3 as the candidate summary sentences, S2 and S3 would have the same ROUGE-2 score, since they both have one bigram, i.e. “the gunman”. However, S2 and S3 have very different meanings. In the case of ROUGE-L, S2 has a score of $3 / 4 = 0 . 7 5$ and S3 has a score of $2 / 4 = 0 . 5$ , with $\\beta = 1$ . Therefore S2 is better than S3 according to ROUGE-L. This example also illustrated that ROUGE-L can work reliably at sentence level.

- 第 3 页，块 b0002-0005，页面框 [0.089, 0.306, 0.489, 0.471]
