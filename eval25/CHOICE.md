# Locked decision for 2.5

The 65-question dataset and its labels were sealed in 2391565, before any comparative held-out model execution. No held-out output or historical label was used to select the method. See [the dev data](dev/README.md), [development results](../artifacts/agent25/development.csv) and [trial protocol](PROTOCOL.md). External baselines run under other evidence or model budgets would be incomparable.

## Choice based solely on the 12 fresh development questions

Deploy joint low-effort reading with atomic review and supplemental independent checks. Under legacy scoring the baseline completed 1/12 with 6/37 grounded facts, core 1/12 with 12/37, or 11/37 counting published statements only. The core dev run spent 94,276 total tokens against v24's 103,258. Both passed only the abstention. Citation precision among published links was 9/23 vs 5/10. The incomplete answers and the precision risk are real. This is a choice about coverage and cost under a tie on the primary task, not evidence for superiority.

Grouped document collection gave 9/37 published targets, blanket gap filling 4, contextual repair 5 on expanded cards and 9 on compact cards. The first index parser rejected nearly every excerpt. Its expanded variant nonetheless happened to complete 2/12, including one comparison. That result does not test functioning indices. After validating echoed page/catalog headers, the two indexed candidates published 7 and 5 targets and completed 1/12 each. Drop the expensive index from the default and compare it as an experiment. Include the expanded no-index control explicitly because of that development discrepancy. No post-unsealing model selection. Do not combine the development runs with fresh test outcomes.

## One paired run

Primary comparison **core vs v24**. The deployed default on the 20B launcher is core. The tested production code paths share the same reader, tokenizer and verifier. Experimental variants are accessible by explicit choice. Use the published-only results as a required companion to legacy scoring. Historical evaluation counts a rejected assertion as counterevidence for some false-premise tasks, and can count a series of failed assertions as abstention without an explicit gap. The supplementary audit requires a genuine gap for a refusal. Both results must remain visible.

- `v24` reproduces the 2.4 formal focus configuration. Medium drafting and low review with up to 2,560 output tokens each, vanilla 2.4 validation. No deployment-only 6,144 limit or retry.
- `rag` is the original direct prompt on the same compact context with a single 5,120 cap, legacy NLI and no editor.
- `core` is joint low-effort reading on those compact cards, explicit gap handling, bounded editor and scoped validation. 2,550 initial output cap. Up to 16 draft facts. The editor receives the remaining allowance, not a separate budget.
- `anchor` uses a 1,250-token literal index before a 2,440-token synthesis, then a separate reviewer. Original compact cards. This strategy is allowed to proceed if the index is empty or fails validation. An index is an intermediate text locator, not a published assertion.
- `pages` is the same as anchor with the source-weighted expansion and row projection. Text-only benchmarking does not exercise live structured table cells.
- `solo-pages` removes only index generation and its pointers, keeping the joint synthesis prompt, source selection of `pages` and 2,440 cap. It still reviews.
- `old-check` uses exactly the primary generation and its recorded review votes once. Only validation is replaced by 2.4. Its duplicated inference cost must not be added to actual GPU spend.

Same 34-paper corpus, no internet search during the experiment. Same PaperRank and ordered seed shortlist. Final cards may differ due to expansion and template length. Measure what was delivered, maximum 48 intact cards. Same 16,384 context, 32,768 aggregate, 5,120 total output including reasoning and calls capped at five. Use temperature zero, seed 240, MXFP4 with Q8 KV, same locked server. Rotation is by question. Record calls, completion reasons and per-question device samples. Include cache setup in charged records. No second attempt at incomplete outputs. Use all 65, including failures, for each comparison, with fixed denominators. Report full scores before examining individual failures. Re-running the scorer is allowed, redoing inference for unsatisfactory answers is not.

The masked audit and disjointness limitations are specified in [the protocol](PROTOCOL.md) and [data manifest](heldout/README.md). This is a study of reading in a known pool of papers. It cannot estimate end-to-end web discovery quality, performance on scanned PDFs, or human-level reliability.
