# PaperLens 4.0 accuracy experiments

The local research workbench accepts one or more English PDFs. Ask in English or Chinese, inspect the cited passages and review the evidence matrix for missing items. With the 2.6 local reader enabled, new projects default to 40D. Existing projects retain their saved settings.

[Local walkthrough](docs/agent40-demo.md) · [Methods](docs/agent40-methods.md) · [Evaluation and limitations](docs/agent40-evaluation.md) · [Experiment log](AGENT40_PROGRESS.md). These pages are in Chinese.

## 2.5 and earlier releases

A local workbench for comparing English papers with traceable model summaries, excerpts and matched measurements. [Chinese guide](README.md) · [Setup](docs/AGENT-SETUP.md) · [Browser walkthrough](studio/README.md) · [2.1 evaluation](artifacts/agent21/test/report.md) · [2.0 experiments](agent_eval/RESULTS.md)

On the configured Windows workstation, double-click **start-agent.cmd** or run **.\start-agent.ps1** with PowerShell 7. Open [Research](http://127.0.0.1:8770/research/), [Reader](http://127.0.0.1:8770/) or [Model lab](http://127.0.0.1:8770/#lab). Stop the combined server from another terminal with **.\stop-agent.ps1**. The original standalone reader is available through **.\start.ps1** on port 8765.

On the configured GPU workstation, double-click [start-strong.cmd](start-strong.cmd) to select local **gpt-oss-20b MXFP4** for new projects. On a new machine follow [setup](docs/AGENT-SETUP.md) first, then run `.\scripts\strong.ps1 -Install` from PowerShell 7. Only final answers, source links and usage counts are exposed. Check the actual writer, elapsed time and fallback notices on each run. The standard launcher keeps the original matrix default. Compare source passages before using generated statements.

**2.5 results and limitations.** Joint reading with per-claim review is the enhanced default. The study compared six local generation strategies with a paired verification control. Under the original automatic criteria, 2.4 and 2.5 completed 14 and 16 of 65 tasks (paired p=0.6875). Mean time with a resident generator fell from 14.83 to 5.84 seconds. Both completed only one of 14 comparisons and none of nine numeric questions. Masked AI review found 5/27 complete for both. Covered targets increased from 21 to 41 of 81, while full citation support fell from 31/35 to 53/75 statements. All three additional live browser cases were incomplete. Inspect original evidence before relying on any conclusion.

[2.5 protocol](eval25/PROTOCOL.md) · [Frozen choice](eval25/CHOICE.md) · [Reproduction](eval25/REPLAY.md) · [Results and failures](eval25/RESULTS.md) · [Raw data](artifacts/agent25/heldout.jsonl.gz) · [Browser review](studio/acceptance-25/first/REVIEW.md)

### 2.4 baseline

[Runtime and GPU setup](docs/AGENT24.md) · [Development checks](eval24/DEVELOPMENT.md) · [Protocol](eval24/PROTOCOL.md) · [Corpus](eval24/heldout/README.md) · [Sealed comparison](eval24/RESULTS.md) · [Browser checks](studio/acceptance-24/README.md)

On 54 fresh questions over 33 papers, automated completion rose from 7/54 with 2.3 to 23/54 with enhanced reading. Numeric tasks rose from 1/9 to 7/9. Surveys stayed at 1/12. In a masked AI review of 18 paired questions, semantic completion rose from 2 to 7 (two-sided p=0.0625). No human adjudication was performed. Context, model and budget changed together. [All 324 outputs](artifacts/agent24/heldout.jsonl.gz) · [Paired outcomes](artifacts/agent24/report/overview.png) · [Semantic audit](artifacts/agent24/semantic.json)

## Historical comparisons and other workflows

**2.3 opens new projects with a source-by-dimension evidence matrix.** Check the main comparison and supporting claims, click through to the original page, and inspect empty cells. Add a PDF and run the project again to see reused facts and revised cells. Turn off the matrix to use 2.2. Older projects retain their workflow.

In the [sealed 38-paper comparison](eval23/RESULTS.md), automated task completion was 12/60 for 2.3 and 9/60 for 2.2 (paired p=0.453). Both missed all 12 complete surveys under the original anchor-based scorer. A [masked AI review](artifacts/agent23/semantic-audit.json) found 46/62 supported and responsive statements versus 24/47 on 13 tasks. Generated-only cited recall dropped from 30.13% to 27.08%. These results require independent human validation. Use the workbench to inspect sources and revise draft findings.

[Technical guide](docs/AGENT23.md) · [Development diagnostics](eval23/DEVELOPMENT.md) · [Corpus and attribution](eval23/heldout/README.md) · [Browser acceptance](studio/acceptance-23/README.md) · [All 240 outputs](artifacts/agent23/heldout.jsonl.gz)

The [three browser cases](studio/acceptance-23/README.md) exercised uploads, [matrix navigation](studio/acceptance-23/second/added-matrix.png), source highlighting, incremental updates and exports. All 17 checked references were located, including three reused items. Only 3 of 13 preregistered facts were fully answered. The incremental example kept one additional excerpt compared with a clean run.

New projects select evidence per question facet and paper. Local writing uses short, source-specific premises. A failed paraphrase can fall back to a labeled quotation. Follow the evidence links to review attribution and experimental conditions. The original multi-aspect review is available separately. See the [2.2 method and reproduction guide](docs/AGENT22.md), [development and model comparison](eval22/DEVELOPMENT.md), [independent cohort](eval22/heldout/README.md) and [browser checks](studio/acceptance-22/README.md).

For a new topic, enable local planning for Chinese queries. The local Qwen3-1.7B writer produces English summaries. Inspect each claim against its sources and distinguish text matching, PDF coordinates and semantic checks. A separate English DeBERTa model and deterministic guards can still miss incorrect attribution. The optional aspect review adds a small number of comparisons and per-source claims. Editing a summary triggers another check with its citations held fixed. See the [three-paper walkthrough](studio/README.md).

To retry the extractive workflow, turn off synthesis. Try “Compare dense passage retrieval and late interaction for passage ranking.” Import DPR and ColBERTv2 from the [public input list](studio/tests/sources.json). Select a citation, check its page and highlighted block, then add RAG and inspect the per-section versions. Export Markdown, PDF, DOCX or CSV. Only opt into online search with public queries. Local PDF text stays on this machine. The research view reads embedded text. For OCR, parse a document in the MinerU reader and import its cached result in Research.

The optional Qwen planner emits validated tool arguments. The default planner and quotation checks are deterministic. LangGraph stores checkpoints in PostgreSQL. Retrieval uses the original trained PaperRank V2-B head with a frozen Qwen encoder. Extractive reports require human judgment for attribution, comparability and scientific validity.

In the [sealed 2.2 comparison](eval22/RESULTS.md), each system retrieved from all 48 papers. The default workflow completed 12 of 73 tasks under automated criteria, compared with 7 for 2.1, 10 for single-pass RAG and 11 with an additional retrieval round. The change in completion is inconclusive (paired p=0.267). Generated-only evidence-linked target recall rose from 16.40% to 32.54%. None of the 16 survey tasks met all requirements. A [masked AI audit](eval22/MASKED_REVIEW.md) found complete support for 53/60 statements from the default workflow and 82/85 from the more extractive 2.1. Human verification remains necessary.

On the [2.1 fixed pool](general_eval/DATASET.md) of 45 publications, the full workflow met automated completion criteria on 12/60 tasks. The fixed graph and single-pass RAG met 11/60 each. The full workflow's supported model output covered only 12.33% of required evidence-linked facts on average. Adding extracts brought coverage to 43.17%. Adaptive retrieval remains optional. Ten paired incremental updates matched full reconstruction and used 17.79% fewer total tokens. A [five-question ScholarQA-CS pilot](general_eval/PILOT.md) met 1/22 rubric items with verified model claims and 6/22 including excerpts. No human or official grading was performed.

In version 2.0, the [QASPER replay](artifacts/agent/qasper.json) reproduced passage MRR 0.54520 to 0.61116 on 1,113 questions with frozen vectors. These numbers measure ranking. The separate paired-abstract study found both target figures in 46/50 tasks versus 45/50 for a fixed graph, with no significant difference. Adaptive retrieval remains opt-in. All 50 incremental updates matched the corresponding full run. The evaluation used zero generative tokens and excluded browser, network and PDF processing. No independent human ratings or matched PaperQA2 measurements are available.

The repositories, credentials, model files, private papers, database and vectors are local. Restore the original training artifacts and pinned model files before using a fresh checkout.
