# PaperLens Agent 2.0

A local workbench for comparing English papers through traceable excerpts. [Chinese guide](README.md) · [Setup](docs/AGENT-SETUP.md) · [Browser walkthrough](studio/README.md) · [Experiments](agent_eval/RESULTS.md)

On the configured Windows workstation, start PowerShell 7 in this directory and run **.\start-agent.ps1**. Open [Research](http://127.0.0.1:8770/research/), [Reader](http://127.0.0.1:8770/) or [Model lab](http://127.0.0.1:8770/#lab). Stop the combined server from another terminal with **.\stop-agent.ps1**. The original standalone reader is available through **.\start.ps1** on port 8765.

Try “Compare dense passage retrieval and late interaction for passage ranking.” Import DPR and ColBERTv2 from the [public input list](studio/tests/sources.json). Select a citation, check its page and highlighted block, then add RAG and inspect the per-section versions. Export Markdown, PDF, DOCX or CSV. Only opt into online search with public queries. Local PDF text stays on this machine. The research view reads embedded text. For OCR use the MinerU reader.

The optional Qwen planner emits validated tool arguments. The default planner and quotation checks are deterministic. LangGraph stores checkpoints in PostgreSQL. Retrieval uses the original trained PaperRank V2-B head with a frozen Qwen encoder. Extractive reports require human judgment for attribution, comparability and scientific validity.

The [QASPER replay](artifacts/agent/qasper.json) reproduced passage MRR 0.54520 to 0.61116 on 1,113 questions with frozen vectors. These numbers measure ranking. The separate paired-abstract study found both target figures in 46/50 tasks versus 45/50 for a fixed graph, with no significant difference. Adaptive retrieval remains opt-in. All 50 incremental updates matched the corresponding full run. The evaluation used zero generative tokens and excluded browser, network and PDF processing. No independent human ratings or matched PaperQA2 measurements are available.

The repositories, credentials, model files, private papers, database and vectors are local. Restore the original training artifacts and pinned model files before using a fresh checkout.
