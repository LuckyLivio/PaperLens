# Preflight log

The model, prompts, scorer, questions and decision policy were frozen in 44be234. See artifacts/agent24/preflight.json. The initial service-recovery scenario had a real 20B decode and resumed at verification. The four responses were literal excerpts, so the assertion requiring a nonverbatim result failed. See artifacts/agent24/recovery-first.json. Keep that test and assertion. A second comparison scenario explicitly requests a synthesis using the same two PDFs.

The first browser operations on independent full PDFs hit the medium reasoning output ceiling and switched to the 2.3 writer. For live projects only, allow one further 20B attempt at low reasoning effort when the model reports a length stop. Discard incomplete output. Charge both requests. Retain the original 2.3 fallback if necessary. Do not give the closed benchmark any such extra attempt.

Before any held-out output existed, the service-only retry changed the hash of research/strong_project.py. The companion seal.json records that change and no other differences. No closed-pool inference calls this service wrapper. The reference, generation, retrieval, verification and audit functions, primary arm and limits are identical. Both digests are retained. No held-out predictions were opened or used in development.
