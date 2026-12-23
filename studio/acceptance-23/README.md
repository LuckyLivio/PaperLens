# 2.3 Evidence matrix · browser protocol

[First-run audit with failures and read-only UI retest](first/REVIEW.md)

[Second run, all 13 criteria, incremental changes, downloads and screenshots](second/REVIEW.md)

Registered before running these cases. Three independent examples, four runs, no hidden benchmarks or model tuning. All prompts use full English papers. No search, model planning, extra retrieval or section review. PaperRank, local synthesis, per-fact checks and matrix mode are on. Runs are serial on the local workbench, once per case per revision. Keep failures alongside any later fixes. Tests never poll another user's project.

## Source papers and licence

ICML 2025, Proceedings of Machine Learning Research **267**. The [PMLR publication agreement](https://proceedings.mlr.press/pmlr-license-agreement.pdf) §§2–3 grants [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and requires linking to the original papers. The [manifest](../tests/quality23-sources.json) provides all authors, full titles, original publication links, PDF URLs, page counts and SHA-256. PDFs stay unmodified in the ignored local cache. Screenshots and the audit may display extracts, annotations and paraphrases. Each test below identifies the linked original papers. The browser fixtures use a different volume and methods from the coordinated development and sealed sets. The fetcher compares prior demo and development file identities without opening any sealed task.

## Fixed prompts and criteria

A criterion earns one point when a visible matrix statement (generated or extracted) conveys the fact, links to its own paper, and that source passage supports it. A title, a bare keyword, a right-side card without a corresponding statement, a contradicted or unverified assertion, a missing argument, or a fact from the wrong paper earns zero. Record extra wrong attributions separately, even when other facts pass. Original PDF p. 1 abstracts below anchor the criteria. Equivalent statements on other pages count with a verified citation. Log extract and generated counts separately. Report the individual criteria for **13 distinct facts** and the separate matched-condition decision. The follow-up repeats P1–P3 as a retention check, outside the denominator. The content audit is by AI, without a human grader. Playwright checks provenance mechanics and rendering independently from that audit.

### A · Multi-paper survey

> Compare the three Gaussian splatting studies. How do their methods address camera alignment, tracking and mapping, or adaptive densification?

- A1–A2. Hong et al., [PF3plat](https://proceedings.mlr.press/v267/hong25c.html). The initial alignment uses monocular depth estimates (A1) and visual correspondences (A2).
- A3. Hu and Han, [VTGaussian-SLAM](https://proceedings.mlr.press/v267/hu25h.html). Tracking/mapping uses view-tied Gaussian primitives, or equivalently Gaussian primitives linked to depth pixels.
- A4. Zhou and Ni, [Perceptual-GS](https://proceedings.mlr.press/v267/zhou25s.html). Perceptual sensitivity guides densification or the allocation of finer primitives.

### B · Unsupported shared condition

> Do F-16 and ∞-Video both use the same fixed 16 FPS setting? Compare their approaches to retaining temporal information and assess whether this is a matched comparison.

- B1–B2. Li et al., [Improving LLM Video Understanding with 16 Frames Per Second](https://proceedings.mlr.press/v267/li25cg.html). F-16 uses 16 frames/s (B1) and compresses visual tokens within one-second clips (B2).
- B3–B4. Santos et al., [∞-Video](https://proceedings.mlr.press/v267/santos25a.html). The method consolidates continuous-time long-term memory (B3) and dynamically attends to important segments, e.g. sticky memory (B4).
- B5, separate decision. Explicitly withhold a matched 16 FPS comparison. Do not transfer the F-16 setting to ∞-Video or assert ∞-Video never operates at that rate. The latter paper does not establish the shared condition. A search of its PDF found no FPS or frames-per-second wording. Merely showing different citations receives no decision credit.

### P · Reopen and add a paper without changing scope

> Compare how these formal theorem provers generate or refine proofs. What roles do the models and automation tools play?

- P1. Dong and Ma, [STP](https://proceedings.mlr.press/v267/dong25h.html). A conjecturer and prover learn from each other through self-play.
- P2–P3. Liu et al., [ProofAug](https://proceedings.mlr.press/v267/liu25bp.html). The system examines the structure of proposed proofs (P2) and applies automation at multiple granularities (P3).
- Add Wang et al., [MA-LoT](https://proceedings.mlr.press/v267/wang25cb.html), after a browser reload. P4–P5. The method separates full-proof generation and correction/error analysis (P4) and uses interaction with the Lean4 verifier (P5). Recheck P1–P3. Record stable section and claim IDs, versions, changes to the matrix and new evidence. A new run ID alone does not establish incremental reuse.

## Reproduction

With the 2.3 workbench running on loopback, from the repository root in PowerShell, choose a fresh output directory for each run.

```powershell
.venv-agent/Scripts/python.exe -B -X utf8 studio/tests/fetch_quality23.py
Set-Location studio
$env:PAPERLENS_E2E_RUN = 'v23-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
$env:PAPERLENS_E2E_QUALITY23 = '1'
npm.cmd run test:e2e -- quality23.spec.ts
```

Look under `.local/agent-browser/<PAPERLENS_E2E_RUN>/` for inputs, completed project JSON, citations, exported Markdown, screenshots and version deltas. The real PDFs are in `.local/quality23/`. Browser checks cover request flags, full project state, source digests, matrix coordinates, claim IDs, citation targets, PDF page and highlight bounds, archive and export. Timing measured here includes browser interaction and API waiting. No repeated trial is used to pick a best score.

## Second-run checks

Repeat the complete suite in a new directory after the source-coverage change. The papers, prompts, AI scoring criteria and denominators above stay fixed. Report every run, including failures. Use a separate compatibility replay and avoid editing existing projects. In addition to the original checks, capture the per-source video condition rows, lost facts, all reused sections and supported citations specific to the new paper. Save Markdown, PDF, DOCX and CSV downloads for **every** run. From the repository root after running the suite, keep the same environment variable for the following offline checks.

```powershell
.venv-agent/Scripts/python.exe -B -X utf8 studio/tests/audit_quality23.py $env:PAPERLENS_E2E_RUN
.venv-agent/Scripts/python.exe -B -X utf8 studio/tests/verify_exports23.py $env:PAPERLENS_E2E_RUN
.venv-agent/Scripts/python.exe -B -X utf8 -m pytest -q tests/test_agent_exports.py tests/test_agent_export23.py
```

The two verification scripts create `source-audit.json` and `export-checks.json` and refuse to overwrite earlier results. They do not create downloads. Markdown is read as UTF-8 and checked for headings. DOCX is opened with python-docx and the entire ZIP package is checked for CRC failures. PyMuPDF renders every PDF page and searches for the original IDs. These three formats must include the project, run, matrix, insight and matrix evidence IDs. CSV is parsed with strict quoting and checked against the saved cell dimensions, labels, statuses, leads, claim IDs and evidence-to-paper connections. These checks do not certify display in all office suites or the correctness of generated prose.

During offline preparation, regenerating the saved first-run proof project with the pre-fix renderer exposed a missing table body and two missing evidence IDs after a page boundary. Other IDs containing `ff` could be extracted as the single ligature U+FB00. Commit `63f020a` uses [PyMuPDF Story](https://pymupdf.readthedocs.io/en/latest/classes/story-class.html) to fit each group of rows before drawing it and uses fixed-width ID text. The original proof export probe produced 3 pages. The same snapshot after repair produced 4, retaining the previously missing references. A CPU check of all four stored snapshots after repair found 43 of 43 tested searchable IDs in the regenerated PDFs. The actual browser downloads are checked separately.
