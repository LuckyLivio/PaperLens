# Reproduction on the configured Windows workstation

Use the original dedicated Python 3.12 environment, pinned runtime and cache from [2.4](../docs/AGENT24.md). No training or new weights are needed. Stop other heavy PaperLens operations. Keep the database running for live and recovery checks. Never run the formal GPU comparison on top of completed records.

## Read-only checks

```powershell
$py = '.\.venv-agent\Scripts\python.exe'
& $py -B -m eval25.eol
& $py -B -m eval25.seal check
& $py -B -m eval25.heldout.audit
& $py -B -m eval25.heldout.verify_oracle
& $py -B -m eval25.verify
& $py -B -m eval24.verify
```

The repository checks byte-level hashes for archived studies. On a fresh checkout Git may have normalized the line endings of six source or protocol files. If the first command reports only EOL differences, `& $py -B -m eval25.eol --apply` restores the exact recorded endings locally, after matching the entire file against the original SHA-256. It refuses any other content change. This is unnecessary on the original machine. The read-only verifier runs scoring and visualization in a temporary directory, compares the archived reports and re-aggregates the original masked decisions. It does not invoke a model.

## Test suite

```powershell
.\scripts\test-agent25.ps1 -Live -Legacy -Recovery -Archive
```

Recovery uses separate temporary PostgreSQL tables on the same local cluster, a private port and the existing public 2.4 survey fixture as a control. Recovery does not evaluate new questions. The server is stopped after the writing checkpoint. Restart must preserve thread identity, token counts and drafts, and must not repeat retrieval or generation. See [browser acceptance](../studio/acceptance-25/README.md) for the separate PDF tests.

## Development and formal inference

The writer is append-only until the compressed archive exists. Use a separate clean project checkout for a fresh run with a new empty `.local/agent25` and an `artifacts/agent25` directory containing only the sealed experiment descriptor. Keep the original artifacts. Use the pinned model files and tokenizer with the offline settings in [the evaluation script](../scripts/evaluate25.ps1). Leave all older seals and experimental inputs in place.

```powershell
& $py -B -m eval25.trial dev retrieve
& $py -B -m eval25.allocation
& $py -B -m eval25.trial dev writer --tag diagnostic --arms v24 rag core
& $py -B -m eval25.trial dev screen --tag diagnostic
& $py -B -m eval25.report dev --tag diagnostic --development-primary core
& $py -B -m eval25.calibrate --tag local --editor
.\scripts\evaluate25.ps1
```

The snapshots in development reports belong to different program revisions. Replaying final code on development inputs is a new diagnostic. It cannot reproduce superseded bugs such as ignoring echoed headers. The formal study uses only final sealed software. `-Resume` accepts a valid partial prefix after an infrastructure interruption. A length cap, bad answer or missing evidence is an outcome and must never trigger re-sampling. The final script prepares anonymous audit inputs, it cannot recreate independent judgments. Use `eval25.audit score` only after supplying the separately recorded decisions in the exact case order and verifying their correspondence. Costs and speed can vary with machine load. Text generation may also differ across runtime or driver revisions.
