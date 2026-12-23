# PaperLens 2.6 independent English test set

This benchmark measures answers to research questions about a selected
set of three real papers. Each arm receives the same three original PDFs
in the same order. A topic group contributes six questions and is the unit
for clustered resampling. Run each question in isolation to prevent leakage
through prior answers. Use this set for a frozen comparison only.

## Boundary between inference and scoring

The inference view consists of the PDF files, [input integrity index](inputs.jsonl)
and [unlabeled prompts](prompts.jsonl). Follow [the interface](SCHEMA.md).
Only the question text and user-selected documents go to the product.
Keep the scoring records, compact blocks, source coordinates, annotation
notes and independent text transcript outside the inference process. The
compact blocks intentionally identify which passages matter.

The [manifest](manifest.json) pins the release files, preparation code,
controls, source inventory, transcription and aggregate counts. Raw PDF
hashes are in the input index. The manifest's `external_sha256` uses LF
for historical and development text dependencies so earlier CRLF checkouts
can be compared with Git. Release artifacts, PDFs and scripts use their
exact bytes. See the [bibliography](SOURCES.md) and [license notices](NOTICES.md).

## Composition

An independent AI curator selected articles, wrote and rechecked the
English questions against the source pages, and recorded explicit scoring
requirements. These are AI annotations with programmatic checks. They have
not undergone human expert adjudication. No system predictions, candidate
settings or development results informed this selection. Before annotation,
groups overlapping earlier browser studies were dropped. Selection favored
English papers with a usable text layer, complementary studies, distinct
conditions and unambiguous published evidence. No question was selected
or rejected based on an evaluated system's success.

The 54 papers span 18 groups and 955 PDF pages. They include 29 PMLR
papers, 16 ACL papers and nine JOSS articles. Publication years range from
2018 through 2026, with 47 of 54 published in 2025. The scientific computing,
ML and NLP emphasis and selection for text accessibility limit inference
about other fields, scanned papers and multilingual QA.

| Primary category | Questions | Required source facts |
|---|---:|---:|
| Single or focused factual retrieval | 21 | 82 |
| Multi-paper comparison | 21 | 99 |
| Three-paper synthesis | 18 | 108 |
| Table-based calculation | 18 | 66 |
| False premise and supported correction | 18 | 66 |
| Insufficient evidence | 12 | 0 |
| **Total** | **108** | **421** |

Each of the 96 answerable tasks has three to eight source targets. The
421 targets are distinct source positions in 222 central blocks. Claims
can share a sentence, group or table and should not be treated as
independent trials. The 12 abstention tasks do not increase the denominator
of reference-fact recall. Six test unavailable settings and six use
conditions split across papers. Both require a scoped explanation of the
missing observation. The lexical probes in the notes provide a reproducible
absence check with the limitations described in the schema.

Skill labels overlap. There are 53 tasks supported by one paper, 70 with
explicit conditions, 44 requiring linked reasoning steps including all
21 comparisons, 32 using tables, nine pure table lookups and 12 using
multiple tables. The 108 selected cells come from 42 tables. Of the 18
calculation tasks, eight span tables and four span papers. The 28 computed
results comprise 19 differences, two sums, two ratios, two percentage
shares, two relative changes and one mean. They are additional completion
requirements, separate from the 421 cited source facts. This distribution
does not test every operation the product might support.

## Separation checks

The [separation audit](../curate/separation.py) checks available IDs, titles,
DOIs, source URLs, PDF hashes, prompts and text. It reads prior retrieval
benchmarks, agent and general evaluations, public browser fixtures, releases
through 2.5 and the 2.6 development input fields. It checks 522 prior
records before union with QASPER. Of those, 386 have an abstract or blocks.
The other records contribute metadata only. The two historical PaperRank
manifests cover 220 and 1,447 paper IDs respectively, all within the 1,585
QASPER papers checked against pinned archives. These counts overlap.

The deep run compares held-out entries with each other and with 2,035
distinct older titles and 5,187 distinct older questions. It rejects
normalized duplicates. Similarity uses sets of lowercase alphanumeric
word tokens or consecutive word triples after Unicode NFKC normalization.

| Check | Reject at or above | Observed maximum |
|---|---:|---:|
| Title word Jaccard | 0.78 | 0.46667 |
| Title trigram Jaccard | 0.70 | 0.30000 |
| Prompt word Jaccard | 0.72 | 0.41667 |
| Prompt trigram Jaccard | 0.55 | 0.10000 |
| Fraction of sampled 12-word PDF spans shared with another source | 0.25 | 0.067197 |
| Fraction of a reference quote's 12-word spans shared with another source | 0.25 | 0.004695 |

The PDF-level check samples every eighth window from each test paper.
For quotes it checks every window. The comparison side always uses every
available window. Four quotes shared a generic table heading. None crossed
the threshold. This does not exclude semantic paraphrases, overlap outside
available historical text or inclusion in pretrained models' training data.

## Integrity controls

The audit recompiles the source-first notes against normalized PDF text and
physical word positions. It checks target uniqueness, quote hashes, source
pages, disambiguation of repeated printed values, table captions, headers,
row anchors, quantity signs and units. A separate rational implementation
recomputes the 28 decimal targets and rounding. The signed operations must
be distinguishable from reversed operands and input values.

Reference-only controls exercise the historical lexical metric. They
require all 96 complete reference sets to pass. Removing one fact, dropping
its citation, or citing a different paper must break completion in each
of 421 cases per intervention. The 12 refusal controls test explicit
insufficiency against empty output. The PDF audit separately substitutes a
neighboring printed number in each of 108 cell claims, preserving the
surrounding sentence and citation. All these changes break completion.

**The lexical metric accepted 93 of 95 deliberately misbound values.**
See the [separate scoring stress test](STRESS.md) for the paired records.
For 95 of the 108 cells a different selected value shares the same source
block. In each case the control cites that block and names the other
cell's row, column and PDF box. Giving the other cell's real value fails
completion in all 95 cases because the target is missing. Substituting
the target value at that wrong location produces a false statement and
often passes. These are constructed controls with no model outputs.
Check row and column binding, inference validity, factual precision and
full citation support separately against the original page and rubric.

## Local replay

From the repository root, the preparation commands need only CPU. The
frozen build used Python 3.12.10, PyMuPDF 1.26.3 and beautifulsoup4 4.15.0.
The first command checks an existing cache offline. The second can restore
missing original publisher PDFs and creates an independent transcript for
source review. It refuses changed files. The transcript and original PDFs
remain in `.local/agent26/holdout/` outside Git.

```powershell
.\.venv-agent\Scripts\python.exe -B -m eval26.curate.prepare
.\.venv-agent\Scripts\python.exe -B -m eval26.curate.prepare --fetch --full
```

Run the following in a separate audit process. The first checks the
versioned artifacts, comparison fields and legacy controls. The second
also re-extracts the original PDFs and rebuilds the compact artifacts
from the frozen `annotations.txt`. The third adds full QASPER separation.
With `--fetch`, missing pinned publisher PDFs may be retrieved. A deep check
requires both existing QASPER v0.3 archives, `qasper-train-dev-v0.3.tgz`
and `qasper-test-and-evaluator-v0.3.tgz`, in `artifacts/eval23/cache/`.
Both archives and their JSON members are checked against
[the source pins](../../artifacts/qasper_source.json).

```powershell
.\.venv-agent\Scripts\python.exe -B -m eval26.curate.audit
.\.venv-agent\Scripts\python.exe -B -m eval26.curate.audit --pdf
.\.venv-agent\Scripts\python.exe -B -m eval26.curate.audit --deep
```

The audit prints aggregate counts and the manifest hash. The one-time
release command refuses to modify a frozen benchmark. If a source or
reference problem emerges after evaluation, preserve the original score
and disclose the issue in a separately versioned review.
