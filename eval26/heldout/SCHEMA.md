# 2.6 closed-corpus evaluation interface

## Inference

Read only `prompts.jsonl` and the three original PDFs per record from
`.local/agent26/holdout/{paper_id}.pdf`. Each UTF-8 JSON line has exactly
`id`, `topic` and `paper_ids`. The last field is a list of three distinct
strings, in the same order for every question in a paper group. Use the same
three files, filenames and order in each arm. Pass only `topic` as the
research question. IDs are for bookkeeping. Do not use question order,
paper order, file names or annotations as hints. Persist the mapping from
the native product's content IDs to the source IDs using the PDF SHA-256.
Use a fresh project per question and arm or demonstrate equivalent isolation.

`inputs.jsonl` is the download and integrity index. Its fields are `id`,
`title`, `authors`, `year`, `publication`, `doi`, `url`, `pdf_url`, `license`,
`sha256`, `pages` and `abstract`. The last field is intentionally empty.
The system must extract its own text from the actual PDFs.

## Scoring only

`papers.jsonl` adds only the reference and context `blocks` to these
metadata. Each block retains `kind`, `page`, `text` and `part` plus
`source_block`, its index in the complete local audit transcript
`.local/agent26/holdout/full_papers.jsonl`. For an exhaustive source
check use this transcript or the PDFs. Using the compact index for
inference leaks evidence and using it to reject all out-of-index sources
would penalize valid alternative citations.

`questions.jsonl` repeats the three prompt fields and adds `cluster` (the
sampling unit), `domain`, `kind` (one of `survey`, `comparison`, `fact`,
`numeric`, `conflict`, `unanswerable`), `skills` (overlapping tags),
`rubric` (list of strings), `refs` and `calculations` (both lists).
Use `table` for questions with a physical cell reference, `multihop`
for linked reasoning steps and `condition` for explicit alignment of
experimental settings. A `single` task has support in one paper while
still receiving the full triplet. A `cross_table` task uses at least
two distinct (paper, table) pairs. A `lookup` task requires reading
values directly from a table without arithmetic or premise correction.

- Every reference contains `paper_id`, `page`, `kind`, `quote` (verbatim
  normalized PDF span), `answer` (a literal source anchor inside the quote),
  `aliases` (predeclared equivalent strings) and `atom` (the necessary fact,
  including scope). A table cell can require its caption and headers as well.
  Score one hit at most per reference. Do not credit an alias from the wrong
  paper, unsupported interpretation, or mismatched setting.
- `locators.jsonl` has one row per `(id, ref)`, with zero-based reference and
  block indices, one-based `page` and `pdf_page`, `paper_id`, `part`,
  half-open block character offsets `start`, `end`, `quote_start`, `quote_end`,
  and `quote_sha256` of the UTF-8 normalized span. Character offsets count
  Unicode code points. `block` indexes the compact paper.
  `source_block` indexes the full transcription. Where present, the parallel
  lists `context_blocks` and `source_context_blocks` include the central block
  and supporting context. All indices apply within one paper.
- `source_boxes` encloses the raw PDF text blocks contributing to the quote.
  A box covers `[x0,y0,x1,y1]` in PDF points from the top left, rounded
  to three decimal places. It can be larger than the cited span. For
  compatibility, even table references use `kind="text"` and `part="pdf"`.
  A table locator includes integer `table`, string `row` and `column`,
  context with caption, zero-based `word_indices` in that PDF page's
  unsorted PyMuPDF `get_text("words")` array and `table_words_xy` triples
  `[text,x0,y0]`. The first three entries locate the row label, value and
  column label, followed by extra disambiguators as needed. `cell_bbox`
  encloses the printed value token, which can include uncertainty or
  superscripts. These fields must never enter retrieval or generation.
- A `conflict` task needs an explicit, supported correction. A task marked
  `unanswerable` has no reference facts and no calculations. It requires a
  scoped, explicit refusal to infer an unavailable measurement or comparison.
  Empty output, a parser failure, a rejected draft or an error alone fails.
  Its `absence_check` records a missing `phrase`, a case-specific `note`
  and supplementary `terms`. Mode `none` requires those terms to be absent
  in all three transcripts. Mode `disjoint` requires each term to occur
  and no two to appear together in a paper. The negative probes supplement
  reading the papers. They cannot establish semantic absence by themselves.
- Semantic review must also check all constraints in the rubric, evidence
  sufficiency and any extra claims. Keep the legacy lexical proxy separate.
  A term match alone cannot establish the requested relation or inference.

## Calculations

All `numeric` questions require at least one computed result. All other
questions have an empty `calculations` list. Each object in this list has
these fields.

| Field | Contract |
|---|---|
| `op` | `subtract`, `add`, `mean`, `divide`, `multiply`, `relative_change` or `percentage` |
| `refs` | Ordered zero-based indices in the question's reference list |
| `operands` | Decimal strings in the same order, on the scale printed in the source. A percentage sign is stripped without dividing by 100 |
| `result` | Signed decimal string in the requested unit, rounded with Decimal ROUND_HALF_UP |
| `precision` | Requested number of digits after the decimal point, an integer |
| `atol` | Decimal string giving absolute tolerance in the result unit, half one unit in the last requested place |
| `unit` | Canonical result unit. The empty string denotes a dimensionless score in the table's displayed scale |
| `unit_aliases` | Additional accepted unit strings, no conversion between percentage points and percent |
| `condition` | Natural-language explanation of the required setting and interpretation, for semantic review |

Subtraction is first minus second. Division is first divided by second.
Relative change is 100 times (first minus second) divided by second.
Percentage is 100 times first divided by second. Mean is the arithmetic
mean of the referenced observations. All other operations have two inputs.
Keep the sign and condition. A ratio uses the factor unit `x` with aliases
`×`, `times` and `fold`. The other units in this release are `s`, `dB`,
`%`, `percentage points`, `points`, `items`, `entities` and the empty
string. The explicit aliases for percentage points include `pp` and `p.p.`.
Both source operands and computed results are required. Derived results do
not inflate the reference-fact count. The legacy score has no calculation
gate, so also report strict completion with that gate.

Check signed decimal tokens with optional leading plus, Unicode minus,
space before a percent sign, and equivalent trailing zeros. Require an
explicit compatible unit when one is specified. Require the rounded value,
or a more precise value within tolerance of the unrounded recomputation.
Do not credit a reversed operation, source value masquerading as the result,
unit substitution, unmatched row, or the right number cited to a different
paper. A derived statement must trace to all its operands, directly or via
clearly linked premises. Include missing-link, wrong-paper and wrong-cell
controls when validating the scoring interface. Preserve both arms' raw
outputs even when that interface disagrees with the semantic assessment.
