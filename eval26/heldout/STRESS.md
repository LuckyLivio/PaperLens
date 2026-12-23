# Stress test of citation binding in the legacy metric

This test challenges the unchanged `general_eval.metrics.score` lexical
completion proxy with constructed claims. It runs in an isolated local
data directory and never invokes a language model. **These results cannot
be used to estimate a system's error rate.** No label, alias, metric,
threshold or candidate setting was changed in response to this test.

## Protocol

1. Assemble all reference atoms for one question. Give each its own
   cited source block. The complete reference sets must pass the historical
   lexical proxy. This positive control is required for all 96 answerable
   questions.
2. For each physical target cell, find a different annotated cell in
   the same paper, PDF page, table and source block. Require a different
   row or column label and a different numeric observation. Use the first
   eligible record in annotation order. A target contributes at most one
   pair. Of 108 target cells, 95 qualify and 13 lack a suitable counterpart.
3. Replace one atom by a claim identifying the counterpart's table,
   row, column and bounding box. Keep its true printed value and the
   original link. This true statement does not supply the necessary target.
   All other reference claims remain unchanged.
4. Replace the other cell's value token with the original target token.
   In 91 pairs the change is purely numeric. In four pairs the target
   token also carries its printed unit suffix. This statement is false
   at the specified physical location. Preserve the citation and all
   other claims. Compare question completion from the same historical
   proxy before and after this substitution.
5. Separately, leave each target statement intact except for replacing
   its quantity with a neighboring printed number. Use this control for
   all 108 targets. It tests a missing value rather than incorrect binding.

| Constructed input | Complete | Incomplete |
|---|---:|---:|
| All reference atoms, unmodified | 96 | 0 |
| Other cell described truthfully, target absent | 0 | 95 |
| Other cell incorrectly assigned the target value | 93 | 2 |
| Target assigned an adjacent printed number | 0 | 108 |

The paired difference is 93/95, or 97.89 percentage points, between the
two middle rows. The proxy checks for a target and a compatible cited
source. This example shows why these conditions alone are insufficient for
table claims. Cases share source blocks and questions. These deliberate
interventions do not form an independent random sample.

## Reproduction

The scoring-only [paired record file](legacy_stress.jsonl) uses `id` and
zero-based `ref` for the target and `other_id` and `other_ref` for its
counterpart. Join each pair with `locators.jsonl` and the respective
`questions.jsonl` records. The Boolean columns give complete-question
decisions for the two middle rows of the table. The code in
[controls.py](../curate/controls.py) reconstructs both statements. The
manifest pins both the result bytes and the historical scorer. This file
belongs only in the separated audit process.

```powershell
.\.venv-agent\Scripts\python.exe -B -m eval26.curate.audit --pdf
```

The audit checks every paired record and prints only aggregate totals.
Keep the original proxy scores for comparability and report semantic
source checks separately.
