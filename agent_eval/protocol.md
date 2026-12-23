# Paired evidence benchmark • pre-registration

## Scope and provenance

This is a closed-corpus comparison of **extractive numeric evidence**, not a
general QA accuracy benchmark. Every question supplies two complete English
abstracts from different system papers for the same SemEval task. Each asks for
both reported measurements with the correct attribution. Tracks, datasets or
settings may differ. A correct answer does not imply comparability, a ranking,
or correctness of the original scientific finding. Full papers and their
references are out of scope.

Source material is © Association for Computational Linguistics and credited
authors. [ACL copyright policy](https://aclanthology.org/faq/copyright/) and
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) apply. The proceedings
explicitly identify ACL as publisher. Official XML snapshots are pinned to
[SemEval 2024](https://github.com/acl-org/acl-anthology/blob/61f318d/data/xml/2024.semeval.xml)
and [SemEval 2025](https://github.com/acl-org/acl-anthology/blob/61f318d/data/xml/2025.semeval.xml)
and checked against SHA-256. Each JSONL includes the authors, article link, DOI,
title, license, and plain abstract with XML tags removed. The questions, pair
selection, and offsets are new annotations by an AI coding assistant. Text defects
in the XML are retained. Labels point to uniquely occurring verbatim figures,
with a single space before % normalized. Scores without an explicit percent sign
are retained as printed. No claim of human verification.

Selection was based on reported results in the source abstracts, without
examining any system prediction. Each positive pair is distinct and no paper
recurs among positive examples. Ten positive development questions and 50
positive test questions use disjoint papers. Each fifth positive pair starting
at the first also has an unanswerable variant asking about a missing hardware
or efficiency measurement. This yields 2 development and 10 test negatives.
Their absence is only claimed within the supplied abstracts. They are excluded
from the positive accuracy denominator. No resampling or model selection on
test. This is a small purposive sample with shared question structure and no
claim to represent other tasks. Data scripts do not send generated text to any
service. Publisher page cross-checks are a second rendering of the same source.

## Conditions

Use the same two document inputs and question, no network or external LLM,
zero generative tokens, at most two retrieval rounds (first top 2 per document,
up to 4 per document on expansion). Keep all failures. Use the same fixed
local model revisions wherever applicable. Compare the original single-paper
PaperRank ranking applied once per paper, a one-step BM25 extractive RAG
control, the fixed agent flow, the full flow, and removal of PaperRank,
adaptive retrieval or verification individually. The one-step control changes
both retrieval and workflow, so it cannot isolate an agent effect. Report the
stronger matched ablations for that purpose. Do not include a generative PaperQA2
score under a different token budget.

Use one serial process. Rotate method order by case index to spread shared
cache costs. Measure first vs repeated call for the same full development
example in a fresh process/cache, never as additional holdout runs. Record
elapsed wall-clock around the engine including retrieval, analysis, writing
and verification as applicable. This excludes external search, document
ingestion, database I/O outside the engine and browser transport. Expose
budget counters exactly as returned and distinguish generated tokens from
embedding computation. Per-task logs preserve outputs, linked input IDs and
error state. All displayed rates must derive from these logs.

For incremental evaluation, use each positive question, start with paper A
alone, add B and supply the initial result as previous state. Compare against
the full A+B run from the same experiment. Alternate whether full or incremental
comes first. Count only the update cost in the incremental comparison and also
record the initialization cost. Check claim texts, statuses, citation mapping,
lost reference slots, engine-reported regenerated sections, runtime, tokens
and retries. No reuse of previous answers across questions.

## Endpoints and stopping

* Primary is paired task completion. Both exact reference numbers with their
  original units must occur in reported claims linked to authentic evidence
  from the corresponding paper. The score is coverage of the requested facts,
  not a semantic assessment of all surrounding prose. Extra numbers in a
  source sentence are permitted. Also report reference-slot recall across
  the 100 positive test slots.
* Independently check each asserted claim against the referenced text and
  the supplied abstract using normalized verbatim containment. Count unresolved
  links against precision. Report micro-averaged support per citation, citation
  coverage per asserted claim, and precision on the requested evidence,
  separately from the system's verification labels. Empty denominators yield
  null. An explicit conflict or insufficiency is not an asserted answer.
  The extractive copy check cannot validate arbitrary paraphrases or entailment.
* Refusal requires a successful run with no affirmative claim on an absent
  measurement. Also count false refusal on answerable pairs. Errors are
  failures, never successful refusals.
* Test once after at least one development run and freezing the implementation,
  inputs, parameters and model identity. Report every condition even if weaker.
  No further tuning from test. Compare paired successes/losses with the fixed
  control and exact two-sided sign test. A benefit is exploratory unless
  completion improves with p < 0.05 against fixed and support does not decline.
  Descriptive ablations do not justify a new default. No extrapolation to PDFs,
  generated summaries, real-world generality or human accuracy.
