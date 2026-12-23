# Independent corpus preparation

The curator only uses CPU, public publisher records and original PDFs.
No candidate outputs or development changes are consulted. The root agent
handles all model inference and final scoring independently.

- 2026-12-23 16:02 UTC. Reviewed the prior benchmark, release and browser
  reports, including all 455 records in the compressed 2.5 trial and the
  historical annotation and source checks. Agreed to supply the original
  PDF triplets and to keep all labels out of the inference view.
- Checked PMLR's [publication agreement](https://proceedings.mlr.press/pmlr-license-agreement.html)
  and access to official volume indexes. Stored the inference and
  adjudication field contract in [SCHEMA.md](../heldout/SCHEMA.md).
- 16:08 UTC. Candidate search included PMLR, [ACL](https://aclanthology.org/faq/copyright/)
  and [JOSS](https://joss.theoj.org/about). Additional publisher indexes
  returned 403, so those journals are excluded. Before annotation, the
  2.3 browser bibliography revealed overlap with two candidate papers.
  Removed that whole group plus a related 2.4 browser topic. No inference
  has been performed. Source links now come directly from publisher
  citation metadata, verified against the actual download link.
- 16:10 UTC. All 54 selected papers passed publisher metadata checks.
  The original PDFs contain 955 pages, 166,181,817 bytes in total.
  The text audit found no exact or near-duplicate source across 469
  previous records plus all 1,585 QASPER papers. The maximum fraction
  of sampled 12-word windows shared by any other paper was 0.067197.
- 16:13 UTC. Source-first note compilation passes for the first two
  groups, including 44 source facts and 14 physical table cells.
  Draft files are in `.local/agent26/holdout/{group}.txt`. Each corresponds
  to one group in `sources.GROUPS`, in that order. Inspect via
  `python -B -m eval26.curate.read GROUP abc --indices 1,2`, plus
  `--cells --pages PAGE` for physical word IDs. Compile with
  `annotation.compile_notes(raw, {pid: extract.draft(pid) ...})`.
  Final output must be compiled from originals and pass full separation,
  known-positive and negative citation controls before freezing.
- 16:21 UTC. Eight groups compiled against PDF coordinates, 48 questions
  and 177 reference facts. Separate tags distinguish lookups, within-table
  calculations and cross-table calculations. The independent trial has
  not yet begun. No labels or questions have gone to the product team.
- 16:30 UTC. All 18 groups pass initial compilation. The 108 draft tasks
  have 419 located observations, 106 cell anchors, 28 derived quantities,
  9 pure lookups and 8 multi-table calculations. Next, audit full-paper,
  prompt and source-span separation and validate scoring controls before
  sealing. Experimental systems have not accessed these files.
- 16:47 UTC. A second source and question pass added two explicit table
  observations to resolve an underspecified comparison. Tightened aliases,
  conditions and decision rules. The final annotations cover 421 distinct
  anchors, with 108 cell anchors across 42 tables and 28 extra computed
  quantities. Added full-text absence probes for the 12 scoped refusals.
- 16:51 UTC. Expanded overlap checks across older PDF manifests and browser
  fixtures plus the frozen 2.6 development inputs. Confirmed both historical
  training manifests are subsets of the pinned QASPER archives. The final
  comparison includes 2,035 distinct historical titles and 5,187 prompts.
  Available text and overlap limitations are in the benchmark README.
- 16:55 UTC. The first isolated end-to-end rebuild exposed a duplicate page
  count argument when loading the frozen input metadata. Fixed it before
  sealing and retained a PDF-derived page count check. Also fixed the path
  joining in the offline reader and LF normalization for prior dependencies.
  The source-first controls found a legacy lexical scoring weakness.
  [STRESS.md](../heldout/STRESS.md) and its 95 paired records preserve
  the probe without changes to the scorer.
- 16:57 UTC. Isolated rehearsal passed with regenerated text and coordinates.
  In-memory negative checks rejected an extraneous label, changed paper
  order, incorrect offset, full block ID or page, and altered calculation
  result, precision, unit, operand order or tolerance. Ruff passed for this
  directory. Only the stress-test explanation changed after rehearsal to
  clarify the four cases with an attached unit suffix.
- 16:58 UTC. The final dry run and one-time seal produced matching SHA-256
  `2ced8909df529311026d32c1383836a0301c049f240fe02a3eb2dd69744fb3e1`.
  Offline `prepare`, `prepare --full`, `audit` and `audit --deep` all passed
  against the seal. The complete audit pool contains 10,060 blocks from
  955 text pages. Only the 273 cited and supporting blocks are versioned.
  See [the replay commands](../heldout/README.md#local-replay). No inference,
  scoring of model outputs, training or product tuning took place here.
  The independent curator leaves Git staging and commits to the release lead.
