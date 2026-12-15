# MAPK-Twin: data architecture and limitations (v0.2.1)

**Status.** Implemented and tested on a SYNTHETIC fixture and a local mock LFS server only. **No real TCGA data have been
retrieved or processed, and the pipeline has not been validated against real TCGA samples.** Tests demonstrate code
behaviour on constructed inputs; they do not demonstrate biological validity.

## 1. Architecture (unchanged principles from v0.2)
Cohort = the study's sample list (`data_clinical_sample.txt`), never the mutation file. Mutations join by exact barcode.
Gene status is three-state; features are ON/OFF/UNKNOWN; the simulator reports INDETERMINATE when an unknown feature
matters. Four layers stay separate: observed variants -> curated interpretation (`PENDING_EXTERNAL_VERIFICATION`) ->
Boolean features -> simulated pathway outputs (hypothesis-generating, not clinical drug-response prediction).
Flow: `01_download_data` -> `02_build_sample_master` -> `03_extract_annotate_variants` -> `04_build_profiles` -> `05_quality_control`.

## 2. Git LFS endpoint discovery (new in v0.2.1)
v0.2 hardcoded GitHub's LFS endpoint. The inspected DataHub commit (`master` = `d5f07cdb...` on 2026-12-14) instead has
`.lfsconfig` with `lfs.url = https://nsssw8k94d.execute-api.us-east-1.amazonaws.com/` (also `fetchexclude = *`, `locksverify = false`).
Procedure: (1) pin `--ref` to a commit via git smart-HTTP ref discovery on github.com (GitHub API as fallback; the API was
rate-limited from the build IP); (2) read `.lfsconfig` from raw.githubusercontent.com **at that commit**; (3) batch endpoint =
`lfs.url` without trailing slash + `/objects/batch` (explicit `lfs.url` is used as given; only if `.lfsconfig` is absent does it
fall back to `<remote>.git/info/lfs`, labelled `FALLBACK_GIT_REMOTE_DEFAULT` in the manifest); (4) POST the batch request with the
LFS media types; (5) download the returned `href` with the returned headers; (6) verify size and SHA-256 (the oid); resume via Range.
Failures are caught per stage (`raw`, `lfs_batch`, `signed_download`) and written to the manifest; the manifest also stores the commit,
whether the ref was pinned, the configured LFS URL, the batch URL and the `.lfsconfig` hash.
The signed-object host is only known after a successful batch call, so it is reported by `--check-only` when discoverable.

## 3. Network check (new)
`--check-only` performs real HTTPS requests: raw GitHub (255-byte range), `.lfsconfig` discovery, the batch API (using the real
pointer of `data_mutations.txt`; no object download), the signed host (1-byte range request) and optionally the cBioPortal tarball host.
Statuses: `OK`, `DNS_FAILURE`, `CONNECTION_FAILURE`, `HTTP_DENIED`, `HTTP_ERROR`, `LFS_BATCH_FAILURE`, `SIGNED_HOST_FAILURE`,
`NOT_DISCOVERABLE`. Result observed from the build environment: raw GitHub OK; commit pin OK; `.lfsconfig` OK; configured LFS API host
**DNS_FAILURE**; signed host not discoverable; cBioPortal tarball host DNS_FAILURE => "large study files cannot yet be retrieved".

## 4. Files and metadata verified (small files only, read from raw GitHub at `master`, 2026-12-14)
`meta_study.txt` identifies `luad_tcga_pan_can_atlas_2018`. `meta_mutations.txt`: MAF, "whole exome sequencing of 566 ... samples".
`meta_cna.txt` (lowercase; `meta_CNA.txt` is a 404): DISCRETE, stable_id `gistic`, GISTIC values -2..2. `case_lists/cases_sequenced.txt`
(566 ids, description declares 566), `cases_all.txt` (566/566), `cases_cna.txt` (511/511). `meta_gene_panel_matrix.txt` exists;
**`data_gene_panel_matrix.txt` is an LFS pointer and could not be inspected.** These counts are read from the files themselves and
compared to the declared count; the 566 / 511 figures from the review are only a WARN-level reference check, never an invariant.

## 5. Gene-panel and whole-exome coverage decision
v0.2 looked for panel definitions in `<study>/gene_panels/`; they live in `reference_data/gene_panels/` at the repository root (now used).
Because the panel matrix could not be inspected, the decision is made **at run time** (`coverage.py`, recorded in `coverage_decision.json`):
* matrix assigns no mutation panel + metadata says whole-exome -> `WES_SEQUENCED_LIST`: sequenced-list samples are treated as covered for
  all four genes. **This is an assumption about assay design** (exome capture covers the coding exons of these genes), not verified per gene.
* matrix missing + whole-exome metadata -> `WES_METADATA_ONLY` (QC WARN).
* matrix assigns panels -> `PANEL`: gene-level coverage from the definitions; a missing definition, or a gene absent from the panel, stays UNKNOWN (QC FAIL for missing definitions).
* neither established -> `UNDETERMINED`; no sequenced list -> `NO_SEQUENCED_LIST`: everything UNKNOWN (QC FAIL).
A mutation record always yields MUTATED. Presence in the mutation file alone never implies coverage of other genes.

## 6. CNA decision
CNA is optional. `--cna auto` (default) reads CNA only if `data_cna.txt` was retrieved, and then requires `meta_cna.txt` (DISCRETE +
COPY_NUMBER_ALTERATION), a discrete-valued NF1 row and `cases_cna.txt`; `required` fails if anything is missing; `off` never reads it.
The downloader fetches the CNA files as optional unless `--require-cna`. CNA coverage (`cases_cna.txt`, 511 samples on the inspected version)
is separate from mutation coverage (566): a sample off the CNA list is `NOT_PROFILED` for copy number even if mutation-profiled.
Deep deletion is stored as `NF1_CNA_Status` and flagged `NF1_DEEP_DELETION_NOT_MODELLED`; it only sets `NF1_loss` under `--nf1-cna-as-loss`.
Caveat: in `auto` mode a failed optional CNA download means NF1 CNA is silently skipped from the data's point of view; QC reports
`NF1_CNA_STATUS = WARN` and the manifest lists the failure. Use `--require-cna` / `--cna required` to make it a hard error.

## 7. Sample-selection policy (revised)
Eligible: 01 (primary) and 05 (additional new primary). Metastatic (06/07), recurrent (02) and normal samples stay excluded: different biology,
and mixing them would change the meaning of a primary-LUAD cohort. One sample per patient, ranked: **mutation-profiled first**, then type
(01 > 05), then vial, then ID (`--type-first` restores the v0.2 order). Reason: an unprofiled sample can only give UNKNOWN. Consequence to
review: a profiled type-05 tumour can be chosen over an unprofiled type-01 tumour; every such choice has a `selection_reason`, a
`SELECTION:` quality flag on the patient row, and a row in `06_Quality_Control/sample_selection_report.csv` (also lists patients whose
selected sample is not mutation-profiled). If the sequenced list is missing the profiled criterion is skipped and recorded.

## 8. QC corrections
`MUTATION_NEGATIVE_SAMPLES_RETAINED` (v0.2) counted samples whose genes were all "not MUTATED" (so UNKNOWN counted) and always passed. Replaced by:
`SELECTED_SAMPLES_REPRESENTED_EXACTLY_ONCE`, `COHORT_STATUS_BREAKDOWN` (all-four NO_DETECTED_MUTATION; any UNKNOWN; patients with a qualifying mutation),
and `MUTATION_NEGATIVE_PROFILED_RETAINED`, whose expectation is recomputed independently from the sample master, variant table and coverage decision;
FAIL if any such sample is missing or not NO_DETECTED_MUTATION in all four genes, WARN if it cannot be established or none exist.
Also added: declared-vs-parsed case-list counts (FAIL on mismatch), reference counts (WARN only), coverage decision, CNA status, selection report, manifest pin.

## 9. Remaining limitations
* Nothing here was run on real data; real file formats (clinical sample columns, MAF columns, matrix contents) are unconfirmed beyond the small files listed in section 4.
* WES coverage is an assumption; the panel matrix content is unknown.
* All variant rules are `PENDING_EXTERNAL_VERIFICATION` (recalled literature, not checked against OncoKB/CIViC/ClinVar). Contestable choices have policy switches.
* Boolean model unchanged: no feedback/bypass, no RAF paradoxical activation, no BRAF class II/III logic, no EGFR resistance alleles, one EGFR-TKI node, no zygosity.
  Outputs are hypothesis-generating pathway simulations, not clinical drug-response predictions.
* Profiled-first selection changes which tumour represents some patients; its impact on the real cohort is unknown until the report is read.
* The signed-object host behind the LFS batch API is unknown until a batch call succeeds.


## NF1 potential splice/start-loss variants (v0.2.3 policy)

Potential NF1 splice-site and start-loss variants are retained as observed qualifying mutations, so `NF1_Status` remains `MUTATED`. In the conservative primary model, they do not set `NF1_loss=ON`; where no separately supported NF1 loss feature is present, `NF1_loss=UNKNOWN` and `Feature_Unknown_Reasons` records the reason. A separately supported NF1 loss variant takes precedence and keeps `NF1_loss=ON`.

A separate sensitivity output provisionally maps potential NF1 splice/start-loss variants to `NF1_loss=ON`. This is an explicit modelling assumption for sensitivity analysis only. It does not modify the conservative curated mutation table or upgrade evidence status. The `splice_position_class` annotation distinguishes canonical +/-1/2 junction offsets from noncanonical near-splice-region offsets (including +5 to +8); this is a location descriptor, not a splice prediction.
