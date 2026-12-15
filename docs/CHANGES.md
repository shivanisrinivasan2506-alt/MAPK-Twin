# Change log

## v0.2.2 -- WXS whole-exome handling
- `WXS`/`WES` in `data_gene_panel_matrix.txt` are whole-exome designations, not panel IDs: `samples.mutation_panel_map`/`panels_in_matrix` exclude them, `download_gene_panels` skips them, so `reference_data/gene_panels/WXS.txt` is never requested (previously HTTP 404). `scripts/01_download_data.py` reports WXS counts and whether `meta_mutations` confirms WES.
- `coverage.py`: all-WXS + WES metadata -> `WES_SEQUENCED_LIST`; decision records WXS counts, WXS-vs-sequenced-list match, `coverage_basis=assay_level_whole_exome_assumption`, `per_gene_depth_verified=false`. Targeted-panel studies unchanged (real panel IDs still fetched; missing definition -> UNKNOWN). WXS without WES metadata stays UNDETERMINED.
- CNA coverage remains separate (`cases_cna.txt`); missing CNA is never read as NF1 loss.
- Tests: `tests/test_wxs_coverage.py` (+1 in `test_download.py`). Suite: 239 passed (synthetic inputs only).
- NOT done in this release: processing of the real TCGA LUAD files (not available where this change was made).

## v0.2.1 (this release) -- fixes from independent review
**Downloader (`download.py`, `scripts/01_download_data.py`)**
- LFS endpoint discovered from `.lfsconfig` at the pinned commit (`lfs.url` + `/objects/batch`); standard GitHub LFS is only a labelled fallback when `.lfsconfig` is absent.
- Commit pinning via git smart-HTTP ref advertisement (API fallback); all requests use the same SHA; unpinned refs are warned and flagged.
- LFS batch HTTP/format errors are caught (`LfsBatchError`), signed-download errors typed; manifest rows gain `stage` and `lfs_batch_url`; manifest JSON records commit, pin flag, LFS endpoint and `.lfsconfig` hash.
- Signed URLs used as given with the headers returned by the batch API; SHA-256/size verification and resumable downloads kept.
- `--check-only` now performs real HTTPS checks (raw, `.lfsconfig`, batch API, signed host 1-byte probe, optional tarball host) with distinct failure kinds and the discovered hosts; DNS-only `check_access` removed.
- `DEFAULT_FILES` -> `default_files(require_cna)`: `meta_cna.txt` (lowercase, verified), `meta_mutations.txt`, `data_gene_panel_matrix.txt`, `cases_all.txt` added; CNA files optional unless `--require-cna`.
- Shared panel definitions fetched from `reference_data/gene_panels/` (repo root).
**Coverage (`coverage.py`, `samples.py`, `pipeline.py`)**
- Run-time decision (WES_SEQUENCED_LIST / WES_METADATA_ONLY / PANEL / UNDETERMINED / NO_SEQUENCED_LIST) recorded in `coverage_decision.json`; missing definitions and undetermined coverage stay UNKNOWN.
- CNA modes `off|auto|required` with metadata validation and separate CNA coverage (`cases_cna.txt`); the default pipeline no longer reads a CNA file that may not exist.
**QC**
- `MUTATION_NEGATIVE_SAMPLES_RETAINED` (counted UNKNOWN, always passed) replaced by `SELECTED_SAMPLES_REPRESENTED_EXACTLY_ONCE`, `COHORT_STATUS_BREAKDOWN`, `MUTATION_NEGATIVE_PROFILED_RETAINED` (independent expectation; FAIL/WARN/PASS).
- New: declared-vs-parsed case-list counts, reviewer reference counts (WARN only), coverage decision, CNA status, selection report, manifest pin check. `cohort_summary.csv` gains the three breakdown metrics.
**Sample selection**
- Explicit `SelectionPolicy` (profiled-first default, `--type-first` legacy), `selection_reason`, `sample_selection_report.csv`, `SELECTION:` flag on patient rows. Metastatic/recurrent stay excluded (documented).
**Unchanged on purpose:** Boolean equations, `PENDING_EXTERNAL_VERIFICATION` statuses, model limitations.
**Docs:** README (4-tab count corrected, LFS/coverage/CNA sections, not-validated banner), TECHNICAL_REPORT, REMAINING_TASKS (corrected host list), data_dictionary.
**Defects found while building v0.2.1 (fixed):** reason label for the legacy type-first policy could never fire; stale e2e check name.
**Existing tests:** `test_model.py` and the previously changed `test_patients_sweep.py` line are as in v0.2; the old e2e check name was updated; `test_download.py` was rewritten for the new API.

## v0.2.0
See the v0.2 notes: complete-cohort pipeline, three-state status, classifier, `EGFR_ex20ins`, full-cohort app, downloader, tests.


## v0.2.3 — conservative NF1 potential-loss handling (based on v0.2.2)
- Default NF1 splice-site and start-loss rules are no longer mapped to `NF1_loss`. Their gene status remains MUTATED, but potential-only feature state is UNKNOWN with an explicit reason.
- Patients with an independently supported NF1 loss variant retain `NF1_loss=ON`.
- Step 4 generates a separate sensitivity patient-profile and Boolean-input CSV that provisionally treats potential NF1 splice/start-loss variants as ON.
- Added QC for potential-only UNKNOWN, supported+potential overlap ON, and full-cohort sensitivity output preservation.
- Added transcript-offset positional descriptor for NF1 splice variants; noncanonical +5 to +8 region is distinguished from canonical +/-1/2 positions without claiming functional effect.
- All variant evidence remains `PENDING_EXTERNAL_VERIFICATION`.

## v0.2.4 — ML cell-line drug-response integration

- Added a fifth dashboard tab for the separate Cell Model Passports/GDSC2 ML module.
- Bundled the three saved Random Forest pipeline artifacts (Gefitinib, Dabrafenib, Trametinib), the 1,026-row cell-line mutation feature table, 24,195-row matched response table, evaluation summaries and supporting ML scripts.
- Added `mapk_twin/ml_response.py` to enforce the 47-feature schema, reject missing inputs rather than zero-filling, verify fitted-response availability by drug, and guard joblib loading against scikit-learn version mismatch.
- Pinned scikit-learn to 1.9.1, the version used to serialize the supplied bundles.
- Kept the ML and TCGA Boolean pathways separate: the ML tab selects a cell line and does not pass TCGA patient rows or Boolean states into ML.
- Added explicit in-sample/extrapolation labels based on whether the selected cell line has a GDSC2 response row in each final fitted drug dataset.
- Added `ml_extension/verify_integration.py` for a local model-load and prediction smoke test after dependencies are installed.
- Added five ML adapter/schema/availability tests. In the build environment, the 246 non-Streamlit tests pass. Actual joblib predictions were not run here because the available scikit-learn is 1.8.0 while the bundles require 1.9.1; the app refuses cross-version loading.


## v0.2.5 — Lung cancer cell-line comparison
- Added `mapk_twin/lung_comparison.py` for strict Sanger model-ID joining, cancer-group filters, subgroup metrics and observed-versus-predicted Plotly figures.
- Added `ml_extension/fetch_histology_metadata.py` to retrieve model/sample histology from the official Cell Model Passports API. Broad NSCLC does not imply LUAD.
- Added `ml_extension/build_lung_comparison_results.py` to regenerate held-out subgroup tables without retraining.
- Extended fifth dashboard tab with All/Lung/NSCLC/Confirmed LUAD filters, available model counts, held-out subgroup metrics, scatter plots, downloadable observations and category-constrained individual cell-line prediction.
- Confirmed LUAD filter is hidden until at least one explicit API histology label confirms adenocarcinoma for a Lung/NSCLC model. Current bundled input has 91 NSCLC models with unresolved histology; no LUAD-specific subgroup is claimed.
- Existing TCGA Boolean/NF1 primary and sensitivity scenarios, ML model artifacts and 47-feature input schema are unchanged.

### v0.2.5 verification
- 262 non-UI tests passed when executed by module/batch; see `docs/TEST_REPORT.md` for counts.
- Python compilation passed. Streamlit AppTest was not run in the build environment because Streamlit was unavailable.
- Live joblib predictions were not executed because the build environment has scikit-learn 1.8.0 while the bundles require 1.9.1.
- Official per-model histology refresh remains a user-side step; the current bundle contains 91 unresolved NSCLC models and no confirmed LUAD subset.
