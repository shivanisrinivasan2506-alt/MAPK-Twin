# MAPK-Twin: Virtual Cancer Patient Simulator

A mutation-informed **Boolean model of EGFR-RAS-MAPK signalling**. Real TCGA LUAD mutation
calls become "virtual tumours"; the same simulated intervention is applied to each, and the
predicted pathway response differs by genotype.

> Prototype for exploring pathway logic. It does **not** predict patient outcomes or give
> treatment advice.

```
TCGA mutations -> virtual patients -> Boolean MAPK model -> simulated inhibitors -> vulnerability profiles
```

## Quick start

```bash
pip install -r requirements.txt
pytest                      # validates the model (truth table) and the data pipeline
streamlit run app.py        # opens the simulator
python -m mapk_twin.sweep   # CLI: writes results/sweep.csv etc.
```

Without a real cohort the app shows **clearly labelled SYNTHETIC profiles** so everything
works offline. Replace them with real TCGA patients as below.

## Build the real TCGA LUAD cohort (complete-cohort pipeline)

> **TCGA data status (v0.2.3):** the project includes 566 processed TCGA-LUAD patient profiles and NF1 conservative/sensitivity scenarios.
> These are real study-derived genomic profiles processed by the local pipeline; mutation-to-function annotations remain `PENDING_EXTERNAL_VERIFICATION`,
> and the Boolean model is a hypothesis-generating simulation rather than a clinically validated predictor.

The cohort starts from the study's **sample list**, so mutation-negative samples are kept, and gene status is three-state
(`MUTATED` / `NO_DETECTED_MUTATION` / `UNKNOWN`). See `docs/TECHNICAL_REPORT.md`.

```bash
export MAPK_DATA_ROOT=/path/to/MAPK_Twin_Data
python scripts/01_download_data.py --check-only      # REAL HTTPS checks; downloads nothing large
bash scripts/run_pipeline.sh                         # download -> sample master -> variants -> profiles -> QC
cp $MAPK_DATA_ROOT/04_Boolean_Model_Inputs/tcga_luad_boolean_inputs.csv data/tcga_luad_cohort.csv   # or set MAPK_TWIN_COHORT
streamlit run app.py
```

**Git LFS endpoint discovery.** The downloader pins `--ref` (default `master`) to a commit SHA using git's ref advertisement on
github.com, reads `.lfsconfig` at that same commit, and derives the batch API as `<lfs.url>/objects/batch` (it does not assume
GitHub's own LFS endpoint). Signed download URLs and the headers the batch API returns are used as given; size and SHA-256 are
checked against the LFS pointer; downloads resume. LFS batch / signed-download failures are recorded per file in the manifest
with their stage. `--check-only` reports DNS failure, connection failure, HTTP denial, LFS batch failure and signed-host failure
separately, and says explicitly when the large files cannot yet be retrieved.

**Coverage.** Mutation coverage is decided at run time from `meta_mutations.txt`, `data_gene_panel_matrix.txt` and, only if panels
are assigned, `reference_data/gene_panels/<id>.txt` (repository root, not the study directory); the decision is written to
`06_Quality_Control/coverage_decision.json`. If coverage cannot be established, genes stay `UNKNOWN`.
**CNA** is optional (`--cna off|auto|required`, default `auto`): used only if `data_cna.txt` was retrieved, then it must validate
(`meta_cna.txt` DISCRETE, discrete NF1 values, `cases_cna.txt`); CNA coverage is separate from mutation coverage and CNA never
feeds `NF1_loss` unless `--nf1-cna-as-loss`.

The old one-liner (`python -m mapk_twin.patients --maf ...`) still works but is LEGACY: mutation-bearing samples only, no unknown
state, representative subset.


## NF1 potential splice/start-loss handling (conservative primary + sensitivity)

Potential NF1 splice-site and start-loss variants are retained in the curated mutation table but are not mapped to `NF1_loss` in the conservative primary scenario. If a selected patient has only a potential NF1 variant and no separately supported NF1 loss feature, `NF1_Status` remains `MUTATED` while `NF1_loss` is `UNKNOWN` with an explicit reason. A separately supported NF1 loss variant keeps the feature `ON`.

Step 4 also writes a separate sensitivity scenario that provisionally treats potential NF1 splice/start-loss variants as `NF1_loss=ON`: `patient_mutation_profiles_sensitivity_nf1_potential_on.csv` and `tcga_luad_boolean_inputs_sensitivity_nf1_potential_on.csv`. These are assumption-based sensitivity outputs, not biological confirmation. The primary outputs remain conservative.

## Layout

| File | Role |
|---|---|
| `mapk_twin/model.py` | Rules, tags, `simulate()`, known-biology cases, limitations (single source of truth) |
| `mapk_twin/classify.py` `samples.py` `coverage.py` `variants.py` `profiles.py` `download.py` `pipeline.py` | Complete-cohort pipeline (see docs/) |
| `mapk_twin/patients.py` | Legacy MAF -> tags; cohort CSV loader; synthetic demo cohort |
| `mapk_twin/sweep.py` | Patient x inhibitor (and pairwise) sweeps, class summaries |
| `mapk_twin/viz.py` | Pathway diagram and heatmap (Plotly) |
| `app.py` | Streamlit app (5 tabs, including cell-line ML drug-response estimates) |
| `mapk_twin/ml_response.py` | Strict cell-line feature adapter, joblib version guard and ML prediction helpers |
| `ml_extension/` | Cell Model Passports/GDSC2 feature tables, model bundles, metrics and training scripts |
| `scripts/` | Numbered pipeline steps |
| `tests/` | Model, mapping, pipeline, downloader (mock server) and app tests; SYNTHETIC fixture only |

## The model

`GF -> EGFR -> RAS -> RAF -> MEK -> ERK -> PROLIF`, plus:

- Activating EGFR (and exon-20 insertions, which conventional TKIs do not block) forces EGFR on (ligand-independent); NF1 loss and KRAS mutation force RAS on;
  BRAF V600E forces RAF on.
- Inhibitors: EGFR kinase inhibitor, **anti-EGFR antibody (blocks only the ligand-driven arm)**,
  KRAS G12C inhibitor (only acts on G12C), RAF, MEK, ERK inhibitors.
- The antibody vs. kinase-inhibitor split is where the precision-biotherapeutics angle lives:
  the antibody fails against ligand-independent receptor activation and against anything downstream.

## Honest limitations (put these on a slide)

- Linear chain, no feedback or bypass: RAF, MEK and ERK inhibitors suppress every genotype, which is a
  model artefact. The app flags this automatically.
- RAF inhibitors paradoxically activate signalling in RAS-mutant cells; the model misses this.
- No PI3K/AKT, dose, pharmacokinetics, immune effects (e.g. ADCC). Copy number is kept as separate evidence, not modelled.
- Variants are all-or-nothing; zygosity ignored.

## Suggested split (3 people)

1. **Data**: `patients.py`, build/check the TCGA cohort.
2. **Model**: `model.py`, rules, `KNOWN_BIOLOGY` cases, tests.
3. **App**: `viz.py`, `app.py`, heatmap, slides.

## Ideas for later

Negative feedback (needs cycle handling, already supported by the simulator), copy number,
PI3K/AKT arm, validation against DepMap/GDSC cell lines or TCGA RPPA phospho-ERK.

## Regenerate profiles after the conservative NF1 policy update

If raw data and the sample master have already been downloaded/built, do **not** rerun steps 01 or 02. After installing/activating the project environment and setting `MAPK_DATA_ROOT`, rerun:

```bash
python scripts/03_extract_annotate_variants.py
python scripts/04_build_profiles.py --cna auto
python scripts/05_quality_control.py
```

The curated table keeps potential NF1 splice/start-loss variants but leaves their primary `boolean_feature` blank. The primary patient profile sets `NF1_loss=UNKNOWN` for potential-only cases, unless an independent supported NF1 loss feature is present. Step 04 also creates separate `*_sensitivity_nf1_potential_on.csv` outputs. Review `06_Quality_Control/nf1_potential_variant_review.csv`, `nf1_sensitivity_summary.csv`, and `validation_report.md` before using either scenario.


## Bundled real TCGA cohort (NF1 policy scenarios)

See `docs/REAL_TCGA_INTEGRATION.md`. The project now includes the 566-patient conservative primary cohort at `data/tcga_luad_cohort.csv` and a separate NF1 sensitivity cohort. Select the interpretation scenario in the sidebar. All variant evidence remains pending external verification.


## ML cell-line drug-response and lung subgroup comparison (v0.2.5)

A fifth dashboard tab loads the three saved Random Forest pipelines for Gefitinib, Dabrafenib and Trametinib. It uses selected **Cell Model Passports cell-line profiles**, not TCGA patients. The module displays continuous GDSC2 `LN_IC50` estimates and test-set evaluation metrics; lower `LN_IC50` generally indicates greater in-vitro sensitivity.

The models expect a fixed 47-feature input schema (32 gene flags, 12 variant flags, mutation-panel count, cancer type and tissue). The model preprocessing pipelines are embedded in the joblib bundles. The bundles were serialized with scikit-learn 1.9.1, so `requirements.txt` pins `scikit-learn==1.9.1`; the app refuses to unpickle them under a different version.

The Boolean model and ML module run independently. TCGA patient profiles are not passed to the ML model. See `docs/ML_INTEGRATION.md` for cell-line-vs-patient separation, model evaluation, fitted-row warnings, drug/Boolean relationships and limitations.

To verify the fitted ML bundles after installing requirements (the exact scikit-learn version is required), run:

```bash
python -m ml_extension.verify_integration
```

This loads all three saved pipelines and predicts for one Cell Model Passports cell line as a smoke test. It does not use TCGA patient profiles.


### Lung cancer cell-line comparison (v0.2.5)

The fifth ML tab now supports filters for all cell lines, lung tissue (all histologies), NSCLC, and **Confirmed LUAD only when explicit upstream histology metadata is available**. It uses the saved held-out predictions for Gefitinib, Dabrafenib and Trametinib and joins each file to Cell Model Passports metadata by Sanger `model_id`. It reports subgroup MAE, RMSE, R² and Spearman correlation and displays observed-versus-predicted plots with a y=x reference line. Negative R² values are retained. Groups with fewer than 30 held-out cell lines are flagged as exploratory.

The bundled feature file provides broad cancer type/tissue labels but no confirmed NSCLC histology subtype. Therefore the current build shows 91 NSCLC models as `NSCLC_HISTOLOGY_UNRESOLVED`; it does **not** currently expose a Confirmed LUAD filter. To retrieve explicit histology/sample annotations from the public Cell Model Passports API, run this from the project root on a network-enabled computer:

```bash
python -m ml_extension.fetch_histology_metadata
```

The script queries `/models/{model_id}` with the related sample, tissue, cancer-type and patient records, preserves the source field used, and writes `ml_extension/data/processed/cell_line_histology_metadata.csv` plus a provenance JSON. Only an explicit adenocarcinoma histology label for a Lung/NSCLC model is classified as `LUAD_CONFIRMED`. Broad NSCLC alone remains unresolved. The API supports public non-commercial use and may apply request throttling; the script uses a conservative request delay. API documentation: https://depmap.sanger.ac.uk/documentation/api/endpoints/

After the API refresh, restart Streamlit. The Confirmed LUAD option appears automatically only if at least one model has an explicit confirmed histology label. To regenerate downloadable subgroup tables, run:

```bash
python -m ml_extension.build_lung_comparison_results
```

See `docs/LUNG_CANCER_COMPARISON.md` for provenance, current subgroup counts and interpretation.
