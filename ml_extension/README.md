# MAPK-Twin: Cell-line drug-response ML extension

This is a **separate ML component** that complements the project's deterministic Boolean MAPK model.
It is not trained on TCGA patient profiles and it does not replace the Boolean simulator.

## What the ML model learns

For each selected MAPK/EGFR/RAF/MEK-related compound, train a regression model to estimate the
experimentally measured **GDSC2 `LN_IC50`** for a cancer cell line from its driver-mutation profile
and cancer-type/tissue annotation. Lower `LN_IC50` indicates greater *in-vitro* sensitivity.

The training rows are cell-line/compound pairs. Cell-line mutation features come from the Wellcome
Sanger Cell Model Passports, and measured drug responses come from GDSC2. Match using
`model_id` / `SANGER_MODEL_ID`, not cell-line names. Do not mix TCGA patients with cell lines.

## Public source files

The downloader fetches these files from the official Cell Model Passports download endpoints:

1. `model_list_latest.csv.gz` — model identifiers, model type, cancer type/tissue and dataset availability.
2. `model_dataset_availability_latest.csv.gz` — per-model dataset availability (used as a fallback if the model list does not expose a mutation flag).
3. `mutations_summary_latest.csv.gz` — curated cancer-driver mutation calls for sequenced models.
4. `GDSC2_fitted_dose_response_27Oct23.xlsx` — GDSC2 fitted response values including `SANGER_MODEL_ID`, `DRUG_NAME`, `LN_IC50`, `AUC` and `RMSE`.

Official download page: <https://cellmodelpassports.sanger.ac.uk/downloads>
GDSC2 variable definitions and assay documentation: <https://depmap.sanger.ac.uk/documentation/datasets/drug-sensitivity/>
API documentation: <https://api.cellmodelpassports.sanger.ac.uk/swagger/>

## Setup (Windows PowerShell)

Open PowerShell in the `mapk-twin` project folder (the folder containing `app.py`).

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks environment activation, run the commands with the Python interpreter from
`.venv\Scripts\python.exe` directly, or use your existing Python environment.

## Step 1 — Download data

```powershell
python -m ml_extension.download_data
```

The files go into `ml_extension/data/raw/`. Downloads are skipped if the file already exists.
Use `--force` to replace them.

## Step 2 — Inspect available MAPK drugs and prepare the joined table

```powershell
python -m ml_extension.prepare_dataset
```

This writes:

- `ml_extension/data/processed/cell_line_mutation_features.csv`
- `ml_extension/data/processed/all_matched_drug_response_rows.csv.gz`
- `ml_extension/data/processed/mapk_training_table.csv`
- `ml_extension/data/processed/mapk_drug_availability.csv`

**Open `mapk_drug_availability.csv` first.** It tells you which candidate compounds have enough
matched, mutation-profiled cell lines. The script searches both known MAPK/EGFR inhibitor names and
the GDSC2 target/pathway annotations; the available list depends on the GDSC2 release.

To restrict to a cancer type after checking its exact label in `model_list_latest.csv.gz`, use e.g.:

```powershell
python -m ml_extension.prepare_dataset --cancer-type "Lung Adenocarcinoma"
```

The default is pan-cancer, with cancer type/tissue included as categorical predictors. A lung-only
subset is more biologically aligned with the TCGA-LUAD Boolean cohort, but may have too few cell
lines for reliable ML. Compare the row counts before choosing.

## Step 3 — Train and evaluate models

Default: train on the three candidate MAPK-related compounds with the largest matched cell-line
counts, provided each has at least 40 distinct cell lines.

```powershell
python -m ml_extension.train_models --min-models 40 --top-drugs 3
```

To train a specific compound (use the exact spelling in `mapk_drug_availability.csv`):

```powershell
python -m ml_extension.train_models --drugs "Trametinib" --min-models 40
```

To train all candidate compounds that meet the minimum:

```powershell
python -m ml_extension.train_models --top-drugs 0 --min-models 40
```

## What the training script does

For each compound separately:

1. Uses `LN_IC50` as a continuous regression target (no arbitrary sensitive/resistant cutoff).
2. Uses binary gene-level driver-mutation flags from a predefined RTK/RAS/MAPK and cooperating-gene panel, selected variant flags (e.g. KRAS G12C, EGFR L858R, BRAF V600E), plus cancer type/tissue.
3. Splits by donor/patient group where that annotation is available (otherwise by Sanger model ID), so related models do not leak across train/test (80/20 by default).
4. Compares a median baseline, Ridge regression and tuned Random Forest.
5. Tunes model settings using cross-validation on the training partition only.
6. Reports test MAE, RMSE, R² and Spearman correlation; compares test MAE with the median baseline.
7. Saves held-out predictions, observed-vs-predicted plots, permutation importance and a refitted model.

Outputs are saved under `ml_extension/results/` and `ml_extension/models/`.

## How to interpret the results

- **Lower `LN_IC50` = greater measured in-vitro sensitivity** in the GDSC2 assay.
- MAE/RMSE are in natural-log IC50 units. R² can be negative on a weak model; that is a result, not a coding failure.
- If the selected model does not improve on the median baseline on the held-out test set, do not claim useful predictive performance. Report it honestly and consider richer features (e.g. gene expression or copy number) only if time permits.
- A mutation-only model may be weak because drug response depends on more than driver mutations. This is a scientifically meaningful limitation.
- The saved model is refit on all rows only after the holdout evaluation. Report the holdout metrics, not training fit.
- The data are preclinical cell-line measurements, not patient treatment outcomes.

## Very important: what not to do

- Do not train drug response from Boolean model outputs. That would teach the ML model to imitate the Boolean rules, not to predict experimental response.
- Do not merge TCGA patient rows into the cell-line training set.
- Do not use cell-line IDs, cell-line names, drug IDs or the response target itself as predictor features.
- Do not describe cell-line predictions as clinical recommendations or as validated predictions for TCGA patients.
- Do not claim that mutation-only data is sufficient if evaluation metrics show otherwise.

## Troubleshooting

**Missing mutation availability field:** the script intentionally stops rather than treating models with no mutation records as wild type. Inspect the downloaded model list / availability matrix headers. Current Cell Model Passports model-list files expose a `mutation_data` availability field; if the schema changes, the parser reports the issue.

**Few models for lung adenocarcinoma:** use the pan-cancer model with `cancer_type` and `tissue` features, then describe it as a cell-line pharmacogenomic model. Do not call it LUAD-specific. Alternatively, train the LUAD subset only if it clears the minimum sample threshold.

**No candidate drug found:** inspect `mapk_drug_availability.csv` or the full matched table, then pass the exact GDSC2 drug name to `--drugs` after verifying that its target/pathway is relevant.

**Download fails:** use the official download page linked above and place the four files in `ml_extension/data/raw/` with the exact filenames listed in this README.


## Lung subgroup comparison (v0.2.5)

The fifth dashboard tab filters cell-line models by All, Lung tissue, NSCLC and (only when supported by explicit metadata) Confirmed LUAD. Held-out prediction files are joined using Sanger `model_id`, and subgroup MAE/RMSE/R²/Spearman plus observed-vs-predicted plots are provided. Groups with fewer than 30 held-out lines are flagged as exploratory.

The current processed feature table identifies 91 NSCLC models but does not provide a verified histology subtype. On a network-enabled machine, run from the project root:

```bash
python -m ml_extension.fetch_histology_metadata
python -m ml_extension.build_lung_comparison_results
```

The first command queries the official Cell Model Passports API and saves per-model histology provenance. Only explicit Lung/NSCLC adenocarcinoma labels become `LUAD_CONFIRMED`; other or missing labels remain unresolved. The second command regenerates subgroup comparison result CSVs without retraining the ML models.
