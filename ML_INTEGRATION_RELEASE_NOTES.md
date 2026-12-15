# MAPK-Twin v0.2.5 — Lung cancer cell-line comparison

## Added
- Fifth Streamlit tab: **ML drug response**.
- Cell-line selector backed by 1,026 Cell Model Passports mutation-profiled cell-line rows.
- Three saved GDSC2 Random Forest LN_IC50 pipelines: Gefitinib, Dabrafenib and Trametinib.
- Strict adapter for the exact 47 model input features; missing mutation features are rejected, not silently converted to wild type.
- Per-drug training-record notices, held-out evaluation metrics, target mapping and limitations.
- `python -m ml_extension.verify_integration` for a local model-load/prediction smoke test.

## Preserved
- 566 TCGA-LUAD patient Boolean profiles.
- Conservative and NF1 sensitivity cohorts.
- Three-state mutation status, pathway logic, before/after visualisation and cohort summaries.

## Important separation
The Boolean component uses TCGA patient profiles. The ML component uses Cell Model Passports cell lines and GDSC2 response data. The ML models do not take TCGA patient rows or Boolean outputs as inputs.

## Dependency compatibility
The supplied joblib model bundles were serialized with scikit-learn 1.9.1. The integrated `requirements.txt` pins that version and the app refuses to load them with a different version. After extracting the project, run `python -m pip install -r requirements.txt`.

## Verification performed in the build environment
- Python compilation: passed.
- ML adapter/schema tests: 5 passed.
- Full non-Streamlit suite: 246 passed.
- ML preprocessing synthetic smoke test: passed.
- ML feature schema: 1,026 profiles and all 47 required columns validated.
- Matched response table: 24,195 rows, 964 cell lines across 26 candidate drugs; selected model counts: Dabrafenib 949, Gefitinib 953, Trametinib 961.

The build environment had scikit-learn 1.8.0, while the supplied joblib bundles require 1.9.1, and network access prevented installing the pinned version here. Therefore this build did **not** deserialize the models or execute live ML predictions. The bundle version guard was verified to reject the mismatch. Run `python -m ml_extension.verify_integration` locally after installing requirements to verify model loading and predictions in the matching environment. Streamlit AppTest could not be run in the build environment because Streamlit was unavailable.


## v0.2.5 additions
- Cancer-group filter in ML tab: all cell lines, lung tissue (all histologies), NSCLC, and confirmed LUAD only when explicit histology metadata exists.
- Held-out observed-versus-predicted plots for Gefitinib, Dabrafenib and Trametinib, joined using Sanger `model_id`.
- Subgroup MAE, RMSE, R² and Spearman correlation, including negative R² and small-sample warnings.
- A Cell Model Passports API metadata fetcher to retrieve sample/model histology for NSCLC models. Broad NSCLC labels are never treated as confirmed LUAD.
- Individual cell-line prediction selector is constrained by the selected cancer group.

## Histology status in this build
The provided processed feature table contains broad `cancer_type` and `tissue` only. It includes 91 NSCLC models, but the build environment could not reach the Cell Model Passports API. Therefore all 91 remain `NSCLC_HISTOLOGY_UNRESOLVED` and the Confirmed LUAD option is intentionally not displayed. Run `python -m ml_extension.fetch_histology_metadata` on a network-enabled machine to retrieve sample/model annotations from the official API.

## Current held-out NSCLC subgroup results
The original held-out prediction files were joined to the processed feature table by Sanger model ID. Current counts are 14 Gefitinib, 20 Dabrafenib and 11 Trametinib examples. These are small exploratory subgroups, not independent donor/parent-level validation. See `docs/LUNG_CANCER_COMPARISON.md` and `ml_extension/results/lung_group_heldout_metrics.csv`.

## Verification in this build environment
- 262 non-UI tests passed when run by test module/batch.
- Python compilation passed for the app, package modules, ML utilities and tests.
- Streamlit AppTest could not be run because Streamlit is not installed in the build environment.
- scikit-learn in the build environment is 1.8.0; the saved bundles require 1.9.1, so bundles were not unpickled or live predictions rerun here. The exact version pin and runtime guard remain unchanged.
- Cell Model Passports API could not be reached from the build environment. The 91 NSCLC models remain histology-unresolved; use the included local metadata fetcher to discover confirmed LUAD labels.
