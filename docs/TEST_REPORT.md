# MAPK-Twin v0.2.5 test and verification report

## Automated tests

The non-UI tests were run by test module/batch in the build environment. Total: **262 passed**.

| Test module | Passed |
|---|---:|
| `test_classify.py` | 55 |
| `test_download.py` | 28 |
| `test_ml_response.py` | 5 |
| `test_model.py` | 42 |
| `test_patients_sweep.py` | 28 |
| `test_pipeline_e2e.py` | 11 |
| `test_profiles.py` | 25 |
| `test_samples.py` | 11 |
| `test_selection_coverage.py` | 32 |
| `test_wxs_coverage.py` | 9 |
| `test_lung_comparison.py` + `test_cmp_histology_classifier.py` | 16 |
| **Total** | **262** |

The existing Streamlit AppTest module (`tests/test_app.py`) was not run in this build environment because Streamlit is not installed there. Python compilation of `app.py`, `mapk_twin/`, `ml_extension/` and `tests/` completed successfully.

## Data and comparison checks

- Cell Model Passports feature table: 1,026 unique Sanger model IDs.
- Lung-tissue models: 200.
- Broad NSCLC models: 91.
- Confirmed LUAD models in the current bundle: 0. The available processed feature table contains broad tissue and cancer-type labels but no separate histology subtype. The included API fetcher has not been run in this build environment; all 91 NSCLC rows remain unresolved.
- Held-out prediction files were joined to feature metadata using Sanger `model_id` with many-to-one validation. No unmatched model IDs were found in the bundled held-out files.
- Held-out NSCLC subgroup counts: Gefitinib 14, Dabrafenib 20, Trametinib 11.
- Subgroup R² values are retained, including negative values. All three NSCLC counts are flagged for exploratory interpretation.
- Group result tables were regenerated with `python -m ml_extension.build_lung_comparison_results`.

## Model-bundle execution limitation

The saved joblib models require scikit-learn **1.9.1**. The build environment has scikit-learn **1.8.0**, so the bundles were not unpickled or used to make new live predictions here. `requirements.txt` pins scikit-learn 1.9.1 and the existing runtime version guard is preserved. Run `python -m ml_extension.verify_integration` after installing requirements in a matching local environment.

## Histology metadata limitation

The official Cell Model Passports API could not be reached from the build environment, so no per-model histology refresh was completed. The package includes `ml_extension.fetch_histology_metadata` to retrieve model/sample annotations from the official API on a network-enabled machine. Broad NSCLC is not promoted to LUAD; the Confirmed LUAD filter appears only when an explicit upstream adenocarcinoma annotation is available.

## Scope

Tests use bundled datasets and constructed fixtures. They verify code behaviour and data joins; they do not establish clinical validity, donor-level generalisation, or LUAD-specific validation of the pan-cancer ML models.
