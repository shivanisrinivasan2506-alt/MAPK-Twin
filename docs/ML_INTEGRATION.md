# MAPK-Twin ML integration

## Architecture and data separation

The dashboard now contains two independent analysis tracks:

1. **Boolean digital twin:** uses the 566 TCGA-LUAD patient profiles in `data/tcga_luad_cohort.csv` (or the NF1 sensitivity scenario file) to simulate the simplified EGFR–RAS–RAF–MEK–ERK pathway.
2. **ML drug-response estimator:** uses Cell Model Passports cell-line mutation/context profiles and GDSC2 fitted dose-response observations. It estimates GDSC2 `LN_IC50` for Gefitinib, Dabrafenib and Trametinib.

The ML model was not trained on TCGA patient profiles or Boolean-model outputs. The dashboard's ML tab therefore asks the user to select a **cell line**, not a TCGA patient. Do not pass TCGA patient records to the 47-feature ML model, and do not zero-fill unknown TCGA genes to make them fit.

## ML assets

- `ml_extension/data/processed/cell_line_mutation_features.csv`: 1,026 mutation-profiled cell-line feature rows.
- `ml_extension/data/processed/mapk_training_table.csv`: 24,195 observations across 26 candidate drugs and 964 unique cell lines overall. The three deployed drugs together cover 962 unique cell lines; their individual counts are 949, 953 and 961.
- `ml_extension/models/*.joblib`: three fitted Random Forest pipelines.
- `ml_extension/results/*_model_summary.json`: drug-specific held-out evaluation metrics.
- `ml_extension/model_manifest.json`: expected feature schema, serialization version and model metrics.

The three models expect the same ordered 47 features: 32 gene-level mutation flags, 12 selected variant flags, mutation-panel count, cancer type and tissue. Their preprocessing pipelines are stored inside the joblib bundles.

## Runtime compatibility

The supplied model bundles were serialized with **scikit-learn 1.9.1**. `requirements.txt` pins that version. The app deliberately refuses to deserialize the bundles under another scikit-learn version because loading a scikit-learn pickle across versions is unsupported and may change results.

Use a fresh/updated project environment:

```bash
python -m pip install -r requirements.txt
python -c "import sklearn; print(sklearn.__version__)"  # must print 1.9.1
streamlit run app.py
```

If an old environment has another version installed:

```bash
python -m pip install --force-reinstall "scikit-learn==1.9.1"
```

Restart Streamlit after installing dependencies.

## Interpreting predictions

The target is the natural logarithm of GDSC2 IC50 (`LN_IC50`). Lower values generally indicate greater measured **in-vitro** sensitivity in the assay. The dashboard displays continuous regression outputs and does not apply an arbitrary sensitive/resistant threshold.

The models were evaluated on held-out data, then their saved pipelines were refit on all matched observations for application use. Therefore, when the selected cell line has a measured GDSC2 response row in the final fitted dataset, the displayed prediction is an **in-sample fitted output**, not an independent prediction for that cell line. If it has no matched response row for a particular drug, the value is an extrapolation for that drug and has not been validated on that cell line.

The handoff reports 949 matched models for Dabrafenib, 953 for Gefitinib and 961 for Trametinib. The ML input feature table includes 1,026 mutation-profiled cell lines; a cell line can be eligible for input even when it lacks a measured response row for one drug.

## Relationship to the Boolean model

- Gefitinib targets EGFR kinase. The Boolean model has a simplified `EGFRi` intervention, but it is not a compound-specific simulation of gefitinib.
- Dabrafenib is a BRAF-targeted inhibitor. The Boolean model has a generic `RAFi` node intervention; this is not an exact dabrafenib/BRAF pharmacology representation.
- Trametinib targets MEK1/2. The Boolean model has a simplified `MEKi` intervention, not a compound-specific simulation of trametinib.

The two modules display complementary results but run independently. Boolean state outputs are not features to the ML estimator.

## Reported model performance

The source handoff reports these held-out test results:

| Drug | Test MAE | Test RMSE | Test R² | Spearman |
|---|---:|---:|---:|---:|
| Trametinib | 1.444 | 1.869 | 0.354 | 0.594 |
| Dabrafenib | 1.019 | 1.288 | 0.463 | 0.477 |
| Gefitinib | 0.816 | 1.046 | 0.252 | 0.518 |

Random Forest was selected via cross-validation. The handoff's grouping diagnostic found unique split groups for all 964 cell lines, so the evaluation split was effectively cell-line-level, not a confirmed independent patient/parent-level holdout. Treat performance as moderate and drug-dependent.

## Limitations

- These are preclinical cell-line assay estimates, not patient treatment outcomes, clinical sensitivity predictions, dose recommendations or treatment advice.
- Training data are pan-cancer rather than LUAD-only; cancer type and tissue are input features.
- A modest R² means substantial response variation remains unexplained.
- Permutation feature importance is predictive association, not causal evidence.
- The Boolean model remains simplified, with feedback, bypass and resistance biology not comprehensively represented.


## Lung cancer subgroup analysis (v0.2.5)

The ML tab supports All cell lines, Lung tissue (all histologies), Non-Small Cell Lung Carcinoma (NSCLC), and Confirmed LUAD only when supported by explicit Cell Model Passports histology/sample metadata. The model-feature table's broad NSCLC label is not equivalent to LUAD. In the included input table there are 91 NSCLC models and 200 models with Lung tissue annotation, but no detailed per-model histology field. The app therefore labels the NSCLC group `NSCLC_HISTOLOGY_UNRESOLVED` until the official API metadata fetch is run.

The held-out test-prediction files are joined to the feature table using Sanger `model_id`, with one-to-one prediction-row validation within each drug. Subgroup metrics are calculated from the original held-out predictions, not from model outputs refitted on all data. MAE, RMSE, R² and Spearman correlation are displayed; negative R² is retained. Subgroups below 30 held-out cell lines receive an exploratory warning. This holdout was effectively cell-line-level, not independent donor/parent-level validation.

Run `python -m ml_extension.fetch_histology_metadata` to query official model/sample annotations. The fetcher stores the actual source field and source provenance. LUAD is confirmed only when explicit histology text contains adenocarcinoma for a Lung/NSCLC model; mixed adenosquamous labels and absent/ambiguous fields are not called LUAD. `python -m ml_extension.build_lung_comparison_results` regenerates the comparison result CSVs after a metadata refresh.
