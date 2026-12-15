# Lung cancer cell-line comparison (v0.2.5)

## Scope and data provenance

The ML extension uses the Cell Model Passports mutation/context feature table and original held-out GDSC2 prediction outputs supplied with the ML handoff. The current feature table has 1,026 unique Sanger model IDs, with broad `cancer_type` and `tissue` labels. Counts from that bundled table are:

| Group | Cell lines |
|---|---:|
| All mutation-profiled cell lines | 1,026 |
| Lung tissue, all histologies | 200 |
| Non-Small Cell Lung Carcinoma | 91 |
| Small Cell Lung Carcinoma | 64 |
| Squamous Cell Lung Carcinoma | 16 |
| Mesothelioma | 21 |
| Other Solid Cancers with Lung tissue label | 8 |

The four named lung disease classes plus the 8 other models total the 200 Lung-tissue models. The current processed feature table does not include a confirmed separate NSCLC histology subtype. It is therefore not valid to assume that all 91 NSCLC models are lung adenocarcinoma. In this build, all 91 remain `NSCLC_HISTOLOGY_UNRESOLVED`, and the Confirmed LUAD filter is not offered.

### Official histology metadata retrieval

The project includes `ml_extension/fetch_histology_metadata.py`, which retrieves detailed model/sample annotations from the Wellcome Sanger Cell Model Passports JSON:API. It calls the official `/models/{model_id}` endpoint with related sample/tissue/cancer-type records included. The Cell Model Passports API documents model and sample endpoints and JSON:API responses; public non-commercial access is available, with possible request throttling.

Official documentation: https://depmap.sanger.ac.uk/documentation/api/endpoints/
Official downloads: https://cellmodelpassports.sanger.ac.uk/downloads
Official API: https://api.cellmodelpassports.sanger.ac.uk/swagger/

Run on a network-enabled computer from the project root:

```bash
python -m ml_extension.fetch_histology_metadata
```

The script writes `ml_extension/data/processed/cell_line_histology_metadata.csv` and `cell_line_histology_provenance.json`. It preserves the field name and source used. It does not infer histology from the cell-line name. It classifies a model as `LUAD_CONFIRMED` only when an explicit Cell Model Passports histology/detail field contains adenocarcinoma, the tissue is Lung and the broad cancer type is NSCLC. Mixed adenosquamous, ambiguous or missing annotations remain unresolved. A failed API request is recorded as an error/unresolved status, never as LUAD.

After the refresh, restart the app. A Confirmed LUAD category appears only if at least one model is confirmed.

## Held-out prediction comparison

The comparison uses the supplied drug-specific held-out prediction files:

- `gefitinib_test_predictions.csv`
- `dabrafenib_test_predictions.csv`
- `trametinib_test_predictions.csv`

Each file is joined to the cell-line feature table by Sanger `model_id`, never by cell-line name. The join validates one feature row per model. The observed and predicted LN_IC50 values come from the original held-out split, not the final models refitted on all training data. Scatter plots show observed on x, predicted on y, a y=x reference line, cell-line names and Sanger IDs on hover. The three drug plots share a common axis range for the selected group.

### Current NSCLC held-out results

These metrics were calculated directly from the supplied original test-prediction CSVs after Sanger model ID matching.

| Drug | Held-out NSCLC cell lines | MAE | RMSE | R² | Spearman |
|---|---:|---:|---:|---:|---:|
| Gefitinib | 14 | 1.1098 | 1.2971 | 0.0011 | 0.3194 |
| Dabrafenib | 20 | 0.8963 | 1.0735 | -0.0172 | 0.2389 |
| Trametinib | 11 | 2.0946 | 2.4328 | -0.0725 | 0.0000 |

All three NSCLC subgroup sizes are below 30, so the dashboard flags them as exploratory. Negative R² values are retained. The values do not establish strong NSCLC-specific generalisation. The original handoff indicates that the holdout split was effectively at cell-line level, not an independent patient/parent-level split.

For context, the broader Lung-tissue subgroup contains 200 models and has 29 Gefitinib, 37 Dabrafenib and 32 Trametinib held-out rows. It mixes histologies and must not be called LUAD.

## Dashboard behaviour

The fifth tab includes:

1. Category selector: All cell lines, Lung tissue — all histologies, NSCLC, and Confirmed LUAD only when explicit source annotations support it.
2. Counts of available cell lines in every available group. Default selection is NSCLC.
3. Held-out subgroup table with n, MAE, RMSE, R² and Spearman correlation.
4. One observed-versus-predicted scatter plot per drug, with the diagonal y=x reference line and cell-line/Sanger-ID hover details.
5. Full filtered held-out observation table and CSV download.
6. Individual cell-line selector restricted to the selected group. Existing 47-feature model input, three final model bundles and in-sample/extrapolation warnings are preserved.

## Limitations

- The deployed Random Forest models were trained on pan-cancer cell-line data, not exclusively on NSCLC or LUAD.
- NSCLC does not mean LUAD. Histology must be explicit in upstream sample/model metadata.
- Small subgroup sample sizes make subgroup metrics unstable and exploratory.
- Held-out split is cell-line-level, not an independent donor/parent-level validation.
- Predictions and observed GDSC2 response values are in-vitro cell-line assay data, not TCGA patient outcomes.
- Feature importance is predictive association, not causal evidence.
- The comparison does not establish a clinically best drug.
