# Cell Model Passports histology metadata provenance

## What is in the current release

The bundled `cell_line_mutation_features.csv` contains broad model fields (`model_id`, `cell_line_name`, `cancer_type`, `tissue`) but not a verified, separate histology-subtype field. It therefore supports an NSCLC subset but cannot by itself distinguish adenocarcinoma from other NSCLC histologies.

Current processed-table counts:

- NSCLC: 91 models.
- All models with `tissue == Lung`: 200.
- Confirmed LUAD in this build: 0, because detailed sample/model histology has not yet been retrieved.
- All 91 NSCLC models are deliberately marked `NSCLC_HISTOLOGY_UNRESOLVED` until the official API metadata fetch succeeds.

## Planned source retrieval

The included `ml_extension/fetch_histology_metadata.py` queries the official Wellcome Sanger Cell Model Passports JSON:API for each NSCLC Sanger model ID:

`https://api.cellmodelpassports.sanger.ac.uk/models/{model_id}?include=sample,sample.tissue,sample.cancer_type,sample.patient`

It reads the model record and related original tumour sample annotation, then records the exact histology/detail field and source name when present. It writes:

- `ml_extension/data/processed/cell_line_histology_metadata.csv`
- `ml_extension/data/processed/cell_line_histology_provenance.json`

The output includes `model_id`, sample ID, raw histology label, source field, normalized histology class, confidence, API status and retrieval timestamp. Failed or ambiguous records remain unresolved; they are not imputed from cell-line names.

Official API documentation describes the JSON:API model and sample endpoints and relationship includes: https://depmap.sanger.ac.uk/documentation/api/endpoints/. The API is documented as publicly available for non-commercial use without login; throttling may apply. This project uses a low request rate and stores a local snapshot rather than calling the API on each Streamlit page load.

## LUAD classification rule

`LUAD_CONFIRMED` is assigned only when all conditions are met:

1. The processed model's tissue is `Lung`.
2. Its broad Cell Model Passports cancer type is `Non-Small Cell Lung Carcinoma`.
3. An explicit upstream histology/detail annotation contains `adenocarcinoma`.
4. The annotation is not a mixed/adenosquamous label.

Broad NSCLC alone is never considered LUAD. Missing, generic, conflicting or mixed histology values remain unresolved and preserve their raw source text for review.

## Retrieval status for this package

The build environment could not resolve/reach `api.cellmodelpassports.sanger.ac.uk`, so no live per-model histology requests were completed during packaging. The supplied provenance JSON explicitly records `PENDING_OFFICIAL_HISTOLOGY_REFRESH`. Run from the project root on a network-enabled machine:

```bash
python -m ml_extension.fetch_histology_metadata
python -m ml_extension.build_lung_comparison_results
```

Restart Streamlit afterwards. The Confirmed LUAD selector is displayed only if the refreshed annotation file contains at least one `LUAD_CONFIRMED` model.
